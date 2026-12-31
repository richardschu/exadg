/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by the ExaDG authors
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program. If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

// C/C++
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>
#include <deal.II/grid/cell_id.h>
#include <deal.II/lac/sparse_matrix_tools.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/augmented_momentum_operator.h>
#include <exadg/matrix_free/integrators_mixed.h>

namespace ExaDG
{
namespace IncNS
{
#ifdef DEAL_II_WITH_TRILINOS
namespace
{
// dst += factor * src, where dst was set up with dst.reinit(src). With Tpetra, SparseMatrix::add()
// and SparseMatrix::copy_from() lead to matrices without a fixed sparsity pattern. The assembly
// into such matrices crashes if contributions are sent to other processes.
void
add_matrix_with_same_sparsity(dealii::TrilinosWrappers::SparseMatrix &       dst,
                              double const                                   factor,
                              dealii::TrilinosWrappers::SparseMatrix const & src)
{
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
  dst.add(factor, src);
#  else
  AssertThrow(dst.trilinos_matrix().getCrsGraph() == src.trilinos_matrix().getCrsGraph(),
              dealii::ExcMessage("The matrices need to share the same sparsity pattern."));

  auto const dst_values = dst.trilinos_matrix().getLocalValuesHost(Tpetra::Access::ReadWrite);
  auto const src_values = src.trilinos_matrix().getLocalValuesHost(Tpetra::Access::ReadOnly);
  for(size_t i = 0; i < src_values.extent(0); ++i)
    dst_values(i) += factor * src_values(i);
#  endif
}
} // namespace
#endif

namespace
{
/*
 * Lower-triangular Cholesky factorization M = L L^T of a small symmetric
 * positive definite matrix M.
 */
void
cholesky_lower(dealii::FullMatrix<double> const & M, dealii::FullMatrix<double> & L)
{
  unsigned int const n = M.m();
  AssertDimension(M.n(), n);
  L.reinit(n, n);
  L = 0.0;

  for(unsigned int i = 0; i < n; ++i)
  {
    for(unsigned int j = 0; j <= i; ++j)
    {
      double sum = M(i, j);
      for(unsigned int k = 0; k < j; ++k)
        sum -= L(i, k) * L(j, k);

      if(i == j)
      {
        Assert(sum > 0.0, dealii::ExcMessage("Inverse pressure mass block is not SPD."));
        L(i, j) = std::sqrt(sum);
      }
      else
      {
        L(i, j) = sum / L(j, j);
      }
    }
  }
}

/*
 * Exact row compression of W (m x n) into W_hat (r x n), r <= min(m, n), such
 * that W_hat^T W_hat = W^T W to machine precision, using row-pivoted modified
 * Gram-Schmidt (with reorthogonalization) followed by an r x r Cholesky factor
 * of (W Q^T)^T (W Q^T).
 */
void
compress_rows_exact(dealii::FullMatrix<double> const & W, dealii::FullMatrix<double> & W_hat)
{
  unsigned int const m = W.m();
  unsigned int const n = W.n();

  if(m == 0 or n == 0)
  {
    W_hat.reinit(0, n);
    return;
  }

  // Residual rows for pivoted MGS
  std::vector<std::vector<double>> rem(m, std::vector<double>(n));
  std::vector<double>              row_norm2(m, 0.0);
  double                           max_norm2 = 0.0;
  for(unsigned int i = 0; i < m; ++i)
  {
    double s = 0.0;
    for(unsigned int j = 0; j < n; ++j)
    {
      double const val = W(i, j);
      rem[i][j]        = val;
      s += val * val;
    }
    row_norm2[i] = s;
    max_norm2    = std::max(max_norm2, s);
  }

  if(max_norm2 <= 1.e-30)
  {
    W_hat.reinit(0, n);
    return;
  }

  double const tol2 = 1.e-24 * max_norm2;

  std::vector<std::vector<double>> Q;
  std::vector<bool>                used(m, false);
  unsigned int const               max_r = std::min(m, n);

  for(unsigned int step = 0; step < max_r; ++step)
  {
    unsigned int pivot     = m;
    double       best_norm = -1.0;
    for(unsigned int i = 0; i < m; ++i)
    {
      if(not used[i] and row_norm2[i] > best_norm)
      {
        best_norm = row_norm2[i];
        pivot     = i;
      }
    }

    if(pivot == m or best_norm <= tol2)
      break;

    used[pivot] = true;

    std::vector<double> q = rem[pivot];
    // Reorthogonalize against existing basis vectors for full precision
    for(auto const & qk : Q)
    {
      double dot = 0.0;
      for(unsigned int j = 0; j < n; ++j)
        dot += q[j] * qk[j];
      for(unsigned int j = 0; j < n; ++j)
        q[j] -= dot * qk[j];
    }

    double n2 = 0.0;
    for(unsigned int j = 0; j < n; ++j)
      n2 += q[j] * q[j];
    if(n2 <= tol2)
      break;

    double const inv_norm = 1.0 / std::sqrt(n2);
    for(unsigned int j = 0; j < n; ++j)
      q[j] *= inv_norm;

    // Deflate remaining rows
    for(unsigned int i = 0; i < m; ++i)
    {
      if(used[i])
        continue;
      double dot = 0.0;
      for(unsigned int j = 0; j < n; ++j)
        dot += rem[i][j] * q[j];
      double s = 0.0;
      for(unsigned int j = 0; j < n; ++j)
      {
        rem[i][j] -= dot * q[j];
        s += rem[i][j] * rem[i][j];
      }
      row_norm2[i] = s;
    }

    Q.push_back(std::move(q));
  }

  unsigned int const r = Q.size();
  if(r == 0)
  {
    W_hat.reinit(0, n);
    return;
  }

  // If full row rank (no compression), keep W directly.
  if(r == m)
  {
    W_hat = W;
    return;
  }

  // C = W * Q^T  (m x r)
  dealii::FullMatrix<double> C(m, r);
  for(unsigned int i = 0; i < m; ++i)
    for(unsigned int a = 0; a < r; ++a)
    {
      double s = 0.0;
      for(unsigned int j = 0; j < n; ++j)
        s += W(i, j) * Q[a][j];
      C(i, a) = s;
    }

  // G = C^T * C  (r x r, SPD)
  dealii::FullMatrix<double> G(r, r);
  C.Tmmult(G, C);
  for(unsigned int a = 0; a < r; ++a)
    for(unsigned int b = a + 1; b < r; ++b)
    {
      double const sym = 0.5 * (G(a, b) + G(b, a));
      G(a, b)          = sym;
      G(b, a)          = sym;
    }

  // G = L L^T  =>  R = L^T satisfies R^T R = G, so W_hat = R Q = L^T Q satisfies
  // W_hat^T W_hat = Q^T G Q = W^T W.
  dealii::FullMatrix<double> L(r, r);
  cholesky_lower(G, L);

  W_hat.reinit(r, n);
  for(unsigned int a = 0; a < r; ++a)
    for(unsigned int j = 0; j < n; ++j)
    {
      double s = 0.0;
      for(unsigned int b = a; b < r; ++b)
        s += L(b, a) * Q[b][j];
      W_hat(a, j) = s;
    }
}

/*
 * Exact thin row-space decomposition B = U * R of an unweighted divergence block
 * B (m x n) into U (m x r) with orthonormal columns (U^T U = I_r) and R (r x n),
 * r <= min(m, n), so that for any SPD inverse pressure mass matrix M_inv (m x m),
 *   B^T M_inv B = R^T (U^T M_inv U) R = (L_G^T R)^T (L_G^T R)
 * with G = U^T M_inv U = L_G L_G^T (r x r SPD).
 */
void
decompose_rows_unweighted(dealii::FullMatrix<double> const & B,
                          dealii::FullMatrix<double> &       U,
                          dealii::FullMatrix<double> &       R)
{
  unsigned int const m = B.m();
  unsigned int const n = B.n();

  if(m == 0 or n == 0)
  {
    U.reinit(m, 0);
    R.reinit(0, n);
    return;
  }

  std::vector<std::vector<double>> rem(m, std::vector<double>(n));
  std::vector<double>              row_norm2(m, 0.0);
  double                           max_norm2 = 0.0;
  for(unsigned int i = 0; i < m; ++i)
  {
    double s = 0.0;
    for(unsigned int j = 0; j < n; ++j)
    {
      double const val = B(i, j);
      rem[i][j]        = val;
      s += val * val;
    }
    row_norm2[i] = s;
    max_norm2    = std::max(max_norm2, s);
  }

  if(max_norm2 <= 1.e-30)
  {
    U.reinit(m, 0);
    R.reinit(0, n);
    return;
  }

  double const tol2 = 1.e-24 * max_norm2;

  std::vector<std::vector<double>> Q;
  std::vector<bool>                used(m, false);
  unsigned int const               max_r = std::min(m, n);

  for(unsigned int step = 0; step < max_r; ++step)
  {
    unsigned int pivot     = m;
    double       best_norm = -1.0;
    for(unsigned int i = 0; i < m; ++i)
    {
      if(not used[i] and row_norm2[i] > best_norm)
      {
        best_norm = row_norm2[i];
        pivot     = i;
      }
    }

    if(pivot == m or best_norm <= tol2)
      break;

    used[pivot] = true;

    std::vector<double> q = rem[pivot];
    for(auto const & qk : Q)
    {
      double dot = 0.0;
      for(unsigned int j = 0; j < n; ++j)
        dot += q[j] * qk[j];
      for(unsigned int j = 0; j < n; ++j)
        q[j] -= dot * qk[j];
    }

    double n2 = 0.0;
    for(unsigned int j = 0; j < n; ++j)
      n2 += q[j] * q[j];
    if(n2 <= tol2)
      break;

    double const inv_norm = 1.0 / std::sqrt(n2);
    for(unsigned int j = 0; j < n; ++j)
      q[j] *= inv_norm;

    for(unsigned int i = 0; i < m; ++i)
    {
      if(used[i])
        continue;
      double dot = 0.0;
      for(unsigned int j = 0; j < n; ++j)
        dot += rem[i][j] * q[j];
      double s = 0.0;
      for(unsigned int j = 0; j < n; ++j)
      {
        rem[i][j] -= dot * q[j];
        s += rem[i][j] * rem[i][j];
      }
      row_norm2[i] = s;
    }

    Q.push_back(std::move(q));
  }

  unsigned int const r = Q.size();
  if(r == 0)
  {
    U.reinit(m, 0);
    R.reinit(0, n);
    return;
  }

  if(r == m)
  {
    U.reinit(m, m);
    U = 0.0;
    for(unsigned int i = 0; i < m; ++i)
      U(i, i) = 1.0;
    R = B;
    return;
  }

  // C = B * Q^T  (m x r), full column rank r
  dealii::FullMatrix<double> C(m, r);
  for(unsigned int i = 0; i < m; ++i)
    for(unsigned int a = 0; a < r; ++a)
    {
      double s = 0.0;
      for(unsigned int j = 0; j < n; ++j)
        s += B(i, j) * Q[a][j];
      C(i, a) = s;
    }

  // G0 = C^T * C = L0 * L0^T  (r x r SPD)
  dealii::FullMatrix<double> G0(r, r);
  C.Tmmult(G0, C);
  for(unsigned int a = 0; a < r; ++a)
    for(unsigned int b = a + 1; b < r; ++b)
    {
      double const sym = 0.5 * (G0(a, b) + G0(b, a));
      G0(a, b)         = sym;
      G0(b, a)         = sym;
    }

  dealii::FullMatrix<double> L0(r, r);
  cholesky_lower(G0, L0);

  // Orthonormalize columns: U = C * L0^{-T}  =>  U * L0^T = C, U^T U = I_r
  U.reinit(m, r);
  for(unsigned int i = 0; i < m; ++i)
    for(unsigned int a = 0; a < r; ++a)
    {
      double sum = C(i, a);
      for(unsigned int b = 0; b < a; ++b)
        sum -= U(i, b) * L0(a, b);
      U(i, a) = sum / L0(a, a);
    }

  // R = L0^T * Q  (r x n)  =>  U * R = C * Q = B
  R.reinit(r, n);
  for(unsigned int a = 0; a < r; ++a)
    for(unsigned int j = 0; j < n; ++j)
    {
      double s = 0.0;
      for(unsigned int b = a; b < r; ++b)
        s += L0(b, a) * Q[b][j];
      R(a, j) = s;
    }
}

/*
 * Entries of the columns [begin, end) of a matrix, row by row
 */
std::vector<double>
flatten(dealii::FullMatrix<double> const & matrix, unsigned int const begin, unsigned int const end)
{
  std::vector<double> values;
  values.reserve(std::size_t(matrix.m()) * (end - begin));
  for(unsigned int i = 0; i < matrix.m(); ++i)
    for(unsigned int j = begin; j < end; ++j)
      values.push_back(matrix(i, j));
  return values;
}

/*
 * Exchange of matrices whose sizes are known to the receiver
 */
void
append_matrix(std::vector<double> & buffer, dealii::FullMatrix<double> const & matrix)
{
  std::vector<double> const values = flatten(matrix, 0, matrix.n());
  buffer.insert(buffer.end(), values.begin(), values.end());
}

void
extract_matrix(dealii::FullMatrix<double> & matrix,
               unsigned int const           m,
               unsigned int const           n,
               std::vector<double> const &  buffer,
               std::size_t &                position)
{
  AssertIndexRange(position + std::size_t(m) * n, buffer.size() + 1);
  matrix.reinit(m, n);
  matrix.fill(buffer.data() + position);
  position += std::size_t(m) * n;
}

void
pack_upper_cholesky_transpose(dealii::FullMatrix<double> const & L, std::vector<double> & packed)
{
  unsigned int const r = L.m();
  packed.resize((r * (r + 1)) / 2);
  unsigned int idx = 0;
  for(unsigned int a = 0; a < r; ++a)
    for(unsigned int b = a; b < r; ++b)
      packed[idx++] = L(b, a);
}

struct CompressedRowRecord
{
  dealii::types::global_dof_index global_patch_id     = 0;
  dealii::CellId::binary_type     Q_id                = {};
  unsigned int                    n_rows              = 0;
  unsigned int                    n_rows_uncompressed = 0;

  // Pairs of (velocity cell CellId binary, flattened row-major matrix n_rows x n_u).
  std::vector<std::pair<dealii::CellId::binary_type, std::vector<double>>> cell_blocks;

  template<class Archive>
  void
  serialize(Archive & ar, unsigned int const /*version*/)
  {
    ar & global_patch_id;
    ar & Q_id;
    ar & n_rows;
    ar & n_rows_uncompressed;
    ar & cell_blocks;
  }
};
} // namespace

template<int dim, typename Number>
AugmentedMomentumOperator<dim, Number>::AugmentedMomentumOperator()
#ifdef DEAL_II_WITH_TRILINOS
  : augmented_matrix_initialized(false)
#endif
#ifdef DEAL_II_WITH_PETSC
#  ifdef DEAL_II_WITH_TRILINOS
    ,
    petsc_augmented_matrix_initialized(false)
#  else
  : petsc_augmented_matrix_initialized(false)
#  endif
#endif
{
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &    matrix_free,
  dealii::AffineConstraints<Number> const &  affine_constraints,
  MomentumOperatorData<dim> const &          momentum_data,
  AugmentedMomentumOperatorData<dim> const & augmentation_data_in,
  dealii::Mapping<dim> const &               mapping)
{
  Base::initialize(matrix_free, affine_constraints, momentum_data, mapping);

  AssertThrow(
    this->is_dg,
    dealii::ExcMessage(
      "AugmentedMomentumOperator is only implemented for discontinuous velocity spaces."));
  AssertThrow(
    this->get_level() == dealii::numbers::invalid_unsigned_int,
    dealii::ExcMessage(
      "AugmentedMomentumOperator is only implemented on active meshes (pure p-multigrid)."));

  augmentation_data = augmentation_data_in;

  dealii::FiniteElement<dim> const & fe_p =
    matrix_free.get_dof_handler(augmentation_data.dof_index_pressure).get_fe();
  AssertThrow(fe_p.conforms(dealii::FiniteElementData<dim>::L2),
              dealii::ExcMessage(
                "AugmentedMomentumOperator requires a discontinuous pressure space."));
  AssertThrow(
    not matrix_free.get_dof_handler(this->get_dof_index()).get_triangulation().has_hanging_nodes(),
    dealii::ExcMessage("AugmentedMomentumOperator does not support meshes with hanging nodes."));

  DivergenceOperatorData<dim> div_data = augmentation_data.divergence_data;
  div_data.dof_index_velocity          = this->get_dof_index();
  div_data.dof_index_pressure          = augmentation_data.dof_index_pressure;
  div_data.quad_index                  = augmentation_data.quad_index_velocity;
  divergence_operator.initialize(matrix_free, div_data);

  GradientOperatorData<dim> grad_data = augmentation_data.gradient_data;
  grad_data.dof_index_velocity        = this->get_dof_index();
  grad_data.dof_index_pressure        = augmentation_data.dof_index_pressure;
  grad_data.quad_index                = augmentation_data.quad_index_velocity;
  gradient_operator.initialize(matrix_free, grad_data);

  InverseMassOperatorData<Number> inv_mass_data;
  inv_mass_data.dof_index  = augmentation_data.dof_index_pressure;
  inv_mass_data.quad_index = augmentation_data.quad_index_pressure;
  inv_mass_data.parameters = augmentation_data.inverse_mass_parameters;
  if(augmentation_data.use_variable_viscosity_weighting)
  {
    AssertThrow(this->get_viscous_kernel() != nullptr and
                  this->get_viscous_kernel()->get_data().viscosity_is_variable,
                dealii::ExcMessage(
                  "Variable-viscosity augmentation weighting requires variable viscosity in "
                  "ViscousKernel."));
    inv_mass_data.quad_index                     = this->get_quad_index();
    inv_mass_data.parameters.implementation_type = InverseMassType::BlockMatrices;
    inv_mass_data.coefficient_is_variable        = true;
    inv_mass_data.consider_inverse_coefficient   = true;
    inv_mass_data.variable_coefficients = this->get_viscous_kernel()->get_viscosity_coefficients();
  }
  inverse_mass_pressure.initialize(matrix_free, inv_mass_data);

  matrix_free.initialize_dof_vector(tmp_pressure, augmentation_data.dof_index_pressure);
  matrix_free.initialize_dof_vector(tmp_pressure_2, augmentation_data.dof_index_pressure);
  this->initialize_dof_vector(tmp_velocity);

  // Sparse augmented matrices are built lazily on demand (coarse direct solver
  // or VertexPatchSolver::Direct) so fine levels using matrix-free Woodbury
  // patches never assemble any global sparse matrix.
#ifdef DEAL_II_WITH_TRILINOS
  augmented_matrix_initialized = false;
#endif
#ifdef DEAL_II_WITH_PETSC
  petsc_augmented_matrix_initialized = false;
#endif
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::update_after_grid_motion()
{
  Base::update_after_grid_motion();
  inverse_mass_pressure.update();
  ++geometry_version;
#ifdef DEAL_II_WITH_TRILINOS
  augmented_matrix_initialized = false;
#endif
#ifdef DEAL_II_WITH_PETSC
  petsc_augmented_matrix_initialized = false;
#endif
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::update_viscosity(VectorType const & velocity) const
{
  Base::update_viscosity(velocity);
  if(augmentation_data.use_variable_viscosity_weighting)
  {
    inverse_mass_pressure.update();
#ifdef DEAL_II_WITH_TRILINOS
    augmented_matrix_initialized = false;
#endif
#ifdef DEAL_II_WITH_PETSC
    petsc_augmented_matrix_initialized = false;
#endif
  }
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::add_augmentation(VectorType &       dst,
                                                         VectorType const & src) const
{
  if(augmentation_data.gamma == 0.0)
    return;

  // B = -D (D = divergence_operator), and the homogeneous gradient_operator is
  // B^T = -D^T, so +gamma B^T M_p^{-1} B src = -gamma G_hom M_p^{-1} D src.
  divergence_operator.apply(tmp_pressure, src);
  inverse_mass_pressure.apply(tmp_pressure_2, tmp_pressure);
  gradient_operator.apply(tmp_velocity, tmp_pressure_2);
  dst.add(Number(-augmentation_data.gamma), tmp_velocity);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply_augmentation(VectorType &       dst,
                                                           VectorType const & src,
                                                           Number const       scale) const
{
  dst = 0.0;
  if(augmentation_data.gamma == 0.0 or scale == Number(0.0))
    return;

  divergence_operator.apply(tmp_pressure, src);
  inverse_mass_pressure.apply(tmp_pressure_2, tmp_pressure);
  gradient_operator.apply(tmp_velocity, tmp_pressure_2);
  dst.equ(Number(-augmentation_data.gamma) * scale, tmp_velocity);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply(VectorType & dst, VectorType const & src) const
{
  Base::apply(dst, src);
  add_augmentation(dst, src);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply_add(VectorType & dst, VectorType const & src) const
{
  Base::apply_add(dst, src);
  add_augmentation(dst, src);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply_before_after(
  VectorType &                                                        dst,
  VectorType const &                                                  src,
  std::function<void(const unsigned int, const unsigned int)> const & before,
  std::function<void(const unsigned int, const unsigned int)> const & after) const
{
  unsigned int const n_local =
    this->get_matrix_free().get_vector_partitioner(this->get_dof_index())->locally_owned_size();
  if(n_local > 0)
    before(0, n_local);

  this->apply(dst, src);

  if(n_local > 0)
    after(0, n_local);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::add_diagonal(VectorType &) const
{
  AssertThrow(false,
              dealii::ExcMessage("Diagonal is not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::initialize_block_diagonal_preconditioner(bool const) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Block-diagonal preconditioner is not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::update_block_diagonal_preconditioner() const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Block-diagonal preconditioner is not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply_inverse_block_diagonal(VectorType &,
                                                                     VectorType const &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Block-diagonal preconditioner is not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::apply_patch_operator(
  BlockVectorType &,
  BlockVectorType const &,
  Schwarz::PatchLayout<dim, Number> const &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Batched matrix-free patch operator is not implemented for "
                "AugmentedMomentumOperator; use VertexPatchSolver::Woodbury or Direct."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_cell_quadratic_forms(
  unsigned int const,
  std::vector<LocalVector> const &,
  LocalVector &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Quadratic forms are not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_inner_face_quadratic_forms(
  unsigned int const,
  std::vector<LocalVector> const &,
  std::vector<LocalVector> const &,
  LocalVector &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Quadratic forms are not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_boundary_face_quadratic_forms(
  unsigned int const,
  std::vector<LocalVector> const &,
  LocalVector &) const
{
  AssertThrow(false,
              dealii::ExcMessage(
                "Quadratic forms are not implemented for AugmentedMomentumOperator."));
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::add_additional_sparsity(
  dealii::DynamicSparsityPattern & dsp) const
{
  dealii::DoFHandler<dim> const & dof_handler_u =
    this->get_matrix_free().get_dof_handler(this->get_dof_index());

  std::vector<dealii::types::global_dof_index> cell_dofs;
  std::vector<dealii::types::global_dof_index> clique_dofs;

  for(auto const & cell : dof_handler_u.active_cell_iterators())
  {
    if(not cell->is_locally_owned())
      continue;

    clique_dofs.clear();
    cell_dofs.resize(cell->get_fe().n_dofs_per_cell());
    cell->get_dof_indices(cell_dofs);
    clique_dofs.insert(clique_dofs.end(), cell_dofs.begin(), cell_dofs.end());

    for(unsigned int const f : cell->face_indices())
    {
      if(not cell->at_boundary(f))
      {
        auto const neighbor = cell->neighbor(f);
        Assert(not neighbor->has_children(), dealii::ExcNotImplemented());
        cell_dofs.resize(neighbor->get_fe().n_dofs_per_cell());
        neighbor->get_dof_indices(cell_dofs);
        clique_dofs.insert(clique_dofs.end(), cell_dofs.begin(), cell_dofs.end());
      }
    }

    std::sort(clique_dofs.begin(), clique_dofs.end());
    clique_dofs.erase(std::unique(clique_dofs.begin(), clique_dofs.end()), clique_dofs.end());

    for(auto const row : clique_dofs)
      dsp.add_entries(row, clique_dofs.begin(), clique_dofs.end());
  }
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_local_inverse_mass_only(
  std::vector<bool> &                       cell_valid,
  std::vector<dealii::FullMatrix<double>> & M_inv) const
{
  dealii::MatrixFree<dim, Number> const & matrix_free = this->get_matrix_free();
  unsigned int const                      dof_index_p = augmentation_data.dof_index_pressure;
  unsigned int const                      quad_div    = augmentation_data.quad_index_velocity;
  unsigned int const quad_p = augmentation_data.use_variable_viscosity_weighting ?
                                this->get_quad_index() :
                                augmentation_data.quad_index_pressure;

  constexpr unsigned int n_lanes   = dealii::VectorizedArray<Number>::size();
  unsigned int const     n_batches = matrix_free.n_cell_batches();
  unsigned int const     n_cells   = n_batches * n_lanes;

  cell_valid.assign(n_cells, false);
  for(unsigned int batch = 0; batch < n_batches; ++batch)
  {
    unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
    for(unsigned int v = 0; v < n_filled; ++v)
      cell_valid[batch * n_lanes + v] = true;
  }

  dealii::DoFHandler<dim> const & dof_handler_p = matrix_free.get_dof_handler(dof_index_p);
  for(unsigned int i = 0; i < dof_handler_p.get_fe_collection().size(); ++i)
  {
    std::vector<unsigned int> const & lex_p_div =
      matrix_free.get_shape_info(dof_index_p, quad_div, 0, i, i).lexicographic_numbering;
    std::vector<unsigned int> const & lex_p_mass =
      matrix_free.get_shape_info(dof_index_p, quad_p, 0, i, i).lexicographic_numbering;
    Assert(lex_p_div == lex_p_mass, dealii::ExcInternalError());
    (void)lex_p_div;
    (void)lex_p_mass;
  }

  M_inv.clear();
  M_inv.resize(n_cells);
  for(unsigned int Q = 0; Q < n_cells; ++Q)
    if(cell_valid[Q])
    {
      unsigned int const batch    = Q / n_lanes;
      unsigned int const n_p_cell = matrix_free.get_dofs_per_cell(
        dof_index_p, matrix_free.get_cell_active_fe_index({batch, batch + 1}, dof_index_p));
      M_inv[Q].reinit(n_p_cell, n_p_cell);
    }

  CellIntegratorMixed<dim, 1, Number> pressure_mass_mixed(matrix_free, dof_index_p, quad_p);
  unsigned int const max_n_p_cell = dof_handler_p.get_fe_collection().max_dofs_per_cell();
  for(unsigned int j = 0; j < max_n_p_cell; ++j)
  {
    tmp_pressure = 0.0;
    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      pressure_mass_mixed.reinit(batch);
      CellIntegrator<dim, 1, Number> & pressure_mass = pressure_mass_mixed.get();
      for(unsigned int i = 0; i < pressure_mass.dofs_per_cell; ++i)
        pressure_mass.begin_dof_values()[i] = (i == j) ?
                                                dealii::make_vectorized_array<Number>(1.0) :
                                                dealii::make_vectorized_array<Number>(0.0);
      pressure_mass.set_dof_values(tmp_pressure);
    }

    inverse_mass_pressure.apply(tmp_pressure_2, tmp_pressure);

    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
      pressure_mass_mixed.reinit(batch);
      CellIntegrator<dim, 1, Number> & pressure_mass = pressure_mass_mixed.get();
      if(j >= pressure_mass.dofs_per_cell)
        continue;
      pressure_mass.read_dof_values(tmp_pressure_2);
      for(unsigned int v = 0; v < n_filled; ++v)
      {
        unsigned int const Q = batch * n_lanes + v;
        for(unsigned int i = 0; i < pressure_mass.dofs_per_cell; ++i)
          M_inv[Q](i, j) = double(pressure_mass.begin_dof_values()[i][v]);
      }
    }
  }

  for(unsigned int Q = 0; Q < n_cells; ++Q)
    if(cell_valid[Q])
      for(unsigned int i = 0; i < M_inv[Q].m(); ++i)
        for(unsigned int j = i + 1; j < M_inv[Q].m(); ++j)
        {
          double const sym = 0.5 * (M_inv[Q](i, j) + M_inv[Q](j, i));
          M_inv[Q](i, j)   = sym;
          M_inv[Q](j, i)   = sym;
        }
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_local_divergence_only(
  std::vector<bool> &                                                             cell_valid,
  std::vector<std::vector<std::pair<unsigned int, dealii::FullMatrix<double>>>> & B_Q) const
{
  dealii::MatrixFree<dim, Number> const & matrix_free = this->get_matrix_free();
  unsigned int const                      dof_index_u = this->get_dof_index();
  unsigned int const                      dof_index_p = augmentation_data.dof_index_pressure;
  unsigned int const                      quad_div    = augmentation_data.quad_index_velocity;

  constexpr unsigned int n_lanes   = dealii::VectorizedArray<Number>::size();
  unsigned int const     n_batches = matrix_free.n_cell_batches();
  unsigned int const     n_cells   = n_batches * n_lanes;

  auto const get_n_dofs = [&](unsigned int const slot, unsigned int const dof_index) {
    unsigned int const batch = slot / n_lanes;
    return matrix_free.get_dofs_per_cell(dof_index,
                                         matrix_free.get_cell_active_fe_index({batch, batch + 1},
                                                                              dof_index));
  };

  cell_valid.assign(n_cells, false);
  B_Q.clear();
  B_Q.resize(n_cells);
  for(unsigned int batch = 0; batch < n_batches; ++batch)
  {
    unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
    for(unsigned int v = 0; v < n_filled; ++v)
    {
      unsigned int const Q = batch * n_lanes + v;
      cell_valid[Q]        = true;
      B_Q[Q].emplace_back(Q,
                          dealii::FullMatrix<double>(get_n_dofs(Q, dof_index_p),
                                                     get_n_dofs(Q, dof_index_u)));
    }
  }

  auto get_or_add_block = [&](unsigned int const Q,
                              unsigned int const u_slot) -> dealii::FullMatrix<double> & {
    for(auto & entry : B_Q[Q])
      if(entry.first == u_slot)
        return entry.second;
    B_Q[Q].emplace_back(u_slot,
                        dealii::FullMatrix<double>(get_n_dofs(Q, dof_index_p),
                                                   get_n_dofs(u_slot, dof_index_u)));
    return B_Q[Q].back().second;
  };

  // 3) Volume integrals of DivergenceOperator on locally owned cells.
  DivergenceOperatorData<dim> const & div_data = divergence_operator.get_operator_data();
  {
    CellIntegratorMixed<dim, dim, Number> velocity_mixed(matrix_free, dof_index_u, quad_div);
    CellIntegratorMixed<dim, 1, Number>   pressure_mixed(matrix_free, dof_index_p, quad_div);

    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
      pressure_mixed.reinit(batch);
      CellIntegrator<dim, 1, Number> & pressure = pressure_mixed.get();
      velocity_mixed.reinit(batch);
      CellIntegrator<dim, dim, Number> & velocity = velocity_mixed.get();

      for(unsigned int j = 0; j < velocity.dofs_per_cell; ++j)
      {
        for(unsigned int i = 0; i < velocity.dofs_per_cell; ++i)
          velocity.begin_dof_values()[i] = (i == j) ? dealii::make_vectorized_array<Number>(1.0) :
                                                      dealii::make_vectorized_array<Number>(0.0);

        if(div_data.integration_by_parts and
           div_data.formulation == FormulationVelocityDivergenceTerm::Weak)
        {
          velocity.evaluate(dealii::EvaluationFlags::values);
          divergence_operator.do_cell_integral_weak(pressure, velocity);
          pressure.integrate(dealii::EvaluationFlags::gradients);
        }
        else
        {
          velocity.evaluate(dealii::EvaluationFlags::gradients);
          divergence_operator.do_cell_integral_strong(pressure, velocity);
          pressure.integrate(dealii::EvaluationFlags::values);
        }

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const           Q     = batch * n_lanes + v;
          dealii::FullMatrix<double> & block = B_Q[Q][0].second;
          for(unsigned int i = 0; i < pressure.dofs_per_cell; ++i)
            block(i, j) += double(pressure.begin_dof_values()[i][v]);
        }
      }
    }
  }

  // 4) Interior (including ghost interior faces of locally owned cells) and
  //    homogeneous boundary face integrals of DivergenceOperator.
  if(div_data.integration_by_parts)
  {
    unsigned int const n_inner       = matrix_free.n_inner_face_batches();
    unsigned int const n_boundary    = matrix_free.n_boundary_face_batches();
    unsigned int const n_ghost_inner = matrix_free.n_ghost_inner_face_batches();

    FaceIntegratorMixed<dim, dim, Number> velocity_m_mixed(matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           quad_div);
    FaceIntegratorMixed<dim, dim, Number> velocity_p_mixed(matrix_free,
                                                           false,
                                                           dof_index_u,
                                                           quad_div);
    FaceIntegratorMixed<dim, 1, Number> pressure_m_mixed(matrix_free, true, dof_index_p, quad_div);
    FaceIntegratorMixed<dim, 1, Number> pressure_p_mixed(matrix_free, false, dof_index_p, quad_div);

    auto process_inner_face_range = [&](unsigned int const begin_face,
                                        unsigned int const end_face) {
      for(unsigned int face = begin_face; face < end_face; ++face)
      {
        unsigned int const n_filled  = matrix_free.n_active_entries_per_face_batch(face);
        auto const &       face_info = matrix_free.get_face_info(face);

        pressure_m_mixed.reinit(face);
        FaceIntegrator<dim, 1, Number> & pressure_m = pressure_m_mixed.get();
        pressure_p_mixed.reinit(face);
        FaceIntegrator<dim, 1, Number> & pressure_p = pressure_p_mixed.get();
        velocity_m_mixed.reinit(face);
        FaceIntegrator<dim, dim, Number> & velocity_m = velocity_m_mixed.get();
        velocity_p_mixed.reinit(face);
        FaceIntegrator<dim, dim, Number> & velocity_p = velocity_p_mixed.get();

        // unit basis vectors on interior velocity cell c_m
        for(unsigned int i = 0; i < velocity_p.dofs_per_cell; ++i)
          velocity_p.begin_dof_values()[i] = dealii::make_vectorized_array<Number>(0.0);
        velocity_p.evaluate(dealii::EvaluationFlags::values);

        for(unsigned int j = 0; j < velocity_m.dofs_per_cell; ++j)
        {
          for(unsigned int i = 0; i < velocity_m.dofs_per_cell; ++i)
            velocity_m.begin_dof_values()[i] = (i == j) ?
                                                 dealii::make_vectorized_array<Number>(1.0) :
                                                 dealii::make_vectorized_array<Number>(0.0);
          velocity_m.evaluate(dealii::EvaluationFlags::values);

          divergence_operator.do_face_integral(velocity_m, velocity_p, pressure_m, pressure_p);

          pressure_m.integrate(dealii::EvaluationFlags::values);
          pressure_p.integrate(dealii::EvaluationFlags::values);

          for(unsigned int v = 0; v < n_filled; ++v)
          {
            unsigned int const c_m = face_info.cells_interior[v];
            unsigned int const c_p = face_info.cells_exterior[v];

            if(c_m < n_cells)
            {
              Assert(cell_valid[c_m], dealii::ExcInternalError());
              dealii::FullMatrix<double> & block = get_or_add_block(c_m, c_m);
              for(unsigned int i = 0; i < pressure_m.dofs_per_cell; ++i)
                block(i, j) += double(pressure_m.begin_dof_values()[i][v]);
            }
            if(c_p < n_cells)
            {
              Assert(cell_valid[c_p], dealii::ExcInternalError());
              dealii::FullMatrix<double> & block = get_or_add_block(c_p, c_m);
              for(unsigned int i = 0; i < pressure_p.dofs_per_cell; ++i)
                block(i, j) += double(pressure_p.begin_dof_values()[i][v]);
            }
          }
        }

        // unit basis vectors on exterior velocity cell c_p
        for(unsigned int i = 0; i < velocity_m.dofs_per_cell; ++i)
          velocity_m.begin_dof_values()[i] = dealii::make_vectorized_array<Number>(0.0);
        velocity_m.evaluate(dealii::EvaluationFlags::values);

        for(unsigned int j = 0; j < velocity_p.dofs_per_cell; ++j)
        {
          for(unsigned int i = 0; i < velocity_p.dofs_per_cell; ++i)
            velocity_p.begin_dof_values()[i] = (i == j) ?
                                                 dealii::make_vectorized_array<Number>(1.0) :
                                                 dealii::make_vectorized_array<Number>(0.0);
          velocity_p.evaluate(dealii::EvaluationFlags::values);

          divergence_operator.do_face_integral(velocity_m, velocity_p, pressure_m, pressure_p);

          pressure_m.integrate(dealii::EvaluationFlags::values);
          pressure_p.integrate(dealii::EvaluationFlags::values);

          for(unsigned int v = 0; v < n_filled; ++v)
          {
            unsigned int const c_m = face_info.cells_interior[v];
            unsigned int const c_p = face_info.cells_exterior[v];

            if(c_m < n_cells)
            {
              Assert(cell_valid[c_m], dealii::ExcInternalError());
              dealii::FullMatrix<double> & block = get_or_add_block(c_m, c_p);
              for(unsigned int i = 0; i < pressure_m.dofs_per_cell; ++i)
                block(i, j) += double(pressure_m.begin_dof_values()[i][v]);
            }
            if(c_p < n_cells)
            {
              Assert(cell_valid[c_p], dealii::ExcInternalError());
              dealii::FullMatrix<double> & block = get_or_add_block(c_p, c_p);
              for(unsigned int i = 0; i < pressure_p.dofs_per_cell; ++i)
                block(i, j) += double(pressure_p.begin_dof_values()[i][v]);
            }
          }
        }
      }
    };

    process_inner_face_range(0, n_inner);
    process_inner_face_range(n_inner + n_boundary, n_inner + n_boundary + n_ghost_inner);

    // homogeneous boundary faces
    for(unsigned int face = n_inner; face < n_inner + n_boundary; ++face)
    {
      unsigned int const n_filled  = matrix_free.n_active_entries_per_face_batch(face);
      auto const &       face_info = matrix_free.get_face_info(face);
      auto const         bid       = matrix_free.get_boundary_id(face);

      pressure_m_mixed.reinit(face);
      FaceIntegrator<dim, 1, Number> & pressure_m = pressure_m_mixed.get();
      velocity_m_mixed.reinit(face);
      FaceIntegrator<dim, dim, Number> & velocity_m = velocity_m_mixed.get();

      for(unsigned int j = 0; j < velocity_m.dofs_per_cell; ++j)
      {
        for(unsigned int i = 0; i < velocity_m.dofs_per_cell; ++i)
          velocity_m.begin_dof_values()[i] = (i == j) ? dealii::make_vectorized_array<Number>(1.0) :
                                                        dealii::make_vectorized_array<Number>(0.0);
        velocity_m.evaluate(dealii::EvaluationFlags::values);

        divergence_operator.do_boundary_integral(velocity_m,
                                                 pressure_m,
                                                 OperatorType::homogeneous,
                                                 bid);

        pressure_m.integrate(dealii::EvaluationFlags::values);

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const           c_m   = face_info.cells_interior[v];
          dealii::FullMatrix<double> & block = B_Q[c_m][0].second;
          for(unsigned int i = 0; i < pressure_m.dofs_per_cell; ++i)
            block(i, j) += double(pressure_m.begin_dof_values()[i][v]);
        }
      }
    }
  }
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_local_divergence_and_inverse_mass(
  std::vector<bool> &                                                             cell_valid,
  std::vector<dealii::FullMatrix<double>> &                                       M_inv,
  std::vector<std::vector<std::pair<unsigned int, dealii::FullMatrix<double>>>> & B_Q) const
{
  compute_local_inverse_mass_only(cell_valid, M_inv);
  compute_local_divergence_only(cell_valid, B_Q);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::for_each_divergence_block(
  std::function<void(typename dealii::DoFHandler<dim>::active_cell_iterator const &,
                     typename dealii::DoFHandler<dim>::active_cell_iterator const &,
                     dealii::FullMatrix<double> const &)> const & function) const
{
  dealii::MatrixFree<dim, Number> const & matrix_free = this->get_matrix_free();
  unsigned int const                      dof_index_u = this->get_dof_index();
  unsigned int const                      quad_div    = augmentation_data.quad_index_velocity;
  constexpr unsigned int                  n_lanes     = dealii::VectorizedArray<Number>::size();

  std::vector<bool>                                                             cell_valid;
  std::vector<std::vector<std::pair<unsigned int, dealii::FullMatrix<double>>>> B_Q;
  compute_local_divergence_only(cell_valid, B_Q);

  dealii::FullMatrix<double> matrix;
  for(unsigned int Q = 0; Q < B_Q.size(); ++Q)
    for(auto const & [c, block] : B_Q[Q])
    {
      unsigned int const batch = c / n_lanes;
      unsigned int const fe_index =
        matrix_free.get_cell_active_fe_index({batch, batch + 1}, dof_index_u);
      std::vector<unsigned int> const & lex_u =
        matrix_free.get_shape_info(dof_index_u, quad_div, 0, fe_index, fe_index)
          .lexicographic_numbering;

      matrix.reinit(block.m(), block.n());
      for(unsigned int i = 0; i < block.m(); ++i)
        for(unsigned int j = 0; j < block.n(); ++j)
          matrix(i, lex_u[j]) = block(i, j);

      function(matrix_free.get_cell_iterator(Q / n_lanes, Q % n_lanes, dof_index_u),
               matrix_free.get_cell_iterator(batch, c % n_lanes, dof_index_u),
               matrix);
    }
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::for_each_inverse_mass_matrix(
  std::function<void(typename dealii::DoFHandler<dim>::active_cell_iterator const &,
                     dealii::FullMatrix<double> const &)> const & function) const
{
  constexpr unsigned int n_lanes = dealii::VectorizedArray<Number>::size();

  std::vector<bool>                       cell_valid;
  std::vector<dealii::FullMatrix<double>> M_inv;
  compute_local_inverse_mass_only(cell_valid, M_inv);

  for(unsigned int Q = 0; Q < M_inv.size(); ++Q)
    if(cell_valid[Q])
      function(this->get_matrix_free().get_cell_iterator(Q / n_lanes,
                                                         Q % n_lanes,
                                                         this->get_dof_index()),
               M_inv[Q]);
}

template<int dim, typename Number>
template<typename SparseMatrix>
void
AugmentedMomentumOperator<dim, Number>::assemble_augmented_matrix(
  SparseMatrix &                   matrix,
  dealii::DynamicSparsityPattern & dsp,
  MPI_Comm const &                 mpi_comm) const
{
  dealii::MatrixFree<dim, Number> const & matrix_free = this->get_matrix_free();
  unsigned int const                      dof_index_u = this->get_dof_index();
  unsigned int const                      quad_div    = augmentation_data.quad_index_velocity;

  // The sparsity pattern is shared with the system matrices and must not change in later calls.
  if(dsp.n_rows() == 0)
    this->internal_init_system_matrix(matrix, dsp, mpi_comm);
  matrix = 0.0;

  constexpr unsigned int n_lanes = dealii::VectorizedArray<Number>::size();

  std::vector<bool>                                                             cell_valid;
  std::vector<dealii::FullMatrix<double>>                                       M_inv;
  std::vector<std::vector<std::pair<unsigned int, dealii::FullMatrix<double>>>> B_Q;
  compute_local_divergence_and_inverse_mass(cell_valid, M_inv, B_Q);

  unsigned int const n_cells = cell_valid.size();

  std::vector<dealii::types::global_dof_index> raw_u_dofs;
  std::vector<dealii::types::global_dof_index> global_u_dofs;
  dealii::FullMatrix<double>                   B_dense;
  dealii::FullMatrix<double>                   M_inv_B;
  dealii::FullMatrix<double>                   local_aug;

  for(unsigned int Q = 0; Q < n_cells; ++Q)
  {
    if(not cell_valid[Q])
      continue;

    unsigned int const n_blocks = B_Q[Q].size();
    unsigned int const n_p_cell = M_inv[Q].m();

    unsigned int m_Q = 0;
    for(unsigned int b = 0; b < n_blocks; ++b)
      m_Q += B_Q[Q][b].second.n();

    global_u_dofs.resize(m_Q);
    B_dense.reinit(n_p_cell, m_Q);

    for(unsigned int b = 0, offset = 0; b < n_blocks; offset += B_Q[Q][b].second.n(), ++b)
    {
      unsigned int const u_slot   = B_Q[Q][b].first;
      unsigned int const n_u_cell = B_Q[Q][b].second.n();
      unsigned int const batch    = u_slot / n_lanes;
      unsigned int const fe_index =
        matrix_free.get_cell_active_fe_index({batch, batch + 1}, dof_index_u);

      std::vector<unsigned int> const & lex_u =
        matrix_free.get_shape_info(dof_index_u, quad_div, 0, fe_index, fe_index)
          .lexicographic_numbering;
      AssertDimension(lex_u.size(), n_u_cell);

      auto const cell_it =
        matrix_free.get_cell_iterator(u_slot / n_lanes, u_slot % n_lanes, dof_index_u);
      raw_u_dofs.resize(n_u_cell);
      cell_it->get_dof_indices(raw_u_dofs);
      for(unsigned int j = 0; j < n_u_cell; ++j)
      {
        global_u_dofs[offset + j] = raw_u_dofs[lex_u[j]];
        for(unsigned int i = 0; i < n_p_cell; ++i)
          B_dense(i, offset + j) = B_Q[Q][b].second(i, j);
      }
    }

    M_inv_B.reinit(n_p_cell, m_Q);
    M_inv[Q].mmult(M_inv_B, B_dense);

    local_aug.reinit(m_Q, m_Q);
    B_dense.Tmmult(local_aug, M_inv_B);

    for(unsigned int a = 0; a < m_Q; ++a)
      for(unsigned int b = a + 1; b < m_Q; ++b)
      {
        double const sym = 0.5 * (local_aug(a, b) + local_aug(b, a));
        local_aug(a, b)  = sym;
        local_aug(b, a)  = sym;
      }

    matrix.add(global_u_dofs, local_aug);
  }

  matrix.compress(dealii::VectorOperation::add);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::setup_woodbury_patch_data(
  Schwarz::PatchLayout<dim, Number> const & layout,
  Schwarz::WoodburyPatchSystem<dim> &       system,
  bool const                                need_off_diagonal_faces) const
{
  dealii::MatrixFree<dim, Number> const & matrix_free = this->get_matrix_free();
  unsigned int const                      dof_index_u = this->get_dof_index();
  unsigned int const                      dof_index_p = augmentation_data.dof_index_pressure;
  unsigned int const                      quad_mom    = this->get_quad_index();
  unsigned int const                      quad_div    = augmentation_data.quad_index_velocity;

  dealii::DoFHandler<dim> const & dof_handler_u = matrix_free.get_dof_handler(dof_index_u);
  auto const &                    tria          = dof_handler_u.get_triangulation();
  MPI_Comm const                  mpi_comm      = dof_handler_u.get_mpi_communicator();
  unsigned int const              this_rank = dealii::Utilities::MPI::this_mpi_process(mpi_comm);

  // numbering of the degrees of freedom of the integrators for every type of cell
  std::vector<std::vector<unsigned int>> lex_u;
  for(unsigned int i = 0; i < dof_handler_u.get_fe_collection().size(); ++i)
  {
    lex_u.push_back(
      matrix_free.get_shape_info(dof_index_u, quad_mom, 0, i, i).lexicographic_numbering);
    Assert(lex_u.back() ==
             matrix_free.get_shape_info(dof_index_u, quad_div, 0, i, i).lexicographic_numbering,
           dealii::ExcInternalError());
  }

  // Preserve ablation flags and cumulative timers across full rebuilds.
  bool const         keep_compress     = system.compress_traces;
  bool const         keep_share        = system.share_cell_factors;
  bool const         keep_cache        = system.cache_unweighted_traces;
  double const       prev_t_comp       = system.time_compression;
  double const       prev_t_cell_asm   = system.time_cell_assembly;
  double const       prev_t_comm       = system.time_communication;
  double const       prev_t_cell_fact  = system.time_cell_factorization;
  double const       prev_t_patch_fact = system.time_patch_factorization;
  double const       prev_t_total_upd  = system.time_total_update;
  double const       prev_t_solve_loc  = system.time_solve_local;
  double const       prev_t_solve_comm = system.time_solve_communication;
  unsigned int const prev_n_setups     = system.n_setups;
  unsigned int const prev_n_updates    = system.n_updates;

  system                          = Schwarz::WoodburyPatchSystem<dim>();
  system.compress_traces          = keep_compress;
  system.share_cell_factors       = keep_share;
  system.cache_unweighted_traces  = keep_cache;
  system.time_compression         = prev_t_comp;
  system.time_cell_assembly       = prev_t_cell_asm;
  system.time_communication       = prev_t_comm;
  system.time_cell_factorization  = prev_t_cell_fact;
  system.time_patch_factorization = prev_t_patch_fact;
  system.time_total_update        = prev_t_total_upd;
  system.time_solve_local         = prev_t_solve_loc;
  system.time_solve_communication = prev_t_solve_comm;
  system.gamma                    = augmentation_data.gamma;
  system.geometry_version         = geometry_version;
  system.has_face_schedule        = need_off_diagonal_faces;
  system.refresh_b_hat_on_update  = augmentation_data.use_variable_viscosity_weighting;
  system.n_setups                 = prev_n_setups + 1;
  system.n_updates                = prev_n_updates;

  bool const use_cached_metric_schedule =
    system.refresh_b_hat_on_update and system.cache_unweighted_traces;

  dealii::Timer timer;

  // ---------------------------------------------------------------------------
  // 1) Patch cells, deduplicated active+ghost cell table, and velocity partitioner.
  // ---------------------------------------------------------------------------
  std::vector<std::vector<Schwarz::PatchCell>> const patch_cells     = layout.compute_patch_cells();
  unsigned int const                                 n_owned_patches = patch_cells.size();

  std::map<std::pair<int, int>, unsigned int>         cell_to_idx;
  std::map<dealii::CellId::binary_type, unsigned int> cellid_to_idx;

  std::vector<std::vector<unsigned int>> patch_cell_indices(n_owned_patches);
  for(unsigned int p = 0; p < n_owned_patches; ++p)
  {
    patch_cell_indices[p].reserve(patch_cells[p].size());
    for(Schwarz::PatchCell const & pc : patch_cells[p])
    {
      std::pair<int, int> const key(pc.tria_level, pc.tria_index);
      auto                      it = cell_to_idx.find(key);
      unsigned int              idx;
      if(it == cell_to_idx.end())
      {
        idx              = system.cells.size();
        cell_to_idx[key] = idx;
        typename Schwarz::WoodburyPatchSystem<dim>::CellInfo ci;
        ci.tria_level = pc.tria_level;
        ci.tria_index = pc.tria_index;
        system.cells.push_back(std::move(ci));

        typename dealii::DoFHandler<dim>::cell_iterator cell_it(&tria,
                                                                pc.tria_level,
                                                                pc.tria_index,
                                                                &dof_handler_u);
        cellid_to_idx[cell_it->id().template to_binary<dim>()] = idx;
      }
      else
      {
        idx = it->second;
      }
      patch_cell_indices[p].push_back(idx);
    }
  }

  unsigned int const                                        n_sys_cells = system.cells.size();
  std::vector<std::vector<dealii::types::global_dof_index>> cell_global_dofs(n_sys_cells);
  std::vector<dealii::types::global_dof_index>              raw_dofs;
  std::vector<dealii::types::global_dof_index>              relevant_dofs;

  for(unsigned int c = 0; c < n_sys_cells; ++c)
  {
    typename dealii::DoFHandler<dim>::cell_iterator cell_it(&tria,
                                                            system.cells[c].tria_level,
                                                            system.cells[c].tria_index,
                                                            &dof_handler_u);
    raw_dofs.resize(cell_it->get_fe().n_dofs_per_cell());
    cell_it->get_dof_indices(raw_dofs);
    for(unsigned int const j : lex_u[cell_it->active_fe_index()])
    {
      cell_global_dofs[c].push_back(raw_dofs[j]);
      relevant_dofs.push_back(raw_dofs[j]);
    }
  }

  std::sort(relevant_dofs.begin(), relevant_dofs.end());
  relevant_dofs.erase(std::unique(relevant_dofs.begin(), relevant_dofs.end()), relevant_dofs.end());

  dealii::IndexSet const & locally_owned_dofs = dof_handler_u.locally_owned_dofs();
  dealii::IndexSet         ghost_dofs(locally_owned_dofs.size());
  ghost_dofs.add_indices(relevant_dofs.begin(), relevant_dofs.end());
  ghost_dofs.subtract_set(locally_owned_dofs);

  system.partitioner =
    std::make_shared<dealii::Utilities::MPI::Partitioner>(locally_owned_dofs, ghost_dofs, mpi_comm);

  for(unsigned int c = 0; c < n_sys_cells; ++c)
    for(auto const i : cell_global_dofs[c])
      system.cells[c].dof_local_indices.push_back(system.partitioner->global_to_local(i));

  // ---------------------------------------------------------------------------
  // 2) Static MPI communication schedule for cell diagonal blocks A_c.
  // ---------------------------------------------------------------------------
  std::map<unsigned int, std::vector<dealii::CellId::binary_type>> cell_requests;
  for(unsigned int c = 0; c < n_sys_cells; ++c)
  {
    typename dealii::DoFHandler<dim>::cell_iterator cell_it(&tria,
                                                            system.cells[c].tria_level,
                                                            system.cells[c].tria_index,
                                                            &dof_handler_u);
    unsigned int const                              owner = cell_it->subdomain_id();
    if(owner == this_rank)
    {
      system.local_cell_targets.emplace_back(std::make_pair(system.cells[c].tria_level,
                                                            system.cells[c].tria_index),
                                             c);
    }
    else
    {
      cell_requests[owner].push_back(cell_it->id().template to_binary<dim>());
      system.cell_recv_indices[owner].push_back(c);
    }
  }

  {
    timer.restart();
    auto const received = dealii::Utilities::MPI::some_to_some(mpi_comm, cell_requests);
    system.time_communication += timer.wall_time();
    for(auto const & [dest_rank, ids] : received)
    {
      auto & send_vec = system.cell_send_list[dest_rank];
      send_vec.reserve(ids.size());
      for(auto const & bin_id : ids)
      {
        auto const it = tria.create_cell_iterator(dealii::CellId(bin_id));
        send_vec.emplace_back(it->level(), it->index());
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 3) Optional interior face schedule within patches (for inner patch GMRES).
  // ---------------------------------------------------------------------------
  system.patches.resize(n_owned_patches);
  for(unsigned int p = 0; p < n_owned_patches; ++p)
  {
    system.patches[p].cells.resize(patch_cell_indices[p].size());
    for(unsigned int lc = 0; lc < patch_cell_indices[p].size(); ++lc)
    {
      system.patches[p].cells[lc].cell_index = patch_cell_indices[p][lc];
      system.patches[p].cells[lc].offset     = system.patches[p].n_u;
      system.patches[p].n_u += system.cells[patch_cell_indices[p][lc]].n_u();
    }
  }

  if(need_off_diagonal_faces)
  {
    using FaceKey = std::pair<dealii::CellId::binary_type, dealii::CellId::binary_type>;
    std::map<FaceKey, unsigned int>              face_to_idx;
    std::map<unsigned int, std::vector<FaceKey>> face_requests;
    unsigned int                                 next_face_idx = 0;

    for(unsigned int p = 0; p < n_owned_patches; ++p)
    {
      auto const & p_cells = patch_cell_indices[p];
      for(unsigned int lc_a = 0; lc_a < p_cells.size(); ++lc_a)
      {
        unsigned int const                              ca = p_cells[lc_a];
        typename dealii::DoFHandler<dim>::cell_iterator it_a(&tria,
                                                             system.cells[ca].tria_level,
                                                             system.cells[ca].tria_index,
                                                             &dof_handler_u);
        auto const                                      add_neighbor_face = [&](auto const & nbr) {
          auto const nbr_it = cell_to_idx.find({nbr->level(), nbr->index()});
          if(nbr_it == cell_to_idx.end())
            return;
          unsigned int const cb = nbr_it->second;

          // Find cb in patch p with lc_b > lc_a so each interior face is added once
          unsigned int lc_b = p_cells.size();
          for(unsigned int k = lc_a + 1; k < p_cells.size(); ++k)
            if(p_cells[k] == cb)
            {
              lc_b = k;
              break;
            }
          if(lc_b == p_cells.size())
            return;

          dealii::CellId const id_a = it_a->id();
          dealii::CellId const id_b = nbr->id();
          bool const           fwd  = (id_a < id_b);

          auto const &  it_min = fwd ? it_a : nbr;
          auto const &  it_max = fwd ? nbr : it_a;
          FaceKey const key = {it_min->id().template to_binary<dim>(),
                               it_max->id().template to_binary<dim>()};

          auto         fit = face_to_idx.find(key);
          unsigned int f_idx;
          if(fit == face_to_idx.end())
          {
            f_idx            = next_face_idx++;
            face_to_idx[key] = f_idx;
            system.face_sizes.emplace_back(it_min->get_fe().n_dofs_per_cell(),
                                           it_max->get_fe().n_dofs_per_cell());

            unsigned int const owner = it_min->subdomain_id();
            if(owner == this_rank)
            {
              typename Schwarz::WoodburyPatchSystem<dim>::FaceSendEntry entry;
              entry.tria_level_a = it_min->level();
              entry.tria_index_a = it_min->index();
              entry.tria_level_b = it_max->level();
              entry.tria_index_b = it_max->index();
              system.local_face_targets.emplace_back(entry, f_idx);
            }
            else
            {
              face_requests[owner].push_back(key);
              system.face_recv_indices[owner].push_back(f_idx);
            }
          }
          else
          {
            f_idx = fit->second;
          }

          typename Schwarz::WoodburyPatchSystem<dim>::PatchInteriorFace pif;
          pif.lc_a       = lc_a;
          pif.lc_b       = lc_b;
          pif.face_index = f_idx;
          pif.forward    = fwd;
          system.patches[p].interior_faces.push_back(pif);
        };

        for(unsigned int const f : it_a->face_indices())
        {
          if(it_a->at_boundary(f))
            continue;
          if(it_a->face(f)->has_children())
          {
            for(unsigned int sf = 0; sf < it_a->face(f)->n_children(); ++sf)
              add_neighbor_face(it_a->neighbor_child_on_subface(f, sf));
          }
          else
          {
            add_neighbor_face(it_a->neighbor(f));
          }
        }
      }
    }

    system.n_unique_faces = next_face_idx;

    timer.restart();
    auto const received = dealii::Utilities::MPI::some_to_some(mpi_comm, face_requests);
    system.time_communication += timer.wall_time();
    for(auto const & [dest_rank, keys] : received)
    {
      auto & send_vec = system.face_send_list[dest_rank];
      send_vec.reserve(keys.size());
      for(auto const & key : keys)
      {
        auto const it_a = tria.create_cell_iterator(dealii::CellId(key.first));
        auto const it_b = tria.create_cell_iterator(dealii::CellId(key.second));
        typename Schwarz::WoodburyPatchSystem<dim>::FaceSendEntry entry;
        entry.tria_level_a = it_a->level();
        entry.tria_index_a = it_a->index();
        entry.tria_level_b = it_b->level();
        entry.tria_index_b = it_b->index();
        send_vec.push_back(entry);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 4) Exact face-trace-compressed augmented constraints B_hat_P per patch.
  // ---------------------------------------------------------------------------
  timer.restart();
  std::vector<bool>                                                             cell_valid;
  std::vector<dealii::FullMatrix<double>>                                       M_inv;
  std::vector<std::vector<std::pair<unsigned int, dealii::FullMatrix<double>>>> B_Q;
  if(use_cached_metric_schedule)
    compute_local_divergence_only(cell_valid, B_Q);
  else
    compute_local_divergence_and_inverse_mass(cell_valid, M_inv, B_Q);
  system.time_compression += timer.wall_time();

  constexpr unsigned int n_lanes = dealii::VectorizedArray<Number>::size();
  unsigned int const     n_cells = cell_valid.size();

  // Map every MatrixFree cell slot (owned or ghost) appearing in B_Q to its
  // global patch IDs and CellId binary representation.
  std::map<unsigned int, std::vector<dealii::types::global_dof_index>> slot_patches;
  std::map<unsigned int, dealii::CellId::binary_type>                  slot_cellid;
  std::vector<dealii::types::global_dof_index>                         all_touched_patches;

  std::vector<dealii::types::global_dof_index> patch_dofs_buf(layout.n_copies);
  auto                                         ensure_slot_info = [&](unsigned int const slot) {
    if(slot_patches.find(slot) != slot_patches.end())
      return;
    auto const cell_it = matrix_free.get_cell_iterator(slot / n_lanes, slot % n_lanes, dof_index_u);
    Schwarz::get_dof_indices(layout.dof_handler_patches,
                             layout.on_level,
                             cell_it->level(),
                             cell_it->index(),
                             patch_dofs_buf);
    slot_patches[slot] = patch_dofs_buf;
    slot_cellid[slot] = cell_it->id().template to_binary<dim>();
    all_touched_patches.insert(all_touched_patches.end(),
                               patch_dofs_buf.begin(),
                               patch_dofs_buf.end());
  };

  for(unsigned int Q = 0; Q < n_cells; ++Q)
  {
    if(not cell_valid[Q])
      continue;
    for(auto const & entry : B_Q[Q])
      ensure_slot_info(entry.first);
  }

  std::sort(all_touched_patches.begin(), all_touched_patches.end());
  all_touched_patches.erase(std::unique(all_touched_patches.begin(), all_touched_patches.end()),
                            all_touched_patches.end());

  dealii::IndexSet const & owned_patch_range = layout.patch_partitioner->locally_owned_range();
  dealii::IndexSet         lookup_patches(owned_patch_range.size());
  lookup_patches.add_indices(all_touched_patches.begin(), all_touched_patches.end());
  lookup_patches.compress();

  timer.restart();
  std::vector<unsigned int> const patch_owners_vec =
    dealii::Utilities::MPI::compute_index_owner(owned_patch_range, lookup_patches, mpi_comm);
  system.time_communication += timer.wall_time();

  std::map<dealii::types::global_dof_index, unsigned int> patch_owner;
  {
    unsigned int k = 0;
    for(auto const gp : lookup_patches)
      patch_owner[gp] = patch_owners_vec[k++];
  }

  std::vector<CompressedRowRecord>                         local_records;
  std::map<unsigned int, std::vector<CompressedRowRecord>> remote_records;

  auto dispatch_record =
    [&](CompressedRowRecord && rec, unsigned int const q_slot, unsigned int const basis_idx) {
      unsigned int const owner = patch_owner.at(rec.global_patch_id);
      if(owner == this_rank)
      {
        if(use_cached_metric_schedule)
        {
          typename Schwarz::WoodburyPatchSystem<dim>::LocalMetricCopy lmc;
          lmc.q_slot       = q_slot;
          lmc.basis_index  = basis_idx;
          lmc.target_index = local_records.size();
          system.local_metric_copies.push_back(lmc);
        }
        local_records.push_back(std::move(rec));
      }
      else
      {
        if(use_cached_metric_schedule)
        {
          typename Schwarz::WoodburyPatchSystem<dim>::MetricSendSource mss;
          mss.q_slot      = q_slot;
          mss.basis_index = basis_idx;
          mss.n_rows      = rec.n_rows;
          system.metric_send_list[owner].push_back(mss);
        }
        remote_records[owner].push_back(std::move(rec));
      }
    };

  timer.restart();
  dealii::FullMatrix<double> L_Q;
  dealii::FullMatrix<double> W_hat;
  dealii::FullMatrix<double> U_basis;
  dealii::FullMatrix<double> R_unw;

  for(unsigned int Q = 0; Q < n_cells; ++Q)
  {
    if(not cell_valid[Q])
      continue;

    unsigned int const                      n_blocks = B_Q[Q].size();
    unsigned int const                      n_p_cell = B_Q[Q][0].second.m();
    std::vector<dealii::FullMatrix<double>> W_blocks;
    if(not use_cached_metric_schedule)
    {
      cholesky_lower(M_inv[Q], L_Q);
      W_blocks.resize(n_blocks);
      for(unsigned int b = 0; b < n_blocks; ++b)
      {
        W_blocks[b].reinit(n_p_cell, B_Q[Q][b].second.n());
        L_Q.Tmmult(W_blocks[b], B_Q[Q][b].second);
      }
    }

    auto const &                      P_Q  = slot_patches.at(Q);
    dealii::CellId::binary_type const Q_id = slot_cellid.at(Q);

    // Type 1: patches containing Q (interior pressure cell of patch p).
    for(auto const gp : P_Q)
    {
      CompressedRowRecord rec;
      rec.global_patch_id     = gp;
      rec.Q_id                = Q_id;
      rec.n_rows              = n_p_cell;
      rec.n_rows_uncompressed = n_p_cell;

      for(unsigned int b = 0; b < n_blocks; ++b)
      {
        unsigned int const u_slot = B_Q[Q][b].first;
        auto const &       P_c    = slot_patches.at(u_slot);
        if(std::find(P_c.begin(), P_c.end(), gp) == P_c.end())
          continue;

        auto const & src_mat = use_cached_metric_schedule ? B_Q[Q][b].second : W_blocks[b];
        rec.cell_blocks.emplace_back(slot_cellid.at(u_slot), flatten(src_mat, 0, src_mat.n()));
      }

      if(not rec.cell_blocks.empty())
        dispatch_record(std::move(rec), Q, dealii::numbers::invalid_unsigned_int);
    }

    // Type 2: outer face-neighbor pressure cell Q for patches touching one or
    //         more face neighbors c of Q without containing Q. Group all
    //         neighbor blocks belonging to the same outer patch gp so that
    //         multi-face contact (possible on unstructured/concave simplex
    //         vertex stars) preserves exact cross-cell coupling in
    //         B_Q^T M_Q^{-1} B_Q.
    std::map<dealii::types::global_dof_index, std::vector<unsigned int>> outer_patch_blocks;
    for(unsigned int b = 1; b < n_blocks; ++b)
    {
      unsigned int const u_slot = B_Q[Q][b].first;
      auto const &       P_c    = slot_patches.at(u_slot);
      for(auto const gp : P_c)
        if(std::find(P_Q.begin(), P_Q.end(), gp) == P_Q.end())
          outer_patch_blocks[gp].push_back(b);
    }

    // Cache single-block compressions for the common case where Q touches one cell of gp.
    std::vector<bool>         single_compressed(n_blocks, false);
    std::vector<unsigned int> single_r(n_blocks, 0);
    std::vector<unsigned int> single_basis_idx(n_blocks, dealii::numbers::invalid_unsigned_int);
    std::vector<std::vector<double>> single_flat(n_blocks);

    for(auto const & [gp, block_indices] : outer_patch_blocks)
    {
      if(not system.compress_traces)
      {
        CompressedRowRecord rec;
        rec.global_patch_id     = gp;
        rec.Q_id                = Q_id;
        rec.n_rows              = n_p_cell;
        rec.n_rows_uncompressed = n_p_cell;
        rec.cell_blocks.reserve(block_indices.size());
        for(unsigned int const b : block_indices)
        {
          auto const & src_mat = use_cached_metric_schedule ? B_Q[Q][b].second : W_blocks[b];
          rec.cell_blocks.emplace_back(slot_cellid.at(B_Q[Q][b].first),
                                       flatten(src_mat, 0, src_mat.n()));
        }
        dispatch_record(std::move(rec), Q, dealii::numbers::invalid_unsigned_int);
      }
      else if(block_indices.size() == 1)
      {
        unsigned int const b = block_indices[0];
        if(not single_compressed[b])
        {
          if(use_cached_metric_schedule)
          {
            decompose_rows_unweighted(B_Q[Q][b].second, U_basis, R_unw);
            single_r[b] = R_unw.m();
            if(single_r[b] > 0 and single_r[b] < n_p_cell)
            {
              single_basis_idx[b] = system.owned_trace_bases.size();
              system.owned_trace_bases.push_back(U_basis);
            }
            single_flat[b] = flatten(R_unw, 0, R_unw.n());
          }
          else
          {
            compress_rows_exact(W_blocks[b], W_hat);
            single_r[b]    = W_hat.m();
            single_flat[b] = flatten(W_hat, 0, W_hat.n());
          }
          single_compressed[b] = true;
        }
        if(single_r[b] == 0)
          continue;

        CompressedRowRecord rec;
        rec.global_patch_id     = gp;
        rec.Q_id                = Q_id;
        rec.n_rows              = single_r[b];
        rec.n_rows_uncompressed = n_p_cell;
        rec.cell_blocks.emplace_back(slot_cellid.at(B_Q[Q][b].first), single_flat[b]);
        dispatch_record(std::move(rec), Q, single_basis_idx[b]);
      }
      else
      {
        unsigned int const                 m_blk   = block_indices.size();
        unsigned int                       r       = 0;
        unsigned int                       b_idx   = dealii::numbers::invalid_unsigned_int;
        dealii::FullMatrix<double> const * out_mat = nullptr;

        // first column of every block
        std::vector<unsigned int> offsets(1, 0);
        for(unsigned int const b : block_indices)
          offsets.push_back(offsets.back() + B_Q[Q][b].second.n());

        if(use_cached_metric_schedule)
        {
          dealii::FullMatrix<double> B_concat(n_p_cell, offsets.back());
          for(unsigned int bi = 0; bi < m_blk; ++bi)
          {
            auto const & Bb = B_Q[Q][block_indices[bi]].second;
            for(unsigned int i = 0; i < n_p_cell; ++i)
              for(unsigned int j = 0; j < Bb.n(); ++j)
                B_concat(i, offsets[bi] + j) = Bb(i, j);
          }
          decompose_rows_unweighted(B_concat, U_basis, R_unw);
          r = R_unw.m();
          if(r > 0 and r < n_p_cell)
          {
            b_idx = system.owned_trace_bases.size();
            system.owned_trace_bases.push_back(U_basis);
          }
          out_mat = &R_unw;
        }
        else
        {
          dealii::FullMatrix<double> W_concat(n_p_cell, offsets.back());
          for(unsigned int bi = 0; bi < m_blk; ++bi)
          {
            auto const & Wb = W_blocks[block_indices[bi]];
            for(unsigned int i = 0; i < n_p_cell; ++i)
              for(unsigned int j = 0; j < Wb.n(); ++j)
                W_concat(i, offsets[bi] + j) = Wb(i, j);
          }
          compress_rows_exact(W_concat, W_hat);
          r       = W_hat.m();
          out_mat = &W_hat;
        }

        if(r == 0)
          continue;

        CompressedRowRecord rec;
        rec.global_patch_id     = gp;
        rec.Q_id                = Q_id;
        rec.n_rows              = r;
        rec.n_rows_uncompressed = n_p_cell;
        rec.cell_blocks.reserve(m_blk);
        for(unsigned int bi = 0; bi < m_blk; ++bi)
          rec.cell_blocks.emplace_back(slot_cellid.at(B_Q[Q][block_indices[bi]].first),
                                       flatten(*out_mat, offsets[bi], offsets[bi + 1]));
        dispatch_record(std::move(rec), Q, b_idx);
      }
    }
  }
  system.time_compression += timer.wall_time();

  // Exchange remote compressed row records
  {
    timer.restart();
    auto const received = dealii::Utilities::MPI::some_to_some(mpi_comm, remote_records);
    system.time_communication += timer.wall_time();

    for(auto const & [src_rank, recs] : received)
    {
      if(use_cached_metric_schedule)
      {
        auto & recv_targets = system.metric_recv_targets[src_rank];
        recv_targets.reserve(recs.size());
        for(unsigned int k = 0; k < recs.size(); ++k)
          recv_targets.push_back(local_records.size() + k);
      }
      local_records.insert(local_records.end(), recs.begin(), recs.end());
    }
  }

  timer.restart();
  if(use_cached_metric_schedule)
    system.metric_targets.resize(local_records.size());

  // Group records by local owned patch index
  std::vector<std::vector<CompressedRowRecord const *>> patch_records(n_owned_patches);
  for(auto const & rec : local_records)
  {
    unsigned int const local_p = layout.patch_partitioner->global_to_local(rec.global_patch_id);
    AssertIndexRange(local_p, n_owned_patches);
    patch_records[local_p].push_back(&rec);
  }

  // Sort deterministically per patch by (Q_id, first_cell_id) and pack into B_hat_c
  for(unsigned int p = 0; p < n_owned_patches; ++p)
  {
    auto & recs = patch_records[p];
    std::sort(recs.begin(),
              recs.end(),
              [](CompressedRowRecord const * a, CompressedRowRecord const * b) {
                if(a->Q_id != b->Q_id)
                  return a->Q_id < b->Q_id;
                return a->cell_blocks.front().first < b->cell_blocks.front().first;
              });

    auto & patch = system.patches[p];
    // Map system cell index -> local cell index within patch p
    std::map<unsigned int, unsigned int> sys_cell_to_lc;
    for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
      sys_cell_to_lc[patch.cells[lc].cell_index] = lc;

    // Count rows per local cell
    std::vector<unsigned int> cell_row_counts(patch.cells.size(), 0);
    unsigned int              r_eff = 0;
    for(auto const * rec : recs)
    {
      r_eff += rec->n_rows;
      patch.r_uncompressed += rec->n_rows_uncompressed;
      for(auto const & cb : rec->cell_blocks)
      {
        unsigned int const sys_c = cellid_to_idx.at(cb.first);
        unsigned int const lc    = sys_cell_to_lc.at(sys_c);
        cell_row_counts[lc] += rec->n_rows;
      }
    }

    patch.r_eff = r_eff;
    for(unsigned int lc = 0; lc < patch.cells.size(); ++lc)
    {
      patch.cells[lc].row_indices.clear();
      patch.cells[lc].row_indices.reserve(cell_row_counts[lc]);
      patch.cells[lc].B_hat.reinit(cell_row_counts[lc],
                                   system.cells[patch.cells[lc].cell_index].n_u());
    }

    std::vector<unsigned int> cell_row_cursor(patch.cells.size(), 0);
    unsigned int              row_offset = 0;
    for(auto const * rec : recs)
    {
      typename Schwarz::WoodburyPatchSystem<dim>::MetricRecordTarget * mt = nullptr;
      if(use_cached_metric_schedule)
      {
        unsigned int const t_idx = static_cast<unsigned int>(rec - local_records.data());
        mt                       = &system.metric_targets[t_idx];
        mt->patch_index          = p;
        mt->n_rows               = rec->n_rows;
        mt->cell_targets.clear();
        mt->cell_targets.reserve(rec->cell_blocks.size());
      }

      for(auto const & cb : rec->cell_blocks)
      {
        unsigned int const sys_c    = cellid_to_idx.at(cb.first);
        unsigned int const lc       = sys_cell_to_lc.at(sys_c);
        auto &             pc       = patch.cells[lc];
        unsigned int &     cur      = cell_row_cursor[lc];
        unsigned int const n_u_cell = system.cells[sys_c].n_u();

        for(unsigned int i = 0; i < rec->n_rows; ++i)
          pc.row_indices.push_back(row_offset + i);

        if(use_cached_metric_schedule)
        {
          typename Schwarz::WoodburyPatchSystem<dim>::PatchMetricBlockTarget bt;
          bt.lc         = lc;
          bt.row_cursor = cur;
          bt.R_unweighted.reinit(rec->n_rows, n_u_cell);
          for(unsigned int i = 0; i < rec->n_rows; ++i)
            for(unsigned int j = 0; j < n_u_cell; ++j)
              bt.R_unweighted(i, j) = cb.second[i * n_u_cell + j];
          mt->cell_targets.push_back(std::move(bt));
        }
        else
        {
          for(unsigned int i = 0; i < rec->n_rows; ++i)
            for(unsigned int j = 0; j < n_u_cell; ++j)
              pc.B_hat(cur + i, j) = cb.second[i * n_u_cell + j];
        }
        cur += rec->n_rows;
      }
      row_offset += rec->n_rows;
    }
  }
  system.time_compression += timer.wall_time();
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::refresh_woodbury_b_hat_from_cache(
  Schwarz::WoodburyPatchSystem<dim> &             system,
  std::vector<bool> const &                       cell_valid,
  std::vector<dealii::FullMatrix<double>> const & M_inv) const
{
  dealii::MatrixFree<dim, Number> const & matrix_free = this->get_matrix_free();
  unsigned int const                      dof_index_u = this->get_dof_index();
  MPI_Comm const     mpi_comm = matrix_free.get_dof_handler(dof_index_u).get_mpi_communicator();
  unsigned int const n_cells  = cell_valid.size();

  dealii::Timer timer;

  std::vector<bool>                full_ready(n_cells, false);
  std::vector<std::vector<double>> full_packed(n_cells);

  unsigned int const               n_bases = system.owned_trace_bases.size();
  std::vector<bool>                basis_ready(n_bases, false);
  std::vector<std::vector<double>> basis_packed(n_bases);

  dealii::FullMatrix<double> L_full;
  dealii::FullMatrix<double> MU;
  dealii::FullMatrix<double> G_sub;
  dealii::FullMatrix<double> L_sub;

  auto get_packed_factor = [&](unsigned int const q_slot,
                               unsigned int const basis_idx) -> std::vector<double> const & {
    Assert(cell_valid[q_slot], dealii::ExcInternalError());
    if(basis_idx == dealii::numbers::invalid_unsigned_int)
    {
      if(not full_ready[q_slot])
      {
        cholesky_lower(M_inv[q_slot], L_full);
        pack_upper_cholesky_transpose(L_full, full_packed[q_slot]);
        full_ready[q_slot] = true;
      }
      return full_packed[q_slot];
    }
    else
    {
      AssertIndexRange(basis_idx, n_bases);
      if(not basis_ready[basis_idx])
      {
        auto const &       U = system.owned_trace_bases[basis_idx];
        unsigned int const r = U.n();
        MU.reinit(U.m(), r);
        M_inv[q_slot].mmult(MU, U);
        G_sub.reinit(r, r);
        U.Tmmult(G_sub, MU);
        for(unsigned int a = 0; a < r; ++a)
          for(unsigned int b = a + 1; b < r; ++b)
          {
            double const sym = 0.5 * (G_sub(a, b) + G_sub(b, a));
            G_sub(a, b)      = sym;
            G_sub(b, a)      = sym;
          }
        L_sub.reinit(r, r);
        cholesky_lower(G_sub, L_sub);
        pack_upper_cholesky_transpose(L_sub, basis_packed[basis_idx]);
        basis_ready[basis_idx] = true;
      }
      return basis_packed[basis_idx];
    }
  };

  auto apply_packed_to_target =
    [&](typename Schwarz::WoodburyPatchSystem<dim>::MetricRecordTarget const & mt,
        double const *                                                         packed) {
      auto &             patch = system.patches[mt.patch_index];
      unsigned int const r     = mt.n_rows;
      for(auto const & ct : mt.cell_targets)
      {
        auto & pc = patch.cells[ct.lc];
        for(unsigned int a = 0; a < r; ++a)
        {
          unsigned int const row_idx  = ct.row_cursor + a;
          unsigned int const base_idx = a * r - (a * (a - 1)) / 2;
          for(unsigned int j = 0; j < ct.R_unweighted.n(); ++j)
          {
            double s = 0.0;
            for(unsigned int b = a; b < r; ++b)
              s += packed[base_idx + (b - a)] * ct.R_unweighted(b, j);
            pc.B_hat(row_idx, j) = s;
          }
        }
      }
    };

  for(auto const & lmc : system.local_metric_copies)
  {
    auto const & packed = get_packed_factor(lmc.q_slot, lmc.basis_index);
    apply_packed_to_target(system.metric_targets[lmc.target_index], packed.data());
  }

  std::map<unsigned int, std::vector<double>> send_buf;
  for(auto const & [dest_rank, sources] : system.metric_send_list)
  {
    unsigned int total_doubles = 0;
    for(auto const & s : sources)
      total_doubles += (s.n_rows * (s.n_rows + 1)) / 2;

    auto & buf = send_buf[dest_rank];
    buf.reserve(total_doubles);
    for(auto const & s : sources)
    {
      auto const & packed = get_packed_factor(s.q_slot, s.basis_index);
      buf.insert(buf.end(), packed.begin(), packed.end());
    }
  }
  system.time_compression += timer.wall_time();

  timer.restart();
  auto const recv_buf = dealii::Utilities::MPI::some_to_some(mpi_comm, send_buf);
  system.time_communication += timer.wall_time();

  timer.restart();
  for(auto const & [src_rank, buf] : recv_buf)
  {
    auto const & targets = system.metric_recv_targets.at(src_rank);
    unsigned int cursor  = 0;
    for(unsigned int const t_idx : targets)
    {
      auto const &       mt  = system.metric_targets[t_idx];
      unsigned int const len = (mt.n_rows * (mt.n_rows + 1)) / 2;
      Assert(cursor + len <= buf.size(), dealii::ExcInternalError());
      apply_packed_to_target(mt, &buf[cursor]);
      cursor += len;
    }
    AssertDimension(cursor, buf.size());
  }
  system.time_compression += timer.wall_time();
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::update_woodbury_patch_data(
  Schwarz::PatchLayout<dim, Number> const & layout,
  Schwarz::WoodburyPatchSystem<dim> &       system,
  bool const                                need_off_diagonal_faces) const
{
  // The divergence blocks and the rank of their traces depend on the geometry.
  if(system.geometry_version != geometry_version)
    setup_woodbury_patch_data(layout, system, need_off_diagonal_faces);

  AssertThrow(not need_off_diagonal_faces or system.has_face_schedule,
              dealii::ExcMessage("Woodbury face schedule was not initialized."));

  system.gamma = augmentation_data.gamma;
  ++system.n_updates;

  // Refresh viscosity-weighted B_hat blocks from the cached unweighted trace
  // row-space basis without recomputing geometric divergence/face integrals or QR.
  if(system.refresh_b_hat_on_update and system.cache_unweighted_traces)
  {
    dealii::Timer                           timer_mass;
    std::vector<bool>                       cell_valid;
    std::vector<dealii::FullMatrix<double>> M_inv;
    compute_local_inverse_mass_only(cell_valid, M_inv);
    system.time_compression += timer_mass.wall_time();

    refresh_woodbury_b_hat_from_cache(system, cell_valid, M_inv);
  }

  dealii::Timer timer_asm;

  dealii::MatrixFree<dim, Number> const & matrix_free   = this->get_matrix_free();
  unsigned int const                      dof_index_u   = this->get_dof_index();
  unsigned int const                      quad_mom      = this->get_quad_index();
  dealii::DoFHandler<dim> const &         dof_handler_u = matrix_free.get_dof_handler(dof_index_u);
  MPI_Comm const                          mpi_comm      = dof_handler_u.get_mpi_communicator();

  constexpr unsigned int n_lanes   = dealii::VectorizedArray<Number>::size();
  unsigned int const     n_batches = matrix_free.n_cell_batches();
  unsigned int const     n_cells   = n_batches * n_lanes;

  // 1) Compute cell diagonal blocks A_c on all locally owned cells (and
  //    optionally off-diagonal face blocks A_{a,b}, A_{b,a} on requested faces).
  std::vector<dealii::FullMatrix<double>>     owned_A(n_cells);
  std::map<std::pair<int, int>, unsigned int> owned_tria_to_slot;
  for(unsigned int batch = 0; batch < n_batches; ++batch)
  {
    unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
    for(unsigned int v = 0; v < n_filled; ++v)
    {
      unsigned int const c       = batch * n_lanes + v;
      auto const         cell_it = matrix_free.get_cell_iterator(batch, v, dof_index_u);
      owned_tria_to_slot[{cell_it->level(), cell_it->index()}] = c;
      unsigned int const n_u = cell_it->get_fe().n_dofs_per_cell();
      owned_A[c].reinit(n_u, n_u);
    }
  }

  // Optional lookup of requested interior faces owned by this rank:
  // key = ((lvl_a, idx_a), (lvl_b, idx_b)) -> (A_ab, A_ba)
  using TriaPair    = std::pair<int, int>;
  using FaceTriaKey = std::pair<TriaPair, TriaPair>;
  std::map<FaceTriaKey, std::pair<dealii::FullMatrix<double>, dealii::FullMatrix<double>>>
    owned_faces;

  if(need_off_diagonal_faces)
  {
    auto register_face = [&](typename Schwarz::WoodburyPatchSystem<dim>::FaceSendEntry const & e) {
      FaceTriaKey const key({e.tria_level_a, e.tria_index_a}, {e.tria_level_b, e.tria_index_b});
      auto              it = owned_faces.find(key);
      if(it == owned_faces.end())
      {
        auto const get_n_u = [&](int const level, int const index) {
          typename dealii::DoFHandler<dim>::cell_iterator const cell(
            &dof_handler_u.get_triangulation(), level, index, &dof_handler_u);
          return cell->get_fe().n_dofs_per_cell();
        };
        unsigned int const n_a = get_n_u(e.tria_level_a, e.tria_index_a);
        unsigned int const n_b = get_n_u(e.tria_level_b, e.tria_index_b);

        auto & pair = owned_faces[key];
        pair.first.reinit(n_a, n_b);
        pair.second.reinit(n_b, n_a);
      }
    };

    for(auto const & [entry, idx] : system.local_face_targets)
    {
      (void)idx;
      register_face(entry);
    }
    for(auto const & [dest_rank, vec] : system.face_send_list)
    {
      (void)dest_rank;
      for(auto const & entry : vec)
        register_face(entry);
    }
  }

  // 1a) Volume integrals of MomentumOperator on locally owned cells.
  {
    CellIntegratorMixed<dim, dim, Number> integrator_mixed(matrix_free, dof_index_u, quad_mom);
    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
      integrator_mixed.reinit(batch);
      CellIntegrator<dim, dim, Number> & integrator = integrator_mixed.get();
      this->reinit_cell(integrator, batch);

      unsigned int const n_u = integrator.dofs_per_cell;
      for(unsigned int j = 0; j < n_u; ++j)
      {
        for(unsigned int i = 0; i < n_u; ++i)
          integrator.begin_dof_values()[i] = (i == j) ? dealii::make_vectorized_array<Number>(1.0) :
                                                        dealii::make_vectorized_array<Number>(0.0);

        integrator.evaluate(this->integrator_flags.cell_evaluate);
        this->do_cell_integral(integrator);
        integrator.integrate(this->integrator_flags.cell_integrate);

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const c = batch * n_lanes + v;
          for(unsigned int i = 0; i < n_u; ++i)
            owned_A[c](i, j) += double(integrator.begin_dof_values()[i][v]);
        }
      }
    }
  }

  // 1b) Interior faces (regular + ghost inner faces of owned cells) and
  //     homogeneous boundary faces of MomentumOperator.
  {
    unsigned int const n_inner       = matrix_free.n_inner_face_batches();
    unsigned int const n_boundary    = matrix_free.n_boundary_face_batches();
    unsigned int const n_ghost_inner = matrix_free.n_ghost_inner_face_batches();

    FaceIntegratorMixed<dim, dim, Number> integrator_m_mixed(matrix_free,
                                                             true,
                                                             dof_index_u,
                                                             quad_mom);
    FaceIntegratorMixed<dim, dim, Number> integrator_p_mixed(matrix_free,
                                                             false,
                                                             dof_index_u,
                                                             quad_mom);

    auto const set_unit_vector = [](FaceIntegrator<dim, dim, Number> & integrator,
                                    unsigned int const                 j) {
      for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
        integrator.begin_dof_values()[i] = (i == j) ? dealii::make_vectorized_array<Number>(1.0) :
                                                      dealii::make_vectorized_array<Number>(0.0);
    };

    auto process_face_range = [&](unsigned int const begin_face, unsigned int const end_face) {
      for(unsigned int face = begin_face; face < end_face; ++face)
      {
        unsigned int const n_filled  = matrix_free.n_active_entries_per_face_batch(face);
        auto const &       face_info = matrix_free.get_face_info(face);

        integrator_m_mixed.reinit(face);
        integrator_p_mixed.reinit(face);
        FaceIntegrator<dim, dim, Number> & integrator_m = integrator_m_mixed.get();
        FaceIntegrator<dim, dim, Number> & integrator_p = integrator_p_mixed.get();
        this->reinit_face(integrator_m, integrator_p, face);

        unsigned int const n_u_m = integrator_m.dofs_per_cell;
        unsigned int const n_u_p = integrator_p.dofs_per_cell;

        // Pre-resolve optional off-diagonal face pointers for active lanes
        std::array<dealii::FullMatrix<double> *, n_lanes> off_pm = {};
        std::array<dealii::FullMatrix<double> *, n_lanes> off_mp = {};
        if(need_off_diagonal_faces)
        {
          for(unsigned int v = 0; v < n_filled; ++v)
          {
            unsigned int const c_m = face_info.cells_interior[v];
            unsigned int const c_p = face_info.cells_exterior[v];
            auto const         it_m =
              matrix_free.get_cell_iterator(c_m / n_lanes, c_m % n_lanes, dof_index_u);
            auto const it_p =
              matrix_free.get_cell_iterator(c_p / n_lanes, c_p % n_lanes, dof_index_u);
            TriaPair const tm(it_m->level(), it_m->index());
            TriaPair const tp(it_p->level(), it_p->index());

            auto fit = owned_faces.find({tm, tp});
            if(fit != owned_faces.end())
            {
              // key is (m, p): first = A_{m,p}, second = A_{p,m}
              off_mp[v] = &fit->second.first;
              off_pm[v] = &fit->second.second;
            }
            else
            {
              fit = owned_faces.find({tp, tm});
              if(fit != owned_faces.end())
              {
                // key is (p, m): first = A_{p,m}, second = A_{m,p}
                off_pm[v] = &fit->second.first;
                off_mp[v] = &fit->second.second;
              }
            }
          }
        }

        // Probe unit vectors on interior cell c_m (with c_p = 0)
        for(unsigned int j = 0; j < n_u_m; ++j)
        {
          set_unit_vector(integrator_m, j);
          set_unit_vector(integrator_p, dealii::numbers::invalid_unsigned_int);

          integrator_m.evaluate(this->integrator_flags.face_evaluate);
          integrator_p.evaluate(this->integrator_flags.face_evaluate);

          this->do_face_integral(integrator_m, integrator_p);

          integrator_m.integrate(this->integrator_flags.face_integrate);
          integrator_p.integrate(this->integrator_flags.face_integrate);

          for(unsigned int v = 0; v < n_filled; ++v)
          {
            unsigned int const c_m = face_info.cells_interior[v];
            if(c_m < n_cells)
              for(unsigned int i = 0; i < n_u_m; ++i)
                owned_A[c_m](i, j) += double(integrator_m.begin_dof_values()[i][v]);

            if(off_pm[v] != nullptr)
              for(unsigned int i = 0; i < n_u_p; ++i)
                (*off_pm[v])(i, j) += double(integrator_p.begin_dof_values()[i][v]);
          }
        }

        // Probe unit vectors on exterior cell c_p (with c_m = 0)
        for(unsigned int j = 0; j < n_u_p; ++j)
        {
          set_unit_vector(integrator_m, dealii::numbers::invalid_unsigned_int);
          set_unit_vector(integrator_p, j);

          integrator_m.evaluate(this->integrator_flags.face_evaluate);
          integrator_p.evaluate(this->integrator_flags.face_evaluate);

          this->do_face_integral(integrator_m, integrator_p);

          integrator_m.integrate(this->integrator_flags.face_integrate);
          integrator_p.integrate(this->integrator_flags.face_integrate);

          for(unsigned int v = 0; v < n_filled; ++v)
          {
            unsigned int const c_p = face_info.cells_exterior[v];
            if(c_p < n_cells)
              for(unsigned int i = 0; i < n_u_p; ++i)
                owned_A[c_p](i, j) += double(integrator_p.begin_dof_values()[i][v]);

            if(off_mp[v] != nullptr)
              for(unsigned int i = 0; i < n_u_m; ++i)
                (*off_mp[v])(i, j) += double(integrator_m.begin_dof_values()[i][v]);
          }
        }
      }
    };

    process_face_range(0, n_inner);
    process_face_range(n_inner + n_boundary, n_inner + n_boundary + n_ghost_inner);

    // Homogeneous boundary faces
    for(unsigned int face = n_inner; face < n_inner + n_boundary; ++face)
    {
      unsigned int const n_filled  = matrix_free.n_active_entries_per_face_batch(face);
      auto const &       face_info = matrix_free.get_face_info(face);
      auto const         bid       = matrix_free.get_boundary_id(face);

      integrator_m_mixed.reinit(face);
      FaceIntegrator<dim, dim, Number> & integrator_m = integrator_m_mixed.get();
      this->reinit_boundary_face(integrator_m, face);

      unsigned int const n_u_m = integrator_m.dofs_per_cell;
      for(unsigned int j = 0; j < n_u_m; ++j)
      {
        set_unit_vector(integrator_m, j);

        integrator_m.evaluate(this->integrator_flags.face_evaluate);
        this->do_boundary_integral(integrator_m, OperatorType::homogeneous, bid);
        integrator_m.integrate(this->integrator_flags.face_integrate);

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const c_m = face_info.cells_interior[v];
          if(c_m < n_cells)
            for(unsigned int i = 0; i < n_u_m; ++i)
              owned_A[c_m](i, j) += double(integrator_m.begin_dof_values()[i][v]);
        }
      }
    }
  }

  // 2) Populate system.cell_A (local copies + MPI exchange for ghost cells).
  system.cell_A.resize(system.cells.size());
  for(auto const & [tria_key, sys_idx] : system.local_cell_targets)
    system.cell_A[sys_idx] = owned_A[owned_tria_to_slot.at(tria_key)];

  {
    std::map<unsigned int, std::vector<double>> send_buf;
    for(auto const & [dest_rank, cell_keys] : system.cell_send_list)
      for(auto const & cell_key : cell_keys)
        append_matrix(send_buf[dest_rank], owned_A[owned_tria_to_slot.at(cell_key)]);
    system.time_cell_assembly += timer_asm.wall_time();

    dealii::Timer timer_comm;
    auto const    recv_buf = dealii::Utilities::MPI::some_to_some(mpi_comm, send_buf);
    system.time_communication += timer_comm.wall_time();

    timer_asm.restart();
    for(auto const & [src_rank, buf] : recv_buf)
    {
      auto const & targets  = system.cell_recv_indices.at(src_rank);
      std::size_t  position = 0;
      for(unsigned int const c : targets)
        extract_matrix(
          system.cell_A[c], system.cells[c].n_u(), system.cells[c].n_u(), buf, position);
      AssertDimension(buf.size(), position);
    }
    system.time_cell_assembly += timer_asm.wall_time();
  }

  // 3) Optional off-diagonal interior face blocks.
  if(need_off_diagonal_faces)
  {
    timer_asm.restart();
    system.face_A_ab.resize(system.n_unique_faces);
    system.face_A_ba.resize(system.n_unique_faces);

    for(auto const & [entry, f_idx] : system.local_face_targets)
    {
      FaceTriaKey const key({entry.tria_level_a, entry.tria_index_a},
                            {entry.tria_level_b, entry.tria_index_b});
      auto const &      pair  = owned_faces.at(key);
      system.face_A_ab[f_idx] = pair.first;
      system.face_A_ba[f_idx] = pair.second;
    }

    std::map<unsigned int, std::vector<double>> send_buf;
    for(auto const & [dest_rank, entries] : system.face_send_list)
    {
      for(auto const & entry : entries)
      {
        FaceTriaKey const key({entry.tria_level_a, entry.tria_index_a},
                              {entry.tria_level_b, entry.tria_index_b});
        auto const &      pair = owned_faces.at(key);
        append_matrix(send_buf[dest_rank], pair.first);
        append_matrix(send_buf[dest_rank], pair.second);
      }
    }
    system.time_cell_assembly += timer_asm.wall_time();

    dealii::Timer timer_comm;
    auto const    recv_buf = dealii::Utilities::MPI::some_to_some(mpi_comm, send_buf);
    system.time_communication += timer_comm.wall_time();

    timer_asm.restart();
    for(auto const & [src_rank, buf] : recv_buf)
    {
      auto const & targets  = system.face_recv_indices.at(src_rank);
      std::size_t  position = 0;
      for(unsigned int const f : targets)
      {
        auto const [n_a, n_b] = system.face_sizes[f];
        extract_matrix(system.face_A_ab[f], n_a, n_b, buf, position);
        extract_matrix(system.face_A_ba[f], n_b, n_a, buf, position);
      }
      AssertDimension(buf.size(), position);
    }
    system.time_cell_assembly += timer_asm.wall_time();
  }
}

#ifdef DEAL_II_WITH_TRILINOS
template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::ensure_augmented_matrix_initialized() const
{
  if(augmented_matrix_initialized)
    return;

  MPI_Comm const mpi_comm =
    this->get_matrix_free().get_dof_handler(this->get_dof_index()).get_mpi_communicator();

  assemble_augmented_matrix(augmented_matrix, augmented_dsp, mpi_comm);
  augmented_matrix_initialized = true;
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::init_system_matrix(
  dealii::TrilinosWrappers::SparseMatrix & system_matrix,
  MPI_Comm const &) const
{
  ensure_augmented_matrix_initialized();
  system_matrix.reinit(augmented_matrix);
  system_matrix = 0.0;
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::calculate_system_matrix(
  dealii::TrilinosWrappers::SparseMatrix & system_matrix) const
{
  ensure_augmented_matrix_initialized();
  this->internal_calculate_system_matrix(system_matrix);
  if(augmentation_data.gamma != 0.0)
    add_matrix_with_same_sparsity(system_matrix, augmentation_data.gamma, augmented_matrix);
}

template<int dim, typename Number>
template<typename PatchNumber>
void
AugmentedMomentumOperator<dim, Number>::compute_patch_matrices_cached(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<PatchNumber>> &                    patch_matrices) const
{
  ensure_augmented_matrix_initialized();

  dealii::TrilinosWrappers::SparseMatrix system_matrix;
  system_matrix.reinit(augmented_matrix);
  system_matrix = 0.0;
  add_matrix_with_same_sparsity(system_matrix, augmentation_data.gamma, augmented_matrix);
  this->internal_calculate_system_matrix(system_matrix);

  dealii::SparseMatrixTools::restrict_to_full_matrices<dealii::TrilinosWrappers::SparseMatrix,
                                                       dealii::DynamicSparsityPattern,
                                                       PatchNumber>(system_matrix,
                                                                    augmented_dsp,
                                                                    patch_dof_indices,
                                                                    patch_matrices);
}
#endif

#ifdef DEAL_II_WITH_PETSC
template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::ensure_petsc_augmented_matrix_initialized() const
{
  if(petsc_augmented_matrix_initialized)
    return;

  MPI_Comm const mpi_comm =
    this->get_matrix_free().get_dof_handler(this->get_dof_index()).get_mpi_communicator();

  assemble_augmented_matrix(petsc_augmented_matrix, petsc_augmented_dsp, mpi_comm);
  petsc_augmented_matrix_initialized = true;
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::init_system_matrix(
  dealii::PETScWrappers::MPI::SparseMatrix & system_matrix,
  MPI_Comm const &                           mpi_comm) const
{
  ensure_petsc_augmented_matrix_initialized();
  dealii::IndexSet const & locally_owned_dofs =
    this->get_matrix_free().get_dof_handler(this->get_dof_index()).locally_owned_dofs();
  system_matrix.reinit(locally_owned_dofs, locally_owned_dofs, petsc_augmented_dsp, mpi_comm);
  system_matrix.compress(dealii::VectorOperation::insert);
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::calculate_system_matrix(
  dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const
{
  ensure_petsc_augmented_matrix_initialized();
  this->internal_calculate_system_matrix(system_matrix);
  if(augmentation_data.gamma != 0.0)
    system_matrix.add(augmentation_data.gamma, petsc_augmented_matrix);
}
#endif

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_patch_matrices(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<float>> &                          patch_matrices) const
{
#ifdef DEAL_II_WITH_TRILINOS
  compute_patch_matrices_cached(patch_dof_indices, patch_matrices);
#else
  (void)patch_dof_indices;
  (void)patch_matrices;
  AssertThrow(false,
              dealii::ExcMessage(
                "AugmentedMomentumOperator::compute_patch_matrices requires Trilinos."));
#endif
}

template<int dim, typename Number>
void
AugmentedMomentumOperator<dim, Number>::compute_patch_matrices(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<double>> &                         patch_matrices) const
{
#ifdef DEAL_II_WITH_TRILINOS
  compute_patch_matrices_cached(patch_dof_indices, patch_matrices);
#else
  (void)patch_dof_indices;
  (void)patch_matrices;
  AssertThrow(false,
              dealii::ExcMessage(
                "AugmentedMomentumOperator::compute_patch_matrices requires Trilinos."));
#endif
}

template class AugmentedMomentumOperator<2, float>;
template class AugmentedMomentumOperator<2, double>;

template class AugmentedMomentumOperator<3, float>;
template class AugmentedMomentumOperator<3, double>;

} // namespace IncNS
} // namespace ExaDG
