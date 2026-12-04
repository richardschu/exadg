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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_MULTIGRID_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_MULTIGRID_H_

// C/C++
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/mg_level_object.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/multigrid/mg_base.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_algorithm.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/multigrid/transfer_base.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_continuous_level.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_divergence_free_level.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_smoother.h>

namespace ExaDG
{
namespace Schwarz
{
/*
 * Level operator of the patch multigrid method. All levels use block
 * vectors: one block per copy on the discontinuous level, one block on the
 * continuous levels.
 */
template<typename Number>
class PatchLevelMatrix : public dealii::EnableObserverPointer
{
public:
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> VectorType;

  virtual ~PatchLevelMatrix() = default;

  virtual void
  vmult(VectorType & dst, VectorType const & src) const = 0;

  void
  vmult_interface_down(VectorType & dst, VectorType const & src) const
  {
    vmult(dst, src);
  }

  virtual void
  initialize_dof_vector(VectorType & vector) const = 0;

  dealii::types::global_dof_index
  m() const
  {
    if(size_cache == 0)
    {
      VectorType vector;
      initialize_dof_vector(vector);
      size_cache = vector.size();
    }
    return size_cache;
  }

  Number
  el(unsigned int const, unsigned int const) const
  {
    AssertThrow(false, dealii::ExcNotImplemented());
    return 0.0;
  }

private:
  mutable dealii::types::global_dof_index size_cache = 0;
};

/*
 * Discontinuous patch operator, see Operator::apply_patch_operator().
 */
template<typename Operator>
class DiscontinuousLevelMatrix : public PatchLevelMatrix<typename Operator::value_type>
{
public:
  typedef typename Operator::value_type                 Number;
  typedef typename PatchLevelMatrix<Number>::VectorType VectorType;
  static unsigned int const                             dim = Operator::dimension;

  DiscontinuousLevelMatrix(Operator const &                          op_in,
                           PatchLayout<dim, Number> const &          layout_in,
                           std::function<void(VectorType &)> const & initialize_dg_vector_in)
    : op(op_in), layout(layout_in), initialize_dg_vector(initialize_dg_vector_in)
  {
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    op.apply_patch_operator(dst, src, layout);
  }

  void
  initialize_dof_vector(VectorType & vector) const final
  {
    initialize_dg_vector(vector);
  }

private:
  Operator const &                  op;
  PatchLayout<dim, Number> const &  layout;
  std::function<void(VectorType &)> initialize_dg_vector;
};

/*
 * Galerkin operator P^T A P of a patch level with transfers
 * prolongate_to_dg() (P) and restrict_from_dg() (P^T) to the discontinuous
 * patch space, e.g., ContinuousLevel.
 */
template<typename Operator,
         typename Level = ContinuousLevel<Operator::dimension, typename Operator::value_type>>
class ContinuousLevelMatrix : public PatchLevelMatrix<typename Operator::value_type>
{
public:
  typedef typename Operator::value_type                 Number;
  typedef typename PatchLevelMatrix<Number>::VectorType VectorType;
  static unsigned int const                             dim = Operator::dimension;

  ContinuousLevelMatrix(Operator const &                          op_in,
                        PatchLayout<dim, Number> const &          layout_in,
                        Level const &                             level_in,
                        std::function<void(VectorType &)> const & initialize_dg_vector)
    : op(op_in), layout(layout_in), level(level_in)
  {
    initialize_dg_vector(dg_src);
    initialize_dg_vector(dg_dst);
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    level.prolongate_to_dg(dg_src, src);
    op.apply_patch_operator(dg_dst, dg_src, layout);
    dst = 0.0;
    level.restrict_from_dg(dst, dg_dst);
  }

  void
  initialize_dof_vector(VectorType & vector) const final
  {
    level.initialize_dof_vector(vector);
  }

private:
  Operator const &                 op;
  PatchLayout<dim, Number> const & layout;
  Level const &                    level;

  mutable VectorType dg_src, dg_dst;
};

/*
 * Direct solver of a patch level with the slots of a ContinuousLevel: the
 * level operator is block diagonal with one block per patch, see
 * ContinuousLevel. update() computes the blocks of the locally owned patches
 * as dense matrices by probing, with one operator application per slot of
 * the largest patch (the j-th slots of all patches at once), and factorizes
 * them by LU in double. vmult() gathers the slots of each locally owned
 * patch, including those of other processes, solves, and sends the results
 * back.
 */
template<int dim, typename Number>
class ContinuousLevelDenseLU
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;

  void
  reinit(ContinuousLevel<dim, Number> const & level_in)
  {
    level = &level_in;

    std::vector<std::vector<dealii::types::global_dof_index>> const patch_slots =
      level->compute_patch_slots();

    auto const &     level_partitioner = level->get_partitioner();
    dealii::IndexSet ghost_slots(level_partitioner->size());
    for(auto const & slots : patch_slots)
      ghost_slots.add_indices(slots.begin(), slots.end());
    ghost_slots.subtract_set(level_partitioner->locally_owned_range());

    auto const partitioner = std::make_shared<dealii::Utilities::MPI::Partitioner>(
      level_partitioner->locally_owned_range(),
      ghost_slots,
      level_partitioner->get_mpi_communicator());

    unsigned int max_size = 0;
    local_indices.resize(patch_slots.size());
    for(unsigned int p = 0; p < patch_slots.size(); ++p)
    {
      local_indices[p].resize(patch_slots[p].size());
      for(unsigned int i = 0; i < patch_slots[p].size(); ++i)
        local_indices[p][i] = partitioner->global_to_local(patch_slots[p][i]);
      max_size = std::max<unsigned int>(max_size, patch_slots[p].size());
    }
    n_probes = dealii::Utilities::MPI::max(max_size, partitioner->get_mpi_communicator());

    src_extended.reinit(partitioner);
    dst_extended.reinit(partitioner);
  }

  /*
   * Recomputes the LU factorizations with the level operator `matrix`.
   */
  void
  update(PatchLevelMatrix<Number> const & matrix)
  {
    patch_matrices.resize(local_indices.size());
    for(unsigned int p = 0; p < local_indices.size(); ++p)
      patch_matrices[p].reinit(local_indices[p].size());

    BlockVectorType probe, result;
    level->initialize_dof_vector(probe);
    level->initialize_dof_vector(result);
    for(unsigned int j = 0; j < n_probes; ++j)
    {
      // slot j of every patch, set by the owner of the patch
      dst_extended = 0.0;
      for(auto const & indices : local_indices)
        if(j < indices.size())
          dst_extended.local_element(indices[j]) = 1.0;
      dst_extended.compress(dealii::VectorOperation::add);
      probe.block(0).copy_locally_owned_data_from(dst_extended);

      matrix.vmult(result, probe);

      src_extended.copy_locally_owned_data_from(result.block(0));
      src_extended.update_ghost_values();
      for(unsigned int p = 0; p < local_indices.size(); ++p)
        if(j < local_indices[p].size())
          for(unsigned int i = 0; i < local_indices[p].size(); ++i)
            patch_matrices[p](i, j) = src_extended.local_element(local_indices[p][i]);
      src_extended.zero_out_ghost_values();
    }

    for(auto & patch_matrix : patch_matrices)
      patch_matrix.compute_lu_factorization();
  }

  /*
   * dst = A^{-1} src.
   */
  void
  vmult(BlockVectorType & dst, BlockVectorType const & src) const
  {
    src_extended.copy_locally_owned_data_from(src.block(0));
    src_extended.update_ghost_values();
    dst_extended = 0.0;

    dealii::Vector<double> local_vector;
    for(unsigned int p = 0; p < patch_matrices.size(); ++p)
    {
      std::vector<unsigned int> const & indices = local_indices[p];

      local_vector.reinit(indices.size());
      for(unsigned int i = 0; i < indices.size(); ++i)
        local_vector[i] = src_extended.local_element(indices[i]);

      patch_matrices[p].solve(local_vector);

      for(unsigned int i = 0; i < indices.size(); ++i)
        dst_extended.local_element(indices[i]) = local_vector[i];
    }

    // each slot belongs to one patch, so adding sends the values to the owner
    dst_extended.compress(dealii::VectorOperation::add);
    src_extended.zero_out_ghost_values();

    dst.block(0).copy_locally_owned_data_from(dst_extended);
  }

  /*
   * Number of operator applications in update().
   */
  unsigned int
  get_n_probes() const
  {
    return n_probes;
  }

private:
  ContinuousLevel<dim, Number> const * level = nullptr;

  // slots of each locally owned patch within the vectors below
  std::vector<std::vector<unsigned int>> local_indices;

  unsigned int n_probes = 0;

  std::vector<dealii::LAPACKFullMatrix<double>> patch_matrices;

  // level vectors with the slots of all locally owned patches as ghosts
  mutable VectorType src_extended, dst_extended;
};

/*
 * Transfers between the levels of the patch multigrid method: levels
 * 0, ..., n - 1 are the continuous levels (coarse to fine), level n is the
 * discontinuous level.
 *
 * With set_minimal_residual(), the prolongated corrections c are weighted by
 * (A c, r) / (A c, A c) on each patch, where r is the residual passed to the
 * previous restriction from the same level.
 */
template<int dim, typename Number>
class PatchTransfer
  : public MultigridTransferBase<dealii::LinearAlgebra::distributed::BlockVector<Number>>
{
public:
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> VectorType;

  void
  reinit(std::vector<ContinuousLevel<dim, Number> const *> const & levels_in,
         std::function<void(VectorType &)> const &                 initialize_dg_vector)
  {
    levels = levels_in;
    initialize_dg_vector(dg_temp);
    matrices = nullptr;
  }

  void
  set_minimal_residual(
    dealii::MGLevelObject<std::shared_ptr<PatchLevelMatrix<Number>>> const & matrices_in,
    PatchSpace<VectorType> const &                                           dg_space_in)
  {
    matrices = &matrices_in;
    dg_space = &dg_space_in;

    residuals.resize(0, levels.size());
    corrections.resize(0, levels.size());
    products.resize(0, levels.size());
    for(unsigned int l = 1; l <= levels.size(); ++l)
    {
      (*matrices)[l]->initialize_dof_vector(residuals[l]);
      (*matrices)[l]->initialize_dof_vector(corrections[l]);
      (*matrices)[l]->initialize_dof_vector(products[l]);
    }
  }

  void
  interpolate(unsigned int const, VectorType &, VectorType const &) const final
  {
    AssertThrow(false, dealii::ExcNotImplemented());
  }

  void
  restrict_and_add(unsigned int const level, VectorType & dst, VectorType const & src) const final
  {
    AssertIndexRange(level - 1, levels.size());
    if(matrices)
      residuals[level] = src;
    if(level == levels.size())
      levels[level - 1]->restrict_from_dg(dst, src);
    else
      levels[level]->restrict_and_add_to(*levels[level - 1], dst, src);
  }

  void
  prolongate_and_add(unsigned int const level, VectorType & dst, VectorType const & src) const final
  {
    if(not matrices)
    {
      do_prolongate_and_add(level, dst, src);
      return;
    }

    corrections[level] = 0.0;
    do_prolongate_and_add(level, corrections[level], src);
    (*matrices)[level]->vmult(products[level], corrections[level]);

    PatchSpace<VectorType> const & space =
      (level == levels.size()) ? *dg_space : levels[level]->get_space();

    VectorType const *  x[2] = {&products[level], &products[level]};
    VectorType const *  y[2] = {&residuals[level], &products[level]};
    std::vector<double> dots;
    space.dots(x, y, 2, dots);

    std::vector<double> const ones(space.n_problems(), 1.0);
    std::vector<double>       weights(space.n_problems(), 0.0);
    for(unsigned int p = 0; p < weights.size(); ++p)
      if(dots[2 * p + 1] > 0.0)
        weights[p] = dots[2 * p] / dots[2 * p + 1];
    space.sadd(dst, ones.data(), weights.data(), corrections[level]);
  }

private:
  void
  do_prolongate_and_add(unsigned int const level, VectorType & dst, VectorType const & src) const
  {
    AssertIndexRange(level - 1, levels.size());
    if(level == levels.size())
    {
      levels[level - 1]->prolongate_to_dg(dg_temp, src);
      dst += dg_temp;
    }
    else
    {
      levels[level]->prolongate_and_add_from(*levels[level - 1], dst, src);
    }
  }

  std::vector<ContinuousLevel<dim, Number> const *> levels;

  mutable VectorType dg_temp;

  // minimal residual weights
  dealii::MGLevelObject<std::shared_ptr<PatchLevelMatrix<Number>>> const * matrices = nullptr;
  PatchSpace<VectorType> const *                                           dg_space = nullptr;
  mutable dealii::MGLevelObject<VectorType> residuals, corrections, products;
};

/*
 * Inverse of the diagonal of the Galerkin operator of `level`, zero where
 * the diagonal is zero.
 */
template<int dim, typename Number, typename Operator>
std::shared_ptr<dealii::DiagonalMatrix<dealii::LinearAlgebra::distributed::BlockVector<Number>>>
compute_inverse_diagonal(ContinuousLevel<dim, Number> const & level, Operator const & op)
{
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> VectorType;

  VectorType diagonal;
  level.compute_diagonal(op, diagonal);

  auto inverse_diagonal = std::make_shared<dealii::DiagonalMatrix<VectorType>>();
  level.initialize_dof_vector(inverse_diagonal->get_vector());
  for(unsigned int k = 0; k < diagonal.block(0).locally_owned_size(); ++k)
    inverse_diagonal->get_vector().block(0).local_element(k) =
      diagonal.block(0).local_element(k) != Number(0.0) ?
        Number(1.0) / diagonal.block(0).local_element(k) :
        Number(0.0);

  return inverse_diagonal;
}

/*
 * Coarse solver of the patch multigrid method on the continuous level of
 * degree 1: one slot per patch and component, i.e., the operator is block
 * diagonal (one block of size n_components per patch). Direct inverts the
 * blocks, CG/GMRES solve the problems of all patches with point Jacobi.
 */
template<typename Operator>
class PatchCoarseSolver
  : public dealii::MGCoarseGridBase<
      dealii::LinearAlgebra::distributed::BlockVector<typename Operator::value_type>>
{
public:
  typedef typename Operator::value_type                           Number;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> VectorType;
  static unsigned int const                                       dim = Operator::dimension;

  PatchCoarseSolver(Operator const &                     op_in,
                    ContinuousLevel<dim, Number> const & level_in,
                    PatchLevelMatrix<Number> const &     matrix_in,
                    VertexPatchMultigridData const &     data_in)
    : op(op_in), level(level_in), matrix(matrix_in), data(data_in)
  {
    AssertThrow(level.get_degree() == 1, dealii::ExcInternalError());

    if(data.coarse_solver != VertexPatchCoarseSolver::Direct)
      krylov = create_krylov_solver(data.coarse_solver == VertexPatchCoarseSolver::GMRES,
                                    level.get_space(),
                                    data.coarse_solver_data);
  }

  void
  update()
  {
    if(data.coarse_solver == VertexPatchCoarseSolver::Direct)
      compute_blocks();
    else
      inverse_diagonal = compute_inverse_diagonal(level, op);
  }

  void
  operator()(unsigned int const, VectorType & x, VectorType const & b) const final
  {
    if(data.coarse_solver == VertexPatchCoarseSolver::Direct)
    {
      unsigned int const n_c = level.get_n_components();
      for(unsigned int block = 0; block < level.n_owned_blocks(); ++block)
        for(unsigned int c = 0; c < n_c; ++c)
        {
          double sum = 0.0;
          for(unsigned int cc = 0; cc < n_c; ++cc)
            sum +=
              blocks[(block * n_c + c) * n_c + cc] * b.block(0).local_element(block * n_c + cc);
          x.block(0).local_element(block * n_c + c) = sum;
        }
    }
    else
    {
      VectorType const & diagonal = inverse_diagonal->get_vector();
      krylov->solve(
        x,
        b,
        [&](VectorType & dst, VectorType const & src) { matrix.vmult(dst, src); },
        [&](VectorType & dst, VectorType const & src) {
          dst = src;
          dst.block(0).scale(diagonal.block(0));
        },
        true /* zero initial guess */);
    }
  }

private:
  /*
   * The blocks are probed with one vector per component.
   */
  void
  compute_blocks()
  {
    unsigned int const n_c      = level.get_n_components();
    unsigned int const n_blocks = level.n_owned_blocks();

    blocks.assign(n_blocks * n_c * n_c, 0.0);

    VectorType probe, result;
    level.initialize_dof_vector(probe);
    level.initialize_dof_vector(result);
    for(unsigned int c = 0; c < n_c; ++c)
    {
      probe = 0.0;
      for(unsigned int block = 0; block < n_blocks; ++block)
        probe.block(0).local_element(block * n_c + c) = 1.0;

      matrix.vmult(result, probe);

      for(unsigned int block = 0; block < n_blocks; ++block)
        for(unsigned int cc = 0; cc < n_c; ++cc)
          blocks[(block * n_c + cc) * n_c + c] = result.block(0).local_element(block * n_c + cc);
    }

    dealii::FullMatrix<double> block_matrix(n_c, n_c);
    for(unsigned int block = 0; block < n_blocks; ++block)
    {
      for(unsigned int c = 0; c < n_c; ++c)
        for(unsigned int cc = 0; cc < n_c; ++cc)
          block_matrix(c, cc) = blocks[(block * n_c + c) * n_c + cc];
      block_matrix.gauss_jordan();
      for(unsigned int c = 0; c < n_c; ++c)
        for(unsigned int cc = 0; cc < n_c; ++cc)
          blocks[(block * n_c + c) * n_c + cc] = block_matrix(c, cc);
    }
  }

  Operator const &                     op;
  ContinuousLevel<dim, Number> const & level;
  PatchLevelMatrix<Number> const &     matrix;
  VertexPatchMultigridData const       data;

  // Direct: inverses of the blocks
  std::vector<double> blocks;

  // CG/GMRES
  std::shared_ptr<dealii::DiagonalMatrix<VectorType>>                inverse_diagonal;
  std::unique_ptr<BatchedKrylov::SolverBase<PatchSpace<VectorType>>> krylov;
};

/*
 * Approximate inverse V of the discontinuous patch operator A combined with
 * the exact correction D = C (C^T A C)^{-1} C^T in the divergence-free
 * subspace of the discontinuous patch space, see
 * VertexPatchDivergenceFreeCorrection: DivergenceFreeLevel (C) with the
 * Galerkin operator C^T A C, solved by ContinuousLevelDenseLU.
 */
template<typename Operator>
class DivergenceFreeCorrection
{
public:
  typedef typename Operator::value_type                           Number;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  static unsigned int const                                       dim = Operator::dimension;

  void
  reinit(Operator const &                               op_in,
         PatchLayout<dim, Number> const &               layout_in,
         VertexPatchDivergenceFreeCorrection const      type_in,
         std::function<void(BlockVectorType &)> const & initialize_dg_vector)
  {
    op     = &op_in;
    layout = &layout_in;
    type   = type_in;

    matrix.reset();
    level.reset();
    if(type == VertexPatchDivergenceFreeCorrection::None)
      return;

    level = std::make_unique<DivergenceFreeLevel<dim, Number>>();
    level->reinit(*layout,
                  layout->get_matrix_free().get_dof_handler(layout->get_dof_index()).get_fe());
    matrix = std::make_unique<ContinuousLevelMatrix<Operator, DivergenceFreeLevel<dim, Number>>>(
      *op, *layout, *level, initialize_dg_vector);
    solver.reinit(level->get_stream_level());

    level->initialize_dof_vector(stream_src);
    level->initialize_dof_vector(stream_dst);
    initialize_dg_vector(residual);
    initialize_dg_vector(correction);
  }

  void
  update()
  {
    if(level)
      solver.update(*matrix);
  }

  /*
   * Combines the correction D with `inverse` (dst = V src), zero initial
   * guess: x = D b, x += V (b - A x), x += D (b - A x) (Multiplicative),
   * x = V b + D b (Additive), or x = V b (None).
   */
  void
  apply(BlockVectorType &                                                       x,
        BlockVectorType const &                                                 b,
        std::function<void(BlockVectorType &, BlockVectorType const &)> const & inverse) const
  {
    switch(type)
    {
      case VertexPatchDivergenceFreeCorrection::None:
        inverse(x, b);
        break;
      case VertexPatchDivergenceFreeCorrection::Multiplicative:
        apply_correction(x, b);
        compute_residual(x, b);
        inverse(correction, residual);
        x += correction;
        compute_residual(x, b);
        apply_correction(correction, residual);
        x += correction;
        break;
      case VertexPatchDivergenceFreeCorrection::Additive:
        inverse(x, b);
        apply_correction(correction, b);
        x += correction;
        break;
      default:
        AssertThrow(false, dealii::ExcNotImplemented());
    }
  }

private:
  /*
   * dst = D src
   */
  void
  apply_correction(BlockVectorType & dst, BlockVectorType const & src) const
  {
    stream_src = 0.0;
    level->restrict_from_dg(stream_src, src);
    solver.vmult(stream_dst, stream_src);
    level->prolongate_to_dg(dst, stream_dst);
  }

  /*
   * residual = b - A x
   */
  void
  compute_residual(BlockVectorType const & x, BlockVectorType const & b) const
  {
    op->apply_patch_operator(residual, x, *layout);
    residual.sadd(-1.0, 1.0, b);
  }

  Operator const *                    op     = nullptr;
  PatchLayout<dim, Number> const *    layout = nullptr;
  VertexPatchDivergenceFreeCorrection type   = VertexPatchDivergenceFreeCorrection::None;

  std::unique_ptr<DivergenceFreeLevel<dim, Number>>                                  level;
  std::unique_ptr<ContinuousLevelMatrix<Operator, DivergenceFreeLevel<dim, Number>>> matrix;
  ContinuousLevelDenseLU<dim, Number>                                                solver;

  mutable BlockVectorType stream_src, stream_dst, residual, correction;
};

/*
 * cp-multigrid for the problems of all vertex patches at once (one V-cycle
 * of MultigridAlgorithm per vmult(), zero initial guess): discontinuous
 * patch space of degree k, continuous patch spaces of degrees k, ..., 1 with
 * Galerkin operators, PatchSmoother on all levels but the coarsest one,
 * PatchCoarseSolver on the coarsest level. All operations
 * are separate for each patch, i.e., the V-cycle is the same as running a
 * V-cycle on each patch.
 *
 * Optionally, the V-cycle is combined with an exact correction in the
 * divergence-free subspace of the discontinuous level, see
 * DivergenceFreeCorrection.
 */
template<typename Operator>
class PatchMultigrid
{
public:
  typedef typename Operator::value_type                           Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  static unsigned int const                                       dim = Operator::dimension;

  typedef PatchLevelMatrix<Number>   LevelMatrix;
  typedef PatchSmoother<LevelMatrix> Smoother;

  void
  reinit(Operator const &                               op_in,
         PatchLayout<dim, Number> const &               layout_in,
         VertexPatchMultigridData const &               data_in,
         std::function<void(BlockVectorType &)> const & initialize_dg_vector_in)
  {
    op                   = &op_in;
    layout               = &layout_in;
    data                 = data_in;
    initialize_dg_vector = initialize_dg_vector_in;

    dealii::FiniteElement<dim> const & fe =
      layout->get_matrix_free().get_dof_handler(layout->get_dof_index()).get_fe();
    unsigned int const degree = fe.degree;

    AssertThrow(fe.n_base_elements() == 1 and fe.base_element(0).has_support_points(),
                dealii::ExcMessage("The patch multigrid method (VertexPatchSolver::Multigrid, "
                                   "VertexPatchSolverPreconditioner::Multigrid) requires a "
                                   "nodal element with a single base element."));
    AssertThrow(not fe.reference_cell().is_simplex() or degree <= 3,
                dealii::ExcMessage("The patch multigrid method (VertexPatchSolver::Multigrid, "
                                   "VertexPatchSolverPreconditioner::Multigrid) is implemented "
                                   "for simplices up to degree 3."));

    // degrees of the continuous levels, coarse to fine
    std::vector<unsigned int> degrees;
    unsigned int              p = degree;
    while(true)
    {
      degrees.push_back(p);
      if(p == 1)
        break;
      switch(data.p_sequence)
      {
          // clang-format off
        case PSequenceType::GoToOne:            p = 1;                                                break;
        case PSequenceType::DecreaseByOne:      p = std::max(p-1, 1u);                                break;
        case PSequenceType::Bisect:             p = std::max(p/2, 1u);                                break;
        case PSequenceType::BisectConservative: p = std::max((p+1)/2, 1u);                            break;
        case PSequenceType::Manual:             p = (degree==3 and p==3) ? 2 : std::max(degree/2, 1u); break;
        default:
          AssertThrow(false, dealii::ExcMessage("No valid p-sequence selected!"));
          // clang-format on
      }
    }
    std::reverse(degrees.begin(), degrees.end());

    // release the objects that refer to the old levels and matrices
    multigrid.reset();
    coarse_solver.reset();
    smoothers.resize(0, 0);

    // levels 0, ..., n_continuous - 1: continuous, level n_continuous:
    // discontinuous
    unsigned int const n_continuous = degrees.size();

    matrices.resize(0, 0);
    levels.clear();
    std::vector<ContinuousLevel<dim, Number> const *> level_pointers;
    for(unsigned int const level_degree : degrees)
    {
      levels.push_back(std::make_unique<ContinuousLevel<dim, Number>>());
      levels.back()->reinit(*layout, level_degree, fe);
      level_pointers.push_back(levels.back().get());
    }

    smoothers.resize(0, n_continuous);
    matrices.resize(0, n_continuous);
    for(unsigned int l = 0; l < n_continuous; ++l)
      matrices[l] = std::make_shared<ContinuousLevelMatrix<Operator>>(*op,
                                                                      *layout,
                                                                      *levels[l],
                                                                      initialize_dg_vector);
    matrices[n_continuous] =
      std::make_shared<DiscontinuousLevelMatrix<Operator>>(*op, *layout, initialize_dg_vector);

    transfer.reinit(level_pointers, initialize_dg_vector);

    dg_space.reinit(layout->reduction, get_copy_segments(*layout), initialize_dg_vector);
    if(data.coarse_correction == VertexPatchCoarseCorrection::MinimalResidual)
      transfer.set_minimal_residual(matrices, dg_space);

    if(use_cell_blocks())
      cell_blocks.reinit(*op, *layout, data.cell_blocks);

    coarse_solver =
      std::make_unique<PatchCoarseSolver<Operator>>(*op, *levels[0], *matrices[0], data);

    multigrid = std::make_unique<MultigridAlgorithm<BlockVectorType, LevelMatrix, Smoother>>(
      matrices, *coarse_solver, transfer, smoothers, layout->reduction.get_mpi_communicator());

    divergence_free_correction.reinit(*op,
                                      *layout,
                                      data.divergence_free_correction,
                                      initialize_dg_vector);
  }

  /*
   * Recomputes diagonals, eigenvalue estimates and the coarse solver after
   * a change of the operator.
   */
  void
  update()
  {
    unsigned int const n_continuous = levels.size();

    if(use_cell_blocks())
      cell_blocks.update();

    bool const only_dg = (data.coarse_correction == VertexPatchCoarseCorrection::None);
    for(unsigned int l = only_dg ? n_continuous : 1; l <= n_continuous; ++l)
    {
      bool const is_dg = (l == n_continuous);

      std::shared_ptr<dealii::DiagonalMatrix<BlockVectorType>> inverse_diagonal;
      if(not is_dg)
        inverse_diagonal = compute_inverse_diagonal(*levels[l], *op);
      else if(not use_cell_blocks())
        inverse_diagonal = compute_dg_inverse_diagonal();

      smoothers[l] = std::make_shared<Smoother>();
      smoothers[l]->initialize(*matrices[l],
                               (use_cell_blocks() and not is_dg) ?
                                 VertexPatchMultigridSmoother::Chebyshev :
                                 data.smoother,
                               data,
                               is_dg ? dg_space : levels[l]->get_space(),
                               inverse_diagonal,
                               [this](BlockVectorType & dst, BlockVectorType const & src) {
                                 cell_blocks.vmult(dst, src);
                               });
    }

    if(not only_dg)
      coarse_solver->update();

    divergence_free_correction.update();
  }

  /*
   * One V-cycle with initial guess zero, combined with the divergence-free
   * correction if selected.
   */
  void
  vmult(BlockVectorType & x, BlockVectorType const & b) const
  {
    divergence_free_correction.apply(
      x, b, [this](BlockVectorType & dst, BlockVectorType const & src) { apply_cycle(dst, src); });
  }

private:
  bool
  use_cell_blocks() const
  {
    return data.smoother == VertexPatchMultigridSmoother::BlockJacobi or
           data.smoother == VertexPatchMultigridSmoother::BlockGMRES;
  }

  /*
   * x = V b, see VertexPatchCoarseCorrection.
   */
  void
  apply_cycle(BlockVectorType & x, BlockVectorType const & b) const
  {
    if(data.coarse_correction == VertexPatchCoarseCorrection::None)
    {
      smoothers[smoothers.max_level()]->vmult(x, b);
      smoothers[smoothers.max_level()]->step(x, b);
    }
    else
    {
      multigrid->vmult(x, b);
    }
  }

  /*
   * Discontinuous level: point Jacobi with the diagonal of the operator in
   * every copy.
   */
  std::shared_ptr<dealii::DiagonalMatrix<BlockVectorType>>
  compute_dg_inverse_diagonal() const
  {
    VectorType inverse_diagonal;
    op->initialize_dof_vector(inverse_diagonal);
    op->calculate_inverse_diagonal(inverse_diagonal);

    auto diagonal = std::make_shared<dealii::DiagonalMatrix<BlockVectorType>>();
    initialize_dg_vector(diagonal->get_vector());
    for(unsigned int i = 0; i < diagonal->get_vector().n_blocks(); ++i)
      diagonal->get_vector().block(i) = inverse_diagonal;

    return diagonal;
  }

  Operator const *                 op     = nullptr;
  PatchLayout<dim, Number> const * layout = nullptr;
  VertexPatchMultigridData         data;

  std::function<void(BlockVectorType &)> initialize_dg_vector;

  std::vector<std::unique_ptr<ContinuousLevel<dim, Number>>> levels;

  dealii::MGLevelObject<std::shared_ptr<LevelMatrix>> matrices;
  dealii::MGLevelObject<std::shared_ptr<Smoother>>    smoothers;
  PatchTransfer<dim, Number>                          transfer;
  PatchSpace<BlockVectorType>                         dg_space;
  CellBlockInverse<Operator>                          cell_blocks;
  std::unique_ptr<PatchCoarseSolver<Operator>>        coarse_solver;

  std::unique_ptr<MultigridAlgorithm<BlockVectorType, LevelMatrix, Smoother>> multigrid;

  DivergenceFreeCorrection<Operator> divergence_free_correction;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_MULTIGRID_H_ */
