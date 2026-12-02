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
#include <deal.II/lac/precondition.h>
#include <deal.II/multigrid/mg_base.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_algorithm.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/multigrid/transfer_base.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_continuous_level.h>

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
 * Galerkin operator of a continuous patch level, see ContinuousLevel.
 */
template<typename Operator>
class ContinuousLevelMatrix : public PatchLevelMatrix<typename Operator::value_type>
{
public:
  typedef typename Operator::value_type                 Number;
  typedef typename PatchLevelMatrix<Number>::VectorType VectorType;
  static unsigned int const                             dim = Operator::dimension;

  ContinuousLevelMatrix(Operator const &                          op_in,
                        PatchLayout<dim, Number> const &          layout_in,
                        ContinuousLevel<dim, Number> const &      level_in,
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
  Operator const &                     op;
  PatchLayout<dim, Number> const &     layout;
  ContinuousLevel<dim, Number> const & level;

  mutable VectorType dg_src, dg_dst;
};

/*
 * Transfers between the levels of the patch multigrid method: levels
 * 0, ..., n - 1 are the continuous levels (coarse to fine), level n is the
 * discontinuous level.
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
    if(level == levels.size())
      levels[level - 1]->restrict_from_dg(dst, src);
    else
      levels[level]->restrict_and_add_to(*levels[level - 1], dst, src);
  }

  void
  prolongate_and_add(unsigned int const level, VectorType & dst, VectorType const & src) const final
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

private:
  std::vector<ContinuousLevel<dim, Number> const *> levels;

  mutable VectorType dg_temp;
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
 * cp-multigrid for the problems of all vertex patches at once (one V-cycle
 * of MultigridAlgorithm per vmult(), zero initial guess): discontinuous
 * patch space of degree k, continuous patch spaces of degrees k, ..., 1 with
 * Galerkin operators, Chebyshev smoothing with point Jacobi on all levels but
 * the coarsest one, PatchCoarseSolver on the coarsest level. All operations
 * are separate for each patch, i.e., the V-cycle is the same as running a
 * V-cycle on each patch.
 */
template<typename Operator>
class PatchMultigrid
{
public:
  typedef typename Operator::value_type                           Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  static unsigned int const                                       dim = Operator::dimension;

  typedef PatchLevelMatrix<Number> LevelMatrix;
  typedef dealii::
    PreconditionChebyshev<LevelMatrix, BlockVectorType, dealii::DiagonalMatrix<BlockVectorType>>
      Smoother;

  void
  reinit(Operator const &                               op_in,
         PatchLayout<dim, Number> const &               layout_in,
         VertexPatchMultigridData const &               data_in,
         std::function<void(BlockVectorType &)> const & initialize_dg_vector_in)
  {
    AssertThrow(layout_in.get_matrix_free()
                  .get_dof_handler(layout_in.get_dof_index())
                  .get_triangulation()
                  .all_reference_cells_are_hyper_cube(),
                dealii::ExcMessage(
                  "The patch multigrid method (VertexPatchSolver::Multigrid, "
                  "VertexPatchSolverPreconditioner::Multigrid) is only implemented for "
                  "hypercube cells."));

    op                   = &op_in;
    layout               = &layout_in;
    data                 = data_in;
    initialize_dg_vector = initialize_dg_vector_in;

    // discontinuous element: degree, 1d support points, positions of the
    // component-wise lexicographic values within the cell
    dealii::FiniteElement<dim> const & fe =
      layout->get_matrix_free().get_dof_handler(layout->get_dof_index()).get_fe();
    dealii::FiniteElement<dim> const & fe_base = fe.base_element(0);
    AssertThrow(fe_base.has_support_points(),
                dealii::ExcMessage("The patch multigrid method requires a nodal element."));

    unsigned int const degree       = fe_base.degree;
    unsigned int const n_components = fe.n_components();
    unsigned int const n_dg         = dealii::Utilities::pow(degree + 1, dim);

    std::vector<double> dg_points(degree + 1);
    for(unsigned int q = 0; q <= degree; ++q)
    {
      dg_points[q] = fe_base.get_unit_support_points()[q][0];
      for(unsigned int d = 1; d < dim; ++d)
        AssertThrow(std::abs(fe_base.get_unit_support_points()[q][d] -
                             fe_base.get_unit_support_points()[0][d]) < 1e-12,
                    dealii::ExcMessage(
                      "The element is expected to be numbered lexicographically."));
    }

    std::vector<unsigned int> dg_positions(n_components * n_dg);
    for(unsigned int j = 0; j < fe.n_dofs_per_cell(); ++j)
    {
      auto const [component, base_index]          = fe.system_to_component_index(j);
      dg_positions[component * n_dg + base_index] = j;
    }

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
        case PSequenceType::GoToOne:       p = 1;                                                break;
        case PSequenceType::DecreaseByOne: p = std::max(p-1, 1u);                                break;
        case PSequenceType::Bisect:        p = std::max(p/2, 1u);                                break;
        case PSequenceType::Manual:        p = (degree==3 and p==3) ? 2 : std::max(degree/2, 1u); break;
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
      levels.back()->reinit(*layout, level_degree, n_components, dg_points, dg_positions);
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

    coarse_solver =
      std::make_unique<PatchCoarseSolver<Operator>>(*op, *levels[0], *matrices[0], data);

    multigrid = std::make_unique<MultigridAlgorithm<BlockVectorType, LevelMatrix, Smoother>>(
      matrices, *coarse_solver, transfer, smoothers, layout->reduction.get_mpi_communicator());
  }

  /*
   * Recomputes diagonals, eigenvalue estimates and the coarse solver after
   * a change of the operator.
   */
  void
  update()
  {
    unsigned int const n_continuous = levels.size();

    for(unsigned int l = 1; l <= n_continuous; ++l)
    {
      typename Smoother::AdditionalData smoother_data;
      smoother_data.preconditioner      = (l == n_continuous) ?
                                            compute_dg_inverse_diagonal() :
                                            compute_inverse_diagonal(*levels[l], *op);
      smoother_data.degree              = data.smoother_iterations;
      smoother_data.smoothing_range     = data.smoothing_range;
      smoother_data.eig_cg_n_iterations = data.iterations_eigenvalue_estimation;

      smoothers[l] = std::make_shared<Smoother>();
      smoothers[l]->initialize(*matrices[l], smoother_data);
    }

    coarse_solver->update();
  }

  /*
   * One V-cycle with initial guess zero: x = V b.
   */
  void
  vmult(BlockVectorType & x, BlockVectorType const & b) const
  {
    multigrid->vmult(x, b);
  }

private:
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
  std::unique_ptr<PatchCoarseSolver<Operator>>        coarse_solver;

  std::unique_ptr<MultigridAlgorithm<BlockVectorType, LevelMatrix, Smoother>> multigrid;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_MULTIGRID_H_ */
