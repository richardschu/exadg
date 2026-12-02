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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_MULTIGRID_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_MULTIGRID_H_

// C/C++
#include <memory>
#include <vector>

// deal.II
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/precondition.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch/patch_continuous_level.h>

namespace ExaDG
{
namespace VertexPatch
{
/*
 * Matrix interface of the discontinuous patch operator for
 * dealii::PreconditionChebyshev.
 */
template<typename Operator>
class DiscontinuousLevelMatrix : public dealii::EnableObserverPointer
{
public:
  typedef typename Operator::value_type                           Number;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> VectorType;
  static unsigned int const                                       dim = Operator::dimension;

  DiscontinuousLevelMatrix(Operator const & op_in, PatchLayout<dim, Number> const & layout_in)
    : op(op_in), layout(layout_in)
  {
  }

  void
  vmult(VectorType & dst, VectorType const & src) const
  {
    op.apply_patch_operator(dst, src, layout);
  }

  dealii::types::global_dof_index
  m() const
  {
    return op.m() * layout.n_copies;
  }

  Number
  el(unsigned int const, unsigned int const) const
  {
    AssertThrow(false, dealii::ExcNotImplemented());
    return 0.0;
  }

private:
  Operator const &                 op;
  PatchLayout<dim, Number> const & layout;
};

/*
 * Galerkin operator of a continuous patch level, see ContinuousLevel.
 */
template<typename Operator>
class ContinuousLevelMatrix : public dealii::EnableObserverPointer
{
public:
  typedef typename Operator::value_type                           Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  static unsigned int const                                       dim = Operator::dimension;

  ContinuousLevelMatrix(Operator const &                               op_in,
                        PatchLayout<dim, Number> const &               layout_in,
                        ContinuousLevel<dim, Number> const &           level_in,
                        std::function<void(BlockVectorType &)> const & initialize_dg_vector)
    : op(op_in), layout(layout_in), level(level_in)
  {
    initialize_dg_vector(dg_src);
    initialize_dg_vector(dg_dst);
  }

  void
  vmult(VectorType & dst, VectorType const & src) const
  {
    level.prolongate_to_dg(dg_src, src);
    op.apply_patch_operator(dg_dst, dg_src, layout);
    dst = 0.0;
    level.restrict_from_dg(dst, dg_dst);
  }

  dealii::types::global_dof_index
  m() const
  {
    if(size_cache == 0)
    {
      VectorType v;
      level.initialize_dof_vector(v);
      size_cache = v.size();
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
  Operator const &                     op;
  PatchLayout<dim, Number> const &     layout;
  ContinuousLevel<dim, Number> const & level;

  mutable BlockVectorType                 dg_src, dg_dst;
  mutable dealii::types::global_dof_index size_cache = 0;
};

/*
 * cp-multigrid for the problems of all vertex patches at once (one V-cycle
 * per vmult(), zero initial guess): discontinuous patch space of degree k,
 * continuous patch spaces of degrees k, ..., 1 with Galerkin operators,
 * Chebyshev smoothing with point Jacobi on all levels but the coarsest one.
 * The coarse problems are block diagonal (one block of size n_components
 * per patch). All operations are separate for each patch, i.e., the
 * V-cycle is the same as running a V-cycle on each patch.
 */
template<typename Operator>
class PatchMultigrid
{
public:
  typedef typename Operator::value_type                           Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  static unsigned int const                                       dim = Operator::dimension;

  typedef DiscontinuousLevelMatrix<Operator> DGMatrix;
  typedef ContinuousLevelMatrix<Operator>    CGMatrix;

  typedef dealii::
    PreconditionChebyshev<DGMatrix, BlockVectorType, dealii::DiagonalMatrix<BlockVectorType>>
      DGSmoother;
  typedef dealii::PreconditionChebyshev<CGMatrix, VectorType, dealii::DiagonalMatrix<VectorType>>
    CGSmoother;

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

    levels.clear();
    matrices.clear();
    for(unsigned int const level_degree : degrees)
    {
      levels.push_back(std::make_unique<ContinuousLevel<dim, Number>>());
      levels.back()->reinit(*layout, level_degree, n_components, dg_points, dg_positions);
      matrices.push_back(
        std::make_unique<CGMatrix>(*op, *layout, *levels.back(), initialize_dg_vector));
    }

    dg_matrix = std::make_unique<DGMatrix>(*op, *layout);

    unsigned int const n_levels = levels.size();
    defects.resize(n_levels);
    solutions.resize(n_levels);
    temps.resize(n_levels);
    for(unsigned int l = 0; l < n_levels; ++l)
    {
      levels[l]->initialize_dof_vector(defects[l]);
      levels[l]->initialize_dof_vector(solutions[l]);
      levels[l]->initialize_dof_vector(temps[l]);
    }
    initialize_dg_vector(dg_temp);

    coarse_krylov.reset();
    if(data.coarse_solver != VertexPatchCoarseSolver::Direct)
      coarse_krylov = create_krylov_solver(data.coarse_solver == VertexPatchCoarseSolver::GMRES,
                                           levels[0]->get_space(),
                                           data.coarse_solver_data);
  }

  /*
   * Recomputes diagonals, eigenvalue estimates and the coarse solver after
   * a change of the operator.
   */
  void
  update()
  {
    // discontinuous level: point Jacobi with the diagonal of the operator
    {
      VectorType inverse_diagonal;
      op->initialize_dof_vector(inverse_diagonal);
      op->calculate_inverse_diagonal(inverse_diagonal);

      auto diagonal = std::make_shared<dealii::DiagonalMatrix<BlockVectorType>>();
      initialize_dg_vector(diagonal->get_vector());
      for(unsigned int i = 0; i < diagonal->get_vector().n_blocks(); ++i)
        diagonal->get_vector().block(i) = inverse_diagonal;

      typename DGSmoother::AdditionalData smoother_data;
      smoother_data.preconditioner      = diagonal;
      smoother_data.degree              = data.smoother_iterations;
      smoother_data.smoothing_range     = data.smoothing_range;
      smoother_data.eig_cg_n_iterations = data.iterations_eigenvalue_estimation;

      dg_smoother = std::make_unique<DGSmoother>();
      dg_smoother->initialize(*dg_matrix, smoother_data);
    }

    // continuous levels
    cg_smoothers.clear();
    cg_smoothers.resize(levels.size());
    for(unsigned int l = 0; l < levels.size(); ++l)
    {
      VectorType diagonal;
      levels[l]->compute_diagonal(*op, diagonal);

      auto inverse_diagonal = std::make_shared<dealii::DiagonalMatrix<VectorType>>();
      levels[l]->initialize_dof_vector(inverse_diagonal->get_vector());
      for(unsigned int k = 0; k < diagonal.locally_owned_size(); ++k)
        inverse_diagonal->get_vector().local_element(k) =
          diagonal.local_element(k) != Number(0.0) ? Number(1.0) / diagonal.local_element(k) :
                                                     Number(0.0);

      if(l == 0)
      {
        coarse_inverse_diagonal = inverse_diagonal;
        continue;
      }

      typename CGSmoother::AdditionalData smoother_data;
      smoother_data.preconditioner      = inverse_diagonal;
      smoother_data.degree              = data.smoother_iterations;
      smoother_data.smoothing_range     = data.smoothing_range;
      smoother_data.eig_cg_n_iterations = data.iterations_eigenvalue_estimation;

      cg_smoothers[l] = std::make_unique<CGSmoother>();
      cg_smoothers[l]->initialize(*matrices[l], smoother_data);
    }

    if(data.coarse_solver == VertexPatchCoarseSolver::Direct)
      compute_coarse_blocks();
  }

  /*
   * One V-cycle with initial guess zero: x = V b.
   */
  void
  vmult(BlockVectorType & x, BlockVectorType const & b) const
  {
    unsigned int const top = levels.size() - 1;

    // pre-smoothing
    dg_smoother->vmult(x, b);

    // residual, restriction to the continuous level of the same degree
    dg_matrix->vmult(dg_temp, x);
    dg_temp.sadd(-1.0, 1.0, b);
    defects[top] = 0.0;
    levels[top]->restrict_from_dg(defects[top], dg_temp);

    continuous_cycle(top);

    levels[top]->prolongate_to_dg(dg_temp, solutions[top]);
    x += dg_temp;

    // post-smoothing
    dg_smoother->step(x, b);
  }

private:
  void
  continuous_cycle(unsigned int const l) const
  {
    if(l == 0)
    {
      coarse_solve(solutions[0], defects[0]);
      return;
    }

    cg_smoothers[l]->vmult(solutions[l], defects[l]);

    matrices[l]->vmult(temps[l], solutions[l]);
    temps[l].sadd(-1.0, 1.0, defects[l]);
    defects[l - 1] = 0.0;
    levels[l]->restrict_and_add_to(*levels[l - 1], defects[l - 1], temps[l]);

    continuous_cycle(l - 1);

    levels[l]->prolongate_and_add_from(*levels[l - 1], solutions[l], solutions[l - 1]);

    cg_smoothers[l]->step(solutions[l], defects[l]);
  }

  void
  coarse_solve(VectorType & x, VectorType const & b) const
  {
    if(data.coarse_solver == VertexPatchCoarseSolver::Direct)
    {
      unsigned int const n_c = levels[0]->get_n_components();
      for(unsigned int block = 0; block < levels[0]->n_owned_blocks(); ++block)
        for(unsigned int c = 0; c < n_c; ++c)
        {
          double sum = 0.0;
          for(unsigned int cc = 0; cc < n_c; ++cc)
            sum += coarse_blocks[(block * n_c + c) * n_c + cc] * b.local_element(block * n_c + cc);
          x.local_element(block * n_c + c) = sum;
        }
    }
    else
    {
      VectorType const & inverse_diagonal = coarse_inverse_diagonal->get_vector();
      coarse_krylov->solve(
        x,
        b,
        [&](VectorType & dst, VectorType const & src) { matrices[0]->vmult(dst, src); },
        [&](VectorType & dst, VectorType const & src) {
          dst = src;
          dst.scale(inverse_diagonal);
        },
        true /* zero initial guess */);
    }
  }

  /*
   * Coarse level (degree 1): one slot per patch and component, the operator
   * is block diagonal. The blocks are probed with one vector per component.
   */
  void
  compute_coarse_blocks()
  {
    ContinuousLevel<dim, Number> const & coarse = *levels[0];
    AssertThrow(coarse.get_degree() == 1, dealii::ExcInternalError());

    unsigned int const n_c      = coarse.get_n_components();
    unsigned int const n_blocks = coarse.n_owned_blocks();

    coarse_blocks.assign(n_blocks * n_c * n_c, 0.0);

    VectorType probe, result;
    coarse.initialize_dof_vector(probe);
    coarse.initialize_dof_vector(result);
    for(unsigned int c = 0; c < n_c; ++c)
    {
      probe = 0.0;
      for(unsigned int block = 0; block < n_blocks; ++block)
        probe.local_element(block * n_c + c) = 1.0;

      matrices[0]->vmult(result, probe);

      for(unsigned int block = 0; block < n_blocks; ++block)
        for(unsigned int cc = 0; cc < n_c; ++cc)
          coarse_blocks[(block * n_c + cc) * n_c + c] = result.local_element(block * n_c + cc);
    }

    dealii::FullMatrix<double> matrix(n_c, n_c);
    for(unsigned int block = 0; block < n_blocks; ++block)
    {
      for(unsigned int c = 0; c < n_c; ++c)
        for(unsigned int cc = 0; cc < n_c; ++cc)
          matrix(c, cc) = coarse_blocks[(block * n_c + c) * n_c + cc];
      matrix.gauss_jordan();
      for(unsigned int c = 0; c < n_c; ++c)
        for(unsigned int cc = 0; cc < n_c; ++cc)
          coarse_blocks[(block * n_c + c) * n_c + cc] = matrix(c, cc);
    }
  }

  Operator const *                 op     = nullptr;
  PatchLayout<dim, Number> const * layout = nullptr;
  VertexPatchMultigridData         data;

  std::function<void(BlockVectorType &)> initialize_dg_vector;

  std::unique_ptr<DGMatrix>                                  dg_matrix;
  std::vector<std::unique_ptr<ContinuousLevel<dim, Number>>> levels;
  std::vector<std::unique_ptr<CGMatrix>>                     matrices;

  std::unique_ptr<DGSmoother>              dg_smoother;
  std::vector<std::unique_ptr<CGSmoother>> cg_smoothers;

  std::shared_ptr<dealii::DiagonalMatrix<VectorType>>                coarse_inverse_diagonal;
  std::vector<double>                                                coarse_blocks;
  std::unique_ptr<BatchedKrylov::SolverBase<PatchSpace<VectorType>>> coarse_krylov;

  mutable std::vector<VectorType> defects, solutions, temps;
  mutable BlockVectorType         dg_temp;
};

} // namespace VertexPatch
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_MULTIGRID_H_ */
