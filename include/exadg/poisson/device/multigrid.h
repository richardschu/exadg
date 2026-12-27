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

#ifndef EXADG_POISSON_DEVICE_MULTIGRID_H_
#define EXADG_POISSON_DEVICE_MULTIGRID_H_

// deal.II
#include <deal.II/fe/mapping_q.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/mg_smoother.h>
#include <deal.II/multigrid/mg_transfer_global_coarsening.h>
#include <deal.II/multigrid/mg_transfer_matrix_free.h>
#include <deal.II/multigrid/multigrid.h>

// ExaDG
#include <exadg/operators/constraints.h>
#include <exadg/poisson/device/laplace_operator.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/number_types.h>
#include <exadg/solvers_and_preconditioners/portable/geometric_transfer.h>

namespace ExaDG
{
namespace Poisson
{
namespace DeviceImplementation
{
/**
 * Geometric multigrid V-cycle with global coarsening of the mesh on the device. The polynomial
 * degree is the same on all levels. All levels use the number type in number_types.h.
 */
template<int dim, int degree, int n_components>
class MultigridPreconditioner
{
private:
  typedef PreconditionerNumber                               Number;
  typedef VectorDevice<Number>                               VectorType;
  typedef LaplaceOperator<dim, degree, n_components, Number> LevelOperator;

  typedef dealii::
    PreconditionChebyshev<LevelOperator, VectorType, typename LevelOperator::DiagonalType>
      ChebyshevSmoother;

  /**
   * Conjugate gradient method with point Jacobi preconditioner on the coarsest level.
   */
  class CoarseGridSolver : public dealii::MGCoarseGridBase<VectorType>
  {
  public:
    void
    initialize(LevelOperator const & level_operator_in, SolverData const & solver_data_in)
    {
      level_operator = &level_operator_in;
      solver_data    = solver_data_in;
    }

    void
    operator()(unsigned int const, VectorType & dst, VectorType const & src) const final
    {
      dealii::ReductionControl solver_control(solver_data.max_iter,
                                              solver_data.abs_tol,
                                              solver_data.rel_tol);

      dealii::SolverCG<VectorType> solver(solver_control);

      dst = Number(0.0);
      solver.solve(*level_operator, dst, src, *level_operator->get_inverse_diagonal());
    }

  private:
    LevelOperator const * level_operator = nullptr;
    SolverData            solver_data;
  };

public:
  template<typename NumberHost>
  MultigridPreconditioner(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
                          unsigned int const                          dof_index,
                          unsigned int const                          quad_index,
                          unsigned int const                          mapping_degree_coarse_grids,
                          dealii::AffineConstraints<Number> const &   affine_constraints,
                          std::map<dealii::types::boundary_id, dealii::ComponentMask> const &
                            map_boundary_id_to_component_mask,
                          GridUtilities::PeriodicFacePairs<dim> const & periodic_face_pairs,
                          MultigridData const &                         data)
    : triangulations(dealii::MGTransferGlobalCoarseningTools::create_geometric_coarsening_sequence(
        matrix_free.get_dof_handler(dof_index).get_triangulation())),
      max_level(triangulations.size() - 1)
  {
    unsigned int constexpr min_level = 0;

    dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);

    dealii::MappingQ<dim> const mapping_coarse_grids(mapping_degree_coarse_grids);

    dof_handlers.resize(min_level, max_level);
    constraints.resize(min_level, max_level);
    operators.resize(min_level, max_level);

    for(unsigned int level = min_level; level <= max_level; ++level)
    {
      if(level == max_level)
      {
        dof_handlers[level] = &dof_handler;
        constraints[level].copy_from(affine_constraints);

        operators[level].initialize(matrix_free, constraints[level], dof_index, quad_index);
      }
      else
      {
        auto level_dof_handler = std::make_shared<dealii::DoFHandler<dim>>(*triangulations[level]);
        level_dof_handler->distribute_dofs(dof_handler.get_fe());
        coarse_dof_handlers.push_back(level_dof_handler);
        dof_handlers[level] = level_dof_handler.get();

        dealii::AffineConstraints<Number> & level_constraints = constraints[level];
        add_hanging_node_and_periodicity_constraints(level_constraints,
                                                     periodic_face_pairs,
                                                     *level_dof_handler);
        add_homogeneous_dirichlet_constraints(level_constraints,
                                              *level_dof_handler,
                                              map_boundary_id_to_component_mask);
        level_constraints.close();

        dealii::MatrixFree<dim, Number>                          level_matrix_free;
        typename dealii::MatrixFree<dim, Number>::AdditionalData additional_data;
        additional_data.tasks_parallel_scheme =
          dealii::MatrixFree<dim, Number>::AdditionalData::none;
        additional_data.mapping_update_flags = dealii::update_gradients | dealii::update_JxW_values;
        level_matrix_free.reinit(mapping_coarse_grids,
                                 *level_dof_handler,
                                 level_constraints,
                                 dealii::QGauss<1>(degree + 1),
                                 additional_data);

        operators[level].initialize(level_matrix_free, level_constraints, 0, 0);
      }
    }

    // transfer
    two_level_transfers.resize(min_level, max_level);
    for(unsigned int level = min_level; level < max_level; ++level)
      two_level_transfers[level + 1].reinit(*dof_handlers[level + 1],
                                            *dof_handlers[level],
                                            constraints[level + 1],
                                            constraints[level],
                                            operators[level + 1].get_group_partitioner(),
                                            operators[level].get_group_partitioner());

    for(unsigned int level = min_level; level <= max_level; ++level)
      gather_constrained_dofs(constraints[level], operators[level].get_group_partitioner());

    transfer = std::make_shared<Transfer>(two_level_transfers,
                                          [&](unsigned int const level, VectorType & vector) {
                                            operators[level].initialize_dof_vector(vector);
                                          });

    // smoother
    dealii::MGLevelObject<typename ChebyshevSmoother::AdditionalData> smoother_data(min_level,
                                                                                    max_level);
    for(unsigned int level = min_level; level <= max_level; ++level)
    {
      smoother_data[level].preconditioner  = operators[level].get_inverse_diagonal();
      smoother_data[level].smoothing_range = data.smoother_data.smoothing_range;
      smoother_data[level].degree          = data.smoother_data.iterations;
      smoother_data[level].eig_cg_n_iterations =
        data.smoother_data.iterations_eigenvalue_estimation;
      smoother_data[level].constraints.copy_from(constraints[level]);
    }
    smoother.initialize(operators, smoother_data);

    // coarse grid solver
    coarse_grid_solver.initialize(operators[min_level], data.coarse_problem.solver_data);

    // multigrid algorithm
    matrix.initialize(operators);
    multigrid = std::make_shared<dealii::Multigrid<VectorType>>(
      matrix, coarse_grid_solver, *transfer, smoother, smoother, min_level, max_level);

    multigrid->defect.resize(min_level, max_level);
    for(unsigned int level = min_level; level <= max_level; ++level)
      operators[level].initialize_dof_vector(multigrid->defect[level]);
  }

  template<typename NumberKrylov>
  void
  vmult(VectorDevice<NumberKrylov> & dst, VectorDevice<NumberKrylov> const & src) const
  {
    for(unsigned int level = 0; level < max_level; ++level)
      multigrid->defect[level] = Number(0.0);
    copy_on_device(multigrid->defect[max_level], src);

    multigrid->cycle();

    copy_on_device(dst, multigrid->solution[max_level]);
  }

private:
  /**
   * Replaces the constraints of this rank by the constrained degrees of freedom of all ranks that
   * share the device, without the entries of the constraints. This is sufficient for the smoother.
   */
  static void
  gather_constrained_dofs(dealii::AffineConstraints<Number> &       constraints,
                          ExaDG::Portable::GroupPartitioner const & partitioner)
  {
    ExaDG::Portable::RankGroup const & group = partitioner.get_group();
    if(group.size() == 1)
      return;

    std::vector<dealii::types::global_dof_index> constrained_dofs;
    for(auto const & line : constraints.get_lines())
      if(constraints.get_locally_owned_indices().is_element(line.index))
        constrained_dofs.push_back(line.index);

    auto const constrained_dofs_group =
      dealii::Utilities::MPI::gather(group.get_communicator(), constrained_dofs, group.get_owner());

    // The range and the gathered indices are empty if this rank is not the owner of the device.
    dealii::IndexSet const & owned = partitioner.get_partitioner()->locally_owned_range();
    constraints.reinit(owned, owned);
    for(auto const & dofs : constrained_dofs_group)
      for(auto const dof : dofs)
        constraints.constrain_dof_to_zero(dof);
    constraints.close();
  }

  typedef dealii::MGTransferMatrixFree<dim, Number, dealii::MemorySpace::Default> Transfer;

  std::vector<std::shared_ptr<dealii::Triangulation<dim> const>> triangulations;

  unsigned int const max_level;

  std::vector<std::shared_ptr<dealii::DoFHandler<dim>>>    coarse_dof_handlers;
  dealii::MGLevelObject<dealii::DoFHandler<dim> const *>   dof_handlers;
  dealii::MGLevelObject<dealii::AffineConstraints<Number>> constraints;
  dealii::MGLevelObject<LevelOperator>                     operators;

  dealii::MGLevelObject<ExaDG::Portable::GeometricTransfer<dim, Number>> two_level_transfers;
  std::shared_ptr<Transfer>                                              transfer;

  dealii::MGSmootherRelaxation<LevelOperator, ChebyshevSmoother, VectorType> smoother;

  CoarseGridSolver coarse_grid_solver;

  dealii::mg::Matrix<VectorType> matrix;

  std::shared_ptr<dealii::Multigrid<VectorType>> multigrid;
};

} // namespace DeviceImplementation
} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_DEVICE_MULTIGRID_H_ */
