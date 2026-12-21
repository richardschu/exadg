/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_SINGLE_FIELD_SOLVERS_STRUCTURE_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_SINGLE_FIELD_SOLVERS_STRUCTURE_H_

// deal.II
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

// ExaDG
#include <exadg/fluid_structure_interaction/user_interface/application_base.h>
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/operators/adaptive_mesh_refinement.h>
#include <exadg/operators/finite_element.h>
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/structure/time_integration/time_int_gen_alpha.h>
#include <exadg/time_integration/restart.h>

namespace ExaDG
{
namespace FSI
{
template<int dim, typename Number>
class SolverStructure
{
public:
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;

  void
  setup(std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> application,
        MPI_Comm const                                              mpi_comm,
        bool const                                                  is_test,
        double const &                                              robin_parameter_in,
        VectorType *                                                extra_restart_vector = nullptr);

  void
  set_fsi_robin_parameters(std::set<dealii::types::boundary_id> const & boundary_IDs,
                           double const &                               robin_parameter) const;

  void
  mark_cells_coarsening_and_refinement(
    std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> const & application) const;

  void
  prepare_coarsening_and_refinement(
    std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> const & application);

  void
  execute_and_setup_after_coarsening_and_refinement(
    std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> const & application,
    double const                                                        robin_parameter_in);

  /*
   * Read the prestress state, see `PrestressMode::Read`: the displacement
   * `prestress_displacement` from the stress-free reference configuration to
   * the imaged geometry and the force `prestress_force` it is in equilibrium
   * with, and set up `mapping_reference` describing the stress-free reference
   * configuration.
   */
  void
  read_prestress_state(std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> application,
                       MPI_Comm const                                              mpi_comm);

  // grid and mapping of the imaged geometry, which the interface coupling
  // refers to
  std::shared_ptr<Grid<dim>>            grid;
  std::shared_ptr<dealii::Mapping<dim>> mapping;

  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;

  // mapping of the reference configuration of the structure, `mapping` except
  // for a prestressed start, where it describes the stress-free configuration
  std::shared_ptr<dealii::Mapping<dim> const>     mapping_reference;
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings_reference;
  std::shared_ptr<MappingDoFVector<dim, Number>>  mapping_dof_vector_reference;

  // prestressed start: displacement from the stress-free configuration to the
  // imaged geometry and the force it is in equilibrium with (empty otherwise)
  VectorType prestress_displacement;
  VectorType prestress_force;

  // matrix-free
  std::shared_ptr<MatrixFreeData<dim, Number>>     matrix_free_data;
  std::shared_ptr<dealii::MatrixFree<dim, Number>> matrix_free;

  // spatial discretization
  std::shared_ptr<Structure::Operator<dim, Number>> pde_operator;

  // temporal discretization
  std::shared_ptr<Structure::TimeIntGenAlpha<dim, Number>> time_integrator;

  // postprocessor
  std::shared_ptr<Structure::PostProcessor<dim, Number>> postprocessor;
};

template<int dim, typename Number>
void
SolverStructure<dim, Number>::setup(
  std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> application,
  MPI_Comm const                                              mpi_comm,
  bool const                                                  is_test,
  double const &                                              robin_parameter_in,
  VectorType *                                                extra_restart_vector)
{
  // setup application
  application->setup(grid, mapping, multigrid_mappings);

  if(multigrid_mappings != nullptr and multigrid_mappings->get_mapping_dof_vector() != nullptr)
  {
    grid->attach_mapping_dof_vector(multigrid_mappings->get_mapping_dof_vector());
  }

  FSI::PrestressData const & prestress = application->get_prestress_data();
  bool const                 inverse_analysis =
    application->get_parameters().problem_type == Structure::ProblemType::InverseAnalysis;

  mapping_reference            = mapping;
  multigrid_mappings_reference = multigrid_mappings;
  if(prestress.mode == FSI::PrestressMode::Read)
    read_prestress_state(application, mpi_comm);

  if(application->get_parameters().restarted_simulation)
  {
    restore_adapted_grid_for_restart(*grid,
                                     application->get_parameters().grid,
                                     application->get_parameters().restart_data,
                                     application->get_parameters().involves_h_multigrid(),
                                     mpi_comm);
  }

  // initialize postprocessor, i.e., get user parameters
  postprocessor = application->create_postprocessor();
  bool const setup_scalar_postprocessing_field =
    postprocessor->requires_scalar_postprocessing_field();
  bool const setup_vector_postprocessing_field =
    postprocessor->requires_vector_postprocessing_field();

  // setup spatial operator
  pde_operator =
    std::make_shared<Structure::Operator<dim, Number>>(grid,
                                                       mapping_reference,
                                                       multigrid_mappings_reference,
                                                       application->get_boundary_descriptor(),
                                                       application->get_field_functions(),
                                                       application->get_material_descriptor(),
                                                       application->get_parameters(),
                                                       "elasticity",
                                                       setup_scalar_postprocessing_field,
                                                       setup_vector_postprocessing_field,
                                                       mpi_comm);

  // initialize matrix_free
  matrix_free_data = std::make_shared<MatrixFreeData<dim, Number>>();
  matrix_free_data->append(pde_operator);

  matrix_free = std::make_shared<dealii::MatrixFree<dim, Number>>();
  matrix_free->reinit(*mapping_reference,
                      matrix_free_data->get_dof_handler_vector(),
                      matrix_free_data->get_constraint_vector(),
                      matrix_free_data->get_quadrature_vector(),
                      matrix_free_data->data);

  pde_operator->setup(matrix_free, matrix_free_data);

  if(prestress.mode == FSI::PrestressMode::Read)
  {
    // Copy into vectors of the operator, the vectors were read with the same
    // DoF numbering.
    VectorType tmp;
    pde_operator->initialize_dof_vector(tmp);
    tmp.copy_locally_owned_data_from(prestress_displacement);
    prestress_displacement = tmp;
    tmp.copy_locally_owned_data_from(prestress_force);
    prestress_force = tmp;

    // The fiber directions are given on the imaged geometry.
    if(prestress.pull_back_fiber_directions)
      pde_operator->update_material_fiber_directions(prestress_displacement);

    // The Robin springs are at rest in the imaged geometry.
    if(prestress.springs_at_imaged_geometry)
      pde_operator->set_robin_spring_rest_displacement(prestress_displacement);

    // Start from the prestressed state unless restarted.
    if(not application->get_parameters().restarted_simulation)
      pde_operator->set_initial_displacement(prestress_displacement);
  }

  // set up postprocessor
  postprocessor->setup(*pde_operator, application->get_parameters().restarted_simulation);

  // The inverse analysis is driven by the FSI driver, see `PrestressMode::Compute`.
  if(not inverse_analysis)
  {
    // initialize time integrator
    time_integrator = std::make_shared<Structure::TimeIntGenAlpha<dim, Number>>(
      pde_operator, postprocessor, application->get_parameters(), mpi_comm, is_test);

    if(extra_restart_vector != nullptr)
    {
      pde_operator->initialize_dof_vector(*extra_restart_vector);
      time_integrator->register_additional_restart_vector(extra_restart_vector);
    }

    if(prestress.mode == FSI::PrestressMode::Read)
    {
      time_integrator->register_additional_amr_vector(&prestress_displacement);
    }

    time_integrator->setup(application->get_parameters().restarted_simulation);
  }

  // Robin parameters need to be set *before* solver setup
  set_fsi_robin_parameters(application->get_boundary_descriptor()->neumann_cached_bc,
                           robin_parameter_in);
}

template<int dim, typename Number>
void
SolverStructure<dim, Number>::read_prestress_state(
  std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> application,
  MPI_Comm const                                              mpi_comm)
{
  Structure::Parameters const & param     = application->get_parameters();
  FSI::PrestressData const &    prestress = application->get_prestress_data();

  // DoFHandler with the same finite element and DoF numbering as the operator.
  dealii::DoFHandler<dim>                     dof_handler(*grid->triangulation);
  std::shared_ptr<dealii::FiniteElement<dim>> fe = create_finite_element<dim>(
    param.grid.element_type, false /* is_dg */, dim /* n_components */, param.degree);
  dof_handler.distribute_dofs(*fe);

  dealii::IndexSet const locally_relevant_dofs =
    dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);
  prestress_displacement.reinit(dof_handler.locally_owned_dofs(), locally_relevant_dofs, mpi_comm);
  prestress_force.reinit(prestress_displacement);

  std::vector<VectorType *> vectors{&prestress_displacement, &prestress_force};
  Structure::Operator<dim, Number>::read_vectors(
    param, prestress.restart_data("solid"), dof_handler, vectors, mpi_comm);

  // Stress-free reference configuration: imaged geometry minus the
  // displacement, as in the inverse analysis.
  VectorType shift(prestress_displacement);
  shift *= -1.0;
  shift.update_ghost_values();
  mapping_dof_vector_reference =
    std::make_shared<MappingDoFVector<dim, Number>>(param.mapping_degree);
  mapping_dof_vector_reference->initialize_mapping_from_dof_vector(mapping.get(),
                                                                   shift,
                                                                   dof_handler);
  mapping_reference = mapping_dof_vector_reference->get_mapping();
  grid->attach_mapping_dof_vector(mapping_dof_vector_reference);
  multigrid_mappings_reference =
    std::make_shared<MultigridMappings<dim, Number>>(mapping_dof_vector_reference,
                                                     param.mapping_degree_coarse_grids);

  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
  pcout << std::endl
        << "Prestressed start: read the stress-free reference configuration from "
        << prestress.get_directory() << std::endl
        << "  ||u_dia||_inf = " << std::scientific << std::setprecision(6)
        << prestress_displacement.linfty_norm() << std::endl
        << "  ||f||_2       = " << prestress_force.l2_norm() << std::endl;
}

template<int dim, typename Number>
void
SolverStructure<dim, Number>::set_fsi_robin_parameters(
  std::set<dealii::types::boundary_id> const & boundary_IDs,
  double const &                               robin_parameter) const
{
  pde_operator->set_fsi_robin_parameters(boundary_IDs, robin_parameter);
}

template<int dim, typename Number>
void
SolverStructure<dim, Number>::mark_cells_coarsening_and_refinement(
  std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> const & application) const
{
  auto const & param = application->get_parameters();

  dealii::Vector<float> estimated_error_per_cell;
  compute_kelly_error_estimator(
    *grid->triangulation,
    pde_operator->get_dof_handler(),
    pde_operator->get_affine_constraints_periodicity_and_hanging_nodes(),
    *mapping_reference,
    time_integrator->get_displacement_np(),
    param.degree + 1,
    estimated_error_per_cell);

  mark_cells_from_error_estimate(*grid->triangulation, estimated_error_per_cell, param.amr_data);
  limit_coarsening_and_refinement(*grid->triangulation, param.amr_data, grid->min_amr_level);
  GridUtilities::prepare_coarsening_and_refinement(*grid, param.grid);
}

template<int dim, typename Number>
void
SolverStructure<dim, Number>::prepare_coarsening_and_refinement(
  std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> const & application)
{
  GridUtilities::prepare_coarsening_and_refinement(*grid, application->get_parameters().grid);
  time_integrator->prepare_coarsening_and_refinement();
}

template<int dim, typename Number>
void
SolverStructure<dim, Number>::execute_and_setup_after_coarsening_and_refinement(
  std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> const & application,
  double const                                                        robin_parameter_in)
{
  auto const &               param     = application->get_parameters();
  FSI::PrestressData const & prestress = application->get_prestress_data();

  GridUtilities::execute_coarsening_and_refinement(*grid,
                                                   param.grid,
                                                   param.involves_h_multigrid(),
                                                   param.amr_data.preserve_boundary_cells);

  matrix_free.reset();
  matrix_free_data.reset();
  pde_operator->setup_after_coarsening_and_refinement();

  if(postprocessor != nullptr)
    postprocessor->setup_after_coarsening_and_refinement();

  time_integrator->interpolate_after_coarsening_and_refinement();

  if(prestress.mode == FSI::PrestressMode::Read)
  {
    if(prestress.pull_back_fiber_directions)
      pde_operator->update_material_fiber_directions(prestress_displacement);
    if(prestress.springs_at_imaged_geometry)
      pde_operator->set_robin_spring_rest_displacement(prestress_displacement);
    pde_operator->initialize_dof_vector(prestress_force);
    pde_operator->evaluate_unconstrained_internal_residual(prestress_force, prestress_displacement);
  }

  set_fsi_robin_parameters(application->get_boundary_descriptor()->neumann_cached_bc,
                           robin_parameter_in);
}

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_SINGLE_FIELD_SOLVERS_STRUCTURE_H_ */
