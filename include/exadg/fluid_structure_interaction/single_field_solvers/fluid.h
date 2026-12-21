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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_SINGLE_FIELD_SOLVERS_FLUID_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_SINGLE_FIELD_SOLVERS_FLUID_H_

// ExaDG
#include <exadg/fluid_structure_interaction/user_interface/application_base.h>
#include <exadg/grid/mapping_deformation_poisson.h>
#include <exadg/grid/mapping_deformation_structure.h>
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/create_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_coupled.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_dual_splitting.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_pressure_correction.h>
#include <exadg/incompressible_navier_stokes/time_integration/create_time_integrator.h>
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf_coupled_solver.h>
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf_dual_splitting.h>
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf_pressure_correction.h>
#include <exadg/operators/adaptive_mesh_refinement.h>
#include <exadg/time_integration/restart.h>
#include <exadg/utilities/timer_tree.h>

namespace ExaDG
{
namespace FSI
{
template<int dim, typename Number>
class SolverFluid
{
public:
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;

  SolverFluid()
  {
    timer_tree = std::make_shared<TimerTree>();
  }

  void
  setup(std::shared_ptr<FluidFSI::ApplicationBase<dim, Number>> application,
        MPI_Comm const                                          mpi_comm,
        bool const                                              is_test,
        VectorType *                                            extra_restart_vector = nullptr);

  void
  solve_ale() const;

  void
  mark_cells_coarsening_and_refinement(
    std::shared_ptr<FluidFSI::ApplicationBase<dim, Number>> const & application) const;

  void
  prepare_coarsening_and_refinement(
    std::shared_ptr<FluidFSI::ApplicationBase<dim, Number>> const & application);

  void
  execute_and_setup_after_coarsening_and_refinement(
    std::shared_ptr<FluidFSI::ApplicationBase<dim, Number>> const & application,
    double const                                                    time);

  std::shared_ptr<TimerTree>
  get_timings_ale() const;

  // grid and mapping
  std::shared_ptr<Grid<dim>>            grid;
  std::shared_ptr<dealii::Mapping<dim>> mapping;

  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;

  // spatial discretization
  std::shared_ptr<IncNS::SpatialOperatorBase<dim, Number>> pde_operator;

  // temporal discretization
  std::shared_ptr<IncNS::TimeIntBDF<dim, Number>> time_integrator;

  // Postprocessor
  std::shared_ptr<IncNS::PostProcessorBase<dim, Number>> postprocessor;

  // ALE mapping
  std::shared_ptr<DeformedMappingBase<dim, Number>> ale_mapping;

  std::shared_ptr<MultigridMappings<dim, Number>> ale_multigrid_mappings;

  // ALE helper functions required by fluid time integrator
  std::shared_ptr<HelpersALE<dim, Number>> helpers_ale;

  /*
   * Computation time (wall clock time).
   */
  std::shared_ptr<TimerTree> timer_tree;
};

template<int dim, typename Number>
void
SolverFluid<dim, Number>::setup(std::shared_ptr<FluidFSI::ApplicationBase<dim, Number>> application,
                                MPI_Comm const                                          mpi_comm,
                                bool const                                              is_test,
                                VectorType * extra_restart_vector)
{
  // setup application
  application->setup(grid, mapping, multigrid_mappings);

  if(multigrid_mappings != nullptr and multigrid_mappings->get_mapping_dof_vector() != nullptr)
  {
    grid->attach_mapping_dof_vector(multigrid_mappings->get_mapping_dof_vector());
  }

  if(application->get_parameters().restarted_simulation)
  {
    restore_adapted_grid_for_restart(*grid,
                                     application->get_parameters().grid,
                                     application->get_parameters().restart_data,
                                     application->get_parameters().involves_h_multigrid(),
                                     mpi_comm);
  }

  // ALE: create grid motion object
  if(application->get_parameters().mesh_movement_type == IncNS::MeshMovementType::Poisson)
  {
    ale_mapping = std::make_shared<Poisson::DeformedMapping<dim, Number>>(
      grid,
      mapping,
      multigrid_mappings,
      application->get_boundary_descriptor_ale_poisson(),
      application->get_field_functions_ale_poisson(),
      application->get_parameters_ale_poisson(),
      "Poisson",
      mpi_comm);
  }
  else if(application->get_parameters().mesh_movement_type == IncNS::MeshMovementType::Elasticity)
  {
    ale_mapping = std::make_shared<Structure::DeformedMapping<dim, Number>>(
      grid,
      mapping,
      multigrid_mappings,
      application->get_boundary_descriptor_ale_elasticity(),
      application->get_field_functions_ale_elasticity(),
      application->get_material_descriptor_ale_elasticity(),
      application->get_parameters_ale_elasticity(),
      "ale_elasticity",
      false /* setup_scalar_postprocessing_field */,
      false /* setup_vector_postprocessing_field */,
      mpi_comm);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("not implemented."));
  }

  ale_multigrid_mappings = std::make_shared<MultigridMappings<dim, Number>>(
    ale_mapping, application->get_parameters().mapping_degree_coarse_grids);

  // initialize pde_operator
  pde_operator = IncNS::create_operator<dim, Number>(grid,
                                                     ale_mapping->get_mapping(),
                                                     ale_multigrid_mappings,
                                                     application->get_boundary_descriptor(),
                                                     application->get_field_functions(),
                                                     application->get_parameters(),
                                                     "fluid",
                                                     mpi_comm);

  // setup Navier-Stokes operator
  pde_operator->setup();

  // setup postprocessor
  postprocessor = application->create_postprocessor();
  postprocessor->setup(*pde_operator, application->get_parameters().restarted_simulation);

  // setup time integrator before calling setup_solvers (this is necessary since the setup
  // of the solvers depends on quantities such as the time_step_size or gamma0!)
  AssertThrow(application->get_parameters().solver_type == IncNS::SolverType::Unsteady,
              dealii::ExcMessage("Invalid parameter in context of fluid-structure interaction."));

  // initialize time_integrator
  helpers_ale = std::make_shared<HelpersALE<dim, Number>>();

  // The solver info contains wall times, which are not printed in tests.
  helpers_ale->move_grid = [&, is_test, application](double const & time) {
    ale_mapping->update(time,
                        time_integrator->print_solver_info() and not(is_test),
                        this->time_integrator->get_number_of_time_steps());
    application->update_after_grid_motion(time);
  };

  helpers_ale->update_pde_operator_after_grid_motion = [&]() {
    pde_operator->update_after_grid_motion(true /* update_matrix_free */);
  };

  helpers_ale->fill_grid_coordinates_vector = [&](VectorType &                    grid_coordinates,
                                                  dealii::DoFHandler<dim> const & dof_handler) {
    ale_mapping->fill_grid_coordinates_vector(grid_coordinates, dof_handler);
  };

  time_integrator = IncNS::create_time_integrator<dim, Number>(
    pde_operator, helpers_ale, postprocessor, application->get_parameters(), mpi_comm, is_test);

  if(extra_restart_vector != nullptr)
  {
    pde_operator->initialize_vector_velocity(*extra_restart_vector);
    time_integrator->register_additional_restart_vector_velocity(extra_restart_vector);
  }

  time_integrator->setup(application->get_parameters().restarted_simulation);
}

template<int dim, typename Number>
void
SolverFluid<dim, Number>::solve_ale() const
{
  dealii::Timer timer;
  timer.restart();

  dealii::Timer sub_timer;

  sub_timer.restart();
  helpers_ale->move_grid(time_integrator->get_next_time());
  timer_tree->insert({"ALE", "Solve and reinit mapping"}, sub_timer.wall_time());

  sub_timer.restart();
  helpers_ale->update_pde_operator_after_grid_motion();
  timer_tree->insert({"ALE", "Update matrix-free / PDE operator"}, sub_timer.wall_time());

  sub_timer.restart();
  time_integrator->ale_update();
  timer_tree->insert({"ALE", "Update time integrator"}, sub_timer.wall_time());

  timer_tree->insert({"ALE"}, timer.wall_time());
}

template<int dim, typename Number>
void
SolverFluid<dim, Number>::mark_cells_coarsening_and_refinement(
  std::shared_ptr<FluidFSI::ApplicationBase<dim, Number>> const & application) const
{
  auto const & param = application->get_parameters();

  std::vector<dealii::Vector<float>> field_errors(2);
  compute_kelly_error_estimator(*grid->triangulation,
                                pde_operator->get_dof_handler_u(),
                                pde_operator->get_constraint_u(),
                                *pde_operator->get_mapping(),
                                time_integrator->get_velocity_np(),
                                param.degree_u + 1,
                                field_errors[0]);

  unsigned int const degree_p = param.get_degree_p(param.degree_u);
  compute_kelly_error_estimator(*grid->triangulation,
                                pde_operator->get_dof_handler_p(),
                                pde_operator->get_constraint_p(),
                                *pde_operator->get_mapping(),
                                time_integrator->get_pressure_np(),
                                degree_p + 1,
                                field_errors[1]);

  dealii::Vector<float> combined_error;
  combine_cell_error_estimates(*grid->triangulation, field_errors, {1.0, 1.0}, combined_error);

  mark_cells_from_error_estimate(*grid->triangulation, combined_error, param.amr_data);
  limit_coarsening_and_refinement(*grid->triangulation, param.amr_data, grid->min_amr_level);
  GridUtilities::prepare_coarsening_and_refinement(*grid, param.grid);
}

template<int dim, typename Number>
void
SolverFluid<dim, Number>::prepare_coarsening_and_refinement(
  std::shared_ptr<FluidFSI::ApplicationBase<dim, Number>> const & application)
{
  GridUtilities::prepare_coarsening_and_refinement(*grid, application->get_parameters().grid);
  if(ale_mapping != nullptr)
    ale_mapping->prepare_coarsening_and_refinement();
  if(postprocessor != nullptr)
    postprocessor->prepare_coarsening_and_refinement();
  time_integrator->prepare_coarsening_and_refinement();
}

template<int dim, typename Number>
void
SolverFluid<dim, Number>::execute_and_setup_after_coarsening_and_refinement(
  std::shared_ptr<FluidFSI::ApplicationBase<dim, Number>> const & application,
  double const                                                    time)
{
  auto const & param = application->get_parameters();
  bool const   involves_h_mg =
    param.involves_h_multigrid() or
    (param.mesh_movement_type == IncNS::MeshMovementType::Poisson and
     application->get_parameters_ale_poisson().involves_h_multigrid()) or
    (param.mesh_movement_type == IncNS::MeshMovementType::Elasticity and
     application->get_parameters_ale_elasticity().involves_h_multigrid());
  GridUtilities::execute_coarsening_and_refinement(*grid,
                                                   param.grid,
                                                   involves_h_mg,
                                                   param.amr_data.preserve_boundary_cells);

  if(ale_mapping != nullptr)
  {
    ale_mapping->setup_after_coarsening_and_refinement(time);
    application->update_after_grid_motion(time);
  }

  pde_operator->setup_after_coarsening_and_refinement();

  if(postprocessor != nullptr)
  {
    postprocessor->setup_after_coarsening_and_refinement();
    postprocessor->interpolate_after_coarsening_and_refinement();
  }

  time_integrator->interpolate_after_coarsening_and_refinement();
}

template<int dim, typename Number>
std::shared_ptr<TimerTree>
SolverFluid<dim, Number>::get_timings_ale() const
{
  return timer_tree;
}

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_SINGLE_FIELD_SOLVERS_FLUID_H_ */
