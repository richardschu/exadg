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

// ExaDG
#include <exadg/fluid_structure_interaction/driver.h>
#include <exadg/grid/marked_vertices.h>
#include <exadg/utilities/print_general_infos.h>

namespace ExaDG
{
namespace FSI
{
template<int dim, typename Number>
Driver<dim, Number>::Driver(std::string const &                           input_file,
                            MPI_Comm const &                              comm,
                            std::shared_ptr<ApplicationBase<dim, Number>> app,
                            bool const                                    is_test)
  : mpi_comm(comm),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0),
    is_test(is_test),
    application(app)
{
  print_general_info<Number>(pcout, mpi_comm, is_test);

  dealii::ParameterHandler prm;
  parameters.add_parameters(prm);
  prm.parse_input(input_file, "", true, true);

  structure = std::make_shared<SolverStructure<dim, Number>>();
  fluid     = std::make_shared<SolverFluid<dim, Number>>();

  partitioned_solver = std::make_shared<PartitionedSolver<dim, Number>>(parameters, mpi_comm);
}

template<int dim, typename Number>
void
Driver<dim, Number>::setup()
{
  dealii::Timer timer;
  timer.restart();

  pcout << std::endl << "Setting up fluid-structure interaction solver:" << std::endl;

  // setup fluid
  {
    dealii::Timer timer_local;

    VectorType * fluid_traction_restart =
      (parameters.traction_transfer == TractionTransfer::PointEvaluation) ? &traction_fluid_np :
                                                                            nullptr;
    fluid->setup(application->fluid, mpi_comm, is_test, fluid_traction_restart);

    timer_tree.insert({"FSI", "Setup", "Fluid"}, timer_local.wall_time());
  }

  // setup structure
  {
    dealii::Timer timer_local;

    VectorType * structure_traction_restart =
      (parameters.traction_transfer == TractionTransfer::Residual) ? &traction_fluid_np : nullptr;
    structure->setup(application->structure,
                     mpi_comm,
                     is_test,
                     compute_robin_parameter(),
                     structure_traction_restart);

    timer_tree.insert({"FSI", "Setup", "Structure"}, timer_local.wall_time());
  }

  setup_interface_coupling();

  if(parameters.coupling_scheme == CouplingScheme::Partitioned)
  {
    partitioned_solver->setup(fluid, structure);
  }
  else if(parameters.coupling_scheme == CouplingScheme::Monolithic)
  {
    if(parameters.update_method == UpdateMethod::ImplicitPressureStructure and
       fluid->time_integrator->supports_monolithic_pressure_structure())
    {
      pressure_structure_monolithic_solver =
        std::make_shared<PressureStructureMonolithicSolver<dim, Number>>(parameters,
                                                                         mpi_comm,
                                                                         is_test);
      pressure_structure_monolithic_solver->setup(fluid,
                                                  structure,
                                                  structure_to_fluid,
                                                  fluid_to_structure);
    }
    else
    {
      monolithic_schur_solver =
        std::make_shared<MonolithicSchurSolver<dim, Number>>(parameters, mpi_comm, is_test);
      monolithic_schur_solver->setup(fluid, structure, structure_to_fluid, fluid_to_structure);
    }
  }

  timer_tree.insert({"FSI", "Setup"}, timer.wall_time());
}

template<int dim, typename Number>
void
Driver<dim, Number>::setup_interface_coupling()
{
  // structure to ALE
  {
    dealii::Timer timer_local;
    timer_local.restart();

    pcout << std::endl << "Setup interface coupling structure -> ALE ..." << std::endl;

    dealii::Triangulation<dim> const & tria =
      structure->pde_operator->get_dof_handler().get_triangulation();
    std::set<dealii::types::boundary_id> const boundary_ids_interface =
      application->structure->get_boundary_descriptor()->neumann_cached_bc;
    std::vector<bool> const marked_vertices_structure =
      get_marked_vertices_via_boundary_ids(tria, boundary_ids_interface);

    if(application->fluid->get_parameters().mesh_movement_type == IncNS::MeshMovementType::Poisson)
    {
      structure_to_ale = std::make_shared<InterfaceCoupling<1 /* rank */, dim, Number>>();

      std::shared_ptr<Poisson::DeformedMapping<dim, Number>> poisson_grid_motion =
        std::dynamic_pointer_cast<Poisson::DeformedMapping<dim, Number>>(fluid->ale_mapping);
      structure_to_ale->setup(
        poisson_grid_motion->get_pde_operator()->get_container_interface_data(),
        structure->pde_operator->get_dof_handler(),
        *structure->mapping,
        marked_vertices_structure,
        parameters.geometric_tolerance);
    }
    else if(application->fluid->get_parameters().mesh_movement_type ==
            IncNS::MeshMovementType::Elasticity)
    {
      structure_to_ale = std::make_shared<InterfaceCoupling<1 /* rank */, dim, Number>>();

      std::shared_ptr<Structure::DeformedMapping<dim, Number>> elasticity_grid_motion =
        std::dynamic_pointer_cast<Structure::DeformedMapping<dim, Number>>(fluid->ale_mapping);
      structure_to_ale->setup(
        elasticity_grid_motion->get_pde_operator()->get_container_interface_data_dirichlet(),
        structure->pde_operator->get_dof_handler(),
        *structure->mapping,
        marked_vertices_structure,
        parameters.geometric_tolerance);
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("not implemented."));
    }

    pcout << std::endl << "... done!" << std::endl;

    timer_tree.insert({"FSI", "Setup", "Coupling structure -> ALE"}, timer_local.wall_time());
  }

  // structure to fluid
  {
    dealii::Timer timer_local;
    timer_local.restart();

    pcout << std::endl << "Setup interface coupling structure -> fluid ..." << std::endl;

    dealii::Triangulation<dim> const & tria =
      structure->pde_operator->get_dof_handler().get_triangulation();
    std::set<dealii::types::boundary_id> const boundary_ids_interface =
      application->structure->get_boundary_descriptor()->neumann_cached_bc;
    std::vector<bool> const marked_vertices_structure =
      get_marked_vertices_via_boundary_ids(tria, boundary_ids_interface);

    structure_to_fluid = std::make_shared<InterfaceCoupling<1 /* rank */, dim, Number>>();
    structure_to_fluid->setup(fluid->pde_operator->get_container_interface_data(),
                              structure->pde_operator->get_dof_handler(),
                              *structure->mapping,
                              marked_vertices_structure,
                              parameters.geometric_tolerance);

    pcout << std::endl << "... done!" << std::endl;

    timer_tree.insert({"FSI", "Setup", "Coupling structure -> fluid"}, timer_local.wall_time());
  }

  // fluid to structure: with `TractionTransfer::Residual`, the transpose of the
  // coupling structure -> fluid is used instead.
  if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
  {
    dealii::Timer timer_local;
    timer_local.restart();

    pcout << std::endl << "Setup interface coupling fluid -> structure ..." << std::endl;

    dealii::Triangulation<dim> const & tria =
      fluid->pde_operator->get_dof_handler_u().get_triangulation();
    std::set<dealii::types::boundary_id> const boundary_ids_interface =
      application->fluid->get_boundary_descriptor()->velocity->dirichlet_cached_bc;
    std::vector<bool> const marked_vertices_fluid =
      get_marked_vertices_via_boundary_ids(tria, boundary_ids_interface);

    fluid_to_structure = std::make_shared<InterfaceCoupling<1 /* rank */, dim, Number>>();
    fluid_to_structure->setup(structure->pde_operator->get_container_interface_data_neumann(),
                              fluid->pde_operator->get_dof_handler_u(),
                              *fluid->mapping,
                              marked_vertices_fluid,
                              parameters.geometric_tolerance);

    pcout << std::endl << "... done!" << std::endl;

    timer_tree.insert({"FSI", "Setup", "Coupling fluid -> structure"}, timer_local.wall_time());
  }
}

template<int dim, typename Number>
void
Driver<dim, Number>::set_start_time() const
{
  // The fluid domain is the master that dictates the start time
  structure->time_integrator->reset_time(fluid->time_integrator->get_time());
}

template<int dim, typename Number>
void
Driver<dim, Number>::synchronize_time_step_size() const
{
  // The fluid domain is the master that dictates the time step size
  structure->time_integrator->set_current_time_step_size(
    fluid->time_integrator->get_time_step_size());
}

template<int dim, typename Number>
void
Driver<dim, Number>::coupling_structure_to_ale(VectorType const & displacement_structure) const
{
  dealii::Timer sub_timer;
  sub_timer.restart();

  structure_to_ale->update_data(displacement_structure);
  timer_tree.insert({"FSI", "Coupling structure -> ALE"}, sub_timer.wall_time());
}

template<int dim, typename Number>
void
Driver<dim, Number>::coupling_structure_to_fluid(unsigned int iteration) const
{
  dealii::Timer sub_timer;
  sub_timer.restart();

  VectorType velocity_structure;
  structure->pde_operator->initialize_dof_vector(velocity_structure);
  partitioned_solver->get_structure_velocity(velocity_structure, iteration);
  structure_to_fluid->update_data(velocity_structure);

  // The structure needs the velocity given to the fluid for the Robin coupling
  // condition. This assumes that the structure is solved after the fluid
  // within the same coupling iteration.
  structure->time_integrator->set_velocity_fsi_interface(velocity_structure);

  timer_tree.insert({"FSI", "Coupling structure -> fluid"}, sub_timer.wall_time());
}

template<int dim, typename Number>
void
Driver<dim, Number>::coupling_fluid_to_structure(bool const end_of_time_step,
                                                 bool const first_coupling_iteration) const
{
  dealii::Timer sub_timer;
  sub_timer.restart();

  // The structure solves the balance of momentum at t_{n+1-alpha_f} of the
  // generalized-alpha method, where the fluid traction is
  // (1 - alpha_f) * traction_{n+1} + alpha_f * traction_n, consistent with the
  // velocity g in the Robin coupling condition, see
  // Structure::TimeIntGenAlpha::do_timestep_solve(). Both transfers are linear
  // in the traction, so the traction is blended before the transfer.
  // `traction_fluid_np` holds the traction computed last. In the first
  // coupling iteration of a time step, this is the traction of the converged
  // coupling iteration of the last time step or, in the first time step after
  // the start or a restart, the traction computed in solve() before the time
  // loop, i.e., the traction at t_n in both cases.
  auto const blend_in_time = [&](VectorType & traction) {
    if(end_of_time_step)
    {
      if(first_coupling_iteration)
        traction_fluid_n.swap(traction_fluid_np);
      traction_fluid_np = traction;

      double const alpha_f = structure->time_integrator->get_alpha_f();
      traction.sadd(1.0 - alpha_f, alpha_f, traction_fluid_n);
    }
    else
    {
      traction_fluid_np = traction;
    }
  };

  VectorType const & velocity_fluid = end_of_time_step ? fluid->time_integrator->get_velocity_np() :
                                                         fluid->time_integrator->get_velocity();
  VectorType const & pressure_fluid = end_of_time_step ? fluid->time_integrator->get_pressure_np() :
                                                         fluid->time_integrator->get_pressure();

  if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
  {
    VectorType stress_fluid;
    fluid->pde_operator->initialize_vector_velocity(stress_fluid);
    // calculate fluid stress at fluid-structure interface
    fluid->pde_operator->interpolate_stress_bc(stress_fluid, velocity_fluid, pressure_fluid);

    stress_fluid *= -1.0;
    blend_in_time(stress_fluid);
    fluid_to_structure->update_data(stress_fluid);
  }
  else if(parameters.traction_transfer == TractionTransfer::Residual)
  {
    // Force acting on the structure in the quadrature points of the fluid,
    // which are the points the structure velocity is evaluated in for the
    // Dirichlet boundary condition of the fluid.
    // The velocity part (viscous, convective and continuity penalty flux)
    // depends on the fluid velocity and on the Dirichlet data g it has been
    // computed with, the pressure part on the fluid pressure. A part is only
    // recomputed if the corresponding field has been updated in the last fluid
    // solve, see solve_subproblem_fluid(). For example, the velocity part is
    // kept from the first coupling iteration for
    // `UpdateMethod::ImplicitPressureStructure`, since the fluxes would
    // otherwise combine the fluid velocity with the Dirichlet data of a later
    // coupling iteration. The fluid mesh is only moved in coupling iterations
    // that update both fields.
    if(fluid_velocity_updated)
    {
      fluid->pde_operator->compute_interface_force(force_fluid_velocity,
                                                   velocity_fluid,
                                                   pressure_fluid,
                                                   true /* velocity_part */,
                                                   false /* pressure_part */);
    }
    if(fluid_pressure_updated)
    {
      fluid->pde_operator->compute_interface_force(force_fluid_pressure,
                                                   velocity_fluid,
                                                   pressure_fluid,
                                                   false /* velocity_part */,
                                                   true /* pressure_part */);
    }

    std::vector<dealii::Tensor<1, dim, double>> force_points = force_fluid_velocity;
    for(unsigned int i = 0; i < force_points.size(); ++i)
      force_points[i] += force_fluid_pressure[i];

    VectorType force_structure;
    structure->pde_operator->initialize_dof_vector(force_structure);
    structure_to_fluid->integrate_transposed(
      force_structure,
      fluid->pde_operator->get_quad_index_velocity_standard(),
      force_points,
      structure->pde_operator->get_affine_constraints());

    blend_in_time(force_structure);
    structure->pde_operator->set_fsi_interface_force(force_structure);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("TractionTransfer not implemented."));
  }

  timer_tree.insert({"FSI", "Coupling fluid -> structure"}, sub_timer.wall_time());
}

template<int dim, typename Number>
void
Driver<dim, Number>::solve_subproblem_mesh(VectorType const & displacement_structure) const
{
  // update displacement condition at interface
  coupling_structure_to_ale(displacement_structure);

  // move the fluid mesh and update dependent data structures
  fluid->solve_ale();
}

template<int dim, typename Number>
void
Driver<dim, Number>::solve_subproblem_fluid(unsigned int const iteration,
                                            bool const         update_velocity,
                                            bool const         update_pressure) const
{
  // update velocity boundary condition for fluid
  coupling_structure_to_fluid(iteration);

  // solve fluid problem
  fluid->time_integrator->advance_one_timestep_partitioned_solve(
    iteration == 0 /* first_coupling_iteration */, update_velocity, update_pressure);

  // fields updated in this fluid solve, see coupling_fluid_to_structure()
  fluid_velocity_updated = update_velocity;
  fluid_pressure_updated = update_pressure;
}

template<int dim, typename Number>
void
Driver<dim, Number>::solve_subproblem_structure(unsigned int const iteration) const
{
  // update stress boundary condition for solid
  coupling_fluid_to_structure(true /* end_of_time_step */,
                              iteration == 0 /* first_coupling_iteration */);

  // solve structural problem
  structure->time_integrator->advance_one_timestep_partitioned_solve(
    iteration == 0 /* first_coupling_iteration */);
}

template<int dim, typename Number>
double
Driver<dim, Number>::compute_robin_parameter() const
{
  if(parameters.coupling_scheme == CouplingScheme::Monolithic)
  {
    return 0.0;
  }

  if(parameters.coupling_method == CouplingMethod::DirichletNeumann)
  {
    return 0.0;
  }
  else if(parameters.coupling_method == CouplingMethod::DirichletRobinFixedParameter)
  {
    return parameters.robin_parameter_scale;
  }
  else if(parameters.coupling_method == CouplingMethod::DirichletRobinAdaptiveParameter)
  {
    return parameters.robin_parameter_scale * application->fluid->get_parameters().density /
           fluid->time_integrator->get_time_step_size();
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("This CouplingScheme is not implemented."));
  }

  return 0.0;
}

template<int dim, typename Number>
void
Driver<dim, Number>::update_robin_parameters(double const & robin_parameter_in) const
{
  // update Robin parameters in boundary descriptor, we assume that the fluid--structure interface
  // is the only boundary in `neumann_cached_bc`.
  structure->set_fsi_robin_parameters(
    application->structure->get_boundary_descriptor()->neumann_cached_bc, robin_parameter_in);
}

template<int dim, typename Number>
void
Driver<dim, Number>::apply_dirichlet_robin_scheme(VectorType &       displacement_structure_tilde,
                                                  VectorType const & displacement_structure,
                                                  unsigned int const iteration) const
{
  if(parameters.update_method == UpdateMethod::Implicit)
  {
    solve_subproblem_mesh(displacement_structure);
    solve_subproblem_fluid(iteration, true /* update_velocity */, true /* update_pressure */);
    solve_subproblem_structure(iteration);
  }
  else if(parameters.update_method == UpdateMethod::GeometricExplicit)
  {
    if(iteration == 0)
    {
      solve_subproblem_mesh(displacement_structure);
    }
    solve_subproblem_fluid(iteration, true /* update_velocity */, true /* update_pressure */);
    solve_subproblem_structure(iteration);
  }
  else if(parameters.update_method == UpdateMethod::ImplicitPressureStructure or
          parameters.update_method == UpdateMethod::ImplicitVelocityStructure)
  {
    if(iteration == 0)
    {
      solve_subproblem_mesh(displacement_structure);
    }

    bool const update_velocity =
      iteration == 0 or parameters.update_method == UpdateMethod::ImplicitVelocityStructure;
    bool const update_pressure =
      iteration == 0 or parameters.update_method == UpdateMethod::ImplicitPressureStructure;
    solve_subproblem_fluid(iteration, update_velocity, update_pressure);
    solve_subproblem_structure(iteration);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("UpdateMethod not implemented."));
  }

  // update displacement iterate in partitioned scheme
  displacement_structure_tilde = structure->time_integrator->get_displacement_np();
}

template<int dim, typename Number>
void
Driver<dim, Number>::solve() const
{
  set_start_time();

  synchronize_time_step_size();

  bool const is_restart = application->fluid->get_parameters().restarted_simulation;
  AssertThrow(is_restart == application->structure->get_parameters().restarted_simulation,
              dealii::ExcMessage("Fluid and structure must use matching restart flags."));

  if(is_restart)
  {
    // Warm-start the ALE displacement field at t_n for the next grid-motion
    // solve, then restore the checkpointed fluid grid coordinates (which
    // correspond to the extrapolated displacement for GeometricExplicit or
    // ImplicitPressureStructure) before the initial postprocessing at t_n.
    coupling_structure_to_ale(structure->time_integrator->get_displacement_n());
    fluid->helpers_ale->move_grid(fluid->time_integrator->get_time());
    fluid->ale_mapping->initialize_mapping_from_dof_vector(
      nullptr,
      fluid->time_integrator->get_grid_coordinates(),
      fluid->pde_operator->get_dof_handler_u());
    application->fluid->update_after_grid_motion(fluid->time_integrator->get_time());
    fluid->helpers_ale->update_pde_operator_after_grid_motion();
  }
  else
  {
    // compute initial acceleration for structural problem: update stress
    // boundary condition for solid at time t_n (not t_{n+1}). With
    // `TractionTransfer::Residual`, the fluxes of the fluid depend on the
    // Dirichlet data of the fluid, i.e., the structure velocity at t_n, which
    // is given to the fluid first.
    update_robin_parameters(0.0 /* Dirichlet-Neumann scheme */);
    structure_to_fluid->update_data(structure->time_integrator->get_velocity_n());
    coupling_fluid_to_structure(false /* end_of_time_step */, false /* first_coupling_iteration */);
    structure->time_integrator->compute_initial_acceleration(false);
  }

  // The fluid domain is the master that dictates when the time loop is finished
  while(not fluid->time_integrator->finished())
  {
    // pre-solve
    fluid->time_integrator->advance_one_timestep_pre_solve(true);
    structure->time_integrator->advance_one_timestep_pre_solve(false);

    if(parameters.coupling_scheme == CouplingScheme::Partitioned)
    {
      // Update Robin parameters before entering coupling loop
      update_robin_parameters(compute_robin_parameter());

      // solve (using strongly-coupled partitioned scheme)
      auto const lambda_dirichlet_robin =
        [&](VectorType & d_tilde, VectorType const & d, unsigned int k) {
          apply_dirichlet_robin_scheme(d_tilde, d, k);
        };
      partitioned_solver->solve(lambda_dirichlet_robin);
    }
    else if(parameters.coupling_scheme == CouplingScheme::Monolithic)
    {
      update_robin_parameters(0.0);

      if(pressure_structure_monolithic_solver.get() != nullptr)
      {
        pressure_structure_monolithic_solver->solve(
          [this](VectorType const & d) { solve_subproblem_mesh(d); },
          traction_fluid_n,
          traction_fluid_np);
      }
      else
      {
        AssertThrow(monolithic_schur_solver.get() != nullptr,
                    dealii::ExcMessage("Monolithic FSI solver has not been initialized."));
        monolithic_schur_solver->solve([this](VectorType const & d) { solve_subproblem_mesh(d); },
                                       traction_fluid_n,
                                       traction_fluid_np);
      }
    }

    // With `UpdateMethod::ImplicitPressureStructure`, the fluid velocity is
    // only computed in the first coupling iteration, with the structure
    // velocity extrapolated to t_{n+1} as Dirichlet data. Update the fluid
    // velocity with the converged structure velocity and fluid pressure, such
    // that the velocity at t_{n+1} is consistent with the Dirichlet data used
    // in the next time steps. Otherwise, the scheme is inconsistent (first
    // order in the velocity or worse) and unstable for a strong added-mass
    // effect.
    if(parameters.update_method == UpdateMethod::ImplicitPressureStructure)
    {
      if(parameters.coupling_scheme == CouplingScheme::Partitioned)
      {
        coupling_structure_to_fluid(1 /* structure velocity at t_{n+1} */);
      }
      else
      {
        structure_to_fluid->update_data(structure->time_integrator->get_velocity_np());
      }
      fluid->time_integrator->advance_one_timestep_partitioned_solve(
        false /* first_coupling_iteration */,
        true /* update_velocity */,
        false /* update_pressure */);
    }

    // post-solve
    fluid->time_integrator->advance_one_timestep_post_solve();
    structure->time_integrator->advance_one_timestep_post_solve();

    if(application->fluid->get_parameters().adaptive_time_stepping)
      synchronize_time_step_size();
  }
}

template<int dim, typename Number>
void
Driver<dim, Number>::print_performance_results(double const total_time) const
{
  pcout << std::endl
        << "_________________________________________________________________________________"
        << std::endl
        << std::endl;

  pcout << "Performance results for fluid-structure interaction solver:" << std::endl;

  // iterations
  pcout << std::endl << "Average number of iterations:" << std::endl;

  pcout << std::endl << "FSI:" << std::endl;
  if(pressure_structure_monolithic_solver.get() != nullptr)
    pressure_structure_monolithic_solver->print_iterations(pcout);
  else if(monolithic_schur_solver.get() != nullptr)
    monolithic_schur_solver->print_iterations(pcout);
  else
    partitioned_solver->print_iterations(pcout);

  pcout << std::endl << "Fluid:" << std::endl;
  fluid->time_integrator->print_iterations();

  pcout << std::endl << "ALE:" << std::endl;
  fluid->ale_mapping->print_iterations();

  pcout << std::endl << "Structure:" << std::endl;
  structure->time_integrator->print_iterations();

  // wall times
  pcout << std::endl << "Wall times:" << std::endl;

  timer_tree.insert({"FSI"}, total_time);

  timer_tree.insert({"FSI"}, fluid->time_integrator->get_timings(), "Fluid");
  timer_tree.insert({"FSI"}, fluid->get_timings_ale());
  timer_tree.insert({"FSI"}, structure->time_integrator->get_timings(), "Structure");
  if(pressure_structure_monolithic_solver.get() != nullptr)
    timer_tree.insert({"FSI"}, pressure_structure_monolithic_solver->get_timings());
  else if(monolithic_schur_solver.get() != nullptr)
    timer_tree.insert({"FSI"}, monolithic_schur_solver->get_timings());
  else
    timer_tree.insert({"FSI"}, partitioned_solver->get_timings());

  pcout << std::endl << "Timings for level 1:" << std::endl;
  timer_tree.print_level(pcout, 1);

  pcout << std::endl << "Timings for level 2:" << std::endl;
  timer_tree.print_level(pcout, 2);

  // Throughput in DoFs/s per time step per core
  dealii::types::global_dof_index DoFs =
    fluid->pde_operator->get_number_of_dofs() + structure->pde_operator->get_number_of_dofs();

  if(application->fluid->get_parameters().mesh_movement_type == IncNS::MeshMovementType::Poisson)
  {
    std::shared_ptr<Poisson::DeformedMapping<dim, Number>> poisson_ale_mapping =
      std::dynamic_pointer_cast<Poisson::DeformedMapping<dim, Number>>(fluid->ale_mapping);

    DoFs += poisson_ale_mapping->get_pde_operator()->get_number_of_dofs();
  }
  else if(application->fluid->get_parameters().mesh_movement_type ==
          IncNS::MeshMovementType::Elasticity)
  {
    std::shared_ptr<Structure::DeformedMapping<dim, Number>> structure_ale_mapping =
      std::dynamic_pointer_cast<Structure::DeformedMapping<dim, Number>>(fluid->ale_mapping);

    DoFs += structure_ale_mapping->get_pde_operator()->get_number_of_dofs();
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("not implemented."));
  }

  unsigned int const N_mpi_processes = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);

  dealii::Utilities::MPI::MinMaxAvg total_time_data =
    dealii::Utilities::MPI::min_max_avg(total_time, mpi_comm);
  double const total_time_avg = total_time_data.avg;

  unsigned int N_time_steps = fluid->time_integrator->get_number_of_time_steps();

  print_throughput_unsteady(pcout, DoFs, total_time_avg, N_time_steps, N_mpi_processes);

  // computational costs in CPUh
  print_costs(pcout, total_time_avg, N_mpi_processes);

  pcout << "_________________________________________________________________________________"
        << std::endl
        << std::endl;
}

template class Driver<2, float>;
template class Driver<3, float>;

template class Driver<2, double>;
template class Driver<3, double>;

} // namespace FSI
} // namespace ExaDG
