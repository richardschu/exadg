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

// C/C++
#include <algorithm>
#include <sstream>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/utilities.h>
#include <deal.II/lac/solver_gmres.h>

// ExaDG
#include <exadg/fluid_structure_interaction/driver.h>
#include <exadg/fluid_structure_interaction/monolithic/fsi_operator_diagnostics.h>
#include <exadg/functions_and_boundary_conditions/interpolate.h>
#include <exadg/grid/marked_vertices.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/structure/time_integration/driver_inverse_analysis.h>
#include <exadg/time_integration/json_metadata.h>
#include <exadg/time_integration/restart.h>
#include <exadg/utilities/create_directories.h>
#include <exadg/utilities/print_functions.h>
#include <exadg/utilities/print_general_infos.h>
#include <exadg/utilities/profiler.h>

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
  parameters.check();

  application->structure->set_prestress_data(parameters.prestress);
  application->fluid->set_prestress_data(parameters.prestress);

  structure = std::make_shared<SolverStructure<dim, Number>>();
  fluid     = std::make_shared<SolverFluid<dim, Number>>();

  if(parameters.coupling_scheme == CouplingScheme::Partitioned)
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
    if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
    {
      fluid->pde_operator->initialize_vector_velocity(traction_fluid_n);
    }

    timer_tree.insert({"FSI", "Setup", "Fluid"}, timer_local.wall_time());
  }

  // setup structure
  {
    dealii::Timer timer_local;

    VectorType * structure_traction_restart =
      (parameters.traction_transfer == TractionTransfer::Residual) ? &traction_fluid_np : nullptr;
    // The inverse problem of `PrestressMode::Compute` is solved without the
    // Robin term of the coupling.
    double const robin_parameter =
      parameters.prestress.mode == PrestressMode::Compute ? 0.0 : compute_robin_parameter();
    structure->setup(
      application->structure, mpi_comm, is_test, robin_parameter, structure_traction_restart);
    if(parameters.traction_transfer == TractionTransfer::Residual and
       structure->time_integrator != nullptr)
    {
      structure->pde_operator->initialize_dof_vector(traction_fluid_n);
    }
    structure->pde_operator->set_print_extended_diagnostics(parameters.print_extended_diagnostics);

    timer_tree.insert({"FSI", "Setup", "Structure"}, timer_local.wall_time());
  }

  setup_interface_coupling();

  auto const & fl_restart = application->fluid->get_parameters().restart_data;
  auto const & st_restart = application->structure->get_parameters().restart_data;
  if(fl_restart.write_restart and st_restart.write_restart)
  {
    AssertThrow((fl_restart.directory + fl_restart.filename) !=
                  (st_restart.directory + st_restart.filename),
                dealii::ExcMessage(
                  "Fluid and structure RestartData target the same checkpoint prefix (" +
                  fl_restart.directory + fl_restart.filename +
                  "); configure distinct filenames or directories so checkpoints do not collide."));
  }

  AssertThrow(parameters.update_method != UpdateMethod::ImplicitPressureStructure or
                fluid->time_integrator->supports_monolithic_pressure_structure(),
              dealii::ExcMessage(
                "UpdateMethod::ImplicitPressureStructure requires a projection/splitting fluid "
                "time integrator (BDFDualSplitting, BDFPressureCorrection, or "
                "BDFConsistentSplitting)."));

  if(parameters.divergence_correction_iterations.is_active())
  {
    AssertThrow(
      application->fluid->get_parameters().use_divergence_correction() and
        not application->fluid->get_parameters().divergence_correction_iterations.is_active(),
      dealii::ExcMessage(
        "The iterations of the divergence correction of the coupling scheme require "
        "BDFDualSplitting or BDFConsistentSplitting with the correction of the "
        "divergence error, and no iterations within the fluid solver."));
  }

  if(parameters.prestress.mode == PrestressMode::Compute)
  {
    // The inverse problem of the structure is solved instead of the coupled
    // problem, see solve_prestress().
  }
  else if(parameters.coupling_scheme == CouplingScheme::Partitioned)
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

  if(parameters.print_extended_diagnostics)
  {
    print_multigrid_summary_line("[FSI_MG_SUMMARY]",
                                 "fluid_pressure",
                                 fluid->pde_operator->get_pressure_multigrid_diagnostic_info());
    print_multigrid_summary_line("[FSI_MG_SUMMARY]",
                                 "structure",
                                 structure->pde_operator->get_multigrid_diagnostic_info());
    print_multigrid_summary_line("[FSI_MG_SUMMARY]",
                                 "ale",
                                 fluid->ale_mapping->get_ale_multigrid_diagnostic_info());
  }

  timer_tree.insert({"FSI", "Setup"}, timer.wall_time());
}

template<int dim, typename Number>
void
Driver<dim, Number>::setup_interface_coupling() const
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

    if(structure_to_ale == nullptr)
      structure_to_ale = std::make_shared<InterfaceCoupling<1 /* rank */, dim, Number>>();

    if(application->fluid->get_parameters().mesh_movement_type == IncNS::MeshMovementType::Poisson)
    {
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

    if(structure_to_fluid == nullptr)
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

    if(fluid_to_structure == nullptr)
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

  if(parameters.prestress.mode == PrestressMode::Read)
  {
    VectorType displacement_ale(displacement_structure);
    displacement_ale -= structure->prestress_displacement;
    structure_to_ale->update_data(displacement_ale);
  }
  else
  {
    structure_to_ale->update_data(displacement_structure);
  }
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
                                                   false /* pressure_part */,
                                                   parameters.interface_force_continuity_penalty);
    }
    if(fluid_pressure_updated)
    {
      fluid->pde_operator->compute_interface_force(force_fluid_pressure,
                                                   velocity_fluid,
                                                   pressure_fluid,
                                                   false /* velocity_part */,
                                                   true /* pressure_part */,
                                                   parameters.interface_force_continuity_penalty);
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
  ProfilerScope const scope("Mesh motion");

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
  ProfilerScope const scope("Fluid");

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
  ProfilerScope const scope("Structure");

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
double
Driver<dim, Number>::evaluate_unpenalized_coupled_force_residual(
  VectorType const & d_np_candidate,
  double const       active_robin_parameter) const
{
  struct ScopedRobinOverride
  {
    Driver<dim, Number> const & drv;
    double const                saved_robin;
    ScopedRobinOverride(Driver<dim, Number> const & drv_in, double const saved_in)
      : drv(drv_in), saved_robin(saved_in)
    {
      if(saved_robin != 0.0)
        drv.update_robin_parameters(0.0);
    }
    ~ScopedRobinOverride()
    {
      if(saved_robin != 0.0)
        drv.update_robin_parameters(saved_robin);
    }
  };

  ScopedRobinOverride robin_guard(*this, active_robin_parameter);

  VectorType d_mid;
  structure->time_integrator->compute_mid_displacement_from_np(d_mid, d_np_candidate);
  double const mid_time = structure->time_integrator->get_step_mid_time();
  structure->pde_operator->resolve_step_constraints(d_mid, mid_time);

  VectorType const_vector;
  structure->time_integrator->compute_step_const_vector(const_vector);

  VectorType residual(d_mid);
  structure->pde_operator->evaluate_step_residual(
    residual,
    d_mid,
    const_vector,
    structure->time_integrator->get_step_scaling_factor_acceleration(),
    structure->time_integrator->get_step_scaling_factor_velocity(),
    mid_time);

  return residual.l2_norm();
}

template<int dim, typename Number>
double
Driver<dim, Number>::compute_interface_velocity_jump_l2() const
{
  structure_to_fluid->update_data(structure->time_integrator->get_velocity_np());

  auto const & fluid_op     = *fluid->pde_operator;
  auto const & matrix_free  = fluid_op.get_matrix_free();
  auto         container    = fluid->pde_operator->get_container_interface_data();
  unsigned int dof_index_u  = fluid_op.get_dof_index_velocity();
  unsigned int quad_index_u = fluid_op.get_quad_index_velocity_standard();

  VectorType const & u_np        = fluid->time_integrator->get_velocity_np();
  bool const         was_ghosted = u_np.has_ghost_elements();
  u_np.update_ghost_values();

  auto const & g_array = container->get_array_solution(quad_index_u);

  FaceIntegratorMixed<dim, dim, Number> integrator_u_mixed(matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           quad_index_u);

  double local_sq = 0.0;
  for(unsigned int face = matrix_free.n_inner_face_batches();
      face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
      ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    IncNS::BoundaryTypeU const       boundary_type =
      fluid_op.get_boundary_descriptor()->velocity->get_boundary_type(boundary_id);

    if(boundary_type != IncNS::BoundaryTypeU::DirichletCached)
      continue;

    integrator_u_mixed.reinit(face);
    FaceIntegrator<dim, dim, Number> & integrator_u = integrator_u_mixed.get();
    integrator_u.gather_evaluate(u_np, dealii::EvaluationFlags::values);

    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_u.n_q_points; ++q)
    {
      auto const u_val = integrator_u.get_value(q);
      auto const JxW   = integrator_u.JxW(q);

      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        dealii::types::global_dof_index const idx =
          container->get_vector_index(quad_index_u, face, q, v);
        double diff_sq = 0.0;
        for(unsigned int d = 0; d < dim; ++d)
        {
          double const diff = static_cast<double>(u_val[d][v]) - g_array[idx][d];
          diff_sq += diff * diff;
        }
        local_sq += diff_sq * static_cast<double>(JxW[v]);
      }
    }
  }

  if(not was_ghosted)
    u_np.zero_out_ghost_values();

  return std::sqrt(dealii::Utilities::MPI::sum(local_sq, mpi_comm));
}

template<int dim, typename Number>
void
Driver<dim, Number>::assemble_interface_net_volume_vector(VectorType & c_gamma) const
{
  auto const & fluid_op     = *fluid->pde_operator;
  auto const & matrix_free  = fluid_op.get_matrix_free();
  auto         container    = fluid->pde_operator->get_container_interface_data();
  unsigned int dof_index_u  = fluid_op.get_dof_index_velocity();
  unsigned int quad_index_u = fluid_op.get_quad_index_velocity_standard();

  std::vector<dealii::Tensor<1, dim, double>> normal_area_points(
    container->get_array_q_points(quad_index_u).size(), dealii::Tensor<1, dim, double>());

  FaceIntegratorMixed<dim, dim, Number> integrator_u_mixed(matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           quad_index_u);

  for(unsigned int face = matrix_free.n_inner_face_batches();
      face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
      ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    IncNS::BoundaryTypeU const       boundary_type =
      fluid_op.get_boundary_descriptor()->velocity->get_boundary_type(boundary_id);

    if(boundary_type != IncNS::BoundaryTypeU::DirichletCached)
      continue;

    integrator_u_mixed.reinit(face);
    FaceIntegrator<dim, dim, Number> & integrator_u = integrator_u_mixed.get();
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_u.n_q_points; ++q)
    {
      auto const n_f = integrator_u.normal_vector(q);
      auto const jxw = integrator_u.JxW(q);
      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        dealii::types::global_dof_index const idx =
          container->get_vector_index(quad_index_u, face, q, v);
        double const w = static_cast<double>(jxw[v]);
        for(unsigned int d = 0; d < dim; ++d)
          normal_area_points[idx][d] = -w * static_cast<double>(n_f[d][v]);
      }
    }
  }

  structure->pde_operator->initialize_dof_vector(c_gamma);
  structure_to_fluid->integrate_transposed(c_gamma,
                                           quad_index_u,
                                           normal_area_points,
                                           structure->pde_operator->get_affine_constraints());
  structure->pde_operator->get_affine_constraints().set_zero(c_gamma);
}

template<int dim, typename Number>
double
Driver<dim, Number>::compute_parallel_port_net_resistance_pa() const
{
  auto const & port_ops = fluid->pde_operator->get_reduced_order_port_operators();
  if(not port_ops.has_implicit_coupling())
    return 0.0;

  auto const &       R_eff = port_ops.get_network()->get_effective_impedance_matrix();
  unsigned int const m     = R_eff.m();
  if(m == 0)
    return 0.0;

  double const rho_f = application->fluid->get_parameters().density;
  if(m == 1)
    return std::max(0.0, rho_f * R_eff(0, 0));

  bool is_diagonal = true;
  for(unsigned int i = 0; i < m; ++i)
  {
    if(R_eff(i, i) <= 1.e-30)
      return 0.0; // Open zero-impedance port shunts net hydrostatic volume freely
    for(unsigned int j = 0; j < m; ++j)
      if(i != j and std::abs(R_eff(i, j)) > 1.e-30)
        is_diagonal = false;
  }

  double conductance_sum = 0.0;
  if(is_diagonal)
  {
    for(unsigned int k = 0; k < m; ++k)
      conductance_sum += 1.0 / (rho_f * R_eff(k, k));
  }
  else
  {
    dealii::FullMatrix<double> R_phys(R_eff);
    R_phys *= rho_f;
    R_phys.gauss_jordan();
    for(unsigned int i = 0; i < m; ++i)
      for(unsigned int j = 0; j < m; ++j)
        conductance_sum += R_phys(i, j);
  }

  return (conductance_sum > 1.e-30) ? (1.0 / conductance_sum) : 0.0;
}

template<int dim, typename Number>
double
Driver<dim, Number>::compute_fluid_interface_power_uh(
  std::vector<dealii::Tensor<1, dim, double>> const & force_q) const
{
  auto const & fluid_op     = *fluid->pde_operator;
  auto const & matrix_free  = fluid_op.get_matrix_free();
  auto         container    = fluid->pde_operator->get_container_interface_data();
  unsigned int dof_index_u  = fluid_op.get_dof_index_velocity();
  unsigned int quad_index_u = fluid_op.get_quad_index_velocity_standard();

  VectorType const & u_np        = fluid->time_integrator->get_velocity_np();
  bool const         was_ghosted = u_np.has_ghost_elements();
  u_np.update_ghost_values();

  FaceIntegratorMixed<dim, dim, Number> integrator_u_mixed(matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           quad_index_u);

  double local_power = 0.0;
  for(unsigned int face = matrix_free.n_inner_face_batches();
      face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
      ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    IncNS::BoundaryTypeU const       boundary_type =
      fluid_op.get_boundary_descriptor()->velocity->get_boundary_type(boundary_id);

    if(boundary_type != IncNS::BoundaryTypeU::DirichletCached)
      continue;

    integrator_u_mixed.reinit(face);
    FaceIntegrator<dim, dim, Number> & integrator_u = integrator_u_mixed.get();
    integrator_u.gather_evaluate(u_np, dealii::EvaluationFlags::values);
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_u.n_q_points; ++q)
    {
      auto const u_val = integrator_u.get_value(q);
      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        dealii::types::global_dof_index const idx =
          container->get_vector_index(quad_index_u, face, q, v);
        for(unsigned int d = 0; d < dim; ++d)
          local_power += static_cast<double>(u_val[d][v]) * force_q[idx][d];
      }
    }
  }

  if(not was_ghosted)
    u_np.zero_out_ghost_values();

  return dealii::Utilities::MPI::sum(local_power, mpi_comm);
}

template<int dim, typename Number>
double
Driver<dim, Number>::compute_fluid_domain_volume() const
{
  auto const &       mf      = fluid->pde_operator->get_matrix_free();
  unsigned int const dof_idx = fluid->pde_operator->get_dof_index_velocity();
  unsigned int const q_idx   = fluid->pde_operator->get_quad_index_velocity_standard();
  CellIntegratorMixed<dim, dim, Number> integrator_mixed(mf, dof_idx, q_idx, 0);
  double                                local_vol = 0.0;
  for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
  {
    integrator_mixed.reinit(cell);
    CellIntegrator<dim, dim, Number> & integrator = integrator_mixed.get();
    unsigned int const                 n_lanes    = mf.n_active_entries_per_cell_batch(cell);
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      auto const jxw = integrator.JxW(q);
      for(unsigned int v = 0; v < n_lanes; ++v)
        local_vol += static_cast<double>(jxw[v]);
    }
  }
  return dealii::Utilities::MPI::sum(local_vol, mpi_comm);
}

template<int dim, typename Number>
void
Driver<dim, Number>::print_multigrid_summary_line(std::string const &             tag,
                                                  std::string const &             field_name,
                                                  MultigridDiagnosticInfo const & info) const
{
  auto const join_vec = [](auto const & vec) -> std::string {
    if(vec.empty())
      return "none";
    std::ostringstream oss;
    for(std::size_t i = 0; i < vec.size(); ++i)
    {
      if(i > 0)
        oss << ",";
      oss << vec[i];
    }
    return oss.str();
  };

  if(not info.is_multigrid)
  {
    pcout << tag << " field=" << field_name << " is_multigrid=0 n_levels=0" << std::endl;
    return;
  }

  double const avg_coarse = (info.coarse_solve_calls > 0) ?
                              (static_cast<double>(info.coarse_solver_iterations) /
                               static_cast<double>(info.coarse_solve_calls)) :
                              0.0;
  pcout << tag << " field=" << field_name << " is_multigrid=1 mg_type=" << info.mg_type
        << " n_levels=" << info.n_levels << " h_levels=" << join_vec(info.level_h)
        << " degrees=" << join_vec(info.level_degree)
        << " cells=" << join_vec(info.level_global_cells)
        << " dofs=" << join_vec(info.level_global_dofs) << " coarse_solver=" << info.coarse_solver
        << " coarse_calls=" << info.coarse_solve_calls
        << " coarse_iters=" << info.coarse_solver_iterations << std::fixed << std::setprecision(3)
        << " coarse_iters_per_call=" << avg_coarse << std::endl;
}

template<int dim, typename Number>
void
Driver<dim, Number>::apply_dirichlet_robin_scheme(VectorType &       displacement_structure_tilde,
                                                  VectorType const & displacement_structure,
                                                  unsigned int const iteration) const
{
  bool const check_force_res = parameters.partitioned_convergence_criterion !=
                               PartitionedConvergenceCriterion::DisplacementIncrement;

  part_iter_used_inexact_solvers = parameters.partitioned_inexact_inner_solvers and
                                   (iteration > 0) and
                                   (iteration + 2 < parameters.partitioned_max_iter) and
                                   (part_step_prev_rel_ratio > 100.0 * parameters.rel_tol);

  double const inexact_rel_tol = std::min(
    1.e-2, std::max(1.e-5, parameters.partitioned_inner_rel_tol_factor * part_step_prev_rel_ratio));

  struct ScopedInnerRelaxGuard
  {
    SolverFluid<dim, Number> &     fl;
    SolverStructure<dim, Number> & st;
    bool                           active;

    ScopedInnerRelaxGuard(SolverFluid<dim, Number> &     fl_in,
                          SolverStructure<dim, Number> & st_in,
                          bool const                     active_in,
                          double const                   rel_tol_in)
      : fl(fl_in), st(st_in), active(active_in)
    {
      if(active)
      {
        fl.time_integrator->set_jfnk_probe_mode(true,
                                                rel_tol_in,
                                                0.0 /* preserve application abs_tol */,
                                                RelTolReference::InitialResidual,
                                                true /* allow_relaxation */);
        st.pde_operator->set_inexact_solver_mode(true, rel_tol_in);
      }
    }

    void
    release()
    {
      if(active)
      {
        fl.time_integrator->set_jfnk_probe_mode(false, 1.0);
        st.pde_operator->set_inexact_solver_mode(false, 1.0);
        active = false;
      }
    }

    ~ScopedInnerRelaxGuard()
    {
      release();
    }
  };

  ScopedInnerRelaxGuard relax_guard(*fluid,
                                    *structure,
                                    part_iter_used_inexact_solvers,
                                    inexact_rel_tol);

  if(parameters.update_method == UpdateMethod::Implicit)
  {
    solve_subproblem_mesh(displacement_structure);
    solve_subproblem_fluid(iteration, true /* update_velocity */, true /* update_pressure */);
  }
  else if(parameters.update_method == UpdateMethod::GeometricExplicit)
  {
    if(iteration == 0)
    {
      solve_subproblem_mesh(displacement_structure);
    }
    solve_subproblem_fluid(iteration, true /* update_velocity */, true /* update_pressure */);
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
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("UpdateMethod not implemented."));
  }

  // Transfer and blend fluid traction at displacement_structure before solving structure.
  coupling_fluid_to_structure(true /* end_of_time_step */,
                              iteration == 0 /* first_coupling_iteration */);

  if(check_force_res)
  {
    part_step_latest_coupled_res =
      evaluate_unpenalized_coupled_force_residual(displacement_structure,
                                                  active_partitioned_robin_parameter);
    if(iteration == 0)
      part_step_coupled_res_0 = part_step_latest_coupled_res;

    bool force_tol_met = (part_step_latest_coupled_res <= parameters.abs_tol) or
                         (part_step_latest_coupled_res <=
                          parameters.rel_tol * std::max(part_step_coupled_res_0, 1.e-30));

    if(force_tol_met and part_iter_used_inexact_solvers and
       parameters.partitioned_convergence_criterion ==
         PartitionedConvergenceCriterion::CoupledForceResidual)
    {
      // Certify the candidate displacement immediately at full inner solver
      // accuracy instead of perturbing IQN's secant subspace with an extra
      // inexact solid solve.
      relax_guard.release();
      part_iter_used_inexact_solvers = false;
      bool const update_vel  = parameters.update_method != UpdateMethod::ImplicitPressureStructure;
      bool const update_pres = parameters.update_method != UpdateMethod::ImplicitVelocityStructure;
      solve_subproblem_fluid(iteration, update_vel, update_pres);
      coupling_fluid_to_structure(true /* end_of_time_step */, false /* first_coupling_iter */);
      part_step_latest_coupled_res =
        evaluate_unpenalized_coupled_force_residual(displacement_structure,
                                                    active_partitioned_robin_parameter);
      force_tol_met = (part_step_latest_coupled_res <= parameters.abs_tol) or
                      (part_step_latest_coupled_res <=
                       parameters.rel_tol * std::max(part_step_coupled_res_0, 1.e-30));
    }

    if(force_tol_met and not part_iter_used_inexact_solvers and
       parameters.partitioned_convergence_criterion ==
         PartitionedConvergenceCriterion::CoupledForceResidual)
    {
      if(parameters.print_extended_diagnostics)
      {
        pcout << "[FSI_PART_ITER] step=" << (n_diagnostic_steps + 1)
              << " iter=" << part_step_iter_counter << std::scientific << std::setprecision(6)
              << " disp_inc_l2=0.000000e+00 disp_rel=0.000000e+00"
              << " coupled_res=" << part_step_latest_coupled_res << " inexact=0" << std::endl;
        ++part_step_iter_counter;
      }
      VectorType d_mid_conv;
      structure->time_integrator->compute_mid_displacement_from_np(d_mid_conv,
                                                                   displacement_structure);
      structure->time_integrator->commit_monolithic_step(d_mid_conv, 0, 0);
      part_step_force_converged    = true;
      displacement_structure_tilde = displacement_structure;
      return;
    }
  }

  structure->time_integrator->advance_one_timestep_partitioned_solve(
    iteration == 0 /* first_coupling_iteration */);
  relax_guard.release();

  // update displacement iterate in partitioned scheme
  displacement_structure_tilde = structure->time_integrator->get_displacement_np();

  if(parameters.include_net_volume_robin_correction and
     fluid->pde_operator->get_reduced_order_port_operators().has_implicit_coupling())
  {
    if(iteration == 0)
    {
      double const r_net_pa = compute_parallel_port_net_resistance_pa();
      double const dt       = structure->time_integrator->get_time_step_size();
      double const beta     = structure->time_integrator->get_beta();
      double const gamma    = structure->time_integrator->get_gamma();
      part_net_vol_alpha    = (r_net_pa > 0.0) ? ((gamma / (beta * dt)) * r_net_pa) : 0.0;
      part_net_vol_denom    = 1.0;

      if(part_net_vol_alpha > 0.0)
      {
        assemble_interface_net_volume_vector(part_net_vol_c_gamma);
        double const c_norm = part_net_vol_c_gamma.l2_norm();
        if(c_norm > 1.e-20)
        {
          VectorType d_mid_lin;
          structure->time_integrator->compute_mid_displacement_from_np(
            d_mid_lin, displacement_structure_tilde);
          double const mid_time = structure->time_integrator->get_step_mid_time();
          double const scaling_acc =
            structure->time_integrator->get_step_scaling_factor_acceleration();
          double const scaling_vel = structure->time_integrator->get_step_scaling_factor_velocity();
          structure->pde_operator->resolve_step_constraints(d_mid_lin, mid_time);
          structure->pde_operator->linearize_for_step(
            d_mid_lin, scaling_acc, scaling_vel, mid_time, false /* update_preconditioner */);

          struct StepTangentOp
          {
            Structure::Interface::Operator<Number> const & op;
            void
            vmult(VectorType & dst, VectorType const & src) const
            {
              op.apply_step_tangent(dst, src);
            }
          };
          struct StepPrecondOp
          {
            Structure::Interface::Operator<Number> const & op;
            void
            vmult(VectorType & dst, VectorType const & src) const
            {
              op.apply_preconditioner(dst, src);
            }
          };

          part_net_vol_z_gamma.reinit(part_net_vol_c_gamma);
          dealii::ReductionControl         ctrl(50, std::max(1.e-20, 1.e-12 * c_norm), 1.e-3);
          dealii::SolverFGMRES<VectorType> fgmres(ctrl);
          try
          {
            fgmres.solve(StepTangentOp{*structure->pde_operator},
                         part_net_vol_z_gamma,
                         part_net_vol_c_gamma,
                         StepPrecondOp{*structure->pde_operator});
          }
          catch(dealii::SolverControl::NoConvergence const &)
          {
          }
          structure->pde_operator->get_affine_constraints().set_zero(part_net_vol_z_gamma);
          n_net_vol_robin_structure_vcycles += ctrl.last_step();

          double const c_dot_z = static_cast<double>(part_net_vol_c_gamma * part_net_vol_z_gamma);
          if(c_dot_z > 0.0)
            part_net_vol_denom = 1.0 + part_net_vol_alpha * c_dot_z;
          else
            part_net_vol_alpha = 0.0;
        }
        else
        {
          part_net_vol_alpha = 0.0;
        }
      }
    }

    if(part_net_vol_alpha > 0.0 and part_net_vol_denom > 1.0)
    {
      VectorType delta_d(displacement_structure_tilde);
      delta_d -= displacement_structure;
      double const c_dot_delta = static_cast<double>(part_net_vol_c_gamma * delta_d);
      double const coeff       = (part_net_vol_alpha * c_dot_delta) / part_net_vol_denom;
      displacement_structure_tilde.add(static_cast<Number>(-coeff), part_net_vol_z_gamma);
      structure->time_integrator->set_displacement(displacement_structure_tilde);
    }
  }
}

template<int dim, typename Number>
std::vector<std::pair<std::string, double>>
Driver<dim, Number>::collect_cumulative_work_counters() const
{
  std::vector<std::pair<std::string, double>> c;

  double outer = 0.0, fgmres = 0.0, backtracks = 0.0, probes = 0.0, applies = 0.0, p_vcycles = 0.0,
         s_vcycles = 0.0, rebuilds = 0.0, unconverged = 0.0;
  auto const add_schur = [&](auto const & st) {
    applies   = static_cast<double>(st.n_applies);
    p_vcycles = static_cast<double>(st.n_pressure_vcycles);
    s_vcycles = static_cast<double>(st.n_structure_vcycles);
    rebuilds  = static_cast<double>(st.n_operator_rebuilds);
  };
  if(pressure_structure_monolithic_solver.get() != nullptr)
  {
    auto const ms = pressure_structure_monolithic_solver->get_work_stats();
    outer         = static_cast<double>(ms.n_newton_iterations);
    fgmres        = static_cast<double>(ms.n_krylov_iterations);
    backtracks    = static_cast<double>(ms.n_line_search_backtracks);
    add_schur(ms.schur_stats);
  }
  else if(monolithic_schur_solver.get() != nullptr)
  {
    auto const ms = monolithic_schur_solver->get_work_stats();
    outer         = static_cast<double>(ms.n_newton_iterations);
    fgmres        = static_cast<double>(ms.n_krylov_iterations);
    backtracks    = static_cast<double>(ms.n_line_search_backtracks);
    probes        = static_cast<double>(ms.n_jfnk_fluid_probes);
    add_schur(ms.schur_stats);
  }
  else if(partitioned_solver.get() != nullptr)
  {
    auto const ps = partitioned_solver->get_work_stats();
    outer         = static_cast<double>(ps.total_iterations);
    unconverged   = static_cast<double>(ps.n_unconverged_steps);
  }

  auto const fl  = fluid->time_integrator->get_fluid_work_stats();
  auto const st  = structure->time_integrator->get_structure_work_stats();
  auto const ale = fluid->ale_mapping->get_ale_work_stats();

  c.emplace_back("outer", outer);
  c.emplace_back("fgmres", fgmres);
  c.emplace_back("backtracks", backtracks);
  c.emplace_back("jfnk_probes", probes);
  c.emplace_back("pc_applies", applies);
  c.emplace_back("pc_p_vcycles", p_vcycles);
  c.emplace_back("pc_s_vcycles", s_vcycles);
  c.emplace_back("pc_rebuilds", rebuilds);
  c.emplace_back("fl_mom_lin", static_cast<double>(fl.momentum_or_coupled_linear_iters));
  c.emplace_back("fl_ppe_lin", static_cast<double>(fl.pressure_linear_iters));
  c.emplace_back("fl_proj_lin", static_cast<double>(fl.projection_or_penalty_iters));
  c.emplace_back("st_newton", static_cast<double>(std::get<1>(st)));
  c.emplace_back("st_lin",
                 static_cast<double>(std::get<2>(st) + n_net_vol_robin_structure_vcycles));
  c.emplace_back("netvol_lin", static_cast<double>(n_net_vol_robin_structure_vcycles));
  c.emplace_back("ale_lin", static_cast<double>(std::get<2>(ale)));
  c.emplace_back("unconverged", unconverged);

  return c;
}

template<int dim, typename Number>
void
Driver<dim, Number>::solve_coupled_problem(bool const is_repetition) const
{
  if(parameters.coupling_scheme == CouplingScheme::Partitioned)
  {
    // Update Robin parameters before entering coupling loop
    active_partitioned_robin_parameter = compute_robin_parameter();
    update_robin_parameters(active_partitioned_robin_parameter);

    if(not is_repetition)
      part_step_coupled_res_0 = -1.0;
    part_step_latest_coupled_res   = std::numeric_limits<double>::infinity();
    part_step_prev_rel_ratio       = 1.0;
    part_step_force_converged      = false;
    part_iter_used_inexact_solvers = false;
    part_step_iter_counter         = 0;

    // solve (using strongly-coupled partitioned scheme)
    auto const lambda_dirichlet_robin =
      [&](VectorType & d_tilde, VectorType const & d, unsigned int k) {
        apply_dirichlet_robin_scheme(d_tilde, d, is_repetition ? k + 1 : k);
      };

    auto const lambda_check_partitioned_conv = [&](VectorType const & disp_residual,
                                                   bool const         disp_conv) -> bool {
      if(part_step_force_converged)
        return true;

      double const disp_norm = disp_residual.l2_norm();
      double const disp_ref  = std::max(1.e-30,
                                       structure->time_integrator->get_velocity_np().l2_norm() *
                                         structure->time_integrator->get_time_step_size());
      double       rel_ratio = disp_norm / disp_ref;

      bool force_conv = false;
      if(parameters.partitioned_convergence_criterion !=
         PartitionedConvergenceCriterion::DisplacementIncrement)
      {
        double const force_ratio =
          part_step_latest_coupled_res / std::max(part_step_coupled_res_0, 1.e-30);
        rel_ratio  = force_ratio;
        force_conv = (part_step_latest_coupled_res <= parameters.abs_tol) or
                     (part_step_latest_coupled_res <=
                      parameters.rel_tol * std::max(part_step_coupled_res_0, 1.e-30));
      }

      if(parameters.print_extended_diagnostics)
      {
        pcout << "[FSI_PART_ITER] step=" << (n_diagnostic_steps + 1)
              << " iter=" << part_step_iter_counter << std::scientific << std::setprecision(6)
              << " disp_inc_l2=" << disp_norm << " disp_rel=" << (disp_norm / disp_ref)
              << " coupled_res=" << part_step_latest_coupled_res
              << " inexact=" << (part_iter_used_inexact_solvers ? 1 : 0) << std::endl;
        ++part_step_iter_counter;
      }

      part_step_prev_rel_ratio = rel_ratio;

      if(part_iter_used_inexact_solvers)
      {
        // Force the next coupling iteration to verify convergence at full
        // inner accuracy.
        if((parameters.partitioned_convergence_criterion ==
              PartitionedConvergenceCriterion::DisplacementIncrement and
            disp_conv) or
           (parameters.partitioned_convergence_criterion ==
              PartitionedConvergenceCriterion::CoupledForceResidual and
            force_conv) or
           (parameters.partitioned_convergence_criterion ==
              PartitionedConvergenceCriterion::Both and
            disp_conv and force_conv))
        {
          part_step_prev_rel_ratio = 0.0;
        }
        return false;
      }

      if(parameters.partitioned_convergence_criterion ==
         PartitionedConvergenceCriterion::DisplacementIncrement)
        return disp_conv;
      if(parameters.partitioned_convergence_criterion ==
         PartitionedConvergenceCriterion::CoupledForceResidual)
        return false; // Certified directly after fluid evaluation on next iterate
      return disp_conv and force_conv;
    };

    partitioned_solver->solve(lambda_dirichlet_robin, lambda_check_partitioned_conv, is_repetition);
  }
  else if(parameters.coupling_scheme == CouplingScheme::Monolithic)
  {
    update_robin_parameters(0.0);

    if(pressure_structure_monolithic_solver.get() != nullptr)
    {
      pressure_structure_monolithic_solver->solve(
        [this](VectorType const & d) { solve_subproblem_mesh(d); },
        traction_fluid_n,
        traction_fluid_np,
        is_repetition);
    }
    else
    {
      AssertThrow(monolithic_schur_solver.get() != nullptr and not is_repetition,
                  dealii::ExcMessage("Monolithic FSI solver has not been initialized."));
      monolithic_schur_solver->solve([this](VectorType const & d) { solve_subproblem_mesh(d); },
                                     traction_fluid_n,
                                     traction_fluid_np);
    }
  }
}

template<int dim, typename Number>
void
Driver<dim, Number>::solve_fluid_velocity() const
{
  // With `UpdateMethod::ImplicitPressureStructure`, the fluid velocity is
  // only computed in the first coupling iteration, with the structure
  // velocity extrapolated to t_{n+1} as Dirichlet data. Update the fluid
  // velocity with the converged structure velocity and fluid pressure, such
  // that the velocity at t_{n+1} is consistent with the Dirichlet data used
  // in the next time steps. Otherwise, the scheme is inconsistent (first
  // order in the velocity or worse) and unstable for a strong added-mass
  // effect.
  auto const update_fluid_velocity = [&]() {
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
  };

  if(not parameters.divergence_correction_iterations.is_active())
  {
    update_fluid_velocity();
    return;
  }

  // The divergence of the updated velocity corrects the pressure, for which
  // the coupled problem of pressure and structure is solved again.
  fluid->time_integrator->start_divergence_correction_iterations();
  update_fluid_velocity();
  while(not fluid->time_integrator->update_divergence_correction_iterations(
    parameters.divergence_correction_iterations))
  {
    // The velocity part of the interface force does not change in the coupling
    // iterations. The Dirichlet data are still those of the velocity.
    if(parameters.coupling_scheme == CouplingScheme::Partitioned and
       parameters.traction_transfer == TractionTransfer::Residual)
    {
      fluid->pde_operator->compute_interface_force(force_fluid_velocity,
                                                   fluid->time_integrator->get_velocity_np(),
                                                   fluid->time_integrator->get_pressure_np(),
                                                   true /* velocity_part */,
                                                   false /* pressure_part */,
                                                   parameters.interface_force_continuity_penalty);
    }

    solve_coupled_problem(true /* is_repetition */);
    update_fluid_velocity();
  }
}

template<int dim, typename Number>
void
Driver<dim, Number>::solve() const
{
  if(parameters.prestress.mode == PrestressMode::Compute)
  {
    solve_prestress();
    return;
  }

  set_start_time();

  synchronize_time_step_size();

  // With `PrestressMode::Read`, a structure that is not restarted may start
  // with the fluid restarted from the stored fluid state.
  bool const is_restart_fluid     = application->fluid->get_parameters().restarted_simulation;
  bool const is_restart_structure = application->structure->get_parameters().restarted_simulation;
  AssertThrow(is_restart_fluid == is_restart_structure or
                (parameters.prestress.mode == PrestressMode::Read and not is_restart_structure),
              dealii::ExcMessage("Fluid and structure must use matching restart flags."));

  if(is_restart_fluid)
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

  if(not is_restart_structure)
  {
    // compute initial acceleration for structural problem: update stress
    // boundary condition for solid at time t_n (not t_{n+1}). With
    // `TractionTransfer::Residual`, the fluxes of the fluid depend on the
    // Dirichlet data of the fluid, i.e., the structure velocity at t_n, which
    // is given to the fluid first.
    update_robin_parameters(0.0 /* Dirichlet-Neumann scheme */);
    structure_to_fluid->update_data(structure->time_integrator->get_velocity_n());
    // The fluid restarted from the prestress state has the parameters
    // depending on the velocity, e.g., the penalty parameters, of the
    // velocity at t_n, as the force of the prestress state.
    if(parameters.prestress.mode == PrestressMode::Read)
      fluid->pde_operator->update_velocity_dependent_parameters(
        fluid->time_integrator->get_velocity());
    coupling_fluid_to_structure(false /* end_of_time_step */, false /* first_coupling_iteration */);
    structure->time_integrator->compute_initial_acceleration(false);

    if(parameters.prestress.mode == PrestressMode::Read)
      print_prestress_equilibrium();
  }

  // The fluid domain is the master that dictates when the time loop is finished
  while(not fluid->time_integrator->finished())
  {
    bool const log_step_stats =
      parameters.print_detailed_work_stats or parameters.print_extended_diagnostics;
    unsigned long long const step_fib_switch_begin =
      parameters.print_extended_diagnostics ?
        structure->pde_operator->get_operator_eval_stats().fiber_switch_changes :
        0ull;
    if(log_step_stats)
    {
      step_counters_begin = collect_cumulative_work_counters();
      step_timer.restart();
    }

    // pre-solve
    fluid->time_integrator->advance_one_timestep_pre_solve(true);
    structure->time_integrator->advance_one_timestep_pre_solve(false);

    try
    {
      solve_coupled_problem(false /* is_repetition */);

      if(parameters.update_method == UpdateMethod::ImplicitPressureStructure)
        solve_fluid_velocity();
    }
    catch(std::exception const & exc)
    {
      if(parameters.print_extended_diagnostics)
      {
        VectorType d_star;
        structure->pde_operator->initialize_dof_vector(d_star);
        structure->time_integrator->extrapolate_displacement_to_np(
          d_star, parameters.displacement_extrapolation_order);
        auto const pred_diag = structure->pde_operator->compute_step_mechanical_diagnostics(
          d_star, structure->time_integrator->get_velocity_n());
        auto const               st_eval_fail = structure->pde_operator->get_operator_eval_stats();
        unsigned long long const fib_switch_step =
          st_eval_fail.fiber_switch_changes - step_fib_switch_begin;
        double const fail_min_ale_J = fluid->ale_mapping->compute_min_cell_jacobian();
        std::string  msg            = exc.what();
        std::replace(msg.begin(), msg.end(), '\n', ' ');
        std::replace(msg.begin(), msg.end(), '"', '\'');
        pcout << "[FSI_STEP_FAILURE] step=" << (n_diagnostic_steps + 1) << std::scientific
              << std::setprecision(6) << " t=" << fluid->time_integrator->get_next_time()
              << " dt=" << fluid->time_integrator->get_time_step_size()
              << " min_ale_J=" << fail_min_ale_J << " dstar_min_solid_J=" << pred_diag.min_jacobian
              << " dstar_max_fiber_stretch=" << pred_diag.max_fiber_stretch
              << " dstar_wall_el_energy=" << pred_diag.elastic_energy
              << " fib_switch_step=" << fib_switch_step
              << " fib_switch_last_lin=" << st_eval_fail.last_linearization_fiber_switch_changes
              << " fib_switch_last_trial=" << st_eval_fail.last_trial_fiber_switch_changes
              << " what=\"" << msg << "\"" << std::endl;
      }
      throw;
    }

    if(log_step_stats)
    {
      double const step_wall           = step_timer.wall_time();
      double const dt                  = fluid->time_integrator->get_time_step_size();
      double const alpha_f             = structure->time_integrator->get_alpha_f();
      double       step_port_bc_def_pa = 0.0;

      // Refresh traction on the structure from the converged (u_{n+1}, p_{n+1}) state
      // without swapping traction_fluid_n so all coupling schemes evaluate the identical
      // end-of-step coupled force residual, kinematic jump, and discrete interface work.
      if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
      {
        VectorType stress_fluid;
        fluid->pde_operator->initialize_vector_velocity(stress_fluid);
        fluid->pde_operator->interpolate_stress_bc(stress_fluid,
                                                   fluid->time_integrator->get_velocity_np(),
                                                   fluid->time_integrator->get_pressure_np());
        stress_fluid *= -1.0;
        stress_fluid.sadd(1.0 - alpha_f, alpha_f, traction_fluid_n);
        fluid_to_structure->update_data(stress_fluid);
      }
      else
      {
        structure_to_fluid->update_data(structure->time_integrator->get_velocity_np());
        std::vector<dealii::Tensor<1, dim, double>> f_tot;
        fluid->pde_operator->compute_interface_force(f_tot,
                                                     fluid->time_integrator->get_velocity_np(),
                                                     fluid->time_integrator->get_pressure_np(),
                                                     true /* velocity_part */,
                                                     true /* pressure_part */,
                                                     parameters.interface_force_continuity_penalty);
        unsigned int const q_idx_u = fluid->pde_operator->get_quad_index_velocity_standard();
        VectorType         force_s_np;
        structure->pde_operator->initialize_dof_vector(force_s_np);
        structure_to_fluid->integrate_transposed(force_s_np,
                                                 q_idx_u,
                                                 f_tot,
                                                 structure->pde_operator->get_affine_constraints());

        VectorType force_s_mid(force_s_np);
        force_s_mid.sadd(1.0 - alpha_f, alpha_f, traction_fluid_n);
        structure->pde_operator->set_fsi_interface_force(force_s_mid);

        VectorType v_s_mid(structure->time_integrator->get_velocity_np());
        v_s_mid.sadd(1.0 - alpha_f, alpha_f, structure->time_integrator->get_velocity_n());

        auto const & g_np_q =
          fluid->pde_operator->get_container_interface_data()->get_array_solution(q_idx_u);
        double local_power_trace = 0.0;
        for(std::size_t q = 0; q < f_tot.size(); ++q)
          local_power_trace += (g_np_q[q] * f_tot[q]);
        double const power_trace = dealii::Utilities::MPI::sum(local_power_trace, mpi_comm);
        double const power_uh    = compute_fluid_interface_power_uh(f_tot);
        double const power_solid = static_cast<double>(v_s_mid * force_s_mid);

        cum_interface_work_solid_genalpha += dt * power_solid;
        cum_interface_work_fluid_trace_np += dt * power_trace;
        cum_interface_work_fluid_uh_np += dt * power_uh;
      }

      double const active_robin = (parameters.coupling_scheme == CouplingScheme::Partitioned) ?
                                    active_partitioned_robin_parameter :
                                    0.0;
      double const step_res     = evaluate_unpenalized_coupled_force_residual(
        structure->time_integrator->get_displacement_np(), active_robin);
      double const step_jump = compute_interface_velocity_jump_l2();

      max_end_step_coupled_residual = std::max(max_end_step_coupled_residual, step_res);
      sum_sq_end_step_coupled_residual += step_res * step_res;
      max_end_step_interface_vel_jump_l2 = std::max(max_end_step_interface_vel_jump_l2, step_jump);
      sum_sq_end_step_interface_vel_jump += step_jump * step_jump;

      auto const &        port_ops = fluid->pde_operator->get_reduced_order_port_operators();
      std::vector<double> port_Q_np, port_p_mean_kin, port_areas;
      if(port_ops.has_ports() and
         (port_ops.has_implicit_coupling() or parameters.print_extended_diagnostics))
      {
        port_ops.compute_flow_rates(fluid->time_integrator->get_velocity_np(), port_Q_np);
        port_ops.compute_port_mean_pressures_and_areas(fluid->time_integrator->get_pressure_np(),
                                                       port_p_mean_kin,
                                                       port_areas);
      }
      if(port_ops.has_implicit_coupling())
      {
        double const       rho_f   = application->fluid->get_parameters().density;
        unsigned int const m_ports = port_ops.n_ports();
        auto const &       R_eff   = port_ops.get_network()->get_effective_impedance_matrix();
        auto const         g_hist  = port_ops.get_history_pressures();
        auto const &       g_trial = port_ops.get_network()->get_trial_pressure_vector();

        double step_bc_def    = 0.0;
        double step_trace_def = 0.0;
        for(unsigned int k = 0; k < m_ports; ++k)
        {
          double g_target = g_hist[k];
          for(unsigned int j = 0; j < m_ports; ++j)
            g_target += R_eff(k, j) * port_Q_np[j];

          step_bc_def = std::max(step_bc_def, rho_f * std::abs(g_trial[k] - g_target));
          step_trace_def =
            std::max(step_trace_def, rho_f * std::abs(port_p_mean_kin[k] - g_target));
        }
        step_port_bc_def_pa            = step_bc_def;
        max_end_step_port_bc_defect_pa = std::max(max_end_step_port_bc_defect_pa, step_bc_def);
        sum_sq_end_step_port_bc_defect_pa += step_bc_def * step_bc_def;
        max_end_step_port_trace_defect_pa =
          std::max(max_end_step_port_trace_defect_pa, step_trace_def);
        sum_sq_end_step_port_trace_defect_pa += step_trace_def * step_trace_def;
      }

      ++n_diagnostic_steps;

      // One machine-readable line per time step with the work of this step.
      auto const   counters_end = collect_cumulative_work_counters();
      double const time_np      = fluid->time_integrator->get_next_time();
      double const wall_max     = dealii::Utilities::MPI::max(step_wall, mpi_comm);
      double const wall_min     = dealii::Utilities::MPI::min(step_wall, mpi_comm);
      bool         unconverged  = false;
      pcout << "[FSI_STEP] step=" << n_diagnostic_steps << std::scientific << std::setprecision(6)
            << " t=" << time_np << " dt=" << dt << " wall_max_s=" << wall_max
            << " wall_min_s=" << wall_min;
      for(std::size_t i = 0; i < counters_end.size(); ++i)
      {
        double const delta = counters_end[i].second - step_counters_begin[i].second;
        if(counters_end[i].first == "unconverged")
          unconverged = delta > 0.0;
        else
          pcout << " " << counters_end[i].first << "=" << static_cast<long long>(delta);
      }
      pcout << " converged=" << (unconverged ? 0 : 1) << " coupled_res=" << step_res
            << " vel_jump_l2=" << step_jump << " port_bc_defect_pa=" << step_port_bc_def_pa;

      if(parameters.print_extended_diagnostics)
      {
        bool const         hit_max_iter = (partitioned_solver.get() != nullptr) ?
                                            partitioned_solver->get_work_stats().last_step_hit_max_iter :
                                            false;
        double const       fluid_vol    = compute_fluid_domain_volume();
        double const       min_ale_J    = fluid->ale_mapping->compute_min_cell_jacobian();
        VectorType const & d_np         = structure->time_integrator->get_displacement_np();
        VectorType const & d_n          = structure->time_integrator->get_displacement_n();
        VectorType const & v_np         = structure->time_integrator->get_velocity_np();
        auto const mech = structure->pde_operator->compute_step_mechanical_diagnostics(d_np, v_np);

        VectorType d_star;
        structure->pde_operator->initialize_dof_vector(d_star);
        structure->time_integrator->extrapolate_displacement_to_np(
          d_star, parameters.displacement_extrapolation_order);
        d_star -= d_np;
        VectorType d_inc(d_np);
        d_inc -= d_n;
        double const dstar_l2         = d_star.l2_norm();
        double const dstar_max_defect = d_star.linfty_norm();
        double const dstar_rel_defect =
          dstar_l2 / std::max(static_cast<double>(d_inc.l2_norm()), 1.e-30);

        auto const               st_eval_step = structure->pde_operator->get_operator_eval_stats();
        unsigned long long const fib_switch_step =
          st_eval_step.fiber_switch_changes - step_fib_switch_begin;

        pcout << " hit_max_iter=" << (hit_max_iter ? 1 : 0) << " fluid_vol=" << fluid_vol
              << " min_ale_J=" << min_ale_J << " min_solid_J=" << mech.min_jacobian
              << " max_fiber_stretch=" << mech.max_fiber_stretch
              << " wall_kin_energy=" << mech.kinetic_energy
              << " wall_el_energy=" << mech.elastic_energy
              << " dstar_rel_defect=" << dstar_rel_defect
              << " dstar_max_defect=" << dstar_max_defect << " fib_switch_step=" << fib_switch_step
              << " fib_switch_last_lin=" << st_eval_step.last_linearization_fiber_switch_changes;

        if(port_ops.has_ports())
        {
          double const rho_f = application->fluid->get_parameters().density;
          for(unsigned int k = 0; k < port_Q_np.size(); ++k)
          {
            double const p_pa = rho_f * (port_ops.has_implicit_coupling() ?
                                           port_ops.get_network()->get_trial_pressure_vector()[k] :
                                           port_p_mean_kin[k]);
            pcout << " port" << k << "_Q=" << port_Q_np[k] << " port" << k << "_P_pa=" << p_pa;
          }
        }
      }

      pcout << std::endl;
      if(unconverged)
        unconverged_step_list.emplace_back(n_diagnostic_steps, time_np, step_res);
    }

    // post-solve
    auto const & fl_param = application->fluid->get_parameters();
    bool const   is_last_step_for_diag =
      parameters.run_operator_diagnostics and
      ((fluid->time_integrator->get_time() + 1.5 * fluid->time_integrator->get_time_step_size() >=
        fl_param.end_time - 1.e-12) or
       (fluid->time_integrator->get_number_of_time_steps() + 1 >=
        fl_param.max_number_of_time_steps));

    if(is_last_step_for_diag)
    {
      auto const rep =
        run_operator_and_spectrum_diagnostics(*this, true /* compute_full_spectrum */);
      last_operator_report = std::make_shared<OperatorVerificationReport>(rep);

      pcout << std::endl << "[FSI_OPERATOR_DIAGNOSTICS_BEGIN]" << std::endl;
      pcout << std::scientific << std::setprecision(8);
      pcout << "virtual_work_fluid=" << rep.virtual_work_fluid << std::endl;
      pcout << "virtual_work_solid_residual=" << rep.virtual_work_solid_residual << std::endl;
      pcout << "virtual_work_rel_err_residual=" << rep.virtual_work_rel_err_residual << std::endl;
      pcout << "virtual_work_solid_point_eval=" << rep.virtual_work_solid_point_eval << std::endl;
      pcout << "virtual_work_rel_err_point_eval=" << rep.virtual_work_rel_err_point_eval
            << std::endl;
      pcout << "dtn_symmetry_rel_err=" << rep.dtn_symmetry_rel_err << std::endl;
      if(rep.has_ppe_schur_check)
      {
        pcout << "schur_block_elim_norm=" << rep.schur_block_elim_norm << std::endl;
        pcout << "schur_dtn_norm=" << rep.schur_dtn_norm << std::endl;
        pcout << "schur_rel_diff_no_rot=" << rep.schur_rel_diff_no_rot << std::endl;
        pcout << "schur_rotational_term_rel_norm=" << rep.schur_rotational_term_rel_norm
              << std::endl;
      }
      for(std::size_t i = 0; i < rep.fd_epsilons.size(); ++i)
      {
        pcout << "fd_eps_" << i << "=" << rep.fd_epsilons[i];
        if(i < rep.fd_rel_err_mode1_ips.size())
          pcout << " mode1_ips_err=" << rep.fd_rel_err_mode1_ips[i];
        if(i < rep.fd_rel_err_mode2_fixed_geom.size())
          pcout << " mode2_fixed_err=" << rep.fd_rel_err_mode2_fixed_geom[i];
        if(i < rep.fd_rel_err_mode2_full_ale.size())
          pcout << " mode2_ale_err=" << rep.fd_rel_err_mode2_full_ale[i];
        pcout << std::endl;
      }
      pcout << "norm_A_ss_w=" << rep.norm_A_ss_w << std::endl;
      pcout << "norm_M_A_w=" << rep.norm_M_A_w << std::endl;
      pcout << "norm_S_visc_w=" << rep.norm_S_visc_w << std::endl;
      pcout << "norm_omitted_visc_conv_fixed_w=" << rep.norm_omitted_visc_conv_fixed_w << std::endl;
      pcout << "norm_omitted_ale_shape_deriv_w=" << rep.norm_omitted_ale_shape_deriv_w << std::endl;
      pcout << "n_free_structure_dofs=" << rep.n_free_structure_dofs << std::endl;
      unsigned int n_gt_1 = 0, n_gt_01 = 0;
      for(double const lam : rep.generalized_eigenvalues_desc)
      {
        if(lam > 1.0)
          ++n_gt_1;
        if(lam > 0.1)
          ++n_gt_01;
      }
      pcout << "n_modes_lambda_gt_1=" << n_gt_1 << std::endl;
      pcout << "n_modes_lambda_gt_0p1=" << n_gt_01 << std::endl;
      for(std::size_t k = 0; k < std::min<std::size_t>(25, rep.generalized_eigenvalues_desc.size());
          ++k)
      {
        pcout << "mode_" << (k + 1) << "_lambda=" << rep.generalized_eigenvalues_desc[k]
              << " e_struct_frac=" << rep.modal_struct_energy_fraction[k]
              << " e_am_frac=" << rep.modal_added_mass_energy_fraction[k]
              << " rhs_dual_frac=" << rep.modal_rhs_dual_energy_fraction[k]
              << " rhs_am_frac=" << rep.modal_rhs_am_amplified_fraction[k] << std::endl;
      }
      pcout << "[FSI_OPERATOR_DIAGNOSTICS_END]" << std::endl;

      if(not parameters.operator_diagnostics_output_file.empty() and
         dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
      {
        std::ofstream out(parameters.operator_diagnostics_output_file);
        out << "mode_index,lambda,one_plus_lambda,struct_energy_frac,added_mass_energy_frac,"
               "cum_struct_energy_frac,cum_added_mass_energy_frac,"
               "rhs_dual_energy_frac,rhs_am_energy_frac,"
               "cum_rhs_dual_energy_frac,cum_rhs_am_energy_frac\n";
        out << std::scientific << std::setprecision(10);
        double cum_es = 0.0, cum_ea = 0.0, cum_rs = 0.0, cum_ra = 0.0;
        for(std::size_t k = 0; k < rep.generalized_eigenvalues_desc.size(); ++k)
        {
          cum_es += rep.modal_struct_energy_fraction[k];
          cum_ea += rep.modal_added_mass_energy_fraction[k];
          cum_rs += rep.modal_rhs_dual_energy_fraction[k];
          cum_ra += rep.modal_rhs_am_amplified_fraction[k];
          out << (k + 1) << "," << rep.generalized_eigenvalues_desc[k] << ","
              << (1.0 + rep.generalized_eigenvalues_desc[k]) << ","
              << rep.modal_struct_energy_fraction[k] << ","
              << rep.modal_added_mass_energy_fraction[k] << "," << cum_es << "," << cum_ea << ","
              << rep.modal_rhs_dual_energy_fraction[k] << ","
              << rep.modal_rhs_am_amplified_fraction[k] << "," << cum_rs << "," << cum_ra << "\n";
        }
      }
    }

    do_adaptive_refinement();

    fluid->time_integrator->advance_one_timestep_post_solve();
    structure->time_integrator->advance_one_timestep_post_solve();

    if(application->fluid->get_parameters().adaptive_time_stepping)
      synchronize_time_step_size();
  }
}

template<int dim, typename Number>
bool
Driver<dim, Number>::do_adaptive_refinement() const
{
  auto const & fl_param = application->fluid->get_parameters();
  auto const & st_param = application->structure->get_parameters();

  types::time_step const step_no = fluid->time_integrator->get_total_number_of_time_steps();

  bool const trigger_fluid =
    fl_param.enable_adaptivity and
    trigger_coarsening_and_refinement_now(fl_param.amr_data.trigger_every_n_time_steps, step_no);
  bool const trigger_structure =
    st_param.enable_adaptivity and
    trigger_coarsening_and_refinement_now(st_param.amr_data.trigger_every_n_time_steps, step_no);

  if(not trigger_fluid and not trigger_structure)
    return false;

  if(trigger_fluid)
    fluid->mark_cells_coarsening_and_refinement(application->fluid);
  if(trigger_structure)
    structure->mark_cells_coarsening_and_refinement(application->structure);

  bool const fluid_changed =
    trigger_fluid and any_cells_flagged_for_coarsening_or_refinement(*fluid->grid->triangulation);
  bool const structure_changed =
    trigger_structure and
    any_cells_flagged_for_coarsening_or_refinement(*structure->grid->triangulation);

  if(not fluid_changed and not structure_changed)
    return false;

  // Count and order-independent hash of the active cells with a face on the
  // interface, over all processes. The flags cannot decide whether the
  // interface changes, since the balancing during execute can still refine or
  // coarsen interface cells.
  auto const interface_signature =
    [&](dealii::Triangulation<dim> const &           tria,
        std::set<dealii::types::boundary_id> const & interface_bids) {
      std::vector<std::uint64_t> signature = {0, 0};
      for(auto const & cell : tria.active_cell_iterators())
        if(cell->is_locally_owned())
          for(unsigned int const f : cell->face_indices())
            if(cell->face(f)->at_boundary() and
               interface_bids.find(cell->face(f)->boundary_id()) != interface_bids.end())
            {
              std::uint64_t h = 14695981039346656037ULL;
              for(auto const v : cell->id().template to_binary<dim>())
                h = (h ^ static_cast<std::uint64_t>(v)) * 1099511628211ULL;
              h = (h ^ f) * 1099511628211ULL;
              // mix the bits, since the hashes are summed
              h ^= h >> 31;
              h *= 0x9E3779B97F4A7C15ULL;
              h ^= h >> 29;
              signature[0] += 1;
              signature[1] += h;
            }
      dealii::Utilities::MPI::sum(
        dealii::ArrayView<std::uint64_t const>(signature.data(), signature.size()),
        mpi_comm,
        dealii::ArrayView<std::uint64_t>(signature.data(), signature.size()));
      return signature;
    };

  auto const & fluid_interface_bids =
    application->fluid->get_boundary_descriptor()->velocity->dirichlet_cached_bc;
  auto const & structure_interface_bids =
    application->structure->get_boundary_descriptor()->neumann_cached_bc;

  std::vector<std::uint64_t> fluid_signature_before, structure_signature_before;
  if(fluid_changed)
    fluid_signature_before = interface_signature(*fluid->grid->triangulation, fluid_interface_bids);
  if(structure_changed)
    structure_signature_before =
      interface_signature(*structure->grid->triangulation, structure_interface_bids);

  auto const get_ale_container_and_mf =
    [&](std::shared_ptr<ContainerInterfaceData<1, dim, double>> & ale_container,
        dealii::MatrixFree<dim, Number> const *&                  ale_mf,
        unsigned int &                                            ale_dof_idx,
        std::set<dealii::types::boundary_id> &                    ale_bids) {
      if(fl_param.mesh_movement_type == IncNS::MeshMovementType::Poisson)
      {
        auto poisson_ale =
          std::dynamic_pointer_cast<Poisson::DeformedMapping<dim, Number>>(fluid->ale_mapping);
        auto const & op = *poisson_ale->get_pde_operator();
        ale_container   = op.get_container_interface_data();
        ale_mf          = op.get_matrix_free().get();
        ale_dof_idx     = op.get_dof_index();
        ale_bids = application->fluid->get_boundary_descriptor_ale_poisson()->dirichlet_cached_bc;
      }
      else
      {
        auto elast_ale =
          std::dynamic_pointer_cast<Structure::DeformedMapping<dim, Number>>(fluid->ale_mapping);
        auto const & op = *elast_ale->get_pde_operator();
        ale_container   = op.get_container_interface_data_dirichlet();
        ale_mf          = op.get_matrix_free().get();
        ale_dof_idx     = op.get_dof_index();
        ale_bids =
          application->fluid->get_boundary_descriptor_ale_elasticity()->dirichlet_cached_bc;
      }
    };

  // Whether the interface changes is known only after execute, so the data
  // for rebinding the coupling is always kept.
  {
    std::shared_ptr<ContainerInterfaceData<1, dim, double>> ale_container;
    dealii::MatrixFree<dim, Number> const *                 ale_mf      = nullptr;
    unsigned int                                            ale_dof_idx = 0;
    std::set<dealii::types::boundary_id>                    ale_bids;
    get_ale_container_and_mf(ale_container, ale_mf, ale_dof_idx, ale_bids);

    ale_container->snapshot_before_amr(*ale_mf, ale_bids);
    fluid->pde_operator->get_container_interface_data()->snapshot_before_amr(
      fluid->pde_operator->get_matrix_free(), fluid_interface_bids);
    if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
    {
      structure->pde_operator->get_container_interface_data_neumann()->snapshot_before_amr(
        *structure->pde_operator->get_matrix_free(), structure_interface_bids);
    }

    structure_to_ale->snapshot_before_amr();
    structure_to_fluid->snapshot_before_amr();
    if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
      fluid_to_structure->snapshot_before_amr();
  }

  double const next_time       = fluid->time_integrator->get_next_time();
  double const robin_parameter = compute_robin_parameter();

  if(fluid_changed)
    fluid->prepare_coarsening_and_refinement(application->fluid);
  if(structure_changed)
    structure->prepare_coarsening_and_refinement(application->structure);

  if(fluid_changed)
    fluid->execute_and_setup_after_coarsening_and_refinement(application->fluid, next_time);
  if(structure_changed)
    structure->execute_and_setup_after_coarsening_and_refinement(application->structure,
                                                                 robin_parameter);

  bool const interface_face_changed =
    (fluid_changed and interface_signature(*fluid->grid->triangulation, fluid_interface_bids) !=
                         fluid_signature_before) or
    (structure_changed and
     interface_signature(*structure->grid->triangulation, structure_interface_bids) !=
       structure_signature_before);

  if(interface_face_changed)
  {
    {
      std::shared_ptr<ContainerInterfaceData<1, dim, double>> ale_container;
      dealii::MatrixFree<dim, Number> const *                 ale_mf      = nullptr;
      unsigned int                                            ale_dof_idx = 0;
      std::set<dealii::types::boundary_id>                    ale_bids;
      get_ale_container_and_mf(ale_container, ale_mf, ale_dof_idx, ale_bids);
      ale_container->clear_amr_snapshot();
      fluid->pde_operator->get_container_interface_data()->clear_amr_snapshot();
      if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
        structure->pde_operator->get_container_interface_data_neumann()->clear_amr_snapshot();
    }

    // Pull the fluid ALE mesh back to its undeformed (potentially higher-order
    // mapped) reference configuration, refresh the fluid interface quadrature
    // points, match interface points on the pulled-back mapped grids, update
    // interface data immediately after point search, and push the fluid ALE
    // mesh forward to the current deformation.
    fluid->ale_mapping->pull_back_to_undeformed(*fluid->grid->triangulation);
    fluid->pde_operator->update_after_grid_motion(true /* update_matrix_free */);
    fluid->pde_operator->refresh_container_interface_data();

    setup_interface_coupling();

    coupling_structure_to_ale(structure->time_integrator->get_displacement_np());
    structure_to_fluid->update_data(structure->time_integrator->get_velocity_np());
    structure->time_integrator->set_velocity_fsi_interface(
      structure->time_integrator->get_velocity_np());

    fluid->ale_mapping->update(next_time,
                               false /* print_solver_info */,
                               fluid->time_integrator->get_number_of_time_steps());
    application->fluid->update_after_grid_motion(next_time);
    fluid->pde_operator->update_after_grid_motion(true /* update_matrix_free */);
    fluid->time_integrator->ale_update_after_remeshing();
  }
  else
  {
    std::shared_ptr<ContainerInterfaceData<1, dim, double>> ale_container;
    dealii::MatrixFree<dim, Number> const *                 ale_mf      = nullptr;
    unsigned int                                            ale_dof_idx = 0;
    std::set<dealii::types::boundary_id>                    ale_bids;
    get_ale_container_and_mf(ale_container, ale_mf, ale_dof_idx, ale_bids);

    if(fluid_changed)
    {
      ale_container->rebind_after_amr(*ale_mf, ale_dof_idx, ale_bids, mpi_comm);

      fluid->pde_operator->get_container_interface_data()->rebind_after_amr(
        fluid->pde_operator->get_matrix_free(),
        fluid->pde_operator->get_dof_index_velocity(),
        fluid_interface_bids,
        mpi_comm);
    }

    if(structure_changed and parameters.traction_transfer == TractionTransfer::PointEvaluation)
    {
      structure->pde_operator->get_container_interface_data_neumann()->rebind_after_amr(
        *structure->pde_operator->get_matrix_free(),
        structure->pde_operator->get_dof_index(),
        structure_interface_bids,
        mpi_comm);
    }

    structure_to_ale->rebind_after_amr(ale_container,
                                       structure->pde_operator->get_dof_handler(),
                                       *structure->mapping);
    structure_to_fluid->rebind_after_amr(fluid->pde_operator->get_container_interface_data(),
                                         structure->pde_operator->get_dof_handler(),
                                         *structure->mapping);
    if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
    {
      fluid_to_structure->rebind_after_amr(
        structure->pde_operator->get_container_interface_data_neumann(),
        fluid->pde_operator->get_dof_handler_u(),
        *fluid->mapping);
    }

    ale_container->clear_amr_snapshot();
    fluid->pde_operator->get_container_interface_data()->clear_amr_snapshot();
    if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
      structure->pde_operator->get_container_interface_data_neumann()->clear_amr_snapshot();

    coupling_structure_to_ale(structure->time_integrator->get_displacement_np());
    structure_to_fluid->update_data(structure->time_integrator->get_velocity_np());
    structure->time_integrator->set_velocity_fsi_interface(
      structure->time_integrator->get_velocity_np());
  }

  // Recompute end-of-step fluid traction on the adapted meshes so nodal force
  // scaling (TractionTransfer::Residual) and stress caches remain exact.
  if(parameters.traction_transfer == TractionTransfer::PointEvaluation)
  {
    fluid->pde_operator->initialize_vector_velocity(traction_fluid_np);
    fluid->pde_operator->interpolate_stress_bc(traction_fluid_np,
                                               fluid->time_integrator->get_velocity_np(),
                                               fluid->time_integrator->get_pressure_np());
    traction_fluid_np *= -1.0;
    traction_fluid_n = traction_fluid_np;
    fluid_to_structure->update_data(traction_fluid_np);
  }
  else if(parameters.traction_transfer == TractionTransfer::Residual)
  {
    std::vector<dealii::Tensor<1, dim, double>> force_points;
    compute_fluid_force_points(force_points,
                               fluid->time_integrator->get_velocity_np(),
                               fluid->time_integrator->get_pressure_np());
    assemble_force_on_structure(traction_fluid_np, force_points);
    traction_fluid_n = traction_fluid_np;
    structure->pde_operator->set_fsi_interface_force(traction_fluid_np);
  }

  force_fluid_velocity.clear();
  force_fluid_pressure.clear();
  fluid_velocity_updated = true;
  fluid_pressure_updated = true;
  part_net_vol_c_gamma   = VectorType();
  part_net_vol_z_gamma   = VectorType();

  if(partitioned_solver != nullptr)
    partitioned_solver->setup(fluid, structure);
  if(pressure_structure_monolithic_solver != nullptr)
  {
    pressure_structure_monolithic_solver->setup(fluid,
                                                structure,
                                                structure_to_fluid,
                                                fluid_to_structure);
  }
  if(monolithic_schur_solver != nullptr)
    monolithic_schur_solver->setup(fluid, structure, structure_to_fluid, fluid_to_structure);

  return true;
}

template<int dim, typename Number>
void
Driver<dim, Number>::compute_fluid_force_points(
  std::vector<dealii::Tensor<1, dim, double>> & force_points,
  VectorType const &                            velocity_fluid,
  VectorType const &                            pressure_fluid) const
{
  fluid->pde_operator->compute_interface_force(force_points,
                                               velocity_fluid,
                                               pressure_fluid,
                                               true /* velocity_part */,
                                               true /* pressure_part */,
                                               parameters.interface_force_continuity_penalty);
}

template<int dim, typename Number>
void
Driver<dim, Number>::assemble_force_on_structure(
  VectorType &                                        force_structure,
  std::vector<dealii::Tensor<1, dim, double>> const & force_points) const
{
  structure->pde_operator->initialize_dof_vector(force_structure);
  structure_to_fluid->integrate_transposed(force_structure,
                                           fluid->pde_operator->get_quad_index_velocity_standard(),
                                           force_points,
                                           structure->pde_operator->get_affine_constraints());
}

template<int dim, typename Number>
void
Driver<dim, Number>::solve_prestress() const
{
  dealii::Timer timer;
  timer.restart();

  PrestressData const & prestress = parameters.prestress;

  pcout << std::endl
        << print_horizontal_line() << std::endl
        << std::endl
        << "Prestressed start: compute the stress-free reference configuration" << std::endl;

  create_directories(prestress.get_directory(), mpi_comm);

  // The structure is rigid in the imaged geometry: zero displacement of the
  // fluid mesh and zero velocity at the interface.
  VectorType zero_structure;
  structure->pde_operator->initialize_dof_vector(zero_structure);
  structure_to_fluid->update_data(zero_structure);

  // Load of the inverse problem: the force of the fluid at the interface
  // quadrature points of the imaged fluid mesh.
  std::vector<dealii::Tensor<1, dim, double>> force_points;
  bool                                        fluid_state_stored = false;
  if(prestress.load == PrestressLoad::FluidState)
  {
    {
      dealii::Timer sub_timer;
      sub_timer.restart();

      bool const run_fluid =
        prestress.fluid_end_time > application->fluid->get_parameters().start_time;
      while(run_fluid and not fluid->time_integrator->finished())
      {
        fluid->time_integrator->advance_one_timestep_pre_solve(true);
        solve_subproblem_mesh(zero_structure);
        structure_to_fluid->update_data(zero_structure);
        fluid->time_integrator->advance_one_timestep_partitioned_solve(
          true /* first_coupling_iteration */,
          true /* update_velocity */,
          true /* update_pressure */);
        fluid->time_integrator->advance_one_timestep_post_solve();
      }

      timer_tree.insert({"FSI", "Prestress", "Fluid"}, sub_timer.wall_time());
    }

    // The fluid state is stored, such that the fluid of `PrestressMode::Read`
    // starts from the state the load has been computed with.
    fluid->time_integrator->write_restart_now();
    save_coarse_triangulation_from_level_0<dim>(prestress.restart_data("fluid"),
                                                *fluid->grid->triangulation);
    fluid_state_stored = true;

    // The force of the fluid state at t_n is computed with the parameters
    // depending on the velocity at t_n, e.g., the penalty parameters, instead
    // of those of the extrapolated velocity of the last time step. The fluid
    // of `PrestressMode::Read` does the same after the restart.
    fluid->pde_operator->update_velocity_dependent_parameters(
      fluid->time_integrator->get_velocity());

    compute_fluid_force_points(force_points,
                               fluid->time_integrator->get_velocity(),
                               fluid->time_integrator->get_pressure());
  }
  else if(prestress.load == PrestressLoad::ConstantPressure)
  {
    // The fluid works with the kinematic pressure.
    VectorType velocity, pressure;
    fluid->pde_operator->initialize_vector_velocity(velocity);
    fluid->pde_operator->initialize_vector_pressure(pressure);
    double const kinematic_pressure =
      prestress.pressure / application->fluid->get_parameters().density;
    Utilities::interpolate(*fluid->pde_operator->get_mapping(),
                           fluid->pde_operator->get_dof_handler_p(),
                           dealii::Functions::ConstantFunction<dim>(kinematic_pressure),
                           pressure);

    compute_fluid_force_points(force_points, velocity, pressure);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("PrestressLoad not implemented."));
  }

  {
    VectorType force;
    assemble_force_on_structure(force, force_points);
    pcout << std::endl
          << "Prestress load: ||f||_2 = " << std::scientific << std::setprecision(6)
          << force.l2_norm() << " at t = " << fluid->time_integrator->get_time() << std::endl;
  }

  // Inverse problem: the stress-free configuration in which the structure,
  // loaded with the force `force`, deforms to the imaged geometry.
  unsigned int n_fixed_point_iterations = 0;
  VectorType   displacement;
  {
    dealii::Timer sub_timer;
    sub_timer.restart();

    Structure::DriverInverseAnalysis<dim, Number> inverse_analysis(
      structure->pde_operator,
      structure->postprocessor,
      application->structure->get_parameters(),
      mpi_comm,
      is_test);
    inverse_analysis.setup();
    // With zero normal displacements, the constraints depend on the reference
    // configuration, which changes in every fixed-point iteration.
    inverse_analysis.set_external_force(
      [&](VectorType & force) { assemble_force_on_structure(force, force_points); });
    inverse_analysis.solve();

    structure->pde_operator->initialize_dof_vector(displacement);
    displacement.copy_locally_owned_data_from(inverse_analysis.get_displacement());

    // The stress-free reference configuration is the one `PrestressMode::Read`
    // starts from.
    VectorType shift(displacement);
    shift *= -1.0;
    structure->pde_operator->shift_reference_configuration(shift);
    n_fixed_point_iterations = inverse_analysis.get_number_of_fixed_point_iterations();

    timer_tree.insert({"FSI", "Prestress", "Inverse analysis"}, sub_timer.wall_time());
  }

  // Store the prestress state, with the force assembled in the stress-free
  // reference configuration as in `PrestressMode::Read`.
  VectorType force;
  assemble_force_on_structure(force, force_points);
  RestartData const restart_data_structure = prestress.restart_data("solid");
  structure->pde_operator->serialize_vectors({&displacement, &force}, restart_data_structure);
  save_coarse_triangulation_from_level_0<dim>(restart_data_structure,
                                              *structure->grid->triangulation);

  double const max_displacement = displacement.linfty_norm();
  double const force_norm       = force.l2_norm();
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
  {
    JsonMetadata info("ExaDG prestress state: the displacement u_dia from the stress-free "
                      "reference configuration to the imaged geometry of the structure and "
                      "the nodal force f of the fluid it is in equilibrium with, stored in "
                      "solid.*, and the fluid state the force is computed with, stored in "
                      "fluid.* if fluid_state_stored is true.");
    info.put("load", prestress.load);
    info.put("pressure", prestress.pressure);
    info.put("time", fluid->time_integrator->get_time());
    info.put("fluid_state_stored", fluid_state_stored);
    info.put("pull_back_fiber_directions", prestress.pull_back_fiber_directions);
    info.put("inverse_analysis_fixed_point_iterations", n_fixed_point_iterations);
    info.put("displacement_linfty_norm", max_displacement);
    info.put("force_l2_norm", force_norm);
    info.put("n_dofs_structure", structure->pde_operator->get_number_of_dofs());
    info.put("n_mpi_processes", dealii::Utilities::MPI::n_mpi_processes(mpi_comm));
    info.write(prestress.info_filename());
  }
  MPI_Barrier(mpi_comm);

  pcout << std::endl
        << "Prestressed start: stored the prestress state in " << prestress.get_directory()
        << std::endl
        << "  fixed-point iterations = " << n_fixed_point_iterations << std::endl
        << "  ||u_dia||_inf          = " << std::scientific << std::setprecision(6)
        << max_displacement << std::endl
        << "  ||f||_2                = " << force_norm << std::endl
        << print_horizontal_line() << std::endl;

  timer_tree.insert({"FSI", "Prestress"}, timer.wall_time());
}

template<int dim, typename Number>
void
Driver<dim, Number>::print_prestress_equilibrium() const
{
  // Residual of the balance of momentum of the structure at the start without
  // inertia, i.e., f_int(u_dia) - f(t_0) with the fluid force f(t_0) at the
  // start. It vanishes up to the tolerance of the inverse problem if f(t_0) is
  // the force of the prestress state.
  VectorType residual, zero;
  structure->pde_operator->initialize_dof_vector(residual);
  structure->pde_operator->initialize_dof_vector(zero);
  structure->pde_operator->evaluate_nonlinear_residual(
    residual,
    structure->time_integrator->get_displacement_n(),
    zero,
    0.0 /* no mass term */,
    0.0 /* no boundary mass term */,
    structure->time_integrator->get_time());

  double const force_norm =
    std::max(static_cast<double>(structure->prestress_force.l2_norm()), 1.0e-300);

  VectorType force_difference(traction_fluid_np);
  force_difference -= structure->prestress_force;

  pcout << std::endl
        << "Prestressed start at t = " << std::scientific << std::setprecision(6)
        << structure->time_integrator->get_time() << ":" << std::endl
        << "  ||f_int(u_dia) - f(t_0)||_2 / ||f||_2 = " << residual.l2_norm() / force_norm
        << std::endl
        << "  ||f(t_0) - f||_2 / ||f||_2             = " << force_difference.l2_norm() / force_norm
        << std::endl;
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

  if(parameters.prestress.mode == PrestressMode::Compute)
  {
    timer_tree.insert({"FSI"}, total_time);
    pcout << std::endl << "Timings for level 1:" << std::endl;
    timer_tree.print_level(pcout, 1);
    return;
  }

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

  if(parameters.print_detailed_work_stats)
  {
    auto const fl_stats  = fluid->time_integrator->get_fluid_work_stats();
    auto const st_stats  = structure->time_integrator->get_structure_work_stats();
    auto const ale_stats = fluid->ale_mapping->get_ale_work_stats();

    double const n_steps_d = std::max(1.0, static_cast<double>(N_time_steps));
    double const diag_d    = std::max(1.0, static_cast<double>(n_diagnostic_steps));

    pcout << std::endl << "[FSI_WORK_STATS_BEGIN]" << std::endl;
    pcout << "time_steps=" << N_time_steps << std::endl;
    pcout << "total_dofs=" << DoFs << std::endl;
    pcout << "fluid_dofs=" << fluid->pde_operator->get_number_of_dofs() << std::endl;
    pcout << "structure_dofs=" << structure->pde_operator->get_number_of_dofs() << std::endl;
    pcout << "mpi_ranks=" << N_mpi_processes << std::endl;
    pcout << "wall_time_avg_s=" << total_time_avg << std::endl;

    if(pressure_structure_monolithic_solver.get() != nullptr)
    {
      auto const   ms     = pressure_structure_monolithic_solver->get_work_stats();
      double const newt_d = std::max(1.0, static_cast<double>(ms.n_newton_iterations));
      pcout << "solver_mode=SemiMonolithicIPS" << std::endl;
      pcout << "unconverged_steps=0" << std::endl;
      pcout << "outer_iters_total=" << ms.n_newton_iterations << std::endl;
      pcout << "outer_iters_per_step=" << static_cast<double>(ms.n_newton_iterations) / n_steps_d
            << std::endl;
      pcout << "fgmres_iters_total=" << ms.n_krylov_iterations << std::endl;
      pcout << "fgmres_per_step=" << static_cast<double>(ms.n_krylov_iterations) / n_steps_d
            << std::endl;
      pcout << "fgmres_per_newton=" << static_cast<double>(ms.n_krylov_iterations) / newt_d
            << std::endl;
      pcout << "line_search_backtracks=" << ms.n_line_search_backtracks << std::endl;
      pcout << "geom_probe_upgrades=0" << std::endl;
      pcout << "monolithic_fluid_residual_solves=0" << std::endl;
      pcout << "jfnk_fluid_probes=0" << std::endl;
      pcout << "jfnk_zero_trace_skips=0" << std::endl;
      pcout << "block_p00_vcycles=" << ms.n_block_p00_vcycles << std::endl;
      pcout << "precond_applies=" << ms.schur_stats.n_applies << std::endl;
      pcout << "precond_pressure_vcycles=" << ms.schur_stats.n_pressure_vcycles << std::endl;
      pcout << "precond_apply_pressure_vcycles="
            << (ms.schur_stats.n_pressure_vcycles -
                ms.schur_stats.n_woodbury_setup_pressure_vcycles)
            << std::endl;
      pcout << "precond_woodbury_setup_pressure_vcycles="
            << ms.schur_stats.n_woodbury_setup_pressure_vcycles << std::endl;
      pcout << "precond_structure_vcycles=" << ms.schur_stats.n_structure_vcycles << std::endl;
      pcout << "precond_apply_structure_vcycles="
            << (ms.schur_stats.n_structure_vcycles -
                ms.schur_stats.n_woodbury_setup_structure_vcycles)
            << std::endl;
      pcout << "precond_woodbury_setup_structure_vcycles="
            << ms.schur_stats.n_woodbury_setup_structure_vcycles << std::endl;
      pcout << "precond_rebuilds=" << ms.schur_stats.n_operator_rebuilds << std::endl;
    }
    else if(monolithic_schur_solver.get() != nullptr)
    {
      auto const   ms     = monolithic_schur_solver->get_work_stats();
      double const newt_d = std::max(1.0, static_cast<double>(ms.n_newton_iterations));
      pcout << "solver_mode=MonolithicSchur" << std::endl;
      pcout << "unconverged_steps=0" << std::endl;
      pcout << "outer_iters_total=" << ms.n_newton_iterations << std::endl;
      pcout << "outer_iters_per_step=" << static_cast<double>(ms.n_newton_iterations) / n_steps_d
            << std::endl;
      pcout << "fgmres_iters_total=" << ms.n_krylov_iterations << std::endl;
      pcout << "fgmres_per_step=" << static_cast<double>(ms.n_krylov_iterations) / n_steps_d
            << std::endl;
      pcout << "fgmres_per_newton=" << static_cast<double>(ms.n_krylov_iterations) / newt_d
            << std::endl;
      pcout << "line_search_backtracks=" << ms.n_line_search_backtracks << std::endl;
      pcout << "geom_probe_upgrades=" << ms.n_geom_probe_upgrades << std::endl;
      pcout << "monolithic_fluid_residual_solves=" << ms.n_fluid_residual_solves << std::endl;
      pcout << "jfnk_fluid_probes=" << ms.n_jfnk_fluid_probes << std::endl;
      pcout << "jfnk_zero_trace_skips=" << ms.n_jfnk_zero_trace_skips << std::endl;
      pcout << "block_p00_vcycles=0" << std::endl;
      pcout << "precond_applies=" << ms.schur_stats.n_applies << std::endl;
      pcout << "precond_pressure_vcycles=" << ms.schur_stats.n_pressure_vcycles << std::endl;
      pcout << "precond_apply_pressure_vcycles="
            << (ms.schur_stats.n_pressure_vcycles -
                ms.schur_stats.n_woodbury_setup_pressure_vcycles)
            << std::endl;
      pcout << "precond_woodbury_setup_pressure_vcycles="
            << ms.schur_stats.n_woodbury_setup_pressure_vcycles << std::endl;
      pcout << "precond_structure_vcycles=" << ms.schur_stats.n_structure_vcycles << std::endl;
      pcout << "precond_apply_structure_vcycles="
            << (ms.schur_stats.n_structure_vcycles -
                ms.schur_stats.n_woodbury_setup_structure_vcycles)
            << std::endl;
      pcout << "precond_woodbury_setup_structure_vcycles="
            << ms.schur_stats.n_woodbury_setup_structure_vcycles << std::endl;
      pcout << "precond_rebuilds=" << ms.schur_stats.n_operator_rebuilds << std::endl;
    }
    else
    {
      auto const ps = partitioned_solver->get_work_stats();
      pcout << "solver_mode=Partitioned" << std::endl;
      pcout << "unconverged_steps=" << ps.n_unconverged_steps << std::endl;
      pcout << "partitioned_max_iter_hits=" << ps.n_max_iter_hits << std::endl;
      pcout << "outer_iters_total=" << ps.total_iterations << std::endl;
      pcout << "outer_iters_per_step=" << static_cast<double>(ps.total_iterations) / n_steps_d
            << std::endl;
      pcout << "cold_start_steps=" << ps.cold_start_steps << std::endl;
      pcout << "cold_start_iters_per_step="
            << static_cast<double>(ps.cold_start_iterations) /
                 std::max(1.0, static_cast<double>(ps.cold_start_steps))
            << std::endl;
      pcout << "warm_steps=" << ps.warm_steps << std::endl;
      pcout << "warm_iters_per_step="
            << static_cast<double>(ps.warm_iterations) /
                 std::max(1.0, static_cast<double>(ps.warm_steps))
            << std::endl;
      pcout << "fgmres_iters_total=0" << std::endl;
      pcout << "fgmres_per_step=0" << std::endl;
      pcout << "fgmres_per_newton=0" << std::endl;
      pcout << "monolithic_fluid_residual_solves=0" << std::endl;
      pcout << "block_p00_vcycles=0" << std::endl;
      pcout << "precond_applies=0" << std::endl;
      pcout << "precond_pressure_vcycles=0" << std::endl;
      pcout << "precond_apply_pressure_vcycles=0" << std::endl;
      pcout << "precond_woodbury_setup_pressure_vcycles=0" << std::endl;
      pcout << "precond_structure_vcycles=0" << std::endl;
      pcout << "precond_apply_structure_vcycles=0" << std::endl;
      pcout << "precond_woodbury_setup_structure_vcycles=0" << std::endl;
      pcout << "precond_rebuilds=0" << std::endl;
    }

    pcout << "fluid_mom_or_coupled_calls=" << fl_stats.momentum_or_coupled_calls << std::endl;
    pcout << "fluid_mom_or_coupled_newton_iters=" << fl_stats.momentum_or_coupled_newton_iters
          << std::endl;
    pcout << "fluid_mom_or_coupled_linear_iters=" << fl_stats.momentum_or_coupled_linear_iters
          << std::endl;
    pcout << "fluid_ppe_calls=" << fl_stats.pressure_calls << std::endl;
    pcout << "fluid_ppe_linear_iters=" << fl_stats.pressure_linear_iters << std::endl;
    pcout << "fluid_proj_or_pen_calls=" << fl_stats.projection_or_penalty_calls << std::endl;
    pcout << "fluid_proj_or_pen_iters=" << fl_stats.projection_or_penalty_iters << std::endl;
    auto const st_eval_stats = structure->pde_operator->get_operator_eval_stats();
    pcout << "structure_calls=" << std::get<0>(st_stats) << std::endl;
    pcout << "structure_newton_iters=" << std::get<1>(st_stats) << std::endl;
    pcout << "structure_linear_iters="
          << (std::get<2>(st_stats) + n_net_vol_robin_structure_vcycles) << std::endl;
    pcout << "net_vol_robin_structure_vcycles=" << n_net_vol_robin_structure_vcycles << std::endl;
    pcout << "structure_residual_evals=" << st_eval_stats.residual_evaluations << std::endl;
    pcout << "structure_tangent_updates=" << st_eval_stats.tangent_linearizations << std::endl;
    pcout << "structure_precond_updates=" << st_eval_stats.preconditioner_updates << std::endl;
    pcout << "structure_fiber_switch_changes=" << st_eval_stats.fiber_switch_changes << std::endl;
    pcout << "ale_calls=" << std::get<0>(ale_stats) << std::endl;
    pcout << "ale_newton_iters=" << std::get<1>(ale_stats) << std::endl;
    pcout << "ale_linear_iters=" << std::get<2>(ale_stats) << std::endl;
    pcout << "max_end_step_coupled_residual=" << max_end_step_coupled_residual << std::endl;
    pcout << "rms_end_step_coupled_residual="
          << std::sqrt(sum_sq_end_step_coupled_residual / diag_d) << std::endl;
    pcout << "max_end_step_interface_vel_jump_l2=" << max_end_step_interface_vel_jump_l2
          << std::endl;
    pcout << "rms_end_step_interface_vel_jump_l2="
          << std::sqrt(sum_sq_end_step_interface_vel_jump / diag_d) << std::endl;
    pcout << "cum_interface_work_solid_genalpha=" << cum_interface_work_solid_genalpha << std::endl;
    pcout << "cum_interface_work_fluid_trace_np=" << cum_interface_work_fluid_trace_np << std::endl;
    pcout << "cum_interface_work_fluid_uh_np=" << cum_interface_work_fluid_uh_np << std::endl;
    pcout << "max_end_step_port_bc_defect_pa=" << max_end_step_port_bc_defect_pa << std::endl;
    pcout << "rms_end_step_port_bc_defect_pa="
          << std::sqrt(sum_sq_end_step_port_bc_defect_pa / diag_d) << std::endl;
    pcout << "max_end_step_port_trace_defect_pa=" << max_end_step_port_trace_defect_pa << std::endl;
    pcout << "rms_end_step_port_trace_defect_pa="
          << std::sqrt(sum_sq_end_step_port_trace_defect_pa / diag_d) << std::endl;
    for(auto const & [step, time, res] : unconverged_step_list)
      pcout << "unconverged_step=" << step << " t=" << time << " coupled_res=" << res << std::endl;

    // Wall time, memory, and timer imbalance over the MPI processes.
    dealii::Utilities::MPI::MinMaxAvg const wall =
      dealii::Utilities::MPI::min_max_avg(total_time, mpi_comm);
    pcout << "wall_time_min_s=" << wall.min << std::endl;
    pcout << "wall_time_max_s=" << wall.max << std::endl;
    dealii::Utilities::System::MemoryStats mem;
    dealii::Utilities::System::get_memory_stats(mem);
    dealii::Utilities::MPI::MinMaxAvg const peak_rss =
      dealii::Utilities::MPI::min_max_avg(static_cast<double>(mem.VmHWM) / 1024.0, mpi_comm);
    pcout << "peak_rss_per_rank_min_mb=" << peak_rss.min << std::endl;
    pcout << "peak_rss_per_rank_avg_mb=" << peak_rss.avg << std::endl;
    pcout << "peak_rss_per_rank_max_mb=" << peak_rss.max << std::endl;
    pcout << "peak_rss_total_mb=" << peak_rss.sum << std::endl;
    pcout << "[FSI_WORK_STATS_END]" << std::endl;

    timer_tree.print_min_max_avg(pcout, "[FSI_TIMER]");
  }

  if(parameters.print_extended_diagnostics)
  {
    print_multigrid_summary_line("[FSI_MG_COARSE]",
                                 "fluid_pressure",
                                 fluid->pde_operator->get_pressure_multigrid_diagnostic_info());
    print_multigrid_summary_line("[FSI_MG_COARSE]",
                                 "structure",
                                 structure->pde_operator->get_multigrid_diagnostic_info());
    print_multigrid_summary_line("[FSI_MG_COARSE]",
                                 "ale",
                                 fluid->ale_mapping->get_ale_multigrid_diagnostic_info());
  }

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
