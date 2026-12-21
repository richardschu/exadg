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
#include <type_traits>

// deal.II
#include <deal.II/base/timer.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>

// ExaDG
#include <exadg/fluid_structure_interaction/monolithic/monolithic_schur_solver.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/newton_solver.h>
#include <exadg/utilities/print_solver_results.h>

namespace ExaDG
{
namespace FSI
{
namespace
{
template<typename VectorType>
struct SchurJacobianOperator
{
  std::function<void(VectorType &, VectorType const &)> apply_fn;

  void
  vmult(VectorType & dst, VectorType const & src) const
  {
    apply_fn(dst, src);
  }
};

template<int dim, typename Number>
struct ScopedJFNKProbeGuard
{
  IncNS::TimeIntBDF<dim, Number> &      time_int;
  IncNS::ReducedOrderNetworkInterface * network_ptr = nullptr;
  std::vector<double>                   saved_trial_port_pressures;
  bool                                  restore_port_state = false;

  ScopedJFNKProbeGuard(IncNS::TimeIntBDF<dim, Number> &      time_int_in,
                       double const                          probe_rel_tol,
                       double const                          probe_abs_tol,
                       RelTolReference const                 probe_ref,
                       bool const                            allow_relaxation = false,
                       IncNS::ReducedOrderNetworkInterface * net_in           = nullptr,
                       bool const                            restore_ports_in = false)
    : time_int(time_int_in), network_ptr(net_in), restore_port_state(restore_ports_in)
  {
    if(restore_port_state and network_ptr != nullptr and network_ptr->has_implicit_coupling())
      saved_trial_port_pressures = network_ptr->get_trial_pressure_vector();

    time_int.set_jfnk_probe_mode(true, probe_rel_tol, probe_abs_tol, probe_ref, allow_relaxation);
  }

  ~ScopedJFNKProbeGuard()
  {
    time_int.set_jfnk_probe_mode(false, 1.0);
    if(restore_port_state and network_ptr != nullptr and network_ptr->has_implicit_coupling())
      network_ptr->set_trial_port_pressures(saved_trial_port_pressures);
  }
};
} // namespace

template<int dim, typename Number>
MonolithicSchurSolver<dim, Number>::MonolithicSchurSolver(Parameters const & parameters_in,
                                                          MPI_Comm const &   comm_in,
                                                          bool const         is_test_in)
  : parameters(parameters_in),
    mpi_comm(comm_in),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(comm_in) == 0),
    is_test(is_test_in),
    timer_tree(std::make_shared<TimerTree>())
{
}

template<int dim, typename Number>
void
MonolithicSchurSolver<dim, Number>::setup(
  std::shared_ptr<SolverFluid<dim, Number>>          fluid_in,
  std::shared_ptr<SolverStructure<dim, Number>>      structure_in,
  std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid_in,
  std::shared_ptr<InterfaceCoupling<1, dim, Number>> fluid_to_structure_in)
{
  AssertThrow((std::is_same_v<Number, double>),
              dealii::ExcMessage(
                "MonolithicSchurSolver requires double precision (Number = double)."));

  fluid              = fluid_in;
  structure          = structure_in;
  structure_to_fluid = structure_to_fluid_in;
  fluid_to_structure = fluid_to_structure_in;

  force_fluid_velocity.clear();
  force_fluid_pressure.clear();
  last_initial_wall_residual = VectorType();

  bool const include_viscous =
    parameters.include_viscous_impedance and
    (parameters.update_method != UpdateMethod::ImplicitPressureStructure);

  schur_preconditioner =
    std::make_shared<FSISchurPreconditioner<dim, Number>>(parameters, mpi_comm, include_viscous);
  schur_preconditioner->setup(fluid, structure, structure_to_fluid);
}

template<int dim, typename Number>
void
MonolithicSchurSolver<dim, Number>::determine_fluid_update_flags(bool const is_first_solve,
                                                                 bool &     update_velocity,
                                                                 bool &     update_pressure) const
{
  if(is_first_solve)
  {
    update_velocity = true;
    update_pressure = true;
    return;
  }

  if(parameters.update_method == UpdateMethod::Implicit or
     parameters.update_method == UpdateMethod::GeometricExplicit)
  {
    update_velocity = true;
    update_pressure = true;
  }
  else if(parameters.update_method == UpdateMethod::ImplicitPressureStructure)
  {
    update_velocity = false;
    update_pressure = true;
  }
  else if(parameters.update_method == UpdateMethod::ImplicitVelocityStructure)
  {
    update_velocity = true;
    update_pressure = false;
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Unsupported UpdateMethod in MonolithicSchurSolver."));
  }
}

template<int dim, typename Number>
void
MonolithicSchurSolver<dim, Number>::extract_unblended_fluid_traction(VectorType & traction_np,
                                                                     bool const   update_velocity,
                                                                     bool const   update_pressure)
{
  VectorType const & velocity_fluid = fluid->time_integrator->get_velocity_np();
  VectorType const & pressure_fluid = fluid->time_integrator->get_pressure_np();

  if(parameters.traction_transfer == TractionTransfer::Residual)
  {
    if(update_velocity)
    {
      fluid->pde_operator->compute_interface_force(force_fluid_velocity,
                                                   velocity_fluid,
                                                   pressure_fluid,
                                                   true /* velocity_part */,
                                                   false /* pressure_part */,
                                                   parameters.interface_force_continuity_penalty);
    }
    if(update_pressure)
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

    structure->pde_operator->initialize_dof_vector(traction_np);
    structure_to_fluid->integrate_transposed(
      traction_np,
      fluid->pde_operator->get_quad_index_velocity_standard(),
      force_points,
      structure->pde_operator->get_affine_constraints());
  }
  else
  {
    fluid->pde_operator->initialize_vector_velocity(traction_np);
    fluid->pde_operator->interpolate_stress_bc(traction_np, velocity_fluid, pressure_fluid);
    traction_np *= -1.0;
  }
}

template<int dim, typename Number>
void
MonolithicSchurSolver<dim, Number>::solve(
  std::function<void(VectorType const &)> const & move_mesh_fn,
  VectorType &                                    traction_fluid_n,
  VectorType &                                    traction_fluid_np)
{
  dealii::Timer timer_total;
  timer_total.restart();

  VectorType const traction_n_step(traction_fluid_np);

  VectorType d_np_init;
  structure->pde_operator->initialize_dof_vector(d_np_init);

  if(parameters.initial_guess_coupling_scheme ==
     InitialGuessCouplingScheme::SolutionExtrapolatedToEndOfTimeStep)
  {
    structure->time_integrator->extrapolate_displacement_to_np(
      d_np_init, parameters.displacement_extrapolation_order);
  }
  else if(parameters.initial_guess_coupling_scheme ==
          InitialGuessCouplingScheme::ConvergedSolutionOfPreviousTimeStep)
  {
    d_np_init = structure->time_integrator->get_displacement_n();
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Unsupported InitialGuessCouplingScheme."));
  }

  VectorType structure_const_vector;
  structure->time_integrator->compute_step_const_vector(structure_const_vector);

  double const alpha_f       = structure->time_integrator->get_alpha_f();
  double const scaling_acc   = structure->time_integrator->get_step_scaling_factor_acceleration();
  double const scaling_vel   = structure->time_integrator->get_step_scaling_factor_velocity();
  double const mid_time      = structure->time_integrator->get_step_mid_time();
  unsigned int const q_idx_u = fluid->pde_operator->get_quad_index_velocity_standard();

  auto const compute_interface_array_stats = [&]() -> std::pair<double, double> {
    auto const & arr =
      fluid->pde_operator->get_container_interface_data()->get_array_solution(q_idx_u);
    double       local_sq    = 0.0;
    double const local_count = static_cast<double>(arr.size());
    for(auto const & val : arr)
      local_sq += val.norm_square();
    double const global_sq    = dealii::Utilities::MPI::sum(local_sq, mpi_comm);
    double const global_count = dealii::Utilities::MPI::sum(local_count, mpi_comm);
    return {std::sqrt(global_sq), std::max(1.0, global_count)};
  };

  VectorType solution;
  structure->time_integrator->compute_mid_displacement_from_np(solution, d_np_init);
  structure->pde_operator->resolve_step_constraints(solution, mid_time);

  // Move fluid ALE mesh to the initial predicted interface configuration.
  VectorType d_np_mesh;
  structure->time_integrator->compute_displacement_np_from_mid(d_np_mesh, solution);
  move_mesh_fn(d_np_mesh);
  bool mesh_moved_since_schur_update = true;

  VectorType residual(solution), increment(solution), trial(solution);
  VectorType latest_traction_np;
  VectorType latest_traction_blended;

  auto const evaluate_fluid_traction_for_mid_disp = [&](VectorType &       traction_np_out,
                                                        VectorType const & d_mid_in,
                                                        bool const         is_first_solve,
                                                        bool const         store_fluid_state,
                                                        bool const         move_mesh_now) {
    VectorType d_mid_resolved(d_mid_in);
    structure->pde_operator->resolve_step_constraints(d_mid_resolved, mid_time);

    if(move_mesh_now)
    {
      VectorType d_np_now;
      structure->time_integrator->compute_displacement_np_from_mid(d_np_now, d_mid_resolved);
      move_mesh_fn(d_np_now);
    }

    VectorType v_np_now;
    structure->time_integrator->compute_velocity_np_from_mid_displacement(v_np_now, d_mid_resolved);
    structure_to_fluid->update_data(v_np_now);

    bool update_vel  = true;
    bool update_pres = true;
    determine_fluid_update_flags(is_first_solve, update_vel, update_pres);

    fluid->time_integrator->advance_one_timestep_partitioned_solve(is_first_solve,
                                                                   update_vel,
                                                                   update_pres,
                                                                   store_fluid_state);

    extract_unblended_fluid_traction(traction_np_out, update_vel, update_pres);
  };

  auto const & fluid_param = fluid->pde_operator->get_parameters();
  double const eval_rel_tol =
    std::min(1.e-2 * parameters.rel_tol, 1.e-2 * parameters.jfnk_perturbation);

  auto const evaluate_residual = [&](VectorType &       res,
                                     VectorType const & d_mid_in,
                                     bool const         is_first_solve,
                                     bool const         store_fluid_state,
                                     bool const         move_mesh_now) {
    {
      bool const is_linear_fluid = not fluid_param.nonlinear_problem_has_to_be_solved();
      ScopedJFNKProbeGuard<dim, Number> eval_guard(*fluid->time_integrator,
                                                   eval_rel_tol,
                                                   is_linear_fluid ? 1.e-18 : 0.0,
                                                   RelTolReference::InitialResidual);
      evaluate_fluid_traction_for_mid_disp(
        latest_traction_np, d_mid_in, is_first_solve, store_fluid_state, move_mesh_now);
    }
    ++n_fluid_residual_solves;

    latest_traction_blended = latest_traction_np;
    latest_traction_blended.sadd(1.0 - alpha_f, alpha_f, traction_n_step);

    if(parameters.traction_transfer == TractionTransfer::Residual)
    {
      structure->pde_operator->set_fsi_interface_force(latest_traction_blended);
    }
    else
    {
      fluid_to_structure->update_data(latest_traction_blended);
    }

    structure->pde_operator->evaluate_step_residual(
      res, d_mid_in, structure_const_vector, scaling_acc, scaling_vel, mid_time);
  };

  evaluate_residual(residual,
                    solution,
                    true /* is_first_solve */,
                    true /* store_fluid_state */,
                    false /* move_mesh_now */);

  double       norm_r   = residual.l2_norm();
  double const norm_r_0 = norm_r;

  unsigned int       newton_iter                 = 0;
  unsigned int       step_krylov_iters           = 0;
  bool               step_converged_by_increment = false;
  bool const         structure_nonlinear         = structure->pde_operator->is_nonlinear();
  unsigned int const time_step_number            = n_time_steps + 1;

  bool const move_mesh_in_probe =
    (parameters.update_method == UpdateMethod::Implicit) and
    (parameters.monolithic_geometry_update == MonolithicGeometryUpdate::InsideResidual);
  bool const move_mesh_on_trial = (parameters.update_method == UpdateMethod::Implicit);

  auto const refresh_base_residual_safely = [&](VectorType const & d_mid_pt,
                                                bool const         reseed_stored_state,
                                                VectorType const * fallback_traction_np = nullptr,
                                                VectorType const * fallback_traction_blended =
                                                  nullptr) {
    if(reseed_stored_state)
    {
      try
      {
        evaluate_residual(residual,
                          d_mid_pt,
                          false /* is_first_solve */,
                          true /* store_fluid_state */,
                          false /* move_mesh_now */);
      }
      catch(Newton::NewtonExceptionMaxIterationsLinesearch const &)
      {
      }
    }

    try
    {
      evaluate_residual(residual,
                        d_mid_pt,
                        false /* is_first_solve */,
                        false /* store_fluid_state */,
                        false /* move_mesh_now */);
    }
    catch(Newton::NewtonExceptionMaxIterationsLinesearch const &)
    {
      // Inner fluid Newton solver is already at its floating-point round-off
      // floor at `d_mid_pt`; restore known base traction before recomputing the
      // structure residual so a rejected trial's traction never leaks.
      if(fallback_traction_np != nullptr)
        latest_traction_np = *fallback_traction_np;
      if(fallback_traction_blended != nullptr)
      {
        latest_traction_blended = *fallback_traction_blended;
        if(parameters.traction_transfer == TractionTransfer::Residual)
          structure->pde_operator->set_fsi_interface_force(latest_traction_blended);
        else
          fluid_to_structure->update_data(latest_traction_blended);
      }
      structure->pde_operator->evaluate_step_residual(
        residual, d_mid_pt, structure_const_vector, scaling_acc, scaling_vel, mid_time);
    }
  };

  while(norm_r > parameters.abs_tol and norm_r > parameters.rel_tol * norm_r_0 and
        newton_iter < parameters.monolithic_max_newton_iter)
  {
    VectorType d_mid_base(solution);
    structure->pde_operator->resolve_step_constraints(d_mid_base, mid_time);

    VectorType d_np_base, v_np_base;
    structure->time_integrator->compute_displacement_np_from_mid(d_np_base, d_mid_base);
    structure->time_integrator->compute_velocity_np_from_mid_displacement(v_np_base, d_mid_base);

    // Refresh base residual and traction with `is_first_solve = false` and
    // `store_fluid_state = false` so the base residual, base traction, all JFNK
    // directional probes, and line-search trials share the exact same lagged
    // fluid state (`*_last_iter`) for penalty, viscosity, and transport terms.
    refresh_base_residual_safely(d_mid_base, false /* reseed_stored_state */);
    VectorType jfnk_traction_np_base(latest_traction_np);
    norm_r = residual.l2_norm();
    if(norm_r <= parameters.abs_tol or norm_r <= parameters.rel_tol * norm_r_0)
      break;

    VectorType r_s_base(residual);
    VectorType traction_blended_base(latest_traction_blended);

    // Restore exact base interface loads on the structure operator prior to
    // structure tangent linearization.
    if(parameters.traction_transfer == TractionTransfer::Residual)
      structure->pde_operator->set_fsi_interface_force(traction_blended_base);
    else
      fluid_to_structure->update_data(traction_blended_base);

    bool const update_struct_prec =
      (newton_iter == 0 and structure->time_integrator->should_update_preconditioner()) or
      (newton_iter > 0 and structure_nonlinear);

    dealii::Timer timer_prec;
    structure->pde_operator->linearize_for_step(
      d_mid_base, scaling_acc, scaling_vel, mid_time, update_struct_prec);
    schur_preconditioner->update_for_step(time_step_number,
                                          mesh_moved_since_schur_update,
                                          (newton_iter == 0) or structure_nonlinear);
    mesh_moved_since_schur_update = false;
    timer_tree->insert({"Monolithic Schur", "Preconditioner update"}, timer_prec.wall_time());

    auto const [norm_v_iface_base, n_iface_pts] = compute_interface_array_stats();
    VectorType const & u_f_base                 = fluid->time_integrator->get_velocity_np();
    double const       u_f_rms                  = static_cast<double>(u_f_base.l2_norm()) /
                           std::sqrt(std::max(1.0, static_cast<double>(u_f_base.size())));
    double const v_iface_rms_ref =
      std::max({norm_v_iface_base / std::sqrt(n_iface_pts), u_f_rms, 1.e-1});
    double const v_iface_norm_ref = v_iface_rms_ref * std::sqrt(n_iface_pts);

    double const dv_dd_mid =
      std::abs(structure->time_integrator->get_velocity_derivative_wrt_mid_displacement());

    double const remaining_ratio = (parameters.rel_tol * norm_r_0) / std::max(norm_r, 1.e-30);
    double const base_eff_linear_rel_tol =
      std::min(0.2, std::max(parameters.monolithic_linear_rel_tol, 0.2 * remaining_ratio));

    auto const try_krylov_and_linesearch = [&](bool const     step_move_mesh_in_probe,
                                               double const   step_linear_rel_tol,
                                               unsigned int & step_n_krylov,
                                               double &       accepted_norm_r) -> bool {
      bool const probe_is_nonlinear = step_move_mesh_in_probe or
                                      fluid_param.implicit_nonlinear_convective_problem() or
                                      fluid_param.nonlinear_viscous_problem();
      double const eff_jfnk_eps =
        probe_is_nonlinear ?
          (fluid_param.nonlinear_viscous_problem() ?
             std::max(parameters.jfnk_perturbation, 1.e-3) :
             std::max(parameters.jfnk_perturbation, step_move_mesh_in_probe ? 1.e-5 : 1.e-6)) :
          std::max(parameters.jfnk_perturbation, 1.e-3);
      double const step_probe_rel_tol = std::min(1.e-3, 0.1 * step_linear_rel_tol);

      SchurJacobianOperator<VectorType> jacobian_op{[&](VectorType & dst, VectorType const & src) {
        // 1. Exact analytical matrix-free structure tangent A_ss(d_mid_base) * src.
        structure->pde_operator->apply_step_tangent(dst, src);

        // 2. Directional fluid traction derivative -D_{d_mid} f_{Gamma,mid}[src].
        VectorType w_constrained;
        structure->pde_operator->initialize_dof_vector(w_constrained);
        w_constrained.copy_locally_owned_data_from(src);
        structure->pde_operator->get_affine_constraints().distribute(w_constrained);

        // Normalize the JFNK perturbation by the actual interface trace norm ||T w||
        // seen by the fluid solver (unless disabled for ablation against ||w||_{Omega_s}).
        structure_to_fluid->update_data(w_constrained);
        double const norm_w_iface = compute_interface_array_stats().first;
        if(norm_w_iface == 0.0)
        {
          ++n_jfnk_zero_trace_skips;
          structure_to_fluid->update_data(v_np_base);
          return;
        }

        double const norm_w_scale =
          parameters.use_interface_trace_probe_scaling ?
            norm_w_iface :
            std::max(static_cast<double>(w_constrained.l2_norm()), norm_w_iface);

        double eta = (eff_jfnk_eps * v_iface_norm_ref) / (dv_dd_mid * norm_w_scale);
        if(step_move_mesh_in_probe)
        {
          double const d_iface_norm_ref =
            std::max(static_cast<double>(d_mid_base.l2_norm()), 1.e-3 * std::sqrt(n_iface_pts));
          double const eta_mesh_cap =
            (std::max(parameters.jfnk_perturbation, 1.e-5) * d_iface_norm_ref * (1.0 - alpha_f)) /
            norm_w_scale;
          eta = std::min(eta, eta_mesh_cap);
        }

        VectorType d_mid_pert(d_mid_base);
        d_mid_pert.add(static_cast<Number>(eta), w_constrained);

        VectorType traction_np_pert;
        {
          double const probe_abs_tol =
            fluid_param.nonlinear_viscous_problem() ?
              1.e-30 :
              (not fluid_param.nonlinear_problem_has_to_be_solved() ? 1.e-20 : 0.0);
          ScopedJFNKProbeGuard<dim, Number> probe_guard(
            *fluid->time_integrator,
            step_probe_rel_tol,
            probe_abs_tol,
            RelTolReference::InitialResidual,
            true /* allow_relaxation */,
            fluid->pde_operator->get_reduced_order_port_operators().get_network().get(),
            true /* restore_ports_in */);

          evaluate_fluid_traction_for_mid_disp(traction_np_pert,
                                               d_mid_pert,
                                               false /* is_first_solve */,
                                               false /* store_fluid_state */,
                                               step_move_mesh_in_probe);
        }
        ++n_jfnk_fluid_probes;

        if(step_move_mesh_in_probe)
          move_mesh_fn(d_np_base);

        structure_to_fluid->update_data(v_np_base);

        if(parameters.traction_transfer == TractionTransfer::Residual)
        {
          traction_np_pert -= jfnk_traction_np_base;
          dst.add(static_cast<Number>(-(1.0 - alpha_f) / eta), traction_np_pert);
        }
        else
        {
          traction_np_pert -= jfnk_traction_np_base;
          traction_np_pert *= static_cast<Number>((1.0 - alpha_f) / eta);

          VectorType stress_pert(traction_blended_base);
          stress_pert += traction_np_pert;
          fluid_to_structure->update_data(stress_pert);

          VectorType tmp_r(d_mid_base);
          structure->pde_operator->evaluate_step_residual(
            tmp_r, d_mid_base, structure_const_vector, scaling_acc, scaling_vel, mid_time);
          tmp_r -= r_s_base;
          fluid_to_structure->update_data(traction_blended_base);

          dst += tmp_r;
        }
      }};

      if(newton_iter == 0)
        last_initial_wall_residual = r_s_base;

      VectorType neg_residual(r_s_base);
      neg_residual *= -1.0;
      increment = 0.0;

      dealii::Timer            timer_krylov;
      dealii::ReductionControl solver_control(parameters.monolithic_max_krylov_iter,
                                              0.5 * parameters.abs_tol,
                                              step_linear_rel_tol);
      typename dealii::SolverFGMRES<VectorType>::AdditionalData fgmres_data;
      fgmres_data.max_basis_size = parameters.monolithic_krylov_restart;
      dealii::SolverFGMRES<VectorType> fgmres(solver_control, fgmres_data);

      try
      {
        fgmres.solve(jacobian_op, increment, neg_residual, *schur_preconditioner);
      }
      catch(dealii::SolverControl::NoConvergence const &)
      {
        if(not std::isfinite(solver_control.last_value()) or
           solver_control.last_value() >= solver_control.initial_value())
        {
          throw;
        }
      }
      step_n_krylov += solver_control.last_step();
      timer_tree->insert({"Monolithic Schur", "FGMRES solve"}, timer_krylov.wall_time());

      // Backtracking Armijo line search with deformation admissibility guard.
      double             omega         = 1.0;
      double             norm_r_trial  = norm_r;
      unsigned int       n_damp        = 0;
      unsigned int const max_damp      = 10;
      double const       armijo_factor = 1.e-4;

      while(n_damp < max_damp)
      {
        trial.copy_locally_owned_data_from(solution);
        trial.add(static_cast<Number>(omega), increment);

        bool const   store_on_this_trial = (n_damp == 0);
        bool         trial_stored_fluid  = false;
        unsigned int local_trial_ok      = 0u;

        if(structure->pde_operator->is_valid_deformation(trial))
        {
          try
          {
            trial_stored_fluid = store_on_this_trial;
            evaluate_residual(
              residual, trial, false /* is_first_solve */, store_on_this_trial, move_mesh_on_trial);
            if(move_mesh_on_trial)
              mesh_moved_since_schur_update = true;

            norm_r_trial = residual.l2_norm();

            if(std::isfinite(norm_r_trial) and
               (norm_r_trial <= parameters.abs_tol or
                norm_r_trial <= parameters.rel_tol * norm_r_0 or
                norm_r_trial < (1.0 - armijo_factor * omega) * norm_r))
            {
              local_trial_ok = 1u;
            }
          }
          // Halve the step length if an inner fluid or ALE solve rejects the
          // trial state. These exceptions are raised on all ranks alike since
          // the convergence tests use global norms; other exceptions abort.
          catch(dealii::SolverControl::NoConvergence const &)
          {
          }
          catch(Newton::NewtonExceptionMaxIterations const &)
          {
          }
          catch(Newton::NewtonExceptionMaxIterationsLinesearch const &)
          {
          }
        }

        if(dealii::Utilities::MPI::min(local_trial_ok, mpi_comm) == 1u)
        {
          if(not store_on_this_trial)
          {
            evaluate_residual(residual,
                              trial,
                              false /* is_first_solve */,
                              true /* store_fluid_state */,
                              false /* move_mesh_now */);
            norm_r_trial = residual.l2_norm();
          }
          accepted_norm_r = norm_r_trial;
          n_line_search_backtracks += n_damp;
          return true;
        }

        if(trial_stored_fluid)
        {
          if(move_mesh_on_trial)
            move_mesh_fn(d_np_base);
          refresh_base_residual_safely(d_mid_base,
                                       true /* reseed_stored_state */,
                                       &jfnk_traction_np_base,
                                       &traction_blended_base);
          jfnk_traction_np_base = latest_traction_np;
          traction_blended_base = latest_traction_blended;
          r_s_base              = residual;
          norm_r                = residual.l2_norm();
        }

        omega *= 0.5;
        ++n_damp;
      }

      n_line_search_backtracks += n_damp;
      if(move_mesh_on_trial)
        move_mesh_fn(d_np_base);
      refresh_base_residual_safely(d_mid_base,
                                   false /* reseed_stored_state */,
                                   &jfnk_traction_np_base,
                                   &traction_blended_base);
      jfnk_traction_np_base = latest_traction_np;
      traction_blended_base = latest_traction_blended;
      r_s_base              = residual;
      norm_r                = residual.l2_norm();
      return false;
    };

    unsigned int n_krylov     = 0;
    double       norm_r_trial = norm_r;
    bool         accepted     = try_krylov_and_linesearch(move_mesh_in_probe,
                                              base_eff_linear_rel_tol,
                                              n_krylov,
                                              norm_r_trial);

    // If a FixedPoint-geometry or loose inexact-Newton direction is not a
    // descent direction for the moving-mesh residual (e.g. near peak pulse
    // deflection under strong added mass), upgrade this single step once to
    // include the ALE shape derivative and a tighter Krylov tolerance.
    bool const can_upgrade_step =
      (move_mesh_on_trial and not move_mesh_in_probe) or (base_eff_linear_rel_tol > 1.e-4);
    if(not accepted and can_upgrade_step)
    {
      ++n_geom_probe_upgrades;
      accepted = try_krylov_and_linesearch(move_mesh_on_trial,
                                           std::min(base_eff_linear_rel_tol, 1.e-4),
                                           n_krylov,
                                           norm_r_trial);
    }

    if(not accepted)
    {
      // Piecewise-smooth constitutive laws (e.g., dispersed HGO collagen fiber
      // tension-compression switching at I_i = 1) can exhibit a tiny Clarke
      // subdifferential jump across the active-set surface where strict monotone
      // Armijo backtracking stalls even though the converged Newton displacement
      // increment is already orders of magnitude below the physical tolerance.
      double const sol_scale = std::max(static_cast<double>(solution.l2_norm()),
                                        1.e-5 * std::sqrt(static_cast<double>(solution.size())));
      double const inc_norm  = static_cast<double>(increment.l2_norm());
      if(structure_nonlinear and std::isfinite(inc_norm) and (inc_norm > 0.0) and
         (inc_norm <= parameters.rel_tol * sol_scale) and (norm_r < norm_r_0))
      {
        if(move_mesh_on_trial)
          move_mesh_fn(d_np_base);
        refresh_base_residual_safely(d_mid_base, true /* reseed_stored_state */);
        step_converged_by_increment = true;
        ++newton_iter;
        step_krylov_iters += n_krylov;
        break;
      }
      throw Newton::NewtonExceptionMaxIterationsLinesearch();
    }

    solution.copy_locally_owned_data_from(trial);
    structure->pde_operator->resolve_step_constraints(solution, mid_time);
    norm_r = norm_r_trial;

    ++newton_iter;
    step_krylov_iters += n_krylov;
  }

  if(not step_converged_by_increment and norm_r > parameters.abs_tol and
     norm_r > parameters.rel_tol * norm_r_0)
    throw Newton::NewtonExceptionMaxIterations();

  traction_fluid_n  = traction_n_step;
  traction_fluid_np = latest_traction_np;

  // Solid multigrid V-cycles inside the Schur preconditioner are already
  // recorded in schur_preconditioner->get_detailed_stats().n_structure_vcycles;
  // pass 0 standalone linear iterations here to avoid double-counting outer FGMRES steps.
  structure->time_integrator->commit_monolithic_step(solution, newton_iter, 0u);

  ++n_time_steps;
  n_newton_iterations += newton_iter;
  n_krylov_iterations += step_krylov_iters;

  if(fluid->time_integrator->print_solver_info() and not is_test)
  {
    pcout << std::endl << "Solve monolithic Schur FSI:";
    print_solver_info_nonlinear(pcout, newton_iter, step_krylov_iters, timer_total.wall_time());
  }

  timer_tree->insert({"Monolithic Schur"}, timer_total.wall_time());
}

template<int dim, typename Number>
void
MonolithicSchurSolver<dim, Number>::print_iterations(
  dealii::ConditionalOStream const & pcout_in) const
{
  double const denom      = std::max(1.0, static_cast<double>(n_time_steps));
  auto const   schur_stat = schur_preconditioner->get_iteration_stats();
  double const schur_avg =
    static_cast<double>(schur_stat.second) / std::max(1.0, static_cast<double>(schur_stat.first));

  std::vector<std::string> const names    = {"Monolithic Newton iterations",
                                          "Monolithic FGMRES iterations",
                                          "Inner Schur iterations (per apply)"};
  std::vector<double> const      averages = {static_cast<double>(n_newton_iterations) / denom,
                                        static_cast<double>(n_krylov_iterations) / denom,
                                        schur_avg};

  print_list_of_iterations(pcout_in, names, averages);
}

template class MonolithicSchurSolver<2, float>;
template class MonolithicSchurSolver<2, double>;

template class MonolithicSchurSolver<3, float>;
template class MonolithicSchurSolver<3, double>;

} // namespace FSI
} // namespace ExaDG
