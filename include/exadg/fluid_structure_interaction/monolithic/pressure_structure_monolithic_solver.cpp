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

// deal.II
#include <deal.II/base/timer.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>

// ExaDG
#include <exadg/fluid_structure_interaction/monolithic/pressure_structure_monolithic_solver.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/newton_solver.h>
#include <exadg/utilities/print_solver_results.h>

namespace ExaDG
{
namespace FSI
{
namespace
{
template<typename BlockVectorType>
struct ComposedBlockOperator
{
  std::function<void(BlockVectorType &, BlockVectorType const &)> apply_fn;

  void
  vmult(BlockVectorType & dst, BlockVectorType const & src) const
  {
    apply_fn(dst, src);
  }
};
} // namespace

template<int dim, typename Number>
PressureStructureMonolithicSolver<dim, Number>::PressureStructureMonolithicSolver(
  Parameters const & parameters_in,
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
PressureStructureMonolithicSolver<dim, Number>::setup(
  std::shared_ptr<SolverFluid<dim, Number>>          fluid_in,
  std::shared_ptr<SolverStructure<dim, Number>>      structure_in,
  std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid_in,
  std::shared_ptr<InterfaceCoupling<1, dim, Number>> fluid_to_structure_in)
{
  AssertThrow((std::is_same_v<Number, double>),
              dealii::ExcMessage(
                "PressureStructureMonolithicSolver requires double precision (Number = double)."));

  fluid              = fluid_in;
  structure          = structure_in;
  structure_to_fluid = structure_to_fluid_in;
  fluid_to_structure = fluid_to_structure_in;

  // ForceClearance / FSI: Clear cached force vectors on solver re-setup
  force_fluid_velocity.clear();
  force_fluid_pressure.clear();
  last_initial_wall_residual = VectorType();

  // In UpdateMethod::ImplicitPressureStructure, the fluid velocity is frozen
  // during the pressure-structure solve, so viscous impedance does not enter.
  schur_preconditioner =
    std::make_shared<FSISchurPreconditioner<dim, Number>>(parameters,
                                                          mpi_comm,
                                                          false /* include_viscous */);
  schur_preconditioner->setup(fluid, structure, structure_to_fluid);
}

template<int dim, typename Number>
double
PressureStructureMonolithicSolver<dim, Number>::compute_pressure_scaling_factor() const
{
  double const alpha_f = structure->time_integrator->get_alpha_f();
  double const beta    = structure->time_integrator->get_beta();
  double const gamma   = structure->time_integrator->get_gamma();
  double const dt      = fluid->time_integrator->get_time_step_size();
  double const gamma0  = fluid->time_integrator->get_bdf_gamma0();
  double const rho_f   = fluid->pde_operator->get_parameters().density;

  double const c_sp = (1.0 - alpha_f) * rho_f;
  double const c_ps = (gamma0 * gamma) / ((1.0 - alpha_f) * beta * dt * dt);

  return std::sqrt(std::max(c_sp, 1.e-30) / std::max(c_ps, 1.e-30));
}

template<int dim, typename Number>
void
PressureStructureMonolithicSolver<dim, Number>::solve(
  std::function<void(VectorType const &)> const & move_mesh_fn,
  VectorType &                                    traction_fluid_n,
  VectorType &                                    traction_fluid_np,
  bool const                                      is_repetition)
{
  dealii::Timer timer_total;
  timer_total.restart();

  // Preserve the converged fluid traction from t_n for generalized-alpha
  // mid-step blending (1 - alpha_f) * traction_{n+1} + alpha_f * traction_n;
  // commit into `traction_fluid_n` only upon convergence for exception safety.
  VectorType const traction_n_step(is_repetition ? traction_fluid_n : traction_fluid_np);

  VectorType d_np_init, v_np_init;
  structure->pde_operator->initialize_dof_vector(d_np_init);
  structure->pde_operator->initialize_dof_vector(v_np_init);

  if(is_repetition)
  {
    d_np_init = structure->time_integrator->get_displacement_np();
  }
  else if(parameters.initial_guess_coupling_scheme ==
          InitialGuessCouplingScheme::SolutionExtrapolatedToEndOfTimeStep)
  {
    structure->time_integrator->extrapolate_displacement_to_np(
      d_np_init, parameters.displacement_extrapolation_order);
    structure->time_integrator->extrapolate_velocity_to_np(v_np_init);
  }
  else if(parameters.initial_guess_coupling_scheme ==
          InitialGuessCouplingScheme::ConvergedSolutionOfPreviousTimeStep)
  {
    d_np_init = structure->time_integrator->get_displacement_n();
    v_np_init = structure->time_integrator->get_velocity_n();
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Unsupported InitialGuessCouplingScheme."));
  }

  // 1. Explicit geometry update and initial fluid predictor pass.
  if(not is_repetition)
  {
    move_mesh_fn(d_np_init);

    structure_to_fluid->update_data(v_np_init);
    fluid->time_integrator->advance_one_timestep_partitioned_solve(
      true /* first_coupling_iteration */, true /* update_velocity */, true /* update_pressure */);
  }

  if(parameters.traction_transfer == TractionTransfer::Residual)
  {
    fluid->pde_operator->compute_interface_force(force_fluid_velocity,
                                                 fluid->time_integrator->get_velocity_np(),
                                                 fluid->time_integrator->get_pressure_np(),
                                                 true /* velocity_part */,
                                                 false /* pressure_part */,
                                                 parameters.interface_force_continuity_penalty);
  }

  // 2. Assemble constant time-integrator terms of the structure step.
  VectorType structure_const_vector;
  structure->time_integrator->compute_step_const_vector(structure_const_vector);

  double const alpha_f     = structure->time_integrator->get_alpha_f();
  double const scaling_acc = structure->time_integrator->get_step_scaling_factor_acceleration();
  double const scaling_vel = structure->time_integrator->get_step_scaling_factor_velocity();
  double const mid_time    = structure->time_integrator->get_step_mid_time();
  double const s_phi       = compute_pressure_scaling_factor();
  double const inv_s_phi   = 1.0 / s_phi;

  // 3. Initialize 2-block solution (\hat{phi}, d_mid).
  BlockVectorType solution(2);
  fluid->time_integrator->get_monolithic_ppe_initial_guess(solution.block(0));
  solution.block(0) *= static_cast<Number>(s_phi);
  structure->time_integrator->compute_mid_displacement_from_np(solution.block(1), d_np_init);
  structure->pde_operator->resolve_step_constraints(solution.block(1), mid_time);
  solution.collect_sizes();

  BlockVectorType residual(2), increment(2), trial(2);
  for(unsigned int b = 0; b < 2; ++b)
  {
    residual.block(b).reinit(solution.block(b));
    increment.block(b).reinit(solution.block(b));
    trial.block(b).reinit(solution.block(b));
  }
  residual.collect_sizes();
  increment.collect_sizes();
  trial.collect_sizes();

  VectorType latest_traction_np;
  VectorType latest_stress_blended;
  VectorType zero_fluid_velocity;
  fluid->pde_operator->initialize_vector_velocity(zero_fluid_velocity);

  unsigned int const quad_index_u = fluid->pde_operator->get_quad_index_velocity_standard();

  bool const update_velocity_in_residual =
    fluid->pde_operator->get_reduced_order_port_operators().has_implicit_coupling() and
    not fluid->time_integrator->monolithic_ppe_port_model_is_exact();

  auto const evaluate_residual = [&](BlockVectorType & res, BlockVectorType const & state) {
    VectorType phi_unscaled(state.block(0));
    phi_unscaled *= static_cast<Number>(inv_s_phi);

    VectorType d_mid_eval(state.block(1));
    structure->pde_operator->resolve_step_constraints(d_mid_eval, mid_time);

    VectorType v_np_eval;
    structure->time_integrator->compute_velocity_np_from_mid_displacement(v_np_eval, d_mid_eval);
    structure_to_fluid->update_data(v_np_eval);

    VectorType ppe_rhs;
    fluid->time_integrator->evaluate_monolithic_pressure_poisson_rhs(ppe_rhs);
    fluid->time_integrator->apply_monolithic_pressure_poisson_operator(res.block(0), phi_unscaled);
    res.block(0) -= ppe_rhs;
    res.block(0) *= static_cast<Number>(s_phi);

    fluid->time_integrator->set_monolithic_pressure_from_ppe_unknown(phi_unscaled);

    // If the port pressures of the PPE port model differ from those of the
    // velocity update, the velocity update reconciles the pressure with the
    // port pressures of the updated velocity. Update the velocity here, such
    // that the structure is loaded with the reconciled pressure and with the
    // viscous traction of the updated velocity. Otherwise, the pressure the
    // structure is coupled to differs by O(dt) from the final pressure.
    if(update_velocity_in_residual)
    {
      fluid->time_integrator->advance_one_timestep_partitioned_solve(
        false /* first_coupling_iteration */,
        true /* update_velocity */,
        false /* update_pressure */);
      if(parameters.traction_transfer == TractionTransfer::Residual)
        fluid->pde_operator->compute_interface_force(force_fluid_velocity,
                                                     fluid->time_integrator->get_velocity_np(),
                                                     fluid->time_integrator->get_pressure_np(),
                                                     true /* velocity_part */,
                                                     false /* pressure_part */,
                                                     parameters.interface_force_continuity_penalty);
    }

    if(parameters.traction_transfer == TractionTransfer::Residual)
    {
      fluid->pde_operator->compute_interface_force(force_fluid_pressure,
                                                   fluid->time_integrator->get_velocity_np(),
                                                   fluid->time_integrator->get_pressure_np(),
                                                   false /* velocity_part */,
                                                   true /* pressure_part */,
                                                   parameters.interface_force_continuity_penalty);

      std::vector<dealii::Tensor<1, dim, double>> force_points = force_fluid_velocity;
      for(unsigned int i = 0; i < force_points.size(); ++i)
        force_points[i] += force_fluid_pressure[i];

      structure->pde_operator->initialize_dof_vector(latest_traction_np);
      structure_to_fluid->integrate_transposed(latest_traction_np,
                                               quad_index_u,
                                               force_points,
                                               structure->pde_operator->get_affine_constraints());

      VectorType force_blended(latest_traction_np);
      force_blended.sadd(1.0 - alpha_f, alpha_f, traction_n_step);
      structure->pde_operator->set_fsi_interface_force(force_blended);
    }
    else
    {
      fluid->pde_operator->initialize_vector_velocity(latest_traction_np);
      fluid->pde_operator->interpolate_stress_bc(latest_traction_np,
                                                 fluid->time_integrator->get_velocity_np(),
                                                 fluid->time_integrator->get_pressure_np());
      latest_traction_np *= -1.0;

      latest_stress_blended = latest_traction_np;
      latest_stress_blended.sadd(1.0 - alpha_f, alpha_f, traction_n_step);
      fluid_to_structure->update_data(latest_stress_blended);
    }

    structure->pde_operator->evaluate_step_residual(
      res.block(1), d_mid_eval, structure_const_vector, scaling_acc, scaling_vel, mid_time);
  };

  evaluate_residual(residual, solution);
  last_initial_wall_residual = residual.block(1);
  double norm_r              = residual.l2_norm();
  if(not is_repetition)
    initial_residual_norm = norm_r;
  double const norm_r_0 = std::max(norm_r, initial_residual_norm);

  unsigned int newton_iter                 = 0;
  unsigned int step_krylov_iters           = 0;
  bool         step_converged_by_increment = false;

  bool const         structure_nonlinear = structure->pde_operator->is_nonlinear();
  unsigned int const time_step_number    = n_time_steps + (is_repetition ? 0 : 1);

  while(norm_r > parameters.abs_tol and norm_r > parameters.rel_tol * norm_r_0 and
        newton_iter < parameters.monolithic_max_newton_iter)
  {
    // Sync base state at the current linearization point `solution`.
    VectorType d_mid_base(solution.block(1));
    structure->pde_operator->resolve_step_constraints(d_mid_base, mid_time);

    VectorType v_np_base;
    structure->time_integrator->compute_velocity_np_from_mid_displacement(v_np_base, d_mid_base);
    structure_to_fluid->update_data(v_np_base);

    VectorType ppe_rhs_base;
    fluid->time_integrator->evaluate_monolithic_pressure_poisson_rhs(ppe_rhs_base);

    VectorType const r_d_base(residual.block(1));
    VectorType const stress_blended_base(latest_stress_blended);

    bool const update_struct_prec =
      (newton_iter == 0 and structure->time_integrator->should_update_preconditioner()) or
      (newton_iter > 0 and structure_nonlinear);

    dealii::Timer timer_prec;
    structure->pde_operator->linearize_for_step(
      d_mid_base, scaling_acc, scaling_vel, mid_time, update_struct_prec);
    schur_preconditioner->update_for_step(time_step_number,
                                          newton_iter == 0 /* mesh_moved */,
                                          (newton_iter == 0) or structure_nonlinear);
    timer_tree->insert({"Monolithic IPS", "Preconditioner update"}, timer_prec.wall_time());

    double const dv_dd_mid =
      structure->time_integrator->get_velocity_derivative_wrt_mid_displacement();

    auto const apply_pressure_to_structure = [&](VectorType & dst_1, VectorType const & delta_p) {
      if(parameters.traction_transfer == TractionTransfer::Residual)
      {
        std::vector<dealii::Tensor<1, dim, double>> delta_force_p;
        fluid->pde_operator->compute_interface_force(delta_force_p,
                                                     zero_fluid_velocity,
                                                     delta_p,
                                                     false /* velocity_part */,
                                                     true /* pressure_part */,
                                                     parameters.interface_force_continuity_penalty);
        structure->pde_operator->initialize_dof_vector(dst_1);
        structure_to_fluid->integrate_transposed(dst_1,
                                                 quad_index_u,
                                                 delta_force_p,
                                                 structure->pde_operator->get_affine_constraints());
        dst_1 *= static_cast<Number>(-(1.0 - alpha_f));
      }
      else
      {
        VectorType delta_stress;
        fluid->pde_operator->initialize_vector_velocity(delta_stress);
        fluid->pde_operator->interpolate_stress_bc(delta_stress, zero_fluid_velocity, delta_p);
        delta_stress *= static_cast<Number>(-(1.0 - alpha_f));

        VectorType stress_pert(stress_blended_base);
        stress_pert += delta_stress;
        fluid_to_structure->update_data(stress_pert);

        dst_1.reinit(d_mid_base);
        structure->pde_operator->evaluate_step_residual(
          dst_1, d_mid_base, structure_const_vector, scaling_acc, scaling_vel, mid_time);
        dst_1 -= r_d_base;
        fluid_to_structure->update_data(stress_blended_base);
      }
    };

    auto const evaluate_A01_and_rotational = [&](VectorType &       dst_0,
                                                 VectorType const & src_1,
                                                 VectorType &       delta_p_rot,
                                                 bool &             has_rot_p) {
      VectorType delta_v;
      structure->pde_operator->initialize_dof_vector(delta_v);
      delta_v.copy_locally_owned_data_from(src_1);
      structure->pde_operator->get_affine_constraints().distribute(delta_v);
      delta_v *= static_cast<Number>(dv_dd_mid);

      VectorType v_pert(v_np_base);
      v_pert += delta_v;
      structure_to_fluid->update_data(v_pert);

      VectorType delta_b_p;
      fluid->time_integrator->evaluate_monolithic_pressure_poisson_rhs_delta(delta_b_p,
                                                                             delta_p_rot,
                                                                             has_rot_p);

      structure_to_fluid->update_data(v_np_base);

      dst_0.reinit(solution.block(0), true /* omit_zeroing_entries */);
      dst_0.equ(static_cast<Number>(-s_phi), delta_b_p);
    };

    auto const apply_P00 = [&](VectorType & dst_0, VectorType const & src_0) {
      fluid->time_integrator->apply_monolithic_pressure_poisson_preconditioner(
        dst_0, src_0, parameters.include_outlet_impedance_in_block_p00);
      ++n_block_p00_vcycles;
    };

    auto const apply_A01 = [&](VectorType & dst_0, VectorType const & src_1) {
      VectorType delta_p_rot_unused;
      bool       has_rot_p_unused = false;
      evaluate_A01_and_rotational(dst_0, src_1, delta_p_rot_unused, has_rot_p_unused);
    };

    auto const apply_A10 = [&](VectorType & dst_1, VectorType const & src_0) {
      VectorType delta_p(src_0);
      delta_p *= static_cast<Number>(inv_s_phi);
      apply_pressure_to_structure(dst_1, delta_p);
    };

    ComposedBlockOperator<BlockVectorType> jacobian_op{
      [&](BlockVectorType & dst, BlockVectorType const & src) {
        // Row 0: L_p * src_0 + \hat{A}_{01} * src_1
        VectorType tmp_0, delta_p_rot;
        bool       has_rot_p = false;
        fluid->time_integrator->apply_monolithic_pressure_poisson_operator(dst.block(0),
                                                                           src.block(0));
        evaluate_A01_and_rotational(tmp_0, src.block(1), delta_p_rot, has_rot_p);
        dst.block(0) += tmp_0;

        // Row 1: \hat{A}_{10} * src_0 + A_{ss} * src_1 (+ rotational pressure term)
        structure->pde_operator->apply_step_tangent(dst.block(1), src.block(1));

        VectorType tmp_1;
        apply_A10(tmp_1, src.block(0));
        dst.block(1) += tmp_1;

        if(has_rot_p)
        {
          VectorType tmp_rot;
          apply_pressure_to_structure(tmp_rot, delta_p_rot);
          dst.block(1) += tmp_rot;
        }
      }};

    FSIBlockPreconditioner<Number> block_preconditioner(
      parameters.block_preconditioner_type, apply_P00, apply_A01, apply_A10, *schur_preconditioner);

    double eff_linear_rel_tol = parameters.monolithic_linear_rel_tol;
    if(not structure_nonlinear)
    {
      eff_linear_rel_tol = std::min(eff_linear_rel_tol, 0.5 * parameters.rel_tol);
    }
    else
    {
      double const remaining_ratio = (parameters.rel_tol * norm_r_0) / std::max(norm_r, 1.e-30);
      eff_linear_rel_tol = std::min(0.2, std::max(eff_linear_rel_tol, 0.2 * remaining_ratio));
    }

    BlockVectorType neg_residual(residual);
    neg_residual *= -1.0;
    increment = 0.0;

    dealii::Timer            timer_krylov;
    dealii::ReductionControl solver_control(parameters.monolithic_max_krylov_iter,
                                            0.5 * parameters.abs_tol,
                                            eff_linear_rel_tol);
    typename dealii::SolverFGMRES<BlockVectorType>::AdditionalData fgmres_data;
    fgmres_data.max_basis_size = parameters.monolithic_krylov_restart;
    dealii::SolverFGMRES<BlockVectorType> fgmres(solver_control, fgmres_data);

    try
    {
      fgmres.solve(jacobian_op, increment, neg_residual, block_preconditioner);
    }
    catch(dealii::SolverControl::NoConvergence const &)
    {
      if(not std::isfinite(solver_control.last_value()) or
         solver_control.last_value() >= solver_control.initial_value())
      {
        throw;
      }
    }
    unsigned int const n_krylov = solver_control.last_step();
    timer_tree->insert({"Monolithic IPS", "FGMRES solve"}, timer_krylov.wall_time());

    // Backtracking line search with deformation admissibility guard.
    double             omega         = 1.0;
    double             norm_r_trial  = norm_r;
    unsigned int       n_damp        = 0;
    unsigned int const max_damp      = 10;
    double const       armijo_factor = 1.e-4;
    bool               accepted      = false;

    while(n_damp < max_damp)
    {
      trial.copy_locally_owned_data_from(solution);
      trial.add(static_cast<Number>(omega), increment);

      if(structure->pde_operator->is_valid_deformation(trial.block(1)))
      {
        evaluate_residual(residual, trial);
        norm_r_trial = residual.l2_norm();

        if(std::isfinite(norm_r_trial) and
           (norm_r_trial <= parameters.abs_tol or norm_r_trial <= parameters.rel_tol * norm_r_0 or
            norm_r_trial < (1.0 - armijo_factor * omega) * norm_r))
        {
          accepted = true;
          break;
        }
      }

      omega *= 0.5;
      ++n_damp;
    }

    if(not accepted)
    {
      double const sol_scale =
        std::max(static_cast<double>(solution.block(1).l2_norm()),
                 1.e-5 * std::sqrt(static_cast<double>(solution.block(1).size())));
      double const inc_d_norm = static_cast<double>(increment.block(1).l2_norm());
      if(structure_nonlinear and std::isfinite(inc_d_norm) and (inc_d_norm > 0.0) and
         (inc_d_norm <= parameters.rel_tol * sol_scale) and (norm_r < norm_r_0))
      {
        evaluate_residual(residual, solution);
        step_converged_by_increment = true;
        n_line_search_backtracks += n_damp;
        ++newton_iter;
        step_krylov_iters += n_krylov;
        break;
      }
      throw Newton::NewtonExceptionMaxIterationsLinesearch();
    }

    n_line_search_backtracks += n_damp;
    solution.copy_locally_owned_data_from(trial);
    structure->pde_operator->resolve_step_constraints(solution.block(1), mid_time);
    norm_r = norm_r_trial;

    ++newton_iter;
    step_krylov_iters += n_krylov;
  }

  if(not step_converged_by_increment and norm_r > parameters.abs_tol and
     norm_r > parameters.rel_tol * norm_r_0)
    throw Newton::NewtonExceptionMaxIterations();

  traction_fluid_n  = traction_n_step;
  traction_fluid_np = latest_traction_np;

  VectorType phi_final(solution.block(0));
  phi_final *= static_cast<Number>(inv_s_phi);

  // All pressure and structure multigrid V-cycles executed inside the 2x2
  // block solver are recorded in n_block_p00_vcycles and schur_preconditioner;
  // pass 0 standalone linear iterations here to prevent double-counting outer FGMRES steps.
  fluid->time_integrator->commit_monolithic_pressure_structure_step(phi_final, 0u);
  structure->time_integrator->commit_monolithic_step(solution.block(1), newton_iter, 0u);

  if(not is_repetition)
    ++n_time_steps;
  n_newton_iterations += newton_iter;
  n_krylov_iterations += step_krylov_iters;

  if(fluid->time_integrator->print_solver_info() and not is_test)
  {
    pcout << std::endl << "Solve monolithic pressure-structure FSI:";
    print_solver_info_nonlinear(pcout, newton_iter, step_krylov_iters, timer_total.wall_time());
  }

  timer_tree->insert({"Monolithic IPS"}, timer_total.wall_time());
}

template<int dim, typename Number>
void
PressureStructureMonolithicSolver<dim, Number>::print_iterations(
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

template class PressureStructureMonolithicSolver<2, float>;
template class PressureStructureMonolithicSolver<2, double>;

template class PressureStructureMonolithicSolver<3, float>;
template class PressureStructureMonolithicSolver<3, double>;

} // namespace FSI
} // namespace ExaDG
