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
#include <iomanip>

// ExaDG
#include <exadg/structure/time_integration/time_int_bdf_consistent_splitting.h>
#include <exadg/time_integration/time_step_calculation.h>
#include <exadg/time_integration/vector_handling.h>
#include <exadg/utilities/print_solver_results.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
TimeIntBDFConsistentSplitting<dim, Number>::TimeIntBDFConsistentSplitting(
  std::shared_ptr<OperatorConsistentSplitting<dim, Number>> splitting_operator_in,
  std::shared_ptr<Operator<dim, Number> const>              postprocessing_operator_in,
  std::shared_ptr<PostProcessor<dim, Number>>               postprocessor_in,
  Parameters const &                                        param_in,
  MPI_Comm const &                                          mpi_comm_in,
  bool const                                                is_test_in)
  : TimeIntBDFBase(param_in.start_time,
                   param_in.end_time,
                   param_in.max_number_of_time_steps,
                   param_in.bdf_order,
                   param_in.bdf_start_with_low_order,
                   false /* adaptive_time_stepping */,
                   param_in.restart_data,
                   mpi_comm_in,
                   is_test_in),
    splitting_operator(splitting_operator_in),
    postprocessing_operator(postprocessing_operator_in),
    postprocessor(postprocessor_in),
    param(param_in),
    refine_steps_time(param_in.n_refine_time),
    displacement(param_in.bdf_order),
    velocity(param_in.bdf_order),
    pressure(param_in.bdf_order),
    iterations_momentum({0, {0, 0}}),
    iterations_pressure({0, 0})
{
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::setup_derived()
{
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::allocate_vectors()
{
  for(unsigned int i = 0; i < order; ++i)
  {
    splitting_operator->initialize_dof_vector_displacement(displacement[i]);
    splitting_operator->initialize_dof_vector_displacement(velocity[i]);
    splitting_operator->initialize_dof_vector_pressure(pressure[i]);
  }

  splitting_operator->initialize_dof_vector_displacement(displacement_np);
  splitting_operator->initialize_dof_vector_displacement(velocity_np);
  splitting_operator->initialize_dof_vector_pressure(pressure_np);

  if(postprocessing_operator != nullptr)
    postprocessing_operator->initialize_dof_vector(postprocessing_displacement);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::initialize_current_solution()
{
  splitting_operator->prescribe_initial_conditions(displacement[0],
                                                   velocity[0],
                                                   pressure[0],
                                                   get_time());
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::initialize_former_multistep_dof_vectors()
{
  for(unsigned int i = 1; i < order; ++i)
  {
    splitting_operator->prescribe_initial_conditions(displacement[i],
                                                     velocity[i],
                                                     pressure[i],
                                                     get_previous_time(i));
  }
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::compute_consistent_initial_pressure_if_needed()
{
  if(not splitting_operator->has_initial_pressure_function())
  {
    VectorType zero_acc;
    splitting_operator->initialize_dof_vector_displacement(zero_acc);
    zero_acc = static_cast<Number>(0.0);

    // All history slots enter the pressure extrapolation p^* in the first
    // step if the scheme starts with full order.
    unsigned int const n_slots = start_with_low_order ? 1 : order;
    for(unsigned int i = 0; i < n_slots; ++i)
    {
      splitting_operator->solve_pressure_step(pressure[i],
                                              displacement[i],
                                              velocity[i],
                                              zero_acc,
                                              get_time_step_size(),
                                              get_previous_time(i),
                                              0.0 /* leray_factor */,
                                              0.0 /* volume_penalty_factor */,
                                              true /* update_preconditioner */);
    }
  }
}

template<int dim, typename Number>
std::pair<double, double>
TimeIntBDFConsistentSplitting<dim, Number>::get_stabilization_factors() const
{
  // Cap the Baumgarte coefficient: c0(dt) = c0 min(1, (dt/dt_*)^2) for the main
  // and the startup factor alike (see
  // Parameters::splitting_volume_penalty_crossover_time_step).
  double scale = 1.0;
  if(param.splitting_volume_penalty_crossover_time_step > 0.0)
  {
    double const r = get_time_step_size() / param.splitting_volume_penalty_crossover_time_step;
    scale          = std::min(1.0, r * r);
  }

  if(get_current_order() < order)
  {
    double const c1 = param.splitting_leray_factor_startup >= 0.0 ?
                        param.splitting_leray_factor_startup :
                        param.splitting_leray_factor;
    double const c0 = param.splitting_volume_penalty_factor_startup >= 0.0 ?
                        param.splitting_volume_penalty_factor_startup :
                        param.splitting_volume_penalty_factor;
    return {c1, scale * c0};
  }
  return {param.splitting_leray_factor, scale * param.splitting_volume_penalty_factor};
}

template<int dim, typename Number>
double
TimeIntBDFConsistentSplitting<dim, Number>::calculate_time_step_size()
{
  return calculate_const_time_step(param.time_step_size, refine_steps_time);
}

template<int dim, typename Number>
double
TimeIntBDFConsistentSplitting<dim, Number>::recalculate_time_step_size() const
{
  return get_time_step_size();
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::do_timestep_solve()
{
  dealii::Timer timer_total;
  timer_total.restart();

  double const dt     = get_time_step_size();
  double const t_np   = get_next_time();
  double const gamma0 = bdf.get_gamma0();
  bool const   upd_prec =
    (this->time_step_number == 1) or
    (param.update_preconditioner and
     ((this->time_step_number - 1) % std::max(1u, param.update_preconditioner_every_time_steps) ==
      0));

  // Extrapolate displacement u^* and pressure p^* to t_{n+1}.
  VectorType u_star, p_star, u_hist_vel, v_hist_acc;
  splitting_operator->initialize_dof_vector_displacement(u_star);
  splitting_operator->initialize_dof_vector_pressure(p_star);
  splitting_operator->initialize_dof_vector_displacement(u_hist_vel);
  splitting_operator->initialize_dof_vector_displacement(v_hist_acc);

  u_star     = static_cast<Number>(0.0);
  p_star     = static_cast<Number>(0.0);
  u_hist_vel = static_cast<Number>(0.0);
  v_hist_acc = static_cast<Number>(0.0);

  for(unsigned int i = 0; i < order; ++i)
  {
    u_star.add(static_cast<Number>(extra.get_beta(i)), displacement[i]);
    p_star.add(static_cast<Number>(extra.get_beta(i)), pressure[i]);
    u_hist_vel.add(static_cast<Number>(-bdf.get_alpha(i) / dt), displacement[i]);
    v_hist_acc.add(static_cast<Number>(-bdf.get_alpha(i) / dt), velocity[i]);
  }

  // Step 1: Momentum and kinematic update.
  dealii::Timer timer_mom;
  timer_mom.restart();
  displacement_np = u_star;

  auto const [n_newton, n_lin_mom] = splitting_operator->solve_momentum_step(
    displacement_np, u_star, p_star, u_hist_vel, v_hist_acc, gamma0, dt, t_np, upd_prec);

  velocity_np.equ(static_cast<Number>(gamma0 / dt), displacement_np);
  velocity_np.add(static_cast<Number>(1.0), u_hist_vel);

  iterations_momentum.first += 1;
  std::get<0>(iterations_momentum.second) += n_newton;
  std::get<1>(iterations_momentum.second) += n_lin_mom;
  double const time_mom = timer_mom.wall_time();
  timer_tree->insert({"Timeloop", "Momentum step"}, time_mom);

  // Step 2: Physical-pressure Poisson equation on updated configuration.
  dealii::Timer timer_ppe;
  timer_ppe.restart();

  VectorType bdf_acc_np;
  splitting_operator->initialize_dof_vector_displacement(bdf_acc_np);
  bdf_acc_np.equ(static_cast<Number>(gamma0 / dt), velocity_np);
  bdf_acc_np.add(static_cast<Number>(1.0), v_hist_acc);

  pressure_np         = p_star;
  auto const [c1, c0] = get_stabilization_factors();
  unsigned int n_lin_ppe =
    splitting_operator->solve_pressure_step(pressure_np,
                                            displacement_np,
                                            velocity_np,
                                            bdf_acc_np,
                                            dt,
                                            t_np,
                                            c1,
                                            c0,
                                            true /* update_preconditioner */);

  // Diagnostic eta_Gamma: change of the Robin pressure load between the
  // pressure used in the momentum step and the PPE result, per pass.
  bool const diag = param.splitting_print_step_diagnostics;
  double     eta_first = 0.0, eta_last = 0.0, area_R = 0.0;
  VectorType p_used(p_star);
  auto const robin_load_change = [&]() {
    VectorType dp(pressure_np);
    dp.add(static_cast<Number>(-1.0), p_used);
    auto const [nrm, area] = splitting_operator->compute_robin_pressure_load_change(displacement_np, dp);
    area_R                 = area;
    return area > 0.0 ? nrm / std::sqrt(area) : 0.0;
  };
  if(diag)
    eta_first = eta_last = robin_load_change();

  // Optional fixed-point coupling of both substeps: re-solve the momentum
  // step with the latest pressure in place of p^*, then the PPE again. The
  // BDF histories (and u^*) stay fixed; the history advances once per step.
  unsigned int n_newton_total  = n_newton;
  unsigned int n_lin_mom_total = n_lin_mom;
  for(unsigned int m = 1; m < param.splitting_subiterations; ++m)
  {
    VectorType p_iter(pressure_np);
    if(diag)
      p_used = pressure_np;
    auto const [n_newton_m, n_lin_mom_m] = splitting_operator->solve_momentum_step(
      displacement_np, u_star, p_iter, u_hist_vel, v_hist_acc, gamma0, dt, t_np, false);
    n_newton_total += n_newton_m;
    n_lin_mom_total += n_lin_mom_m;

    velocity_np.equ(static_cast<Number>(gamma0 / dt), displacement_np);
    velocity_np.add(static_cast<Number>(1.0), u_hist_vel);
    bdf_acc_np.equ(static_cast<Number>(gamma0 / dt), velocity_np);
    bdf_acc_np.add(static_cast<Number>(1.0), v_hist_acc);

    n_lin_ppe += splitting_operator->solve_pressure_step(pressure_np,
                                                         displacement_np,
                                                         velocity_np,
                                                         bdf_acc_np,
                                                         dt,
                                                         t_np,
                                                         c1,
                                                         c0,
                                                         false /* update_preconditioner */);
    if(diag)
      eta_last = robin_load_change();
  }
  std::get<0>(iterations_momentum.second) += n_newton_total - n_newton;
  std::get<1>(iterations_momentum.second) += n_lin_mom_total - n_lin_mom;

  iterations_pressure.first += 1;
  iterations_pressure.second += n_lin_ppe;
  double const time_ppe = timer_ppe.wall_time();
  timer_tree->insert({"Timeloop", "Pressure step"}, time_ppe);

  if(param.splitting_print_step_diagnostics)
  {
    double l2_Jm1 = 0.0, linf_Jm1 = 0.0;
    splitting_operator->compute_volume_error_norms(displacement_np, l2_Jm1, linf_Jm1);
    double const div_v =
      splitting_operator->compute_velocity_divergence_l2_norm(displacement_np, velocity_np);
    // Baumgarte load seen by the PPE: c0/dt^2 times the lumped-L2 projection
    // of J - 1 onto the pressure space.
    double const Jm1_proj = splitting_operator->compute_projected_volume_defect(displacement_np);
    double const wall_max = dealii::Utilities::MPI::max(timer_total.wall_time(), this->mpi_comm);
    this->pcout << "[SPLIT_STEP] step=" << this->time_step_number << std::scientific
                << std::setprecision(6) << " t=" << t_np << " dt=" << dt
                << " order=" << this->get_current_order() << " c1=" << c1 << " c0=" << c0
                << " subit=" << param.splitting_subiterations << " newton=" << n_newton_total
                << " lin_mom=" << n_lin_mom_total << " ppe=" << n_lin_ppe
                << " update_prec=" << (upd_prec ? 1 : 0) << " wall_mom_s=" << time_mom
                << " wall_ppe_s=" << time_ppe << " wall_step_max_s=" << wall_max
                << " Jm1_l2=" << l2_Jm1 << " Jm1_linf=" << linf_Jm1 << " div_v_l2=" << div_v
                << " Jm1_proj=" << Jm1_proj << " baumgarte_load=" << c0 / (dt * dt) * Jm1_proj
                << " etaR_first=" << eta_first << " etaR_last=" << eta_last
                << " area_R=" << area_R << std::endl;
  }

  if(print_solver_info() and not(this->is_test))
  {
    this->pcout << std::endl << "Solve momentum step:" << std::endl;
    print_solver_info_nonlinear(this->pcout, n_newton_total, n_lin_mom_total, time_mom);
    this->pcout << std::endl << "Solve pressure Poisson step:" << std::endl;
    print_solver_info_linear(this->pcout, n_lin_ppe, time_ppe);
  }
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::prepare_vectors_for_next_timestep()
{
  swap_back_one_step(displacement);
  displacement[0].swap(displacement_np);

  swap_back_one_step(velocity);
  velocity[0].swap(velocity_np);

  swap_back_one_step(pressure);
  pressure[0].swap(pressure_np);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::postprocessing() const
{
  if(postprocessor == nullptr)
    return;

  dealii::Timer timer;
  timer.restart();

  if(postprocessing_operator != nullptr)
  {
    postprocessing_displacement.copy_locally_owned_data_from(displacement[0]);
    postprocessor->do_postprocessing(postprocessing_displacement,
                                     false /* errors_only */,
                                     this->get_time(),
                                     this->get_total_time_step_number());
  }
  else
  {
    postprocessor->do_postprocessing(displacement[0],
                                     false /* errors_only */,
                                     this->get_time(),
                                     this->get_total_time_step_number());
  }

  timer_tree->insert({"Timeloop", "Postprocessing"}, timer.wall_time());
}

template<int dim, typename Number>
bool
TimeIntBDFConsistentSplitting<dim, Number>::print_solver_info() const
{
  return param.solver_info_data.write(this->global_timer.wall_time(),
                                      this->time,
                                      this->time_step_number);
}

template<int dim, typename Number>
std::array<double, 3>
TimeIntBDFConsistentSplitting<dim, Number>::get_average_iterations() const
{
  std::array<double, 3> averages = {{0.0, 0.0, 0.0}};
  if(iterations_momentum.first > 0)
  {
    averages[0] =
      static_cast<double>(std::get<0>(iterations_momentum.second)) / iterations_momentum.first;
    averages[1] =
      static_cast<double>(std::get<1>(iterations_momentum.second)) / iterations_momentum.first;
  }
  if(iterations_pressure.first > 0)
    averages[2] = static_cast<double>(iterations_pressure.second) / iterations_pressure.first;
  return averages;
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::print_iterations() const
{
  std::vector<std::string> const names    = {"Momentum (nonlinear)",
                                          "Momentum (accumulated linear)",
                                          "Pressure Poisson (linear)"};
  std::array<double, 3> const    averages = get_average_iterations();
  print_list_of_iterations(this->pcout,
                           names,
                           std::vector<double>(averages.begin(), averages.end()));
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_displacement() const
{
  return displacement[0];
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_velocity() const
{
  return velocity[0];
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_pressure() const
{
  return pressure[0];
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_displacement_np() const
{
  return displacement_np;
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_pressure_np() const
{
  return pressure_np;
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::get_vectors(std::vector<VectorType *> & vectors_u,
                                                        std::vector<VectorType *> & vectors_p)
{
  vectors_u.clear();
  vectors_p.clear();

  for(unsigned int i = 0; i < order; ++i)
  {
    vectors_u.push_back(&displacement[i]);
    vectors_u.push_back(&velocity[i]);
    vectors_p.push_back(&pressure[i]);
  }
  vectors_u.push_back(&displacement_np);
  vectors_u.push_back(&velocity_np);
  vectors_p.push_back(&pressure_np);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::prepare_coarsening_and_refinement()
{
  std::vector<VectorType *> vectors_u, vectors_p;
  get_vectors(vectors_u, vectors_p);
  splitting_operator->prepare_coarsening_and_refinement(vectors_u, vectors_p);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::interpolate_after_coarsening_and_refinement()
{
  std::vector<VectorType *> vectors_u, vectors_p;
  get_vectors(vectors_u, vectors_p);
  splitting_operator->interpolate_after_coarsening_and_refinement(vectors_u, vectors_p);

  if(postprocessing_operator != nullptr)
    postprocessing_operator->initialize_dof_vector(postprocessing_displacement);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::read_restart_vectors()
{
  std::vector<VectorType *> vectors_u, vectors_p;
  get_vectors(vectors_u, vectors_p);
  splitting_operator->deserialize_vectors(vectors_u, vectors_p);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::write_restart_vectors() const
{
  std::vector<VectorType const *> vectors_u, vectors_p;
  for(unsigned int i = 0; i < order; ++i)
  {
    vectors_u.push_back(&displacement[i]);
    vectors_u.push_back(&velocity[i]);
    vectors_p.push_back(&pressure[i]);
  }
  vectors_u.push_back(&displacement_np);
  vectors_u.push_back(&velocity_np);
  vectors_p.push_back(&pressure_np);
  splitting_operator->serialize_vectors(vectors_u, vectors_p);
}

template class TimeIntBDFConsistentSplitting<2, float>;
template class TimeIntBDFConsistentSplitting<2, double>;
template class TimeIntBDFConsistentSplitting<3, float>;
template class TimeIntBDFConsistentSplitting<3, double>;

} // namespace Structure
} // namespace ExaDG
