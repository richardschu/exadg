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

// ExaDG
#include <exadg/incompressible_navier_stokes/user_interface/windkessel_model.h>

namespace ExaDG
{
namespace IncNS
{
WindkesselBoundary::WindkesselBoundary(WindkesselParameters const & param_in)
  : param(param_in),
    pc_np1(param.p0),
    pp_np1(0.0),
    pp_n(param.p0),
    Q_np1(0.0),
    Q_n(0.0),
    Q_ref_n(0.0),
    Q_nm1(0.0),
    t_n(0.0),
    dt_n(0.0),
    t_nm1(0.0),
    dt_nm1(0.0),
    n_flow_rate_updates(0)
{
  // Negative Rd and C signal relative resistance/compliance computation from
  // reference outlet at initialization.
  param.Rd = param.Rd < 0.0 ? param.Rd_ref * param.ratio : param.Rd;
  param.C  = param.C < 0.0 ? param.C_ref / param.ratio : param.C;

  AssertThrow(param.density > 0.0, dealii::ExcMessage("Windkessel density must be positive."));

  committed_kinematic_pressure = param.p0 / param.density;
  gp_pred_kinematic            = committed_kinematic_pressure;
  gp_trial_kinematic           = committed_kinematic_pressure;
}

void
WindkesselBoundary::update_windkessel_parameters(double const & inlet_reference_radius,
                                                 double const & inlet_radius)
{
  if(inlet_reference_radius < 0.0)
  {
    double const scl_resistance =
      dealii::Utilities::fixed_power<3>(std::abs(inlet_reference_radius) / inlet_radius);
    double const scl_capacitance =
      dealii::Utilities::fixed_power<3>(inlet_radius / std::abs(inlet_reference_radius));

    param.Rd *= scl_resistance;
    param.Rp *= scl_resistance;
    param.L *= scl_resistance;
    param.C *= scl_capacitance;
    param.Rd_ref *= scl_resistance;
  }
}

dealii::types::boundary_id
WindkesselBoundary::get_boundary_id() const
{
  return param.id;
}

dealii::types::boundary_id
WindkesselBoundary::get_reference_id() const
{
  return param.id_ref;
}

WindkesselParameters
WindkesselBoundary::get_parameters() const
{
  return param;
}

void
WindkesselBoundary::set_flow_rates(double const Q_n_in, double const Q_ref_n_in)
{
  n_flow_rate_updates += 1;

  Q_nm1   = Q_n;
  Q_n     = Q_n_in;
  Q_ref_n = Q_ref_n_in;
}

void
WindkesselBoundary::set_reported_flow_rates(double const Q_n_in,
                                            double const Q_ref_n_in,
                                            double const time_in)
{
  Q_n     = Q_n_in;
  Q_ref_n = Q_ref_n_in;
  if(n_flow_rate_updates == 0)
  {
    t_n                          = time_in;
    committed_kinematic_pressure = (pp_n + param.Rp * Q_n) / param.density;
  }
}

void
WindkesselBoundary::update_current_time(double const t_n_in)
{
  t_nm1  = t_n;
  dt_nm1 = dt_n;

  t_n  = t_n_in;
  dt_n = t_n - t_nm1;
}

double
WindkesselBoundary::get_distal_pressure(double const time) const
{
  double t_scl = 1.0;
  if(param.t_ramp > 0.0 and time < param.t_ramp)
  {
    double const t_clamped = std::max(0.0, time);
    t_scl *= 0.5 * (1.0 - std::cos(t_clamped * dealii::numbers::PI / param.t_ramp));
  }

  return t_scl * param.pd;
}

double
WindkesselBoundary::get_distal_conductance() const
{
  if(param.Rd > 0.0 and std::isfinite(param.Rd))
    return 1.0 / param.Rd;
  return 0.0;
}

double
WindkesselBoundary::integrate_trapezoidal(double const pp_start,
                                          double const Q_start,
                                          double const Q_end,
                                          double const t_start,
                                          double const t_end) const
{
  // Exact legacy formula from exadg-bio: C dpp/dt = Q - (pp - pd) / Rd
  double const dt  = t_end - t_start;
  double const RdC = param.Rd * param.C;
  double const rhs = (RdC - 0.5 * dt) * pp_start +
                     dt * (param.Rd * 0.5 * (Q_start + Q_end) +
                           0.5 * (get_distal_pressure(t_start) + get_distal_pressure(t_end)));
  return rhs / (RdC + 0.5 * dt);
}

void
WindkesselBoundary::integrate_windkessel()
{
  if(dt_n > 1e-20)
  {
    pp_n = integrate_trapezoidal(pp_n, Q_nm1, Q_n, t_nm1, t_n);

    Q_np1 = n_flow_rate_updates > 1 ? 2.0 * Q_n - Q_nm1 : Q_n;

    pp_np1 = integrate_trapezoidal(pp_n, Q_n, Q_np1, t_n, t_n + dt_n);
    pc_np1 = pp_np1 + param.Rp * Q_np1;
  }
}

void
WindkesselBoundary::ensure_history_initialized(unsigned int const required_size)
{
  unsigned int const n_hist = std::max(1u, required_size);
  if(not multistep_initialized)
  {
    pc_tilde_history.assign(n_hist, pp_n - param.pe);
    Q_history.assign(n_hist, Q_n);
    if(n_flow_rate_updates > 1 and n_hist >= 2)
      Q_history[1] = Q_nm1;
    committed_kinematic_pressure = (pp_n + param.Rp * Q_n) / param.density;
    multistep_initialized        = true;
  }
  else if(pc_tilde_history.size() < n_hist)
  {
    double const pc_back = pc_tilde_history.empty() ? (pp_n - param.pe) : pc_tilde_history.back();
    double const q_back  = Q_history.empty() ? Q_n : Q_history.back();
    pc_tilde_history.resize(n_hist, pc_back);
    Q_history.resize(n_hist, q_back);
  }
}

void
WindkesselBoundary::initialize_multistep_history(double const       Q_initial,
                                                 double const       start_time,
                                                 unsigned int const max_bdf_order)
{
  unsigned int const n_hist = std::max(1u, max_bdf_order);
  Q_n                       = Q_initial;
  Q_nm1                     = Q_initial;
  t_n                       = start_time;
  t_nm1                     = start_time;
  pp_n                      = param.p0;
  pc_tilde_history.assign(n_hist, param.p0 - param.pe);
  Q_history.assign(n_hist, Q_initial);
  committed_kinematic_pressure = (pp_n + param.Rp * Q_n) / param.density;
  pc_np1                       = committed_kinematic_pressure * param.density;
  gp_pred_kinematic            = committed_kinematic_pressure;
  gp_trial_kinematic           = committed_kinematic_pressure;
  multistep_initialized        = true;
}

void
WindkesselBoundary::prepare_time_step(double const                       current_time,
                                      double const                       next_time,
                                      BDFTimeIntegratorConstants const & bdf,
                                      ExtrapolationConstants const &     extra,
                                      bool const                         reset_trial_to_prediction)
{
  if(not is_time_integrator_managed())
  {
    R_eff_kinematic    = 0.0;
    g_hist_kinematic   = get_pressure_predicted();
    gp_pred_kinematic  = g_hist_kinematic;
    gp_trial_kinematic = g_hist_kinematic;
    return;
  }

  double const dt = next_time - current_time;
  AssertThrow(dt > 0.0,
              dealii::ExcMessage(
                "WindkesselBoundary::prepare_time_step requires next_time > current_time."));

  ensure_history_initialized(std::max(bdf.get_order(), extra.get_order()));

  step_dt = dt;

  double Q_extrap = 0.0;
  for(unsigned int i = 0; i < extra.get_order() and i < Q_history.size(); ++i)
    Q_extrap += extra.get_beta(i) * Q_history[i];

  double const Gd     = get_distal_conductance();
  double const gamma0 = bdf.get_gamma0();

  double sum_alpha_Q = 0.0;
  for(unsigned int i = 0; i < bdf.get_order() and i < Q_history.size(); ++i)
    sum_alpha_Q += bdf.get_alpha(i) * Q_history[i];
  double const L_hist_phys = -(param.L / dt) * sum_alpha_Q;

  if(param.time_integration == WindkesselTimeIntegration::Trapezoidal)
  {
    double const pd_tilde_n   = get_distal_pressure(current_time) - param.pe;
    double const pd_tilde_np1 = get_distal_pressure(next_time) - param.pe;

    if(param.C <= 0.0)
    {
      AssertThrow(Gd > 0.0,
                  dealii::ExcMessage("Windkessel with C = 0 requires finite positive Rd."));
      pc_coeff_Q          = 1.0 / Gd;
      pc_tilde_hist_const = pd_tilde_np1;
    }
    else
    {
      double const c_over_dt = param.C / dt;
      double const denom     = c_over_dt + 0.5 * Gd;
      pc_coeff_Q             = 0.5 / denom;
      pc_tilde_hist_const    = ((c_over_dt - 0.5 * Gd) * pc_tilde_history[0] + 0.5 * Q_history[0] +
                             0.5 * Gd * (pd_tilde_n + pd_tilde_np1)) /
                            denom;
    }
  }
  else
  {
    double const pd_tilde_np1 = get_distal_pressure(next_time) - param.pe;
    double const denom        = Gd + (gamma0 * param.C) / dt;
    AssertThrow(denom > 0.0,
                dealii::ExcMessage("Windkessel BDF requires C > 0 or finite positive Rd."));

    double sum_alpha_pc = 0.0;
    for(unsigned int i = 0; i < bdf.get_order() and i < pc_tilde_history.size(); ++i)
      sum_alpha_pc += bdf.get_alpha(i) * pc_tilde_history[i];

    pc_coeff_Q          = 1.0 / denom;
    pc_tilde_hist_const = (Gd * pd_tilde_np1 + (param.C / dt) * sum_alpha_pc) / denom;
  }

  double const R_eff_phys  = param.Rp + (gamma0 * param.L) / dt + pc_coeff_Q;
  double const g_hist_phys = L_hist_phys + param.pe + pc_tilde_hist_const;

  R_eff_kinematic   = R_eff_phys / param.density;
  g_hist_kinematic  = g_hist_phys / param.density;
  gp_pred_kinematic = R_eff_kinematic * Q_extrap + g_hist_kinematic;

  if(not is_implicit())
  {
    // Explicit BDF-J mode: hold constant extrapolated pressure throughout step
    Q_np1  = Q_extrap;
    pp_np1 = param.pe + pc_coeff_Q * Q_extrap + pc_tilde_hist_const;
    pc_np1 = gp_pred_kinematic * param.density;
  }

  if(reset_trial_to_prediction)
    gp_trial_kinematic = gp_pred_kinematic;
}

void
WindkesselBoundary::update_trial_flow_rate(double const Q_trial_np1)
{
  if(not is_implicit())
    return;

  gp_trial_kinematic = R_eff_kinematic * Q_trial_np1 + g_hist_kinematic;
}

void
WindkesselBoundary::commit_time_step(double const                       Q_final_np1,
                                     double const                       next_time,
                                     BDFTimeIntegratorConstants const & bdf)
{
  if(not is_time_integrator_managed())
    return;

  ensure_history_initialized(bdf.get_order());

  double const pc_tilde_np1 = pc_coeff_Q * Q_final_np1 + pc_tilde_hist_const;
  double const pc_phys_np1  = param.pe + pc_tilde_np1;
  double const gp_final_kin = R_eff_kinematic * Q_final_np1 + g_hist_kinematic;

  if(is_implicit())
  {
    last_committed_port_law_defect_pa = param.density * std::abs(gp_trial_kinematic - gp_final_kin);
    max_committed_port_law_defect_pa =
      std::max(max_committed_port_law_defect_pa, last_committed_port_law_defect_pa);
    sum_sq_committed_port_law_defect_pa +=
      last_committed_port_law_defect_pa * last_committed_port_law_defect_pa;
    ++n_committed_implicit_steps;
  }

  for(std::size_t i = pc_tilde_history.size() - 1; i > 0; --i)
  {
    pc_tilde_history[i] = pc_tilde_history[i - 1];
    Q_history[i]        = Q_history[i - 1];
  }
  pc_tilde_history[0] = pc_tilde_np1;
  Q_history[0]        = Q_final_np1;

  t_nm1  = t_n;
  dt_nm1 = dt_n;
  t_n    = next_time;
  dt_n   = step_dt;

  Q_nm1  = Q_n;
  Q_n    = Q_final_np1;
  Q_np1  = Q_final_np1;
  pp_n   = pc_phys_np1;
  pp_np1 = pc_phys_np1;
  pc_np1 = gp_final_kin * param.density;
  n_flow_rate_updates += 1;

  committed_kinematic_pressure = gp_final_kin;
  gp_trial_kinematic           = gp_final_kin;
  gp_pred_kinematic            = gp_final_kin;
}

double
WindkesselBoundary::get_pressure() const
{
  if(is_time_integrator_managed() and multistep_initialized)
    return committed_kinematic_pressure;

  return (pp_n + param.Rp * Q_n) / param.density;
}

double
WindkesselBoundary::get_pressure_predicted() const
{
  return pc_np1 / param.density;
}

double
WindkesselBoundary::get_boundary_condition_value() const
{
  if(has_override_pressure)
    return override_kinematic_pressure;

  if(not is_implicit())
    return get_pressure_predicted();

  if(evaluation_stage == PortPressureEvaluationStage::ImplicitRhs)
    return g_hist_kinematic;

  return gp_trial_kinematic;
}

double
WindkesselBoundary::get_time() const
{
  return t_n;
}

double
WindkesselBoundary::get_rms_committed_port_law_defect_pa() const
{
  if(n_committed_implicit_steps == 0)
    return 0.0;
  return std::sqrt(sum_sq_committed_port_law_defect_pa /
                   static_cast<double>(n_committed_implicit_steps));
}

void
WindkesselBoundary::write_restart_state(JsonMetadata & state) const
{
  state.put("boundary_id", static_cast<unsigned int>(get_boundary_id()));

  // Legacy 12 state variables.
  state.put("pc_np1", pc_np1);
  state.put("pp_np1", pp_np1);
  state.put("pp_n", pp_n);
  state.put("Q_np1", Q_np1);
  state.put("Q_n", Q_n);
  state.put("Q_ref_n", Q_ref_n);
  state.put("Q_nm1", Q_nm1);
  state.put("t_n", t_n);
  state.put("dt_n", dt_n);
  state.put("t_nm1", t_nm1);
  state.put("dt_nm1", dt_nm1);
  state.put("n_flow_rate_updates", n_flow_rate_updates);

  // Multistep state.
  state.put("multistep_initialized", multistep_initialized);
  state.put("pc_tilde_history", pc_tilde_history);
  state.put("Q_history", Q_history);
  state.put("committed_kinematic_pressure", committed_kinematic_pressure);
}

void
WindkesselBoundary::read_restart_state(JsonMetadata const & state)
{
  unsigned int const boundary_id = state.get_integer<unsigned int>("boundary_id");
  AssertThrow(boundary_id == static_cast<unsigned int>(get_boundary_id()),
              dealii::ExcMessage("The restart state of Windkessel boundary " +
                                 std::to_string(boundary_id) + " is read by boundary " +
                                 std::to_string(get_boundary_id()) + "."));

  pc_np1              = state.get_double("pc_np1");
  pp_np1              = state.get_double("pp_np1");
  pp_n                = state.get_double("pp_n");
  Q_np1               = state.get_double("Q_np1");
  Q_n                 = state.get_double("Q_n");
  Q_ref_n             = state.get_double("Q_ref_n");
  Q_nm1               = state.get_double("Q_nm1");
  t_n                 = state.get_double("t_n");
  dt_n                = state.get_double("dt_n");
  t_nm1               = state.get_double("t_nm1");
  dt_nm1              = state.get_double("dt_nm1");
  n_flow_rate_updates = state.get_integer<unsigned int>("n_flow_rate_updates");

  multistep_initialized        = state.get_bool("multistep_initialized");
  pc_tilde_history             = state.get_double_vector("pc_tilde_history");
  Q_history                    = state.get_double_vector("Q_history");
  committed_kinematic_pressure = state.get_double("committed_kinematic_pressure");
  gp_pred_kinematic            = committed_kinematic_pressure;
  gp_trial_kinematic           = committed_kinematic_pressure;
}

template<int dim>
WindkesselOutlet<dim>::WindkesselOutlet(std::shared_ptr<WindkesselBoundary> windkessel_boundary_in,
                                        double const                        initial_time)
  : dealii::Function<dim>(1 /* n_components */, initial_time),
    windkessel_boundary(std::move(windkessel_boundary_in))
{
}

template<int dim>
double
WindkesselOutlet<dim>::value(dealii::Point<dim> const & /* p */,
                             unsigned int const /* component */) const
{
  return windkessel_boundary->get_boundary_condition_value();
}

WindkesselNetwork::WindkesselNetwork(
  std::vector<std::shared_ptr<WindkesselBoundary>> const & outlets_in)
  : outlets(outlets_in)
{
  unsigned int const m = static_cast<unsigned int>(outlets.size());
  port_ids.reserve(m);
  R_eff_matrix.reinit(m, m);
  g_hist_vec.assign(m, 0.0);
  g_pred_vec.assign(m, 0.0);
  g_trial_vec.assign(m, 0.0);

  for(auto const & wk : outlets)
  {
    AssertThrow(wk != nullptr, dealii::ExcMessage("Null WindkesselBoundary in WindkesselNetwork."));
    port_ids.push_back(wk->get_boundary_id());
    if(wk->is_implicit())
      any_implicit = true;
    if(wk->is_time_integrator_managed())
      any_time_integrator_managed = true;
  }
}

void
WindkesselNetwork::initialize_from_initial_flow_rates(
  std::vector<double> const & initial_flow_rates,
  double const                start_time,
  unsigned int const          max_bdf_order)
{
  AssertThrow(initial_flow_rates.size() == outlets.size(),
              dealii::ExcMessage("Initial flow rate vector size mismatch in WindkesselNetwork."));

  for(std::size_t k = 0; k < outlets.size(); ++k)
  {
    if(outlets[k]->is_time_integrator_managed())
      outlets[k]->initialize_multistep_history(initial_flow_rates[k], start_time, max_bdf_order);
  }
}

void
WindkesselNetwork::prepare_time_step(double const                       current_time,
                                     double const                       next_time,
                                     BDFTimeIntegratorConstants const & bdf,
                                     ExtrapolationConstants const &     extra,
                                     bool const                         reset_trial_to_prediction)
{
  unsigned int const m = static_cast<unsigned int>(outlets.size());
  R_eff_matrix         = 0.0;

  for(unsigned int k = 0; k < m; ++k)
  {
    outlets[k]->prepare_time_step(current_time, next_time, bdf, extra, reset_trial_to_prediction);

    if(outlets[k]->is_implicit())
    {
      R_eff_matrix(k, k) = outlets[k]->get_effective_kinematic_resistance();
      g_hist_vec[k]      = outlets[k]->get_history_kinematic_pressure();
      g_pred_vec[k]      = outlets[k]->get_pressure_predicted();
      g_trial_vec[k]     = outlets[k]->get_trial_kinematic_pressure();
    }
    else
    {
      R_eff_matrix(k, k) = 0.0;
      g_hist_vec[k]      = outlets[k]->get_pressure_predicted();
      g_pred_vec[k]      = g_hist_vec[k];
      g_trial_vec[k]     = g_hist_vec[k];
    }
  }
}

void
WindkesselNetwork::set_evaluation_stage(PortPressureEvaluationStage const stage)
{
  current_stage = stage;
  for(auto & wk : outlets)
    wk->set_evaluation_stage(stage);
}

void
WindkesselNetwork::update_trial_flow_rates(std::vector<double> const & flow_rates_np)
{
  AssertThrow(flow_rates_np.size() == outlets.size(),
              dealii::ExcMessage("Flow rate vector size mismatch in WindkesselNetwork."));

  for(std::size_t k = 0; k < outlets.size(); ++k)
  {
    outlets[k]->update_trial_flow_rate(flow_rates_np[k]);
    g_trial_vec[k] = outlets[k]->get_trial_kinematic_pressure();
  }
}

void
WindkesselNetwork::set_override_port_pressures(std::vector<double> const & pressures_kinematic)
{
  AssertThrow(pressures_kinematic.size() == outlets.size(),
              dealii::ExcMessage("Override pressure vector size mismatch in WindkesselNetwork."));

  for(std::size_t k = 0; k < outlets.size(); ++k)
  {
    if(outlets[k]->is_implicit())
      outlets[k]->set_override_kinematic_pressure(pressures_kinematic[k]);
  }
}

void
WindkesselNetwork::clear_override_port_pressures()
{
  for(auto & wk : outlets)
    wk->clear_override_kinematic_pressure();
}

void
WindkesselNetwork::set_trial_port_pressures(std::vector<double> const & pressures_kinematic_np)
{
  AssertThrow(pressures_kinematic_np.size() == outlets.size(),
              dealii::ExcMessage("Trial vector size mismatch in WindkesselNetwork."));

  for(std::size_t k = 0; k < outlets.size(); ++k)
  {
    outlets[k]->set_trial_kinematic_pressure(pressures_kinematic_np[k]);
    g_trial_vec[k] = outlets[k]->get_trial_kinematic_pressure();
  }
}

void
WindkesselNetwork::commit_time_step(std::vector<double> const &        flow_rates_np,
                                    double const                       next_time,
                                    BDFTimeIntegratorConstants const & bdf)
{
  AssertThrow(flow_rates_np.size() == outlets.size(),
              dealii::ExcMessage("Commit flow rate vector size mismatch in WindkesselNetwork."));

  for(std::size_t k = 0; k < outlets.size(); ++k)
  {
    outlets[k]->commit_time_step(flow_rates_np[k], next_time, bdf);
    g_trial_vec[k] = outlets[k]->get_trial_kinematic_pressure();
  }
}

double
WindkesselNetwork::get_fluid_density() const
{
  if(outlets.empty())
    return 1.0;
  return outlets.front()->get_parameters().density;
}

double
WindkesselNetwork::get_max_committed_port_law_defect_pa() const
{
  double max_def = 0.0;
  for(auto const & wk : outlets)
    max_def = std::max(max_def, wk->get_max_committed_port_law_defect_pa());
  return max_def;
}

double
WindkesselNetwork::get_rms_committed_port_law_defect_pa() const
{
  double max_rms = 0.0;
  for(auto const & wk : outlets)
    max_rms = std::max(max_rms, wk->get_rms_committed_port_law_defect_pa());
  return max_rms;
}

template class WindkesselOutlet<2>;
template class WindkesselOutlet<3>;

} // namespace IncNS
} // namespace ExaDG
