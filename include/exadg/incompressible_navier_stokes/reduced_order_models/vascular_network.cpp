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
#include <complex>
#include <iostream>
#include <sstream>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/vascular_network.h>

namespace ExaDG
{
namespace IncNS
{
VascularNetwork::VascularNetwork(VascularNetworkData const & data_in, MPI_Comm const & mpi_comm)
  : VascularNetwork(read_network_vtk(data_in.file_name), data_in, mpi_comm)
{
}

VascularNetwork::VascularNetwork(NetworkGraph const &        network_in,
                                 VascularNetworkData const & data_in,
                                 MPI_Comm const &            mpi_comm_in)
  : data(data_in), mpi_comm(mpi_comm_in), network(network_in)
{
  report(check_network(network, data.fluid, not has_implicit_coupling()));

  complete_network_data(network, data.fluid);

  report(check_tableau());

  network_operator = std::make_shared<NetworkOperator>(network, data.fluid);
  // A step of the BDF scheme is a step of the implicit Euler scheme, see advance_bdf()
  runge_kutta =
    create_runge_kutta(uses_bdf() ? ButcherTableau(RungeKuttaScheme::ImplicitEuler1) : data.tableau,
                       data.runge_kutta);

  unsigned int const n_ports = network_operator->n_ports();
  R_eff.reinit(n_ports, n_ports);
  pressure_history.assign(n_ports, 0.0);
  pressure_predicted.assign(n_ports, 0.0);
  pressure_trial.assign(n_ports, 0.0);

  initialize_from_initial_flow_rates(std::vector<double>(n_ports, 0.0), 0.0, 1);
}

void
VascularNetwork::report(NetworkCheckResult const & result) const
{
  std::ostringstream warnings;
  result.throw_if_errors(warnings);
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    std::cout << warnings.str();
}

NetworkCheckResult
VascularNetwork::check_tableau() const
{
  NetworkCheckResult     result;
  ButcherTableau const & tableau = data.tableau;
  if(uses_bdf() or not tableau.is_explicit())
    return result;

  // The new flow rates enter the network only through the stages. A stage at the
  // end of the sub-step is needed for an effect of the full size.
  double c_max = 0.0;
  for(unsigned int i = 0; i < tableau.n_stages(); ++i)
    c_max = std::max(c_max, tableau.get_c(i));
  if(has_implicit_coupling() and c_max < 1.0 - 1.e-12)
    result.warnings.push_back("implicit coupling is not unconditionally stable for this explicit "
                              "Runge-Kutta scheme, since it has no stage at the end of the time "
                              "step. Use e.g. SSPRK3, ClassicalRK4, or an implicit scheme.");

  // Growth of an undamped oscillation in one sub-step, y' = i y, step size 1
  std::vector<std::complex<double>> k(tableau.n_stages());
  std::complex<double>              y = 1.0;
  for(unsigned int i = 0; i < tableau.n_stages(); ++i)
  {
    std::complex<double> stage = 1.0;
    for(unsigned int j = 0; j < i; ++j)
      stage += tableau.get_a(i, j) * k[j];
    k[i] = std::complex<double>(0.0, 1.0) * stage;
    y += tableau.get_b(i) * k[i];
  }

  bool const can_oscillate =
    std::any_of(network.elements.begin(),
                network.elements.end(),
                [](NetworkElement const & element) {
                  return element.inductance > 0.0 or element.type == NetworkElementType::OneD;
                });
  if(can_oscillate and std::abs(y) > 1.0 + 1.e-12)
    result.warnings.push_back(
      "this explicit Runge-Kutta scheme amplifies oscillations with little "
      "damping, which are possible in a network with inductances or 1D elements. Use e.g. "
      "SSPRK3, ClassicalRK4, or an implicit scheme.");
  return result;
}

void
VascularNetwork::check_outlets(std::vector<NetworkOutlet> const & outlets, unsigned int const dim)
{
  // The operators of the 3D domain are set up again after each mesh adaptation
  if(outlets_checked)
    return;
  outlets_checked = true;

  std::vector<NetworkOutlet> existing_outlets;
  for(auto const & outlet : outlets)
    if(outlet.area > 0.0)
      existing_outlets.push_back(outlet);

  NetworkCheckResult result = check_network_ports(network, existing_outlets);

  for(NetworkOutlet const & outlet : outlets)
    outlet_areas.push_back(outlet.area);

  // The outlet of a 2D domain is a line without area
  if(dim < 3)
    result.warnings.clear();

  report(result);
}

void
VascularNetwork::initialize_from_initial_flow_rates(std::vector<double> const & initial_flow_rates,
                                                    double const                start_time,
                                                    unsigned int const          max_bdf_order)
{
  time = start_time;
  flow_rate_history.assign(std::max(1u, max_bdf_order), initial_flow_rates);

  network_operator->compute_initial_solution(committed.y, initial_flow_rates);
  compute_output(committed, initial_flow_rates, std::vector<double>(n_ports(), 0.0));
  if(uses_bdf())
    solution_history.assign(std::max(1u, max_bdf_order) - 1, committed.y);

  pressure_predicted = committed.port_pressures;
  pressure_trial     = committed.port_pressures;
  volume_error       = 0.0;
}

void
VascularNetwork::prepare_time_step(double const                       current_time,
                                   double const                       next_time,
                                   BDFTimeIntegratorConstants const & bdf,
                                   ExtrapolationConstants const &     extra,
                                   bool const                         reset_trial_to_prediction)
{
  time = current_time;

  unsigned int const m = n_ports();

  std::vector<double> flow_rates(m, 0.0);
  for(unsigned int i = 0; i < std::min<std::size_t>(extra.get_order(), flow_rate_history.size());
      ++i)
    for(unsigned int p = 0; p < m; ++p)
      flow_rates[p] += extra.get_beta(i) * flow_rate_history[i][p];

  // the same number of sub-steps for all solutions of this time step
  if(network_operator->size() > 0 and not uses_bdf())
    n_sub_steps =
      runge_kutta->compute_n_sub_steps(*network_operator, committed.y, current_time, next_time);

  pressure_predicted = solve_time_step(flow_rates, next_time, bdf).port_pressures;

  R_eff            = 0.0;
  pressure_history = pressure_predicted;
  if(has_implicit_coupling())
  {
    // Difference quotients, exact for linear networks
    for(unsigned int k = 0; k < m; ++k)
    {
      double const        increment    = network_operator->get_flow_rate_increment(k);
      std::vector<double> flow_rates_k = flow_rates;
      flow_rates_k[k] += increment;
      std::vector<double> const pressure_k =
        solve_time_step(flow_rates_k, next_time, bdf).port_pressures;
      for(unsigned int p = 0; p < m; ++p)
        R_eff(p, k) = (pressure_k[p] - pressure_predicted[p]) / increment;
    }

    for(unsigned int p = 0; p < m; ++p)
      for(unsigned int k = 0; k < m; ++k)
        pressure_history[p] -= R_eff(p, k) * flow_rates[k];
  }

  if(reset_trial_to_prediction or not has_implicit_coupling())
    pressure_trial = pressure_predicted;
}

void
VascularNetwork::update_trial_flow_rates(std::vector<double> const & flow_rates_np)
{
  AssertThrow(flow_rates_np.size() == n_ports(),
              dealii::ExcDimensionMismatch(flow_rates_np.size(), n_ports()));

  if(not has_implicit_coupling())
    return;

  pressure_trial = pressure_history;
  for(unsigned int p = 0; p < n_ports(); ++p)
    for(unsigned int k = 0; k < n_ports(); ++k)
      pressure_trial[p] += R_eff(p, k) * flow_rates_np[k];
}

void
VascularNetwork::set_override_port_pressures(std::vector<double> const & pressures_kinematic)
{
  AssertThrow(pressures_kinematic.size() == n_ports(),
              dealii::ExcDimensionMismatch(pressures_kinematic.size(), n_ports()));

  if(has_implicit_coupling())
    pressure_override = pressures_kinematic;
}

void
VascularNetwork::clear_override_port_pressures()
{
  pressure_override.clear();
}

void
VascularNetwork::set_trial_port_pressures(std::vector<double> const & pressures_kinematic_np)
{
  AssertThrow(pressures_kinematic_np.size() == n_ports(),
              dealii::ExcDimensionMismatch(pressures_kinematic_np.size(), n_ports()));

  if(has_implicit_coupling())
    pressure_trial = pressures_kinematic_np;
}

void
VascularNetwork::commit_time_step(std::vector<double> const &        flow_rates_np,
                                  double const                       next_time,
                                  BDFTimeIntegratorConstants const & bdf)
{
  State const state = solve_time_step(flow_rates_np, next_time, bdf);

  if(has_implicit_coupling())
  {
    // difference to the pressures that have been used in the 3D domain
    double defect = 0.0;
    for(unsigned int p = 0; p < n_ports(); ++p)
      defect = std::max(defect,
                        data.fluid.density * std::abs(pressure_trial[p] - state.port_pressures[p]));
    max_defect = std::max(max_defect, defect);
    sum_of_squared_defect += defect * defect;
    ++n_time_steps;
  }

  double const net_inflow = compute_net_inflow();
  double const volume =
    network_operator->compute_stored_volume(committed.node_pressures, committed.y);
  double const dt = next_time - time;

  if(not solution_history.empty())
  {
    std::rotate(solution_history.begin(), solution_history.end() - 1, solution_history.end());
    solution_history[0] = committed.y;
  }

  committed = state;
  time      = next_time;

  std::rotate(flow_rate_history.begin(), flow_rate_history.end() - 1, flow_rate_history.end());
  flow_rate_history[0] = flow_rates_np;

  volume_error += 0.5 * dt * (net_inflow + compute_net_inflow()) + volume -
                  network_operator->compute_stored_volume(committed.node_pressures, committed.y);

  pressure_predicted = committed.port_pressures;
  pressure_trial     = committed.port_pressures;
}

void
VascularNetwork::write_restart_state(JsonMetadata & state) const
{
  state.put("time", time);
  state.put("solution", std::vector<double>(committed.y.begin(), committed.y.end()));
  state.put("n_flow_rate_history", static_cast<unsigned int>(flow_rate_history.size()));
  for(unsigned int i = 0; i < flow_rate_history.size(); ++i)
    state.put("flow_rate_history_" + std::to_string(i), flow_rate_history[i]);
  if(uses_bdf())
  {
    state.put("n_solution_history", static_cast<unsigned int>(solution_history.size()));
    for(unsigned int i = 0; i < solution_history.size(); ++i)
      state.put("solution_history_" + std::to_string(i),
                std::vector<double>(solution_history[i].begin(), solution_history[i].end()));
  }
  state.put("port_pressures", committed.port_pressures);
  state.put("node_pressures", committed.node_pressures);
  state.put("element_flow_rates", committed.element_flow_rates);
  state.put("element_flow_rates_end", committed.element_flow_rates_end);
  state.put("volume_error", volume_error);
}

void
VascularNetwork::read_restart_state(JsonMetadata const & state)
{
  auto const read_vector = [&](std::string const & name, std::size_t const size) {
    std::vector<double> const values = state.get_double_vector(name);
    AssertThrow(values.size() == size,
                dealii::ExcMessage("The network changed at restart: the size of " + name + " is " +
                                   std::to_string(values.size()) + " in the restart files and " +
                                   std::to_string(size) + " now."));
    return values;
  };

  time                             = state.get_double("time");
  std::vector<double> const values = read_vector("solution", network_operator->size());
  std::copy(values.begin(), values.end(), committed.y.begin());

  flow_rate_history.resize(state.get_integer<unsigned int>("n_flow_rate_history"));
  for(unsigned int i = 0; i < flow_rate_history.size(); ++i)
    flow_rate_history[i] = read_vector("flow_rate_history_" + std::to_string(i), n_ports());

  if(uses_bdf())
  {
    solution_history.assign(state.get_integer<unsigned int>("n_solution_history"), committed.y);
    for(unsigned int i = 0; i < solution_history.size(); ++i)
    {
      std::vector<double> const values_i =
        read_vector("solution_history_" + std::to_string(i), network_operator->size());
      std::copy(values_i.begin(), values_i.end(), solution_history[i].begin());
    }
  }

  committed.port_pressures         = read_vector("port_pressures", n_ports());
  committed.node_pressures         = read_vector("node_pressures", network.nodes.size());
  committed.element_flow_rates     = read_vector("element_flow_rates", network.elements.size());
  committed.element_flow_rates_end = read_vector("element_flow_rates_end", network.elements.size());
  volume_error                     = state.get_double("volume_error");
  pressure_predicted               = committed.port_pressures;
  pressure_trial                   = committed.port_pressures;
}

double
VascularNetwork::get_rms_committed_port_law_defect_pa() const
{
  return n_time_steps > 0 ? std::sqrt(sum_of_squared_defect / n_time_steps) : 0.0;
}

double
VascularNetwork::get_boundary_condition_value(unsigned int const port) const
{
  if(not pressure_override.empty())
    return pressure_override[port];

  if(not has_implicit_coupling())
    return pressure_predicted[port];

  if(evaluation_stage == PortPressureEvaluationStage::ImplicitRhs)
    return pressure_history[port];

  return pressure_trial[port];
}

VascularNetwork::State
VascularNetwork::solve_time_step(std::vector<double> const &        flow_rates_np,
                                 double const                       next_time,
                                 BDFTimeIntegratorConstants const & bdf)
{
  AssertThrow(flow_rates_np.size() == n_ports(),
              dealii::ExcDimensionMismatch(flow_rates_np.size(), n_ports()));

  State state;
  state.y = committed.y;
  if(network_operator->size() > 0)
  {
    if(uses_bdf())
    {
      advance_bdf(state.y, flow_rates_np, next_time, bdf);
    }
    else
    {
      network_operator->set_port_flow_rates(time, flow_rate_history[0], next_time, flow_rates_np);
      runge_kutta->advance(*network_operator, state.y, time, next_time, n_sub_steps);
    }
  }

  // An inductance at a port needs the time derivative of the flow rate at the end
  // of the time step
  double const        dt = next_time - time;
  std::vector<double> derivatives(n_ports());
  for(unsigned int p = 0; p < n_ports(); ++p)
  {
    derivatives[p] = bdf.get_gamma0() * flow_rates_np[p];
    for(unsigned int i = 0; i < std::min<std::size_t>(bdf.get_order(), flow_rate_history.size());
        ++i)
      derivatives[p] -= bdf.get_alpha(i) * flow_rate_history[i][p];
    derivatives[p] /= dt;
  }

  compute_output(state, flow_rates_np, derivatives);
  return state;
}

void
VascularNetwork::advance_bdf(VectorType &                       y,
                             std::vector<double> const &        flow_rates_np,
                             double const                       next_time,
                             BDFTimeIntegratorConstants const & bdf)
{
  AssertThrow(bdf.get_order() <= solution_history.size() + 1 and bdf.get_order() <= 2,
              dealii::ExcMessage("The BDF scheme of the network is available up to order 2."));

  // The BDF scheme is a step of the implicit Euler scheme of size dt / gamma0 that starts
  // from a combination of the previous solutions. The same combination of the previous flow
  // rates yields the time derivative of the flow rates according to the BDF scheme, which
  // is needed for inductances at the ports.
  double const        factor = bdf.get_alpha(0) / bdf.get_gamma0();
  std::vector<double> flow_rates_start(n_ports());
  y *= factor;
  for(unsigned int p = 0; p < n_ports(); ++p)
    flow_rates_start[p] = factor * flow_rate_history[0][p];

  for(unsigned int i = 1; i < bdf.get_order(); ++i)
  {
    double const factor_i = bdf.get_alpha(i) / bdf.get_gamma0();
    y.add(factor_i, solution_history[i - 1]);
    for(unsigned int p = 0; p < n_ports(); ++p)
      flow_rates_start[p] += factor_i * flow_rate_history[i][p];
  }

  double const start_time = next_time - (next_time - time) / bdf.get_gamma0();
  network_operator->set_port_flow_rates(start_time, flow_rates_start, next_time, flow_rates_np);
  runge_kutta->advance(*network_operator, y, start_time, next_time, 1);
}

void
VascularNetwork::compute_output(State &                     state,
                                std::vector<double> const & flow_rates,
                                std::vector<double> const & flow_rate_derivatives) const
{
  network_operator->compute_output(state.node_pressures,
                                   state.element_flow_rates,
                                   state.element_flow_rates_end,
                                   state.y,
                                   flow_rates,
                                   flow_rate_derivatives);

  state.port_pressures.resize(n_ports());
  for(unsigned int p = 0; p < n_ports(); ++p)
  {
    double const pressure   = state.node_pressures[network_operator->get_port_node(p)];
    state.port_pressures[p] = pressure / data.fluid.density;

    double const area = network_operator->get_port_area(p, pressure);
    if(data.use_total_pressure_at_ports and area > 0.0 and not outlet_areas.empty())
    {
      double const velocity    = flow_rates[p] / area;
      double const velocity_3d = flow_rates[p] / outlet_areas[p];
      state.port_pressures[p] += 0.5 * (velocity * velocity - velocity_3d * velocity_3d);
    }
  }
}

double
VascularNetwork::compute_net_inflow() const
{
  double net_inflow = 0.0;
  for(double const flow_rate : flow_rate_history[0])
    net_inflow += flow_rate;

  for(unsigned int e = 0; e < network.elements.size(); ++e)
  {
    NetworkElement const & element = network.elements[e];
    if(network.nodes[element.end].type == NetworkNodeType::PrescribedPressure)
      net_inflow -= committed.element_flow_rates_end[e];
    if(network.nodes[element.start].type == NetworkNodeType::PrescribedPressure)
      net_inflow += committed.element_flow_rates[e];
  }
  return net_inflow;
}

void
VascularNetwork::setup_output(bool const restarted_simulation)
{
  output_generator = std::make_shared<NetworkOutputGenerator>(mpi_comm);
  output_generator->setup(network, data.fluid.density, data.output, restarted_simulation);
}

bool
VascularNetwork::needs_output(double const time, types::time_step const time_step_number) const
{
  return output_generator != nullptr and
         output_generator->time_control.needs_evaluation(time, time_step_number);
}

void
VascularNetwork::write_output(double const                time_output,
                              std::vector<double> const & flow_rates_3d,
                              std::vector<double> const & mean_pressures_3d,
                              std::vector<double> const & areas_3d)
{
  NetworkOutputState state;
  state.time               = time_output;
  state.node_pressures     = committed.node_pressures;
  state.element_flow_rates = committed.element_flow_rates;
  state.vessels            = network_operator->compute_vessel_output(committed.y);
  state.port_flow_rates    = flow_rate_history[0];
  state.port_flow_rates_3d = flow_rates_3d;
  state.port_areas_3d      = areas_3d;
  for(double const pressure : mean_pressures_3d)
    state.port_pressures_3d.push_back(data.fluid.density * pressure);
  state.stored_volume =
    network_operator->compute_stored_volume(committed.node_pressures, committed.y);
  state.volume_error = volume_error;

  output_generator->evaluate(state);
}

} // namespace IncNS
} // namespace ExaDG
