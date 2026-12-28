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

// Networks of 0D elements without a 3D domain. The flow rates at the ports are
// given functions of time.
//  - RCR model: same pressures as the Windkessel model, and exact volume balance for
//    the trapezoidal rule
//  - RLCR and RCR model: second-order convergence to the exact solution for implicit and
//    explicit coupling, with implicit and explicit Runge-Kutta schemes and with BDF2
//  - two ports that are connected by the network: R_eff is symmetric, and the
//    linearization is the solution of the network
//  - conservation of mass at nodes without compliance
//  - restart: identical results
//  - warnings for explicit schemes with a limited stability

// C/C++
#include <cmath>
#include <iostream>

// deal.II
#include <deal.II/base/mpi.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/vascular_network.h>
#include <exadg/incompressible_navier_stokes/user_interface/windkessel_model.h>

using namespace ExaDG;
using namespace ExaDG::IncNS;

double const pi      = dealii::numbers::PI;
double const density = 2.0;

double
flow_rate(double const time, unsigned int const port = 0)
{
  return port == 0 ? 1.0 + 0.5 * std::sin(2.0 * pi * time) : 0.6 + 0.3 * std::cos(2.0 * pi * time);
}

std::vector<double>
flow_rates(double const time, unsigned int const n_ports)
{
  std::vector<double> result;
  for(unsigned int p = 0; p < n_ports; ++p)
    result.push_back(flow_rate(time, p));
  return result;
}

NetworkNode
create_node(NetworkNodeType const type, double const pressure, unsigned int const port_id = 0)
{
  NetworkNode node;
  node.type     = type;
  node.pressure = pressure;
  if(type == NetworkNodeType::Port)
    node.port_boundary_id = port_id;
  return node;
}

NetworkElement
create_element(unsigned int const start,
               unsigned int const end,
               double const       resistance,
               double const       inductance,
               double const       compliance_end)
{
  NetworkElement element;
  element.start            = start;
  element.end              = end;
  element.radius_start     = 1.0;
  element.radius_end       = 1.0;
  element.length           = 0.0;
  element.resistance       = resistance;
  element.inductance       = inductance;
  element.compliance_start = 0.0;
  element.compliance_end   = compliance_end;
  return element;
}

double const R1 = 2.0, R2 = 8.0, C = 0.2, p_end = 1.0, p_initial = 2.0;

NetworkGraph
create_rlcr(double const inductance)
{
  NetworkGraph network;
  network.nodes    = {create_node(NetworkNodeType::Port, 0.0, 2),
                   create_node(NetworkNodeType::Interior, p_initial),
                   create_node(NetworkNodeType::PrescribedPressure, p_end)};
  network.elements = {create_element(0, 1, R1, inductance, C), create_element(1, 2, R2, 0.0, 0.0)};
  return network;
}

std::shared_ptr<VascularNetwork>
create_network(NetworkGraph const &         graph,
               WindkesselCouplingMode const mode,
               RungeKuttaScheme const       scheme,
               unsigned int const           bdf_order,
               NetworkTimeIntegration const time_integration = NetworkTimeIntegration::RungeKutta)
{
  VascularNetworkData data;
  data.fluid.density    = density;
  data.coupling_mode    = mode;
  data.tableau          = ButcherTableau(scheme);
  data.time_integration = time_integration;

  auto network = std::make_shared<VascularNetwork>(graph, data, MPI_COMM_WORLD);
  network->initialize_from_initial_flow_rates(
    flow_rates(0.0, network->get_port_boundary_ids().size()), 0.0, bdf_order);
  return network;
}

/*
 * Calls function(time) after each time step has been prepared, and commits it.
 */
template<typename Function>
void
run(ReducedOrderNetworkInterface & network,
    double const                   end_time,
    unsigned int const             n_steps,
    unsigned int const             order,
    Function const &               function)
{
  BDFTimeIntegratorConstants bdf(order, true);
  ExtrapolationConstants     extra(order, true);
  double const               dt = end_time / n_steps;
  std::vector<double> const  time_steps(order, dt);

  for(unsigned int step = 1; step <= n_steps; ++step)
  {
    bdf.update(step, false, time_steps);
    extra.update(step, false, time_steps);
    network.prepare_time_step((step - 1) * dt, step * dt, bdf, extra);

    std::vector<double> const Q = flow_rates(step * dt, network.get_port_boundary_ids().size());
    network.update_trial_flow_rates(Q);
    function(step * dt);
    network.commit_time_step(Q, step * dt, bdf);
  }
}

void
test_rcr()
{
  std::cout << "RCR model, difference to the Windkessel model:" << std::endl;
  for(auto const mode : {WindkesselCouplingMode::Implicit, WindkesselCouplingMode::Explicit})
  {
    // An explicit Windkessel model with this time integration belongs to the
    // postprocessor. It is compared with the prediction of the implicit one.
    WindkesselParameters param;
    param.id = param.id_ref = 2;
    param.density           = density;
    param.Rp                = R1;
    param.Rd                = R2;
    param.C                 = C;
    param.L                 = 0.0;
    param.pd                = p_end;
    param.p0                = p_initial;
    param.t_ramp            = 0.0;
    param.coupling_mode     = WindkesselCouplingMode::Implicit;
    param.time_integration  = WindkesselTimeIntegration::Trapezoidal;
    WindkesselBoundary windkessel(param);
    windkessel.initialize_multistep_history(flow_rate(0.0), 0.0, 2);

    auto const network = create_network(create_rlcr(0.0), mode, RungeKuttaScheme::Trapezoidal2, 2);

    double const               dt = 0.05;
    BDFTimeIntegratorConstants bdf(2, true);
    ExtrapolationConstants     extra(2, true);
    double                     difference = 0.0;
    for(unsigned int step = 1; step <= 20; ++step)
    {
      bdf.update(step, false, {dt, dt});
      extra.update(step, false, {dt, dt});
      double const t = step * dt;
      windkessel.prepare_time_step(t - dt, t, bdf, extra);
      network->prepare_time_step(t - dt, t, bdf, extra);

      if(mode == WindkesselCouplingMode::Implicit)
      {
        windkessel.update_trial_flow_rate(flow_rate(t));
        network->update_trial_flow_rates({flow_rate(t)});
      }
      difference = std::max(difference,
                            std::abs(windkessel.get_trial_kinematic_pressure() -
                                     network->get_boundary_condition_value(0)));

      windkessel.commit_time_step(flow_rate(t), t, bdf);
      network->commit_time_step({flow_rate(t)}, t, bdf);
    }
    std::cout << "  " << (mode == WindkesselCouplingMode::Implicit ? "implicit" : "explicit")
              << " coupling: " << (difference < 1.e-12 ? "none" : std::to_string(difference))
              << ", volume balance: "
              << (std::abs(network->get_volume_error()) < 1.e-12 ? "exact" : "NO") << std::endl;
  }
}

double
exact_port_pressure(double const time, double const inductance)
{
  double const w = 2.0 * pi, tau = R2 * C, a = 0.5 * R2 / (1.0 + w * w * tau * tau);
  double const constant = p_end + R2;
  double const K        = p_initial - constant + a * w * tau;
  double const p_c =
    constant + a * (std::sin(w * time) - w * tau * std::cos(w * time)) + K * std::exp(-time / tau);
  return (p_c + R1 * flow_rate(time) + inductance * 0.5 * w * std::cos(w * time)) / density;
}

void
test_convergence()
{
  std::cout << "Error of the pressure at the port (implicit: RLCR, explicit: RCR):" << std::endl;
  for(std::string const name : {"RK4", "SDIRK2", "BDF2"})
  {
    RungeKuttaScheme const scheme =
      name == "RK4" ? RungeKuttaScheme::ClassicalRK4 : RungeKuttaScheme::SDIRK2;
    NetworkTimeIntegration const time_integration =
      name == "BDF2" ? NetworkTimeIntegration::BDF : NetworkTimeIntegration::RungeKutta;

    for(auto const mode : {WindkesselCouplingMode::Implicit, WindkesselCouplingMode::Explicit})
    {
      // explicit coupling is unstable for an inductance at a port
      double const inductance = mode == WindkesselCouplingMode::Implicit ? 0.15 : 0.0;

      std::vector<double> errors;
      for(unsigned int const n_steps : {20, 40, 80})
      {
        auto const network =
          create_network(create_rlcr(inductance), mode, scheme, 2, time_integration);

        double error = 0.0;
        run(*network, 1.0, n_steps, 2, [&](double const time) {
          if(time > 0.499)
            error = std::max(error,
                             std::abs(network->get_boundary_condition_value(0) -
                                      exact_port_pressure(time, inductance)));
        });
        errors.push_back(error);
      }
      std::cout << "  " << name << ", "
                << (mode == WindkesselCouplingMode::Implicit ? "implicit" : "explicit")
                << " coupling: order";
      for(unsigned int i = 1; i < errors.size(); ++i)
        std::cout << " " << std::round(10.0 * std::log2(errors[i - 1] / errors[i])) / 10.0;
      std::cout << ", error < 0.05: " << (errors.back() < 0.05 ? "yes" : "NO") << std::endl;
    }
  }
}

/*
 * Two ports and one end. Junction: node 2.
 */
NetworkGraph
create_two_ports(double const R, double const L, double const C_junction, double const L_end)
{
  NetworkGraph network;
  network.nodes    = {create_node(NetworkNodeType::Port, 0.0, 2),
                   create_node(NetworkNodeType::Port, 0.0, 7),
                   create_node(NetworkNodeType::Interior, p_initial),
                   create_node(NetworkNodeType::PrescribedPressure, p_end)};
  network.elements = {create_element(0, 2, R, L, 0.5 * C_junction),
                      create_element(1, 2, 3.0 * R, 0.5 * L, 0.5 * C_junction),
                      create_element(2, 3, R2, L_end, 0.0)};
  return network;
}

void
test_two_ports(std::string const & name, NetworkGraph const & graph)
{
  auto const network =
    create_network(graph, WindkesselCouplingMode::Implicit, RungeKuttaScheme::SDIRK2, 2);

  double asymmetry = 0.0, minimum = 1.e10;
  run(*network, 0.5, 10, 2, [&](double const) {
    auto const & R_eff = network->get_effective_impedance_matrix();
    asymmetry          = std::max(asymmetry, std::abs(R_eff(0, 1) - R_eff(1, 0)));
    minimum            = std::min(minimum, R_eff(0, 1));
  });

  // the junction has a balance of flow rates if it has no compliance
  std::vector<double> const & q       = network->get_element_flow_rates();
  std::vector<double> const & Q       = network->get_port_flow_rates();
  double const                balance = q[0] + q[1] - q[2];
  double const                ports   = std::abs(q[0] - Q[0]) + std::abs(q[1] - Q[1]);

  std::cout << "  " << name << ": R_eff symmetric: " << (asymmetry < 1.e-11 ? "yes" : "NO")
            << ", ports coupled: " << (minimum > 1.e-6 ? "yes" : "NO") << ", linearization exact: "
            << (network->get_max_committed_port_law_defect_pa() < 1.e-10 ? "yes" : "NO")
            << ", flow rates at the ports: " << (ports < 1.e-10 ? "correct" : "WRONG");
  if(graph.elements[0].compliance_end == 0.0)
    std::cout << ", mass balance: " << (std::abs(balance) < 1.e-10 ? "yes" : "NO");
  std::cout << std::endl;
}

void
test_restart(NetworkTimeIntegration const time_integration)
{
  auto const graph  = create_two_ports(R1, 0.1, C, 0.05);
  auto const create = [&]() {
    return create_network(
      graph, WindkesselCouplingMode::Implicit, RungeKuttaScheme::SDIRK2, 2, time_integration);
  };
  double const               dt = 0.05;
  BDFTimeIntegratorConstants bdf(2, false);
  ExtrapolationConstants     extra(2, false);
  bdf.update(2, false, {dt, dt});
  extra.update(2, false, {dt, dt});

  auto const network = create(), restarted = create();
  auto const advance = [&](VascularNetwork & net, unsigned int const step) {
    net.prepare_time_step(step * dt, (step + 1) * dt, bdf, extra);
    std::vector<double> const Q = flow_rates((step + 1) * dt, 2);
    net.update_trial_flow_rates(Q);
    net.commit_time_step(Q, (step + 1) * dt, bdf);
  };

  for(unsigned int step = 0; step < 5; ++step)
    advance(*network, step);

  JsonMetadata state;
  network->write_restart_state(state);
  restarted->read_restart_state(JsonMetadata::from_string(state.to_string()));
  for(unsigned int step = 5; step < 10; ++step)
  {
    advance(*network, step);
    advance(*restarted, step);
  }

  std::cout << "Restart, " << (time_integration == NetworkTimeIntegration::BDF ? "BDF2" : "SDIRK2")
            << ", identical results: "
            << (network->get_node_pressures() == restarted->get_node_pressures() and
                    network->get_element_flow_rates() == restarted->get_element_flow_rates() ?
                  "yes" :
                  "NO")
            << std::endl;
}

void
test_tableau_warnings()
{
  for(auto const & [name, scheme] :
      std::vector<std::pair<std::string, RungeKuttaScheme>>{{"Euler",
                                                             RungeKuttaScheme::ExplicitEuler1},
                                                            {"Heun", RungeKuttaScheme::Heun2},
                                                            {"SSPRK3", RungeKuttaScheme::SSPRK3},
                                                            {"RK4", RungeKuttaScheme::ClassicalRK4},
                                                            {"SDIRK2", RungeKuttaScheme::SDIRK2}})
  {
    std::cout << "Warnings for " << name << " and an RLCR model:" << std::endl;
    create_network(create_rlcr(0.1), WindkesselCouplingMode::Implicit, scheme, 2);
  }
}

int
main(int argc, char ** argv)
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    test_rcr();
    test_convergence();

    std::cout << "Two connected ports:" << std::endl;
    test_two_ports("R, C", create_two_ports(R1, 0.0, C, 0.0));
    test_two_ports("R, L, C", create_two_ports(R1, 0.1, C, 0.05));
    test_two_ports("only R", create_two_ports(R1, 0.0, 0.0, 0.0));
    test_two_ports("R, L at the end", create_two_ports(R1, 0.0, 0.0, 0.05));
    test_two_ports("R, L in all elements", create_two_ports(R1, 0.1, 0.0, 0.05));
    test_two_ports("only L at the ports", create_two_ports(0.0, 0.1, 0.0, 0.05));

    test_restart(NetworkTimeIntegration::RungeKutta);
    test_restart(NetworkTimeIntegration::BDF);
    test_tableau_warnings();
  }
  catch(std::exception const & exc)
  {
    std::cerr << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
