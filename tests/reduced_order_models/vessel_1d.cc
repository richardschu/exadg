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

// Networks with 1D elements, driven by given flow rates at the port:
//  - nonlinear wave in one vessel: order of convergence in space against the exact
//    solution
//  - state of rest of a network with vessels, 0D elements, and a loop
//  - Jacobian against finite differences of single unknowns
//  - explicit and implicit Runge-Kutta schemes, balance of the volume
//  - vessel that is split into two vessels
//  - reflection at a bifurcation and at a resistance against linear theory
//  - damping of a wave by friction against linear theory

// C/C++
#include <cmath>
#include <complex>
#include <functional>
#include <iostream>

// deal.II
#include <deal.II/base/numbers.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_operator.h>

using namespace ExaDG;
using namespace ExaDG::IncNS;

using VectorType = ODESystem::VectorType;

// data of a large artery
double const rho = 1050., radius = 0.01, thickness = 1.5e-3, modulus = 4.e5;
double const pi = dealii::numbers::PI;

double
wave_speed(double const r = radius, double const E = modulus)
{
  return std::sqrt(2. * E * thickness / (3. * rho * r));
}

double
impedance(double const r = radius, double const E = modulus)
{
  return rho * wave_speed(r, E) / (pi * r * r);
}

NetworkElement
create_vessel(unsigned int const start,
              unsigned int const end,
              double const       length,
              unsigned int const degree,
              unsigned int const n_elements,
              double const       r = radius,
              double const       E = modulus)
{
  NetworkElement element;
  element.type           = NetworkElementType::OneD;
  element.start          = start;
  element.end            = end;
  element.radius_start   = r;
  element.radius_end     = r;
  element.length         = length;
  element.wall_thickness = thickness;
  element.youngs_modulus = E;
  element.degree         = degree;
  element.n_elements     = n_elements;
  return element;
}

NetworkElement
create_0d_element(unsigned int const start,
                  unsigned int const end,
                  double const       resistance,
                  double const       compliance_start = 0.0,
                  double const       inductance       = 0.0)
{
  NetworkElement element;
  element.start            = start;
  element.end              = end;
  element.radius_start     = radius;
  element.radius_end       = radius;
  element.length           = 0.0;
  element.resistance       = resistance;
  element.inductance       = inductance;
  element.compliance_start = compliance_start;
  element.compliance_end   = 0.0;
  return element;
}

NetworkGraph
create_network(unsigned int const n_nodes, std::vector<NetworkElement> const & elements)
{
  NetworkGraph network;
  network.nodes.resize(n_nodes);
  network.nodes[0].type             = NetworkNodeType::Port;
  network.nodes[0].port_boundary_id = 1;
  network.nodes[n_nodes - 1].type   = NetworkNodeType::PrescribedPressure;
  network.elements                  = elements;
  return network;
}

/*
 * Network that is integrated in time with a given flow rate at the port.
 */
struct Simulation
{
  Simulation(NetworkGraph                              network,
             NetworkFluidData const &                  fluid,
             std::function<double(double const)> const flow_rate_in,
             RungeKuttaScheme const                    scheme = RungeKuttaScheme::ClassicalRK4)
    : flow_rate(flow_rate_in)
  {
    check_network(network, fluid, false).throw_if_errors(std::cout);
    complete_network_data(network, fluid);
    ode         = std::make_shared<NetworkOperator>(network, fluid);
    runge_kutta = create_runge_kutta(ButcherTableau(scheme));
    ode->compute_initial_solution(y, {flow_rate(0.0)});
  }

  void
  advance(double const dt, unsigned int const n_steps)
  {
    for(unsigned int i = 0; i < n_steps; ++i)
    {
      ode->set_port_flow_rates(time, {flow_rate(time)}, time + dt, {flow_rate(time + dt)});
      runge_kutta->advance(*ode, y, time, time + dt);
      time += dt;
    }
  }

  void
  compute_output()
  {
    ode->compute_output(pressures, flow_rates, flow_rates_end, y, {flow_rate(time)}, {0.0});
    vessels = ode->compute_vessel_output(y);
    volume  = ode->compute_stored_volume(pressures, y);
  }

  std::function<double(double const)> flow_rate;
  std::shared_ptr<NetworkOperator>    ode;
  std::shared_ptr<RungeKuttaBase>     runge_kutta;
  VectorType                          y;
  double                              time = 0.0;

  std::vector<double>       pressures, flow_rates, flow_rates_end;
  std::vector<VesselOutput> vessels;
  double                    volume = 0.0;
};

void
check(std::string const & name, double const value, double const lower, double const upper)
{
  std::cout << "  " << name << ": ";
  if(value >= lower and value <= upper)
    std::cout << "yes" << std::endl;
  else
    std::cout << "NO (" << value << ")" << std::endl;
}

/*
 * Wave that travels into a vessel at rest without friction. U - 4 c is constant, and
 * the state is constant along lines with the slope U + c.
 */
double
compute_error_of_nonlinear_wave(unsigned int const degree, unsigned int const n_elements)
{
  double const c_0 = wave_speed(), A_0 = pi * radius * radius;

  auto const speed = [&](double const t) {
    double const s = (t - 0.1) / 0.02;
    return c_0 + 0.2 * std::exp(-s * s);
  };
  // c^4 is proportional to A
  auto const area = [&](double const c) { return A_0 * std::pow(c / c_0, 4); };

  NetworkFluidData fluid;
  fluid.density             = rho;
  fluid.viscosity           = 0.0;
  fluid.momentum_correction = 1.0;

  Simulation simulation(create_network(3,
                                       {create_vessel(0, 1, 1.0, degree, n_elements),
                                        create_0d_element(1, 2, impedance())}),
                        fluid,
                        [&](double const t) { return area(speed(t)) * 4. * (speed(t) - c_0); });
  simulation.advance(5.e-5, 3200);
  simulation.compute_output();

  VesselOutput const & vessel = simulation.vessels[0];

  double error = 0.0;
  for(unsigned int i = 0; i < vessel.coordinates.size(); ++i)
  {
    // time at which the state has entered the vessel
    double const x = vessel.coordinates[i], t = simulation.time;
    double       a = t - x / c_0, b = t;
    for(unsigned int iter = 0; iter < 60; ++iter)
    {
      double const s                                     = 0.5 * (a + b);
      ((5. * speed(s) - 4. * c_0) * (t - s) > x ? a : b) = s;
    }
    double const difference = vessel.areas[i] / area(speed(a)) - 1.;
    error += difference * difference / vessel.coordinates.size();
  }
  return std::sqrt(error);
}

double
pulse(double const t, double const width)
{
  double const s = t / width - 5.;
  return std::exp(-s * s);
}

/*
 * Network with a vessel of varying radius and wall thickness.
 */
NetworkGraph
create_tapered_network(unsigned int const degree,
                       unsigned int const n_elements,
                       double const       end_pressure)
{
  NetworkElement vessel     = create_vessel(0, 1, 0.5, degree, n_elements);
  vessel.radius_end         = 0.6 * radius;
  vessel.wall_thickness_end = 0.8 * thickness;

  NetworkGraph network = create_network(3, {vessel, create_0d_element(1, 2, impedance())});
  for(NetworkNode & node : network.nodes)
    node.pressure = end_pressure;
  return network;
}

/*
 * Pressure at the start of a vessel for a constant flow rate, given the pressure at its
 * end. Integrates the momentum equation
 *
 *   d/dx (alpha Q^2 / A) + A / rho dP/dx = - K Q / A
 *
 * with A = A(P,x) by the classical Runge-Kutta method.
 */
double
compute_pressure_at_start(NetworkElement const &   element,
                          NetworkFluidData const & fluid,
                          double const             pressure_end,
                          double const             flow_rate)
{
  double const alpha = (fluid.profile_exponent + 2.) / (fluid.profile_exponent + 1.);
  double const K     = 2. * pi * (fluid.profile_exponent + 2.) * fluid.viscosity / rho;

  auto const derivative = [&](double const x, double const pressure) {
    auto const area = [&](double const x, double const p) {
      return TubeLaw(element, rho, x / element.length).area(p);
    };
    double const A     = area(x, pressure);
    double const dA_dx = (area(x + 1.e-5, pressure) - area(x - 1.e-5, pressure)) / 2.e-5;
    double const dA_dp = (area(x, pressure + 1.) - area(x, pressure - 1.)) / 2.;
    double const u     = flow_rate / A;
    return (alpha * u * u * dA_dx - K * u) / (A / rho - alpha * u * u * dA_dp);
  };

  unsigned int constexpr n_steps = 200;
  double const h                 = -element.length / n_steps;
  double       pressure          = pressure_end;
  for(unsigned int i = 0; i < n_steps; ++i)
  {
    double const x   = element.length + i * h;
    double const k_1 = derivative(x, pressure);
    double const k_2 = derivative(x + 0.5 * h, pressure + 0.5 * h * k_1);
    double const k_3 = derivative(x + 0.5 * h, pressure + 0.5 * h * k_2);
    double const k_4 = derivative(x + h, pressure + h * k_3);
    pressure += h / 6. * (k_1 + 2. * k_2 + 2. * k_3 + k_4);
  }
  return pressure;
}

/*
 * Pressures of a pulse in a vessel with varying radius at fixed points.
 */
std::vector<double>
compute_pulse_in_tapered_vessel(unsigned int const degree, unsigned int const n_elements)
{
  NetworkFluidData fluid;
  fluid.density   = rho;
  fluid.viscosity = 4.e-3;

  Simulation simulation(create_tapered_network(degree, n_elements, 1.e3),
                        fluid,
                        [](double const t) { return 2.e-4 * pulse(t, 0.015); });
  simulation.advance(5.e-5, 2400);
  simulation.compute_output();

  // both ends of all elements of the coarsest discretization
  std::vector<double>  pressures;
  VesselOutput const & vessel = simulation.vessels[0];
  unsigned int const   ratio  = n_elements / 8;
  for(unsigned int e = 0; e < 8; ++e)
    pressures.push_back(vessel.pressures[e * ratio * (degree + 1)]);
  return pressures;
}

int
main()
{
  try
  {
    NetworkFluidData fluid;
    fluid.density          = rho;
    fluid.viscosity        = 4.e-3;
    fluid.profile_exponent = 9.;

    std::cout << "Nonlinear wave, order of convergence degree + 1" << std::endl;
    for(unsigned int const degree : {1, 2, 3})
    {
      double const coarse = compute_error_of_nonlinear_wave(degree, 32);
      double const fine   = compute_error_of_nonlinear_wave(degree, 64);
      check("degree " + std::to_string(degree),
            std::log2(coarse / fine),
            degree + 0.75,
            degree + 1.5);
    }

    // Vessels 0-1, 1-2, 1-3, 2-4, 3-4 with a loop, 0D elements at the end. Node 5 has a
    // compliance.
    auto const create_large_network = [&](double const end_pressure) {
      NetworkGraph network = create_network(7,
                                            {create_vessel(0, 1, 0.1, 2, 3),
                                             create_vessel(1, 2, 0.07, 2, 2, 0.008),
                                             create_vessel(1, 3, 0.05, 3, 2, 0.007),
                                             create_vessel(2, 4, 0.08, 2, 2, 0.008),
                                             create_vessel(3, 4, 0.06, 1, 4, 0.007),
                                             create_0d_element(4, 5, 0.5 * impedance(), 0.0, 1.e4),
                                             create_0d_element(3, 5, 2. * impedance()),
                                             create_0d_element(5, 6, 10. * impedance(), 1.e-9)});
      for(NetworkNode & node : network.nodes)
        node.pressure = end_pressure;
      for(NetworkElement & element : network.elements)
        element.reference_pressure = 1.e4;
      return network;
    };

    std::cout << "Large network" << std::endl;
    {
      Simulation simulation(create_large_network(1.3e4), fluid, [](double const) { return 0.0; });
      simulation.advance(1.e-3, 100);
      simulation.compute_output();
      double difference = 0.0;
      for(double const pressure : simulation.pressures)
        difference = std::max(difference, std::abs(pressure / 1.3e4 - 1.));
      for(double const flow_rate : simulation.flow_rates)
        difference = std::max(difference, std::abs(flow_rate) * impedance() / 1.3e4);
      check("state of rest", difference, 0.0, 1.e-11);
    }

    std::vector<std::vector<double>> results;
    for(RungeKuttaScheme const scheme :
        {RungeKuttaScheme::ClassicalRK4, RungeKuttaScheme::RadauIIA5})
    {
      Simulation simulation(
        create_large_network(1.e4),
        fluid,
        [](double const t) { return 1.e-4 * pulse(t, 0.01); },
        scheme);
      simulation.compute_output();
      double const volume_start = simulation.volume;
      double       volume       = 0.0;

      // volume balance with the trapezoidal rule
      for(unsigned int i = 0; i < 80; ++i)
      {
        double const rate = simulation.flow_rates[0] - simulation.flow_rates[7];
        simulation.advance(1.e-3, 1);
        simulation.compute_output();
        volume += 0.5e-3 * (rate + simulation.flow_rates[0] - simulation.flow_rates[7]);
      }
      check("volume balance",
            std::abs(simulation.volume - volume_start - volume) / volume,
            0.,
            1.e-4);
      results.push_back(simulation.pressures);
      results.back().push_back(simulation.flow_rates_end[1] * impedance());

      double sum = 0.0;
      sum += simulation.flow_rates_end[0] - simulation.flow_rates[1] - simulation.flow_rates[2];
      sum += simulation.flow_rates_end[2] - simulation.flow_rates[4] - simulation.flow_rates[6];
      check("balance at the nodes", std::abs(sum) / 1.e-4, 0.0, 1.e-10);

      if(results.size() == 1)
      {
        // Jacobian, exact pattern and values
        NetworkOperator const &             ode = *simulation.ode;
        std::vector<ODESystem::MatrixEntry> entries;
        ode.compute_jacobian(entries, simulation.y, simulation.time);
        dealii::FullMatrix<double> matrix(ode.size(), ode.size()), reference(matrix);
        for(auto const & entry : entries)
          matrix(entry.row, entry.column) += entry.value;
        for(unsigned int j = 0; j < ode.size(); ++j)
        {
          VectorType plus(simulation.y), minus(simulation.y), f_plus(ode.size()),
            f_minus(ode.size());
          double const h = 1.e-6 * ode.get_scale(j);
          plus[j] += h;
          minus[j] -= h;
          ode.evaluate(f_plus, plus, simulation.time);
          ode.evaluate(f_minus, minus, simulation.time);
          for(unsigned int i = 0; i < ode.size(); ++i)
            reference(i, j) = (f_plus[i] - f_minus[i]) / (plus[j] - minus[j]);
        }
        double difference = 0.0, maximum = 0.0;
        for(unsigned int i = 0; i < ode.size(); ++i)
          for(unsigned int j = 0; j < ode.size(); ++j)
          {
            double const factor = ode.get_scale(j) / ode.get_scale(i);
            difference = std::max(difference, factor * std::abs(matrix(i, j) - reference(i, j)));
            maximum    = std::max(maximum, factor * std::abs(reference(i, j)));
          }
        check("Jacobian", difference / maximum, 0.0, 1.e-5);
      }
    }
    double difference = 0.0;
    for(unsigned int i = 0; i < results[0].size(); ++i)
      difference = std::max(difference, std::abs(results[0][i] / results[1][i] - 1.));
    check("explicit and implicit scheme agree", difference, 0.0, 1.e-4);

    std::cout << "Junctions" << std::endl;
    {
      auto const flow_rate = [](double const t) { return 2.e-4 * pulse(t, 0.01); };
      Simulation one(create_network(3,
                                    {create_vessel(0, 1, 0.8, 3, 32),
                                     create_0d_element(1, 2, 3. * impedance())}),
                     fluid,
                     flow_rate);
      Simulation two(create_network(4,
                                    {create_vessel(0, 1, 0.3, 3, 12),
                                     create_vessel(1, 2, 0.5, 3, 20),
                                     create_0d_element(2, 3, 3. * impedance())}),
                     fluid,
                     flow_rate);
      double     maximum = 0.0, error = 0.0;
      for(unsigned int i = 0; i < 40; ++i)
      {
        for(Simulation * const simulation : {&one, &two})
        {
          simulation->advance(5.e-3, 1);
          simulation->compute_output();
        }
        maximum = std::max(maximum, std::abs(one.pressures[0]));
        error   = std::max(error, std::abs(one.pressures[0] - two.pressures[0]));
        error   = std::max(error, std::abs(one.pressures[1] - two.pressures[2]));
      }
      check("vessel split into two", error / maximum, 0.0, 1.e-4);
    }

    // Small amplitude, no friction. The pressure at the port is Z Q for the incoming wave.
    // The reflected wave arrives at 2 L / c and is reflected again at the port, such that
    // its amplitude is twice the reflection coefficient.
    {
      NetworkFluidData inviscid = fluid;
      inviscid.viscosity        = 0.0;
      double const amplitude    = 1.e-8;
      auto const   flow_rate    = [&](double const t) { return amplitude * pulse(t, 0.005); };
      double const length = 0.5, r_1 = 0.008, r_2 = 0.006;

      auto const measure = [&](NetworkGraph const & network) {
        Simulation simulation(network, inviscid, flow_rate);
        simulation.advance((2. * length / wave_speed() + 0.025) / 1600., 1600);
        simulation.compute_output();
        return simulation.pressures[0] / (2. * impedance() * amplitude);
      };

      double const Y_0 = 1. / impedance(), Y_1 = 1. / impedance(r_1), Y_2 = 1. / impedance(r_2);
      double const bifurcation = measure(create_network(5,
                                                        {create_vessel(0, 1, length, 3, 40),
                                                         create_vessel(1, 2, 1.0, 3, 40, r_1),
                                                         create_vessel(1, 3, 1.0, 3, 40, r_2),
                                                         create_0d_element(2, 4, 1. / Y_1),
                                                         create_0d_element(3, 4, 1. / Y_2)}));
      check("reflection at a bifurcation",
            std::abs(bifurcation - (Y_0 - Y_1 - Y_2) / (Y_0 + Y_1 + Y_2)),
            0.0,
            1.e-3);
      double const resistance = measure(create_network(
        3, {create_vessel(0, 1, length, 3, 40), create_0d_element(1, 2, 3. * impedance())}));
      check("reflection at a resistance", std::abs(resistance - 0.5), 0.0, 1.e-3);
      double const matched = measure(
        create_network(3,
                       {create_vessel(0, 1, length, 3, 40), create_0d_element(1, 2, impedance())}));
      check("no reflection", std::abs(matched), 0.0, 1.e-4);
    }

    // Periodic flow rate of small amplitude, 1D vessel with matched impedance at its end:
    // P / Q at the port is the complex impedance of the linear equations
    std::cout << "Varying radius and wall thickness" << std::endl;
    {
      Simulation rest(create_tapered_network(3, 5, 1.3e4), fluid, [](double const) { return 0.0; });
      rest.advance(1.e-3, 100);
      rest.compute_output();
      double difference = 0.0;
      for(double const pressure : rest.vessels[0].pressures)
        difference = std::max(difference, std::abs(pressure / 1.3e4 - 1.));
      for(double const flow_rate : rest.vessels[0].flow_rates)
        difference = std::max(difference, std::abs(flow_rate) * impedance() / 1.3e4);
      check("state of rest", difference, 0.0, 1.e-11);

      double const       flow_rate = 2.e-4;
      NetworkGraph const network   = create_tapered_network(3, 8, 0.0);
      Simulation         steady(
        network, fluid, [&](double const) { return flow_rate; }, RungeKuttaScheme::ImplicitEuler1);
      steady.advance(0.1, 100);
      steady.compute_output();
      double const pressure_end = flow_rate * impedance();
      double const reference =
        compute_pressure_at_start(network.elements[0], fluid, pressure_end, flow_rate);
      check("constant flow rate",
            std::abs((steady.pressures[0] - reference) / (reference - pressure_end)),
            0.0,
            1.e-4);

      std::vector<double> const pulse_reference = compute_pulse_in_tapered_vessel(5, 64);
      for(unsigned int const degree : {2, 3})
      {
        std::vector<double> errors(2, 0.0);
        for(unsigned int i = 0; i < 2; ++i)
        {
          std::vector<double> const result = compute_pulse_in_tapered_vessel(degree, 32 << i);
          for(unsigned int j = 0; j < result.size(); ++j)
            errors[i] += std::pow(result[j] - pulse_reference[j], 2);
        }
        check("order of convergence, degree " + std::to_string(degree),
              0.5 * std::log2(errors[0] / errors[1]),
              degree + 0.75,
              2. * degree + 1.5);
      }
    }

    std::cout << "Friction" << std::endl;
    {
      double const               frequency = 2. * pi * 5., amplitude = 1.e-8, length = 2.0;
      double const               area = pi * radius * radius, c = wave_speed();
      std::complex<double> const i(0.0, 1.0);
      double const resistance           = 2. * 11. * fluid.viscosity / (pi * std::pow(radius, 4));
      double const inductance           = rho / area;
      double const compliance           = area / (rho * c * c);
      std::complex<double> const series = resistance + i * frequency * inductance;
      std::complex<double> const Z      = std::sqrt(series / (i * frequency * compliance));
      std::complex<double> const propagation = std::sqrt(series * i * frequency * compliance);
      double const               R_end       = impedance();
      std::complex<double> const gamma =
        (R_end - Z) / (R_end + Z) * std::exp(-2. * propagation * length);
      std::complex<double> const input = Z * (1. + gamma) / (1. - gamma);

      Simulation simulation(
        create_network(3, {create_vessel(0, 1, length, 3, 20), create_0d_element(1, 2, R_end)}),
        fluid,
        [&](double const t) { return amplitude * std::sin(frequency * t); });
      // 25 periods, then the Fourier coefficient of one period
      simulation.advance(1.e-3, 5000);
      std::complex<double> coefficient = 0.0;
      for(unsigned int step = 0; step < 200; ++step)
      {
        simulation.compute_output();
        coefficient +=
          simulation.pressures[0] * std::exp(-i * frequency * simulation.time) * 2. / 200. * i;
        simulation.advance(1.e-3, 1);
      }
      check("input impedance", std::abs(coefficient / amplitude / input - 1.), 0.0, 1.e-3);
    }
  }
  catch(std::exception const & exc)
  {
    std::cerr << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
