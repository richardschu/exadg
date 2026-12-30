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

// Networks of 0D elements at the outlets of a 2D channel, for all four solvers of
// the incompressible Navier-Stokes equations:
//  - RCR model as network: same results as the implicit Windkessel model
//  - explicit coupling: the difference to implicit coupling is of second order
//  - two outlets that are connected by the network: the flow rates add up to the
//    one of the inlet, and the 3D domain and the network use the same pressures
//  - restart: same results and same time series as without restart
//  - implicit coupling to networks with a large resistance is stable
// Dual splitting is also tested with the correction for the flow rate change of the
// viscous step, which reduces the difference between the pressures of the 3D domain
// and the network from first to second order in time. Dual splitting and consistent
// splitting are also tested with iterations of the divergence correction.
//
// The same network with 1D elements instead of the resistances R1: the pressure at one
// outlet is the one of the network alone with the flow rate of the inlet, and the
// difference between the pressures is small, since the network is nonlinear.

// C/C++
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>

// deal.II
#include <deal.II/base/conditional_ostream.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/vascular_network.h>
#include <exadg/incompressible_navier_stokes/user_interface/windkessel_model.h>

#include "channel_with_outlets.h"

using namespace ExaDG;
using namespace ExaDG::IncNS;

double const density = 1.0, R1 = 2.0, R2 = 8.0, C = 0.2, p_end = 1.0, p_initial = 2.0;

struct Setup
{
  std::string            name;
  TemporalDiscretization solver;
  bool                   correction; // for the flow rate change of the viscous step
  bool                   divergence; // correction of the divergence error
  bool                   vessels;    // 1D elements at the ports

  double                 resistance       = R1;
  unsigned int           n_refinements    = 0;
  NetworkTimeIntegration time_integration = NetworkTimeIntegration::RungeKutta;
  unsigned int           n_iterations     = 0; // of the divergence correction
};

void
set_iterations(Parameters & param, Setup const & setup)
{
  param.divergence_correction_iterations.min_iter = setup.n_iterations;
  param.divergence_correction_iterations.max_iter = setup.n_iterations;
  param.divergence_correction_iterations.rel_tol  = 1.e10;
}

struct Result
{
  std::vector<double> flow_rates;
  std::vector<double> pressures;
  // difference between the pressure of the 3D domain and the network: maximum of all
  // time steps and value of the last time step
  double defect      = 0.0;
  double defect_last = 0.0;
};

/*
 * RCR models: one resistance R1 from each port to the junction with compliance C,
 * and one resistance R2 to the end. Alternatively, 1D elements replace the resistances R1.
 */
NetworkGraph
create_graph(unsigned int const n_ports, bool const vessels, double const resistance = R1)
{
  NetworkGraph network;
  auto const   add_element = [&](unsigned int start, unsigned int end, double R, double C_end) {
    NetworkElement element;
    element.start        = start;
    element.end          = end;
    element.radius_start = element.radius_end = 0.25;
    element.length                            = 0.0;
    element.resistance                        = R;
    element.inductance                        = 0.0;
    element.compliance_start                  = 0.0;
    element.compliance_end                    = C_end;
    if(vessels and start < n_ports)
    {
      // wave speed 10 (1 + start)
      element.type           = NetworkElementType::OneD;
      element.radius_start   = 0.5;
      element.radius_end     = 0.5;
      element.length         = 1.0;
      element.wall_thickness = 0.05;
      element.youngs_modulus = 1500.0 * (1.0 + start) * (1.0 + start);
      element.degree         = 2;
      element.n_elements     = 4;
    }
    network.elements.push_back(element);
  };

  network.nodes.resize(n_ports + 2);
  for(unsigned int p = 0; p < n_ports; ++p)
  {
    network.nodes[p].type             = NetworkNodeType::Port;
    network.nodes[p].port_boundary_id = 2 + p;
    network.nodes[p].position = dealii::Point<3>(2.0, n_ports == 1 ? 0.0 : 0.25 - 0.5 * p, 0.0);
    add_element(p, n_ports, (1.0 + p) * resistance, C / n_ports);
  }
  network.nodes[n_ports].pressure     = p_initial;
  network.nodes[n_ports + 1].type     = NetworkNodeType::PrescribedPressure;
  network.nodes[n_ports + 1].pressure = p_end;
  network.nodes[n_ports].position     = dealii::Point<3>(2.5, 0.0, 0.0);
  network.nodes[n_ports + 1].position = dealii::Point<3>(3.0, 0.0, 0.0);
  add_element(n_ports, n_ports + 1, R2, 0.0);
  if(vessels)
  {
    network.elements.back().compliance_start = C;
    for(unsigned int p = 0; p < n_ports; ++p)
      network.nodes[p].pressure = p_initial;
  }
  return network;
}

Result
run_network(MPI_Comm const &             mpi_comm,
            Setup const &                setup,
            WindkesselCouplingMode const mode,
            RungeKuttaScheme const       scheme,
            unsigned int const           n_ports,
            double const                 dt,
            unsigned int const           n_steps,
            RestartData const * const    restart_data         = nullptr,
            bool const                   restarted_simulation = false)
{
  VascularNetworkData data;
  data.fluid.density    = density;
  data.coupling_mode    = mode;
  data.tableau          = ButcherTableau(scheme);
  data.time_integration = setup.time_integration;

  // Output in the simulations that test the restart
  if(restart_data != nullptr)
  {
    data.output.time_control_data.is_active        = true;
    data.output.time_control_data.start_time       = 0.0;
    data.output.time_control_data.trigger_interval = dt;
    data.output.directory                          = "./";
    data.output.filename                           = "network";
  }

  std::shared_ptr<VascularNetwork> network;
  {
    ScopedCoutSilence silence;
    network =
      std::make_shared<VascularNetwork>(create_graph(n_ports, setup.vessels, setup.resistance),
                                        data,
                                        mpi_comm);
  }

  double rms_defect = 0.0;
  run_channel(
    mpi_comm,
    setup.solver,
    density,
    n_ports,
    [&](BoundaryDescriptor<2> & boundary_descriptor) {
      set_vascular_network(boundary_descriptor, network);
    },
    [&]() { rms_defect = network->get_rms_committed_port_law_defect_pa(); },
    dt,
    n_steps,
    2,
    FormulationPressureGradientTerm::Weak,
    restart_data,
    restarted_simulation,
    setup.correction,
    setup.divergence,
    Device::CPU,
    setup.n_refinements,
    [&](Parameters & param) { set_iterations(param, setup); });

  double const rms_defect_end = network->get_rms_committed_port_law_defect_pa();
  return {network->get_port_flow_rates(),
          network->get_port_pressures(),
          network->get_max_committed_port_law_defect_pa(),
          std::sqrt(std::max(0.0,
                             n_steps * rms_defect_end * rms_defect_end -
                               (n_steps - 1.0) * rms_defect * rms_defect))};
}

Result
run_windkessel(MPI_Comm const &   mpi_comm,
               Setup const &      setup,
               double const       dt,
               unsigned int const n_steps)
{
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
  auto const windkessel   = std::make_shared<WindkesselBoundary>(param);

  run_channel(
    mpi_comm,
    setup.solver,
    density,
    1,
    [&](BoundaryDescriptor<2> & boundary_descriptor) {
      boundary_descriptor.pressure->insert_windkessel_bc(windkessel);
    },
    []() {},
    dt,
    n_steps,
    2,
    FormulationPressureGradientTerm::Weak,
    nullptr,
    false,
    setup.correction,
    setup.divergence,
    Device::CPU,
    0,
    [&](Parameters & param) { set_iterations(param, setup); });

  return {{windkessel->get_flow_rate()}, {windkessel->get_pressure()}};
}

/*
 * Network alone with one port and the flow rate of the inlet.
 */
double
compute_pressure_of_network(double const dt, unsigned int const n_steps)
{
  NetworkGraph     graph = create_graph(1, true);
  NetworkFluidData fluid;
  fluid.density = density;
  complete_network_data(graph, fluid);
  NetworkOperator        network(graph, fluid);
  auto const             runge_kutta = create_runge_kutta(ButcherTableau(RungeKuttaScheme::SDIRK2));
  dealii::Vector<double> y;
  network.compute_initial_solution(y, {inflow_rate(0.0)});
  for(unsigned int i = 0; i < n_steps; ++i)
  {
    network.set_port_flow_rates(i * dt,
                                {inflow_rate(i * dt)},
                                (i + 1) * dt,
                                {inflow_rate((i + 1) * dt)});
    runge_kutta->advance(network, y, i * dt, (i + 1) * dt);
  }
  std::vector<double> pressures, flow_rates, flow_rates_end;
  network.compute_output(
    pressures, flow_rates, flow_rates_end, y, {inflow_rate(n_steps * dt)}, {0.0});
  return pressures[0];
}

/*
 * All values of the time series, without the header.
 */
std::vector<double>
read_time_series()
{
  std::ifstream       file("network.csv");
  std::string         line, value;
  std::vector<double> values;
  std::getline(file, line);
  while(std::getline(file, line))
  {
    std::istringstream stream(line);
    while(std::getline(stream, value, ','))
      values.push_back(std::stod(value));
  }
  return values;
}

int
main(int argc, char ** argv)
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    MPI_Comm const             comm = MPI_COMM_WORLD;
    dealii::ConditionalOStream pcout(std::cout,
                                     dealii::Utilities::MPI::this_mpi_process(comm) == 0);

    auto const check = [&](std::string const & name, double const value, double const tolerance) {
      pcout << ", " << name << ": ";
      if(value < tolerance)
        pcout << "yes";
      else
        pcout << "NO (" << value << ")";
    };

    auto const implicit = WindkesselCouplingMode::Implicit;
    auto const expl     = WindkesselCouplingMode::Explicit;

    for(Setup const & setup : std::vector<Setup>{
          {"coupled", TemporalDiscretization::BDFCoupledSolution, false, false, false},
          {"consistent splitting",
           TemporalDiscretization::BDFConsistentSplitting,
           false,
           false,
           false},
          {"pressure correction",
           TemporalDiscretization::BDFPressureCorrection,
           false,
           false,
           false},
          {"dual splitting", TemporalDiscretization::BDFDualSplitting, false, false, false},
          {"dual splitting with correction",
           TemporalDiscretization::BDFDualSplitting,
           true,
           false,
           false},
          {"consistent splitting, divergence corrected",
           TemporalDiscretization::BDFConsistentSplitting,
           false,
           true,
           false},
          {"dual splitting, divergence corrected",
           TemporalDiscretization::BDFDualSplitting,
           true,
           true,
           false},
          {"coupled, 1D", TemporalDiscretization::BDFCoupledSolution, false, false, true},
          {"pressure correction, 1D",
           TemporalDiscretization::BDFPressureCorrection,
           false,
           false,
           true},
          {"consistent splitting, divergence corrected, 1D",
           TemporalDiscretization::BDFConsistentSplitting,
           false,
           true,
           true},
          {"dual splitting, divergence corrected, 1D",
           TemporalDiscretization::BDFDualSplitting,
           true,
           true,
           true},
          {"consistent splitting, two iterations",
           TemporalDiscretization::BDFConsistentSplitting,
           false,
           true,
           false,
           R1,
           0,
           NetworkTimeIntegration::RungeKutta,
           2},
          {"dual splitting, two iterations",
           TemporalDiscretization::BDFDualSplitting,
           true,
           true,
           false,
           R1,
           0,
           NetworkTimeIntegration::RungeKutta,
           2},
          {"consistent splitting, two iterations, 1D",
           TemporalDiscretization::BDFConsistentSplitting,
           false,
           true,
           true,
           R1,
           0,
           NetworkTimeIntegration::RungeKutta,
           2},
          {"dual splitting, two iterations, 1D",
           TemporalDiscretization::BDFDualSplitting,
           true,
           true,
           true,
           R1,
           0,
           NetworkTimeIntegration::RungeKutta,
           2}})
    {
      pcout << setup.name;

      double const       dt        = 0.04;
      unsigned int const n_steps   = 5;
      bool const is_dual_splitting = setup.solver == TemporalDiscretization::BDFDualSplitting;

      auto const run = [&](WindkesselCouplingMode const mode,
                           RungeKuttaScheme const       scheme,
                           unsigned int const           n_ports,
                           unsigned int const           factor) {
        return run_network(comm, setup, mode, scheme, n_ports, dt / factor, factor * n_steps);
      };

      if(setup.vessels)
      {
        // Pressure correction fulfills the balance of the mass only approximately
        double const reference = compute_pressure_of_network(dt, n_steps);
        double const pressure =
          density * run(implicit, RungeKuttaScheme::SDIRK2, 1, 1).pressures[0];
        check("same as network alone",
              std::abs(pressure / reference - 1.),
              setup.solver == TemporalDiscretization::BDFPressureCorrection ? 5.e-3 : 1.e-6);
      }
      else
      {
        Result const windkessel = run_windkessel(comm, setup, dt, n_steps);
        Result const network    = run(implicit, RungeKuttaScheme::Trapezoidal2, 1, 1);
        check("same as Windkessel model",
              std::abs(windkessel.pressures[0] - network.pressures[0]) +
                std::abs(windkessel.flow_rates[0] - network.flow_rates[0]),
              1.e-8);
      }

      std::vector<double> differences;
      // Waves in the 1D elements need smaller time steps
      for(unsigned int const factor :
          setup.vessels ? std::vector<unsigned int>{4, 8} : std::vector<unsigned int>{1, 2})
      {
        Result const a = run(implicit, RungeKuttaScheme::SDIRK2, 1, factor);
        Result const b = run(expl, RungeKuttaScheme::ClassicalRK4, 1, factor);
        differences.push_back(std::abs(a.pressures[0] - b.pressures[0]));
      }
      check("explicit coupling converges", differences[1] / differences[0], 0.35);

      Result const two = run(implicit, RungeKuttaScheme::SDIRK2, 2, 1);
      check("two outlets: flow rate",
            std::abs(two.flow_rates[0] + two.flow_rates[1] - inflow_rate(n_steps * dt)),
            setup.divergence ? 1.e-9 : 3.e-2);
      // The viscous step of dual splitting changes the velocity after the pressure has
      // been computed. This yields a difference proportional to the time step size, of
      // the same size as for a Windkessel model. The correction is not available in the
      // first time step, which has the largest difference then.
      if(not setup.vessels)
        check("same pressures", two.defect, is_dual_splitting or setup.divergence ? 0.15 : 1.e-8);
      if(setup.divergence)
      {
        // The corrections are not available in the first time step
        Result const two_fine = run(implicit, RungeKuttaScheme::SDIRK2, 2, 4);
        check("second order", two_fine.defect_last / two.defect_last, 0.15);
      }
      else if(is_dual_splitting or setup.vessels)
      {
        Result const two_half = run(implicit, RungeKuttaScheme::SDIRK2, 2, 2);
        check(is_dual_splitting and not setup.correction ? "first order" : "second order",
              two_half.defect_last / two.defect_last,
              is_dual_splitting and not setup.correction ? 0.6 : 0.35);
      }
      if(setup.divergence and not setup.vessels)
      {
        std::vector<Result> results;
        // The asymptotic range of dual splitting begins at smaller time step sizes.
        for(unsigned int const factor : {1, 2, 4})
          results.push_back(
            run(implicit, RungeKuttaScheme::SDIRK2, 2, (is_dual_splitting ? 4 : 2) * factor));
        auto const ratio = [&](std::vector<double> const Result::*values) {
          return std::abs(((results[2].*values)[0] - (results[1].*values)[0]) /
                          ((results[1].*values)[0] - (results[0].*values)[0]));
        };
        check("network pressure of second order", ratio(&Result::pressures), 0.35);
        check("flow split of second order", ratio(&Result::flow_rates), 0.35);
      }
      if(not setup.vessels)
        check("upper outlet has more flow", two.flow_rates[1] / two.flow_rates[0], 0.999);

      // Files are written after 6 of 10 time steps
      RestartData restart_data;
      restart_data.write_restart                  = true;
      restart_data.interval_time_steps            = 6;
      restart_data.directory                      = "./";
      restart_data.directory_coarse_triangulation = "./";
      restart_data.filename                       = "network_restart";
      restart_data.discretization_identical       = true;
      Result const continuous =
        run_network(comm, setup, implicit, RungeKuttaScheme::SDIRK2, 2, dt, 10, &restart_data);
      std::vector<double> const time_series = read_time_series();
      restart_data.write_restart            = false;
      Result const restarted                = run_network(
        comm, setup, implicit, RungeKuttaScheme::SDIRK2, 2, dt, 10, &restart_data, true);
      double difference = 0.0;
      for(unsigned int p = 0; p < 2; ++p)
        difference += std::abs(continuous.pressures[p] - restarted.pressures[p]) +
                      std::abs(continuous.flow_rates[p] - restarted.flow_rates[p]);
      check("restart", difference, 1.e-7);

      // 11 times with time, 4 values for each port, flow rate at the end, 2 volumes
      std::vector<double> const time_series_restarted = read_time_series();
      double                    difference_series     = 0.0;
      if(time_series.size() != 11 * 12 or time_series_restarted.size() != 11 * 12)
        difference_series = 1.e10;
      else
        for(unsigned int i = 0; i < time_series.size(); ++i)
          difference_series =
            std::max(difference_series, std::abs(time_series[i] - time_series_restarted[i]));
      check("time series after restart", difference_series, 1.e-7);

      std::ifstream file("network_network.pvd");
      std::string   line;
      unsigned int  n_files = 0;
      while(std::getline(file, line))
        n_files += line.find("<DataSet") != std::string::npos;
      check("all files in ParaView record", n_files == 11 ? 0.0 : 1.0, 0.5);
      pcout << std::endl;
    }

    // The resistances are far above the stability limit of explicit coupling
    // (dt * resistance * 2.5 / density < 4/3)
    pcout << "Large resistances, refined mesh, BDF scheme for the network, flow rates:"
          << std::endl;
    std::vector<double> flow_rates_coupled;
    for(Setup setup : std::vector<Setup>{
          {"coupled", TemporalDiscretization::BDFCoupledSolution, false, false, false},
          {"pressure correction",
           TemporalDiscretization::BDFPressureCorrection,
           false,
           false,
           false},
          {"consistent splitting",
           TemporalDiscretization::BDFConsistentSplitting,
           false,
           true,
           false},
          {"dual splitting", TemporalDiscretization::BDFDualSplitting, true, true, false}})
    {
      setup.resistance       = 1000.0;
      setup.n_refinements    = 1;
      setup.time_integration = NetworkTimeIntegration::BDF;
      std::vector<double> const flow_rates =
        run_network(comm, setup, implicit, RungeKuttaScheme::SDIRK2, 2, 0.02, 40).flow_rates;
      if(flow_rates_coupled.empty())
        flow_rates_coupled = flow_rates;

      double difference = 0.0;
      for(unsigned int p = 0; p < 2; ++p)
        difference = std::max(difference, std::abs(flow_rates[p] / flow_rates_coupled[p] - 1.0));
      pcout << "  " << setup.name;
      check("same as coupled solver", difference, 1.e-2);
      pcout << std::endl;
    }
  }
  catch(std::exception const & exc)
  {
    std::cerr << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
