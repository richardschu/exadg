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

/*
 * Compares a channel with two outlets that are coupled by a network of 1D and 0D elements on the
 * device with the one on the CPU. The coupling terms are applied on the CPU in both cases.
 */

// C/C++
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/vascular_network.h>

#include "../operators/channel_with_outlets.h"

namespace ExaDG
{
namespace
{
using namespace IncNS;

/*
 * One vessel from each outlet to a common junction, followed by a resistance and a compliance.
 */
NetworkGraph
create_graph()
{
  NetworkGraph network;
  network.nodes.resize(4);
  network.elements.resize(3);
  for(unsigned int p = 0; p < 2; ++p)
  {
    network.nodes[p].type             = NetworkNodeType::Port;
    network.nodes[p].port_boundary_id = 2 + p;
    network.nodes[p].position         = dealii::Point<3>(2.0, 0.25 - 0.5 * p, 0.0);

    // wave speed 10 (1 + p)
    NetworkElement & vessel = network.elements[p];
    vessel.type             = NetworkElementType::OneD;
    vessel.start            = p;
    vessel.end              = 2;
    vessel.radius_start     = 0.5;
    vessel.radius_end       = 0.5;
    vessel.length           = 1.0;
    vessel.wall_thickness   = 0.05;
    vessel.youngs_modulus   = 1500.0 * (1.0 + p) * (1.0 + p);
    vessel.degree           = 2;
    vessel.n_elements       = 4;
  }
  network.nodes[2].position = dealii::Point<3>(3.0, 0.0, 0.0);
  network.nodes[3].position = dealii::Point<3>(3.5, 0.0, 0.0);
  network.nodes[3].type     = NetworkNodeType::PrescribedPressure;

  NetworkElement & end = network.elements[2];
  end.start            = 2;
  end.end              = 3;
  end.radius_start     = 0.25;
  end.radius_end       = 0.25;
  end.resistance       = 5.0;
  end.inductance       = 0.0;
  end.compliance_start = 0.05;
  end.compliance_end   = 0.0;
  return network;
}

/*
 * Returns the flow rates and pressures at both outlets.
 */
std::vector<double>
run_network(TemporalDiscretization const temporal_discretization,
            WindkesselCouplingMode const coupling_mode,
            bool const                   correct_divergence_error,
            Device const                 device)
{
  VascularNetworkData data;
  data.fluid.density = 1.0;
  data.coupling_mode = coupling_mode;
  data.tableau       = ButcherTableau(RungeKuttaScheme::ClassicalRK4);

  std::shared_ptr<VascularNetwork> network;
  {
    ScopedCoutSilence silence;
    network = std::make_shared<VascularNetwork>(create_graph(), data, MPI_COMM_WORLD);
  }

  run_channel(
    MPI_COMM_WORLD,
    temporal_discretization,
    data.fluid.density,
    2,
    [&](BoundaryDescriptor<2> & boundary_descriptor) {
      set_vascular_network(boundary_descriptor, network);
    },
    []() {},
    0.01,
    5,
    2,
    FormulationPressureGradientTerm::Weak,
    nullptr,
    false,
    false,
    correct_divergence_error,
    device);

  std::vector<double>       result    = network->get_port_flow_rates();
  std::vector<double> const pressures = network->get_port_pressures();
  result.insert(result.end(), pressures.begin(), pressures.end());
  return result;
}

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  using namespace ExaDG;

  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    dealii::ConditionalOStream pcout(std::cout,
                                     dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

    for(auto const coupling_mode :
        {WindkesselCouplingMode::Implicit, WindkesselCouplingMode::Explicit})
    {
      for(auto const & [name, scheme, correct_divergence_error] :
          std::vector<std::tuple<std::string, TemporalDiscretization, bool>>{
            {"coupled", TemporalDiscretization::BDFCoupledSolution, false},
            {"pressure correction", TemporalDiscretization::BDFPressureCorrection, false},
            {"dual splitting", TemporalDiscretization::BDFDualSplitting, false},
            {"dual splitting, divergence corrected",
             TemporalDiscretization::BDFDualSplitting,
             true},
            {"consistent splitting, divergence corrected",
             TemporalDiscretization::BDFConsistentSplitting,
             true}})
      {
        std::vector<double> const cpu =
          run_network(scheme, coupling_mode, correct_divergence_error, Device::CPU);
        std::vector<double> const gpu =
          run_network(scheme, coupling_mode, correct_divergence_error, Device::GPU);

        double difference = 0.0, maximum = 0.0;
        for(unsigned int i = 0; i < cpu.size(); ++i)
        {
          difference = std::max(difference, std::abs(cpu[i] - gpu[i]));
          maximum    = std::max(maximum, std::abs(cpu[i]));
        }

        pcout << (coupling_mode == WindkesselCouplingMode::Implicit ? "implicit" : "explicit")
              << " coupling, " << name << ": ";
        if(difference < 1.e-7 * maximum)
          pcout << "same flow rates and pressures at the outlets" << std::endl;
        else
          pcout << "relative difference " << difference / maximum << std::endl;
      }
    }
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}
