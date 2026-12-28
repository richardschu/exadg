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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_NETWORK_OUTPUT_GENERATOR_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_NETWORK_OUTPUT_GENERATOR_H_

// C/C++
#include <string>
#include <utility>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_graph.h>
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_operator.h>
#include <exadg/postprocessor/time_control.h>

namespace ExaDG
{
namespace IncNS
{
struct NetworkOutputData
{
  TimeControlData time_control_data;

  std::string directory = "results/";
  std::string filename  = "network";
};

/*
 * State of a network at one time. Pressures in [Pa], the pressures of the 3D domain
 * at the ports are mean values.
 */
struct NetworkOutputState
{
  double time = 0.0;

  std::vector<double> node_pressures;
  std::vector<double> element_flow_rates;

  // one entry for each 1D element
  std::vector<VesselOutput> vessels;

  // one entry for each port, in the order of the nodes
  std::vector<double> port_flow_rates;
  std::vector<double> port_flow_rates_3d;
  std::vector<double> port_pressures_3d;
  std::vector<double> port_areas_3d;

  // Volume that is stored in the compliances, and the inflow minus outflow minus
  // the change of the stored volume since the start of the simulation
  double stored_volume = 0.0;
  double volume_error  = 0.0;
};

/*
 * Writes a network for ParaView and as time series:
 *
 *   <filename>_network.pvd   lines, one for each 0D element, and one between each two
 *                            points of the 1D elements
 *   <filename>_ports.pvd     points, network and 3D domain at the ports
 *   <filename>.csv           ports, ends of the network, and volume balance
 *
 * The field "pressure" is the kinematic pressure as in the output of the 3D domain,
 * "pressure_Pa" is the pressure in [Pa].
 */
class NetworkOutputGenerator
{
public:
  NetworkOutputGenerator(MPI_Comm const & mpi_comm);

  void
  setup(NetworkGraph const &      network,
        double const              density,
        NetworkOutputData const & data,
        bool const                restarted_simulation);

  void
  evaluate(NetworkOutputState const & state);

  TimeControl time_control;

private:
  void
  write_network(std::string const & filename, NetworkOutputState const & state) const;

  void
  write_ports(std::string const & filename, NetworkOutputState const & state) const;

  void
  write_time_series(NetworkOutputState const & state);

  MPI_Comm const mpi_comm;

  NetworkGraph      network;
  double            density = 1.0;
  NetworkOutputData data;

  std::vector<unsigned int> port_elements;
  bool                      time_series_started = false;

  std::vector<std::pair<double, std::string>> times_and_names_network;
  std::vector<std::pair<double, std::string>> times_and_names_ports;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_NETWORK_OUTPUT_GENERATOR_H_ */
