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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_NETWORK_GRAPH_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_NETWORK_GRAPH_H_

// C/C++
#include <iosfwd>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/point.h>
#include <deal.II/base/types.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * The values are the ones of the arrays element_type and node_type in the input
 * file.
 */
enum class NetworkElementType
{
  ZeroD = 0, // resistance, inductance, compliance
  OneD  = 1  // vessel described by area and flow rate
};

enum class NetworkNodeType
{
  Interior           = 0,
  Port               = 1, // outlet of the 3D domain
  PrescribedPressure = 2  // end of the network, e.g. the venous pressure
};

struct NetworkNode
{
  dealii::Point<3>           position;
  NetworkNodeType            type             = NetworkNodeType::Interior;
  dealii::types::boundary_id port_boundary_id = dealii::numbers::invalid_boundary_id;

  // [Pa], prescribed value at the end of the network, initial value at all other
  // nodes with a compliance or a 1D element. The initial pressure of a 1D element is
  // interpolated between its nodes.
  double pressure = 0.0;
};

/*
 * The flow rate is positive from the start to the end node. A negative length,
 * resistance, inductance, or compliance means that the value is computed by
 * complete_network_data().
 */
struct NetworkElement
{
  NetworkElementType type  = NetworkElementType::ZeroD;
  unsigned int       start = dealii::numbers::invalid_unsigned_int;
  unsigned int       end   = dealii::numbers::invalid_unsigned_int;

  // geometry [m], radius at the start and at the end node
  double radius_start = 0.0;
  double radius_end   = 0.0;
  double length       = -1.0;

  // wall [m], [Pa], zero for a rigid wall. The radius is given for the
  // reference pressure. The thickness is the one at the start node, a negative value at
  // the end node means that it is constant.
  double wall_thickness     = 0.0;
  double wall_thickness_end = -1.0;
  double youngs_modulus     = 0.0;
  double reference_pressure = 0.0;

  double
  get_wall_thickness_end() const
  {
    return wall_thickness_end < 0.0 ? wall_thickness : wall_thickness_end;
  }

  // discretization of 1D elements
  unsigned int degree     = 0;
  unsigned int n_elements = 0;

  // 0D elements, [Pa s/m^3], [Pa s^2/m^3], [m^3/Pa]
  double resistance       = -1.0;
  double inductance       = -1.0;
  double compliance_start = -1.0;
  double compliance_end   = -1.0;
};

struct NetworkGraph
{
  std::vector<NetworkNode>    nodes;
  std::vector<NetworkElement> elements;
};

struct NetworkFluidData
{
  double density   = 1060.0; // [kg/m^3]
  double viscosity = 3.5e-3; // [Pa s], dynamic viscosity

  // The velocity profile is proportional to 1 - (r/R)^exponent, 2 is a
  // parabolic profile
  double profile_exponent = 2.0;

  // Factor alpha of the momentum flux alpha Q^2 / A of 1D elements. A negative value
  // means that it is computed from the velocity profile, 1 is a flat profile.
  double momentum_correction = -1.0;
};

/*
 * Outlet of the 3D domain, used to check the ports of the network.
 */
struct NetworkOutlet
{
  dealii::types::boundary_id boundary_id = dealii::numbers::invalid_boundary_id;
  double                     area        = 0.0;
  dealii::Point<3>           center;
};

/*
 * Errors make a simulation impossible, warnings point at unusual data.
 */
struct NetworkCheckResult
{
  std::vector<std::string> errors;
  std::vector<std::string> warnings;

  /*
   * Prints the warnings and throws an exception that lists all errors.
   */
  void
  throw_if_errors(std::ostream & stream) const;
};

/*
 * Reads a network from a VTK file: legacy format (ASCII) with an
 * UNSTRUCTURED_GRID that consists of lines with two nodes. Files of version 3.0
 * and of version 5.1 (written by recent versions of ParaView) can be read. All
 * quantities are given in SI units. Arrays:
 *
 *   cells:  element_type, radius                       always required
 *           degree, n_elements, wall_thickness,
 *           youngs_modulus, reference_pressure         required for 1D elements
 *           radius_end, wall_thickness_end, length,
 *           resistance, inductance,
 *           compliance_start, compliance_end           optional
 *   points: node_type, port_boundary_id, pressure      always required
 *
 * Throws an exception that lists all errors if the file does not contain a
 * network in this format. Call check_network() to check the network itself.
 */
NetworkGraph
read_network_vtk(std::string const & filename);

NetworkGraph
read_network_vtk(std::istream & stream, std::string const & name);

/*
 * Computes lengths, resistances, inductances, and compliances that are not given
 * (negative values) from the geometry, for a linear change of the radius:
 *
 *   R = 2 (exponent + 2) mu / pi  int 1/r^4 dx ,
 *   L = rho / pi                  int 1/r^2 dx ,
 *   C = 3 pi / (2 E h)            int r^3 dx ,  one half at each node.
 *
 * The compliance is zero for a rigid wall. The resistance of 1D elements is only used
 * for the initial flow rates, their inductance and compliances are set to zero. Has to
 * be called after check_network().
 */
void
complete_network_data(NetworkGraph & network, NetworkFluidData const & fluid);

/*
 * Checks the connectivity and the data of the network. All errors are collected.
 *
 * Every part of the network has to be connected as
 *
 *   port - 0D - ... - 0D - prescribed pressure  or
 *   port - 1D - ... - 1D - 0D - ... - 0D - prescribed pressure ,
 *
 * where the elements may branch and join.
 */
NetworkCheckResult
check_network(NetworkGraph const &     network,
              NetworkFluidData const & fluid,
              bool const               explicit_coupling);

/*
 * Checks that each port belongs to one of the outlets with a prescribed pressure
 * of the 3D domain, and compares position and area.
 */
NetworkCheckResult
check_network_ports(NetworkGraph const & network, std::vector<NetworkOutlet> const & outlets);

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_NETWORK_GRAPH_H_ */
