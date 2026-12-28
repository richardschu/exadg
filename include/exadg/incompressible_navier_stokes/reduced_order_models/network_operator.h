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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_NETWORK_OPERATOR_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_NETWORK_OPERATOR_H_

// C/C++
#include <vector>

// deal.II
#include <deal.II/lac/full_matrix.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_graph.h>
#include <exadg/incompressible_navier_stokes/reduced_order_models/vessel_1d.h>
#include <exadg/time_integration/runge_kutta_ode.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Solution in one 1D element, see Vessel1D::compute_output(). Pressure in [Pa].
 */
struct VesselOutput
{
  unsigned int element               = dealii::numbers::invalid_unsigned_int;
  unsigned int points_per_dg_element = 0;

  std::vector<double> coordinates; // 0 at the start, 1 at the end
  std::vector<double> areas;
  std::vector<double> flow_rates;
  std::vector<double> pressures;
  std::vector<double> wave_speeds;
};

/*
 * Equations of a network of 0D and 1D elements that is driven by the flow rates Q_p at
 * its ports, i.e. at the outlets of the 3D domain. 0D elements:
 *
 *   C_i dP_i/dt = sum of the flow rates into node i + Q_p,i ,
 *   L_e dq_e/dt = P_start - P_end - R_e q_e .
 *
 * The unknowns y are the pressures of the nodes with a compliance and the flow
 * rates of the elements with an inductance. Nodes without compliance fulfill the
 * algebraic equation 0 = sum of the flow rates + Q_p,i and are eliminated. If only
 * elements with an inductance are connected to such a node (or to a group of such
 * nodes), the flow rates are prescribed by Q_p and the time derivative of the
 * algebraic equation determines the pressure.
 *
 * 1D elements: The unknowns of all vessels, see Vessel1D, follow in y. The flow rate
 * from a vessel into a node is a nonlinear function of the pressure P_v of the node. If
 * the node has no compliance, P_v follows from the balance of the flow rates by
 * Newton's method. If a node connects only 1D elements, P_v is the total pressure
 * P + rho U^2 / 2, otherwise the pressure.
 *
 * With known P_v, all other pressures and all flow rates in 0D elements are linear
 * functions of
 *
 *   z = (y of the 0D elements, Q_p, dQ_p/dt, P_v, 1) .
 */
class NetworkOperator : public ODESystem
{
public:
  /*
   * The network has to fulfill check_network(), and its data have to be complete,
   * see complete_network_data().
   */
  NetworkOperator(NetworkGraph const & network, NetworkFluidData const & fluid);

  std::vector<dealii::types::boundary_id> const &
  get_port_boundary_ids() const
  {
    return port_boundary_ids;
  }

  unsigned int
  n_ports() const
  {
    return port_boundary_ids.size();
  }

  /*
   * Initial values: the pressures given in the network, and the flow rates of a
   * steady state for the given flow rates at the ports and rigid vessels.
   */
  void
  compute_initial_solution(VectorType & y, std::vector<double> const & port_flow_rates) const;

  /*
   * Flow rates at the ports for the next time integration: linear function of time.
   */
  void
  set_port_flow_rates(double const                time_start,
                      std::vector<double> const & flow_rates_start,
                      double const                time_end,
                      std::vector<double> const & flow_rates_end);

  /*
   * Pressures of all nodes, and flow rates at the start and at the end of all elements.
   * They differ only for 1D elements. The pressure of a node that connects only 1D
   * elements is the mean value of the pressures at the ends of these elements.
   */
  void
  compute_output(std::vector<double> &       node_pressures,
                 std::vector<double> &       element_flow_rates,
                 std::vector<double> &       element_flow_rates_end,
                 VectorType const &          y,
                 std::vector<double> const & port_flow_rates,
                 std::vector<double> const & port_flow_rate_derivatives) const;

  std::vector<VesselOutput>
  compute_vessel_output(VectorType const & y) const;

  /*
   * Volume that is stored in the compliances, relative to the state without
   * pressure, plus the volume of the vessels.
   */
  double
  compute_stored_volume(std::vector<double> const & node_pressures, VectorType const & y) const;

  /*
   * Area of the 1D element at a port for a given pressure, zero for a 0D element.
   */
  double
  get_port_area(unsigned int const port, double const pressure) const;

  /*
   * Increment of the flow rate at a port for difference quotients.
   */
  double
  get_flow_rate_increment(unsigned int const port) const;

  /*
   * Node of a port, the ports are numbered in the order of the nodes.
   */
  unsigned int
  get_port_node(unsigned int const port) const
  {
    return port_nodes[port];
  }

  // ODESystem
  unsigned int
  size() const final
  {
    return n_unknowns + n_vessel_unknowns;
  }

  void
  evaluate(VectorType & f, VectorType const & y, double const time) const final;

  void
  compute_jacobian(std::vector<MatrixEntry> & jacobian,
                   VectorType const &         y,
                   double const               time) const final;

  bool
  is_linear() const final
  {
    return vessels.empty();
  }

  double
  get_scale(unsigned int const i) const final
  {
    return vessels.empty() ? 1.0 : scales[i];
  }

  double
  get_max_time_step_size(VectorType const & y, double const time) const final;

private:
  struct Vessel
  {
    Vessel1D     vessel;
    unsigned int element;
    unsigned int first_unknown; // index in y
  };

  // End of a vessel at a node
  struct VesselEnd
  {
    unsigned int vessel;
    bool         is_start;
  };

  // States at the ends of a vessel
  struct VesselEndStates
  {
    Vessel1D::State start;
    Vessel1D::State end;
  };

  void
  initialize_vessels(NetworkFluidData const & fluid);

  /*
   * Finds groups of unknowns that can be changed at the same time to compute the
   * Jacobian by finite differences.
   */
  void
  initialize_jacobian_colors();

  /*
   * Computes the pressures P_v in z. Returns the states at the ends of all vessels, and
   * adds the flow rates from the vessels into nodes with a compliance to the vector of
   * these flow rates.
   */
  std::vector<VesselEndStates>
  solve_vessel_nodes(VectorType &          z,
                     std::vector<double> & flow_rates_into_nodes,
                     VectorType const &    y) const;

  void
  initialize_unknowns();

  void
  initialize_pressure_matrix();

  void
  initialize_flow_rate_and_ode_matrix();

  void
  initialize_max_time_step_size();

  VectorType
  compute_z(VectorType const &          y,
            std::vector<double> const & port_flow_rates,
            std::vector<double> const & port_flow_rate_derivatives) const;

  NetworkGraph const network;

  std::vector<unsigned int>               port_nodes;
  std::vector<dealii::types::boundary_id> port_boundary_ids;

  // 0D elements that start or end at a node
  std::vector<std::vector<unsigned int>> elements_at_node;
  std::vector<double>                    compliance_of_node;

  // index in y, or invalid_unsigned_int
  std::vector<unsigned int> unknown_of_node;
  std::vector<unsigned int> unknown_of_element;

  // port at a node, or invalid_unsigned_int
  std::vector<unsigned int> port_of_node;

  unsigned int n_unknowns;        // number of entries of y that belong to 0D elements
  unsigned int n_vessel_unknowns; // number of entries of y that belong to vessels
  unsigned int n_z;               // number of entries of z

  // Linear functions of z, one row for each node, element, and unknown
  dealii::FullMatrix<double> pressure_matrix;
  dealii::FullMatrix<double> flow_rate_matrix;
  dealii::FullMatrix<double> ode_matrix;

  // Vessels, and their ends at each node
  std::vector<Vessel>                 vessels;
  std::vector<std::vector<VesselEnd>> vessel_ends_at_node;

  // Nodes with the unknown pressure P_v, and index of these nodes or
  // invalid_unsigned_int
  std::vector<unsigned int> vessel_nodes;
  std::vector<unsigned int> index_of_vessel_node;

  // Linear function of z: flow rates from 0D elements and ports into these nodes
  dealii::FullMatrix<double> vessel_node_matrix;

  // Indices of nodes for which P_v has to be computed together
  std::vector<std::vector<unsigned int>> vessel_node_groups;

  double const density;

  // Magnitude of the pressures and flow rates in the vessels, and of all unknowns
  double              pressure_scale;
  double              flow_rate_scale;
  std::vector<double> scales;

  // For each color the unknowns, and for each unknown the rows of the Jacobian
  std::vector<std::vector<unsigned int>> jacobian_colors;
  std::vector<std::vector<unsigned int>> jacobian_rows;

  double max_time_step_size;

  double              time_start;
  std::vector<double> flow_rates_start;
  std::vector<double> flow_rate_derivatives;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_NETWORK_OPERATOR_H_ */
