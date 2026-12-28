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
#include <limits>
#include <set>

// deal.II
#include <deal.II/base/exceptions.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_operator.h>

namespace ExaDG
{
namespace IncNS
{
namespace
{
unsigned int constexpr invalid = dealii::numbers::invalid_unsigned_int;

/*
 * Solves A X = B for matrices with rows of very different magnitude.
 */
void
solve_dense(dealii::FullMatrix<double> & A,
            dealii::FullMatrix<double> & B,
            dealii::FullMatrix<double> & X)
{
  X.reinit(A.n(), B.n());
  if(A.m() == 0)
    return;

  for(unsigned int i = 0; i < A.m(); ++i)
  {
    double scale = 0.0;
    for(unsigned int j = 0; j < A.n(); ++j)
      scale = std::max(scale, std::abs(A(i, j)));
    AssertThrow(scale > 0.0, dealii::ExcMessage("The equations of the network are singular."));
    for(unsigned int j = 0; j < A.n(); ++j)
      A(i, j) /= scale;
    for(unsigned int j = 0; j < B.n(); ++j)
      B(i, j) /= scale;
  }

  A.gauss_jordan();
  A.mmult(X, B);
}
} // namespace

NetworkOperator::NetworkOperator(NetworkGraph const & network_in, NetworkFluidData const & fluid)
  : network(network_in),
    n_unknowns(0),
    n_vessel_unknowns(0),
    n_z(0),
    density(fluid.density),
    pressure_scale(0.0),
    flow_rate_scale(0.0),
    max_time_step_size(std::numeric_limits<double>::infinity()),
    time_start(0.0)
{
  initialize_unknowns();
  initialize_pressure_matrix();
  initialize_flow_rate_and_ode_matrix();
  initialize_vessels(fluid);
  initialize_max_time_step_size();
  if(not vessels.empty())
    initialize_jacobian_colors();

  flow_rates_start.assign(n_ports(), 0.0);
  flow_rate_derivatives.assign(n_ports(), 0.0);
}

void
NetworkOperator::initialize_unknowns()
{
  unsigned int const n_nodes    = network.nodes.size();
  unsigned int const n_elements = network.elements.size();

  elements_at_node.resize(n_nodes);
  vessel_ends_at_node.resize(n_nodes);
  compliance_of_node.assign(n_nodes, 0.0);
  unsigned int n_vessels = 0;
  for(unsigned int e = 0; e < n_elements; ++e)
  {
    NetworkElement const & element = network.elements[e];
    if(element.type == NetworkElementType::OneD)
    {
      vessel_ends_at_node[element.start].push_back({n_vessels, true});
      vessel_ends_at_node[element.end].push_back({n_vessels, false});
      ++n_vessels;
      continue;
    }
    elements_at_node[element.start].push_back(e);
    elements_at_node[element.end].push_back(e);
    compliance_of_node[element.start] += element.compliance_start;
    compliance_of_node[element.end] += element.compliance_end;
  }

  unknown_of_node.assign(n_nodes, invalid);
  port_of_node.assign(n_nodes, invalid);
  index_of_vessel_node.assign(n_nodes, invalid);
  for(unsigned int i = 0; i < n_nodes; ++i)
  {
    if(network.nodes[i].type != NetworkNodeType::PrescribedPressure)
    {
      if(compliance_of_node[i] > 0.0)
      {
        unknown_of_node[i] = n_unknowns++;
      }
      else if(not vessel_ends_at_node[i].empty())
      {
        index_of_vessel_node[i] = vessel_nodes.size();
        vessel_nodes.push_back(i);
      }
    }

    if(network.nodes[i].type == NetworkNodeType::Port)
    {
      port_of_node[i] = port_nodes.size();
      port_nodes.push_back(i);
      port_boundary_ids.push_back(network.nodes[i].port_boundary_id);
    }
  }

  unknown_of_element.assign(n_elements, invalid);
  for(unsigned int e = 0; e < n_elements; ++e)
    if(network.elements[e].type == NetworkElementType::ZeroD and
       network.elements[e].inductance > 0.0)
      unknown_of_element[e] = n_unknowns++;

  n_z = n_unknowns + 2 * n_ports() + vessel_nodes.size() + 1;
  ode_matrix.reinit(n_unknowns, n_z);
}

void
NetworkOperator::initialize_pressure_matrix()
{
  unsigned int const n_nodes = network.nodes.size();

  pressure_matrix.reinit(n_nodes, n_z);

  // Nodes without compliance: equation and unknown i of the algebraic system
  std::vector<unsigned int> algebraic_nodes;
  std::vector<unsigned int> algebraic_index(n_nodes, invalid);
  for(unsigned int i = 0; i < n_nodes; ++i)
  {
    if(network.nodes[i].type == NetworkNodeType::PrescribedPressure)
    {
      pressure_matrix(i, n_z - 1) = network.nodes[i].pressure;
    }
    else if(unknown_of_node[i] != invalid)
    {
      pressure_matrix(i, unknown_of_node[i]) = 1.0;
    }
    else if(index_of_vessel_node[i] != invalid)
    {
      pressure_matrix(i, n_unknowns + 2 * n_ports() + index_of_vessel_node[i]) = 1.0;
    }
    else
    {
      algebraic_index[i] = algebraic_nodes.size();
      algebraic_nodes.push_back(i);
    }
  }

  dealii::FullMatrix<double> A(algebraic_nodes.size(), algebraic_nodes.size());
  dealii::FullMatrix<double> B(algebraic_nodes.size(), n_z);

  // adds the term factor * (P_other - P_node) to the equation in the given row
  auto const add_pressure_difference = [&](unsigned int const row,
                                           unsigned int const node,
                                           unsigned int const other,
                                           double const       factor) {
    A(row, algebraic_index[node]) += factor;
    if(algebraic_index[other] != invalid)
      A(row, algebraic_index[other]) -= factor;
    else
      for(unsigned int l = 0; l < n_z; ++l)
        B(row, l) += factor * pressure_matrix(other, l);
  };

  auto const other_node = [&](unsigned int const e, unsigned int const node) {
    NetworkElement const & element = network.elements[e];
    return element.start == node ? element.end : element.start;
  };

  // flow rates into a node are positive
  auto const sign = [&](unsigned int const e, unsigned int const node) {
    return network.elements[e].end == node ? 1.0 : -1.0;
  };

  for(unsigned int const i : algebraic_nodes)
  {
    unsigned int const row = algebraic_index[i];
    for(unsigned int const e : elements_at_node[i])
    {
      if(unknown_of_element[e] == invalid)
        add_pressure_difference(row, i, other_node(e, i), 1.0 / network.elements[e].resistance);
      else
        B(row, unknown_of_element[e]) += sign(e, i);
    }
    if(port_of_node[i] != invalid)
      B(row, n_unknowns + port_of_node[i]) += 1.0;
  }

  // Groups of these nodes that are connected by resistances. The pressure of a
  // group is not determined by the equations above if all elements that leave the
  // group have an inductance.
  std::vector<bool> visited(n_nodes, false);
  for(unsigned int const first : algebraic_nodes)
  {
    if(visited[first])
      continue;

    std::vector<unsigned int> group = {first};
    visited[first]                  = true;
    bool is_determined              = false;
    for(unsigned int l = 0; l < group.size(); ++l)
    {
      for(unsigned int const e : elements_at_node[group[l]])
      {
        if(unknown_of_element[e] != invalid)
          continue;
        unsigned int const other = other_node(e, group[l]);
        if(algebraic_index[other] == invalid)
        {
          is_determined = true;
        }
        else if(not visited[other])
        {
          visited[other] = true;
          group.push_back(other);
        }
      }
    }

    if(is_determined)
      continue;

    // Replace one equation by the time derivative of the sum of all equations of
    // the group
    unsigned int const row = algebraic_index[first];
    for(unsigned int l = 0; l < A.n(); ++l)
      A(row, l) = 0.0;
    for(unsigned int l = 0; l < n_z; ++l)
      B(row, l) = 0.0;

    for(unsigned int const i : group)
    {
      for(unsigned int const e : elements_at_node[i])
      {
        if(unknown_of_element[e] == invalid)
          continue;
        NetworkElement const & element = network.elements[e];
        add_pressure_difference(row, i, other_node(e, i), 1.0 / element.inductance);
        B(row, unknown_of_element[e]) -= sign(e, i) * element.resistance / element.inductance;
      }
      if(port_of_node[i] != invalid)
        B(row, n_unknowns + n_ports() + port_of_node[i]) += 1.0;
    }
  }

  dealii::FullMatrix<double> X;
  solve_dense(A, B, X);
  for(unsigned int const i : algebraic_nodes)
    for(unsigned int l = 0; l < n_z; ++l)
      pressure_matrix(i, l) = X(algebraic_index[i], l);
}

void
NetworkOperator::initialize_flow_rate_and_ode_matrix()
{
  flow_rate_matrix.reinit(network.elements.size(), n_z);
  for(unsigned int e = 0; e < network.elements.size(); ++e)
  {
    NetworkElement const & element = network.elements[e];
    if(element.type == NetworkElementType::OneD)
      continue;

    auto const pressure_difference = [&](unsigned int const l) {
      return pressure_matrix(element.start, l) - pressure_matrix(element.end, l);
    };

    if(unknown_of_element[e] == invalid)
    {
      for(unsigned int l = 0; l < n_z; ++l)
        flow_rate_matrix(e, l) = pressure_difference(l) / element.resistance;
    }
    else
    {
      unsigned int const row   = unknown_of_element[e];
      flow_rate_matrix(e, row) = 1.0;
      for(unsigned int l = 0; l < n_z; ++l)
        ode_matrix(row, l) = pressure_difference(l) / element.inductance;
      ode_matrix(row, row) -= element.resistance / element.inductance;
    }
  }

  for(unsigned int i = 0; i < network.nodes.size(); ++i)
  {
    unsigned int const row = unknown_of_node[i];
    if(row == invalid)
      continue;

    for(unsigned int const e : elements_at_node[i])
    {
      double const factor = (network.elements[e].end == i ? 1.0 : -1.0) / compliance_of_node[i];
      for(unsigned int l = 0; l < n_z; ++l)
        ode_matrix(row, l) += factor * flow_rate_matrix(e, l);
    }
    if(port_of_node[i] != invalid)
      ode_matrix(row, n_unknowns + port_of_node[i]) += 1.0 / compliance_of_node[i];
  }

  vessel_node_matrix.reinit(vessel_nodes.size(), n_z);
  for(unsigned int row = 0; row < vessel_nodes.size(); ++row)
  {
    unsigned int const i = vessel_nodes[row];
    for(unsigned int const e : elements_at_node[i])
    {
      double const sign = network.elements[e].end == i ? 1.0 : -1.0;
      for(unsigned int l = 0; l < n_z; ++l)
        vessel_node_matrix(row, l) += sign * flow_rate_matrix(e, l);
    }
    if(port_of_node[i] != invalid)
      vessel_node_matrix(row, n_unknowns + port_of_node[i]) += 1.0;
  }
}

void
NetworkOperator::initialize_vessels(NetworkFluidData const & fluid)
{
  for(unsigned int e = 0; e < network.elements.size(); ++e)
  {
    if(network.elements[e].type != NetworkElementType::OneD)
      continue;
    vessels.push_back({Vessel1D(network.elements[e], fluid), e, n_unknowns + n_vessel_unknowns});
    n_vessel_unknowns += vessels.back().vessel.n_dofs();
  }

  // Nodes are in one group if the balance of one node depends on the pressure of the
  // other one
  unsigned int const first_pressure = n_unknowns + 2 * n_ports();
  std::vector<bool>  visited(vessel_nodes.size(), false);
  for(unsigned int first = 0; first < vessel_nodes.size(); ++first)
  {
    if(visited[first])
      continue;
    visited[first]                  = true;
    std::vector<unsigned int> group = {first};
    for(unsigned int l = 0; l < group.size(); ++l)
    {
      for(unsigned int i = 0; i < vessel_nodes.size(); ++i)
      {
        if(not visited[i] and (vessel_node_matrix(group[l], first_pressure + i) != 0.0 or
                               vessel_node_matrix(i, first_pressure + group[l]) != 0.0))
        {
          visited[i] = true;
          group.push_back(i);
        }
      }
    }
    vessel_node_groups.push_back(group);
  }

  if(vessels.empty())
    return;

  // Magnitude of pressure and flow rate: rho c^2 and A c at the reference pressure
  for(auto const & [vessel, element, first] : vessels)
  {
    (void)element;
    (void)first;
    for(bool const is_start : {true, false})
    {
      TubeLaw const & tube_law = vessel.get_tube_law(is_start);
      double const    area     = tube_law.get_reference_area();
      double const    speed    = tube_law.wave_speed(area);
      pressure_scale           = std::max(pressure_scale, fluid.density * speed * speed);
      flow_rate_scale          = std::max(flow_rate_scale, area * speed);
    }
  }

  scales.assign(size(), pressure_scale);
  for(unsigned int const unknown : unknown_of_element)
    if(unknown != invalid)
      scales[unknown] = flow_rate_scale;
  for(auto const & [vessel, element, first] : vessels)
  {
    (void)element;
    double const       area     = vessel.get_tube_law(true).get_reference_area();
    double const       speed    = vessel.get_tube_law(true).wave_speed(area);
    unsigned int const n_points = vessel.n_dofs_per_element() / 2;
    for(unsigned int i = 0; i < vessel.n_dofs(); ++i)
      scales[first + i] = (i / n_points) % 2 == 0 ? area : area * speed;
  }
}

void
NetworkOperator::initialize_jacobian_colors()
{
  // Blocks of unknowns: all unknowns of 0D elements, and one block for each element of
  // the discretization of a vessel
  std::vector<std::vector<unsigned int>> blocks(1);
  for(unsigned int i = 0; i < n_unknowns; ++i)
    blocks[0].push_back(i);

  std::vector<std::vector<unsigned int>> rows_of_block(1); // blocks that depend on a block

  auto const connect = [&](std::set<unsigned int> const & connected_blocks) {
    for(unsigned int const a : connected_blocks)
      for(unsigned int const b : connected_blocks)
        rows_of_block[a].push_back(b);
  };

  std::vector<std::pair<unsigned int, unsigned int>> end_blocks; // of each vessel
  for(auto const & [vessel, element, first] : vessels)
  {
    (void)element;
    unsigned int const n_dofs      = vessel.n_dofs_per_element();
    unsigned int const n_blocks    = vessel.n_dofs() / n_dofs;
    unsigned int const first_block = blocks.size();
    for(unsigned int b = 0; b < n_blocks; ++b)
    {
      blocks.push_back({});
      rows_of_block.push_back({});
      for(unsigned int i = 0; i < n_dofs; ++i)
        blocks.back().push_back(first + n_dofs * b + i);
      connect({first_block + b});
      if(b > 0)
        connect({first_block + b - 1, first_block + b});
    }
    end_blocks.push_back({first_block, first_block + n_blocks - 1});
  }

  // Parts of the network that are connected by 0D elements
  std::vector<bool> visited(network.nodes.size(), false);
  for(unsigned int first = 0; first < network.nodes.size(); ++first)
  {
    if(visited[first])
      continue;
    visited[first]                  = true;
    std::vector<unsigned int> nodes = {first};
    std::set<unsigned int>    connected_blocks;
    bool                      has_0d_elements = false;
    for(unsigned int l = 0; l < nodes.size(); ++l)
    {
      for(VesselEnd const & end : vessel_ends_at_node[nodes[l]])
        connected_blocks.insert(end.is_start ? end_blocks[end.vessel].first :
                                               end_blocks[end.vessel].second);
      if(network.nodes[nodes[l]].type == NetworkNodeType::PrescribedPressure)
        continue;
      for(unsigned int const e : elements_at_node[nodes[l]])
      {
        has_0d_elements = true;
        for(unsigned int const node : {network.elements[e].start, network.elements[e].end})
        {
          if(not visited[node] and network.nodes[node].type != NetworkNodeType::PrescribedPressure)
          {
            visited[node] = true;
            nodes.push_back(node);
          }
        }
      }
    }
    if(has_0d_elements)
      connected_blocks.insert(0);
    connect(connected_blocks);
  }
  rows_of_block[0].push_back(0);

  jacobian_rows.resize(size());
  for(unsigned int b = 0; b < blocks.size(); ++b)
  {
    std::set<unsigned int> const rows(rows_of_block[b].begin(), rows_of_block[b].end());
    for(unsigned int const column : blocks[b])
      for(unsigned int const row_block : rows)
        for(unsigned int const row : blocks[row_block])
          jacobian_rows[column].push_back(row);
  }

  // Unknowns of the same color have no common row
  std::vector<std::vector<bool>> row_used;
  for(unsigned int column = 0; column < size(); ++column)
  {
    unsigned int color = 0;
    for(; color < jacobian_colors.size(); ++color)
      if(std::none_of(jacobian_rows[column].begin(),
                      jacobian_rows[column].end(),
                      [&](unsigned int const row) { return row_used[color][row]; }))
        break;
    if(color == jacobian_colors.size())
    {
      jacobian_colors.push_back({});
      row_used.push_back(std::vector<bool>(size(), false));
    }
    jacobian_colors[color].push_back(column);
    for(unsigned int const row : jacobian_rows[column])
      row_used[color][row] = true;
  }
}

void
NetworkOperator::initialize_max_time_step_size()
{
  // The unknowns sqrt(C) P and sqrt(L) q measure the energy of the network and make
  // the matrix independent of units.
  std::vector<double> scale(n_unknowns);
  for(unsigned int i = 0; i < network.nodes.size(); ++i)
    if(unknown_of_node[i] != invalid)
      scale[unknown_of_node[i]] = std::sqrt(compliance_of_node[i]);
  for(unsigned int e = 0; e < network.elements.size(); ++e)
    if(unknown_of_element[e] != invalid)
      scale[unknown_of_element[e]] = std::sqrt(network.elements[e].inductance);

  std::vector<double> row_sum(n_unknowns, 0.0), column_sum(n_unknowns, 0.0);
  for(unsigned int i = 0; i < n_unknowns; ++i)
  {
    for(unsigned int j = 0; j < n_unknowns; ++j)
    {
      double const value = std::abs(ode_matrix(i, j)) * scale[i] / scale[j];
      row_sum[i] += value;
      column_sum[j] += value;
    }
  }

  // A vessel at a node with compliance acts as a resistance rho c / A
  for(unsigned int i = 0; i < network.nodes.size(); ++i)
  {
    if(unknown_of_node[i] == invalid)
      continue;
    for(VesselEnd const & end : vessel_ends_at_node[i])
    {
      TubeLaw const & tube_law = vessels[end.vessel].vessel.get_tube_law(end.is_start);
      double const    area     = tube_law.get_reference_area();
      double const    value = area / (density * tube_law.wave_speed(area)) / compliance_of_node[i];
      row_sum[unknown_of_node[i]] += value;
      column_sum[unknown_of_node[i]] += value;
    }
  }

  if(n_unknowns > 0)
  {
    // upper bound of the spectral radius
    double const bound = std::sqrt(*std::max_element(row_sum.begin(), row_sum.end()) *
                                   *std::max_element(column_sum.begin(), column_sum.end()));
    if(bound > 0.0)
      max_time_step_size = 2.0 / bound;
  }
}

void
NetworkOperator::compute_initial_solution(VectorType &                y,
                                          std::vector<double> const & port_flow_rates) const
{
  AssertThrow(port_flow_rates.size() == n_ports(),
              dealii::ExcDimensionMismatch(port_flow_rates.size(), n_ports()));

  y.reinit(size());
  if(size() == 0)
    return;

  for(unsigned int i = 0; i < network.nodes.size(); ++i)
    if(unknown_of_node[i] != invalid)
      y[unknown_of_node[i]] = network.nodes[i].pressure;

  // Steady state: resistances only
  double max_resistance = 0.0;
  for(auto const & element : network.elements)
    max_resistance = std::max(max_resistance, element.resistance);
  auto const get_resistance = [&](NetworkElement const & element) {
    if(element.resistance > 0.0)
      return element.resistance;
    return max_resistance > 0.0 ? 1.e-4 * max_resistance : 1.0;
  };

  unsigned int const         n_nodes = network.nodes.size();
  dealii::FullMatrix<double> A(n_nodes, n_nodes), B(n_nodes, 1), X;
  for(unsigned int i = 0; i < n_nodes; ++i)
  {
    if(network.nodes[i].type == NetworkNodeType::PrescribedPressure)
    {
      A(i, i) = 1.0;
      B(i, 0) = network.nodes[i].pressure;
    }
    else
    {
      for(NetworkElement const & element : network.elements)
      {
        if(element.start != i and element.end != i)
          continue;
        double const conductance = 1.0 / get_resistance(element);
        A(i, element.start) += element.start == i ? conductance : -conductance;
        A(i, element.end) += element.end == i ? conductance : -conductance;
      }
      if(port_of_node[i] != invalid)
        B(i, 0) = port_flow_rates[port_of_node[i]];
    }
  }
  solve_dense(A, B, X);

  for(unsigned int e = 0; e < network.elements.size(); ++e)
  {
    NetworkElement const & element = network.elements[e];
    if(unknown_of_element[e] != invalid)
      y[unknown_of_element[e]] =
        (X(element.start, 0) - X(element.end, 0)) / get_resistance(element);
  }

  for(auto const & [vessel, e, first] : vessels)
  {
    NetworkElement const & element = network.elements[e];
    vessel.initialize(y,
                      first,
                      network.nodes[element.start].pressure,
                      network.nodes[element.end].pressure,
                      (X(element.start, 0) - X(element.end, 0)) / get_resistance(element));
  }
}

void
NetworkOperator::set_port_flow_rates(double const                time_start_in,
                                     std::vector<double> const & flow_rates_start_in,
                                     double const                time_end,
                                     std::vector<double> const & flow_rates_end)
{
  AssertThrow(flow_rates_start_in.size() == n_ports() and flow_rates_end.size() == n_ports(),
              dealii::ExcMessage("The number of flow rates is not the number of ports."));
  AssertThrow(time_end > time_start_in,
              dealii::ExcMessage("The time step size of the network has to be positive."));

  time_start       = time_start_in;
  flow_rates_start = flow_rates_start_in;
  for(unsigned int p = 0; p < n_ports(); ++p)
    flow_rate_derivatives[p] = (flow_rates_end[p] - flow_rates_start[p]) / (time_end - time_start);
}

NetworkOperator::VectorType
NetworkOperator::compute_z(VectorType const &          y,
                           std::vector<double> const & port_flow_rates,
                           std::vector<double> const & port_flow_rate_derivatives) const
{
  VectorType z(n_z);
  for(unsigned int i = 0; i < n_unknowns; ++i)
    z[i] = y[i];
  for(unsigned int p = 0; p < n_ports(); ++p)
  {
    z[n_unknowns + p]             = port_flow_rates[p];
    z[n_unknowns + n_ports() + p] = port_flow_rate_derivatives[p];
  }
  z[z.size() - 1] = 1.0;
  return z;
}

std::vector<NetworkOperator::VesselEndStates>
NetworkOperator::solve_vessel_nodes(VectorType &          z,
                                    std::vector<double> & flow_rates_into_nodes,
                                    VectorType const &    y) const
{
  std::vector<VesselEndStates> interior(vessels.size()), at_node(vessels.size());
  for(unsigned int v = 0; v < vessels.size(); ++v)
    for(bool const is_start : {true, false})
      (is_start ? interior[v].start : interior[v].end) =
        vessels[v].vessel.get_end_state(y, vessels[v].first_unknown, is_start);

  // Sets the states at the node for a given pressure, returns the sum of the flow rates
  // into the node and its derivative
  auto const evaluate_node = [&](unsigned int const node, double const pressure) {
    bool const use_total_pressure =
      elements_at_node[node].empty() and port_of_node[node] == invalid;
    double flow_rate = 0.0, derivative = 0.0;
    for(VesselEnd const & end : vessel_ends_at_node[node])
    {
      Vessel1D::NodeState const state =
        vessels[end.vessel].vessel.compute_node_state(end.is_start ? interior[end.vessel].start :
                                                                     interior[end.vessel].end,
                                                      end.is_start,
                                                      pressure,
                                                      use_total_pressure);
      (end.is_start ? at_node[end.vessel].start : at_node[end.vessel].end) = state.state;
      flow_rate += state.flow_rate_into_node;
      derivative += state.derivative;
    }
    return std::make_pair(flow_rate, derivative);
  };

  for(unsigned int i = 0; i < network.nodes.size(); ++i)
    if(unknown_of_node[i] != invalid and not vessel_ends_at_node[i].empty())
      flow_rates_into_nodes[i] += evaluate_node(i, y[unknown_of_node[i]]).first;

  unsigned int const first_pressure = n_unknowns + 2 * n_ports();
  for(unsigned int l = 0; l < vessel_nodes.size(); ++l)
  {
    VesselEnd const & end = vessel_ends_at_node[vessel_nodes[l]][0];
    z[first_pressure + l] =
      vessels[end.vessel]
        .vessel.get_tube_law(end.is_start)
        .pressure((end.is_start ? interior[end.vessel].start : interior[end.vessel].end).area);
  }

  for(std::vector<unsigned int> const & group : vessel_node_groups)
  {
    unsigned int const         n = group.size();
    dealii::FullMatrix<double> matrix(n, n);
    dealii::Vector<double>     residual(n), change(n);
    unsigned int constexpr max_iter = 50;
    double previous_change          = std::numeric_limits<double>::infinity();
    for(unsigned int iter = 0;; ++iter)
    {
      AssertThrow(iter < max_iter,
                  dealii::ExcMessage("The pressure at node " +
                                     std::to_string(vessel_nodes[group[0]]) +
                                     " of the network could not be computed."));

      for(unsigned int i = 0; i < n; ++i)
      {
        auto const [flow_rate, derivative] =
          evaluate_node(vessel_nodes[group[i]], z[first_pressure + group[i]]);
        residual[i] = flow_rate;
        for(unsigned int l = 0; l < n_z; ++l)
          residual[i] += vessel_node_matrix(group[i], l) * z[l];
        for(unsigned int j = 0; j < n; ++j)
          matrix(i, j) = vessel_node_matrix(group[i], first_pressure + group[j]);
        matrix(i, i) += derivative;
      }

      if(n == 1)
      {
        change[0] = residual[0] / matrix(0, 0);
      }
      else
      {
        matrix.gauss_jordan();
        matrix.vmult(change, residual);
      }
      for(unsigned int i = 0; i < n; ++i)
        z[first_pressure + group[i]] -= change[i];

      // Newton's method converges quadratically: stop if the change is at the level
      // of round-off, or does not decrease any more
      double const max_change = change.linfty_norm();
      if(max_change <= 1.e-14 * pressure_scale or
         (max_change <= 1.e-10 * pressure_scale and max_change >= 0.5 * previous_change))
        break;
      previous_change = max_change;
    }
    for(unsigned int const i : group)
      evaluate_node(vessel_nodes[i], z[first_pressure + i]);
  }

  return at_node;
}

void
NetworkOperator::compute_output(std::vector<double> &       node_pressures,
                                std::vector<double> &       element_flow_rates,
                                std::vector<double> &       element_flow_rates_end,
                                VectorType const &          y,
                                std::vector<double> const & port_flow_rates,
                                std::vector<double> const & port_flow_rate_derivatives) const
{
  VectorType z = compute_z(y, port_flow_rates, port_flow_rate_derivatives);

  std::vector<double>                flow_rates_into_nodes(network.nodes.size(), 0.0);
  std::vector<VesselEndStates> const states = solve_vessel_nodes(z, flow_rates_into_nodes, y);

  VectorType pressures(network.nodes.size()), flow_rates(network.elements.size());
  pressure_matrix.vmult(pressures, z);
  flow_rate_matrix.vmult(flow_rates, z);

  node_pressures.assign(pressures.begin(), pressures.end());
  element_flow_rates.assign(flow_rates.begin(), flow_rates.end());
  element_flow_rates_end = element_flow_rates;

  for(unsigned int v = 0; v < vessels.size(); ++v)
  {
    element_flow_rates[vessels[v].element]     = states[v].start.flow_rate;
    element_flow_rates_end[vessels[v].element] = states[v].end.flow_rate;
  }

  for(unsigned int const i : vessel_nodes)
  {
    double pressure = 0.0;
    for(VesselEnd const & end : vessel_ends_at_node[i])
      pressure +=
        vessels[end.vessel]
          .vessel.get_tube_law(end.is_start)
          .pressure((end.is_start ? states[end.vessel].start : states[end.vessel].end).area);
    node_pressures[i] = pressure / vessel_ends_at_node[i].size();
  }
}

std::vector<VesselOutput>
NetworkOperator::compute_vessel_output(VectorType const & y) const
{
  std::vector<VesselOutput> output;
  for(auto const & [vessel, element, first] : vessels)
  {
    output.push_back({});
    VesselOutput & vessel_output        = output.back();
    vessel_output.element               = element;
    vessel_output.points_per_dg_element = vessel.n_dofs_per_element() / 2;

    std::vector<Vessel1D::State> states;
    vessel.compute_output(vessel_output.coordinates,
                          states,
                          vessel_output.pressures,
                          vessel_output.wave_speeds,
                          y,
                          first);
    for(Vessel1D::State const & state : states)
    {
      vessel_output.areas.push_back(state.area);
      vessel_output.flow_rates.push_back(state.flow_rate);
    }
  }
  return output;
}

double
NetworkOperator::get_port_area(unsigned int const port, double const pressure) const
{
  // exactly one element starts at a port, see check_network()
  std::vector<VesselEnd> const & ends = vessel_ends_at_node[port_nodes[port]];
  return ends.empty() ?
           0.0 :
           vessels[ends[0].vessel].vessel.get_tube_law(ends[0].is_start).area(pressure);
}

double
NetworkOperator::get_flow_rate_increment(unsigned int const port) const
{
  // A linear network yields exact difference quotients for every increment
  if(is_linear())
    return 1.0;

  // Small compared to A c, for which the nonlinear terms are relevant. For a 0D element
  // at the port the magnitude of all vessels is used.
  double flow_rate = 0.0;
  for(VesselEnd const & end : vessel_ends_at_node[port_nodes[port]])
  {
    TubeLaw const & tube_law = vessels[end.vessel].vessel.get_tube_law(end.is_start);
    flow_rate += tube_law.get_reference_area() * tube_law.wave_speed(tube_law.get_reference_area());
  }
  return 1.e-4 * (flow_rate > 0.0 ? flow_rate : flow_rate_scale);
}

double
NetworkOperator::compute_stored_volume(std::vector<double> const & node_pressures,
                                       VectorType const &          y) const
{
  double volume = 0.0;
  for(unsigned int i = 0; i < node_pressures.size(); ++i)
    volume += compliance_of_node[i] * node_pressures[i];
  for(auto const & [vessel, element, first] : vessels)
  {
    (void)element;
    volume += vessel.compute_volume(y, first);
  }
  return volume;
}

void
NetworkOperator::evaluate(VectorType & f, VectorType const & y, double const time) const
{
  if(size() == 0)
    return;

  std::vector<double> flow_rates(n_ports());
  for(unsigned int p = 0; p < n_ports(); ++p)
    flow_rates[p] = flow_rates_start[p] + (time - time_start) * flow_rate_derivatives[p];

  VectorType z = compute_z(y, flow_rates, flow_rate_derivatives);

  if(vessels.empty())
  {
    ode_matrix.vmult(f, z);
    return;
  }

  std::vector<double>                flow_rates_into_nodes(network.nodes.size(), 0.0);
  std::vector<VesselEndStates> const states = solve_vessel_nodes(z, flow_rates_into_nodes, y);

  VectorType f_0d(n_unknowns);
  if(n_unknowns > 0)
    ode_matrix.vmult(f_0d, z);
  for(unsigned int i = 0; i < n_unknowns; ++i)
    f[i] = f_0d[i];
  for(unsigned int i = 0; i < network.nodes.size(); ++i)
    if(unknown_of_node[i] != invalid)
      f[unknown_of_node[i]] += flow_rates_into_nodes[i] / compliance_of_node[i];

  for(unsigned int v = 0; v < vessels.size(); ++v)
    vessels[v].vessel.evaluate(f, y, vessels[v].first_unknown, states[v].start, states[v].end);
}

void
NetworkOperator::compute_jacobian(std::vector<MatrixEntry> & jacobian,
                                  VectorType const &         y,
                                  double const               time) const
{
  jacobian.clear();

  if(not vessels.empty())
  {
    VectorType f(size()), f_changed(size()), y_changed(y);
    evaluate(f, y, time);
    std::vector<double> increments(size());
    for(std::vector<unsigned int> const & columns : jacobian_colors)
    {
      for(unsigned int const j : columns)
      {
        y_changed[j]  = y[j] + 1.e-7 * std::max(std::abs(y[j]), get_scale(j));
        increments[j] = y_changed[j] - y[j];
      }
      evaluate(f_changed, y_changed, time);
      for(unsigned int const j : columns)
      {
        for(unsigned int const i : jacobian_rows[j])
          if(f_changed[i] != f[i])
            jacobian.push_back({i, j, (f_changed[i] - f[i]) / increments[j]});
        y_changed[j] = y[j];
      }
    }
    return;
  }

  for(unsigned int i = 0; i < size(); ++i)
    for(unsigned int j = 0; j < size(); ++j)
      if(ode_matrix(i, j) != 0.0)
        jacobian.push_back({i, j, ode_matrix(i, j)});
}

double
NetworkOperator::get_max_time_step_size(VectorType const & y, double const time) const
{
  (void)time;
  double result = max_time_step_size;
  for(auto const & [vessel, element, first] : vessels)
  {
    (void)element;
    result = std::min(result, vessel.get_max_time_step_size(y, first));
  }
  return result;
}

} // namespace IncNS
} // namespace ExaDG
