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
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/utilities.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_output_generator.h>
#include <exadg/postprocessor/write_output.h>
#include <exadg/utilities/create_directories.h>

namespace ExaDG
{
namespace IncNS
{
namespace
{
using Field = std::pair<std::string, std::vector<double>>;

/*
 * Writes lines (two points each) or single points.
 */
void
write_vtu(std::string const &                   filename,
          std::vector<dealii::Point<3>> const & points,
          bool const                            lines,
          std::vector<Field> const &            fields)
{
  unsigned int const n_points = points.size();
  unsigned int const n_cells  = lines ? n_points / 2 : n_points;

  std::ofstream file(filename);
  AssertThrow(file, dealii::ExcFileNotOpen(filename));
  file << std::setprecision(12);

  auto const write_array =
    [&](std::string const & attributes, unsigned int const n, auto const & function) {
      file << "<DataArray " << attributes << " format=\"ascii\">\n";
      for(unsigned int i = 0; i < n; ++i)
        file << function(i) << "\n";
      file << "</DataArray>\n";
    };

  file << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\">\n"
       << "<UnstructuredGrid>\n<Piece NumberOfPoints=\"" << n_points << "\" NumberOfCells=\""
       << n_cells << "\">\n<Points>\n";
  write_array("type=\"Float64\" NumberOfComponents=\"3\"", n_points, [&](unsigned int const i) {
    std::ostringstream point;
    point << std::setprecision(12) << points[i];
    return point.str();
  });
  file << "</Points>\n<Cells>\n";
  write_array("type=\"Int32\" Name=\"connectivity\"", n_points, [](unsigned int const i) {
    return i;
  });
  write_array("type=\"Int32\" Name=\"offsets\"", n_cells, [&](unsigned int const i) {
    return lines ? 2 * (i + 1) : i + 1;
  });
  // VTK_LINE or VTK_VERTEX
  write_array("type=\"UInt8\" Name=\"types\"", n_cells, [&](unsigned int const) {
    return lines ? 3 : 1;
  });
  file << "</Cells>\n<PointData>\n";
  for(auto const & [name, values] : fields)
  {
    AssertThrow(values.size() == n_points, dealii::ExcDimensionMismatch(values.size(), n_points));
    write_array("type=\"Float64\" Name=\"" + name + "\"", n_points, [&](unsigned int const i) {
      return values[i];
    });
  }
  file << "</PointData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n";
}
} // namespace

NetworkOutputGenerator::NetworkOutputGenerator(MPI_Comm const & mpi_comm_in) : mpi_comm(mpi_comm_in)
{
}

void
NetworkOutputGenerator::setup(NetworkGraph const &      network_in,
                              double const              density_in,
                              NetworkOutputData const & data_in,
                              bool const                restarted_simulation)
{
  network = network_in;
  density = density_in;
  data    = data_in;

  // the first element starts at the port
  port_elements.clear();
  for(unsigned int i = 0; i < network.nodes.size(); ++i)
    if(network.nodes[i].type == NetworkNodeType::Port)
      for(unsigned int e = 0; e < network.elements.size(); ++e)
        if(network.elements[e].start == i)
          port_elements.push_back(e);

  time_control.setup(data.time_control_data, restarted_simulation);

  if(data.time_control_data.is_active)
    create_directories(data.directory, mpi_comm);
}

void
NetworkOutputGenerator::evaluate(NetworkOutputState const & state)
{
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) != 0)
    return;

  unsigned int const counter = time_control.get_counter();
  auto const         write   = [&](std::string const &                              name,
                         std::vector<std::pair<double, std::string>> &    times_and_names,
                         std::function<void(std::string const &)> const & write_file) {
    std::string const file = data.filename + "_" + name;
    std::string const vtu = file + "_" + dealii::Utilities::int_to_string(counter, 4) + ".vtu";
    write_file(data.directory + vtu);
    update_pvd_record(
      times_and_names, state.time, vtu, data.directory, file, counter, MPI_COMM_SELF);
  };

  write("network", times_and_names_network, [&](std::string const & filename) {
    write_network(filename, state);
  });
  write("ports", times_and_names_ports, [&](std::string const & filename) {
    write_ports(filename, state);
  });
  write_time_series(state);
}

void
NetworkOutputGenerator::write_network(std::string const &        filename,
                                      NetworkOutputState const & state) const
{
  std::vector<dealii::Point<3>> points;
  std::vector<double>           pressure, pressure_Pa, flow_rate, radius, area, velocity;
  std::vector<double>           wave_speed, type, id, node_id;

  for(VesselOutput const & vessel : state.vessels)
  {
    NetworkElement const &   element   = network.elements[vessel.element];
    dealii::Point<3> const & start     = network.nodes[element.start].position;
    dealii::Tensor<1, 3>     direction = network.nodes[element.end].position - start;

    for(unsigned int i = 0; i + 1 < vessel.coordinates.size(); ++i)
    {
      // The solution jumps between the elements of the discretization
      if((i + 1) % vessel.points_per_dg_element == 0)
        continue;
      for(unsigned int const j : {i, i + 1})
      {
        points.push_back(start + vessel.coordinates[j] * direction);
        pressure.push_back(vessel.pressures[j] / density);
        pressure_Pa.push_back(vessel.pressures[j]);
        flow_rate.push_back(vessel.flow_rates[j]);
        radius.push_back(std::sqrt(vessel.areas[j] / dealii::numbers::PI));
        area.push_back(vessel.areas[j]);
        velocity.push_back(vessel.flow_rates[j] / vessel.areas[j]);
        wave_speed.push_back(vessel.wave_speeds[j]);
        type.push_back(static_cast<int>(element.type));
        id.push_back(vessel.element);
        node_id.push_back(j == 0                             ? element.start :
                          j + 1 == vessel.coordinates.size() ? element.end :
                                                               -1.0);
      }
    }
  }

  for(unsigned int e = 0; e < network.elements.size(); ++e)
  {
    NetworkElement const & element = network.elements[e];
    if(element.type == NetworkElementType::OneD)
      continue;
    for(bool const is_start : {true, false})
    {
      unsigned int const node = is_start ? element.start : element.end;
      double const       r    = is_start ? element.radius_start : element.radius_end;
      double const       A    = dealii::numbers::PI * r * r;

      points.push_back(network.nodes[node].position);
      pressure.push_back(state.node_pressures[node] / density);
      pressure_Pa.push_back(state.node_pressures[node]);
      flow_rate.push_back(state.element_flow_rates[e]);
      radius.push_back(r);
      area.push_back(A);
      velocity.push_back(state.element_flow_rates[e] / A);
      wave_speed.push_back(0.0);
      type.push_back(static_cast<int>(element.type));
      id.push_back(e);
      node_id.push_back(node);
    }
  }

  write_vtu(filename,
            points,
            true,
            {{"pressure", pressure},
             {"pressure_Pa", pressure_Pa},
             {"flow_rate", flow_rate},
             {"radius", radius},
             {"area", area},
             {"mean_velocity", velocity},
             {"wave_speed", wave_speed},
             {"element_type", type},
             {"element_id", id},
             {"node_id", node_id}});
}

void
NetworkOutputGenerator::write_ports(std::string const &        filename,
                                    NetworkOutputState const & state) const
{
  std::vector<dealii::Point<3>> points;
  std::vector<Field>            fields;
  for(std::string const & name : {"boundary_id",
                                  "pressure",
                                  "pressure_3D",
                                  "pressure_difference",
                                  "flow_rate",
                                  "flow_rate_3D",
                                  "flow_rate_difference",
                                  "area",
                                  "area_3D",
                                  "area_difference"})
    fields.push_back({name, {}});

  for(unsigned int p = 0; p < port_elements.size(); ++p)
  {
    NetworkElement const & element = network.elements[port_elements[p]];
    NetworkNode const &    node    = network.nodes[element.start];

    double const pressure    = state.node_pressures[element.start] / density;
    double const pressure_3d = state.port_pressures_3d[p] / density;
    double       area        = dealii::numbers::PI * element.radius_start * element.radius_start;
    for(VesselOutput const & vessel : state.vessels)
      if(vessel.element == port_elements[p])
        area = vessel.areas.front();

    points.push_back(node.position);
    unsigned int f = 0;
    for(double const value : {static_cast<double>(node.port_boundary_id),
                              pressure,
                              pressure_3d,
                              pressure_3d - pressure,
                              state.port_flow_rates[p],
                              state.port_flow_rates_3d[p],
                              state.port_flow_rates_3d[p] - state.port_flow_rates[p],
                              area,
                              state.port_areas_3d[p],
                              state.port_areas_3d[p] - area})
      fields[f++].second.push_back(value);
  }

  write_vtu(filename, points, false, fields);
}

void
NetworkOutputGenerator::write_time_series(NetworkOutputState const & state)
{
  std::string const filename = data.directory + data.filename + ".csv";

  if(not time_series_started)
  {
    // Keep the previous part of the time series after a restart
    std::vector<std::string> previous_lines;
    if(time_control.get_counter() > 0)
    {
      std::ifstream previous(filename);
      std::string   line;
      std::getline(previous, line); // header
      while(std::getline(previous, line))
        if(std::strtod(line.c_str(), nullptr) < state.time - 1.e-10 * std::abs(state.time))
          previous_lines.push_back(line);
    }

    std::ofstream file(filename);
    AssertThrow(file, dealii::ExcFileNotOpen(filename));
    file << "time";
    for(unsigned int const e : port_elements)
    {
      std::string const id =
        std::to_string(network.nodes[network.elements[e].start].port_boundary_id);
      file << ",port_" << id << "_pressure_Pa,port_" << id << "_pressure_3D_Pa,port_" << id
           << "_flow_rate,port_" << id << "_flow_rate_3D";
    }
    for(unsigned int i = 0; i < network.nodes.size(); ++i)
      if(network.nodes[i].type == NetworkNodeType::PrescribedPressure)
        file << ",end_node_" << i << "_flow_rate";
    file << ",stored_volume,volume_error\n";
    for(std::string const & line : previous_lines)
      file << line << "\n";
    time_series_started = true;
  }

  std::ofstream file(filename, std::ios::app);
  file << std::setprecision(12) << state.time;
  for(unsigned int p = 0; p < port_elements.size(); ++p)
    file << "," << state.node_pressures[network.elements[port_elements[p]].start] << ","
         << state.port_pressures_3d[p] << "," << state.port_flow_rates[p] << ","
         << state.port_flow_rates_3d[p];
  for(unsigned int i = 0; i < network.nodes.size(); ++i)
  {
    if(network.nodes[i].type != NetworkNodeType::PrescribedPressure)
      continue;
    double flow_rate = 0.0;
    for(unsigned int e = 0; e < network.elements.size(); ++e)
    {
      if(network.elements[e].end == i)
        flow_rate += state.element_flow_rates[e];
      else if(network.elements[e].start == i)
        flow_rate -= state.element_flow_rates[e];
    }
    file << "," << flow_rate;
  }
  file << "," << state.stored_volume << "," << state.volume_error << "\n";
}

} // namespace IncNS
} // namespace ExaDG
