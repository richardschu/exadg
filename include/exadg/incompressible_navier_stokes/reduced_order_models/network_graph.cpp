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
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/numbers.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_graph.h>

namespace ExaDG
{
namespace IncNS
{
namespace
{
template<typename T>
std::string
to_str(T const & value)
{
  std::ostringstream stream;
  stream << value;
  return stream.str();
}

std::string
name_of_node(unsigned int const i)
{
  return "node " + std::to_string(i);
}

std::string
name_of_element(NetworkGraph const & network, unsigned int const i)
{
  NetworkElement const & element = network.elements[i];
  return "element " + std::to_string(i) + " (" +
         (element.type == NetworkElementType::OneD ? "1D" : "0D") + ", nodes " +
         std::to_string(element.start) + " - " + std::to_string(element.end) + ")";
}

bool
is_wall_rigid(NetworkElement const & element)
{
  return element.youngs_modulus == 0.0 and element.wall_thickness == 0.0;
}

double
compute_distance(NetworkGraph const & network, NetworkElement const & element)
{
  return network.nodes[element.start].position.distance(network.nodes[element.end].position);
}

/*
 * Reads the words of a VTK file one after the other.
 */
class VTKFileReader
{
public:
  VTKFileReader(std::istream & stream_in, std::string const & name_in)
    : stream(stream_in), name(name_in)
  {
  }

  bool
  read_optional_word(std::string & word)
  {
    return bool(stream >> word);
  }

  std::string
  read_word(std::string const & expected)
  {
    std::string word;
    if(not(stream >> word))
      stop("the file ends where " + expected + " is expected.");
    return word;
  }

  std::string
  read_keyword(std::string const & expected)
  {
    return to_upper(read_word(expected));
  }

  double
  read_number(std::string const & expected)
  {
    std::string const word = read_word(expected);
    try
    {
      std::size_t  n_characters = 0;
      double const value        = std::stod(word, &n_characters);
      if(n_characters == word.size())
        return value;
    }
    catch(std::exception const &)
    {
    }
    stop("found '" + word + "' where " + expected + " is expected.");
  }

  unsigned int
  read_integer(std::string const & expected)
  {
    double const value = read_number(expected);
    if(not(value >= 0.0 and value < 1.e9 and value == std::floor(value)))
      stop("found '" + to_str(value) + "' where " + expected + " is expected.");
    return static_cast<unsigned int>(value);
  }

  std::string
  read_line()
  {
    std::string line;
    std::getline(stream, line);
    if(not line.empty() and line.back() == '\r')
      line.pop_back();
    return line;
  }

  /*
   * The metadata written by ParaView end with an empty line.
   */
  void
  skip_metadata()
  {
    read_line();
    while(stream and not read_line().empty())
    {
    }
  }

  [[noreturn]] void
  stop(std::string const & message) const
  {
    AssertThrow(false, dealii::ExcMessage("Network file " + name + ": " + message));
    throw; // not reached
  }

  static std::string
  to_upper(std::string word)
  {
    std::transform(word.begin(), word.end(), word.begin(), [](unsigned char const c) {
      return std::toupper(c);
    });
    return word;
  }

private:
  std::istream &    stream;
  std::string const name;
};

using DataArrays = std::map<std::string, std::vector<double>>;

/*
 * Groups of nodes that are connected by elements.
 */
class ConnectedNodes
{
public:
  ConnectedNodes(unsigned int const n_nodes) : parent(n_nodes)
  {
    std::iota(parent.begin(), parent.end(), 0);
  }

  unsigned int
  find(unsigned int i) const
  {
    while(parent[i] != i)
      i = parent[i];
    return i;
  }

  /*
   * Returns false if the nodes have been connected before, i.e. if there is a loop.
   */
  bool
  connect(unsigned int const i, unsigned int const j)
  {
    unsigned int const root_i = find(i), root_j = find(j);
    parent[std::max(root_i, root_j)] = std::min(root_i, root_j);
    return root_i != root_j;
  }

private:
  std::vector<unsigned int> parent;
};
} // namespace

void
NetworkCheckResult::throw_if_errors(std::ostream & stream) const
{
  for(auto const & warning : warnings)
    stream << "Warning, network: " << warning << std::endl;

  if(not errors.empty())
  {
    std::string message = "The network has " + std::to_string(errors.size()) + " error(s):\n";
    for(unsigned int i = 0; i < errors.size(); ++i)
      message += "  " + std::to_string(i + 1) + ") " + errors[i] + "\n";
    AssertThrow(false, dealii::ExcMessage(message));
  }
}

NetworkGraph
read_network_vtk(std::string const & filename)
{
  std::ifstream stream(filename);
  AssertThrow(stream.good(),
              dealii::ExcMessage("The network file " + filename + " cannot be opened."));
  return read_network_vtk(stream, filename);
}

NetworkGraph
read_network_vtk(std::istream & stream, std::string const & name)
{
  VTKFileReader reader(stream, name);

  // header
  if(reader.read_line().rfind("# vtk DataFile Version", 0) != 0)
    reader.stop("this is not a VTK file in the legacy format (.vtk), the first line has to be "
                "'# vtk DataFile Version 3.0'.");
  reader.read_line(); // title
  if(reader.read_keyword("ASCII") != "ASCII")
    reader.stop("only ASCII files can be read. In ParaView, select the file type 'Ascii'.");
  if(reader.read_keyword("DATASET") != "DATASET" or
     reader.read_keyword("UNSTRUCTURED_GRID") != "UNSTRUCTURED_GRID")
    reader.stop("the line 'DATASET UNSTRUCTURED_GRID' is expected after 'ASCII'.");

  NetworkGraph                           network;
  std::vector<std::vector<unsigned int>> cells;
  std::vector<unsigned int>              cell_types;
  DataArrays                             cell_data, point_data;
  DataArrays *                           data   = nullptr;
  unsigned int                           n_data = 0;

  auto const read_array = [&](std::string const & array_name, unsigned int const n_values) {
    if(data == nullptr)
      reader.stop("the array '" + array_name + "' is neither in CELL_DATA nor in POINT_DATA.");
    if(data->count(array_name) > 0)
      reader.stop("the array '" + array_name + "' is given twice.");
    std::vector<double> values(n_values);
    for(double & value : values)
      value = reader.read_number("a value of the array '" + array_name + "'");
    (*data)[array_name] = values;
  };

  // sections in arbitrary order
  std::string word;
  while(reader.read_optional_word(word))
  {
    word = VTKFileReader::to_upper(word);

    if(word == "POINTS")
    {
      network.nodes.resize(reader.read_integer("the number of points"));
      reader.read_word("the data type of the points");
      for(NetworkNode & node : network.nodes)
        for(unsigned int d = 0; d < 3; ++d)
          node.position[d] = reader.read_number("a coordinate of a point");
    }
    else if(word == "CELLS")
    {
      unsigned int const n_1 = reader.read_integer("the number of cells");
      unsigned int const n_2 = reader.read_integer("the size of the cell list");

      std::string const next = reader.read_word("the cell list");
      if(VTKFileReader::to_upper(next) == "OFFSETS")
      {
        // version 5.1: number of offsets, number of indices
        if(n_1 == 0)
          reader.stop("the list of offsets of the cells is empty.");
        reader.read_word("the data type of the offsets");
        std::vector<unsigned int> offsets(n_1), indices(n_2);
        for(auto & offset : offsets)
          offset = reader.read_integer("an offset of a cell");
        if(reader.read_keyword("CONNECTIVITY") != "CONNECTIVITY")
          reader.stop("CONNECTIVITY is expected after the offsets of the cells.");
        reader.read_word("the data type of the connectivity");
        for(auto & index : indices)
          index = reader.read_integer("a node of a cell");
        for(unsigned int i = 0; i + 1 < n_1; ++i)
        {
          if(offsets[i] > offsets[i + 1] or offsets[i + 1] > n_2)
            reader.stop("the offsets of the cells are wrong.");
          cells.emplace_back(indices.begin() + offsets[i], indices.begin() + offsets[i + 1]);
        }
      }
      else
      {
        // version 3.0: number of cells, number of entries of the list
        unsigned int n_entries = 0;
        for(unsigned int i = 0; i < n_1; ++i)
        {
          std::string const expected = "the number of nodes of cell " + std::to_string(i);

          unsigned int n_nodes = 0;
          if(i == 0)
          {
            if(next.find_first_not_of("0123456789") != std::string::npos or next.size() > 6)
              reader.stop("found '" + next + "' where " + expected + " is expected.");
            n_nodes = std::stoul(next);
          }
          else
          {
            n_nodes = reader.read_integer(expected);
          }

          n_entries += n_nodes + 1;
          if(n_entries > n_2)
            reader.stop("the cell list is longer than given in the line CELLS.");
          cells.emplace_back(n_nodes);
          for(auto & node : cells.back())
            node = reader.read_integer("a node of cell " + std::to_string(i));
        }
        if(n_entries != n_2)
          reader.stop("the cell list has " + std::to_string(n_entries) + " entries, but " +
                      std::to_string(n_2) + " are given in the line CELLS.");
      }
    }
    else if(word == "CELL_TYPES")
    {
      cell_types.resize(reader.read_integer("the number of cell types"));
      for(auto & type : cell_types)
        type = reader.read_integer("a cell type");
    }
    else if(word == "CELL_DATA" or word == "POINT_DATA")
    {
      data   = word == "CELL_DATA" ? &cell_data : &point_data;
      n_data = reader.read_integer("the number of values after " + word);

      unsigned int const n_expected = word == "CELL_DATA" ? cells.size() : network.nodes.size();
      if(n_data != n_expected)
        reader.stop(word + " has " + std::to_string(n_data) + " values, but there are " +
                    std::to_string(n_expected) + ".");
    }
    else if(word == "FIELD")
    {
      reader.read_word("the name of a field");
      unsigned int const n_arrays = reader.read_integer("the number of arrays of a field");
      for(unsigned int i = 0; i < n_arrays; ++i)
      {
        std::string array_name = reader.read_word("the name of an array");
        if(array_name == "METADATA")
        {
          reader.skip_metadata();
          array_name = reader.read_word("the name of an array");
        }
        unsigned int const n_components =
          reader.read_integer("the number of components of '" + array_name + "'");
        unsigned int const n_values =
          reader.read_integer("the number of values of '" + array_name + "'");
        if(n_components != 1 or n_values != n_data)
          reader.stop("the array '" + array_name + "' has " + std::to_string(n_components) + " x " +
                      std::to_string(n_values) + " values instead of 1 x " +
                      std::to_string(n_data) + ".");
        reader.read_word("the data type of '" + array_name + "'");
        read_array(array_name, n_values);
      }
    }
    else if(word == "SCALARS")
    {
      std::string const array_name = reader.read_word("the name of an array");
      reader.read_word("the data type of '" + array_name + "'");
      std::string next = reader.read_keyword("LOOKUP_TABLE");
      if(next == "1")
        next = reader.read_keyword("LOOKUP_TABLE");
      if(next != "LOOKUP_TABLE")
        reader.stop("LOOKUP_TABLE is expected for the array '" + array_name +
                    "', which has to have one component.");
      reader.read_word("the name of the lookup table");
      read_array(array_name, n_data);
    }
    else if(word == "METADATA")
    {
      reader.skip_metadata();
    }
    else
    {
      reader.stop("the keyword '" + word + "' is not known or not at the right position. Check " +
                  "the number of values of the array before.");
    }
  }

  // content: collect all errors
  NetworkCheckResult result;
  auto &             errors = result.errors;

  unsigned int const n_elements = cells.size();
  unsigned int const n_nodes    = network.nodes.size();

  if(n_nodes == 0)
    errors.push_back("there are no points.");
  if(n_elements == 0)
    errors.push_back("there are no cells.");
  if(cell_types.size() != n_elements)
    errors.push_back("there are " + std::to_string(cell_types.size()) + " cell types for " +
                     std::to_string(n_elements) + " cells.");

  network.elements.resize(n_elements);
  for(unsigned int i = 0; i < n_elements; ++i)
  {
    if(cells[i].size() != 2 or (i < cell_types.size() and cell_types[i] != 3))
    {
      errors.push_back("cell " + std::to_string(i) +
                       " is not a line with two nodes (cell type 3).");
      continue;
    }

    for(unsigned int const node : cells[i])
      if(node >= n_nodes)
        errors.push_back("cell " + std::to_string(i) + " uses node " + std::to_string(node) +
                         ", but the last node is " + std::to_string(int(n_nodes) - 1) + ".");

    network.elements[i].start = cells[i][0];
    network.elements[i].end   = cells[i][1];
  }

  bool has_1d_elements = false;
  if(cell_data.count("element_type") > 0)
    for(double const type : cell_data["element_type"])
      has_1d_elements = has_1d_elements or type == 1.0;

  // name and whether the array is required
  using ArrayNames              = std::map<std::string, bool>;
  ArrayNames const cell_arrays  = {{"element_type", true},
                                  {"radius", true},
                                  {"radius_end", false},
                                  {"length", false},
                                  {"degree", has_1d_elements},
                                  {"n_elements", has_1d_elements},
                                  {"wall_thickness", has_1d_elements},
                                  {"wall_thickness_end", false},
                                  {"youngs_modulus", has_1d_elements},
                                  {"reference_pressure", has_1d_elements},
                                  {"resistance", false},
                                  {"inductance", false},
                                  {"compliance_start", false},
                                  {"compliance_end", false}};
  ArrayNames const point_arrays = {{"node_type", true},
                                   {"port_boundary_id", true},
                                   {"pressure", true}};

  auto const check_arrays =
    [&](DataArrays const & arrays, ArrayNames const & names, std::string const & section) {
      for(auto const & [array_name, required] : names)
        if(required and arrays.count(array_name) == 0)
          errors.push_back("the array '" + array_name + "' is missing in " + section + ".");

      for(auto const & [array_name, values] : arrays)
      {
        if(names.count(array_name) == 0)
          errors.push_back("the array '" + array_name + "' in " + section + " is not known.");
        for(unsigned int i = 0; i < values.size(); ++i)
          if(not std::isfinite(values[i]))
            errors.push_back("value " + std::to_string(i) + " of the array '" + array_name +
                             "' is not finite.");
      }
    };
  check_arrays(cell_data, cell_arrays, "CELL_DATA");
  check_arrays(point_data, point_arrays, "POINT_DATA");

  // the following functions do nothing for optional arrays that are not given
  auto const for_each_value =
    [](DataArrays const & arrays, std::string const & array_name, auto const & function) {
      auto const it = arrays.find(array_name);
      if(it != arrays.end())
        for(unsigned int i = 0; i < it->second.size(); ++i)
          function(i, it->second[i]);
    };

  auto const set_double = [&](std::string const & array_name, double NetworkElement::*member) {
    for_each_value(cell_data, array_name, [&](unsigned int const i, double const value) {
      network.elements[i].*member = value;
    });
  };

  auto const set_integer = [&](std::string const & array_name,
                               unsigned int NetworkElement::*member) {
    for_each_value(cell_data, array_name, [&](unsigned int const i, double const value) {
      if(value >= 0.0 and value < 1.e6 and value == std::floor(value))
        network.elements[i].*member = static_cast<unsigned int>(value);
      else
        errors.push_back("value " + std::to_string(i) + " of the array '" + array_name + "' is " +
                         to_str(value) + ", a non-negative integer is expected.");
    });
  };

  for_each_value(cell_data, "element_type", [&](unsigned int const i, double const value) {
    if(value == 0.0 or value == 1.0)
      network.elements[i].type =
        value == 1.0 ? NetworkElementType::OneD : NetworkElementType::ZeroD;
    else
      errors.push_back("element_type of cell " + std::to_string(i) + " is " + to_str(value) +
                       " instead of 0 (0D) or 1 (1D).");
  });
  set_double("radius", &NetworkElement::radius_start);
  set_double("radius", &NetworkElement::radius_end);
  // -1: no change of the radius
  for_each_value(cell_data, "radius_end", [&](unsigned int const i, double const value) {
    if(value != -1.0)
      network.elements[i].radius_end = value;
  });
  set_double("length", &NetworkElement::length);
  set_double("wall_thickness", &NetworkElement::wall_thickness);
  set_double("wall_thickness_end", &NetworkElement::wall_thickness_end);
  set_double("youngs_modulus", &NetworkElement::youngs_modulus);
  set_double("reference_pressure", &NetworkElement::reference_pressure);
  set_double("resistance", &NetworkElement::resistance);
  set_double("inductance", &NetworkElement::inductance);
  set_double("compliance_start", &NetworkElement::compliance_start);
  set_double("compliance_end", &NetworkElement::compliance_end);
  set_integer("degree", &NetworkElement::degree);
  set_integer("n_elements", &NetworkElement::n_elements);

  for_each_value(point_data, "node_type", [&](unsigned int const i, double const value) {
    if(value == 0.0 or value == 1.0 or value == 2.0)
      network.nodes[i].type = static_cast<NetworkNodeType>(static_cast<int>(value));
    else
      errors.push_back("node_type of point " + std::to_string(i) + " is " + to_str(value) +
                       " instead of 0 (interior), 1 (port), or 2 (prescribed pressure).");
  });
  for_each_value(point_data, "port_boundary_id", [&](unsigned int const i, double const value) {
    if(value >= 0.0 and value < dealii::numbers::internal_face_boundary_id and
       value == std::floor(value))
      network.nodes[i].port_boundary_id = static_cast<dealii::types::boundary_id>(value);
    else if(value != -1.0)
      errors.push_back("port_boundary_id of point " + std::to_string(i) + " is " + to_str(value) +
                       ", a boundary ID or -1 is expected.");
  });
  for_each_value(point_data, "pressure", [&](unsigned int const i, double const value) {
    network.nodes[i].pressure = value;
  });

  for(auto & error : errors)
    error = name + ": " + error;
  std::ostringstream no_warnings;
  result.throw_if_errors(no_warnings);

  return network;
}

void
complete_network_data(NetworkGraph & network, NetworkFluidData const & fluid)
{
  for(NetworkElement & element : network.elements)
  {
    if(element.length < 0.0)
      element.length = compute_distance(network, element);

    double const r_1 = element.radius_start;
    double const r_2 = element.radius_end;
    double const l   = element.length;

    // integrals of powers of the linear function r(x)
    double const integral_r_m4 =
      l * (r_1 * r_1 + r_1 * r_2 + r_2 * r_2) / (3. * std::pow(r_1 * r_2, 3));
    double const integral_r_m2 = l / (r_1 * r_2);
    double const integral_r_3  = l * (r_1 + r_2) * (r_1 * r_1 + r_2 * r_2) / 4.;

    double const resistance =
      2. * (fluid.profile_exponent + 2.) * fluid.viscosity / dealii::numbers::PI * integral_r_m4;

    if(element.type == NetworkElementType::OneD)
    {
      element.resistance       = resistance;
      element.inductance       = 0.0;
      element.compliance_start = 0.0;
      element.compliance_end   = 0.0;
      continue;
    }

    if(element.resistance < 0.0)
      element.resistance = resistance;

    if(element.inductance < 0.0)
      element.inductance = fluid.density / dealii::numbers::PI * integral_r_m2;

    double const compliance =
      is_wall_rigid(element) ?
        0.0 :
        3. * dealii::numbers::PI /
          (element.youngs_modulus * (element.wall_thickness + element.get_wall_thickness_end())) *
          integral_r_3;
    if(element.compliance_start < 0.0)
      element.compliance_start = 0.5 * compliance;
    if(element.compliance_end < 0.0)
      element.compliance_end = 0.5 * compliance;
  }
}

NetworkCheckResult
check_network(NetworkGraph const &     network,
              NetworkFluidData const & fluid,
              bool const               explicit_coupling)
{
  NetworkCheckResult result;
  auto &             errors   = result.errors;
  auto &             warnings = result.warnings;

  unsigned int const n_nodes    = network.nodes.size();
  unsigned int const n_elements = network.elements.size();

  if(n_nodes == 0 or n_elements == 0)
  {
    errors.push_back("the network is empty.");
    return result;
  }

  if(not(fluid.density > 0.0 and fluid.viscosity >= 0.0 and fluid.profile_exponent > 0.0))
    errors.push_back("density and profile exponent have to be positive, the viscosity must not be "
                     "negative.");

  // The checks of the connectivity need valid nodes
  for(unsigned int i = 0; i < n_elements; ++i)
    if(network.elements[i].start >= n_nodes or network.elements[i].end >= n_nodes)
      errors.push_back(name_of_element(network, i) + " uses a node that does not exist.");
  if(not errors.empty())
    return result;

  // Data of the elements
  for(unsigned int i = 0; i < n_elements; ++i)
  {
    NetworkElement const & element = network.elements[i];
    std::string const      name    = name_of_element(network, i);
    bool const             is_1d   = element.type == NetworkElementType::OneD;

    if(not(element.radius_start > 0.0 and element.radius_end > 0.0))
      errors.push_back(name + ": the radius has to be positive.");

    if(element.length < 0.0 and element.length != -1.0)
      errors.push_back(name + ": the length is negative. Use -1 for the distance of the nodes.");

    if(element.wall_thickness < 0.0 or element.youngs_modulus < 0.0)
      errors.push_back(name + ": wall_thickness and youngs_modulus must not be negative.");
    else if((element.wall_thickness > 0.0) != (element.youngs_modulus > 0.0))
      errors.push_back(name + ": only one of wall_thickness and youngs_modulus is given.");

    if(element.wall_thickness_end == 0.0 and element.wall_thickness > 0.0)
      errors.push_back(name + ": wall_thickness_end has to be positive. Use -1 for a constant "
                              "thickness.");

    double const length =
      element.length < 0.0 ? compute_distance(network, element) : element.length;

    if(is_1d)
    {
      if(length <= 0.0)
        errors.push_back(name + ": the length is zero.");
      if(is_wall_rigid(element))
        errors.push_back(name + ": wall_thickness and youngs_modulus are missing.");
      if(element.degree < 1 or element.degree > 10)
        errors.push_back(name + ": the degree has to be between 1 and 10.");
      if(element.n_elements < 1)
        errors.push_back(name + ": n_elements has to be at least 1.");

      if(element.wall_thickness > 0.0 and element.youngs_modulus > 0.0 and fluid.density > 0.0)
      {
        // c^2 = 2 E h / (3 rho r)
        auto const compute_wave_speed = [&](double const radius, double const thickness) {
          return std::sqrt(2. * element.youngs_modulus * thickness / (3. * fluid.density * radius));
        };
        for(double const wave_speed :
            std::set<double>{compute_wave_speed(element.radius_start, element.wall_thickness),
                             compute_wave_speed(element.radius_end,
                                                element.get_wall_thickness_end())})
          if(std::isfinite(wave_speed) and (wave_speed < 1.0 or wave_speed > 30.0))
            warnings.push_back(name + ": the wave speed is " + to_str(wave_speed) +
                               " m/s, usual values are 1 to 30 m/s. Check the units.");
      }
    }
    else
    {
      for(auto const & [quantity, value] :
          std::vector<std::pair<std::string, double>>{{"resistance", element.resistance},
                                                      {"inductance", element.inductance},
                                                      {"compliance_start",
                                                       element.compliance_start},
                                                      {"compliance_end", element.compliance_end}})
      {
        if(value < 0.0 and value != -1.0)
          errors.push_back(name + ": " + quantity +
                           " is negative. Use -1 to compute it from the geometry.");
      }

      if(length <= 0.0 and (element.resistance == -1.0 or element.inductance == -1.0))
        errors.push_back(name + ": the length is zero, but it is needed to compute the resistance "
                                "or the inductance.");

      if(element.resistance == 0.0 and element.inductance == 0.0)
        errors.push_back(name + ": resistance and inductance are both zero.");

      if(is_wall_rigid(element) and
         (element.compliance_start == -1.0 or element.compliance_end == -1.0))
        warnings.push_back(name + ": rigid, since neither wall data nor compliances are given.");
    }
  }

  // Elements at each node
  std::vector<std::vector<unsigned int>>                        elements_at_node(n_nodes);
  std::map<std::pair<unsigned int, unsigned int>, unsigned int> elements_by_nodes;
  for(unsigned int i = 0; i < n_elements; ++i)
  {
    NetworkElement const & element = network.elements[i];
    elements_at_node[element.start].push_back(i);
    if(element.start == element.end)
    {
      errors.push_back(name_of_element(network, i) + ": start and end node are identical.");
      continue;
    }
    elements_at_node[element.end].push_back(i);

    auto const [it, is_new] =
      elements_by_nodes.insert({std::minmax(element.start, element.end), i});
    if(not is_new)
      errors.push_back(name_of_element(network, i) + " connects the same nodes as element " +
                       std::to_string(it->second) + ".");
  }

  // Nodes
  std::map<dealii::types::boundary_id, unsigned int> node_of_port;
  for(unsigned int i = 0; i < n_nodes; ++i)
  {
    NetworkNode const &               node     = network.nodes[i];
    std::vector<unsigned int> const & elements = elements_at_node[i];
    std::string const                 name     = name_of_node(i);

    for(unsigned int d = 0; d < 3; ++d)
      if(not std::isfinite(node.position[d]))
        errors.push_back(name + ": the coordinates are not finite.");

    if(elements.empty())
    {
      errors.push_back(name + " is not used by any element.");
      continue;
    }

    if(node.type == NetworkNodeType::Port)
    {
      if(node.port_boundary_id == dealii::numbers::invalid_boundary_id)
      {
        errors.push_back(name + " is a port without port_boundary_id.");
      }
      else
      {
        auto const [it, is_new] = node_of_port.insert({node.port_boundary_id, i});
        if(not is_new)
          errors.push_back(name + " has the same port_boundary_id " +
                           std::to_string(node.port_boundary_id) + " as node " +
                           std::to_string(it->second) + ".");
      }

      if(elements.size() > 1)
        errors.push_back(name + " is a port with " + std::to_string(elements.size()) +
                         " elements instead of one.");

      for(unsigned int const e : elements)
      {
        NetworkElement const & element = network.elements[e];

        if(element.start != i)
          errors.push_back(name_of_element(network, e) +
                           " has to start at the port, swap the two nodes.");

        // the compliance is zero if it is not given and the wall is rigid
        bool const has_compliance =
          element.compliance_start > 0.0 or
          (element.compliance_start == -1.0 and not is_wall_rigid(element));
        if(explicit_coupling and element.type == NetworkElementType::ZeroD and
           element.inductance != 0.0 and not has_compliance)
          errors.push_back(name_of_element(network, e) +
                           ": explicit coupling is unstable for an inductance directly at a port. "
                           "Use implicit coupling, a compliance_start, or inductance = 0.");
      }
    }
    else if(node.port_boundary_id != dealii::numbers::invalid_boundary_id)
    {
      errors.push_back(name + " has a port_boundary_id, but is not a port (node_type 1).");
    }

    if(node.type == NetworkNodeType::PrescribedPressure)
    {
      for(unsigned int const e : elements)
        if(network.elements[e].type == NetworkElementType::OneD)
          errors.push_back(name_of_element(network, e) + " ends at " + name +
                           " with a prescribed pressure, a 0D element is needed in between.");
        else if(network.elements[e].end != i)
          errors.push_back(name_of_element(network, e) +
                           " has to end at the node with a prescribed pressure, swap the two "
                           "nodes.");
    }

    if(node.type == NetworkNodeType::Interior and elements.size() == 1)
      errors.push_back(name +
                       " is a dead end. It has to be a port or needs a prescribed pressure.");
  }

  // Parts of the network. Nodes with a prescribed pressure do not connect the
  // elements that end there.
  ConnectedNodes         connected(n_nodes), connected_1d(n_nodes);
  std::set<unsigned int> elements_closing_loop;
  for(unsigned int i = 0; i < n_elements; ++i)
  {
    NetworkElement const & element = network.elements[i];
    if(element.start == element.end or
       network.nodes[element.start].type == NetworkNodeType::PrescribedPressure or
       network.nodes[element.end].type == NetworkNodeType::PrescribedPressure)
      continue;

    if(not connected.connect(element.start, element.end))
      elements_closing_loop.insert(i);
    if(element.type == NetworkElementType::OneD)
      connected_1d.connect(element.start, element.end);
  }

  struct Part
  {
    std::vector<unsigned int> elements;
    std::set<unsigned int>    ports;
    bool                      has_prescribed_pressure = false;
  };
  std::map<unsigned int, Part> parts, parts_1d;
  for(unsigned int i = 0; i < n_elements; ++i)
  {
    NetworkElement const & element = network.elements[i];
    bool const             start_connects =
      network.nodes[element.start].type != NetworkNodeType::PrescribedPressure;
    unsigned int const node = start_connects ? element.start : element.end;

    auto const add_to_part = [&](Part & part) {
      part.elements.push_back(i);
      for(unsigned int const n : {element.start, element.end})
      {
        if(network.nodes[n].type == NetworkNodeType::Port)
          part.ports.insert(n);
        if(network.nodes[n].type == NetworkNodeType::PrescribedPressure)
          part.has_prescribed_pressure = true;
      }
    };
    add_to_part(parts[connected.find(node)]);
    if(element.type == NetworkElementType::OneD)
      add_to_part(parts_1d[connected_1d.find(node)]);
  }

  auto const list = [](auto const & numbers) {
    std::string text;
    for(unsigned int const number : numbers)
      text += (text.empty() ? "" : ", ") + std::to_string(number);
    return text;
  };

  for(auto const & [root, part] : parts)
  {
    (void)root;
    if(part.ports.empty())
      errors.push_back("the elements " + list(part.elements) + " are not connected to a port.");
    if(not part.has_prescribed_pressure)
      errors.push_back("the elements " + list(part.elements) +
                       " are not connected to a node with a prescribed pressure.");
    if(part.ports.size() > 1)
      warnings.push_back("the nodes " + list(part.ports) +
                         " are ports of the same network, i.e. several outlets are coupled.");
  }

  for(auto const & [root, part] : parts_1d)
  {
    (void)root;
    if(part.ports.empty())
      errors.push_back("the 1D elements " + list(part.elements) +
                       " are connected to a port through 0D elements only, 3D - 0D - 1D is not "
                       "supported.");
  }

  if(not elements_closing_loop.empty())
    warnings.push_back("the network has " + std::to_string(elements_closing_loop.size()) +
                       " loop(s), closed by element(s) " + list(elements_closing_loop) + ".");

  return result;
}

NetworkCheckResult
check_network_ports(NetworkGraph const & network, std::vector<NetworkOutlet> const & outlets)
{
  NetworkCheckResult result;

  for(NetworkElement const & element : network.elements)
  {
    NetworkNode const & node = network.nodes[element.start];
    if(node.type != NetworkNodeType::Port)
      continue;

    std::string const name = name_of_node(element.start) + " (port_boundary_id " +
                             std::to_string(node.port_boundary_id) + ")";

    auto const outlet =
      std::find_if(outlets.begin(), outlets.end(), [&](NetworkOutlet const & candidate) {
        return candidate.boundary_id == node.port_boundary_id;
      });
    if(outlet == outlets.end())
    {
      result.errors.push_back(name + ": the 3D domain has no outlet with a prescribed pressure and "
                                     "this boundary ID.");
      continue;
    }

    double const area = dealii::numbers::PI * element.radius_start * element.radius_start;
    if(std::abs(area - outlet->area) > 0.05 * outlet->area)
      result.warnings.push_back(name + ": the area of the network is " + to_str(area) +
                                " m^2, the area of the 3D outlet is " + to_str(outlet->area) +
                                " m^2.");

    double const distance = node.position.distance(outlet->center);
    if(distance > element.radius_start)
      result.warnings.push_back(name + ": the distance to the center of the 3D outlet is " +
                                to_str(distance) + " m.");
  }

  return result;
}

} // namespace IncNS
} // namespace ExaDG
