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

// Reader and checker for networks of 1D and 0D models:
//  - a correct file, in version 3.0 and 5.1 of the VTK format
//  - values computed from the geometry
//  - one wrong file or network for each error and warning

// C/C++
#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>

// deal.II
#include <deal.II/base/mpi.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_graph.h>

using namespace ExaDG;
using namespace ExaDG::IncNS;

// Aortic bifurcation: 3D outlet, three 1D vessels, one RCR model at both ends
std::string const file_bifurcation = R"(# vtk DataFile Version 3.0
aortic bifurcation (Xiao et al. 2014), SI units
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 8 double
0     0      0
0.086 0      0
0.160 0.042  0
0.160 -0.042 0
0.170 0.048  0
0.170 -0.048 0
0.180 0.054  0
0.180 -0.054 0
CELLS 7 21
2 0 1
2 1 2
2 1 3
2 2 4
2 4 6
2 3 5
2 5 7
CELL_TYPES 7
3 3 3 3 3 3 3
CELL_DATA 7
FIELD network 12
element_type 1 7 int
1 1 1 0 0 0 0
degree 1 7 int
3 3 3 0 0 0 0
n_elements 1 7 int
4 4 4 0 0 0 0
radius 1 7 double
0.0086 0.0060 0.0060 0.0060 0.0060 0.0060 0.0060
length 1 7 double
0.086 0.085 0.085 0 0 0 0
wall_thickness 1 7 double
1.032e-3 7.2e-4 7.2e-4 0 0 0 0
youngs_modulus 1 7 double
5e5 7e5 7e5 0 0 0 0
reference_pressure 1 7 double
9460 9460 9460 0 0 0 0
resistance 1 7 double
-1 -1 -1 6.8123e7 3.1013e9 6.8123e7 3.1013e9
inductance 1 7 double
-1 -1 -1 0 0 0 0
compliance_start 1 7 double
-1 -1 -1 0 0 0 0
compliance_end 1 7 double
-1 -1 -1 3.6664e-10 0 3.6664e-10 0
POINT_DATA 8
FIELD network_nodes 3
node_type 1 8 int
1 0 0 0 0 0 2 2
port_boundary_id 1 8 int
2 -1 -1 -1 -1 -1 -1 -1
pressure 1 8 double
0 0 0 0 0 0 0 0
)";

// RCR model in version 5.1 with metadata and with SCALARS, optional arrays are
// not given
std::string const file_rcr_version_5 = R"(# vtk DataFile Version 5.1
vtk output
ASCII
DATASET UNSTRUCTURED_GRID
POINTS 3 double
0 0 0 0.1 0 0 0.2 0 0
METADATA
INFORMATION 0

CELLS 3 4
OFFSETS vtktypeint64
0 2 4
CONNECTIVITY vtktypeint64
0 1 1 2
CELL_TYPES 2
3
3

CELL_DATA 2
SCALARS element_type int
LOOKUP_TABLE default
0 0
FIELD FieldData 5
radius 1 2 double
0.01 0.01
METADATA
INFORMATION 0

radius_end 1 2 double
0.005 -1
inductance 1 2 double
0 0
wall_thickness 1 2 double
0.001 0
youngs_modulus 1 2 double
4e5 0
POINT_DATA 3
FIELD FieldData 3
node_type 1 3 int
1 0 2
port_boundary_id 1 3 int
4 -1 -1
pressure 1 3 double
0 0 500
)";

NetworkGraph
read(std::string const & file)
{
  std::istringstream stream(file);
  return read_network_vtk(stream, "test.vtk");
}

std::string
replace(std::string text, std::string const & old_text, std::string const & new_text)
{
  std::size_t const position = text.find(old_text);
  AssertThrow(position != std::string::npos, dealii::ExcMessage("Text not found: " + old_text));
  return text.replace(position, old_text.size(), new_text);
}

// The part of an exception that is given in ExaDG, without line breaks
std::string
get_message(std::exception const & exception)
{
  std::istringstream stream(exception.what());
  std::string        text, word;
  while(stream >> word)
    text += (text.empty() ? "" : " ") + word;
  std::size_t const start = text.find("Additional information:");
  std::size_t const end   = text.find("Stacktrace:");
  std::string part = text.substr(start == std::string::npos ? 0 : start + 24, end - start - 24);
  std::size_t const line = part.find(" ------");
  return part.substr(0, line);
}

void
test_wrong_file(std::string const & old_text, std::string const & new_text)
{
  try
  {
    read(replace(file_bifurcation, old_text, new_text));
    std::cout << "NOT REJECTED: " << new_text << std::endl;
  }
  catch(dealii::ExceptionBase const & exception)
  {
    std::cout << get_message(exception) << std::endl;
  }
}

void
test_network(std::string const &                         name,
             std::function<void(NetworkGraph &)> const & modify,
             bool const                                  explicit_coupling = false)
{
  NetworkGraph network = read(file_bifurcation);
  modify(network);

  NetworkCheckResult const result = check_network(network, NetworkFluidData(), explicit_coupling);

  std::cout << name << std::endl;
  for(auto const & error : result.errors)
    std::cout << "  error: " << error << std::endl;
  for(auto const & warning : result.warnings)
    std::cout << "  warning: " << warning << std::endl;
  if(result.errors.empty() and result.warnings.empty())
    std::cout << "  ok" << std::endl;
}

void
print(NetworkGraph const & network)
{
  for(auto const & node : network.nodes)
    std::cout << "  node (" << node.position << ") type " << static_cast<int>(node.type)
              << " boundary ID "
              << (node.port_boundary_id == dealii::numbers::invalid_boundary_id ?
                    -1 :
                    static_cast<int>(node.port_boundary_id))
              << " pressure " << node.pressure << std::endl;
  for(auto const & e : network.elements)
    std::cout << "  element " << e.start << " - " << e.end << " type " << static_cast<int>(e.type)
              << " radius " << e.radius_start << " " << e.radius_end << " length " << e.length
              << " wall " << e.wall_thickness << " " << e.youngs_modulus << " "
              << e.reference_pressure << " DG " << e.degree << " " << e.n_elements << " R "
              << e.resistance << " L " << e.inductance << " C " << e.compliance_start << " "
              << e.compliance_end << std::endl;
}

int
main(int argc, char * argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  dealii::deal_II_exceptions::disable_abort_on_exception();
  dealii::deal_II_exceptions::suppress_stacktrace_in_exceptions();

  NetworkFluidData const fluid;

  std::cout << "Correct files:" << std::endl;
  for(std::string const & file : {file_bifurcation, file_rcr_version_5})
  {
    NetworkGraph network = read(file);
    check_network(network, fluid, true).throw_if_errors(std::cout);
    complete_network_data(network, fluid);
    print(network);
  }

  std::cout << std::endl << "Values computed from the geometry:" << std::endl;
  {
    // compare the integrals for a linear radius with a numerical integration
    NetworkGraph     network = read(file_rcr_version_5);
    NetworkElement & element = network.elements[0];
    element.inductance       = -1.0;
    complete_network_data(network, fluid);

    unsigned int const n = 100000;
    double             R = 0.0, L = 0.0, C = 0.0;
    for(unsigned int i = 0; i < n; ++i)
    {
      double const r  = 0.01 - 0.005 * (i + 0.5) / n;
      double const dx = 0.1 / n;
      R += 8. * fluid.viscosity / (M_PI * std::pow(r, 4)) * dx;
      L += fluid.density / (M_PI * r * r) * dx;
      C += 3. * M_PI * std::pow(r, 3) / (2. * 4.e5 * 0.001) * dx;
    }
    auto const compare = [](std::string const & name, double const a, double const b) {
      std::cout << "  " << name << ": " << (std::abs(a - b) < 1.e-8 * std::abs(b) ? "ok" : "WRONG")
                << std::endl;
    };
    compare("resistance", element.resistance, R);
    compare("inductance", element.inductance, L);
    compare("compliance", element.compliance_start + element.compliance_end, C);
  }

  std::cout << std::endl << "Wrong files:" << std::endl;
  test_wrong_file("# vtk DataFile", "<VTKFile");
  test_wrong_file("ASCII", "BINARY");
  test_wrong_file("UNSTRUCTURED_GRID", "POLYDATA");
  test_wrong_file("0.086 0      0\n", "0.086 0\n");
  test_wrong_file("2 0 1\n", "3 0 1 2\n");
  test_wrong_file("CELLS 7 21", "CELLS 7 22");
  test_wrong_file("2 3 5\n", "2 3 9\n");
  test_wrong_file("3 3 3 3 3 3 3", "3 3 4 3 3 3 3");
  test_wrong_file("CELL_DATA 7", "CELL_DATA 8");
  test_wrong_file("3 3 3 0 0 0 0", "3 3 3 0 0 0");
  test_wrong_file("3 3 3 0 0 0 0", "3 3 3 0 0 0 0 0");
  test_wrong_file("radius 1 7", "radius 1 6");
  test_wrong_file("5e5 7e5", "5e5 7e5Pa");
  test_wrong_file("1 1 1 0 0 0 0", "1 1 2 0 0 0 0");
  test_wrong_file("4 4 4 0 0 0 0", "4 4 4.5 0 0 0 0");
  test_wrong_file("1 0 0 0 0 0 2 2", "1 0 0 0 0 0 3 2");
  test_wrong_file("2 -1 -1", "2 -1 -2");
  test_wrong_file("0.0086 0.0060", "nan 0.0060");
  test_wrong_file("radius 1 7", "radus 1 7");
  test_wrong_file("youngs_modulus 1 7", "young 1 7");
  test_wrong_file("resistance 1 7", "length 1 7");
  test_wrong_file("0 0 0 0 0 0 0 0\n", "0 0 0 0 0 0 0");
  // several errors in one file
  {
    std::string file = replace(file_bifurcation, "node_type", "nodetype");
    file             = replace(file, "2 3 5\n", "2 3 9\n");
    try
    {
      read(file);
    }
    catch(dealii::ExceptionBase const & exception)
    {
      std::cout << get_message(exception) << std::endl;
    }
  }

  std::cout << std::endl << "Networks:" << std::endl;
  using Graph         = NetworkGraph &;
  auto const add_node = [](Graph network, dealii::Point<3> const & position) {
    network.nodes.emplace_back();
    network.nodes.back().position = position;
  };
  auto const add_element =
    [](Graph network, unsigned int const like, unsigned int const start, unsigned int const end) {
      network.elements.push_back(network.elements[like]);
      network.elements.back().start = start;
      network.elements.back().end   = end;
    };

  test_network("unchanged", [](Graph) {});
  test_network("empty", [](Graph network) { network = NetworkGraph(); });
  test_network("invalid node", [](Graph network) { network.elements[2].end = 20; });
  test_network("radius", [](Graph network) { network.elements[2].radius_end = 0.0; });
  test_network("length negative", [](Graph network) { network.elements[2].length = -2.0; });
  test_network("length zero", [](Graph network) { network.elements[2].length = 0.0; });
  test_network("no wall data", [](Graph network) {
    network.elements[0].wall_thickness = 0.0;
    network.elements[0].youngs_modulus = 0.0;
  });
  test_network("no thickness", [](Graph network) { network.elements[0].wall_thickness = 0.0; });
  test_network("negative modulus",
               [](Graph network) { network.elements[0].youngs_modulus = -1.0; });
  test_network("discretization", [](Graph network) {
    network.elements[0].degree     = 0;
    network.elements[0].n_elements = 0;
  });
  test_network("modulus in kPa", [](Graph network) { network.elements[0].youngs_modulus = 500.; });
  test_network("negative resistance", [](Graph network) { network.elements[3].resistance = -5.; });
  test_network("resistance of zero length",
               [](Graph network) { network.elements[3].resistance = -1.; });
  test_network("no resistance", [](Graph network) { network.elements[3].resistance = 0.0; });
  test_network("rigid", [](Graph network) { network.elements[3].compliance_end = -1.0; });
  test_network("start is end", [](Graph network) { network.elements[4].end = 4; });
  test_network("same nodes twice", [&](Graph network) { add_element(network, 1, 2, 1); });
  test_network("unused node",
               [&](Graph network) { add_node(network, dealii::Point<3>(1., 0., 0.)); });
  test_network("port without boundary ID", [](Graph network) {
    network.nodes[0].port_boundary_id = dealii::numbers::invalid_boundary_id;
  });
  test_network("boundary ID without port",
               [](Graph network) { network.nodes[1].port_boundary_id = 3; });
  test_network("port with wrong direction", [](Graph network) {
    std::swap(network.elements[0].start, network.elements[0].end);
  });
  test_network("two elements at a port, 0D - 1D connection only at the port",
               [&](Graph network) { add_element(network, 1, 0, 3); });
  test_network("end with wrong direction", [](Graph network) {
    std::swap(network.elements[4].start, network.elements[4].end);
  });
  test_network("1D element at the end", [&](Graph network) {
    network.elements[4]       = network.elements[1];
    network.elements[4].start = 4;
    network.elements[4].end   = 6;
  });
  test_network("dead end",
               [](Graph network) { network.nodes[6].type = NetworkNodeType::Interior; });
  test_network("no prescribed pressure", [&](Graph network) {
    network.nodes[6].type = NetworkNodeType::Interior;
    network.nodes[7].type = NetworkNodeType::Interior;
    add_element(network, 4, 6, 7);
  });
  test_network("no port", [&](Graph network) {
    // two 0D elements between two nodes with a prescribed pressure
    add_node(network, dealii::Point<3>(1., 0., 0.));
    add_node(network, dealii::Point<3>(2., 0., 0.));
    network.nodes[9].type = NetworkNodeType::PrescribedPressure;
    add_element(network, 4, 8, 9);
    add_element(network, 4, 8, 6);
  });
  test_network("0D element between port and 1D elements", [](Graph network) {
    network.elements[0]       = network.elements[3];
    network.elements[0].start = 0;
    network.elements[0].end   = 1;
  });
  auto const set_inductance = [](Graph network) {
    network.elements.erase(network.elements.begin() + 1, network.elements.end());
    network.nodes.resize(2);
    network.nodes[1].type = NetworkNodeType::PrescribedPressure;
    network.elements[0]   = NetworkElement();
    NetworkElement & e    = network.elements[0];
    e.start               = 0;
    e.end                 = 1;
    e.radius_start        = 0.01;
    e.radius_end          = 0.01;
  };
  test_network("inductance at the port, implicit coupling", set_inductance, false);
  test_network("inductance at the port, explicit coupling", set_inductance, true);
  test_network("loop", [&](Graph network) { add_element(network, 1, 2, 3); });
  test_network("two ports of one network", [&](Graph network) {
    add_node(network, dealii::Point<3>(0., 0.1, 0.));
    network.nodes[8].type             = NetworkNodeType::Port;
    network.nodes[8].port_boundary_id = 3;
    add_element(network, 1, 8, 2);
  });
  test_network("same boundary ID twice, common end of two independent networks",
               [&](Graph network) {
                 add_node(network, dealii::Point<3>(0., 0.1, 0.));
                 network.nodes[8].type             = NetworkNodeType::Port;
                 network.nodes[8].port_boundary_id = 2;
                 add_element(network, 4, 8, 6);
               });

  std::cout << std::endl << "Comparison with the 3D domain:" << std::endl;
  {
    NetworkGraph const network = read(file_bifurcation);
    double const       area    = M_PI * 0.0086 * 0.0086;
    auto const         test    = [&](std::vector<NetworkOutlet> const & outlets) {
      NetworkCheckResult const result = check_network_ports(network, outlets);
      for(auto const & error : result.errors)
        std::cout << "  error: " << error << std::endl;
      for(auto const & warning : result.warnings)
        std::cout << "  warning: " << warning << std::endl;
      if(result.errors.empty() and result.warnings.empty())
        std::cout << "  ok" << std::endl;
    };
    test({{1, 1., {}}, {2, 1.04 * area, dealii::Point<3>(0.001, 0., 0.)}});
    test({{1, area, {}}});
    test({{2, 1.1 * area, dealii::Point<3>(0.01, 0., 0.)}});
  }

  return 0;
}
