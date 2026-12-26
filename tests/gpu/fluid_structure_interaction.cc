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
 * Runs the test cases of the application "piston" of the fluid-structure interaction solver with
 * Device = GPU, and compares the errors of the fluid and the structure with the ones on the CPU.
 */

// C/C++
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// ExaDG
#include <exadg/fluid_structure_interaction/driver.h>
#include <exadg/utilities/general_parameters.h>

// application
#include "../../applications/fluid_structure_interaction/piston/application.h"

namespace ExaDG
{
namespace
{
typedef std::vector<std::pair<std::string, std::string>> Replacements;

/**
 * Returns the text of a file next to the application.
 */
std::string
read_input(std::string const & name)
{
  std::string directory = __FILE__;
  directory.erase(directory.rfind("tests/gpu"));

  std::ifstream file(directory + "applications/fluid_structure_interaction/piston/tests/" + name +
                     ".json");
  AssertThrow(file.good(), dealii::ExcMessage("Input file not found."));

  std::stringstream text;
  text << file.rdbuf();
  return text.str();
}

/**
 * Returns the errors printed by the application.
 */
template<int dim>
std::vector<double>
run(std::string input, Replacements const & replacements, MPI_Comm const & mpi_comm)
{
  for(auto const & [text, replacement] : replacements)
  {
    std::size_t const position = input.find(text);
    AssertThrow(position != std::string::npos, dealii::ExcMessage("Parameter not found."));
    input.replace(position, text.size(), replacement);
  }

  std::string const input_file = "fluid_structure_interaction_input.json";
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    std::ofstream(input_file) << input;
  MPI_Barrier(mpi_comm);

  std::ostringstream output;
  std::streambuf *   buffer = std::cout.rdbuf(output.rdbuf());
  {
    GeneralParameters const general(input_file, true /* gpu_is_implemented */);
    AssertThrow(general.dim == dim, dealii::ExcMessage("Wrong dimension."));

    auto const application = std::make_shared<FSI::Application<dim, double>>(input_file, mpi_comm);

    FSI::Driver<dim, double> driver(input_file, mpi_comm, application, true /* is_test */);
    driver.setup();
    driver.solve();
  }
  std::cout.rdbuf(buffer);

  MPI_Barrier(mpi_comm);
  if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    std::remove(input_file.c_str());

  std::vector<double> errors;

  std::istringstream lines(output.str());
  std::string const  key = "Absolute error (L2-norm):";
  for(std::string line; std::getline(lines, line);)
    if(line.find(key) != std::string::npos)
      errors.push_back(std::stod(line.substr(line.find(key) + key.size())));

  return errors;
}

template<int dim>
void
test(std::string const &  name,
     std::string const &  input_name,
     Replacements const & replacements_all,
     std::string const &  devices,
     MPI_Comm const &     mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  std::string const input = read_input(input_name);

  // The output of the driver contains the errors on the first rank only.
  Replacements replacements_gpu = replacements_all;
  replacements_gpu.emplace_back("\"IsTest\"", devices + ", \"IsTest\"");

  std::vector<double> const cpu = run<dim>(input, replacements_all, mpi_comm);
  std::vector<double> const gpu = run<dim>(input, replacements_gpu, mpi_comm);

  bool   sizes_match = cpu.size() == gpu.size() and cpu.size() >= 3;
  double difference  = 0.0;
  if(sizes_match)
    for(unsigned int i = 0; i < cpu.size(); ++i)
      difference = std::max(difference, std::abs(cpu[i] - gpu[i]) / std::abs(cpu[i]));

  if(std::getenv("VERBOSE") != nullptr)
  {
    for(unsigned int i = 0; i < std::min(cpu.size(), gpu.size()); ++i)
      pcout << "    " << cpu[i] << " " << gpu[i] << std::endl;
  }

  pcout << "  " << name << ": "
        << (sizes_match and difference < 1.0e-3 ? "OK" : "FAILED (difference of the errors)")
        << std::endl;
}
} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  using namespace ExaDG;

  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  MPI_Comm const comm = MPI_COMM_WORLD;

  std::string const gpu = "\"Device\": \"GPU\"";

  Replacements const elasticity = {
    {"\"MeshMovementType\": \"Poisson\"", "\"MeshMovementType\": \"Elasticity\""}};

  try
  {
    test<2>("coupled fluid solver", "coupled_implicit", {}, gpu, comm);
    test<2>(
      "coupled fluid solver, mesh motion by elasticity", "coupled_implicit", elasticity, gpu, comm);
    test<2>("coupled fluid solver, structure on the CPU",
            "coupled_implicit",
            {},
            gpu + ", \"DeviceStructure\": \"CPU\"",
            comm);
    test<2>("coupled fluid solver, only mesh motion on the GPU",
            "coupled_implicit",
            {},
            "\"DeviceMeshMotion\": \"GPU\"",
            comm);
    test<2>("dual splitting, implicit pressure-structure coupling",
            "dual_splitting_implicit_pressure_structure",
            {},
            gpu,
            comm);
    test<2>("monolithic, coupled fluid solver", "monolithic_coupled_implicit", {}, gpu, comm);
    test<2>("monolithic, dual splitting", "monolithic_dual_splitting_ips", {}, gpu, comm);
    test<2>("mixed meshes, coupled fluid solver", "piston_mixed_coupled_implicit", {}, gpu, comm);
    test<3>(
      "3D, monolithic, coupled fluid solver", "monolithic_coupled_implicit_3d", {}, gpu, comm);
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}
