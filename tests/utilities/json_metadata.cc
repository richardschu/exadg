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

// Round trip of the JSON metadata used for restart and prestress files: all
// values have to be read back bitwise identical, and missing or malformed
// entries have to give an error.

// C/C++
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/time_integration/json_metadata.h>

using namespace ExaDG;

bool
bitwise_equal(double const a, double const b)
{
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

int
main(int argc, char * argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  std::vector<double> const doubles = {0.1,
                                       -1.0 / 3.0,
                                       M_PI * 1e-7,
                                       -0.0,
                                       std::numeric_limits<double>::max(),
                                       std::numeric_limits<double>::min(),
                                       std::numeric_limits<double>::denorm_min(),
                                       5e-320};

  JsonMetadata metadata("Test of the JSON metadata.");
  for(unsigned int i = 0; i < doubles.size(); ++i)
    metadata.put("double_" + std::to_string(i), doubles[i]);
  metadata.put("doubles", doubles);
  metadata.put("invalid", dealii::numbers::invalid_unsigned_int);
  metadata.put("unsigned", 42u);
  metadata.put("integer", -7);
  metadata.put("bool", true);
  metadata.put("enum", TriangulationType::FullyDistributed);
  JsonMetadata child;
  child.put("value", 2.5);
  metadata.put("child", child);

  std::string const filename = "json_metadata_test.json";
  metadata.write(filename);
  JsonMetadata const read = JsonMetadata::read(filename);

  bool all_identical = true;
  for(unsigned int i = 0; i < doubles.size(); ++i)
    all_identical =
      all_identical and bitwise_equal(doubles[i], read.get_double("double_" + std::to_string(i)));
  std::vector<double> const doubles_read = read.get_double_vector("doubles");
  all_identical                          = all_identical and doubles_read.size() == doubles.size();
  for(unsigned int i = 0; i < doubles.size() and i < doubles_read.size(); ++i)
    all_identical = all_identical and bitwise_equal(doubles[i], doubles_read[i]);
  std::cout << "Doubles bitwise identical: " << (all_identical ? "yes" : "no") << "\n";

  std::cout << "invalid unsigned: "
            << (read.get_integer<unsigned int>("invalid") == dealii::numbers::invalid_unsigned_int)
            << "\n"
            << "unsigned: " << read.get_integer<unsigned int>("unsigned") << "\n"
            << "integer: " << read.get_integer<int>("integer") << "\n"
            << "bool: " << read.get_bool("bool") << "\n"
            << "enum: "
            << (read.get_enum<TriangulationType>("enum") == TriangulationType::FullyDistributed)
            << "\n"
            << "child value: " << read.get_child("child").get_double("value") << "\n"
            << "description: " << read.get_string("description") << "\n";

  // Errors for missing and malformed entries.
  try
  {
    read.get_double("missing");
    std::cout << "No error for a missing entry.\n";
  }
  catch(std::exception const &)
  {
    std::cout << "Error for a missing entry.\n";
  }
  try
  {
    read.get_double("description");
    std::cout << "No error for a malformed number.\n";
  }
  catch(std::exception const &)
  {
    std::cout << "Error for a malformed number.\n";
  }

  return 0;
}
