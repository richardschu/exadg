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

// ExaDG
#include <exadg/utilities/profiler.h>

// Kokkos
#include <Kokkos_Core.hpp>

// C/C++
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <vector>

namespace ExaDG
{
namespace
{
typedef std::chrono::steady_clock Clock;

struct Part
{
  std::string                        name;
  Part *                             parent  = nullptr;
  double                             time    = 0.0;
  unsigned long long                 n_calls = 0;
  Clock::time_point                  start;
  std::vector<std::unique_ptr<Part>> children;
};

Part &
get_root()
{
  static Part root;
  return root;
}

Part * current = nullptr;

void
print_children(dealii::ConditionalOStream const & pcout,
               Part const &                       part,
               unsigned int const                 depth)
{
  for(auto const & child : part.children)
  {
    int const width = 60;

    std::string const name = std::string(2 * depth, ' ') + child->name;
    pcout << std::left << std::setw(width) << name << std::right << std::fixed
          << std::setprecision(4) << std::setw(10) << child->time << " s" << std::setw(10)
          << child->n_calls << " calls";
    if(part.time > 0.0)
      pcout << std::setprecision(1) << std::setw(8) << 100.0 * child->time / part.time << " %";
    pcout << std::endl;

    print_children(pcout, *child, depth + 1);
  }
}
} // namespace

bool const Profiler::enabled = []() {
  char const * value = std::getenv("EXADG_PROFILE");
  return value != nullptr and std::string(value) != "0";
}();

void
Profiler::start(std::string const & name)
{
  Kokkos::fence();

  if(current == nullptr)
    current = &get_root();

  Part * part = nullptr;
  for(auto const & child : current->children)
    if(child->name == name)
      part = child.get();

  if(part == nullptr)
  {
    current->children.push_back(std::make_unique<Part>());
    part         = current->children.back().get();
    part->name   = name;
    part->parent = current;
  }

  current        = part;
  current->start = Clock::now();
}

void
Profiler::stop()
{
  Kokkos::fence();

  current->time += std::chrono::duration<double>(Clock::now() - current->start).count();
  ++current->n_calls;
  current = current->parent;
}

void
Profiler::print(dealii::ConditionalOStream const & pcout)
{
  if(not(enabled))
    return;

  pcout << std::endl << "Profile (process that prints the output):" << std::endl << std::endl;
  print_children(pcout, get_root(), 0);
  pcout << std::endl;
}

} // namespace ExaDG
