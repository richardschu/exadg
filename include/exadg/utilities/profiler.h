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

#ifndef EXADG_UTILITIES_PROFILER_H_
#define EXADG_UTILITIES_PROFILER_H_

// deal.II
#include <deal.II/base/conditional_ostream.h>

// C/C++
#include <memory>
#include <string>

namespace ExaDG
{
/**
 * Measures the wall time and the number of calls of parts of the code, including the parts of a
 * solver such as the operators and smoothers on all levels of multigrid. In contrast to TimerTree,
 * nested parts are detected automatically: a part measured while another one is measured becomes a
 * child of the latter.
 *
 * The profiler is switched on by the environment variable `EXADG_PROFILE=1`. The program then waits
 * for the device (GPU) at the beginning and at the end of every part, i.e. the total time
 * increases. Otherwise, the costs are negligible.
 *
 * Usage: A part of the code is measured until the end of the scope of a variable
 *
 *   ProfilerScope const scope("Smoother");
 */
class Profiler
{
public:
  static bool
  is_enabled()
  {
    return enabled;
  }

  /**
   * Prints the results of the process that prints to `pcout` if the profiler is switched on.
   */
  static void
  print(dealii::ConditionalOStream const & pcout);

private:
  friend class ProfilerScope;

  static void
  start(std::string const & name);

  static void
  stop();

  static bool const enabled;
};

class ProfilerScope
{
public:
  explicit ProfilerScope(char const * name)
  {
    if(Profiler::is_enabled())
      Profiler::start(name);
  }

  /**
   * E.g. for the levels of multigrid.
   */
  ProfilerScope(char const * name, unsigned int const index)
  {
    if(Profiler::is_enabled())
      Profiler::start(name + (" " + std::to_string(index)));
  }

  ~ProfilerScope()
  {
    if(Profiler::is_enabled())
      Profiler::stop();
  }

  ProfilerScope(ProfilerScope const &) = delete;
  ProfilerScope &
  operator=(ProfilerScope const &) = delete;
};

} // namespace ExaDG

#endif /* EXADG_UTILITIES_PROFILER_H_ */
