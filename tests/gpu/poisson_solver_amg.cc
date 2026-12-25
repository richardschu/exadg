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

// Algebraic multigrid as preconditioner and as coarse grid solver, see poisson_solver.h.

#include "poisson_solver.h"

namespace ExaDG
{
namespace
{
template<int dim>
std::vector<Configuration>
create_configurations()
{
  std::vector<Configuration> configurations;

  for(auto const & [element_type, elements] : {std::make_pair(ElementType::Hypercube, "hypercubes"),
                                               std::make_pair(ElementType::Simplex, "simplices"),
                                               std::make_pair(ElementType::Mixed, "mixed")})
    for(bool const is_dg : {false, true})
    {
      Configuration config;
      config.element_type = element_type;
      config.is_dg        = is_dg;

      auto const add = [&, elements = elements](std::string const & name, auto const & modify) {
        Configuration copy(config);
        copy.name = std::string(is_dg ? "DG, " : "") + elements + ", " + name;
        modify(copy);
        configurations.push_back(copy);
      };

      add("AMG", [&](Configuration & c) {
        c.degree         = 1;
        c.preconditioner = Preconditioner::AMG;
        c.n_refine       = is_dg ? (dim == 2 ? 4 : 2) : (dim == 2 ? 5 : 3);
      });

      // the coarsest level is the finest mesh with linear continuous elements
      config.preconditioner = Preconditioner::Multigrid;
      config.multigrid_type = is_dg ? MultigridType::cpMG : MultigridType::pMG;
      config.n_refine       = dim == 2 ? 5 : 3;
      if(is_dg and element_type == ElementType::Mixed)
        continue;
      add("p-multigrid, coarse solver AMG",
          [&](Configuration & c) { c.coarse_solver_amg = MultigridCoarseGridSolver::AMG; });
      if(not(is_dg))
        add("p-multigrid, coarse solver CG with AMG",
            [&](Configuration & c) { c.coarse_solver_amg = MultigridCoarseGridSolver::CG; });
    }

  return configurations;
}
} // namespace
} // namespace ExaDG
