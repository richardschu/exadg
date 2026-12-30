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

// All materials on hypercubes, see structure_solver.h.

#include "structure_solver.h"

namespace ExaDG
{
namespace
{
template<int dim>
std::vector<Configuration>
create_configurations()
{
  auto const mg = Preconditioner::Multigrid;

  std::vector<Configuration> configurations;

  // materials for nonlinear problems
  for(auto const & [material, name] :
      {std::make_pair(MaterialType::StVenantKirchhoff, "St. Venant-Kirchhoff"),
       std::make_pair(MaterialType::CompressibleNeoHookean, "compressible neo-Hookean"),
       std::make_pair(MaterialType::IncompressibleNeoHookean, "incompressible neo-Hookean"),
       std::make_pair(MaterialType::IncompressibleFibrousTissue, "fibrous tissue")})
  {
    if(material == MaterialType::IncompressibleFibrousTissue and dim != 3)
      continue;

    Configuration const nonlinear{name, material};
    add(configurations, nonlinear, ", Jacobi", [&](auto &) {});
    add(configurations, nonlinear, ", Jacobi, no hanging nodes", [&](auto & c) {
      c.hanging_nodes = false;
    });
    add(configurations, nonlinear, ", ph-multigrid", [&](auto & c) {
      c.preconditioner = mg;
      c.multigrid_type = MultigridType::phMG;
    });
    add(configurations, nonlinear, ", follower loads, h-multigrid", [&](auto & c) {
      c.preconditioner = mg;
      c.multigrid_type = MultigridType::hMG;
      c.follower_loads = true;
    });
    add(configurations, nonlinear, ", normal Dirichlet condition, ph-multigrid", [&](auto & c) {
      c.preconditioner   = mg;
      c.multigrid_type   = MultigridType::phMG;
      c.dirichlet_normal = true;
    });
    if(material != MaterialType::StVenantKirchhoff)
      add(configurations, nonlinear, ", spatial integration, h-multigrid", [&](auto & c) {
        c.preconditioner      = mg;
        c.multigrid_type      = MultigridType::hMG;
        c.spatial_integration = true;
      });
  }

  return configurations;
}
} // namespace
} // namespace ExaDG
