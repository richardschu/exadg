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

// Simplices and meshes with several types of cells, see structure_solver.h.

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

  // other types of cells
  for(auto const & [element_type, element_name] :
      {std::make_pair(ElementType::Simplex, "simplices"),
       std::make_pair(ElementType::Mixed, "mixed mesh")})
  {
    // the multigrid levels of meshes with several types of cells differ in the degree only
    bool const    is_simplex = element_type == ElementType::Simplex;
    Configuration elements{element_name, MaterialType::StVenantKirchhoff, false};
    elements.element_type = element_type;

    add(configurations, elements, ", linear, Jacobi, degree 1", [&](auto & c) { c.degree = 1; });
    add(configurations, elements, ", linear, Jacobi, degree 2", [&](auto &) {});
    if(is_simplex)
      add(configurations, elements, ", linear, Jacobi, degree 3", [&](auto & c) { c.degree = 3; });
    add(configurations, elements, ", linear, variable stiffness", [&](auto & c) {
      c.variable_stiffness = true;
    });
    add(configurations, elements, ", linear, p-multigrid", [&](auto & c) {
      c.preconditioner = mg;
      c.multigrid_type = MultigridType::pMG;
    });
    add(configurations, elements, ", linear, normal Dirichlet condition, Jacobi", [&](auto & c) {
      c.dirichlet_normal = true;
    });
    if(is_simplex)
    {
      add(configurations, elements, ", linear, h-multigrid", [&](auto & c) {
        c.preconditioner = mg;
        c.multigrid_type = MultigridType::hMG;
      });
      add(configurations, elements, ", linear, ph-multigrid", [&](auto & c) {
        c.preconditioner = mg;
        c.multigrid_type = MultigridType::phMG;
      });
    }
    for(auto const & [material, name] :
        {std::make_pair(MaterialType::CompressibleNeoHookean, "compressible neo-Hookean"),
         std::make_pair(MaterialType::IncompressibleFibrousTissue, "fibrous tissue")})
      if(material != MaterialType::IncompressibleFibrousTissue or dim == 3)
        add(configurations,
            elements,
            std::string(", ") + name + ", follower loads, multigrid",
            [&](auto & c) {
              c.material          = material;
              c.large_deformation = true;
              c.preconditioner    = mg;
              c.multigrid_type    = is_simplex ? MultigridType::phMG : MultigridType::pMG;
              c.follower_loads    = true;
            });
  }

  return configurations;
}
} // namespace
} // namespace ExaDG
