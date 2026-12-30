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

// Linear elasticity on hypercubes with all preconditioners, see structure_solver.h.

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

  // preconditioners for the linear problem
  Configuration linear{"linear", MaterialType::StVenantKirchhoff, false};
  add(configurations, linear, ", no preconditioner", [&](auto & c) {
    c.preconditioner = Preconditioner::None;
  });
  for(unsigned int degree = 1;
      degree <= Structure::Parameters::get_max_degree_device(ElementType::Hypercube);
      ++degree)
    add(configurations, linear, ", Jacobi, degree " + std::to_string(degree), [&](auto & c) {
      c.degree = degree;
    });
  // the diagonal is computed by a different kernel without hanging nodes
  for(unsigned int degree = 1;
      degree <= Structure::Parameters::get_max_degree_device(ElementType::Hypercube);
      ++degree)
    add(configurations,
        linear,
        ", Jacobi, no hanging nodes, variable stiffness, degree " + std::to_string(degree),
        [&](auto & c) {
          c.degree             = degree;
          c.hanging_nodes      = false;
          c.variable_stiffness = true;
        });
  add(configurations, linear, ", Jacobi on the CPU", [&](auto & c) {
    c.preconditioner_device = Device::CPU;
  });
  add(configurations, linear, ", variable stiffness", [&](auto & c) {
    c.variable_stiffness = true;
  });
  for(auto const & [type, name] : {std::make_pair(MultigridType::hMG, ", h-multigrid"),
                                   std::make_pair(MultigridType::pMG, ", p-multigrid"),
                                   std::make_pair(MultigridType::hpMG, ", hp-multigrid"),
                                   std::make_pair(MultigridType::phMG, ", ph-multigrid")})
    add(configurations, linear, name, [&, type = type](auto & c) {
      c.preconditioner = mg;
      c.multigrid_type = type;
      c.degree         = 3;
    });
  add(configurations, linear, ", h-multigrid, variable stiffness", [&](auto & c) {
    c.preconditioner     = mg;
    c.multigrid_type     = MultigridType::hMG;
    c.variable_stiffness = true;
  });
  add(configurations, linear, ", normal Dirichlet condition, Jacobi", [&](auto & c) {
    c.dirichlet_normal = true;
  });
  add(configurations,
      linear,
      ", normal Dirichlet condition, Jacobi, no hanging nodes",
      [&](auto & c) {
        c.dirichlet_normal = true;
        c.hanging_nodes    = false;
      });
  add(configurations, linear, ", normal Dirichlet condition, h-multigrid", [&](auto & c) {
    c.dirichlet_normal = true;
    c.preconditioner   = mg;
    c.multigrid_type   = MultigridType::hMG;
  });
  add(configurations, linear, ", ph-multigrid on the CPU", [&](auto & c) {
    c.preconditioner        = mg;
    c.multigrid_type        = MultigridType::phMG;
    c.preconditioner_device = Device::CPU;
  });

  return configurations;
}
} // namespace
} // namespace ExaDG
