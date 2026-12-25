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

// Algebraic multigrid as preconditioner and as coarse grid solver, see structure_solver.h.

#include "structure_solver.h"

namespace ExaDG
{
namespace
{
template<int dim>
std::vector<Configuration>
create_configurations()
{
  std::vector<Configuration> configurations;

  for(auto const & [element_type, element_name] :
      {std::make_pair(ElementType::Hypercube, "hypercubes"),
       std::make_pair(ElementType::Simplex, "simplices"),
       std::make_pair(ElementType::Mixed, "mixed mesh")})
  {
    Configuration elements{element_name, MaterialType::StVenantKirchhoff, false};
    elements.element_type = element_type;
    elements.n_refine     = dim == 2 ? 4 : 2;

    // the coarsest level is the finest mesh with linear elements
    Configuration multigrid(elements);
    multigrid.preconditioner = Preconditioner::Multigrid;
    multigrid.multigrid_type = MultigridType::pMG;
    multigrid.n_refine       = dim == 2 ? 5 : 3;

    add(configurations, elements, ", linear, AMG", [&](auto & c) {
      c.preconditioner = Preconditioner::AMG;
    });
    add(configurations, multigrid, ", linear, p-multigrid, coarse solver AMG", [&](auto & c) {
      c.coarse_solver_amg = MultigridCoarseGridSolver::AMG;
    });

    if(element_type != ElementType::Hypercube)
      continue;

    add(configurations, elements, ", linear, AMG with two cycles", [&](auto & c) {
      c.preconditioner = Preconditioner::AMG;
      c.n_cycles_amg   = 2;
    });
    add(configurations, elements, ", linear, AMG with ILU", [&](auto & c) {
      c.preconditioner = Preconditioner::AMG;
      c.smoother_amg   = "ILU";
    });
    add(configurations, elements, ", linear, AMG on the CPU", [&](auto & c) {
      c.preconditioner        = Preconditioner::AMG;
      c.preconditioner_device = Device::CPU;
    });
    add(configurations,
        multigrid,
        ", linear, p-multigrid, coarse solver CG with AMG",
        [&](auto & c) { c.coarse_solver_amg = MultigridCoarseGridSolver::CG; });
    add(configurations,
        multigrid,
        ", linear, p-multigrid, coarse solver GMRES with AMG",
        [&](auto & c) { c.coarse_solver_amg = MultigridCoarseGridSolver::GMRES; });
    // the matrix changes in every Newton iteration
    add(configurations, elements, ", compressible neo-Hookean, AMG", [&](auto & c) {
      c.material          = MaterialType::CompressibleNeoHookean;
      c.large_deformation = true;
      c.preconditioner    = Preconditioner::AMG;
    });
    add(configurations,
        elements,
        ", compressible neo-Hookean, follower loads, p-multigrid, coarse solver AMG",
        [&](auto & c) {
          c.material          = MaterialType::CompressibleNeoHookean;
          c.large_deformation = true;
          c.follower_loads    = true;
          c.preconditioner    = Preconditioner::Multigrid;
          c.multigrid_type    = MultigridType::pMG;
          c.coarse_solver_amg = MultigridCoarseGridSolver::AMG;
        });
  }

  return configurations;
}
} // namespace
} // namespace ExaDG
