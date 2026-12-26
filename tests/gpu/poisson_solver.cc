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

// All preconditioners except for algebraic multigrid, see poisson_solver.h.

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
    for(unsigned int degree = 1; degree <= (element_type == ElementType::Mixed ? 2 : 3); ++degree)
    {
      std::string const name(elements);
      configurations.push_back({name + ", None", element_type, degree, Preconditioner::None});
      configurations.push_back({name + ", PointJacobi", element_type, degree});

      // The multigrid method on the device for hypercubes is different from the one on the CPU, see
      // the test poisson_device_solver. Only p-multigrid is implemented for several types of cells.
      if(element_type == ElementType::Hypercube)
        configurations.push_back({name + ", ph-multigrid on the CPU",
                                  element_type,
                                  degree,
                                  Preconditioner::Multigrid,
                                  MultigridType::phMG,
                                  Device::CPU});
      else if(element_type == ElementType::Simplex or degree > 1)
        for(Device const device : {Device::GPU, Device::CPU})
          configurations.push_back(
            {name + ", multigrid" + (device == Device::CPU ? " on the CPU" : ""),
             element_type,
             degree,
             Preconditioner::Multigrid,
             element_type == ElementType::Mixed ? MultigridType::pMG : MultigridType::phMG,
             device});
    }

  // discontinuous elements on hypercubes
  for(unsigned int degree = 1; degree <= 4; ++degree)
  {
    auto const add = [&](std::string const &  name,
                         Preconditioner const preconditioner,
                         MultigridType const  multigrid_type = MultigridType::Undefined) {
      configurations.push_back({"DG, hypercubes, " + name,
                                ElementType::Hypercube,
                                degree,
                                preconditioner,
                                multigrid_type,
                                Device::GPU,
                                true /* is_dg */});
    };
    add("None", Preconditioner::None);
    add("PointJacobi", Preconditioner::PointJacobi);
    add("cph-multigrid", Preconditioner::Multigrid, MultigridType::cphMG);
    if(degree > 1)
      add("ph-multigrid", Preconditioner::Multigrid, MultigridType::phMG);
    if(degree == 2)
    {
      add("h-multigrid", Preconditioner::Multigrid, MultigridType::hMG);
      add("cp-multigrid", Preconditioner::Multigrid, MultigridType::cpMG);
      add("pc-multigrid", Preconditioner::Multigrid, MultigridType::pcMG);
    }
  }

  // discontinuous elements on other types of cells
  for(auto const & [element_type, elements] : {std::make_pair(ElementType::Simplex, "simplices"),
                                               std::make_pair(ElementType::Mixed, "mixed")})
    for(unsigned int degree = 1; degree <= (element_type == ElementType::Mixed ? 2 : 3); ++degree)
    {
      auto const add = [&](std::string const &  name,
                           Preconditioner const preconditioner,
                           MultigridType const  multigrid_type = MultigridType::Undefined,
                           Device const         device         = Device::GPU) {
        configurations.push_back({"DG, " + std::string(elements) + ", " + name,
                                  element_type,
                                  degree,
                                  preconditioner,
                                  multigrid_type,
                                  device,
                                  true /* is_dg */});
      };
      add("None", Preconditioner::None);
      add("PointJacobi", Preconditioner::PointJacobi);
      if(element_type == ElementType::Mixed)
      {
        if(degree > 1)
          add("p-multigrid", Preconditioner::Multigrid, MultigridType::pMG);
        continue;
      }
      add("cph-multigrid", Preconditioner::Multigrid, MultigridType::cphMG);
      add("cph-multigrid on the CPU", Preconditioner::Multigrid, MultigridType::cphMG, Device::CPU);
      if(degree == 2)
      {
        add("ph-multigrid", Preconditioner::Multigrid, MultigridType::phMG);
        add("h-multigrid", Preconditioner::Multigrid, MultigridType::hMG);
        add("cp-multigrid", Preconditioner::Multigrid, MultigridType::cpMG);
        add("pc-multigrid", Preconditioner::Multigrid, MultigridType::pcMG);
      }
    }

  // solvers for non-symmetric operators
  for(auto const & [linear_solver, name] : {std::make_pair(LinearSolver::GMRES, "GMRES"),
                                            std::make_pair(LinearSolver::FGMRES, "FGMRES"),
                                            std::make_pair(LinearSolver::BiCGStab, "BiCGStab")})
    for(bool const is_dg : {false, true})
      for(Preconditioner const preconditioner :
          {Preconditioner::PointJacobi, Preconditioner::Multigrid})
        for(ElementType const element_type : {ElementType::Hypercube, ElementType::Simplex})
          configurations.push_back(
            {std::string(is_dg ? "DG, " : "") +
               (element_type == ElementType::Hypercube ? "hypercubes, " : "simplices, ") +
               (preconditioner == Preconditioner::Multigrid ? "multigrid, " : "PointJacobi, ") +
               name,
             element_type,
             2 /* degree */,
             preconditioner,
             is_dg ? MultigridType::cphMG : MultigridType::phMG,
             Device::GPU,
             is_dg,
             linear_solver});

  return configurations;
}
} // namespace
} // namespace ExaDG
