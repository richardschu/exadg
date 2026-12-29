/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_FIELD_FUNCTIONS_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_FIELD_FUNCTIONS_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/user_interface/immersed_obstacle.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim>
struct FieldFunctions
{
  /*
   * The function initial_solution_velocity is used to initialize the velocity field at the
   * beginning of the simulation.
   */
  std::shared_ptr<dealii::Function<dim>> initial_solution_velocity;

  /*
   * The function initial_solution_pressure is used to initialize the pressure field at the
   * beginning of the simulation.
   */
  std::shared_ptr<dealii::Function<dim>> initial_solution_pressure;

  /*
   * The function analytical_solution_pressure is used to adjust the pressure level in the special
   * case of ...
   *   ... pure Dirichlet boundary conditions (where the pressure is only defined up to an additive
   * constant) and
   *   ... if an analytical solution for the pressure is available.
   */
  std::shared_ptr<dealii::Function<dim>> analytical_solution_pressure;

  /*
   * Analytical solution of the velocity. It is e.g. used by TimeIntInterpolateAnalyticalSolution
   * that interpolates the analytical solution instead of computing the solution.
   */
  std::shared_ptr<dealii::Function<dim>> analytical_solution_velocity;

  /*
   * The function right_hand_side is used to evaluate the body force term on the right-hand side of
   * the momentum equation of the incompressible Navier-Stokes equations.
   */
  std::shared_ptr<dealii::Function<dim>> right_hand_side;
  std::shared_ptr<dealii::Function<dim>> gravitational_force; // Boussinesq term

  /*
   * Optional prescribed spatially varying kinematic viscosity nu(x) used when
   * Parameters::prescribed_viscosity == true.
   */
  std::shared_ptr<dealii::Function<dim>> viscosity;

  /*
   * Optional piecewise-constant viscosity lookup by cell material_id (used when
   * Parameters::prescribed_viscosity == true and non-empty). Guarantees exact
   * subdomain and interface face weighting on high-order curved fitted meshes.
   */
  std::map<dealii::types::material_id, double> material_viscosities;

  /*
   * Optional obstacle that is not resolved by the mesh.
   */
  std::shared_ptr<ImmersedObstacle<dim>> immersed_obstacle;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_FIELD_FUNCTIONS_H_ */
