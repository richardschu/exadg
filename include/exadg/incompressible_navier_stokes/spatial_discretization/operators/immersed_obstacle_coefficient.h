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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_IMMERSED_OBSTACLE_COEFFICIENT_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_IMMERSED_OBSTACLE_COEFFICIENT_H_

// C/C++
#include <map>
#include <memory>

// deal.II
#include <deal.II/hp/fe_collection.h>
#include <deal.II/lac/full_matrix.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/user_interface/immersed_obstacle.h>
#include <exadg/operators/cell_coefficient.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Coefficient of the pressure Poisson operator for a momentum equation with the penalty term
 * sigma (u - u_s) of an obstacle. With the factor alpha of the mass term, the velocity is
 *
 *   u = 1/(alpha + sigma) (... - grad(p)) .
 *
 * The coefficient is scaled such that it is one outside of the obstacle, i.e.,
 *
 *   beta = alpha / (alpha + sigma) .
 *
 * It is averaged over the cells. The arithmetic average is the coefficient of the Galerkin operator
 * for the functions of a coarser mesh.
 *
 * A cell with few seed points does not block all modes of the velocity. With the mass matrix M and
 * the matrix R of the penalty term in the cell, the coefficient is then the mean value of the
 * eigenvalues of (M + 1/alpha R)^{-1} M, i.e., one for modes that vanish in all points. A smaller
 * coefficient would make projection methods unstable.
 */
template<int dim>
class ImmersedObstacleCoefficient : public CellCoefficient<dim>
{
public:
  ImmersedObstacleCoefficient(std::shared_ptr<ImmersedObstacle<dim> const> obstacle,
                              dealii::hp::FECollection<dim> const &        fe_velocity);

  /*
   * Set time and alpha. Returns true if the coefficient has changed.
   */
  bool
  update(double const time, double const scaling_factor_mass);

  /*
   * The coefficients change with the next call of update() after the mesh has been moved.
   */
  void
  update_after_grid_motion();

  void
  evaluate(std::vector<double> &              coefficients,
           dealii::Triangulation<dim> const & triangulation,
           dealii::Mapping<dim> const &       mapping,
           unsigned int const                 level) const final;

private:
  void
  evaluate_mask(std::vector<double> &              coefficients,
                dealii::Triangulation<dim> const & triangulation,
                dealii::Mapping<dim> const &       mapping,
                unsigned int const                 level) const;

  void
  evaluate_seed_points(std::vector<double> &              coefficients,
                       dealii::Triangulation<dim> const & triangulation,
                       dealii::Mapping<dim> const &       mapping) const;

  std::shared_ptr<ImmersedObstacle<dim> const> obstacle;

  // Scalar element of a component of the velocity and its mass matrix divided by the volume of the
  // cell for each type of cell, identified by the number of vertices.
  struct ScalarElement
  {
    std::shared_ptr<dealii::FiniteElement<dim>> fe;
    dealii::FullMatrix<double>                  mass_matrix;
  };
  std::map<unsigned int, ScalarElement> scalar_elements;

  double time  = 0.0;
  double alpha = 0.0;

  bool mesh_has_moved = false;

  // The levels of p-multigrid methods share the triangulation.
  mutable std::map<std::pair<dealii::Triangulation<dim> const *, unsigned int>, std::vector<double>>
    cache;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_IMMERSED_OBSTACLE_COEFFICIENT_H_ \
        */
