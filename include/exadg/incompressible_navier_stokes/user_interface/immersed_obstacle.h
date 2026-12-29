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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_IMMERSED_OBSTACLE_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_IMMERSED_OBSTACLE_H_

// C/C++
#include <vector>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Description of an obstacle:
 *   Mask       = coefficient sigma(x,t) that is evaluated in the quadrature points
 *   SeedPoints = points x_p(t) with the coefficients c_p = sigma_p * w_p, where w_p is the volume
 *                that the point represents
 */
enum class ImmersedObstacleType
{
  Mask,
  SeedPoints
};

/*
 * Seed points of an obstacle at a fixed time.
 */
template<int dim>
struct ImmersedObstaclePoints
{
  std::vector<dealii::Point<dim>>     positions;
  std::vector<double>                 coefficients;
  std::vector<double>                 volumes;
  std::vector<dealii::Tensor<1, dim>> velocities;
};

/*
 * Obstacle in the fluid domain that is not resolved by the mesh. The momentum equation is extended
 * by the penalty term
 *
 *   sigma (u - u_s) ,
 *
 * where sigma >= 0 has the unit 1/s and vanishes outside of the obstacle and u_s is the velocity of
 * the obstacle. The state of the obstacle is a prescribed function of time.
 */
template<int dim>
class ImmersedObstacle
{
public:
  virtual ~ImmersedObstacle() = default;

  virtual ImmersedObstacleType
  get_type() const = 0;

  /*
   * Position, coefficients, or velocities depend on time.
   */
  virtual bool
  is_time_dependent() const
  {
    return false;
  }

  /*
   * ImmersedObstacleType::Mask
   */
  virtual double
  get_coefficient(dealii::Point<dim> const & /* point */, double const /* time */) const
  {
    AssertThrow(false, dealii::ExcMessage("Has to be overwritten by derived class."));
    return 0.0;
  }

  virtual dealii::Tensor<1, dim>
  get_velocity(dealii::Point<dim> const & /* point */, double const /* time */) const
  {
    return dealii::Tensor<1, dim>();
  }

  /*
   * ImmersedObstacleType::SeedPoints: Returns the points that are provided by the calling process.
   * A point has to be returned by one process only, which does not have to own the cell around the
   * point. Points outside of the domain are ignored.
   */
  virtual ImmersedObstaclePoints<dim>
  get_points(double const /* time */) const
  {
    AssertThrow(false, dealii::ExcMessage("Has to be overwritten by derived class."));
    return ImmersedObstaclePoints<dim>();
  }
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_IMMERSED_OBSTACLE_H_ */
