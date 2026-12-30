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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_OBSTACLE_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_OBSTACLE_H_

// C/C++
#include <cmath>

// ExaDG
#include <exadg/incompressible_navier_stokes/user_interface/immersed_obstacle.h>

namespace ExaDG
{
namespace IncNS
{
namespace ImmersedObstacleApplication
{
enum class MotionType
{
  None,
  Translation,
  Rotation
};

/*
 * Box [begin, end], or the ball inscribed in a cube if `is_ball`, that is fixed or moves as a rigid
 * body:
 *   Translation = displacement amplitude * s(t) in the direction of `direction`
 *   Rotation    = rotation in the x-y plane around `center` by the angle amplitude * s(t)
 * with s(t) = 1/2 (1 - cos(2 pi t / period)), such that the motion starts at rest.
 */
template<int dim>
struct BoxData
{
  dealii::Point<dim> begin;
  dealii::Point<dim> end;
  bool               is_ball = false;

  double sigma = 1.e5;

  // ImmersedObstacleType::Mask: width of the smooth transition, 0 = discontinuous coefficient
  double transition_width = 0.0;

  // ImmersedObstacleType::SeedPoints: distance of the points of a regular lattice. The distance is
  // adjusted in each direction such that the box consists of equal cells with the points in the
  // center, or in the corners with the weights of the trapezoidal rule, such that there are points
  // on the surface.
  double point_distance    = 1.e-3;
  bool   points_on_surface = false;

  MotionType             motion    = MotionType::None;
  double                 amplitude = 0.0;
  double                 period    = 1.0;
  dealii::Tensor<1, dim> direction;
  dealii::Point<dim>     center;
};

template<int dim>
class BoxObstacle : public ImmersedObstacle<dim>
{
public:
  BoxObstacle(ImmersedObstacleType const type, BoxData<dim> const & data, MPI_Comm const & mpi_comm)
    : type(type), data(data)
  {
    if(type != ImmersedObstacleType::SeedPoints)
      return;

    std::array<unsigned int, dim> n_cells, n;
    double                        volume_cell = 1.0;
    unsigned int                  n_points    = 1;
    for(unsigned int d = 0; d < dim; ++d)
    {
      double const length = data.end[d] - data.begin[d];
      n_cells[d] =
        std::max(1u, static_cast<unsigned int>(std::round(length / data.point_distance)));
      n[d] = n_cells[d] + (data.points_on_surface ? 1 : 0);
      volume_cell *= length / n_cells[d];
      n_points *= n[d];
    }

    // distribute the points
    unsigned int const rank    = dealii::Utilities::MPI::this_mpi_process(mpi_comm);
    unsigned int const n_ranks = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
    for(unsigned int i = rank; i < n_points; i += n_ranks)
    {
      dealii::Point<dim> p;
      double             volume = volume_cell;
      for(unsigned int d = 0, index = i; d < dim; index /= n[d], ++d)
      {
        unsigned int const j = index % n[d];
        p[d]                 = data.begin[d] + (j + (data.points_on_surface ? 0.0 : 0.5)) *
                                 (data.end[d] - data.begin[d]) / n_cells[d];
        if(data.points_on_surface and (j == 0 or j == n_cells[d]))
          volume *= 0.5;
      }
      if(signed_distance(p) < 0.0 or not data.is_ball)
      {
        reference_points.push_back(p);
        volumes.push_back(volume);
      }
    }
  }

  ImmersedObstacleType
  get_type() const final
  {
    return type;
  }

  bool
  is_time_dependent() const final
  {
    return data.motion != MotionType::None;
  }

  double
  get_coefficient(dealii::Point<dim> const & point, double const time) const final
  {
    double const distance = signed_distance(pull_back(point, time));

    if(data.transition_width > 0.0)
      return data.sigma * 0.5 * (1.0 - std::tanh(distance / data.transition_width));
    else
      return distance < 0.0 ? data.sigma : 0.0;
  }

  dealii::Tensor<1, dim>
  get_velocity(dealii::Point<dim> const & point, double const time) const final
  {
    dealii::Tensor<1, dim> velocity;
    if(data.motion == MotionType::Translation)
    {
      velocity = data.direction * data.amplitude * rate(time);
    }
    else if(data.motion == MotionType::Rotation)
    {
      double const omega = data.amplitude * rate(time);
      velocity[0]        = -omega * (point[1] - data.center[1]);
      velocity[1]        = omega * (point[0] - data.center[0]);
    }
    return velocity;
  }

  ImmersedObstaclePoints<dim>
  get_points(double const time) const final
  {
    ImmersedObstaclePoints<dim> points;
    for(auto const & p : reference_points)
    {
      points.positions.push_back(push_forward(p, time));
      points.velocities.push_back(get_velocity(points.positions.back(), time));
    }
    points.volumes = volumes;
    for(double const volume : volumes)
      points.coefficients.push_back(data.sigma * volume);
    return points;
  }

private:
  // signed distance to the surface, negative in the obstacle
  double
  signed_distance(dealii::Point<dim> const & p) const
  {
    if(data.is_ball)
      return p.distance(data.begin + 0.5 * (data.end - data.begin)) -
             0.5 * (data.end[0] - data.begin[0]);

    double distance = -std::numeric_limits<double>::max();
    for(unsigned int d = 0; d < dim; ++d)
      distance = std::max(distance, std::max(data.begin[d] - p[d], p[d] - data.end[d]));
    return distance;
  }

  double
  state(double const time) const
  {
    return 0.5 * (1.0 - std::cos(2.0 * dealii::numbers::PI * time / data.period));
  }

  double
  rate(double const time) const
  {
    double const omega = 2.0 * dealii::numbers::PI / data.period;
    return 0.5 * omega * std::sin(omega * time);
  }

  dealii::Point<dim>
  rotate(dealii::Point<dim> const & p, double const angle) const
  {
    dealii::Point<dim> q = p;
    double const       c = std::cos(angle), s = std::sin(angle);
    double const       x = p[0] - data.center[0], y = p[1] - data.center[1];
    q[0] = data.center[0] + c * x - s * y;
    q[1] = data.center[1] + s * x + c * y;
    return q;
  }

  dealii::Point<dim>
  push_forward(dealii::Point<dim> const & p, double const time) const
  {
    if(data.motion == MotionType::Translation)
      return p + data.direction * data.amplitude * state(time);
    else if(data.motion == MotionType::Rotation)
      return rotate(p, data.amplitude * state(time));
    return p;
  }

  dealii::Point<dim>
  pull_back(dealii::Point<dim> const & p, double const time) const
  {
    if(data.motion == MotionType::Translation)
      return p - data.direction * data.amplitude * state(time);
    else if(data.motion == MotionType::Rotation)
      return rotate(p, -data.amplitude * state(time));
    return p;
  }

  ImmersedObstacleType const type;
  BoxData<dim> const         data;

  std::vector<dealii::Point<dim>> reference_points;
  std::vector<double>             volumes;
};

} // namespace ImmersedObstacleApplication
} // namespace IncNS
} // namespace ExaDG

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_OBSTACLE_H_ */
