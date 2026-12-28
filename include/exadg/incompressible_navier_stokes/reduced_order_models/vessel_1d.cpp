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

// C/C++
#include <algorithm>
#include <cmath>
#include <string>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/polynomial.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/utilities.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/vessel_1d.h>

namespace ExaDG
{
namespace IncNS
{
namespace
{
double
interpolate_linearly(double const start, double const end, double const coordinate)
{
  return start == end ? start : (1. - coordinate) * start + coordinate * end;
}
} // namespace

TubeLaw::TubeLaw(NetworkElement const & element, double const density_in, double const coordinate)
  : density(density_in),
    reference_area(dealii::numbers::PI *
                   dealii::Utilities::fixed_power<2>(
                     interpolate_linearly(element.radius_start, element.radius_end, coordinate))),
    reference_pressure(element.reference_pressure),
    gamma(
      4. / 3. * std::sqrt(dealii::numbers::PI) * element.youngs_modulus *
      interpolate_linearly(element.wall_thickness, element.get_wall_thickness_end(), coordinate) /
      reference_area)
{
}

double
TubeLaw::pressure(double const area) const
{
  return reference_pressure + gamma * (std::sqrt(area) - std::sqrt(reference_area));
}

double
TubeLaw::area(double const pressure) const
{
  double const root = std::sqrt(reference_area) + (pressure - reference_pressure) / gamma;
  AssertThrow(root > 0.0,
              dealii::ExcMessage("A 1D vessel collapses at a pressure of " +
                                 std::to_string(pressure) +
                                 " Pa. Check wall data and reference pressure."));
  return root * root;
}

double
TubeLaw::wave_speed(double const area) const
{
  return std::sqrt(gamma * std::sqrt(area) / (2. * density));
}

double
TubeLaw::pressure_flux(double const area) const
{
  return gamma / (3. * density) * area * std::sqrt(area);
}

Vessel1D::Vessel1D(NetworkElement const & element, NetworkFluidData const & fluid)
  : is_uniform(element.radius_start == element.radius_end and
               element.wall_thickness == element.get_wall_thickness_end()),
    density(fluid.density),
    momentum_correction(fluid.momentum_correction >= 0.0 ?
                          fluid.momentum_correction :
                          (fluid.profile_exponent + 2.) / (fluid.profile_exponent + 1.)),
    friction(2. * dealii::numbers::PI * (fluid.profile_exponent + 2.) * fluid.viscosity /
             fluid.density),
    n_elements(element.n_elements),
    n_points(element.degree + 1),
    element_length(element.length / element.n_elements)
{
  dealii::QGauss<1> const quadrature(n_points);
  auto const basis = dealii::Polynomials::generate_complete_Lagrange_basis(quadrature.get_points());

  derivatives.reinit(n_points, n_points);
  values_output.resize(n_points);
  for(unsigned int i = 0; i < n_points; ++i)
  {
    points.push_back(quadrature.point(i)[0]);
    weights.push_back(quadrature.weight(i));
    values_left.push_back(basis[i].value(0.0));
    values_right.push_back(basis[i].value(1.0));
    for(unsigned int q = 0; q < n_points; ++q)
    {
      derivatives(i, q) = basis[i].derivative().value(quadrature.point(q)[0]);
      values_output[q].push_back(basis[i].value(static_cast<double>(q) / element.degree));
    }
  }

  for(unsigned int e = 0; e < n_elements; ++e)
  {
    tube_law_ends.emplace_back(element, density, static_cast<double>(e) / n_elements);
    for(unsigned int q = 0; q < n_points; ++q)
    {
      tube_law_points.emplace_back(element, density, (e + points[q]) / n_elements);
      tube_law_output.emplace_back(element,
                                   density,
                                   (e + static_cast<double>(q) / element.degree) / n_elements);
    }
  }
  tube_law_ends.emplace_back(element, density, 1.0);
}

void
Vessel1D::initialize(VectorType &       y,
                     unsigned int const first,
                     double const       pressure_start,
                     double const       pressure_end,
                     double const       flow_rate) const
{
  for(unsigned int e = 0; e < n_elements; ++e)
  {
    for(unsigned int q = 0; q < n_points; ++q)
    {
      double const x = (e + points[q]) / n_elements;
      y[first + 2 * n_points * e + q] =
        get_tube_law(e, q).area(interpolate_linearly(pressure_start, pressure_end, x));
      y[first + 2 * n_points * e + n_points + q] = flow_rate;
    }
  }
}

Vessel1D::State
Vessel1D::interpolate(VectorType const &          y,
                      unsigned int const          first,
                      unsigned int const          element,
                      std::vector<double> const & basis_values,
                      TubeLaw const &             tube_law) const
{
  unsigned int const first_of_element = first + 2 * n_points * element;

  State  state;
  double pressure = 0.0;
  for(unsigned int i = 0; i < n_points; ++i)
  {
    double const area = y[first_of_element + i];
    if(is_uniform)
      state.area += basis_values[i] * area;
    else
      pressure += basis_values[i] * get_tube_law(element, i).pressure(area);
    state.flow_rate += basis_values[i] * y[first_of_element + n_points + i];
  }
  if(not is_uniform)
    state.area = tube_law.area(pressure);
  return state;
}

Vessel1D::State
Vessel1D::get_end_state(VectorType const & y, unsigned int const first, bool const is_start) const
{
  TubeLaw const & tube_law = get_tube_law(is_start);
  State const     state    = is_start ? interpolate(y, first, 0, values_left, tube_law) :
                                        interpolate(y, first, n_elements - 1, values_right, tube_law);
  check_state(state, tube_law);
  return state;
}

void
Vessel1D::check_state(State const & state, TubeLaw const & tube_law) const
{
  // also false for nan
  AssertThrow(state.area > 0.0,
              dealii::ExcMessage("The area of a 1D vessel is " + std::to_string(state.area) +
                                 ". Reduce the time step size or use more elements."));
  AssertThrow(std::abs(state.flow_rate) < state.area * tube_law.wave_speed(state.area),
              dealii::ExcMessage("The flow in a 1D vessel is faster than the waves: U = " +
                                 std::to_string(state.flow_rate / state.area) +
                                 " m/s, c = " + std::to_string(tube_law.wave_speed(state.area)) +
                                 " m/s. This is not supported."));
}

Vessel1D::NodeState
Vessel1D::compute_node_state(State const & end_state,
                             bool const    is_start,
                             double const  node_pressure,
                             bool const    use_total_pressure) const
{
  TubeLaw const & tube_law = get_tube_law(is_start);

  double const sign = is_start ? -1.0 : 1.0;
  double const characteristic =
    sign * end_state.flow_rate / end_state.area + 4. * tube_law.wave_speed(end_state.area);

  // Velocity in the direction of the node
  auto const compute_velocity = [&](double const area) {
    return characteristic - 4. * tube_law.wave_speed(area);
  };

  double area = 0.0, velocity = 0.0, wave_speed = 0.0;
  if(not use_total_pressure)
  {
    area       = tube_law.area(node_pressure);
    velocity   = compute_velocity(area);
    wave_speed = tube_law.wave_speed(area);
  }
  else
  {
    // Newton's method, d(P + rho U^2 / 2)/dA = rho c (c - U) / A
    area                            = end_state.area;
    unsigned int constexpr max_iter = 50;
    double constexpr tolerance      = 1.e-14;
    for(unsigned int iter = 0;; ++iter)
    {
      AssertThrow(iter < max_iter,
                  dealii::ExcMessage("No state at the end of a 1D vessel for the total pressure " +
                                     std::to_string(node_pressure) + " Pa."));
      velocity   = compute_velocity(area);
      wave_speed = tube_law.wave_speed(area);
      double const residual =
        tube_law.pressure(area) + 0.5 * density * velocity * velocity - node_pressure;
      double const change = -residual * area / (density * wave_speed * (wave_speed - velocity));
      area                = std::max(area + change, 0.1 * area);
      if(std::abs(change) <= tolerance * area)
        break;
    }
    velocity   = compute_velocity(area);
    wave_speed = tube_law.wave_speed(area);
  }

  NodeState node_state;
  node_state.state.area          = area;
  node_state.state.flow_rate     = sign * area * velocity;
  node_state.flow_rate_into_node = area * velocity;
  node_state.derivative          = use_total_pressure ?
                                     -area / (density * wave_speed) :
                                     area * (velocity - wave_speed) / (density * wave_speed * wave_speed);
  check_state(node_state.state, tube_law);
  return node_state;
}

Vessel1D::Flux
Vessel1D::compute_flux(State const & state, TubeLaw const & tube_law) const
{
  return {state.flow_rate,
          momentum_correction * state.flow_rate * state.flow_rate / state.area +
            tube_law.pressure_flux(state.area)};
}

Vessel1D::Flux
Vessel1D::compute_hll_flux(State const & left, State const & right, TubeLaw const & tube_law) const
{
  double speed_left = 0.0, speed_right = 0.0;
  for(State const & state : {left, right})
  {
    double const mean = momentum_correction * state.flow_rate / state.area;
    double const c    = tube_law.wave_speed(state.area);
    double const u    = state.flow_rate / state.area;
    double const delta =
      std::sqrt(c * c + momentum_correction * (momentum_correction - 1.) * u * u);
    speed_left  = std::min(speed_left, mean - delta);
    speed_right = std::max(speed_right, mean + delta);
  }

  Flux const flux_left  = compute_flux(left, tube_law);
  Flux const flux_right = compute_flux(right, tube_law);

  auto const combine =
    [&](double const f_left, double const f_right, double const u_left, double const u_right) {
      return (speed_right * f_left - speed_left * f_right +
              speed_left * speed_right * (u_right - u_left)) /
             (speed_right - speed_left);
    };
  return {combine(flux_left.mass, flux_right.mass, left.area, right.area),
          combine(flux_left.momentum, flux_right.momentum, left.flow_rate, right.flow_rate)};
}

void
Vessel1D::evaluate(VectorType &       f,
                   VectorType const & y,
                   unsigned int const first,
                   State const &      node_state_start,
                   State const &      node_state_end) const
{
  Flux flux_left = compute_flux(node_state_start, tube_law_ends.front());
  for(unsigned int e = 0; e < n_elements; ++e)
  {
    unsigned int const first_of_element = first + 2 * n_points * e;

    TubeLaw const & tube_law_right = tube_law_ends[e + 1];

    Flux flux_right;
    if(e + 1 < n_elements)
    {
      State const left  = interpolate(y, first, e, values_right, tube_law_right);
      State const right = interpolate(y, first, e + 1, values_left, tube_law_right);
      check_state(left, tube_law_right);
      check_state(right, tube_law_right);
      flux_right = compute_hll_flux(left, right, tube_law_right);
    }
    else
    {
      flux_right = compute_flux(node_state_end, tube_law_right);
    }

    // Contribution of the pressure to the momentum fluxes at the ends that belongs to the
    // pressure of this element, see the volume integral below
    double pressure_flux_left = 0.0, pressure_flux_right = 0.0;
    if(not is_uniform)
    {
      TubeLaw const & tube_law_left = tube_law_ends[e];
      pressure_flux_left =
        tube_law_left.pressure_flux(interpolate(y, first, e, values_left, tube_law_left).area);
      pressure_flux_right =
        tube_law_right.pressure_flux(interpolate(y, first, e, values_right, tube_law_right).area);
    }

    for(unsigned int i = 0; i < n_points; ++i)
    {
      f[first_of_element + i] = values_left[i] * flux_left.mass - values_right[i] * flux_right.mass;
      f[first_of_element + n_points + i] =
        values_left[i] * (flux_left.momentum - pressure_flux_left) -
        values_right[i] * (flux_right.momentum - pressure_flux_right);
    }

    for(unsigned int q = 0; q < n_points; ++q)
    {
      TubeLaw const & tube_law = get_tube_law(e, q);
      State const     state    = {y[first_of_element + q], y[first_of_element + n_points + q]};
      check_state(state, tube_law);

      Flux flux = compute_flux(state, tube_law);
      if(not is_uniform)
      {
        flux.momentum -= tube_law.pressure_flux(state.area);

        double pressure_derivative = 0.0;
        for(unsigned int i = 0; i < n_points; ++i)
          pressure_derivative +=
            derivatives(i, q) * get_tube_law(e, i).pressure(y[first_of_element + i]);
        f[first_of_element + n_points + q] -=
          weights[q] * state.area / density * pressure_derivative;
      }

      for(unsigned int i = 0; i < n_points; ++i)
      {
        f[first_of_element + i] += weights[q] * derivatives(i, q) * flux.mass;
        f[first_of_element + n_points + i] += weights[q] * derivatives(i, q) * flux.momentum;
      }
    }

    for(unsigned int i = 0; i < n_points; ++i)
    {
      double const inverse_mass = 1. / (weights[i] * element_length);
      f[first_of_element + i] *= inverse_mass;
      f[first_of_element + n_points + i] *= inverse_mass;
      f[first_of_element + n_points + i] -=
        friction * y[first_of_element + n_points + i] / y[first_of_element + i];
    }

    flux_left = flux_right;
  }
}

double
Vessel1D::get_max_time_step_size(VectorType const & y, unsigned int const first) const
{
  double max_speed = 0.0;
  for(unsigned int e = 0; e < n_elements; ++e)
  {
    for(unsigned int q = 0; q < n_points; ++q)
    {
      double const area      = y[first + 2 * n_points * e + q];
      double const flow_rate = y[first + 2 * n_points * e + n_points + q];
      max_speed =
        std::max(max_speed, std::abs(flow_rate) / area + get_tube_law(e, q).wave_speed(area));
    }
  }
  return element_length / ((2. * n_points - 1.) * max_speed);
}

double
Vessel1D::compute_volume(VectorType const & y, unsigned int const first) const
{
  double volume = 0.0;
  for(unsigned int e = 0; e < n_elements; ++e)
    for(unsigned int q = 0; q < n_points; ++q)
      volume += element_length * weights[q] * y[first + 2 * n_points * e + q];
  return volume;
}

void
Vessel1D::compute_output(std::vector<double> & coordinates,
                         std::vector<State> &  states,
                         std::vector<double> & pressures,
                         std::vector<double> & wave_speeds,
                         VectorType const &    y,
                         unsigned int const    first) const
{
  coordinates.clear();
  states.clear();
  pressures.clear();
  wave_speeds.clear();
  for(unsigned int e = 0; e < n_elements; ++e)
  {
    for(unsigned int q = 0; q < n_points; ++q)
    {
      coordinates.push_back((e + static_cast<double>(q) / (n_points - 1)) / n_elements);
      TubeLaw const & tube_law = tube_law_output[e * n_points + q];
      states.push_back(interpolate(y, first, e, values_output[q], tube_law));
      pressures.push_back(tube_law.pressure(states.back().area));
      wave_speeds.push_back(tube_law.wave_speed(states.back().area));
    }
  }
}

} // namespace IncNS
} // namespace ExaDG
