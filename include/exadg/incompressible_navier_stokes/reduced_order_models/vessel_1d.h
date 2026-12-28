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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_VESSEL_1D_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_VESSEL_1D_H_

// C/C++
#include <vector>

// deal.II
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_graph.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Elastic wall:
 *
 *   P(A) = P_ref + gamma (sqrt(A) - sqrt(A_ref)) ,  gamma = 4/3 sqrt(pi) E h / A_ref ,
 *   c(A) = sqrt(gamma sqrt(A) / (2 rho)) .
 *
 * Radius and wall thickness change linearly from the start to the end of the element,
 * the coordinate is 0 at the start and 1 at the end.
 */
class TubeLaw
{
public:
  TubeLaw(NetworkElement const & element, double const density, double const coordinate);

  double
  pressure(double const area) const;

  double
  area(double const pressure) const;

  double
  wave_speed(double const area) const;

  /*
   * int A / rho dP/dA dA, the contribution of the pressure to the momentum flux.
   */
  double
  pressure_flux(double const area) const;

  double
  get_reference_area() const
  {
    return reference_area;
  }

private:
  double const density;
  double const reference_area;
  double const reference_pressure;
  double const gamma;
};

/*
 * Blood flow in an elastic vessel, described by the area A and the flow rate Q:
 *
 *   dA/dt + dQ/dx = 0 ,
 *   dQ/dt + d/dx (alpha Q^2 / A) + A / rho dP/dx = - K Q / A ,
 *
 * with K = 2 pi (exponent + 2) mu / rho, and alpha = (exponent + 2) / (exponent + 1)
 * for the velocity profile 1 - (r/R)^exponent.
 *
 * Discontinuous Galerkin method with elements of equal size, HLL flux, and Lagrange
 * polynomials in the points of the Gauss quadrature, such that the mass matrix is
 * diagonal. The unknowns of an element are the values of A in all points, followed by
 * the values of Q.
 *
 * If radius and wall are constant, A / rho dP/dx is the derivative of the flux
 * gamma / (3 rho) A^(3/2), and the momentum equation is discretized in conservative
 * form. Otherwise, the pressure in the points instead of the area is interpolated by
 * polynomials. The derivative of this pressure is used inside the elements, and the
 * areas at the ends of the elements follow from its values there. Hence, a constant
 * pressure without flow is preserved exactly (well-balanced scheme).
 *
 * At its ends, the vessel is connected to the nodes of a network. The outgoing
 * characteristic variable U + 4 c, with the velocity U in outward direction, has the
 * value of the vessel. Together with the pressure of the node it determines the state
 * at the end of the vessel. Hence, the flow is assumed to be slower than the waves.
 */
class Vessel1D
{
public:
  using VectorType = dealii::Vector<double>;

  struct State
  {
    double area      = 0.0;
    double flow_rate = 0.0;
  };

  /*
   * State at an end of the vessel for a given pressure of the node, flow rate into the
   * node and its derivative with respect to the pressure.
   */
  struct NodeState
  {
    State  state;
    double flow_rate_into_node = 0.0;
    double derivative          = 0.0;
  };

  Vessel1D(NetworkElement const & element, NetworkFluidData const & fluid);

  unsigned int
  n_dofs() const
  {
    return 2 * n_elements * n_points;
  }

  unsigned int
  n_dofs_per_element() const
  {
    return 2 * n_points;
  }

  TubeLaw const &
  get_tube_law(bool const is_start) const
  {
    return is_start ? tube_law_ends.front() : tube_law_ends.back();
  }

  /*
   * The unknowns of the vessel start at the given index in the vectors y and f.
   */
  void
  initialize(VectorType &       y,
             unsigned int const first,
             double const       pressure_start,
             double const       pressure_end,
             double const       flow_rate) const;

  /*
   * Value of the polynomials at the start or at the end of the vessel.
   */
  State
  get_end_state(VectorType const & y, unsigned int const first, bool const is_start) const;

  /*
   * The pressure of the node is the pressure P or the total pressure P + rho U^2 / 2.
   */
  NodeState
  compute_node_state(State const & end_state,
                     bool const    is_start,
                     double const  node_pressure,
                     bool const    use_total_pressure) const;

  void
  evaluate(VectorType &       f,
           VectorType const & y,
           unsigned int const first,
           State const &      node_state_start,
           State const &      node_state_end) const;

  /*
   * h / ((2 degree + 1) (|U| + c))
   */
  double
  get_max_time_step_size(VectorType const & y, unsigned int const first) const;

  double
  compute_volume(VectorType const & y, unsigned int const first) const;

  /*
   * Solution in degree + 1 points of equal distance in each element, including both
   * ends of the element. The coordinate is 0 at the start and 1 at the end of the
   * vessel.
   */
  void
  compute_output(std::vector<double> & coordinates,
                 std::vector<State> &  states,
                 std::vector<double> & pressures,
                 std::vector<double> & wave_speeds,
                 VectorType const &    y,
                 unsigned int const    first) const;

private:
  struct Flux
  {
    double mass;
    double momentum;
  };

  Flux
  compute_flux(State const & state, TubeLaw const & tube_law) const;

  Flux
  compute_hll_flux(State const & left, State const & right, TubeLaw const & tube_law) const;

  void
  check_state(State const & state, TubeLaw const & tube_law) const;

  /*
   * State in a point of an element, given the values of the basis functions and the tube
   * law in this point.
   */
  State
  interpolate(VectorType const &          y,
              unsigned int const          first,
              unsigned int const          element,
              std::vector<double> const & basis_values,
              TubeLaw const &             tube_law) const;

  TubeLaw const &
  get_tube_law(unsigned int const element, unsigned int const point) const
  {
    return tube_law_points[element * n_points + point];
  }

  bool const is_uniform;

  double const       density;
  double const       momentum_correction; // alpha
  double const       friction;            // K
  unsigned int const n_elements;
  unsigned int const n_points; // per element
  double const       element_length;

  // Basis functions on the interval (0,1)
  std::vector<double>              points;
  std::vector<double>              weights;
  std::vector<double>              values_left;
  std::vector<double>              values_right;
  dealii::FullMatrix<double>       derivatives; // of basis function i in point q
  std::vector<std::vector<double>> values_output;

  // Tube law in the quadrature points of all elements, at the ends of all elements, and
  // in the points of the output
  std::vector<TubeLaw> tube_law_points;
  std::vector<TubeLaw> tube_law_ends;
  std::vector<TubeLaw> tube_law_output;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_VESSEL_1D_H_ */
