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

#ifndef EXADG_COMPRESSIBLE_NAVIER_STOKES_DEVICE_KERNELS_H_
#define EXADG_COMPRESSIBLE_NAVIER_STOKES_DEVICE_KERNELS_H_

// ExaDG
#include <exadg/matrix_free/portable/cell_operator.h>
#include <exadg/matrix_free/portable/face_operator.h>

namespace ExaDG
{
namespace CompNS
{
namespace DeviceImplementation
{
/**
 * Boundary conditions of one boundary face.
 */
struct BoundaryTypes
{
  // Dirichlet or Neumann boundary conditions for density, velocity, pressure, and energy
  bool density_is_dirichlet  = false;
  bool velocity_is_dirichlet = false;
  bool pressure_is_dirichlet = false;
  bool energy_is_dirichlet   = false;

  // The energy boundary condition is given for the temperature.
  bool energy_is_temperature = false;
};

/**
 * Operation in the quadrature points of cells and faces for the convective term (Lax-Friedrichs
 * flux) and the viscous term (symmetric interior penalty method) of the compressible Navier-Stokes
 * equations, see ConvectiveOperator and ViscousOperator for the CPU. The components of the solution
 * are density, momentum, and total energy per unit volume.
 */
template<int dim, typename Number, bool convective, bool viscous>
struct Kernel
{
  static_assert(convective or viscous);

  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    viscous ? dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients :
              dealii::EvaluationFlags::values;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate =
    dealii::EvaluationFlags::gradients;

  static constexpr dealii::EvaluationFlags::EvaluationFlags face_evaluate  = evaluate;
  static constexpr dealii::EvaluationFlags::EvaluationFlags face_integrate = evaluate;

  static constexpr bool face_needs_full_gradients = viscous;

  typedef dealii::Tensor<1, dim, Number>             vector;
  typedef dealii::Tensor<1, dim + 2, Number>         Value;
  typedef dealii::Tensor<1, dim + 2, vector>         Gradient;
  typedef Kokkos::View<Number ***, MemorySpace>      BoundaryValues;
  typedef Kokkos::View<BoundaryTypes *, MemorySpace> BoundaryTypesView;

  // number of prescribed values in a quadrature point: density, velocity, pressure, energy
  static constexpr unsigned int n_boundary_values = dim + 3;

  struct State
  {
    Number rho, rho_E, p;
    vector rho_u, u;
  };

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    State const state = get_state(integrator.get_value(q));

    Gradient flux;
    if constexpr(viscous)
      flux = calculate_viscous_flux(state, integrator.get_gradient(q));

    if constexpr(convective)
    {
      flux[0] -= state.rho_u;
      for(unsigned int d = 0; d < dim; ++d)
      {
        flux[1 + d] -= state.rho_u[d] * state.u;
        flux[1 + d][d] -= state.p;
      }
      flux[1 + dim] -= (state.rho_E + state.p) * state.u;
    }

    integrator.submit_gradient(flux, q);
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  inner_face(Point const & point_m, Point const & point_p) const
  {
    vector const normal  = point_m.normal_vector();
    Value const  value_m = point_m.get_value(), value_p = point_p.get_value();
    State const  state_m = get_state(value_m), state_p = get_state(value_p);
    Value const  jump = value_m - value_p;

    Value flux;
    if constexpr(convective)
      flux += calculate_convective_flux(state_m, state_p, jump, normal);

    if constexpr(viscous)
    {
      Gradient const viscous_flux_m = calculate_viscous_flux(state_m, point_m.get_gradient());
      Gradient const viscous_flux_p = calculate_viscous_flux(state_p, point_p.get_gradient());

      Number const tau = penalty_parameter(point_m.get_face());
      for(unsigned int c = 0; c < dim + 2; ++c)
        flux[c] -= Number(0.5) * ((viscous_flux_m[c] + viscous_flux_p[c]) * normal) - tau * jump[c];

      point_m.submit_gradient(calculate_viscous_value_flux(state_m, jump, normal));
      // note that the value flux is not conservative
      point_p.submit_gradient(calculate_viscous_value_flux(state_p, jump, normal));
    }

    point_m.submit_value(flux);
    point_p.submit_value(-flux); // - sign since n⁺ = -n⁻
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  boundary_face(Point const & point_m) const
  {
    unsigned int const face = point_m.get_face() - n_inner_faces;
    unsigned int const q    = point_m.get_q();

    BoundaryTypes const types = boundary_types(face);

    // prescribed value (Dirichlet) or normal derivative (Neumann)
    auto const prescribed = [&](unsigned int const i) { return boundary_values(face, q, i); };

    vector const normal  = point_m.normal_vector();
    Value const  value_m = point_m.get_value();
    State const  state_m = get_state(value_m);

    // exterior state
    State state_p;
    state_p.rho = calculate_exterior_value(state_m.rho, types.density_is_dirichlet, prescribed(0));
    for(unsigned int d = 0; d < dim; ++d)
    {
      state_p.u[d] =
        calculate_exterior_value(state_m.u[d], types.velocity_is_dirichlet, prescribed(1 + d));
      state_p.rho_u[d] = state_p.rho * state_p.u[d];
    }
    state_p.p =
      calculate_exterior_value(state_m.p, types.pressure_is_dirichlet, prescribed(1 + dim));

    Number const energy =
      types.energy_is_temperature ? state_m.p / (state_m.rho * R) : state_m.rho_E / state_m.rho;
    Number E_p = calculate_exterior_value(energy, types.energy_is_dirichlet, prescribed(2 + dim));
    if(types.energy_is_temperature)
      E_p = R / (gamma - Number(1.0)) * E_p + Number(0.5) * (state_p.u * state_p.u);
    state_p.rho_E = state_p.rho * E_p;

    Value jump;
    jump[0] = state_m.rho - state_p.rho;
    for(unsigned int d = 0; d < dim; ++d)
      jump[1 + d] = state_m.rho_u[d] - state_p.rho_u[d];
    jump[1 + dim] = state_m.rho_E - state_p.rho_E;

    Value flux;
    if constexpr(convective)
      flux += calculate_convective_flux(state_m, state_p, jump, normal);

    if constexpr(viscous)
    {
      Number const tau = penalty_parameter(point_m.get_face());

      vector         gradient_T;
      Gradient const viscous_flux =
        calculate_viscous_flux(state_m, point_m.get_gradient(), gradient_T);

      Number const normal_gradient_T_m = gradient_T * normal;
      Number const normal_gradient_T_p = types.energy_is_dirichlet ?
                                           normal_gradient_T_m :
                                           -normal_gradient_T_m + Number(2.0) * prescribed(2 + dim);

      Number energy_flux = thermal_conductivity * (normal_gradient_T_m + normal_gradient_T_p);
      for(unsigned int d = 0; d < dim; ++d)
      {
        Number const stress_m = viscous_flux[1 + d] * normal;
        Number const stress_p =
          types.velocity_is_dirichlet ? stress_m : -stress_m + Number(2.0) * prescribed(1 + d);

        flux[1 + d] -= Number(0.5) * (stress_m + stress_p);
        energy_flux += state_m.u[d] * stress_m + state_p.u[d] * stress_p;
      }
      flux[1 + dim] -= Number(0.5) * energy_flux;
      flux += tau * jump;

      point_m.submit_gradient(calculate_viscous_value_flux(state_m, jump, normal));
    }

    point_m.submit_value(flux);
  }

  Number gamma                = 1.4;
  Number R                    = 287.0;
  Number dynamic_viscosity    = 0.0;
  Number thermal_conductivity = 0.0;

  unsigned int n_inner_faces = 0;

  // interior and boundary faces, only needed for the viscous term
  Kokkos::View<Number *, MemorySpace> penalty_parameter;

  // boundary faces
  BoundaryTypesView boundary_types;

  // boundary face, quadrature point, prescribed value
  BoundaryValues boundary_values;

private:
  DEAL_II_HOST_DEVICE State
  get_state(Value const & value) const
  {
    State state;
    state.rho   = value[0];
    state.rho_E = value[1 + dim];

    Number const rho_inverse = Number(1.0) / state.rho;
    for(unsigned int d = 0; d < dim; ++d)
    {
      state.rho_u[d] = value[1 + d];
      state.u[d]     = rho_inverse * state.rho_u[d];
    }
    state.p = (gamma - Number(1.0)) * (state.rho_E - Number(0.5) * (state.rho_u * state.u));

    return state;
  }

  static DEAL_II_HOST_DEVICE Number
  calculate_exterior_value(Number const value_m, bool const is_dirichlet, Number const prescribed)
  {
    return is_dirichlet ? -value_m + Number(2.0) * prescribed : value_m;
  }

  /**
   * Lax-Friedrichs flux in normal direction.
   */
  DEAL_II_HOST_DEVICE Value
  calculate_convective_flux(State const &  state_m,
                            State const &  state_p,
                            Value const &  jump,
                            vector const & normal) const
  {
    auto const calculate_wave_speed = [&](State const & state) {
      return Kokkos::sqrt(state.u * state.u) +
             Kokkos::sqrt(Kokkos::abs(gamma * state.p / state.rho));
    };
    Number const lambda = Kokkos::max(calculate_wave_speed(state_m), calculate_wave_speed(state_p));

    Value flux = lambda * jump;

    auto const add_normal_flux = [&](State const & state) {
      Number const u_normal = state.u * normal;
      flux[0] += state.rho * u_normal;
      for(unsigned int d = 0; d < dim; ++d)
        flux[1 + d] += state.rho_u[d] * u_normal + state.p * normal[d];
      flux[1 + dim] += (state.rho_E + state.p) * u_normal;
    };
    add_normal_flux(state_m);
    add_normal_flux(state_p);

    return Number(0.5) * flux;
  }

  /**
   * Viscous stresses, and viscous work and heat flux (with positive sign). `gradient` is the
   * gradient of the conserved variables.
   */
  DEAL_II_HOST_DEVICE Gradient
  calculate_viscous_flux(State const & state, Gradient const & gradient, vector & gradient_T) const
  {
    Number const rho_inverse = Number(1.0) / state.rho;

    dealii::Tensor<2, dim, Number> gradient_u;
    for(unsigned int d = 0; d < dim; ++d)
      gradient_u[d] = rho_inverse * (gradient[1 + d] - state.u[d] * gradient[0]);

    // gradient of the energy per unit mass without the kinetic energy
    gradient_T = rho_inverse * (gradient[1 + dim] - (rho_inverse * state.rho_E) * gradient[0]);
    for(unsigned int d = 0; d < dim; ++d)
      gradient_T -= state.u[d] * gradient_u[d];
    gradient_T *= (gamma - Number(1.0)) / R;

    Number divergence = 0.0;
    for(unsigned int d = 0; d < dim; ++d)
      divergence += gradient_u[d][d];

    Gradient flux;
    flux[1 + dim] = thermal_conductivity * gradient_T;
    for(unsigned int d = 0; d < dim; ++d)
    {
      for(unsigned int e = 0; e < dim; ++e)
        flux[1 + d][e] = dynamic_viscosity * (gradient_u[d][e] + gradient_u[e][d]);
      flux[1 + d][d] -= dynamic_viscosity * Number(2.0 / 3.0) * divergence;
      flux[1 + dim] += state.u[d] * flux[1 + d];
    }

    return flux;
  }

  DEAL_II_HOST_DEVICE Gradient
  calculate_viscous_flux(State const & state, Gradient const & gradient) const
  {
    vector gradient_T;
    return calculate_viscous_flux(state, gradient, gradient_T);
  }

  /**
   * Symmetry term of the interior penalty method: The gradients are replaced by the jumps.
   */
  DEAL_II_HOST_DEVICE Gradient
  calculate_viscous_value_flux(State const & state, Value const & jump, vector const & normal) const
  {
    Gradient jump_normal;
    for(unsigned int c = 0; c < dim + 2; ++c)
      jump_normal[c] = Number(-0.5) * jump[c] * normal;

    return calculate_viscous_flux(state, jump_normal);
  }
};

} // namespace DeviceImplementation
} // namespace CompNS
} // namespace ExaDG

#endif /* EXADG_COMPRESSIBLE_NAVIER_STOKES_DEVICE_KERNELS_H_ */
