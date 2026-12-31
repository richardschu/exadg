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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_VELOCITY_OPERATORS_TEMPLATES_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_VELOCITY_OPERATORS_TEMPLATES_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/device/convective_kernel.h>
#include <exadg/incompressible_navier_stokes/device/immersed_obstacle_operator.h>
#include <exadg/incompressible_navier_stokes/device/velocity_operators.h>
#include <exadg/incompressible_navier_stokes/device/viscosity_kernel.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/matrix_free/portable/discontinuous_operator.h>
#include <exadg/matrix_free/portable/general_operator.h>
#include <exadg/matrix_free/portable/quadrature_point_operator.h>
#include <exadg/solvers_and_preconditioners/portable/inverse_mass_preconditioner.h>

namespace ExaDG
{
namespace IncNS
{
namespace DeviceImplementation
{
/**
 * Base class of the kernels: boundary conditions of the velocity, see weak_boundary_conditions.h
 * (homogeneous, i.e. mirror principle without boundary data).
 */
template<int dim, typename Number>
struct VelocityKernel
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  typedef dealii::Tensor<1, dim, Number>                         vector;
  typedef dealii::Tensor<1, dim, dealii::Tensor<1, dim, Number>> tensor;

  DEAL_II_HOST_DEVICE BoundaryTypeU
  get_boundary_type(unsigned int const face) const
  {
    return static_cast<BoundaryTypeU>(boundary_types(face - n_inner_faces));
  }

  DEAL_II_HOST_DEVICE static vector
  get_exterior_value(BoundaryTypeU const boundary_type,
                     vector const &      value_m,
                     vector const &      normal)
  {
    if(boundary_type == BoundaryTypeU::Neumann)
      return value_m;
    else if(boundary_type == BoundaryTypeU::Symmetry)
      return value_m - (Number(2.0) * (value_m * normal)) * normal;
    else
      return -value_m;
  }

  DEAL_II_HOST_DEVICE static vector
  get_exterior_normal_gradient(BoundaryTypeU const boundary_type,
                               vector const &      normal_gradient_m,
                               vector const &      normal)
  {
    if(boundary_type == BoundaryTypeU::Neumann)
      return -normal_gradient_m;
    else if(boundary_type == BoundaryTypeU::Symmetry)
      return -normal_gradient_m + (Number(2.0) * (normal_gradient_m * normal)) * normal;
    else
      return normal_gradient_m;
  }

  template<typename NumberHost, typename FaceOperator>
  void
  update_boundary_types(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
                        BoundaryDescriptorU<dim> const &            boundary_descriptor,
                        FaceOperator const &                        face_operator)
  {
    n_inner_faces = face_operator.n_inner_faces();

    auto const types = Portable::create_shared_view(face_operator.get_group(),
                                                    boundary_types,
                                                    "boundary_types",
                                                    face_operator.n_faces() - n_inner_faces);

    unsigned int const begin = matrix_free.n_inner_face_batches();
    Portable::for_each_face(
      matrix_free,
      face_operator,
      begin,
      begin + matrix_free.n_boundary_face_batches(),
      [&](unsigned int const batch, unsigned int const, unsigned int const face) {
        types(face - n_inner_faces) = static_cast<unsigned int>(
          boundary_descriptor.get_boundary_type(matrix_free.get_boundary_id(batch)));
      });

    types.copy_to_device(boundary_types);
  }

  /**
   * Calls `function(batch, integrator_m)` for all faces after `kernel_host` has been initialized
   * for this face.
   */
  template<typename NumberHost, typename KernelHost, typename Function, typename... Arguments>
  static void
  for_each_face_batch(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
                      unsigned int const                          dof_index,
                      unsigned int const                          quad_index,
                      KernelHost const &                          kernel_host,
                      Function const &                            function,
                      Arguments const &... arguments)
  {
    FaceIntegratorMixed<dim, dim, NumberHost> integrator_m(matrix_free,
                                                           true,
                                                           dof_index,
                                                           quad_index);
    FaceIntegratorMixed<dim, dim, NumberHost> integrator_p(matrix_free,
                                                           false,
                                                           dof_index,
                                                           quad_index);

    unsigned int const n_inner_batches = matrix_free.n_inner_face_batches();
    for(unsigned int batch = 0; batch < n_inner_batches + matrix_free.n_boundary_face_batches();
        ++batch)
    {
      integrator_m.reinit(batch);
      if(batch < n_inner_batches)
      {
        integrator_p.reinit(batch);
        kernel_host.reinit_face(integrator_m.get(), integrator_p.get(), arguments...);
      }
      else
        kernel_host.reinit_boundary_face(integrator_m.get(), arguments...);

      function(batch, integrator_m.get());
    }
  }

  unsigned int n_inner_faces = 0;

  Kokkos::View<unsigned int *, MemorySpace> boundary_types;
};

/**
 * Mass operator, viscous term, divergence and continuity penalty terms, grad-div term, and
 * optionally the implicit convective term, see MomentumOperator and Operators::ViscousKernel for
 * the CPU.
 */
template<int dim, typename Number, bool divergence_formulation, bool has_convective_term>
struct MomentumKernel : public VelocityKernel<dim, Number>
{
  typedef VelocityKernel<dim, Number> Base;
  typedef typename Base::MemorySpace  MemorySpace;
  typedef typename Base::vector       vector;
  typedef typename Base::tensor       tensor;

  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate = evaluate;

  static constexpr dealii::EvaluationFlags::EvaluationFlags face_evaluate  = evaluate;
  static constexpr dealii::EvaluationFlags::EvaluationFlags face_integrate = evaluate;

  static constexpr bool face_needs_full_gradients = divergence_formulation;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    Number nu = viscosity;
    if(viscosity_is_variable)
    {
      auto const point = Portable::get_quadrature_point(integrator, q);
      nu               = viscosity_cell(point.cell, point.q);
    }

    // Get all data before anything is submitted.
    auto const value = integrator.get_value(q);
    if constexpr(has_convective_term)
    {
      auto const gradient = integrator.get_gradient(q);
      auto const point    = Portable::get_quadrature_point(integrator, q);

      vector value_flux = scaling_factor_mass * value;
      tensor gradient_flux;
      for(unsigned int c = 0; c < dim; ++c)
        for(unsigned int d = 0; d < dim; ++d)
          gradient_flux[c][d] =
            nu * (divergence_formulation ? gradient[c][d] + gradient[d][c] : gradient[c][d]);

      if(has_divergence_penalty or has_grad_div_term)
      {
        Number divergence = 0.0;
        for(unsigned int d = 0; d < dim; ++d)
          divergence += gradient[d][d];
        Number const factor = get_divergence_factor(point.cell, nu);
        for(unsigned int d = 0; d < dim; ++d)
          gradient_flux[d][d] += factor * divergence;
      }

      convective_term.add_cell_fluxes(
        value_flux, gradient_flux, value, gradient, point.cell, point.q);

      integrator.submit_value(value_flux, q);
      integrator.submit_gradient(gradient_flux, q);
    }
    else if constexpr(divergence_formulation)
    {
      auto const symmetric_gradient = integrator.get_symmetric_gradient(q);
      auto       flux               = (Number(2.0) * nu) * symmetric_gradient;
      if(has_divergence_penalty or has_grad_div_term)
      {
        Number const divergence_flux =
          get_divergence_factor(Portable::get_quadrature_point(integrator, q).cell, nu) *
          trace(symmetric_gradient);
        for(unsigned int d = 0; d < dim; ++d)
          flux[d][d] += divergence_flux;
      }

      integrator.submit_value(scaling_factor_mass * value, q);
      integrator.submit_symmetric_gradient(flux, q);
    }
    else
    {
      auto const gradient = integrator.get_gradient(q);
      auto       flux     = nu * gradient;
      if(has_divergence_penalty or has_grad_div_term)
      {
        Number divergence = 0.0;
        for(unsigned int d = 0; d < dim; ++d)
          divergence += gradient[d][d];
        Number const factor =
          get_divergence_factor(Portable::get_quadrature_point(integrator, q).cell, nu);
        for(unsigned int d = 0; d < dim; ++d)
          flux[d][d] += factor * divergence;
      }

      integrator.submit_value(scaling_factor_mass * value, q);
      integrator.submit_gradient(flux, q);
    }
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  inner_face(Point const & point_m, Point const & point_p) const
  {
    Number const nu      = get_viscosity_face(point_m);
    vector const normal  = point_m.normal_vector();
    vector const value_m = point_m.get_value();
    vector const value_p = point_p.get_value();
    vector const jump    = value_m - value_p;

    vector value_flux = calculate_value_flux(point_m,
                                             Number(0.5) * (get_normal_gradient(point_m, normal) +
                                                            get_normal_gradient(point_p, normal)),
                                             jump,
                                             normal,
                                             nu);
    if(has_continuity_penalty)
      value_flux -= calculate_continuity_penalty_flux(point_m, jump, normal);
    if(has_grad_div_term)
      value_flux -= calculate_grad_div_flux(point_m, jump, normal, nu);

    submit_gradient_flux(point_m, jump, normal, nu);
    submit_gradient_flux(point_p, jump, normal, nu);

    if constexpr(has_convective_term)
    {
      vector flux_m, flux_p;
      convective_term.template calculate_face_fluxes<true>(flux_m,
                                                           flux_p,
                                                           value_m,
                                                           value_p,
                                                           normal,
                                                           point_m.get_face(),
                                                           point_m.get_q(),
                                                           false /* is_outflow_boundary */);
      point_m.submit_value(flux_m - value_flux);
      point_p.submit_value(flux_p + value_flux);
    }
    else
    {
      point_m.submit_value(-value_flux);
      point_p.submit_value(value_flux); // + sign since n⁺ = -n⁻
    }
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  boundary_face(Point const & point_m) const
  {
    Number const        nu            = get_viscosity_face(point_m);
    vector const        normal        = point_m.normal_vector();
    BoundaryTypeU const boundary_type = this->get_boundary_type(point_m.get_face());

    vector const value_m = point_m.get_value();
    vector const value_p = Base::get_exterior_value(boundary_type, value_m, normal);
    vector const jump    = value_m - value_p;

    vector const normal_gradient_m = get_normal_gradient(point_m, normal);
    vector const normal_gradient =
      Number(0.5) * (normal_gradient_m +
                     Base::get_exterior_normal_gradient(boundary_type, normal_gradient_m, normal));

    vector value_flux = calculate_value_flux(point_m, normal_gradient, jump, normal, nu);
    if(has_continuity_penalty and continuity_penalty_on_boundaries)
      value_flux -= calculate_continuity_penalty_flux(point_m, jump, normal);
    if(has_grad_div_term)
      value_flux -= calculate_grad_div_flux(point_m, jump, normal, nu);

    submit_gradient_flux(point_m, jump, normal, nu);
    if constexpr(has_convective_term)
    {
      vector flux_m, flux_p;
      convective_term.template calculate_face_fluxes<false>(
        flux_m,
        flux_p,
        value_m,
        convective_term.get_exterior_value(boundary_type, value_p),
        normal,
        point_m.get_face(),
        point_m.get_q(),
        boundary_type == BoundaryTypeU::Neumann);
      point_m.submit_value(flux_m - value_flux);
    }
    else
      point_m.submit_value(-value_flux);
  }

  /**
   * Coefficients of the cell integrals.
   */
  template<typename NumberHost, typename MatrixFreeDevice>
  void
  update_cells(MomentumOperator<dim, NumberHost> const & momentum_operator,
               MatrixFreeDevice const &                  matrix_free_device,
               Portable::RankGroup const &               group)
  {
    MomentumOperatorData<dim> const & data = momentum_operator.get_data();

    AssertThrow(data.convective_problem == has_convective_term, dealii::ExcInternalError());

    dealii::MatrixFree<dim, NumberHost> const & matrix_free = momentum_operator.get_matrix_free();

    // coefficients that change in every time step
    scaling_factor_mass =
      data.unsteady_problem ? momentum_operator.get_scaling_factor_mass_operator() : Number(0.0);

    if constexpr(has_convective_term)
      convective_term.update_cells(momentum_operator, matrix_free_device, group);

    auto const divergence_penalty_kernel = momentum_operator.get_divergence_penalty_kernel();

    has_divergence_penalty = divergence_penalty_kernel != nullptr;
    if(has_divergence_penalty)
    {
      auto const tau_cell = Portable::create_shared_view(group,
                                                         divergence_penalty,
                                                         "divergence_penalty",
                                                         matrix_free_device.n_cells());
      Portable::for_each_cell(
        matrix_free,
        matrix_free_device,
        [&](unsigned int const batch, unsigned int const v, unsigned int const cell) {
          tau_cell(cell) = divergence_penalty_kernel->get_penalty_parameter(batch)[v];
        });
      tau_cell.copy_to_device(divergence_penalty);
    }

    has_grad_div_term = data.grad_div_problem;
    if(has_grad_div_term)
    {
      grad_div_coefficient         = data.grad_div_kernel_data.gamma;
      grad_div_weight_is_viscosity = data.grad_div_kernel_data.viscosity_weighting;
    }

    viscosity             = data.viscous_problem ? data.viscous_kernel_data.viscosity : 0.0;
    viscosity_is_variable = data.viscous_problem and data.viscous_kernel_data.viscosity_is_variable;
    if(viscosity_is_variable)
    {
      if constexpr(is_general<MatrixFreeDevice>)
        if(ViscosityKernel<dim, Number>::is_implemented(momentum_operator))
        {
          ViscosityKernel<dim, Number>::update(viscosity_cell,
                                               viscosity_face,
                                               momentum_operator,
                                               matrix_free_device);
          return;
        }

      Operators::ViscousKernel<dim, NumberHost> const & viscous_kernel =
        *momentum_operator.get_viscous_kernel();

      unsigned int const n_q_points =
        get_max_n_q_points(matrix_free, momentum_operator.get_quad_index());

      auto const nu_cell = Portable::create_shared_view(
        group, viscosity_cell, "viscosity_cell", matrix_free_device.n_cells(), n_q_points);
      Portable::for_each_cell(
        matrix_free,
        matrix_free_device,
        [&](unsigned int const batch, unsigned int const v, unsigned int const cell) {
          unsigned int const n_q_points_batch = get_n_q_points(matrix_free,
                                                               momentum_operator.get_dof_index(),
                                                               momentum_operator.get_quad_index(),
                                                               batch);
          for(unsigned int q = 0; q < n_q_points_batch; ++q)
            nu_cell(cell, q) = viscous_kernel.get_viscosity_cell(batch, q)[v];
        });
      nu_cell.copy_to_device(viscosity_cell);
    }
  }

  template<typename NumberHost, typename MatrixFreeDevice, typename FaceOperator>
  void
  update(MomentumOperator<dim, NumberHost> const & momentum_operator,
         MatrixFreeDevice const &                  matrix_free_device,
         FaceOperator const &                      face_operator)
  {
    update_cells(momentum_operator, matrix_free_device, face_operator.get_group());

    MomentumOperatorData<dim> const &           data        = momentum_operator.get_data();
    dealii::MatrixFree<dim, NumberHost> const & matrix_free = momentum_operator.get_matrix_free();

    this->update_boundary_types(matrix_free, *data.bc, face_operator);

    if constexpr(has_convective_term)
      convective_term.update_faces(momentum_operator, face_operator);

    auto const continuity_penalty_kernel = momentum_operator.get_continuity_penalty_kernel();

    has_continuity_penalty = continuity_penalty_kernel != nullptr;
    if(has_continuity_penalty)
    {
      normal_component_only = continuity_penalty_kernel->get_data().which_components ==
                              ContinuityPenaltyComponents::Normal;
      continuity_penalty_on_boundaries = data.continuity_penalty_use_boundary_data;

      auto const tau_face = Portable::create_shared_view(face_operator.get_group(),
                                                         continuity_penalty,
                                                         "continuity_penalty",
                                                         face_operator.n_faces());
      Base::for_each_face_batch(matrix_free,
                                momentum_operator.get_dof_index(),
                                momentum_operator.get_quad_index(),
                                *continuity_penalty_kernel,
                                [&](unsigned int const batch, auto const &) {
                                  auto const tau_batch =
                                    continuity_penalty_kernel->get_penalty_parameter();
                                  for(unsigned int v = 0;
                                      v < matrix_free.n_active_entries_per_face_batch(batch);
                                      ++v)
                                    tau_face(face_operator.get_face_index(batch, v)) = tau_batch[v];
                                });
      tau_face.copy_to_device(continuity_penalty);
    }

    if(has_grad_div_term)
    {
      auto const & grad_div_kernel = *momentum_operator.get_grad_div_kernel();

      auto const tau_face = Portable::create_shared_view(face_operator.get_group(),
                                                         grad_div_penalty,
                                                         "grad_div_penalty",
                                                         face_operator.n_faces());
      Base::for_each_face_batch(matrix_free,
                                momentum_operator.get_dof_index(),
                                momentum_operator.get_quad_index(),
                                grad_div_kernel,
                                [&](unsigned int const batch, auto const &) {
                                  auto const tau_batch = grad_div_kernel.get_penalty_parameter();
                                  for(unsigned int v = 0;
                                      v < matrix_free.n_active_entries_per_face_batch(batch);
                                      ++v)
                                    tau_face(face_operator.get_face_index(batch, v)) = tau_batch[v];
                                });
      tau_face.copy_to_device(grad_div_penalty);
    }

    auto const tau = Portable::create_shared_view(face_operator.get_group(),
                                                  penalty_parameter,
                                                  "penalty_parameter",
                                                  face_operator.n_faces());

    if(not(data.viscous_problem))
    {
      Kokkos::deep_copy(penalty_parameter, Number(0.0));
      return;
    }

    Operators::ViscousKernel<dim, NumberHost> const & viscous_kernel =
      *momentum_operator.get_viscous_kernel();
    Operators::ViscousKernelData const & viscous_data = viscous_kernel.get_data();

    is_symmetric = viscous_data.IP_formulation == InteriorPenaltyFormulation::SIPG;
    penalty_is_symmetrized =
      viscous_data.penalty_term_div_formulation == PenaltyTermDivergenceFormulation::Symmetrized;

    // otherwise computed on the device in update_cells()
    bool const copy_viscosity =
      viscosity_is_variable and
      not(is_general<MatrixFreeDevice> and
          ViscosityKernel<dim, Number>::is_implemented(momentum_operator));

    Kokkos::View<Number **, MemorySpace> no_viscosity;
    auto const                           nu_face =
      Portable::create_shared_view(face_operator.get_group(),
                                   copy_viscosity ? viscosity_face : no_viscosity,
                                   "viscosity_face",
                                   copy_viscosity ? face_operator.n_faces() : 0,
                                   copy_viscosity ? face_operator.get_max_n_q_points_face() : 0);

    Base::for_each_face_batch(
      matrix_free,
      momentum_operator.get_dof_index(),
      momentum_operator.get_quad_index(),
      viscous_kernel,
      [&](unsigned int const batch, auto const & integrator_m) {
        auto const tau_batch = viscous_kernel.get_penalty_parameter();
        for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(batch); ++v)
          tau(face_operator.get_face_index(batch, v)) = tau_batch[v];

        for(unsigned int q = 0; q < (copy_viscosity ? integrator_m.n_q_points : 0); ++q)
        {
          auto const nu_batch = batch < matrix_free.n_inner_face_batches() ?
                                  viscous_kernel.get_viscosity_interior_face(batch, q) :
                                  viscous_kernel.get_viscosity_boundary_face(batch, q);
          for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(batch); ++v)
            nu_face(face_operator.get_face_index(batch, v), q) = nu_batch[v];
        }
      },
      momentum_operator.get_dof_index());

    tau.copy_to_device(penalty_parameter);
    if(copy_viscosity)
      nu_face.copy_to_device(viscosity_face);
  }

private:
  template<typename MatrixFreeDevice>
  static constexpr bool is_general = requires(MatrixFreeDevice const & matrix_free_device)
  {
    matrix_free_device.get_group();
  };

  /**
   * Factor of div(u) in the terms that are tested by the divergence.
   */
  DEAL_II_HOST_DEVICE Number
  get_divergence_factor(unsigned int const cell, Number const nu) const
  {
    Number factor = has_divergence_penalty ? divergence_penalty(cell) : Number(0.0);
    if(has_grad_div_term)
      factor += grad_div_coefficient * get_grad_div_weight(nu);
    return factor;
  }

  DEAL_II_HOST_DEVICE Number
  get_grad_div_weight(Number const nu) const
  {
    return grad_div_weight_is_viscosity ? nu : Number(1.0);
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE vector
  calculate_grad_div_flux(Point const &  point_m,
                          vector const & jump,
                          vector const & normal,
                          Number const   nu) const
  {
    Number const tau = grad_div_penalty(point_m.get_face()) * get_grad_div_weight(nu);
    return (tau * (jump * normal)) * normal;
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE Number
  get_viscosity_face(Point const & point) const
  {
    return viscosity_is_variable ? viscosity_face(point.get_face(), point.get_q()) : viscosity;
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE static vector
  get_normal_gradient(Point const & point, vector const & normal)
  {
    if constexpr(divergence_formulation)
    {
      auto const gradient = point.get_gradient();

      vector result;
      for(unsigned int c = 0; c < dim; ++c)
        for(unsigned int d = 0; d < dim; ++d)
          result[c] += (gradient[c][d] + gradient[d][c]) * normal[d];
      return result;
    }
    else
      return point.get_normal_derivative();
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  submit_gradient_flux(Point const &  point,
                       vector const & jump,
                       vector const & normal,
                       Number const   nu) const
  {
    Number const factor = (is_symmetric ? Number(-0.5) : Number(0.5)) * nu;

    if constexpr(divergence_formulation)
    {
      tensor flux;
      for(unsigned int c = 0; c < dim; ++c)
        for(unsigned int d = 0; d < dim; ++d)
          flux[c][d] = factor * (jump[c] * normal[d] + normal[c] * jump[d]);
      point.submit_gradient(flux);
    }
    else
      point.submit_normal_derivative(factor * jump);
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE vector
  calculate_value_flux(Point const &  point_m,
                       vector const & average_normal_gradient,
                       vector const & jump,
                       vector const & normal,
                       Number const   nu) const
  {
    vector penalty = jump;
    if(divergence_formulation and penalty_is_symmetrized)
      penalty += (jump * normal) * normal;

    return nu * average_normal_gradient - (nu * penalty_parameter(point_m.get_face())) * penalty;
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE vector
  calculate_continuity_penalty_flux(Point const &  point_m,
                                    vector const & jump,
                                    vector const & normal) const
  {
    Number const tau = continuity_penalty(point_m.get_face());
    if(normal_component_only)
      return (tau * (jump * normal)) * normal;
    else
      return tau * jump;
  }

  Number scaling_factor_mass    = 0.0;
  Number viscosity              = 0.0;
  bool   viscosity_is_variable  = false;
  bool   is_symmetric           = true;
  bool   penalty_is_symmetrized = true;

  Kokkos::View<Number *, MemorySpace> penalty_parameter;

  // penalty terms
  bool has_divergence_penalty           = false;
  bool has_continuity_penalty           = false;
  bool normal_component_only            = true;
  bool continuity_penalty_on_boundaries = false;

  Kokkos::View<Number *, MemorySpace> divergence_penalty, continuity_penalty;

  // grad-div term
  bool   has_grad_div_term            = false;
  bool   grad_div_weight_is_viscosity = false;
  Number grad_div_coefficient         = 0.0;

  // penalty parameter of the normal jumps including the coefficient
  Kokkos::View<Number *, MemorySpace> grad_div_penalty;

  // variable viscosity: cell or face, quadrature point
  Kokkos::View<Number **, MemorySpace> viscosity_cell, viscosity_face;

  std::conditional_t<has_convective_term, ConvectiveTerm<dim, Number>, NoConvectiveTerm>
    convective_term;
};

/**
 * Mass operator with divergence and continuity penalty terms, see ProjectionOperator for the CPU.
 */
template<int dim, typename Number>
struct ProjectionKernel : public VelocityKernel<dim, Number>
{
  typedef VelocityKernel<dim, Number> Base;
  typedef typename Base::MemorySpace  MemorySpace;
  typedef typename Base::vector       vector;

  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate = evaluate;

  static constexpr dealii::EvaluationFlags::EvaluationFlags face_evaluate =
    dealii::EvaluationFlags::values;
  static constexpr dealii::EvaluationFlags::EvaluationFlags face_integrate = face_evaluate;

  static constexpr bool face_needs_full_gradients = false;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    auto const   value      = integrator.get_value(q);
    Number const divergence = integrator.get_divergence(q);

    integrator.submit_value(value, q);
    integrator.submit_divergence(
      divergence_penalty(Portable::get_quadrature_point(integrator, q).cell) * divergence, q);
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  inner_face(Point const & point_m, Point const & point_p) const
  {
    vector const flux = calculate_flux(point_m, point_m.get_value() - point_p.get_value());

    point_m.submit_value(flux);
    point_p.submit_value(-flux);
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  boundary_face(Point const & point_m) const
  {
    vector jump;
    if(use_boundary_data)
    {
      vector const value_m = point_m.get_value();
      jump = value_m - Base::get_exterior_value(this->get_boundary_type(point_m.get_face()),
                                                value_m,
                                                point_m.normal_vector());
    }
    point_m.submit_value(calculate_flux(point_m, jump));
  }

  template<typename NumberHost, typename MatrixFreeDevice, typename FaceOperator>
  void
  update(ProjectionOperator<dim, NumberHost> const & projection_operator,
         MatrixFreeDevice const &                    matrix_free_device,
         FaceOperator const &                        face_operator)
  {
    ProjectionOperatorData<dim> const data = projection_operator.get_data();

    dealii::MatrixFree<dim, NumberHost> const & matrix_free = projection_operator.get_matrix_free();

    Number const time_step_size = projection_operator.get_time_step_size();

    use_boundary_data = data.use_continuity_penalty and data.use_boundary_data;
    if(use_boundary_data)
      this->update_boundary_types(matrix_free, *data.bc, face_operator);
    this->n_inner_faces = face_operator.n_inner_faces();

    auto const tau_cell = Portable::create_shared_view(face_operator.get_group(),
                                                       divergence_penalty,
                                                       "divergence_penalty",
                                                       matrix_free_device.n_cells());
    Portable::for_each_cell(
      matrix_free,
      matrix_free_device,
      [&](unsigned int const batch, unsigned int const v, unsigned int const cell) {
        tau_cell(cell) =
          data.use_divergence_penalty ?
            time_step_size *
              projection_operator.get_divergence_kernel()->get_penalty_parameter(batch)[v] :
            Number(0.0);
      });
    tau_cell.copy_to_device(divergence_penalty);

    auto const tau_face = Portable::create_shared_view(face_operator.get_group(),
                                                       continuity_penalty,
                                                       "continuity_penalty",
                                                       face_operator.n_faces());
    if(data.use_continuity_penalty)
    {
      Operators::ContinuityPenaltyKernel<dim, NumberHost> const & kernel_host =
        *projection_operator.get_continuity_kernel();

      normal_component_only =
        kernel_host.get_data().which_components == ContinuityPenaltyComponents::Normal;

      Base::for_each_face_batch(matrix_free,
                                projection_operator.get_dof_index(),
                                projection_operator.get_quad_index(),
                                kernel_host,
                                [&](unsigned int const batch, auto const &) {
                                  auto const tau = kernel_host.get_penalty_parameter();
                                  for(unsigned int v = 0;
                                      v < matrix_free.n_active_entries_per_face_batch(batch);
                                      ++v)
                                    tau_face(face_operator.get_face_index(batch, v)) =
                                      time_step_size * tau[v];
                                });
    }
    tau_face.copy_to_device(continuity_penalty);
    if(not(data.use_continuity_penalty))
      Kokkos::deep_copy(continuity_penalty, Number(0.0));
  }

private:
  template<typename Point>
  DEAL_II_HOST_DEVICE vector
  calculate_flux(Point const & point_m, vector const & jump) const
  {
    Number const tau = continuity_penalty(point_m.get_face());
    if(normal_component_only)
    {
      vector const normal = point_m.normal_vector();
      return (tau * (jump * normal)) * normal;
    }
    else
      return tau * jump;
  }

  bool use_boundary_data     = false;
  bool normal_component_only = true;

  // penalty parameters multiplied by the time step size
  Kokkos::View<Number *, MemorySpace> divergence_penalty, continuity_penalty;
};

template<template<int> typename Creator, int degree, typename OperatorHost>
auto
create_operator_for_degree(OperatorHost const & operator_host, unsigned int const degree_runtime)
{
  if(degree_runtime == degree)
    return Creator<degree>::create(operator_host);

  if constexpr(degree < Parameters::max_degree_device)
    return create_operator_for_degree<Creator, degree + 1>(operator_host, degree_runtime);

  AssertThrow(false, dealii::ExcMessage("Polynomial degree is not implemented on the device."));
  return Creator<degree>::create(operator_host);
}

/**
 * Returns whether the elements are continuous, i.e. a level of multigrid.
 */
template<int dim, typename OperatorHost>
bool
is_continuous(OperatorHost const & operator_host)
{
  return operator_host.get_matrix_free()
           .get_dof_handler(operator_host.get_dof_index())
           .get_fe(0)
           .n_dofs_per_vertex() > 0;
}

template<int dim, typename OperatorHost>
unsigned int
get_degree(OperatorHost const & operator_host)
{
  dealii::DoFHandler<dim> const & dof_handler =
    operator_host.get_matrix_free().get_dof_handler(operator_host.get_dof_index());

  AssertThrow(dof_handler.get_fe_collection().size() == 1 and
                dof_handler.get_fe().reference_cell().is_hyper_cube() and
                (dof_handler.get_fe().n_dofs_per_face() == 0 or
                 dof_handler.get_fe().n_dofs_per_vertex() > 0),
              dealii::ExcMessage("The operators of the velocity are only implemented on the device "
                                 "for discontinuous elements on hypercubes and the continuous "
                                 "elements used by multigrid."));

  return dof_handler.get_fe().degree;
}

template<int dim, typename Number, typename NumberHost, bool has_convective_term>
struct MomentumCreator
{
  typedef MomentumOperator<dim, NumberHost> OperatorHost;

  template<int degree>
  struct Creator
  {
    static std::shared_ptr<Portable::OperatorBase<Number>>
    create(OperatorHost const & momentum_operator)
    {
      if(momentum_operator.get_data().viscous_kernel_data.formulation_viscous_term ==
         FormulationViscousTerm::DivergenceFormulation)
        return create<true>(momentum_operator);
      else
        return create<false>(momentum_operator);
    }

    template<bool divergence_formulation>
    static std::shared_ptr<Portable::OperatorBase<Number>>
    create(OperatorHost const & momentum_operator)
    {
      typedef MomentumKernel<dim, Number, divergence_formulation, has_convective_term> Kernel;

      // The levels of multigrid use single precision.
      if constexpr(std::is_same_v<NumberHost, float>)
        if(is_continuous<dim>(momentum_operator))
          return std::make_shared<
            Portable::ContinuousOperator<OperatorHost, dim, degree, dim, Number, Kernel>>(
            momentum_operator);

      if constexpr(has_convective_term)
      {
        // see SpatialOperatorBase::fill_matrix_free_data()
        int constexpr n_q_points_1d_overintegration = degree + (degree + 2) / 2;

        if(momentum_operator.get_matrix_free().get_n_q_points(momentum_operator.get_quad_index()) ==
           dealii::Utilities::pow(n_q_points_1d_overintegration, dim))
          return std::make_shared<Portable::DiscontinuousOperator<OperatorHost,
                                                                  dim,
                                                                  degree,
                                                                  dim,
                                                                  Number,
                                                                  Kernel,
                                                                  n_q_points_1d_overintegration>>(
            momentum_operator);
      }

      return std::make_shared<
        Portable::DiscontinuousOperator<OperatorHost, dim, degree, dim, Number, Kernel>>(
        momentum_operator);
    }
  };
};

template<int dim, typename Number, typename NumberHost>
struct ProjectionCreator
{
  template<int degree>
  struct Creator
  {
    static std::shared_ptr<Portable::OperatorBase<Number>>
    create(ProjectionOperator<dim, NumberHost> const & projection_operator)
    {
      return std::make_shared<Portable::DiscontinuousOperator<ProjectionOperator<dim, NumberHost>,
                                                              dim,
                                                              degree,
                                                              dim,
                                                              Number,
                                                              ProjectionKernel<dim, Number>>>(
        projection_operator);
    }
  };
};
} // namespace DeviceImplementation

namespace DeviceImplementation
{
template<int dim, typename Number, bool has_convective_term>
std::shared_ptr<Portable::OperatorBase<Number>>
create_momentum_operator_hypercube(MomentumOperator<dim, Number> const & momentum_operator,
                                   bool const                            mixed_precision)
{
  unsigned int const degree = get_degree<dim>(momentum_operator);

  auto const operator_device = create_operator_for_degree<
    MomentumCreator<dim, Number, Number, has_convective_term>::template Creator,
    1>(momentum_operator, degree);

  if constexpr(not(std::is_same_v<Number, float>))
    if(mixed_precision)
      operator_device->set_single_precision_operator(
        create_operator_for_degree<
          MomentumCreator<dim, float, Number, has_convective_term>::template Creator,
          1>(momentum_operator, degree));

  return operator_device;
}
} // namespace DeviceImplementation

namespace DeviceImplementation
{
/**
 * Returns whether operators with sum factorization are not available, i.e. for all cells except
 * hypercubes, and H(div) elements (which are not a tensor product of the same one-dimensional
 * elements).
 */
template<int dim, typename OperatorHost>
bool
use_general_operator(OperatorHost const & operator_host)
{
  dealii::DoFHandler<dim> const & dof_handler =
    operator_host.get_matrix_free().get_dof_handler(operator_host.get_dof_index());

  return dof_handler.get_fe_collection().size() > 1 or
         not(dof_handler.get_fe().reference_cell().is_hyper_cube()) or
         Portable::has_vector_valued_shape_functions(dof_handler.get_fe());
}

template<int dim, typename Number, typename NumberHost, bool has_convective_term>
std::shared_ptr<Portable::OperatorBase<Number>>
create_momentum_operator_general(MomentumOperator<dim, NumberHost> const & momentum_operator,
                                 std::vector<dealii::types::global_dof_index> const * identity_rows)
{
  auto const create = [&]<bool divergence_formulation, bool is_vector_valued>()
    -> std::shared_ptr<Portable::OperatorBase<Number>> {
    return std::make_shared<Portable::GeneralOperator<
      MomentumOperator<dim, NumberHost>,
      dim,
      dim,
      Number,
      MomentumKernel<dim, Number, divergence_formulation, has_convective_term>,
      is_vector_valued>>(momentum_operator, identity_rows);
  };

  bool const divergence_formulation =
    momentum_operator.get_data().viscous_kernel_data.formulation_viscous_term ==
    FormulationViscousTerm::DivergenceFormulation;

  if(Portable::has_vector_valued_shape_functions(
       momentum_operator.get_matrix_free()
         .get_dof_handler(momentum_operator.get_dof_index())
         .get_fe(0)))
    return divergence_formulation ? create.template operator()<true, true>() :
                                    create.template operator()<false, true>();
  else
    return divergence_formulation ? create.template operator()<true, false>() :
                                    create.template operator()<false, false>();
}
} // namespace DeviceImplementation

template<int dim, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_momentum_operator_without_obstacle(
  MomentumOperator<dim, Number> const &                momentum_operator,
  bool const                                           mixed_precision,
  std::vector<dealii::types::global_dof_index> const * identity_rows)
{
  bool const has_convective_term = momentum_operator.get_data().convective_problem;

  if(DeviceImplementation::use_general_operator<dim>(momentum_operator))
  {
    auto const create = [&]<typename NumberDevice>(NumberDevice const) {
      return has_convective_term ?
               DeviceImplementation::
                 create_momentum_operator_general<dim, NumberDevice, Number, true>(
                   momentum_operator, identity_rows) :
               DeviceImplementation::
                 create_momentum_operator_general<dim, NumberDevice, Number, false>(
                   momentum_operator, identity_rows);
    };

    auto const operator_device = create(Number());
    if constexpr(not(std::is_same_v<Number, float>))
      if(mixed_precision)
        operator_device->set_single_precision_operator(create(float()));
    return operator_device;
  }

  AssertThrow(identity_rows == nullptr, dealii::ExcNotImplemented());

  if(has_convective_term)
    return DeviceImplementation::create_momentum_operator_hypercube<dim, Number, true>(
      momentum_operator, mixed_precision);
  else
    return DeviceImplementation::create_momentum_operator_hypercube<dim, Number, false>(
      momentum_operator, mixed_precision);
}

namespace DeviceImplementation
{
/**
 * Whether the operator on the device computes the inverse diagonal by the operator on the CPU.
 */
template<int dim, typename Number>
bool
diagonal_is_computed_on_host(MomentumOperator<dim, Number> const & momentum_operator)
{
  return not(use_general_operator<dim>(momentum_operator)) and
         not(is_continuous<dim>(momentum_operator));
}
} // namespace DeviceImplementation

template<int dim, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_momentum_operator_device(MomentumOperator<dim, Number> const & momentum_operator,
                                bool const                            mixed_precision,
                                std::vector<dealii::types::global_dof_index> const * identity_rows)
{
  auto const operator_device =
    create_momentum_operator_without_obstacle<dim, Number>(momentum_operator,
                                                           mixed_precision,
                                                           identity_rows);

  if(momentum_operator.get_immersed_obstacle_kernel() == nullptr)
    return operator_device;

  auto const add_obstacle =
    [&]<typename NumberDevice>(std::shared_ptr<Portable::OperatorBase<NumberDevice>> const & op) {
      return std::make_shared<
        DeviceImplementation::ImmersedObstacleOperator<dim, NumberDevice, Number>>(
        op,
        momentum_operator,
        identity_rows,
        DeviceImplementation::diagonal_is_computed_on_host<dim>(momentum_operator));
    };

  auto const operator_with_obstacle = add_obstacle(operator_device);
  if constexpr(not(std::is_same_v<Number, float>))
    if(operator_device->get_single_precision_operator() != nullptr)
      operator_with_obstacle->set_single_precision_operator(
        add_obstacle(operator_device->get_single_precision_operator()));

  return operator_with_obstacle;
}

template<int dim, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_projection_operator_device(ProjectionOperator<dim, Number> const & projection_operator,
                                  bool const                              mixed_precision)
{
  bool const is_general = DeviceImplementation::use_general_operator<dim>(projection_operator);
  unsigned int const degree =
    is_general ? 0 : DeviceImplementation::get_degree<dim>(projection_operator);

  auto const create =
    [&]<typename NumberDevice>(
      NumberDevice const) -> std::shared_ptr<Portable::OperatorBase<NumberDevice>> {
    if(is_general)
      return std::make_shared<
        Portable::GeneralOperator<ProjectionOperator<dim, Number>,
                                  dim,
                                  dim,
                                  NumberDevice,
                                  DeviceImplementation::ProjectionKernel<dim, NumberDevice>>>(
        projection_operator);
    else
      return DeviceImplementation::create_operator_for_degree<
        DeviceImplementation::ProjectionCreator<dim, NumberDevice, Number>::template Creator,
        1>(projection_operator, degree);
  };

  auto const operator_device = create(Number());
  if constexpr(not(std::is_same_v<Number, float>))
    if(mixed_precision)
      operator_device->set_single_precision_operator(create(float()));

  return operator_device;
}

template<int dim, typename Number>
bool
viscosity_is_computed_on_device(MomentumOperator<dim, Number> const & momentum_operator)
{
  return DeviceImplementation::use_general_operator<dim>(momentum_operator) and
         DeviceImplementation::ViscosityKernel<dim, Number>::is_implemented(momentum_operator);
}

template<int dim, typename Number>
std::shared_ptr<PreconditionerBase<Number>>
create_inverse_mass_preconditioner_device(dealii::MatrixFree<dim, Number> const & matrix_free,
                                          unsigned int const                      dof_index,
                                          unsigned int const                      quad_index,
                                          bool const                              mixed_precision)
{
  return Portable::
    create_inverse_mass_preconditioner<dim, dim, Number, Parameters::max_degree_device>(
      matrix_free, dof_index, quad_index, mixed_precision);
}

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_VELOCITY_OPERATORS_TEMPLATES_H_ */
