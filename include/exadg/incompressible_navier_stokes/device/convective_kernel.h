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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_CONVECTIVE_KERNEL_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_CONVECTIVE_KERNEL_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/weak_boundary_conditions.h>
#include <exadg/matrix_free/portable/discontinuous_operator.h>

namespace ExaDG
{
namespace IncNS
{
namespace DeviceImplementation
{
/**
 * Fluxes of the linearized (or linearly implicit) convective term on the device, see
 * Operators::ConvectiveKernel for the CPU. The velocity at which the operator is linearized (or the
 * transport velocity) is evaluated on the CPU and stored in the quadrature points.
 */
template<int dim, typename Number>
struct ConvectiveTerm
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  typedef dealii::Tensor<1, dim, Number>                         vector;
  typedef dealii::Tensor<1, dim, dealii::Tensor<1, dim, Number>> tensor;

  /**
   * Adds the fluxes tested by the values and the gradients of the test functions.
   */
  template<typename Value, typename Gradient>
  DEAL_II_HOST_DEVICE void
  add_cell_fluxes(vector &           value_flux,
                  tensor &           gradient_flux,
                  Value const &      delta_u,
                  Gradient const &   grad_delta_u,
                  unsigned int const cell,
                  unsigned int const q) const
  {
    vector u;
    for(unsigned int d = 0; d < dim; ++d)
      u[d] = velocity_cell(cell, q, d);

    if(is_divergence_formulation)
    {
      // minus sign due to integration by parts
      for(unsigned int c = 0; c < dim; ++c)
        for(unsigned int d = 0; d < dim; ++d)
          gradient_flux[c][d] -=
            is_nonlinear ? u[c] * delta_u[d] + delta_u[c] * u[d] : delta_u[c] * u[d];
    }
    else
    {
      for(unsigned int c = 0; c < dim; ++c)
        for(unsigned int d = 0; d < dim; ++d)
          value_flux[c] += grad_delta_u[c][d] * u[d];

      if(is_nonlinear)
        for(unsigned int c = 0; c < dim; ++c)
          for(unsigned int d = 0; d < dim; ++d)
            value_flux[c] += velocity_gradient_cell(cell, q, c * dim + d) * delta_u[d];
    }
  }

  /**
   * Fluxes tested by the values of the test functions of both cells.
   */
  template<bool is_inner_face>
  DEAL_II_HOST_DEVICE void
  calculate_face_fluxes(vector &           flux_m,
                        vector &           flux_p,
                        vector const &     delta_u_m,
                        vector const &     delta_u_p,
                        vector const &     normal,
                        unsigned int const face,
                        unsigned int const q,
                        bool const         is_outflow_boundary) const
  {
    vector u_m, u_p;
    for(unsigned int d = 0; d < dim; ++d)
    {
      u_m[d] = velocity_face(face, q, d);
      u_p[d] = velocity_face(face, q, dim + d);
    }

    vector const jump = delta_u_m - delta_u_p;

    vector flux;
    if(is_divergence_formulation)
    {
      // Lax-Friedrichs flux
      Number const u_m_n = u_m * normal;
      Number const u_p_n = u_p * normal;

      Number const lambda = lambda_factor * Kokkos::max(Kokkos::abs(u_m_n), Kokkos::abs(u_p_n));

      flux = Number(0.5) * (u_m_n * delta_u_m + u_p_n * delta_u_p + lambda * jump);

      if(is_nonlinear)
      {
        Number const delta_u_m_n = delta_u_m * normal;
        Number const delta_u_p_n = delta_u_p * normal;

        flux += Number(0.5) * (delta_u_m_n * u_m + delta_u_p_n * u_p);

        if(exact_linearization_upwind)
        {
          Number const delta_lambda =
            lambda_factor * (Kokkos::abs(u_m_n) >= Kokkos::abs(u_p_n) ? sign(u_m_n) * delta_u_m_n :
                                                                        sign(u_p_n) * delta_u_p_n);
          flux += (Number(0.5) * delta_lambda) * (u_m - u_p);
        }
      }

      if(is_outflow_boundary and use_outflow_bc and u_m_n < Number(0.0))
        flux = vector();

      flux_m = flux;
      if constexpr(is_inner_face)
        flux_p = -flux;
    }
    else
    {
      // upwind flux
      vector const average_u       = Number(0.5) * (u_m + u_p);
      vector const average_delta_u = Number(0.5) * (delta_u_m + delta_u_p);

      Number average_u_normal = average_u * normal;
      if(is_ale)
        average_u_normal -= grid_velocity_normal_face(face, q);

      flux = average_u_normal * average_delta_u +
             (Number(0.5) * upwind_factor * Kokkos::abs(average_u_normal)) * jump;

      // The strong formulation is implemented, i.e. integration by parts is performed twice.
      vector correction_m = average_u_normal * delta_u_m;
      vector correction_p = average_u_normal * delta_u_p;

      if(is_nonlinear)
      {
        Number const average_delta_u_normal = average_delta_u * normal;

        flux += average_delta_u_normal * average_u;
        if(exact_linearization_upwind)
          flux += (Number(0.5) * upwind_factor * sign(average_u_normal) * average_delta_u_normal) *
                  (u_m - u_p);

        correction_m += average_delta_u_normal * u_m;
        correction_p += average_delta_u_normal * u_p;
      }

      if(is_outflow_boundary and use_outflow_bc and average_u_normal < Number(0.0))
        flux = vector();

      flux_m = flux - correction_m;
      if constexpr(is_inner_face)
        flux_p = correction_p - flux;
    }
  }

  /**
   * Exterior value of the solution on boundary faces for homogeneous boundary data, where
   * `value_mirror` is the value of the mirror principle.
   */
  DEAL_II_HOST_DEVICE vector
  get_exterior_value(BoundaryTypeU const boundary_type, vector const & value_mirror) const
  {
    if(not(is_mirror_principle) and (boundary_type == BoundaryTypeU::Dirichlet or
                                     boundary_type == BoundaryTypeU::DirichletCached))
      return vector();
    else
      return value_mirror;
  }

  template<typename NumberHost, typename MatrixFreeDevice>
  void
  update_cells(MomentumOperator<dim, NumberHost> const & momentum_operator,
               MatrixFreeDevice const &                  matrix_free_device,
               Portable::RankGroup const &               group)
  {
    typedef Operators::ConvectiveKernel<dim, NumberHost> KernelHost;

    dealii::MatrixFree<dim, NumberHost> const & matrix_free = momentum_operator.get_matrix_free();
    KernelHost const &                          kernel = *momentum_operator.get_convective_kernel();
    Operators::ConvectiveKernelData const &     data   = kernel.get_data();

    AssertThrow(data.temporal_treatment == TreatmentOfConvectiveTerm::Implicit or
                  data.temporal_treatment == TreatmentOfConvectiveTerm::LinearlyImplicit,
                dealii::ExcMessage("Not implemented."));

    is_divergence_formulation =
      data.formulation == FormulationConvectiveTerm::DivergenceFormulation;
    is_nonlinear  = data.temporal_treatment == TreatmentOfConvectiveTerm::Implicit;
    upwind_factor = data.upwind_factor;
    lambda_factor =
      data.upwind_factor * (is_nonlinear or data.consistent_with_nonlinear_operator ? 2.0 : 1.0);
    exact_linearization_upwind = data.exact_linearization_upwind;
    use_outflow_bc             = data.use_outflow_bc;
    is_mirror_principle        = data.type_dirichlet_bc == TypeDirichletBCs::Mirror;
    is_ale                     = data.ale;

    bool const         needs_gradient = is_nonlinear and not(is_divergence_formulation);
    unsigned int const quad_index     = momentum_operator.get_quad_index();
    unsigned int const n_q_points_max = get_max_n_q_points(matrix_free, quad_index);

    auto const u = Portable::create_shared_view(
      group, velocity_cell, "velocity_cell", matrix_free_device.n_cells(), n_q_points_max, dim);
    auto const grad_u =
      Portable::create_shared_view(group,
                                   velocity_gradient_cell,
                                   "velocity_gradient_cell",
                                   needs_gradient ? matrix_free_device.n_cells() : 0,
                                   n_q_points_max,
                                   dim * dim);

    unsigned int const n_batches = velocity_is_set(kernel) ? matrix_free.n_cell_batches() : 0;
    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      kernel.reinit_cell(batch);

      unsigned int const n_lanes    = matrix_free.n_active_entries_per_cell_batch(batch);
      unsigned int const first_cell = matrix_free_device.get_cell_index(batch, 0);
      unsigned int const n_q_points =
        get_n_q_points(matrix_free, momentum_operator.get_dof_index(), quad_index, batch);
      for(unsigned int q = 0; q < n_q_points; ++q)
      {
        auto velocity = kernel.get_velocity_cell(q);
        if(is_ale)
          velocity -= kernel.get_grid_velocity_cell(q);

        for(unsigned int d = 0; d < dim; ++d)
          for(unsigned int v = 0; v < n_lanes; ++v)
            u(first_cell + v, q, d) = velocity[d][v];

        if(needs_gradient)
        {
          auto const gradient = kernel.get_velocity_gradient_cell(q);
          for(unsigned int c = 0; c < dim; ++c)
            for(unsigned int d = 0; d < dim; ++d)
              for(unsigned int v = 0; v < n_lanes; ++v)
                grad_u(first_cell + v, q, c * dim + d) = gradient[c][d][v];
        }
      }
    }

    u.copy_to_device(velocity_cell);
    grad_u.copy_to_device(velocity_gradient_cell);
  }

  /**
   * update_cells() has to be called before.
   */
  template<typename NumberHost, typename FaceOperator>
  void
  update_faces(MomentumOperator<dim, NumberHost> const & momentum_operator,
               FaceOperator const &                      face_operator)
  {
    typedef Operators::ConvectiveKernel<dim, NumberHost> KernelHost;

    dealii::MatrixFree<dim, NumberHost> const & matrix_free = momentum_operator.get_matrix_free();
    KernelHost const &                          kernel = *momentum_operator.get_convective_kernel();
    Operators::ConvectiveKernelData const &     data   = kernel.get_data();
    BoundaryDescriptorU<dim> const &            bc     = *momentum_operator.get_data().bc;

    unsigned int const n_q_points_max = face_operator.get_max_n_q_points_face();

    auto const u             = Portable::create_shared_view(face_operator.get_group(),
                                                velocity_face,
                                                "velocity_face",
                                                face_operator.n_faces(),
                                                n_q_points_max,
                                                2 * dim);
    auto const u_grid_normal = Portable::create_shared_view(face_operator.get_group(),
                                                            grid_velocity_normal_face,
                                                            "grid_velocity_normal_face",
                                                            is_ale ? face_operator.n_faces() : 0,
                                                            n_q_points_max);

    // The transport velocity does not fulfill the boundary conditions in general.
    bool const use_boundary_data = is_nonlinear or data.consistent_with_nonlinear_operator;

    FaceIntegratorMixed<dim, dim, NumberHost> integrator_mixed(matrix_free,
                                                               true,
                                                               momentum_operator.get_dof_index(),
                                                               momentum_operator.get_quad_index());

    unsigned int const n_inner_batches = matrix_free.n_inner_face_batches();
    unsigned int const n_batches =
      velocity_is_set(kernel) ? n_inner_batches + matrix_free.n_boundary_face_batches() : 0;
    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      bool const is_inner_face = batch < n_inner_batches;

      integrator_mixed.reinit(batch);
      FaceIntegrator<dim, dim, NumberHost> & integrator = integrator_mixed.get();
      if(is_inner_face)
        kernel.reinit_face(batch);
      else
        kernel.reinit_boundary_face(batch);

      unsigned int const n_lanes    = matrix_free.n_active_entries_per_face_batch(batch);
      unsigned int const first_face = face_operator.get_face_index(batch, 0);
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        auto const u_m = kernel.get_velocity_m(q);
        auto       u_p = u_m;
        if(is_inner_face)
          u_p = kernel.get_velocity_p(q);
        else if(use_boundary_data)
        {
          dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(batch);

          u_p = calculate_exterior_value_convective(u_m,
                                                    q,
                                                    integrator,
                                                    OperatorType::full,
                                                    bc.get_boundary_type(boundary_id),
                                                    data.type_dirichlet_bc,
                                                    boundary_id,
                                                    momentum_operator.get_data().bc,
                                                    momentum_operator.get_time());
        }

        for(unsigned int d = 0; d < dim; ++d)
          for(unsigned int v = 0; v < n_lanes; ++v)
          {
            u(first_face + v, q, d)       = u_m[d][v];
            u(first_face + v, q, dim + d) = u_p[d][v];
          }

        if(is_ale)
        {
          auto const normal_velocity =
            kernel.get_grid_velocity_face(q) * integrator.normal_vector(q);
          for(unsigned int v = 0; v < n_lanes; ++v)
            u_grid_normal(first_face + v, q) = normal_velocity[v];
        }
      }
    }

    u.copy_to_device(velocity_face);
    u_grid_normal.copy_to_device(grid_velocity_normal_face);
  }

private:
  /**
   * The operator is created before the first velocity is known. The device has to be updated again
   * once the velocity has been set.
   */
  template<typename NumberHost>
  static bool
  velocity_is_set(Operators::ConvectiveKernel<dim, NumberHost> const & kernel)
  {
    return kernel.get_velocity().size() > 0;
  }

  DEAL_II_HOST_DEVICE static Number
  sign(Number const x)
  {
    return x > Number(0.0) ? Number(1.0) : (x < Number(0.0) ? Number(-1.0) : Number(0.0));
  }

  bool is_divergence_formulation = true;
  // linearization of the nonlinear term, or linear transport
  bool is_nonlinear               = true;
  bool exact_linearization_upwind = false;
  bool use_outflow_bc             = false;
  bool is_mirror_principle        = true;
  bool is_ale                     = false;

  Number upwind_factor = 1.0;
  // factor of max(|u_m * n|, |u_p * n|) in the Lax-Friedrichs flux
  Number lambda_factor = 2.0;

  // cell or face, quadrature point, component; the velocity in cells is relative to the grid
  Kokkos::View<Number ***, MemorySpace> velocity_cell, velocity_gradient_cell, velocity_face;
  Kokkos::View<Number **, MemorySpace>  grid_velocity_normal_face;
};

/**
 * Used if there is no convective term.
 */
struct NoConvectiveTerm
{
};

} // namespace DeviceImplementation
} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_CONVECTIVE_KERNEL_H_ */
