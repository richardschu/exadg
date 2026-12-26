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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_VISCOSITY_KERNEL_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_VISCOSITY_KERNEL_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/matrix_free/portable/general_matrix_free.h>

namespace ExaDG
{
namespace IncNS
{
namespace DeviceImplementation
{
/**
 * Computes the viscosity in the quadrature points of cells and faces from the gradient of the
 * velocity on the device, see GeneralizedNewtonianModel for the CPU. Hence, only the velocity is
 * copied to the device. The values on inner faces are the harmonic means of both sides.
 */
template<int dim, typename Number>
struct ViscosityKernel
{
  typedef dealii::MemorySpace::Default::kokkos_space             MemorySpace;
  typedef Kokkos::View<Number **, MemorySpace>                   View;
  typedef typename MemorySpace::execution_space                  ExecutionSpace;
  typedef dealii::Tensor<1, dim, dealii::Tensor<1, dim, Number>> tensor;

  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    dealii::EvaluationFlags::gradients;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate =
    dealii::EvaluationFlags::nothing;

  static constexpr dealii::EvaluationFlags::EvaluationFlags face_evaluate  = evaluate;
  static constexpr dealii::EvaluationFlags::EvaluationFlags face_integrate = integrate;

  /**
   * Only the generalized Newtonian models are implemented.
   */
  template<typename OperatorHost>
  static bool
  is_implemented(OperatorHost const & momentum_operator)
  {
    auto const & data = momentum_operator.get_data();

    return data.viscous_problem and data.viscous_kernel_data.viscosity_is_variable and
           data.viscous_kernel_data.formulation_viscous_term ==
             FormulationViscousTerm::DivergenceFormulation and
           data.generalized_newtonian_model_data.is_active and
           data.generalized_newtonian_model_data.generalized_newtonian_model ==
             GeneralizedNewtonianViscosityModel::GeneralizedCarreauYasuda and
           not(data.turbulence_model_data.is_active) and
           data.prescribed_viscosity_function == nullptr and data.material_viscosities.empty() and
           momentum_operator.get_viscous_kernel()->get_use_velocity_own_storage();
  }

  /**
   * `viscosity_cell` and `viscosity_face` are resized if necessary.
   */
  template<typename OperatorHost, typename MatrixFreeDevice>
  static void
  update(View &                   viscosity_cell,
         View &                   viscosity_face,
         OperatorHost const &     momentum_operator,
         MatrixFreeDevice const & matrix_free_device)
  {
    GeneralizedNewtonianModelData const & model =
      momentum_operator.get_data().generalized_newtonian_model_data;

    ViscosityKernel kernel;
    kernel.viscosity = momentum_operator.get_data().viscous_kernel_data.viscosity;
    kernel.margin    = model.viscosity_margin;
    kernel.kappa     = model.kappa;
    kernel.lambda    = model.lambda;
    kernel.a         = model.a;
    kernel.exponent  = (model.n - 1.0) / model.a;

    if(matrix_free_device.get_group().is_owner())
    {
      resize(viscosity_cell,
             "viscosity_cell",
             matrix_free_device.n_cells(),
             matrix_free_device.get_max_n_q_points());
      resize(viscosity_face,
             "viscosity_face",
             matrix_free_device.n_faces(),
             matrix_free_device.get_max_n_q_points_face());
    }
    kernel.viscosity_cell = viscosity_cell;
    kernel.viscosity_face = viscosity_face;

    matrix_free_device.evaluate(kernel, momentum_operator.get_viscous_kernel()->get_velocity());
  }

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    viscosity_cell(integrator.get_current_cell_index(), q) =
      calculate_viscosity(integrator.get_gradient(q));
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  inner_face(Point const & point_m, Point const & point_p) const
  {
    Number const nu_m = calculate_viscosity(point_m.get_gradient());
    Number const nu_p = calculate_viscosity(point_p.get_gradient());

    viscosity_face(point_m.get_face(), point_m.get_q()) = Number(2.0) * nu_m * nu_p / (nu_m + nu_p);
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  boundary_face(Point const & point_m) const
  {
    viscosity_face(point_m.get_face(), point_m.get_q()) =
      calculate_viscosity(point_m.get_gradient());
  }

private:
  static void
  resize(View & view, std::string const & name, unsigned int const n, unsigned int const n_q_points)
  {
    if(view.extent(0) != n or view.extent(1) != n_q_points)
      view = View(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), n, n_q_points);
  }

  template<typename Gradient>
  DEAL_II_HOST_DEVICE Number
  calculate_viscosity(Gradient const & gradient) const
  {
    // 2 * symmetric gradient : symmetric gradient
    Number sum = 0.0;
    for(unsigned int c = 0; c < dim; ++c)
      for(unsigned int d = 0; d < dim; ++d)
      {
        Number const entry = gradient[c][d] + gradient[d][c];
        sum += Number(0.5) * entry * entry;
      }

    return viscosity +
           margin * Kokkos::pow(kappa + Kokkos::pow(Kokkos::sqrt(sum) * lambda, a), exponent);
  }

  // parameters of the generalized Carreau-Yasuda model
  Number viscosity = 0.0, margin = 0.0, kappa = 0.0, lambda = 0.0, a = 0.0, exponent = 0.0;

  // cell or face, quadrature point
  View viscosity_cell, viscosity_face;
};

} // namespace DeviceImplementation
} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_VISCOSITY_KERNEL_H_ */
