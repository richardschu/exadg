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

#ifndef EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_DEVICE_TEMPLATES_H_
#define EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_DEVICE_TEMPLATES_H_

// ExaDG
#include <exadg/matrix_free/portable/discontinuous_operator.h>
#include <exadg/matrix_free/portable/general_operator.h>
#include <exadg/matrix_free/portable/quadrature_point_operator.h>
#include <exadg/poisson/device/laplace_operator.h>
#include <exadg/poisson/device/laplace_operator_device.h>
#include <exadg/poisson/user_interface/parameters.h>

namespace ExaDG
{
namespace Poisson
{
namespace DeviceImplementation
{
/**
 * Weak Laplace operator with homogeneous boundary conditions for discontinuous elements (symmetric
 * interior penalty method), see Operators::LaplaceKernel for the CPU.
 */
template<typename Number>
struct LaplaceKernelDG : public LaplaceKernel
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  static constexpr dealii::EvaluationFlags::EvaluationFlags face_evaluate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
  static constexpr dealii::EvaluationFlags::EvaluationFlags face_integrate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;

  static constexpr bool face_needs_full_gradients = false;

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  inner_face(Point const & point_m, Point const & point_p) const
  {
    auto const jump = point_m.get_value() - point_p.get_value();

    auto const gradient_flux = Number(-0.5) * jump;
    auto const value_flux =
      Number(0.5) * (point_m.get_normal_derivative() + point_p.get_normal_derivative()) -
      penalty_parameter(point_m.get_face()) * jump;

    point_m.submit_normal_derivative(gradient_flux);
    point_p.submit_normal_derivative(gradient_flux);

    point_m.submit_value(-value_flux);
    point_p.submit_value(value_flux); // + sign since n⁺ = -n⁻
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  boundary_face(Point const & point_m) const
  {
    // homogeneous boundary conditions: value_p = -value_m and equal normal derivatives on Dirichlet
    // boundaries, value_p = value_m and vanishing normal derivative on Neumann boundaries
    Number const is_dirichlet = is_dirichlet_boundary(point_m.get_face() - n_inner_faces);

    auto const value      = is_dirichlet * point_m.get_value();
    auto const value_flux = is_dirichlet * point_m.get_normal_derivative() -
                            (Number(2.0) * penalty_parameter(point_m.get_face())) * value;

    point_m.submit_normal_derivative(-value);
    point_m.submit_value(-value_flux);
  }

  template<int dim, int n_components, typename MatrixFreeDevice, typename FaceOperator>
  void
  update(Poisson::LaplaceOperator<dim, Number, n_components> const & operator_host,
         MatrixFreeDevice const &,
         FaceOperator const & face_operator)
  {
    dealii::MatrixFree<dim, Number> const & matrix_free = operator_host.get_matrix_free();

    n_inner_faces = face_operator.n_inner_faces();

    auto const tau       = Portable::create_shared_view(face_operator.get_group(),
                                                  penalty_parameter,
                                                  "penalty_parameter",
                                                  face_operator.n_faces());
    auto const dirichlet = Portable::create_shared_view(face_operator.get_group(),
                                                        is_dirichlet_boundary,
                                                        "is_dirichlet_boundary",
                                                        face_operator.n_faces() - n_inner_faces);

    auto const tau_batches = operator_host.get_penalty_parameter_of_faces();
    Portable::for_each_face(
      matrix_free,
      face_operator,
      0,
      tau_batches.size(),
      [&](unsigned int const batch, unsigned int const v, unsigned int const face) {
        tau(face) = tau_batches[batch][v];
        if(face >= n_inner_faces)
        {
          BoundaryType const boundary_type =
            operator_host.get_data().bc->get_boundary_type(matrix_free.get_boundary_id(batch));

          dirichlet(face - n_inner_faces) = boundary_type != BoundaryType::Neumann;
        }
      });

    tau.copy_to_device(penalty_parameter);
    dirichlet.copy_to_device(is_dirichlet_boundary);
  }

  unsigned int n_inner_faces = 0;

  // interior and boundary faces
  Kokkos::View<Number *, MemorySpace> penalty_parameter;

  // boundary faces: 1 for Dirichlet, and 0 for Neumann boundary conditions
  Kokkos::View<Number *, MemorySpace> is_dirichlet_boundary;
};

template<int degree, int dim, int n_components, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_laplace_operator_dg_for_degree(
  Poisson::LaplaceOperator<dim, Number, n_components> const & laplace_operator,
  unsigned int const                                          degree_runtime)
{
  if(degree_runtime == degree)
    return std::make_shared<
      Portable::DiscontinuousOperator<Poisson::LaplaceOperator<dim, Number, n_components>,
                                      dim,
                                      degree,
                                      n_components,
                                      Number,
                                      LaplaceKernelDG<Number>>>(laplace_operator);

  if constexpr(degree < Parameters::max_degree_device)
    return create_laplace_operator_dg_for_degree<degree + 1>(laplace_operator, degree_runtime);

  AssertThrow(false, dealii::ExcMessage("Polynomial degree is not implemented on the device."));
  return nullptr;
}
} // namespace DeviceImplementation

template<int dim, int n_components, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_laplace_operator_device(LaplaceOperator<dim, Number, n_components> const & laplace_operator)
{
  dealii::DoFHandler<dim> const & dof_handler =
    laplace_operator.get_matrix_free().get_dof_handler(laplace_operator.get_dof_index());

  if(dof_handler.get_fe(0).n_dofs_per_vertex() > 0)
    return Portable::create_quadrature_point_operator<dim, n_components, Number>(laplace_operator);

  if(dof_handler.get_fe_collection().size() > 1 or
     not(dof_handler.get_fe(0).reference_cell().is_hyper_cube()))
    return std::make_shared<
      Portable::GeneralOperator<LaplaceOperator<dim, Number, n_components>,
                                dim,
                                n_components,
                                Number,
                                DeviceImplementation::LaplaceKernelDG<Number>>>(laplace_operator);

  return DeviceImplementation::create_laplace_operator_dg_for_degree<1>(
    laplace_operator, dof_handler.get_fe().degree);
}

} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_DEVICE_TEMPLATES_H_ */
