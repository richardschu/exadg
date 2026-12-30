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

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    if(has_coefficient)
      integrator.submit_gradient(coefficient_cell(
                                   Portable::get_quadrature_point(integrator, q).cell) *
                                   integrator.get_gradient(q),
                                 q);
    else
      integrator.submit_gradient(integrator.get_gradient(q), q);
  }

  template<typename Point>
  DEAL_II_HOST_DEVICE void
  inner_face(Point const & point_m, Point const & point_p) const
  {
    auto const jump = point_m.get_value() - point_p.get_value();

    Number const c_m = has_coefficient ? coefficient_face(point_m.get_face(), 0) : Number(1.0);
    Number const c_p = has_coefficient ? coefficient_face(point_m.get_face(), 1) : Number(1.0);

    auto const gradient_flux = Number(-0.5) * jump;
    auto const value_flux    = Number(0.5) * (c_m * point_m.get_normal_derivative() +
                                           c_p * point_p.get_normal_derivative()) -
                            penalty_parameter(point_m.get_face()) * jump;

    point_m.submit_normal_derivative(c_m * gradient_flux);
    point_p.submit_normal_derivative(c_p * gradient_flux);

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

    Number const c = has_coefficient ? coefficient_face(point_m.get_face(), 0) : Number(1.0);

    auto const value      = is_dirichlet * point_m.get_value();
    auto const value_flux = (is_dirichlet * c) * point_m.get_normal_derivative() -
                            (Number(2.0) * penalty_parameter(point_m.get_face())) * value;

    point_m.submit_normal_derivative(-c * value);
    point_m.submit_value(-value_flux);
  }

  template<int dim, int n_components, typename MatrixFreeDevice, typename FaceOperator>
  void
  update(Poisson::LaplaceOperator<dim, Number, n_components> const & operator_host,
         MatrixFreeDevice const &                                    matrix_free_device,
         FaceOperator const &                                        face_operator)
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

    // see Operators::LaplaceKernel for the coefficients
    auto const & coefficient_batches      = operator_host.get_coefficients_of_cells();
    auto const   coefficient_face_batches = operator_host.get_coefficients_of_faces();

    has_coefficient = coefficient_batches.size() > 0;
    if(has_coefficient)
    {
      auto const cells = Portable::create_shared_view(face_operator.get_group(),
                                                      coefficient_cell,
                                                      "coefficient_cell",
                                                      matrix_free_device.n_cells());
      Portable::for_each_cell(matrix_free,
                              matrix_free_device,
                              [&](unsigned int const batch,
                                  unsigned int const v,
                                  unsigned int const cell) {
                                cells(cell) = coefficient_batches[batch][v];
                              });
      cells.copy_to_device(coefficient_cell);

      auto const faces = Portable::create_shared_view(face_operator.get_group(),
                                                      coefficient_face,
                                                      "coefficient_face",
                                                      face_operator.n_faces(),
                                                      2);
      Portable::for_each_face(matrix_free,
                              face_operator,
                              0,
                              coefficient_face_batches[0].size(),
                              [&](unsigned int const batch,
                                  unsigned int const v,
                                  unsigned int const face) {
                                for(unsigned int i = 0; i < 2; ++i)
                                  faces(face, i) = coefficient_face_batches[i][batch][v];
                              });
      faces.copy_to_device(coefficient_face);
    }

    auto const tau_batches = operator_host.get_penalty_parameter_of_faces();
    Portable::for_each_face(
      matrix_free,
      face_operator,
      0,
      tau_batches.size(),
      [&](unsigned int const batch, unsigned int const v, unsigned int const face) {
        tau(face) = tau_batches[batch][v];
        if(has_coefficient)
          tau(face) *= Number(0.5) * (coefficient_face_batches[0][batch][v] +
                                      coefficient_face_batches[1][batch][v]);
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

  // interior and boundary faces, including the mean coefficient of both cells
  Kokkos::View<Number *, MemorySpace> penalty_parameter;

  bool has_coefficient = false;

  // coefficient of the cells, and of the interior (0) and exterior (1) cell of the faces
  Kokkos::View<Number *, MemorySpace>                      coefficient_cell;
  Kokkos::View<Number **, Kokkos::LayoutLeft, MemorySpace> coefficient_face;

  // boundary faces: 1 for Dirichlet, and 0 for Neumann boundary conditions
  Kokkos::View<Number *, MemorySpace> is_dirichlet_boundary;
};

/**
 * Sum of a Laplace operator on the device and the additional operator of the Laplace operator on
 * the CPU, see LaplaceOperator::set_additional_operator(). If there is no function for the device,
 * the latter is evaluated on the CPU, i.e. the vectors are copied if it is not zero.
 */
template<int dim, int n_components, typename Number>
class LaplaceOperatorWithAdditionalOperator : public Portable::OperatorBase<Number>
{
public:
  typedef typename Portable::OperatorBase<Number>::VectorType VectorType;

  typedef Poisson::LaplaceOperator<dim, Number, n_components> OperatorHost;

  LaplaceOperatorWithAdditionalOperator(
    std::shared_ptr<Portable::OperatorBase<Number>> laplace_operator_device,
    OperatorHost const &                            operator_host)
    : laplace_operator_device(laplace_operator_device), operator_host(operator_host)
  {
  }

  Portable::GroupPartitioner const &
  get_group_partitioner() const final
  {
    return laplace_operator_device->get_group_partitioner();
  }

  dealii::types::global_dof_index
  m() const final
  {
    return laplace_operator_device->m();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    laplace_operator_device->vmult(dst, src);

    if(not(operator_host.has_additional_operator()))
      return;

    ProfilerScope const scope("Additional operator");

    auto const & partitioner = get_group_partitioner();

    if(operator_host.get_additional_operator_device() != nullptr)
    {
      src.update_ghost_values();
      operator_host.get_additional_operator_device()(dst, src, partitioner);
      Portable::compress_add(dst);
      src.zero_out_ghost_values();
    }
    else
    {
      if(src_host.size() == 0)
      {
        operator_host.initialize_dof_vector(src_host);
        operator_host.initialize_dof_vector(dst_host);
        this->initialize_dof_vector(dst_additional);
      }

      partitioner.copy_to_host(src_host, src);
      dst_host = 0.0;
      operator_host.apply_additional_operator_add(dst_host, src_host);
      partitioner.copy_to_device(dst_additional, dst_host);
      dst += dst_additional;
    }
  }

  void
  update() final
  {
    laplace_operator_device->set_update_needed(true);
    laplace_operator_device->update_if_needed();
  }

  void
  update_coefficients() final
  {
    laplace_operator_device->set_update_needed(false);
    laplace_operator_device->update_if_needed();
  }

  void
  calculate_inverse_diagonal() final
  {
    laplace_operator_device->calculate_inverse_diagonal();
    this->inverse_diagonal = laplace_operator_device->get_inverse_diagonal();
  }

private:
  std::shared_ptr<Portable::OperatorBase<Number>> const laplace_operator_device;

  OperatorHost const & operator_host;

  mutable VectorHost<Number> src_host, dst_host;
  mutable VectorType         dst_additional;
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
create_laplace_operator_device_without_additional_operator(
  LaplaceOperator<dim, Number, n_components> const & laplace_operator)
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

template<int dim, int n_components, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_laplace_operator_device(LaplaceOperator<dim, Number, n_components> const & laplace_operator)
{
  auto const operator_device =
    create_laplace_operator_device_without_additional_operator<dim, n_components, Number>(
      laplace_operator);

  if(laplace_operator.may_have_additional_operator())
    return std::make_shared<
      DeviceImplementation::LaplaceOperatorWithAdditionalOperator<dim, n_components, Number>>(
      operator_device, laplace_operator);

  return operator_device;
}

} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_DEVICE_TEMPLATES_H_ */
