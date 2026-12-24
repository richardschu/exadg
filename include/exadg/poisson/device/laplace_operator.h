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

#ifndef EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_H_
#define EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_H_

// deal.II
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/portable_fe_evaluation.h>
#include <deal.II/matrix_free/portable_matrix_free.h>
#include <deal.II/matrix_free/tools.h>

// C/C++
#include <type_traits>

namespace ExaDG
{
namespace Poisson
{
namespace DeviceImplementation
{
template<typename Number>
using VectorHost = dealii::LinearAlgebra::distributed::Vector<Number, dealii::MemorySpace::Host>;

template<typename Number>
using VectorDevice =
  dealii::LinearAlgebra::distributed::Vector<Number, dealii::MemorySpace::Default>;

/**
 * Copies the locally owned entries, which are numbered identically on the CPU and on the device.
 */
template<typename Number>
void
copy_to_device(VectorDevice<Number> & dst, VectorHost<Number> const & src)
{
  AssertDimension(dst.locally_owned_size(), src.locally_owned_size());

  using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
  Kokkos::deep_copy(Kokkos::View<Number *, dealii::MemorySpace::Default::kokkos_space, Unmanaged>(
                      dst.get_values(), dst.locally_owned_size()),
                    Kokkos::View<Number const *, Kokkos::HostSpace, Unmanaged>(
                      src.get_values(), src.locally_owned_size()));
}

template<typename Number>
void
copy_to_host(VectorHost<Number> & dst, VectorDevice<Number> const & src)
{
  AssertDimension(dst.locally_owned_size(), src.locally_owned_size());

  using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
  Kokkos::deep_copy(
    Kokkos::View<Number *, Kokkos::HostSpace, Unmanaged>(dst.get_values(),
                                                         dst.locally_owned_size()),
    Kokkos::View<Number const *, dealii::MemorySpace::Default::kokkos_space, Unmanaged>(
      src.get_values(), src.locally_owned_size()));
}

/**
 * Copies between vectors of different precision on the device.
 */
template<typename NumberDst, typename NumberSrc>
void
copy_on_device(VectorDevice<NumberDst> & dst, VectorDevice<NumberSrc> const & src)
{
  AssertDimension(dst.locally_owned_size(), src.locally_owned_size());

  NumberDst *       dst_ptr = dst.get_values();
  NumberSrc const * src_ptr = src.get_values();

  Kokkos::parallel_for(
    "ExaDG::Poisson::copy_on_device",
    Kokkos::RangePolicy<dealii::MemorySpace::Default::kokkos_space::execution_space>(
      0, dst.locally_owned_size()),
    KOKKOS_LAMBDA(int const i) { dst_ptr[i] = static_cast<NumberDst>(src_ptr[i]); });
}

/**
 * Operation in the quadrature points of the weak Laplace operator.
 */
template<int dim, int degree, typename Number>
struct LaplaceQuadratureOperation
{
  DEAL_II_HOST_DEVICE void
  operator()(dealii::Portable::FEEvaluation<dim, degree, degree + 1, 1, Number> * integrator,
             int const                                                            q) const
  {
    integrator->submit_gradient(integrator->get_gradient(q), q);
  }
};

/**
 * Cell integrals of the weak Laplace operator.
 */
template<int dim, int degree, typename Number>
struct LaplaceCellOperation
{
  static constexpr unsigned int n_q_points = dealii::Utilities::pow(degree + 1, dim);

  DEAL_II_HOST_DEVICE void
  operator()(typename dealii::Portable::MatrixFree<dim, Number>::Data const * data,
             dealii::Portable::DeviceVector<Number> const &                   src,
             dealii::Portable::DeviceVector<Number> &                         dst) const
  {
    dealii::Portable::FEEvaluation<dim, degree, degree + 1, 1, Number> integrator(data);

    integrator.read_dof_values(src);
    integrator.evaluate(dealii::EvaluationFlags::gradients);

    LaplaceQuadratureOperation<dim, degree, Number> const quadrature_operation;
    data->for_each_quad_point([&](int const & q) { quadrature_operation(&integrator, q); });

    integrator.integrate(dealii::EvaluationFlags::gradients);
    integrator.distribute_local_to_global(dst);
  }
};

/**
 * Matrix-free Laplace operator with homogeneous boundary conditions for continuous elements on
 * hypercubes, evaluated on the device. Constrained degrees of freedom are treated as in
 * OperatorBase::vmult(), i.e. the diagonal entry is one.
 */
template<int dim, int degree, typename Number>
class LaplaceOperator : public dealii::EnableObserverPointer
{
public:
  typedef Number                             value_type;
  typedef VectorDevice<Number>               VectorType;
  typedef dealii::DiagonalMatrix<VectorType> DiagonalType;

  void
  initialize(dealii::Mapping<dim> const &              mapping,
             dealii::DoFHandler<dim> const &           dof_handler,
             dealii::AffineConstraints<Number> const & affine_constraints)
  {
    typename dealii::Portable::MatrixFree<dim, Number>::AdditionalData additional_data;
    additional_data.mapping_update_flags = dealii::update_gradients | dealii::update_JxW_values;

    // The team size chosen automatically by Kokkos is several times slower on NVIDIA GPUs.
    if(not(std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>))
      additional_data.team_size = std::is_same_v<Number, float> ? 16 : 32;

    matrix_free.reinit(
      mapping, dof_handler, affine_constraints, dealii::QGauss<1>(degree + 1), additional_data);

    n_dofs = dof_handler.n_dofs();

    initialize_inverse_diagonal();
  }

  void
  initialize_dof_vector(VectorType & vector) const
  {
    matrix_free.initialize_dof_vector(vector);
  }

  void
  vmult(VectorType & dst, VectorType const & src) const
  {
    dst = Number(0.0);
    LaplaceCellOperation<dim, degree, Number> const cell_operation;
    matrix_free.cell_loop(cell_operation, src, dst);
    matrix_free.copy_constrained_values(src, dst);
  }

  // The operator is symmetric.
  void
  Tvmult(VectorType & dst, VectorType const & src) const
  {
    vmult(dst, src);
  }

  dealii::types::global_dof_index
  m() const
  {
    return n_dofs;
  }

  dealii::types::global_dof_index
  n() const
  {
    return n_dofs;
  }

  // Required by the interfaces of deal.II only.
  Number
  el(unsigned int const, unsigned int const) const
  {
    AssertThrow(false, dealii::ExcMessage("Matrix-free does not allow for entry access."));
    return Number();
  }

  std::shared_ptr<DiagonalType>
  get_inverse_diagonal() const
  {
    return inverse_diagonal;
  }

private:
  void
  initialize_inverse_diagonal()
  {
    inverse_diagonal      = std::make_shared<DiagonalType>();
    VectorType & diagonal = inverse_diagonal->get_vector();
    initialize_dof_vector(diagonal);

    LaplaceQuadratureOperation<dim, degree, Number> const quadrature_operation;
    dealii::MatrixFreeTools::compute_diagonal<dim, degree, degree + 1, 1, Number>(
      matrix_free,
      diagonal,
      quadrature_operation,
      dealii::EvaluationFlags::gradients,
      dealii::EvaluationFlags::gradients);

    invert(diagonal);
  }

  static void
  invert(VectorType & vector)
  {
    Number * values = vector.get_values();
    Kokkos::parallel_for(
      "ExaDG::Poisson::LaplaceOperator::invert",
      Kokkos::RangePolicy<dealii::MemorySpace::Default::kokkos_space::execution_space>(
        0, vector.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { values[i] = Number(1.0) / values[i]; });
  }

  dealii::Portable::MatrixFree<dim, Number> matrix_free;

  dealii::types::global_dof_index n_dofs = 0;

  std::shared_ptr<DiagonalType> inverse_diagonal;
};

} // namespace DeviceImplementation
} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_H_ */
