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

#ifndef EXADG_MATRIX_FREE_PORTABLE_CELL_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_CELL_OPERATOR_H_

// deal.II
#include <deal.II/base/quadrature.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/matrix_free/portable_fe_evaluation.h>
#include <deal.II/matrix_free/portable_matrix_free.h>
#include <deal.II/matrix_free/tools.h>

// portable multigrid
#include <portable_multigrid/matrix_free_dealii/portable_batched_cell_loop.h>
#include <portable_multigrid/matrix_free_dealii/portable_batched_fe_evaluation.h>

// ExaDG
#include <exadg/matrix_free/portable/vector.h>

// C/C++
#include <type_traits>

namespace ExaDG
{
namespace Portable
{
namespace Batched = Copy::Portable::internal::batched;

/**
 * Cell and quadrature point in this cell that belong to the index q passed to a kernel, e.g. to
 * access coefficients. The index q itself runs over the points of several cells in vmult(), but
 * over the points of one cell in the computation of the diagonal.
 */
struct QuadraturePoint
{
  unsigned int cell;
  unsigned int q;
};

template<typename Integrator>
DEAL_II_HOST_DEVICE QuadraturePoint
get_quadrature_point(Integrator & integrator, int const q)
{
  if constexpr(requires { integrator.get_current_cell_index(q); })
    return {static_cast<unsigned int>(integrator.get_current_cell_index(q)),
            q % static_cast<unsigned int>(Integrator::n_q_points_per_cell)};
  else
    return {static_cast<unsigned int>(integrator.get_current_cell_index()),
            static_cast<unsigned int>(q)};
}

/**
 * Matrix-free operator with cell integrals for tensor-product elements on hypercubes, evaluated on
 * the device (GPU, or CPU if deal.II is not compiled for a GPU). The differential operator is
 * defined by the Kernel only, which needs to provide
 *
 *   // data computed by the integrator before / tested by the integrator after the kernel
 *   static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate  = ...;
 *   static constexpr dealii::EvaluationFlags::EvaluationFlags integrate = ...;
 *
 *   // operation in quadrature point q
 *   template<typename Integrator>
 *   DEAL_II_HOST_DEVICE void
 *   operator()(Integrator & integrator, int const q) const;
 *
 * The integrator has the interface of dealii::Portable::FEEvaluation. A kernel is copied to the
 * device and may own data there (Kokkos::View), see get_quadrature_point().
 *
 * Constraints (homogeneous Dirichlet boundary conditions, hanging nodes) are treated as in
 * OperatorBase::vmult(), i.e. the diagonal entries of constrained degrees of freedom are one.
 */
template<int dim,
         int degree,
         int n_components,
         typename Number,
         typename Kernel,
         int n_q_points_1d = degree + 1>
class CellOperator : public dealii::EnableObserverPointer
{
public:
  typedef Number                             value_type;
  typedef VectorDevice<Number>               VectorType;
  typedef dealii::DiagonalMatrix<VectorType> DiagonalType;

  static constexpr unsigned int n_q_points = dealii::Utilities::pow(n_q_points_1d, dim);

  void
  initialize(dealii::Mapping<dim> const &              mapping,
             dealii::DoFHandler<dim> const &           dof_handler,
             dealii::AffineConstraints<Number> const & affine_constraints,
             dealii::Quadrature<1> const &             quadrature,
             Kernel const &                            kernel_in = Kernel())
  {
    AssertThrow(quadrature.size() == n_q_points_1d,
                dealii::ExcMessage("Number of quadrature points does not match."));
    AssertThrow(dof_handler.get_fe().degree == degree and
                  dof_handler.get_fe().n_components() == n_components,
                dealii::ExcMessage("Finite element does not match."));

    kernel = kernel_in;

    typename dealii::Portable::MatrixFree<dim, Number>::AdditionalData additional_data;
    additional_data.mapping_update_flags = dealii::update_JxW_values;
    if((Kernel::evaluate | Kernel::integrate) & dealii::EvaluationFlags::values)
      additional_data.mapping_update_flags |= dealii::update_values;
    if((Kernel::evaluate | Kernel::integrate) & dealii::EvaluationFlags::gradients)
      additional_data.mapping_update_flags |= dealii::update_gradients;

    // The team size chosen automatically by Kokkos is several times slower on NVIDIA GPUs. Only
    // relevant for the diagonal.
    if(not(std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>))
      additional_data.team_size = std::is_same_v<Number, float> ? 16 : 32;

    matrix_free.reinit(mapping, dof_handler, affine_constraints, quadrature, additional_data);

    cell_loop_data = Batched::make_cell_loop_data(matrix_free);

    n_dofs = dof_handler.n_dofs();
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

    // kernels with one component have little work per thread and need larger teams
    unsigned int const n_threads_per_cell = dealii::Utilities::pow(n_q_points_1d, dim - 1);
    unsigned int const batch_size =
      Batched::default_batch_size(n_threads_per_cell, n_components == 1 ? 64 : 1);

    Batched::cell_loop(cell_loop_data, CellOperation{kernel}, src, dst, batch_size);

    matrix_free.copy_constrained_values(src, dst);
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

  void
  calculate_inverse_diagonal()
  {
    inverse_diagonal      = std::make_shared<DiagonalType>();
    VectorType & diagonal = inverse_diagonal->get_vector();
    initialize_dof_vector(diagonal);

    dealii::MatrixFreeTools::compute_diagonal<dim, degree, n_q_points_1d, n_components, Number>(
      matrix_free, diagonal, DiagonalOperation{kernel}, Kernel::evaluate, Kernel::integrate);

    invert(diagonal);
  }

  std::shared_ptr<DiagonalType>
  get_inverse_diagonal() const
  {
    AssertThrow(inverse_diagonal != nullptr,
                dealii::ExcMessage("The inverse diagonal has not been calculated."));
    return inverse_diagonal;
  }

private:
  struct CellOperation
  {
    static constexpr unsigned int n_q_points = CellOperator::n_q_points;

    typedef Batched::FEEvaluation<dim, degree, n_q_points_1d, n_components, Number> Integrator;

    DEAL_II_HOST_DEVICE void
    operator()(Batched::BatchedData<dim, Number> const *      data,
               dealii::Portable::DeviceVector<Number> const & src,
               dealii::Portable::DeviceVector<Number> &       dst) const
    {
      Integrator integrator(data);

      integrator.read_dof_values(src);
      integrator.evaluate(Kernel::evaluate);
      data->for_each_quad_point([&](int const & q) { kernel(integrator, q); });
      integrator.integrate(Kernel::integrate);
      integrator.distribute_local_to_global(dst);
    }

    Kernel kernel;
  };

  struct DiagonalOperation
  {
    typedef dealii::Portable::FEEvaluation<dim, degree, n_q_points_1d, n_components, Number>
      Integrator;

    DEAL_II_HOST_DEVICE void
    operator()(Integrator * integrator, int const q) const
    {
      kernel(*integrator, q);
    }

    Kernel kernel;
  };

  static void
  invert(VectorType & vector)
  {
    Number * values = vector.get_values();
    Kokkos::parallel_for(
      "ExaDG::Portable::CellOperator::invert",
      Kokkos::RangePolicy<dealii::MemorySpace::Default::kokkos_space::execution_space>(
        0, vector.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { values[i] = Number(1.0) / values[i]; });
  }

  dealii::Portable::MatrixFree<dim, Number> matrix_free;
  Batched::CellLoopData<dim, Number>        cell_loop_data;

  Kernel kernel;

  dealii::types::global_dof_index n_dofs = 0;

  std::shared_ptr<DiagonalType> inverse_diagonal;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_CELL_OPERATOR_H_ */
