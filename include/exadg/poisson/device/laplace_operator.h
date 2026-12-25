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

// ExaDG
#include <exadg/matrix_free/portable/cell_operator.h>
#include <exadg/matrix_free/portable/diagonal.h>

namespace ExaDG
{
namespace Poisson
{
namespace DeviceImplementation
{
using ExaDG::Portable::copy_on_device;
using ExaDG::Portable::copy_to_device;
using ExaDG::Portable::copy_to_host;
using ExaDG::Portable::VectorDevice;
using ExaDG::Portable::VectorHost;

/**
 * Operation in the quadrature points of the weak Laplace operator.
 */
struct LaplaceKernel
{
  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    dealii::EvaluationFlags::gradients;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate =
    dealii::EvaluationFlags::gradients;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    integrator.submit_gradient(integrator.get_gradient(q), q);
  }
};

/**
 * Weak Laplace operator with homogeneous boundary conditions for continuous elements.
 */
template<int dim, int degree, int n_components, typename Number>
class LaplaceOperator
  : public ExaDG::Portable::CellOperator<dim, degree, n_components, Number, LaplaceKernel>
{
public:
  typedef ExaDG::Portable::CellOperator<dim, degree, n_components, Number, LaplaceKernel> Base;
  typedef typename Base::VectorType VectorType;

  template<typename NumberHost>
  void
  initialize(dealii::MatrixFree<dim, NumberHost> const &       matrix_free,
             dealii::AffineConstraints<Number> const &         affine_constraints,
             unsigned int const                                dof_index,
             unsigned int const                                quad_index,
             std::shared_ptr<ExaDG::Portable::RankGroup const> group = nullptr)
  {
    Base::initialize(
      matrix_free, affine_constraints, dof_index, quad_index, LaplaceKernel(), true, group);
    Base::calculate_inverse_diagonal();
  }

protected:
  bool
  add_diagonal_of_cell_integrals(VectorType & diagonal) const final
  {
    auto const & data = this->get_matrix_free().get_cell_loop_data().colors[0];
    if(data.has_hanging_nodes)
      return false;

    ExaDG::Portable::add_diagonal_sum_factorization<dim, degree, n_components, false>(
      data, DiagonalCoefficients{data}, diagonal.get_values());
    return true;
  }

private:
  struct DiagonalCoefficients
  {
    DEAL_II_HOST_DEVICE void
    operator()(Number * const     values,
               unsigned int const cell,
               unsigned int const,
               unsigned int const a,
               unsigned int const b) const
    {
      bool const is_general =
        data.cell_type(cell) == dealii::internal::MatrixFreeFunctions::general;

      for(unsigned int q = 0; q < Base::n_q_points; ++q)
      {
        unsigned int const index = data.data_index_offsets(cell) + (is_general ? q : 0);

        Number sum = 0.0;
        for(unsigned int d = 0; d < dim; ++d)
          sum += data.inv_jacobian(index, a, d) * data.inv_jacobian(index, b, d);
        values[q] = sum * data.JxW(index) * (is_general ? Number(1.0) : data.q_weights(q));
      }
    }

    ExaDG::Portable::Batched::PrecomputedData<dim, Number> data;
  };
};

} // namespace DeviceImplementation
} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_H_ */
