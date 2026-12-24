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
template<int dim, int degree, typename Number>
class LaplaceOperator : public ExaDG::Portable::CellOperator<dim, degree, 1, Number, LaplaceKernel>
{
public:
  typedef ExaDG::Portable::CellOperator<dim, degree, 1, Number, LaplaceKernel> Base;
  typedef typename Base::VectorType                                            VectorType;

  void
  initialize(dealii::Mapping<dim> const &              mapping,
             dealii::DoFHandler<dim> const &           dof_handler,
             dealii::AffineConstraints<Number> const & affine_constraints)
  {
    Base::initialize(mapping, dof_handler, affine_constraints, dealii::QGauss<1>(degree + 1));
    Base::calculate_inverse_diagonal();
  }

  // The operator is symmetric.
  void
  Tvmult(VectorType & dst, VectorType const & src) const
  {
    Base::vmult(dst, src);
  }
};

} // namespace DeviceImplementation
} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_H_ */
