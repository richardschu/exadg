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

#ifndef EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_DEVICE_H_
#define EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_DEVICE_H_

// ExaDG
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/poisson/spatial_discretization/laplace_operator.h>

namespace ExaDG
{
namespace Poisson
{
/**
 * Creates an operator on the device (GPU) that is equivalent to the homogeneous operator
 * `laplace_operator` on the CPU:
 *   - discontinuous elements on hypercubes (symmetric interior penalty method): kernels for the
 * cell and face integrals, up to degree Parameters::max_degree_device,
 *   - discontinuous elements on all other types of cells: sparse matrix, see
 * Portable::MatrixOperator,
 *   - continuous elements: Portable::create_quadrature_point_operator().
 *
 * `laplace_operator` has to exist as long as the operator on the device is used.
 */
template<int dim, int n_components, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_laplace_operator_device(LaplaceOperator<dim, Number, n_components> const & laplace_operator);

} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_DEVICE_LAPLACE_OPERATOR_DEVICE_H_ */
