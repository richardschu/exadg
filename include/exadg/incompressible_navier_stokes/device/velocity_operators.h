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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_VELOCITY_OPERATORS_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_VELOCITY_OPERATORS_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/projection_operator.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>

namespace ExaDG
{
namespace IncNS
{
/**
 * Creates operators on the device (GPU) that are equivalent to the homogeneous operators on the CPU
 * for discontinuous and H(div) elements. All operators are matrix-free. The operator on the CPU has
 * to exist as long as the operator on the device is used.
 *   - discontinuous elements on hypercubes: sum factorization, up to degree
 * Parameters::max_degree_device,
 *   - all other types of cells, mixed meshes, and H(div) elements:
 * Portable::GeneralMatrixFree, up to degree Parameters::max_degree_device_general.
 *
 * With `mixed_precision`, the operators are also provided in single precision, see
 * Portable::KrylovSolver.
 *
 * `identity_rows` are only implemented for H(div) elements.
 *
 * The momentum operator is also implemented for the continuous elements on the levels of multigrid.
 *
 * Not implemented for the momentum operator: grad-div term and penalty terms.
 */
template<int dim, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_momentum_operator_device(
  MomentumOperator<dim, Number> const &                momentum_operator,
  bool const                                           mixed_precision,
  std::vector<dealii::types::global_dof_index> const * identity_rows = nullptr);

template<int dim, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_projection_operator_device(ProjectionOperator<dim, Number> const & projection_operator,
                                  bool const                              mixed_precision);

/**
 * Returns whether the operator created by create_momentum_operator_device() computes a variable
 * viscosity from the velocity (see MomentumOperator::set_velocity_copy()) on the device. Otherwise,
 * the viscosity has to be updated on the CPU by MomentumOperator::update_viscosity().
 */
template<int dim, typename Number>
bool
viscosity_is_computed_on_device(MomentumOperator<dim, Number> const & momentum_operator);

/**
 * Creates an inverse mass preconditioner for the velocity on the device. `update()` has to be
 * called if the mesh has been moved.
 */
template<int dim, typename Number>
std::shared_ptr<PreconditionerBase<Number>>
create_inverse_mass_preconditioner_device(dealii::MatrixFree<dim, Number> const & matrix_free,
                                          unsigned int const                      dof_index,
                                          unsigned int const                      quad_index,
                                          bool const                              mixed_precision);

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_VELOCITY_OPERATORS_H_ */
