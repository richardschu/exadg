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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_AUGMENTED_MOMENTUM_OPERATOR_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_AUGMENTED_MOMENTUM_OPERATOR_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/augmented_momentum_operator.h>
#include <exadg/matrix_free/portable/operator_base.h>

// C/C++
#include <memory>

namespace ExaDG
{
namespace IncNS
{
/**
 * Creates the operator on the device that is equivalent to `augmented_operator`, which has to exist
 * as long as the returned object. The mesh must not move.
 */
template<int dim, typename Number>
std::shared_ptr<Portable::OperatorBase<Number>>
create_augmented_momentum_operator_device(
  AugmentedMomentumOperator<dim, Number> const & augmented_operator);

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_AUGMENTED_MOMENTUM_OPERATOR_H_ */
