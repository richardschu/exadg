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

#include <exadg/incompressible_navier_stokes/device/velocity_operators.templates.h>

namespace ExaDG
{
namespace IncNS
{
namespace DeviceImplementation
{
template std::shared_ptr<Portable::OperatorBase<double>>
create_momentum_operator_hypercube<3, double, true>(MomentumOperator<3, double> const &,
                                                    bool const);

template std::shared_ptr<Portable::OperatorBase<double>>
create_momentum_operator_general<3, double, double, true>(
  MomentumOperator<3, double> const &,
  std::vector<dealii::types::global_dof_index> const *);

template std::shared_ptr<Portable::OperatorBase<float>>
create_momentum_operator_general<3, float, double, true>(
  MomentumOperator<3, double> const &,
  std::vector<dealii::types::global_dof_index> const *);

} // namespace DeviceImplementation
} // namespace IncNS
} // namespace ExaDG
