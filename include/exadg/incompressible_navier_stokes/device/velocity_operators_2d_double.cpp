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
// see momentum_operator_convective_2d_double.cpp
extern template std::shared_ptr<Portable::OperatorBase<double>>
create_momentum_operator_hypercube<2, double, true>(MomentumOperator<2, double> const &,
                                                    bool const);

extern template std::shared_ptr<Portable::OperatorBase<double>>
create_momentum_operator_general<2, double, double, true>(
  MomentumOperator<2, double> const &,
  std::vector<dealii::types::global_dof_index> const *);

extern template std::shared_ptr<Portable::OperatorBase<float>>
create_momentum_operator_general<2, float, double, true>(
  MomentumOperator<2, double> const &,
  std::vector<dealii::types::global_dof_index> const *);
} // namespace DeviceImplementation

template std::shared_ptr<Portable::OperatorBase<double>>
create_momentum_operator_device(MomentumOperator<2, double> const &,
                                bool const,
                                std::vector<dealii::types::global_dof_index> const *);

template std::shared_ptr<Portable::OperatorBase<double>>
create_projection_operator_device(ProjectionOperator<2, double> const &, bool const);

template bool
viscosity_is_computed_on_device(MomentumOperator<2, double> const &);

template std::shared_ptr<PreconditionerBase<double>>
create_inverse_mass_preconditioner_device(dealii::MatrixFree<2, double> const &,
                                          unsigned int const,
                                          unsigned int const,
                                          bool const);

} // namespace IncNS
} // namespace ExaDG
