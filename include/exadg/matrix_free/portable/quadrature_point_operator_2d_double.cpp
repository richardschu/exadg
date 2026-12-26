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

#include <exadg/matrix_free/portable/quadrature_point_operator.templates.h>

namespace ExaDG
{
namespace Portable
{
template std::shared_ptr<OperatorBase<double>>
create_quadrature_point_operator(ExaDG::OperatorBase<2, double, 1> const &,
                                 std::shared_ptr<QuadraturePointMapEvaluator<2, double>>);

template std::shared_ptr<OperatorBase<double>>
create_quadrature_point_operator(ExaDG::OperatorBase<2, double, 2> const &,
                                 std::shared_ptr<QuadraturePointMapEvaluator<2, double>>);

} // namespace Portable
} // namespace ExaDG
