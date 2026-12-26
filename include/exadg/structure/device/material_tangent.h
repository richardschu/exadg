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

#ifndef EXADG_STRUCTURE_DEVICE_MATERIAL_TANGENT_H_
#define EXADG_STRUCTURE_DEVICE_MATERIAL_TANGENT_H_

// ExaDG
#include <exadg/matrix_free/portable/quadrature_point_operator.h>
#include <exadg/structure/spatial_discretization/operators/nonlinear_operator.h>

namespace ExaDG
{
namespace Structure
{
/**
 * Returns an object that evaluates the linearized material laws of `operator_host` in the
 * quadrature points on the device, to be used by Portable::create_quadrature_point_operator(). The
 * CPU only evaluates the gradient of the displacement in each update on meshes that only consist of
 * hypercubes, and only copies the displacement on other meshes.
 *
 * Returns nullptr if this is not implemented, see Material::get_law_device(). The linearization is
 * then evaluated on the CPU. This function has to be called by all ranks.
 */
template<int dim, typename Number>
std::shared_ptr<Portable::QuadraturePointMapEvaluator<dim, Number>>
create_material_tangent_evaluator(NonLinearOperator<dim, Number> const & operator_host);

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_DEVICE_MATERIAL_TANGENT_H_ */
