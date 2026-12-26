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

#ifndef EXADG_MATRIX_FREE_PORTABLE_MASS_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_MASS_OPERATOR_H_

// ExaDG
#include <exadg/matrix_free/portable/general_operator.h>

namespace ExaDG
{
namespace Portable
{
struct MassKernel
{
  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    dealii::EvaluationFlags::values;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate =
    dealii::EvaluationFlags::values;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    integrator.submit_value(integrator.get_value(q), q);
  }
};

/**
 * Matrix-free mass operator with constant coefficient on the device for all types of cells and
 * elements, see GeneralOperator. This is used for elements whose mass matrix is not block-diagonal,
 * e.g. H(div) elements.
 */
template<int dim, int n_components, typename Number, typename OperatorHost>
std::shared_ptr<OperatorBase<Number>>
create_mass_operator(OperatorHost const &                                 mass_operator,
                     std::vector<dealii::types::global_dof_index> const * identity_rows = nullptr)
{
  if constexpr(n_components == dim)
    if(has_vector_valued_shape_functions(
         mass_operator.get_matrix_free().get_dof_handler(mass_operator.get_dof_index()).get_fe(0)))
      return std::make_shared<
        GeneralOperator<OperatorHost, dim, n_components, Number, MassKernel, true>>(mass_operator,
                                                                                    identity_rows);

  return std::make_shared<GeneralOperator<OperatorHost, dim, n_components, Number, MassKernel>>(
    mass_operator, identity_rows);
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_MASS_OPERATOR_H_ */
