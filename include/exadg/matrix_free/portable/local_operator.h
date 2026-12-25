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

#ifndef EXADG_MATRIX_FREE_PORTABLE_LOCAL_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_LOCAL_OPERATOR_H_

// ExaDG
#include <exadg/matrix_free/portable/vector.h>

namespace ExaDG
{
namespace Portable
{
/**
 * Part of an operator on the device that is added to the cell integrals, e.g. face integrals. The
 * functions do not communicate, i.e. the ghost values of `src` need to be updated before, and `dst`
 * needs to be compressed afterwards.
 */
template<typename Number>
class LocalOperator
{
public:
  virtual ~LocalOperator() = default;

  virtual void
  vmult_add(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const = 0;

  virtual void
  add_diagonal(VectorDevice<Number> & diagonal) const
  {
    (void)diagonal;
    AssertThrow(false, dealii::ExcMessage("Not implemented on the device."));
  }
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_LOCAL_OPERATOR_H_ */
