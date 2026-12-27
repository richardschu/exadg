/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_NUMBER_TYPES_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_NUMBER_TYPES_H_

// C/C++
#include <type_traits>

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/enum_types.h>

namespace ExaDG
{
/*
 * This file is the central place to choose the precision of preconditioners and solvers for
 * simulations in double precision. The tolerances of the solvers are always checked in double
 * precision, i.e., the accuracy of the solution does not depend on these settings. Change them and
 * recompile to compare to double precision.
 */

/*
 * Number type of the multigrid preconditioners: `float` (default) or `double`.
 */
typedef float PreconditionerNumber;

/*
 * Default of SolverData::mixed_precision for all Krylov solvers:
 *
 *  - MixedPrecision::Automatic (default): single precision where it is faster
 *  - MixedPrecision::None: double precision
 *
 * Applications can overwrite the setting of each solver.
 */
MixedPrecision constexpr default_mixed_precision = MixedPrecision::Automatic;

static_assert(std::is_same_v<PreconditionerNumber, float> or
                std::is_same_v<PreconditionerNumber, double>,
              "The number type of the preconditioners has to be float or double.");
static_assert(default_mixed_precision == MixedPrecision::Automatic or
                default_mixed_precision == MixedPrecision::None,
              "The other options are not available for all solvers.");

/*
 * Preconditioners never use a higher precision than the solver.
 */
template<typename Number>
using MultigridNumberType =
  std::conditional_t<std::is_same_v<Number, double>, PreconditionerNumber, Number>;

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_NUMBER_TYPES_H_ */
