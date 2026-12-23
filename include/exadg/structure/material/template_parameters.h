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

#ifndef EXADG_STRUCTURE_MATERIAL_TEMPLATE_PARAMETERS_H_
#define EXADG_STRUCTURE_MATERIAL_TEMPLATE_PARAMETERS_H_

// C/C++
#include <type_traits>

// deal.II
#include <deal.II/base/exceptions.h>

// ExaDG
#include <exadg/structure/user_interface/enum_types.h>

namespace ExaDG
{
namespace Structure
{
/*
 * Converts the run-time parameter `value` to a constant, see with_constants().
 */
template<typename Function>
inline auto
with_constant(Function const & function, bool const value)
{
  if(value)
    return function(std::true_type());
  else
    return function(std::false_type());
}

template<typename Function>
inline auto
with_constant(Function const & function, CacheLevel const value)
{
  switch(value)
  {
    case CacheLevel::None:
      break;
    case CacheLevel::Scalars:
      return function(std::integral_constant<CacheLevel, CacheLevel::Scalars>());
    case CacheLevel::ScalarsAndTensors:
      return function(std::integral_constant<CacheLevel, CacheLevel::ScalarsAndTensors>());
    default:
      AssertThrow(false, dealii::ExcMessage("This CacheLevel is not implemented."));
  }

  return function(std::integral_constant<CacheLevel, CacheLevel::None>());
}

/*
 * The global quasi-Newton variant is implemented in the NonLinearOperator, the
 * integration points are treated as without modification.
 */
template<typename Function>
inline auto
with_constant(Function const & function, InvalidJacobianTreatment const value)
{
  using Treatment = InvalidJacobianTreatment;

  switch(value)
  {
    case Treatment::None:
    case Treatment::GlobalQuasiNewton:
      break;
    case Treatment::LocalQuasiNewton:
      return function(std::integral_constant<Treatment, Treatment::LocalQuasiNewton>());
    case Treatment::ClampJacobian:
      return function(std::integral_constant<Treatment, Treatment::ClampJacobian>());
    case Treatment::IdentityShift:
      return function(std::integral_constant<Treatment, Treatment::IdentityShift>());
    default:
      AssertThrow(false, dealii::ExcMessage("This InvalidJacobianTreatment is not implemented."));
  }

  return function(std::integral_constant<Treatment, Treatment::None>());
}

/*
 * Calls `function` with the run-time parameters `value, values...` converted to
 * constants of type std::integral_constant, which can be used as template
 * arguments, e.g.,
 *
 *   with_constants(
 *     [&](auto stable, auto level) { evaluate<stable.value, level.value>(); },
 *     stable_formulation,
 *     cache_level);
 *
 * Note that `function` is compiled for all combinations of the parameters and
 * has to return the same type for all of them.
 */
template<typename Function, typename Value, typename... Values>
inline auto
with_constants(Function const & function, Value const value, Values const... values)
{
  return with_constant(
    [&](auto const constant) {
      if constexpr(sizeof...(values) == 0)
        return function(constant);
      else
        return with_constants(
          [&](auto const... constants) { return function(constant, constants...); }, values...);
    },
    value);
}

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_MATERIAL_TEMPLATE_PARAMETERS_H_ */
