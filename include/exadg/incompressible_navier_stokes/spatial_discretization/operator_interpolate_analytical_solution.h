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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATOR_INTERPOLATE_ANALYTICAL_SOLUTION_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATOR_INTERPOLATE_ANALYTICAL_SOLUTION_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/spatial_operator_base.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Operator for `TemporalDiscretization::InterpolateAnalyticalSolution`. The solution is
 * interpolated and derived quantities are computed with the functions of the base class, such that
 * no solvers and preconditioners are set up.
 */
template<int dim, typename Number = double>
class OperatorInterpolateAnalyticalSolution : public SpatialOperatorBase<dim, Number>
{
public:
  using SpatialOperatorBase<dim, Number>::SpatialOperatorBase;

private:
  void
  setup_derived() final
  {
  }
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATOR_INTERPOLATE_ANALYTICAL_SOLUTION_H_ \
        */
