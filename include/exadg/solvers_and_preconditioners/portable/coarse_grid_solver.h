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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_COARSE_GRID_SOLVER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_COARSE_GRID_SOLVER_H_

// deal.II
#include <deal.II/multigrid/mg_base.h>

// ExaDG
#include <exadg/matrix_free/portable/vector.h>

namespace ExaDG
{
namespace Portable
{
/**
 * Coarse grid solver that may also be implemented for vectors on the device (GPU). Otherwise, the
 * multigrid algorithm on the device copies the vectors and calls `operator()`.
 */
template<typename Number>
class CoarseGridSolverInterface : public dealii::MGCoarseGridBase<VectorHost<Number>>
{
public:
  virtual bool
  is_implemented_on_device() const
  {
    return false;
  }

  virtual void
  solve_device(VectorDevice<Number> &, VectorDevice<Number> const &) const
  {
    AssertThrow(false,
                dealii::ExcMessage("This coarse grid solver is not implemented on the device."));
  }
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_COARSE_GRID_SOLVER_H_ */
