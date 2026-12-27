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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ITERATIVE_REFINEMENT_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ITERATIVE_REFINEMENT_H_

// C/C++
#include <algorithm>
#include <cmath>

// deal.II
#include <deal.II/lac/solver_control.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/iterative_solvers_dealii_wrapper.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
namespace Krylov
{
/**
 * Iterative refinement with mixed precision: A Krylov solver computes corrections in single
 * precision, while the residual, the solution, and the check of the tolerances use double
 * precision. Hence, the accuracy of the solution is the same as in double precision, but the number
 * of iterations may be slightly different. The iterations of all corrections are counted.
 *
 *   calculate_residual()      : computes the residual in double precision and returns its norm
 *   solve_single(control, norm): solves for the correction, where the residual is divided by `norm`
 *   add_correction(norm)      : adds the correction multiplied by `norm` to the solution
 *   solve_double(control)     : solves the system in double precision, used if the corrections do
 *                               not reduce the residual, e.g. for ill-conditioned operators
 */
template<typename CalculateResidual,
         typename SolveSingle,
         typename AddCorrection,
         typename SolveDouble>
void
solve_iterative_refinement(PrintingReductionControl & solver_control,
                           CalculateResidual const &  calculate_residual,
                           SolveSingle const &        solve_single,
                           AddCorrection const &      add_correction,
                           SolveDouble const &        solve_double)
{
  // accuracy that is certainly reached by one solve in single precision
  double constexpr min_reduction = 1.e-6;

  auto const create_control = [&](unsigned int const iterations, double const tolerance) {
    return PrintingReductionControl(
      dealii::ReductionControl(solver_control.max_steps() - iterations, tolerance, 0.0),
      0 /* print_every_n_iterations */,
      "");
  };

  double       norm       = calculate_residual();
  unsigned int iterations = 0;

  dealii::SolverControl::State state = solver_control.check(iterations, norm);
  double const tolerance = std::max(solver_control.tolerance(), solver_control.reduction() * norm);

  while(state == dealii::SolverControl::iterate)
  {
    // The norm of the right-hand side is one, i.e. the range of the numbers is not critical.
    PrintingReductionControl control_single =
      create_control(iterations, std::max(0.9 * tolerance / norm, min_reduction));
    try
    {
      solve_single(control_single, norm);
    }
    catch(dealii::SolverControl::NoConvergence const &)
    {
      // The residual is computed below.
    }
    iterations += control_single.last_step();

    double const norm_old = norm;
    if(std::isfinite(control_single.last_value()))
    {
      add_correction(norm);
      norm = calculate_residual();
    }
    state = solver_control.check(iterations, norm);

    if(state == dealii::SolverControl::iterate and not(norm < 0.1 * norm_old))
    {
      ProfilerScope const scope("Fallback to double precision");

      PrintingReductionControl control_double = create_control(iterations, tolerance);
      solve_double(control_double);
      state =
        solver_control.check(iterations + control_double.last_step(), control_double.last_value());
      break;
    }
  }

  AssertThrow(state == dealii::SolverControl::success,
              dealii::SolverControl::NoConvergence(solver_control.last_step(),
                                                   solver_control.last_value()));
}

} // namespace Krylov
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ITERATIVE_REFINEMENT_H_ */
