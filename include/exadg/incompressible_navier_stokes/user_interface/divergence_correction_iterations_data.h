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
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_DIVERGENCE_CORRECTION_ITERATIONS_DATA_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_DIVERGENCE_CORRECTION_ITERATIONS_DATA_H_

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/parameter_handler.h>

// ExaDG
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Iterations of the dual splitting and the consistent splitting scheme within a time step, see
 * DivergenceCorrectionIterations.
 *
 * An iteration repeats the sub-steps. The iterations stop if at least `min_iter` iterations have
 * been done and the residual is below `abs_tol`, or below `rel_tol` times the residual of the first
 * pass in this time step. The residual is an estimate of the L2 norm of the change of the pressure
 * gradient (per density, i.e. an acceleration) in the next iteration. An exception is thrown if the
 * tolerances are not reached within `max_iter` iterations. `max_iter = 0` switches the iterations
 * off.
 *
 * Relative tolerances above 0.1 can be unstable for consistent splitting and large time steps. In
 * coupled problems, the tolerance of the coupling limits the residual that can be reached.
 *
 * A fixed number of iterations is obtained with `min_iter = max_iter` and a large `rel_tol`.
 */
struct DivergenceCorrectionIterationsData
{
  unsigned int min_iter = 0;
  unsigned int max_iter = 0;
  double       abs_tol  = 1.e-12;
  double       rel_tol  = 1.e-1;

  bool
  is_active() const
  {
    return max_iter > 0;
  }

  void
  check() const
  {
    AssertThrow(min_iter <= max_iter,
                dealii::ExcMessage("Iterations of the divergence correction: the minimum number of "
                                   "iterations is larger than the maximum number."));
    AssertThrow(abs_tol >= 0.0 and rel_tol >= 0.0,
                dealii::ExcMessage("Iterations of the divergence correction: the tolerances must "
                                   "not be negative."));
  }

  void
  print(dealii::ConditionalOStream const & pcout) const
  {
    if(is_active())
    {
      print_parameter(pcout, "Divergence correction, min. iterations", min_iter);
      print_parameter(pcout, "Divergence correction, max. iterations", max_iter);
      print_parameter(pcout, "Divergence correction, abs. tolerance", abs_tol);
      print_parameter(pcout, "Divergence correction, rel. tolerance", rel_tol);
    }
  }

  // Adds the parameters to the current subsection.
  void
  add_parameters(dealii::ParameterHandler & prm)
  {
    prm.add_parameter("DivergenceCorrectionMinIter",
                      min_iter,
                      "Minimum number of iterations of the splitting scheme in a time step.");
    prm.add_parameter("DivergenceCorrectionMaxIter",
                      max_iter,
                      "Maximum number of iterations of the splitting scheme in a time step, 0: "
                      "no iterations.");
    prm.add_parameter("DivergenceCorrectionAbsTol",
                      abs_tol,
                      "Absolute tolerance of the iterations of the splitting scheme.",
                      dealii::Patterns::Double(0.0));
    prm.add_parameter("DivergenceCorrectionRelTol",
                      rel_tol,
                      "Relative tolerance of the iterations of the splitting scheme.",
                      dealii::Patterns::Double(0.0));
  }
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_DIVERGENCE_CORRECTION_ITERATIONS_DATA_H_ \
        */
