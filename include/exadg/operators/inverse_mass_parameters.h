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

#ifndef EXADG_OPERATORS_INVERSE_MASS_PARAMETERS_H_
#define EXADG_OPERATORS_INVERSE_MASS_PARAMETERS_H_

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>
#include <exadg/utilities/device.h>

namespace ExaDG
{
enum class InverseMassType
{
  MatrixfreeOperator, // currently only available via deal.II for Hypercube elements with n_nodes_1d
                      // = n_q_points_1d
  ElementwiseKrylovSolver,
  BlockMatrices,
  GlobalKrylovSolver
};

// AdditiveSchwarz: additive Schwarz method with one patch per cell, e.g., for
// H(div)-conforming elements whose degrees of freedom couple the cells
enum class PreconditionerMass
{
  None,
  PointJacobi,
  BlockJacobi,
  AMG,
  AdditiveSchwarz
};

/**
 * Data struct for mass operator inversion covering L2-conforming or Hdiv-conforming discontinuous
 * Galerkin methods and continuous Galerkin methods. Depending on the underlying discretization,
 * various implementations exploiting the structure of the matrix related to the discretized mass
 * operator are available. Choices not approximating the inverse operator up to linear solver
 * tolerance are asserted.
 */
struct InverseMassParameters
{
  InverseMassParameters()
    : implementation_type(InverseMassType::MatrixfreeOperator),
      preconditioner(PreconditionerMass::PointJacobi),
      solver_data(SolverData(1e3, 0.0, 1e-12, LinearSolver::CG)),
      amg_data(AMGData()),
      device(Device::CPU)
  {
  }

  // The implementation type used to invert the mass operator.
  InverseMassType implementation_type;

  // This parameter is only relevant if the mass operator is inverted by an iterative solver with
  // matrix-free implementation, `InverseMassType::ElementwiseKrylovSolver` or
  // `InverseMassType::GlobalKrylovSolver`.
  PreconditionerMass preconditioner;

  // solver data for iterative solver in case of implementation type
  // `InverseMassType::ElementwiseKrylovSolver` or `InverseMassType::GlobalKrylovSolver`.
  // The default has no absolute tolerance: the solution scales with the
  // right-hand side, so any absolute tolerance sets a physical scale below
  // which the result loses accuracy (e.g., a projected viscosity on a
  // millimeter-sized geometry). Solves with zero right-hand side still stop
  // immediately. The tight relative tolerance makes the result an inverse up to
  // round-off: a looser tolerance adds an error in every application that does
  // not decrease under refinement in space or time. For single precision, the
  // relative tolerance is limited by the machine epsilon.
  SolverData solver_data;

  // Configuration of AMG settings for `PreconditionerMass::AMG`.
  AMGData amg_data;

  // Device of the solver for `InverseMassType::GlobalKrylovSolver`. The preconditioner is only
  // implemented on the GPU for `PreconditionerMass::PointJacobi`, and runs on the CPU otherwise.
  Device device;
};

} // namespace ExaDG

#endif /* EXADG_OPERATORS_INVERSE_MASS_PARAMETERS_H_ */
