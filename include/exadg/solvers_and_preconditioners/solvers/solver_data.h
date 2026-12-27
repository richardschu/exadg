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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SOLVER_DATA_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SOLVER_DATA_H_

// C/C++
#include <algorithm>
#include <string>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/lac/solver_control.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/number_types.h>
#include <exadg/solvers_and_preconditioners/solvers/enum_types.h>
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
enum class LinearSolver
{
  Undefined,
  CG,
  GMRES,
  FGMRES,
  BiCGStab,
  MinRes,
  Richardson
};

// Function to convert the `Linearsolver` enum to the `std::string` identifying the solver type in
// `dealii::SolverSelector`.
inline std::string
linear_solver_to_string(LinearSolver const linear_solver)
{
  std::string solver_name = "conversion from `LinearSolver` to `std::string` failed";

  if(linear_solver == LinearSolver::Undefined)
  {
    AssertThrow(false,
                dealii::ExcMessage(
                  "Linear solver type `LinearSolver::Undefined` cannot not be parsed to "
                  "`std::string`. Select an admissible `LinearSolver`."));
  }
  else if(linear_solver == LinearSolver::CG)
  {
    solver_name = "cg";
  }
  else if(linear_solver == LinearSolver::GMRES)
  {
    solver_name = "gmres";
  }
  else if(linear_solver == LinearSolver::FGMRES)
  {
    solver_name = "fgmres";
  }
  else if(linear_solver == LinearSolver::BiCGStab)
  {
    solver_name = "bicgstab";
  }
  else if(linear_solver == LinearSolver::MinRes)
  {
    solver_name = "minres";
  }
  else if(linear_solver == LinearSolver::Richardson)
  {
    solver_name = "richardson";
  }
  else
  {
    AssertThrow(
      false, dealii::ExcMessage("This linear solver type cannot not be parsed to `std::string`."));
  }

  return solver_name;
}

/*
 * Rebuilds of the preconditioner of a Krylov solver triggered by the history
 * of its solves, in addition to the rebuilds requested by the caller, e.g.,
 * every N time steps. The reference of a rebuild is the first solve with a
 * nonzero number of iterations after it, which yields the number of
 * iterations and the time per iteration of a fresh preconditioner. If active,
 * a solve that does not converge with a preconditioner not rebuilt directly
 * before it is repeated once after a rebuild.
 */
struct PreconditionerUpdateData
{
  bool
  is_active() const
  {
    return iteration_growth_factor > 0.0 or cost_factor > 0.0;
  }

  // Rebuild if the number of iterations of a solve exceeds this factor times
  // the reference number of iterations, and the reference by at least two;
  // 0 disables.
  double iteration_growth_factor = 0.0;

  // Rebuild if the time of the iterations in excess of the reference number
  // of iterations, accumulated over the solves since the last rebuild,
  // exceeds this factor times the time of the last rebuild; 0 disables.
  double cost_factor = 0.0;

  // print every rebuild and its trigger with this label (diagnostics, not
  // printed by print())
  bool        print = false;
  std::string label;
};

struct SolverData
{
  SolverData()
    : max_iter(1e3),
      abs_tol(1e-20),
      rel_tol(1e-6),
      linear_solver(LinearSolver::Undefined),
      max_krylov_size(30)
  {
  }

  SolverData(unsigned int const max_iter_in,
             double const       abs_tol_in,
             double const       rel_tol_in,
             LinearSolver const linear_solver_in   = LinearSolver::Undefined,
             unsigned int const max_krylov_size_in = 30)
    : max_iter(max_iter_in),
      abs_tol(abs_tol_in),
      rel_tol(rel_tol_in),
      linear_solver(linear_solver_in),
      max_krylov_size(max_krylov_size_in)
  {
  }

  void
  print(dealii::ConditionalOStream const & pcout) const;

  unsigned int max_iter;
  double       abs_tol;
  double       rel_tol;

  // solver type to be used
  LinearSolver linear_solver;

  // see enum declaration
  RelTolReference rel_tol_reference = RelTolReference::InitialResidual;

  // only relevant for GMRES type solvers
  unsigned int max_krylov_size;

  // see enum declaration
  MixedPrecision mixed_precision = default_mixed_precision;

  // print the residual every n iterations, 0 = never (diagnostics, not
  // printed by print())
  unsigned int print_every_n_iterations = 0;

  // rebuilds of the preconditioner triggered by the solves
  PreconditionerUpdateData preconditioner_update;
};

/*
 * Creates the control of an iterative solver for the system with right-hand side `rhs`.
 */
template<typename VectorType>
dealii::ReductionControl
create_solver_control(unsigned int const    max_iter,
                      double const          abs_tol,
                      double const          rel_tol,
                      RelTolReference const rel_tol_reference,
                      VectorType const &    rhs)
{
  if(rel_tol_reference == RelTolReference::RightHandSide)
  {
    // `dealii::ReductionControl` stops once
    // |r_k| <= reduce * |r_0| or |r_k| <= tol.
    // The reduction 0.0 disables the relative criterion.
    double constexpr rel_tol_impossible = 0.0;
    return dealii::ReductionControl(max_iter,
                                    std::max(abs_tol, rel_tol * rhs.l2_norm()),
                                    rel_tol_impossible);
  }
  else
  {
    return dealii::ReductionControl(max_iter, abs_tol, rel_tol);
  }
}

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SOLVER_DATA_H_ */
