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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ENUM_TYPES_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ENUM_TYPES_H_

#include <string>

namespace ExaDG
{
/*
 * Reference norm of the relative solver tolerance:
 * an iterative solver stops once the residual norm
 * |b - A x_k| drops below max(abs_tol, rel_tol * reference), where
 *
 *  - `InitialResidual`: reference = |b - A x_0|.
 *    A better initial guess x_0 tightens the target.
 *
 *  - `RightHandSide`: reference = |b|.
 *    A better initial guess saves iterations.
 *
 * Both are identical for a zero initial guess.
 */
enum class RelTolReference
{
  InitialResidual,
  RightHandSide
};

/*
 * Use of single precision in Krylov solvers for vectors in double precision. The tolerances are
 * checked with a residual in double precision in all cases, i.e., the accuracy of the solution does
 * not depend on this setting, but the number of iterations may be slightly different. The setting
 * has no effect if the vectors are in single precision. See number_types.h for the default.
 *
 *  - `Automatic`: `IterativeRefinement` for the solvers where it is implemented and faster, `None`
 *    otherwise.
 *
 *  - `None`: double precision.
 *
 *  - `KrylovBasis`: GMRES and FGMRES store the orthonormal basis in single precision, all
 *    operations are done in double precision. Available for all operators and preconditioners. This
 *    saves memory, but does not pay off in terms of the run time for a small number of iterations.
 *
 *  - `IterativeRefinement`: The Krylov solver computes corrections in single precision with an
 *    operator in single precision, see KrylovSolverMixedPrecision. This pays off if the time is
 *    spent in the operator and the vector operations, i.e., for many iterations with a cheap
 *    preconditioner. It is of little use for multigrid, which uses single precision anyway.
 */
enum class MixedPrecision
{
  Automatic,
  None,
  KrylovBasis,
  IterativeRefinement
};

namespace Elementwise
{
/*
 * Elementwise solver for block Jacobi preconditioner
 */
enum class Solver
{
  Undefined,
  CG,
  GMRES
};

} // namespace Elementwise
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ENUM_TYPES_H_ */
