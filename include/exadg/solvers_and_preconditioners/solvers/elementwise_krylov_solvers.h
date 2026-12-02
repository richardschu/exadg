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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ELEMENTWISE_KRYLOV_SOLVERS_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ELEMENTWISE_KRYLOV_SOLVERS_H_

// C/C++
#include <algorithm>

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/vectorization.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/batched_krylov_solvers.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>

namespace ExaDG
{
namespace Elementwise
{
template<typename value_type>
void
vector_init(value_type * vector, unsigned int const size)
{
  for(unsigned int i = 0; i < size; ++i)
    vector[i] = 0.0;
}

template<typename value_type>
void
equ(value_type *       dst,
    value_type const   scalar,
    value_type const * in_vector,
    unsigned int const size)
{
  for(unsigned int i = 0; i < size; ++i)
    dst[i] = scalar * in_vector[i];
}

/*
 * Base class of the Krylov solvers for local problems of size `unknowns`.
 * value_type is a scalar type or a dealii::VectorizedArray, whose lanes hold
 * independent problems (e.g., the problems of the cells of a cell batch),
 * see BatchedKrylov::LaneBatch. Matrix and Preconditioner provide
 * vmult(value_type * dst, value_type const * src).
 */
template<typename value_type, typename Matrix, typename Preconditioner>
class SolverBase
{
public:
  virtual ~SolverBase()
  {
  }

  virtual void
  solve(Matrix const *         matrix,
        value_type *           solution,
        value_type const *     rhs,
        Preconditioner const * preconditioner) = 0;

  // number of problems (lanes) that did not reach the tolerance in the last
  // call of solve()
  virtual unsigned int
  n_unconverged() const = 0;
};

/*
 * Runs a batched Krylov solver (BatchedKrylov::SolverCG or
 * BatchedKrylov::SolverGMRES) on the lanes of `value_type`.
 */
template<typename value_type,
         typename Matrix,
         typename Preconditioner,
         template<typename>
         class BatchedSolver>
class LaneSolver : public SolverBase<value_type, Matrix, Preconditioner>
{
public:
  typedef BatchedKrylov::LaneBatch<value_type> Batch;
  typedef typename Batch::VectorType           VectorType;

  LaneSolver(unsigned int const unknowns,
             SolverData const & solver_data,
             bool const         zero_initial_guess_in)
    : batch(unknowns), zero_initial_guess(zero_initial_guess_in)
  {
    solver.reinit(batch, solver_data);
    batch.initialize_vector(x);
    batch.initialize_vector(b);
  }

  void
  solve(Matrix const *         matrix,
        value_type *           solution,
        value_type const *     rhs,
        Preconditioner const * preconditioner) final
  {
    std::copy(rhs, rhs + b.size(), b.begin());
    if(not zero_initial_guess)
      std::copy(solution, solution + x.size(), x.begin());

    solver.solve_impl(
      x,
      b,
      [&](VectorType & dst, VectorType const & src) { matrix->vmult(dst.begin(), src.begin()); },
      [&](VectorType & dst, VectorType const & src) {
        preconditioner->vmult(dst.begin(), src.begin());
      },
      zero_initial_guess);

    std::copy(x.begin(), x.end(), solution);
  }

  unsigned int
  n_unconverged() const final
  {
    return solver.n_unconverged();
  }

private:
  Batch                batch;
  BatchedSolver<Batch> solver;
  VectorType           x, b;
  bool const           zero_initial_guess;
};

/*
 * CG solver, initial guess zero.
 */
template<typename value_type, typename Matrix, typename Preconditioner>
class SolverCG : public LaneSolver<value_type, Matrix, Preconditioner, BatchedKrylov::SolverCG>
{
public:
  SolverCG(unsigned int const unknowns, SolverData const & solver_data)
    : LaneSolver<value_type, Matrix, Preconditioner, BatchedKrylov::SolverCG>(unknowns,
                                                                              solver_data,
                                                                              true)
  {
  }
};

/*
 * GMRES solver with right preconditioning and restart, initial guess =
 * the given solution.
 */
template<typename value_type, typename Matrix, typename Preconditioner>
class SolverGMRES
  : public LaneSolver<value_type, Matrix, Preconditioner, BatchedKrylov::SolverGMRES>
{
public:
  SolverGMRES(unsigned int const unknowns, SolverData const & solver_data)
    : LaneSolver<value_type, Matrix, Preconditioner, BatchedKrylov::SolverGMRES>(unknowns,
                                                                                 solver_data,
                                                                                 false)
  {
  }
};

} // namespace Elementwise
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ELEMENTWISE_KRYLOV_SOLVERS_H_ */
