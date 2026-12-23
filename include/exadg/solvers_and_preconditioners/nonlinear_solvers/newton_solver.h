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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_NONLINEAR_SOLVERS_NEWTON_SOLVER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_NONLINEAR_SOLVERS_NEWTON_SOLVER_H_

// C/C++
#include <iostream>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>
#include <deal.II/lac/solver_control.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/newton_solver_data.h>

namespace ExaDG
{
namespace Newton
{
class NewtonExceptionMaxIterationsLinesearch : public std::exception
{
public:
  const char *
  what() const noexcept final
  {
    return ("Damped Newton iteration did not converge. "
            "Maximum number of iterations exceeded!");
  }
};

class NewtonExceptionMaxIterations : public std::exception
{
public:
  const char *
  what() const noexcept final
  {
    return ("Newton solver failed to solve nonlinear problem to given tolerance. "
            "Maximum number of iterations exceeded!");
  }
};

template<typename VectorType,
         typename NonlinearOperator,
         typename LinearOperator,
         typename LinearSolver>
class Solver
{
public:
  Solver(SolverData const &  solver_data_in,
         NonlinearOperator & nonlinear_operator_in,
         LinearOperator &    linear_operator_in,
         LinearSolver &      linear_solver_in)
    : solver_data(solver_data_in),
      nonlinear_operator(nonlinear_operator_in),
      linear_operator(linear_operator_in),
      linear_solver(linear_solver_in)
  {
  }

  void
  set_solver_data(SolverData const & solver_data_in)
  {
    solver_data = solver_data_in;
  }

  SolverData const &
  get_solver_data() const
  {
    return solver_data;
  }

  unsigned long long
  get_total_preconditioner_updates() const
  {
    return total_preconditioner_updates;
  }

  std::tuple<unsigned int /* Newton iter */, unsigned int /* accumulated linear iter */>
  solve(VectorType & solution, UpdateData const & update)
  {
    unsigned int newton_iterations = 0, linear_iterations = 0;

    VectorType residual, increment, temporary;
    residual.reinit(solution, true /* omit_zeroing_entries */);
    increment.reinit(solution, true /* omit_zeroing_entries */);
    temporary.reinit(solution, true /* omit_zeroing_entries */);

    // Only the owned entries of the solution are updated below, i.e., ghost values become outdated.
    solution.zero_out_ghost_values();

    // evaluate residual using initial guess of solution
    nonlinear_operator.evaluate_residual(residual, solution);

    double norm_r   = residual.l2_norm();
    double norm_r_0 = norm_r;

    bool const print = solver_data.print_iterations and
                       dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;
    if(print)
      std::cout << "  Newton iteration 0: residual " << norm_r_0 << std::endl;
    dealii::Timer timer;

    bool const   cold_start_zero             = (solution.l2_norm() == 0.0);
    bool         step_converged_by_increment = false;
    unsigned int n_prec_updates              = 0;
    unsigned int ref_linear_iter  = 0;
    unsigned int prev_linear_iter = 0;

    while(norm_r > this->solver_data.abs_tol and norm_r / norm_r_0 > solver_data.rel_tol and
          newton_iterations < solver_data.max_iter)
    {
      // reset increment
      increment = 0.0;

      // multiply by -1.0 since the linearized problem is "linear_operator * increment = - residual"
      residual *= -1.0;

      // update linear operator (set linearization point)
      linear_operator.set_solution_linearization(solution);

      // determine whether to update the operator/preconditioner of the linearized problem:
      // periodic stride OR adaptive Krylov-deterioration trigger relative to last rebuild
      bool const periodic_trigger = (update.update_every_newton_iter > 0) and
                                    (newton_iterations % update.update_every_newton_iter == 0);
      bool const cold_start_first_nonzero =
        cold_start_zero and (newton_iterations == 1) and (update.update_krylov_growth_factor > 0.0);
      bool const krylov_trigger =
        (newton_iterations > 0) and (update.update_krylov_growth_factor > 0.0) and
        (ref_linear_iter > 0) and
        (double(prev_linear_iter) > update.update_krylov_growth_factor * double(ref_linear_iter));
      bool update_now = update.do_update and (newton_iterations == 0 or periodic_trigger or
                                              cold_start_first_nonzero or krylov_trigger);

      // update the preconditioner
      timer.restart();
      linear_solver.update_preconditioner(update_now);
      double time_preconditioner = timer.wall_time();
      if(update_now)
        ++n_prec_updates;

      // solve linear problem (if lagging stalled, rebuild preconditioner once and retry)
      timer.restart();
      unsigned int n_iter_linear = 0;
      try
      {
        n_iter_linear = linear_solver.solve(increment, residual);
      }
      catch(dealii::SolverControl::NoConvergence const &)
      {
        if(update.do_update and not update_now)
        {
          update_now = true;
          ++n_prec_updates;
          dealii::Timer timer_retry;
          linear_solver.update_preconditioner(true);
          time_preconditioner += timer_retry.wall_time();
          increment     = 0.0;
          n_iter_linear = linear_solver.solve(increment, residual);
        }
        else
        {
          throw;
        }
      }
      double const time_linear = timer.wall_time();

      if(update_now)
        ref_linear_iter = std::max(1u, n_iter_linear);
      prev_linear_iter = n_iter_linear;

      // damped Newton scheme
      double             omega         = 1.0; // damping factor (begin with 1)
      double             norm_r_damp   = 1.0; // norm of residual using temporary solution
      unsigned int       n_iter_damp   = 0;   // counts iteration of damping scheme
      unsigned int const max_iter_damp = 10;  // max iterations of damping scheme
      double const       tau           = 0.5; // a parameter (has to be smaller than 1)
      do
      {
        // add increment to solution vector but scale by a factor omega <= 1
        temporary.copy_locally_owned_data_from(solution);
        temporary.add(omega, increment);

        // evaluate residual using the temporary solution
        nonlinear_operator.evaluate_residual(residual, temporary);

        // calculate norm of residual (for temporary solution)
        norm_r_damp = residual.l2_norm();

        // reduce step length
        omega = omega / 2.0;

        // increment counter
        n_iter_damp++;
      } while(norm_r_damp >= (1.0 - tau * omega) * norm_r and n_iter_damp < max_iter_damp);

      // omega was halved after the last trial
      if(print)
        std::cout << "  Newton iteration " << newton_iterations + 1 << ": residual " << norm_r_damp
                  << ", relative " << norm_r_damp / norm_r_0 << ", damping " << 2.0 * omega
                  << ", linear iterations " << n_iter_linear << " (prec_update=" << update_now
                  << "), wall time preconditioner " << time_preconditioner << " s, linear solver "
                  << time_linear << " s" << std::endl;

      if(norm_r_damp >= (1.0 - tau * omega) * norm_r)
      {
        if(solver_data.accept_small_increment_on_linesearch_stall)
        {
          double const sol_scale = std::max(static_cast<double>(solution.l2_norm()),
                                            1.e-5 * std::sqrt(static_cast<double>(solution.size())));
          double const inc_norm  = static_cast<double>(increment.l2_norm());
          if(std::isfinite(inc_norm) and (inc_norm > 0.0) and
             (inc_norm <= solver_data.rel_tol * sol_scale) and (norm_r <= norm_r_0))
          {
            step_converged_by_increment = true;
            ++newton_iterations;
            linear_iterations += n_iter_linear;
            break;
          }
        }
        throw NewtonExceptionMaxIterationsLinesearch();
      }

      // update solution and residual
      solution.copy_locally_owned_data_from(temporary);
      norm_r = norm_r_damp;

      // increment iteration counter
      ++newton_iterations;
      linear_iterations += n_iter_linear;
    }

    if(not step_converged_by_increment and norm_r > this->solver_data.abs_tol and
       norm_r / norm_r_0 > solver_data.rel_tol)
    {
      throw NewtonExceptionMaxIterations();
    }

    if(update.do_update and update.update_once_converged)
    {
      // update linear operator (set linearization point)
      linear_operator.set_solution_linearization(solution);
      // update preconditioner
      linear_solver.update_preconditioner(true);
      ++n_prec_updates;
    }

    total_preconditioner_updates += n_prec_updates;

    if(print)
      std::cout << "  Newton summary: " << newton_iterations << " iterations, " << n_prec_updates
                << " preconditioner updates, " << linear_iterations << " linear iterations"
                << std::endl;

    return std::tuple<unsigned int, unsigned int>(newton_iterations, linear_iterations);
  }

private:
  SolverData          solver_data;
  NonlinearOperator & nonlinear_operator;
  LinearOperator &    linear_operator;
  LinearSolver &      linear_solver;
  unsigned long long  total_preconditioner_updates = 0;
};

} // namespace Newton
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_NONLINEAR_SOLVERS_NEWTON_SOLVER_H_ */
