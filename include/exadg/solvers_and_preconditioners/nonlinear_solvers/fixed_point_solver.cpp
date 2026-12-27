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

// deal.II
#include <deal.II/base/timer.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/fixed_point_solver.h>
#include <exadg/solvers_and_preconditioners/utilities/linear_algebra.h>

namespace ExaDG
{
namespace FixedPointSolver
{
template<typename Number, typename VectorType>
FixedPointSolver<Number, VectorType>::FixedPointSolver(Parameters const &           parameters,
                                                       dealii::ConditionalOStream & pcout,
                                                       std::shared_ptr<TimerTree> & timer_tree)
  : parameters(parameters), pcout(pcout), timer_tree(timer_tree), iqn_initial_call(true)
{
}

template<typename Number, typename VectorType>
unsigned int
FixedPointSolver<Number, VectorType>::solve(
  std::function<void(VectorType &)> const &                     lambda_set_up_vector,
  std::function<void(VectorType &, unsigned int const)> const & lambda_get_iterate,
  std::function<void(VectorType const &)> const &               lambda_set_iterate,
  std::function<void(VectorType &, VectorType const &, unsigned int const)> const &
                                                  lambda_fixed_point_iteration,
  std::function<bool(VectorType const &)> const & lambda_check_convergence,
  bool const                                      force_relaxation,
  std::function<double()> const &                 lambda_residual_scaling,
  std::function<void(bool const)> const &         lambda_notify_rejection)
{
  unsigned int iteration_counter = 0;
  bool         converged         = false;
  if(parameters.acceleration_method == AccelerationMethod::FixedRelaxation)
  {
    // Fixed point iteration with fixed relaxation parameter `omega_init`.
    VectorType x;
    lambda_set_up_vector(x);

    double const omega = parameters.omega_init;
    while(not(converged) and iteration_counter < parameters.max_iter)
    {
      print_solver_info_header(iteration_counter);

      lambda_get_iterate(x, iteration_counter);

      VectorType x_tilde(x);
      lambda_fixed_point_iteration(x_tilde, x, iteration_counter);

      // compute residual and check convergence
      VectorType residual = x_tilde;
      residual.add(-1.0, x);
      converged = lambda_check_convergence(residual);

      // A new iterate would not be evaluated after the last iteration, such
      // that the last iterate evaluated is kept.
      bool const last_iteration = iteration_counter + 1 == parameters.max_iter;

      // relaxation
      if((not(converged) and not(last_iteration)) or force_relaxation)
      {
        dealii::Timer timer;
        timer.restart();

        x.add(omega, residual);
        lambda_set_iterate(x);

        timer_tree->insert({"FixedRelaxation"}, timer.wall_time());
      }

      // increment counter of partitioned iteration
      ++iteration_counter;
    }
  }
  else if(parameters.acceleration_method == AccelerationMethod::Aitken)
  {
    // Fixed point iteration with vector version of Aitken acceleration, using finite differences on
    // two consecutive iterates and residuals to minimize the expected future residual.
    VectorType residual_old, x;
    lambda_set_up_vector(residual_old);
    lambda_set_up_vector(x);

    double omega = parameters.omega_init;
    while(not(converged) and iteration_counter < parameters.max_iter)
    {
      print_solver_info_header(iteration_counter);

      lambda_get_iterate(x, iteration_counter);

      VectorType x_tilde(x);
      lambda_fixed_point_iteration(x_tilde, x, iteration_counter);

      // compute residual and check convergence
      VectorType residual = x_tilde;
      residual.add(-1.0, x);
      converged = lambda_check_convergence(residual);

      // A new iterate would not be evaluated after the last iteration, such
      // that the last iterate evaluated is kept.
      bool const last_iteration = iteration_counter + 1 == parameters.max_iter;

      // relaxation
      if((not(converged) and not(last_iteration)) or force_relaxation)
      {
        dealii::Timer timer;
        timer.restart();

        if(iteration_counter == 0)
        {
          omega = parameters.omega_init;
        }
        else
        {
          VectorType delta_residual = residual;
          delta_residual.add(-1.0, residual_old);
          omega *= -(residual_old * delta_residual) / delta_residual.norm_sqr();
        }

        residual_old = residual;

        x.add(omega, residual);
        lambda_set_iterate(x);

        timer_tree->insert({"Aitken"}, timer.wall_time());
      }

      // increment counter of partitioned iteration
      ++iteration_counter;
    }
  }
  else if(parameters.acceleration_method == AccelerationMethod::Armijo or
          parameters.acceleration_method == AccelerationMethod::ArmijoAitken)
  {
    // Fixed point iteration with (optional) Aitken relaxation and a deferred
    // Armijo backtracking: the residual of the next fixed point evaluation
    // decides whether the last step is accepted. If the norm of the scaled
    // residual increased at unchanged scaling, the iterate is reset to the last accepted
    // evaluation point and the step is halved, until the factor
    // 2^(1 - armijo_vector_size) is reached. Hence, a rejected step costs one
    // fixed point evaluation and an accepted step none. An evaluation that
    // throws an exception rejects the last step likewise. The Aitken update and
    // the Armijo criterion use the residual divided by
    // `lambda_residual_scaling()`, e.g., the load factor of the evaluation in
    // a load ramp, where the residual grows with the load.
    VectorType x, x_accepted, residual_accepted;
    lambda_set_up_vector(x);
    lambda_set_up_vector(x_accepted);
    lambda_set_up_vector(residual_accepted);

    double const armijo_factor_min =
      std::pow(2.0, -static_cast<double>(std::max(parameters.armijo_vector_size, 1u) - 1));

    // Relaxation factor of the last accepted step, Armijo factor of the
    // current step and residual measure of the last accepted evaluation.
    double omega            = parameters.omega_init;
    double armijo_factor    = 1.0;
    double measure_accepted = 0.0;
    double scaling_accepted = 1.0;
    while(not(converged) and iteration_counter < parameters.max_iter)
    {
      print_solver_info_header(iteration_counter);

      // Get iterate/initial guess.
      lambda_get_iterate(x, iteration_counter);

      // Forward solve potentially including multiple attempts and/or
      // continuation. If the evaluation fails after an accepted step, the
      // step is halved as well.
      VectorType x_tilde(x);
      try
      {
        lambda_fixed_point_iteration(x_tilde, x, iteration_counter);
      }
      catch(std::exception const & exc)
      {
        if(iteration_counter == 0 or armijo_factor < armijo_factor_min * (1.0 + 1.0e-12))
          throw;

        armijo_factor *= 0.5;
        x = x_accepted;
        x.add(armijo_factor * omega * scaling_accepted, residual_accepted);

        pcout << "  Armijo: evaluation failed, step reduced by factor " << std::scientific
              << std::setprecision(3) << armijo_factor << std::endl;

        if(lambda_notify_rejection)
          lambda_notify_rejection(true);
        lambda_set_iterate(x);

        ++iteration_counter;
        continue;
      }

      // Compute unrelaxed residual and check convergence.
      VectorType residual = x_tilde;
      residual.add(-1.0, x);
      converged = lambda_check_convergence(residual);

      // A new iterate would not be evaluated after the last iteration, such
      // that the last iterate evaluated is kept.
      bool const last_iteration = iteration_counter + 1 == parameters.max_iter;

      // Relaxation and globalization
      if((not(converged) and not(last_iteration)) or force_relaxation)
      {
        dealii::Timer timer;
        timer.restart();

        double const scaling = lambda_residual_scaling ? lambda_residual_scaling() : 1.0;
        AssertThrow(scaling > 0.0, dealii::ExcMessage("Residual scaling has to be positive."));
        VectorType residual_scaled = residual;
        residual_scaled *= 1.0 / scaling;
        double const measure = residual_scaled.l2_norm();

        // Residuals with different scaling, e.g., of different load factors
        // in a load ramp, are not compared, since the error of the predicted
        // iterate grows with the load and does not decrease with the step.
        bool const same_scaling = std::abs(scaling - scaling_accepted) <= 1.0e-12 * scaling;
        bool const reject       = iteration_counter > 0 and same_scaling and
                            measure > measure_accepted and
                            armijo_factor > armijo_factor_min * (1.0 + 1.0e-12);

        if(reject)
        {
          // Halve the last step starting from the last accepted evaluation
          // point; the relaxation factor stays.
          armijo_factor *= 0.5;
          x = x_accepted;
          x.add(armijo_factor * omega * scaling_accepted, residual_accepted);

          pcout << "  Armijo: residual increased, step reduced by factor " << std::scientific
                << std::setprecision(3) << armijo_factor << std::endl;
        }
        else
        {
          if(iteration_counter == 0 or parameters.acceleration_method == AccelerationMethod::Armijo)
          {
            omega = parameters.omega_init;
          }
          else
          {
            // Aitken relaxation with the step actually taken from the last
            // accepted point, bounded to [omega_min, omega_max].
            VectorType delta_residual = residual_scaled;
            delta_residual.add(-1.0, residual_accepted);
            double const omega_taken = armijo_factor * omega;
            omega = -omega_taken * (residual_accepted * delta_residual) / delta_residual.norm_sqr();
            omega = std::min(std::max(omega, parameters.omega_min), parameters.omega_max);
          }

          armijo_factor     = 1.0;
          x_accepted        = x;
          residual_accepted = residual_scaled;
          scaling_accepted  = scaling;
          measure_accepted  = measure;

          x.add(omega, residual);
        }

        if(lambda_notify_rejection)
          lambda_notify_rejection(reject);
        lambda_set_iterate(x);

        timer_tree->insert({"Armijo/-Aitken"}, timer.wall_time());
      }

      // Increment counter of partitioned iteration.
      ++iteration_counter;
    }
  }
  else if(parameters.acceleration_method == AccelerationMethod::IQN_ILS)
  {
    // Fixed point iteration with IQN-ILS acceleration approximating the inverse of the interface
    // Jacobian, utilizing pairs of iterates and residuals. The finite differences are *not* formed
    // over time steps, but only within. The drop tolerance in the QR decomposition is essential to
    // remove duplicate entries and get a stable algorithm.
    std::shared_ptr<std::vector<VectorType>> D, R;
    D = std::make_shared<std::vector<VectorType>>();
    R = std::make_shared<std::vector<VectorType>>();

    VectorType x, x_tilde, x_tilde_old, residual, residual_old;
    lambda_set_up_vector(x);
    lambda_set_up_vector(x_tilde);
    lambda_set_up_vector(x_tilde_old);
    lambda_set_up_vector(residual);
    lambda_set_up_vector(residual_old);

    while(not(converged) and iteration_counter < parameters.max_iter)
    {
      print_solver_info_header(iteration_counter);
      lambda_get_iterate(x, iteration_counter);
      lambda_fixed_point_iteration(x_tilde, x, iteration_counter);

      // compute residual and check convergence
      residual = x_tilde;
      residual.add(-1.0, x);
      converged = lambda_check_convergence(residual);

      // A new iterate would not be evaluated after the last iteration, such
      // that the last iterate evaluated is kept.
      bool const last_iteration = iteration_counter + 1 == parameters.max_iter;

      // relaxation
      if((not(converged) and not(last_iteration)) or force_relaxation)
      {
        dealii::Timer timer;
        timer.restart();

        if(iteration_counter < parameters.delay_acceleration or
           (iteration_counter == 0 and (parameters.reused_time_steps == 0 or iqn_initial_call)))
        {
          x.add(parameters.omega_init, residual);

          // Update flag for future calls since this is reached only in first iterations.
          iqn_initial_call = false;
        }
        else
        {
          if(iteration_counter == parameters.delay_acceleration)
          {
            // Finite differences are only contructed from vectors from within the same `solve()`
            // call. Do not incorporate differences across time or load steps.
          }
          else if(iteration_counter > parameters.delay_acceleration)
          {
            // append D, R matrices
            VectorType delta_x_tilde = x_tilde;
            delta_x_tilde.add(-1.0, x_tilde_old);
            D->push_back(delta_x_tilde);

            VectorType delta_residual = residual;
            delta_residual.add(-1.0, residual_old);
            R->push_back(delta_residual);
          }
          else
          {
            AssertThrow(iteration_counter < parameters.delay_acceleration,
                        dealii::ExcMessage("Logical error, check control flow."));
          }

          // Fill the columns including the reused time steps, ordered from the newest to the
          // oldest difference: the newest columns are orthogonalized against fewer columns, i.e.,
          // suffer less from round-off, and are kept if older ones are linearly dependent on them.
          // `columns` stores the time step (0: current, 1: previous, ...) and the index of each
          // column, to remove the dropped ones.
          std::vector<std::shared_ptr<std::vector<VectorType>>> R_steps = {R}, D_steps = {D};
          for(unsigned int q = R_history.size(); q > 0; --q)
          {
            R_steps.push_back(R_history[q - 1]);
            D_steps.push_back(D_history[q - 1]);
          }

          std::vector<VectorType>                            Q;
          std::vector<VectorType const *>                    D_all;
          std::vector<std::pair<unsigned int, unsigned int>> columns;
          for(unsigned int s = 0; s < R_steps.size(); ++s)
          {
            AssertThrow(D_steps[s]->size() == R_steps[s]->size(),
                        dealii::ExcMessage("D, R vectors must have same size."));
            for(unsigned int i = R_steps[s]->size(); i > 0; --i)
            {
              Q.push_back((*R_steps[s])[i - 1]);
              D_all.push_back(&(*D_steps[s])[i - 1]);
              columns.emplace_back(s, i - 1);
            }
          }

          unsigned int const iteration_counter_all = Q.size();
          if(iteration_counter_all >= 1)
          {
            // compute QR-decomposition
            LinearAlgebra::Matrix<Number> U(iteration_counter_all);
            std::vector<bool> const       dropped =
              LinearAlgebra::compute_QR_decomposition<VectorType, Number>(
                Q, U, parameters.drop_tol_QR, parameters.drop_tol_QR_max_norm);

            std::vector<Number> rhs(iteration_counter_all, 0.0);
            for(unsigned int i = 0; i < iteration_counter_all; ++i)
              rhs[i] = -Number(Q[i] * residual);

            // alpha = U^{-1} rhs
            std::vector<Number> alpha(iteration_counter_all, 0.0);
            backward_substitution(U, alpha, rhs);

            // x_{k+1} = x_tilde_{k} + delta x_tilde, the dropped columns have alpha = 0
            x = x_tilde;
            for(unsigned int i = 0; i < iteration_counter_all; ++i)
              x.add(alpha[i], *D_all[i]);

            // Remove the dropped columns, also from the reused time steps, such that they are not
            // used again. Within a time step, `columns` is ordered by descending index, such that
            // erasing does not shift the indices of the columns visited later.
            for(unsigned int i = 0; i < iteration_counter_all; ++i)
            {
              if(dropped[i])
              {
                auto const & [s, index] = columns[i];
                R_steps[s]->erase(R_steps[s]->begin() + index);
                D_steps[s]->erase(D_steps[s]->begin() + index);
              }
            }
          }
          else // despite reuse, the vectors might be empty
          {
            x.add(parameters.omega_init, residual);
          }
        }

        x_tilde_old  = x_tilde;
        residual_old = residual;

        lambda_set_iterate(x);

        timer_tree->insert({"IQN-ILS"}, timer.wall_time());
      }

      // increment counter of partitioned iteration
      ++iteration_counter;
    }

    dealii::Timer timer;
    timer.restart();

    // Update history
    D_history.push_back(D);
    R_history.push_back(R);
    if(D_history.size() > parameters.reused_time_steps)
      D_history.erase(D_history.begin());
    if(R_history.size() > parameters.reused_time_steps)
      R_history.erase(R_history.begin());

    timer_tree->insert({"IQN-ILS"}, timer.wall_time());
  }
  else if(parameters.acceleration_method == AccelerationMethod::IQN_IMVLS)
  {
    // Fixed point iteration with IQN-IMVLS acceleration. Compared to IQN-ILS, we do not need to
    // choose the number of reused time steps, reducing the number of required parameters.
    std::shared_ptr<std::vector<VectorType>> D, R;
    D = std::make_shared<std::vector<VectorType>>();
    R = std::make_shared<std::vector<VectorType>>();

    std::vector<VectorType> B;

    VectorType x, x_tilde, x_tilde_old, residual, residual_old, b, b_old;
    lambda_set_up_vector(x);
    lambda_set_up_vector(x_tilde);
    lambda_set_up_vector(x_tilde_old);
    lambda_set_up_vector(residual);
    lambda_set_up_vector(residual_old);
    lambda_set_up_vector(b);
    lambda_set_up_vector(b_old);

    while(not(converged) and iteration_counter < parameters.max_iter)
    {
      print_solver_info_header(iteration_counter);

      lambda_get_iterate(x, iteration_counter);

      lambda_fixed_point_iteration(x_tilde, x, iteration_counter);

      // compute residual and check convergence
      residual = x_tilde;
      residual.add(-1.0, x);
      converged = lambda_check_convergence(residual);

      // A new iterate would not be evaluated after the last iteration, such
      // that the last iterate evaluated is kept.
      bool const last_iteration = iteration_counter + 1 == parameters.max_iter;

      // relaxation
      if((not(converged) and not(last_iteration)) or force_relaxation)
      {
        dealii::Timer timer;
        timer.restart();

        // compute b vector
        LinearAlgebra::inv_jacobian_times_residual(b, D_history, R_history, Z_history, residual);

        if(iteration_counter < parameters.delay_acceleration or
           (iteration_counter == 0 and (parameters.reused_time_steps == 0 or iqn_initial_call)))
        {
          x.add(parameters.omega_init, residual);

          // Update flag for future calls since this is reached only in first iterations.
          iqn_initial_call = false;
        }
        else
        {
          x = x_tilde;
          x.add(-1.0, b);

          if(iteration_counter == parameters.delay_acceleration)
          {
            // Finite differences are only contructed from vectors from within the same `solve()`
            // call. Do not incorporate differences across time or load steps.
          }
          else if(iteration_counter > parameters.delay_acceleration)
          {
            // append D, R, B matrices
            VectorType delta_x_tilde = x_tilde;
            delta_x_tilde.add(-1.0, x_tilde_old);
            D->push_back(delta_x_tilde);

            VectorType delta_residual = residual;
            delta_residual.add(-1.0, residual_old);
            R->push_back(delta_residual);

            VectorType delta_b = delta_x_tilde;
            delta_b.add(1.0, b_old);
            delta_b.add(-1.0, b);
            B.push_back(delta_b);

            // compute QR-decomposition with the newest column first, see IQN-ILS
            unsigned int const            size_QR = R->size();
            LinearAlgebra::Matrix<Number> U(size_QR);
            std::vector<VectorType>       Q(R->rbegin(), R->rend());
            std::vector<bool> const       dropped =
              LinearAlgebra::compute_QR_decomposition<VectorType, Number>(
                Q, U, parameters.drop_tol_QR, parameters.drop_tol_QR_max_norm);

            std::vector<Number> rhs(size_QR, 0.0);
            for(unsigned int i = 0; i < size_QR; ++i)
              rhs[i] = -Number(Q[i] * residual);

            // alpha = U^{-1} rhs
            std::vector<Number> alpha(size_QR, 0.0);
            backward_substitution(U, alpha, rhs);

            // column i belongs to the difference size_QR - 1 - i, the dropped columns have
            // alpha = 0
            for(unsigned int i = 0; i < size_QR; ++i)
              x.add(alpha[i], B[size_QR - 1 - i]);

            // Remove the dropped columns, such that they are not used again in this time step
            // and in the history. Erase from the largest index on.
            for(unsigned int i = 0; i < size_QR; ++i)
            {
              if(dropped[i])
              {
                unsigned int const index = size_QR - 1 - i;
                D->erase(D->begin() + index);
                R->erase(R->begin() + index);
                B.erase(B.begin() + index);
              }
            }
          }
          else
          {
            AssertThrow(iteration_counter < parameters.delay_acceleration,
                        dealii::ExcMessage("Logical error, check control flow."));
          }
        }

        x_tilde_old  = x_tilde;
        residual_old = residual;
        b_old        = b;

        lambda_set_iterate(x);

        timer_tree->insert({"IQN-IMVLS"}, timer.wall_time());
      }

      // increment counter of partitioned iteration
      ++iteration_counter;
    }

    dealii::Timer timer;
    timer.restart();

    // Update history with the newest column first. `inv_jacobian_times_residual()` combines the
    // i-th columns of D, R, and Z = Q U^{-T}, hence Z is computed from the QR decomposition of
    // exactly the stored columns. The dropped columns are removed above, which does not change
    // the orthogonalization of the remaining ones, i.e., no further column is expected to be
    // dropped here. A dropped column would have Z = 0 and not contribute anyway.
    std::shared_ptr<std::vector<VectorType>> D_newest_first =
      std::make_shared<std::vector<VectorType>>(D->rbegin(), D->rend());
    std::shared_ptr<std::vector<VectorType>> R_newest_first =
      std::make_shared<std::vector<VectorType>>(R->rbegin(), R->rend());

    std::shared_ptr<std::vector<VectorType>> Z = std::make_shared<std::vector<VectorType>>();
    if(R_newest_first->size() > 0)
    {
      std::vector<VectorType>       Q = *R_newest_first;
      LinearAlgebra::Matrix<Number> U(Q.size());
      LinearAlgebra::compute_QR_decomposition<VectorType, Number>(Q,
                                                                  U,
                                                                  parameters.drop_tol_QR,
                                                                  parameters.drop_tol_QR_max_norm);

      *Z = Q; // make sure that Z has correct size
      backward_substitution_multiple_rhs(U, *Z, Q);
    }

    D_history.push_back(D_newest_first);
    R_history.push_back(R_newest_first);
    if(D_history.size() > parameters.reused_time_steps)
      D_history.erase(D_history.begin());
    if(R_history.size() > parameters.reused_time_steps)
      R_history.erase(R_history.begin());

    Z_history.push_back(Z);
    if(Z_history.size() > parameters.reused_time_steps)
      Z_history.erase(Z_history.begin());

    timer_tree->insert({"IQN-IMVLS"}, timer.wall_time());
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("This AccelerationMethod is not implemented."));
  }

  if(converged)
  {
    print_solver_info_converged(iteration_counter);
  }
  else
  {
    pcout << std::endl
          << "WARNING: Fixed-point iteration did not converge in " << iteration_counter
          << " iterations, continuing with the last iterate." << std::endl;
  }

  return iteration_counter;
}

template<typename Number, typename VectorType>
void
FixedPointSolver<Number, VectorType>::set_print_solver_info(bool const print_solver_info)
{
  parameters.print_solver_info = print_solver_info;
}

template<typename Number, typename VectorType>
void
FixedPointSolver<Number, VectorType>::print_solver_info_header(unsigned int const iteration) const
{
  if(parameters.print_solver_info)
  {
    pcout << std::endl
          << "======================================================================" << std::endl
          << " Fixed-point iteration: iteration counter = " << std::left << std::setw(8)
          << iteration << std::endl
          << "======================================================================" << std::endl;
  }
}

template<typename Number, typename VectorType>
void
FixedPointSolver<Number, VectorType>::print_solver_info_converged(
  unsigned int const iteration) const
{
  if(parameters.print_solver_info)
  {
    pcout << std::endl
          << "Fixed-point iteration took " << iteration << " iterations\n"
          << "until "
          << "`lambda_check_convergence()` returned `true`"
          << "." << std::endl;
  }
}

template class FixedPointSolver<float, dealii::LinearAlgebra::distributed::Vector<float>>;
template class FixedPointSolver<double, dealii::LinearAlgebra::distributed::Vector<double>>;

} // namespace FixedPointSolver
} // namespace ExaDG
