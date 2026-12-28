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

// C/C++
#include <algorithm>
#include <cmath>
#include <limits>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/utilities.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>

// ExaDG
#include <exadg/time_integration/runge_kutta_ode.h>

namespace ExaDG
{
void
ODESystem::compute_jacobian(std::vector<MatrixEntry> & jacobian,
                            VectorType const &         y,
                            double const               time) const
{
  unsigned int const n = size();

  VectorType f(n), f_perturbed(n), y_perturbed(y);
  evaluate(f, y, time);

  jacobian.clear();
  for(unsigned int j = 0; j < n; ++j)
  {
    // use the difference that is representable
    y_perturbed[j]     = y[j] + 1.e-7 * (get_scale(j) + std::abs(y[j]));
    double const delta = y_perturbed[j] - y[j];

    evaluate(f_perturbed, y_perturbed, time);

    for(unsigned int i = 0; i < n; ++i)
      if(f_perturbed[i] != f[i])
        jacobian.push_back({i, j, (f_perturbed[i] - f[i]) / delta});

    y_perturbed[j] = y[j];
  }
}

double
ODESystem::get_max_time_step_size(VectorType const & y, double const time) const
{
  (void)y;
  (void)time;
  return std::numeric_limits<double>::infinity();
}

RungeKuttaBase::RungeKuttaBase(ButcherTableau const & tableau_in, RungeKuttaData const & data_in)
  : tableau(tableau_in), data(data_in), k(tableau_in.n_stages())
{
  AssertThrow(data.cfl > 0.0,
              dealii::ExcMessage("Runge-Kutta: the CFL number has to be positive."));
  AssertThrow(data.min_n_sub_steps > 0,
              dealii::ExcMessage("Runge-Kutta: at least one sub-step is needed."));
}

unsigned int
RungeKuttaBase::compute_n_sub_steps(ODESystem const &  ode,
                                    VectorType const & y,
                                    double const       time_start,
                                    double const       time_end) const
{
  (void)ode;
  (void)y;
  (void)time_start;
  (void)time_end;

  return data.min_n_sub_steps;
}

void
RungeKuttaBase::advance(ODESystem const &  ode,
                        VectorType &       y,
                        double const       time_start,
                        double const       time_end,
                        unsigned int const n_sub_steps)
{
  AssertThrow(y.size() == ode.size(), dealii::ExcDimensionMismatch(y.size(), ode.size()));
  AssertThrow(time_end > time_start,
              dealii::ExcMessage("Runge-Kutta: the time step size has to be positive."));
  AssertThrow(n_sub_steps > 0, dealii::ExcMessage("Runge-Kutta: at least one sub-step is needed."));

  for(auto & k_i : k)
    k_i.reinit(ode.size());
  stage_solution.reinit(ode.size());

  double const time_step_size = (time_end - time_start) / n_sub_steps;

  for(unsigned int step = 0; step < n_sub_steps; ++step)
  {
    double const time = time_start + step * time_step_size;

    compute_stages(ode, y, time, time_step_size);

    for(unsigned int i = 0; i < tableau.n_stages(); ++i)
      y.add(time_step_size * tableau.get_b(i), k[i]);

    for(double const y_i : y)
      AssertThrow(std::isfinite(y_i),
                  dealii::ExcMessage(
                    "Runge-Kutta: the solution is not finite at time " + std::to_string(time) +
                    ". The time step size of explicit schemes might be too large."));
  }
}

void
RungeKuttaBase::advance(ODESystem const & ode,
                        VectorType &      y,
                        double const      time_start,
                        double const      time_end)
{
  advance(ode, y, time_start, time_end, compute_n_sub_steps(ode, y, time_start, time_end));
}

void
RungeKuttaBase::compute_stage_solution(VectorType &       dst,
                                       VectorType const & y,
                                       double const       time_step_size,
                                       unsigned int const i,
                                       unsigned int const n_stages) const
{
  dst = y;
  for(unsigned int j = 0; j < n_stages; ++j)
    if(tableau.get_a(i, j) != 0.0)
      dst.add(time_step_size * tableau.get_a(i, j), k[j]);
}

ExplicitRungeKutta::ExplicitRungeKutta(ButcherTableau const & tableau, RungeKuttaData const & data)
  : RungeKuttaBase(tableau, data)
{
  AssertThrow(tableau.is_explicit(),
              dealii::ExcMessage("The Butcher tableau does not describe an explicit scheme."));
}

unsigned int
ExplicitRungeKutta::compute_n_sub_steps(ODESystem const &  ode,
                                        VectorType const & y,
                                        double const       time_start,
                                        double const       time_end) const
{
  double const max_time_step_size = data.cfl * ode.get_max_time_step_size(y, time_start);

  AssertThrow(max_time_step_size > 0.0,
              dealii::ExcMessage(
                "Runge-Kutta: the largest stable time step size is not positive."));

  // do not add a sub-step because of round-off errors
  double const n_sub_steps =
    std::ceil((time_end - time_start) / max_time_step_size * (1.0 - 1.e-12));

  AssertThrow(n_sub_steps <= data.max_n_sub_steps,
              dealii::ExcMessage("Runge-Kutta: the explicit scheme needs " +
                                 dealii::Utilities::to_string(n_sub_steps) +
                                 " sub-steps. Use an implicit scheme instead."));

  return std::max(data.min_n_sub_steps, static_cast<unsigned int>(n_sub_steps));
}

void
ExplicitRungeKutta::compute_stages(ODESystem const &  ode,
                                   VectorType const & y,
                                   double const       time,
                                   double const       time_step_size)
{
  for(unsigned int i = 0; i < tableau.n_stages(); ++i)
  {
    compute_stage_solution(stage_solution, y, time_step_size, i, i);
    ode.evaluate(k[i], stage_solution, time + tableau.get_c(i) * time_step_size);
  }
}

ImplicitRungeKutta::ImplicitRungeKutta(ButcherTableau const & tableau, RungeKuttaData const & data)
  : RungeKuttaBase(tableau, data)
{
  AssertThrow(not tableau.is_explicit(),
              dealii::ExcMessage("The Butcher tableau does not describe an implicit scheme."));
}

double
ImplicitRungeKutta::get_average_newton_iterations() const
{
  return n_nonlinear_systems > 0 ? double(n_newton_iterations) / n_nonlinear_systems : 0.0;
}

void
ImplicitRungeKutta::compute_stages(ODESystem const &  ode,
                                   VectorType const & y,
                                   double const       time,
                                   double const       time_step_size)
{
  // The result must not depend on previous time steps
  factorized_dt_a = 0.0;

  unsigned int const s = tableau.n_stages();

  if(tableau.get_type() == ButcherTableauType::FullyImplicit)
  {
    solve_stages(ode, y, time, time_step_size, 0, s);
  }
  else
  {
    for(unsigned int i = 0; i < s; ++i)
    {
      if(tableau.get_a(i, i) == 0.0)
      {
        compute_stage_solution(stage_solution, y, time_step_size, i, i);
        ode.evaluate(k[i], stage_solution, time + tableau.get_c(i) * time_step_size);
      }
      else
      {
        solve_stages(ode, y, time, time_step_size, i, 1);
      }
    }
  }
}

void
ImplicitRungeKutta::solve_stages(ODESystem const &  ode,
                                 VectorType const & y,
                                 double const       time,
                                 double const       time_step_size,
                                 unsigned int const first,
                                 unsigned int const n)
{
  unsigned int const size = ode.size();
  unsigned int const last = first + n - 1;

  ++n_nonlinear_systems;

  // initial guess: the solution does not change
  for(unsigned int i = first; i <= last; ++i)
    k[i] = 0.0;

  double const dt_a = time_step_size * tableau.get_a(last, last);
  if(n > 1 or dt_a != factorized_dt_a)
  {
    compute_stage_solution(stage_solution, y, time_step_size, last, last + 1);
    factorize(
      ode, stage_solution, time + tableau.get_c(last) * time_step_size, time_step_size, first, n);
  }

  VectorType f(size), increment(n * size);

  double increment_norm_last = std::numeric_limits<double>::infinity();

  for(unsigned int iter = 0; iter < data.newton_max_iter; ++iter)
  {
    ++n_newton_iterations;

    for(unsigned int i = 0; i < n; ++i)
    {
      compute_stage_solution(stage_solution, y, time_step_size, first + i, last + 1);
      ode.evaluate(f, stage_solution, time + tableau.get_c(first + i) * time_step_size);
      for(unsigned int l = 0; l < size; ++l)
        increment[i * size + l] = f[l] - k[first + i][l];
    }

    direct_solver->solve(increment);

    // the increment of the solution, relative to the magnitude of each unknown
    double increment_norm = 0.0;
    for(unsigned int i = 0; i < n; ++i)
    {
      for(unsigned int l = 0; l < size; ++l)
      {
        double const value = increment[i * size + l];
        k[first + i][l] += value;

        AssertThrow(std::isfinite(value),
                    dealii::ExcMessage("Runge-Kutta: Newton's method diverged at time " +
                                       std::to_string(time) + "."));

        increment_norm =
          std::max(increment_norm,
                   time_step_size * std::abs(value) / (ode.get_scale(l) + std::abs(y[l])));
      }
    }

    if(ode.is_linear() or increment_norm < data.newton_tolerance)
      return;

    // slow convergence: use the Jacobian of the latest solution
    if(increment_norm > 0.1 * increment_norm_last)
    {
      compute_stage_solution(stage_solution, y, time_step_size, last, last + 1);
      factorize(
        ode, stage_solution, time + tableau.get_c(last) * time_step_size, time_step_size, first, n);
    }
    increment_norm_last = increment_norm;
  }

  AssertThrow(false,
              dealii::ExcMessage("Runge-Kutta: Newton's method did not converge within " +
                                 std::to_string(data.newton_max_iter) + " iterations at time " +
                                 std::to_string(time) + "."));
}

void
ImplicitRungeKutta::factorize(ODESystem const &  ode,
                              VectorType const & y,
                              double const       time,
                              double const       time_step_size,
                              unsigned int const first,
                              unsigned int const n)
{
  unsigned int const size = ode.size();

  ode.compute_jacobian(jacobian, y, time);

  dealii::DynamicSparsityPattern dynamic_sparsity_pattern(n * size, n * size);
  for(unsigned int l = 0; l < n * size; ++l)
    dynamic_sparsity_pattern.add(l, l);
  for(auto const & entry : jacobian)
    for(unsigned int i = 0; i < n; ++i)
      for(unsigned int j = 0; j < n; ++j)
        dynamic_sparsity_pattern.add(i * size + entry.row, j * size + entry.column);

  // the matrix has to release the old sparsity pattern first
  matrix.clear();
  sparsity_pattern.copy_from(dynamic_sparsity_pattern);
  matrix.reinit(sparsity_pattern);

  for(unsigned int l = 0; l < n * size; ++l)
    matrix.add(l, l, 1.0);
  for(auto const & entry : jacobian)
    for(unsigned int i = 0; i < n; ++i)
      for(unsigned int j = 0; j < n; ++j)
        matrix.add(i * size + entry.row,
                   j * size + entry.column,
                   -time_step_size * tableau.get_a(first + i, first + j) * entry.value);

  direct_solver = std::make_unique<dealii::SparseDirectUMFPACK>();
  direct_solver->factorize(matrix);

  factorized_dt_a = n > 1 ? 0.0 : time_step_size * tableau.get_a(first, first);
  ++n_factorizations;
}

std::shared_ptr<RungeKuttaBase>
create_runge_kutta(ButcherTableau const & tableau, RungeKuttaData const & data)
{
  if(tableau.is_explicit())
    return std::make_shared<ExplicitRungeKutta>(tableau, data);
  else
    return std::make_shared<ImplicitRungeKutta>(tableau, data);
}

} // namespace ExaDG
