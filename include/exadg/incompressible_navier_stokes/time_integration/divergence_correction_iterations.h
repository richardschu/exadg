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

#ifndef INCLUDE_EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_DIVERGENCE_CORRECTION_ITERATIONS_H_
#define INCLUDE_EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_DIVERGENCE_CORRECTION_ITERATIONS_H_

// C/C++
#include <cmath>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

// ExaDG
#include <exadg/incompressible_navier_stokes/user_interface/divergence_correction_iterations_data.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Repeats the sub-steps of a splitting scheme within a time step such that the solution converges
 * to the one of the coupled solution approach.
 *
 * The correction c is part of the right-hand side of the pressure Poisson equation. The divergence
 * of the velocity after all sub-steps, and the update of the correction
 *
 *   r = (gamma0/dt - nu * laplace) div(u) ,
 *
 * are affine functions of c for a given transport velocity and viscosity. The next iteration uses
 * c + r, where c and r are linear combinations of all passes such that r is minimal. This is the
 * principle of the GMRES method. The update is measured by the energy norm of the pressure that it
 * causes, i.e. by the L2 norm of the pressure gradient. The L2 norm of the divergence would be
 * dominated by few small cells, and would increase the error of the pressure in the rest of the
 * domain.
 */
template<typename VectorType>
class DivergenceCorrectionIterations
{
public:
  typedef typename VectorType::value_type Number;

  /*
   * Has to be called at the beginning of a time step.
   */
  void
  start()
  {
    passes.clear();
  }

  /*
   * Has to be called after all sub-steps have been done with `correction`, which is replaced by
   * the one for the next iteration, or for the next time step if the iterations have converged.
   * Returns true in the latter case.
   *
   * `compute_update` computes the update of the correction, the update tested with the shape
   * functions of the pressure, and an approximate solution of the pressure Poisson equation with
   * the latter as right-hand side.
   */
  bool
  update(VectorType &                                                          correction,
         std::function<void(VectorType &, VectorType &, VectorType &)> const & compute_update,
         DivergenceCorrectionIterationsData const &                            data)
  {
    passes.emplace_back();
    Pass & pass     = passes.back();
    pass.correction = correction;
    compute_update(pass.update, pass.rhs, pass.pressure_change);

    std::vector<double> const weights = compute_weights(passes);

    correction = 0.0;
    for(unsigned int j = 0; j < passes.size(); ++j)
    {
      correction.add(static_cast<Number>(weights[j]), passes[j].correction);
      correction.add(static_cast<Number>(weights[j]), passes[j].update);
    }

    residual = std::sqrt(std::abs(static_cast<double>(pass.rhs * pass.pressure_change)));
    if(passes.size() == 1)
      initial_residual = residual;

    unsigned int const n_iter = get_number_of_iterations();
    if(n_iter >= data.min_iter and
       (residual <= data.abs_tol or residual <= data.rel_tol * initial_residual))
    {
      n_time_steps += 1;
      n_iterations += n_iter;
      return true;
    }

    if(n_iter >= data.max_iter)
    {
      std::ostringstream message;
      message << "The iterations of the divergence correction did not converge within "
              << data.max_iter << " iterations. Absolute residual " << std::scientific
              << std::setprecision(2) << residual << " (tolerance " << data.abs_tol
              << "), relative residual " << get_relative_residual() << " (tolerance "
              << data.rel_tol << ").";
      AssertThrow(false, dealii::ExcMessage(message.str()));
    }

    return false;
  }

  // number of iterations in this time step, i.e. without the first pass
  unsigned int
  get_number_of_iterations() const
  {
    return passes.empty() ? 0 : passes.size() - 1;
  }

  unsigned int
  get_number_of_passes() const
  {
    return passes.size();
  }

  double
  get_residual() const
  {
    return residual;
  }

  double
  get_relative_residual() const
  {
    return initial_residual > 0.0 ? residual / initial_residual : 0.0;
  }

  // average over all time steps in which the iterations have been used
  bool
  has_been_used() const
  {
    return n_time_steps > 0;
  }

  double
  get_average_number_of_iterations() const
  {
    return n_time_steps > 0 ? static_cast<double>(n_iterations) / n_time_steps : 0.0;
  }

private:
  struct Pass
  {
    VectorType correction, update, rhs, pressure_change;
  };

  // Weights of the passes with minimal norm of the update. The sum of the weights is one.
  static std::vector<double>
  compute_weights(std::vector<Pass> const & passes)
  {
    unsigned int const n = passes.size();

    std::vector<std::vector<double>> products(n, std::vector<double>(n));
    for(unsigned int i = 0; i < n; ++i)
      for(unsigned int j = 0; j <= i; ++j)
        products[i][j] = products[j][i] = 0.5 * (passes[i].rhs * passes[j].pressure_change +
                                                 passes[j].rhs * passes[i].pressure_change);
    // Linear system of equations for the weights of the differences to the last pass, solved with
    // Gaussian elimination. Differences that depend linearly on the others get the weight
    // zero.
    unsigned int const               last = n - 1;
    std::vector<std::vector<double>> matrix(last, std::vector<double>(last));
    std::vector<double>              rhs(last), diagonal(last), weights(n, 0.0);
    for(unsigned int i = 0; i < last; ++i)
    {
      for(unsigned int j = 0; j < last; ++j)
        matrix[i][j] =
          products[i][j] - products[i][last] - products[last][j] + products[last][last];
      rhs[i]      = products[last][last] - products[i][last];
      diagonal[i] = matrix[i][i];
    }

    std::vector<bool> is_used(last);
    for(unsigned int k = 0; k < last; ++k)
    {
      is_used[k] = matrix[k][k] > 1.e-10 * diagonal[k];
      if(not is_used[k])
        continue;
      for(unsigned int i = k + 1; i < last; ++i)
      {
        double const factor = matrix[i][k] / matrix[k][k];
        for(unsigned int j = k + 1; j < last; ++j)
          matrix[i][j] -= factor * matrix[k][j];
        rhs[i] -= factor * rhs[k];
      }
    }

    weights[last] = 1.0;
    for(unsigned int k = last; k-- > 0;)
    {
      if(not is_used[k])
        continue;
      double sum = rhs[k];
      for(unsigned int j = k + 1; j < last; ++j)
        sum -= matrix[k][j] * weights[j];
      weights[k] = sum / matrix[k][k];
      weights[last] -= weights[k];
    }
    return weights;
  }

  std::vector<Pass> passes;

  double residual         = 0.0;
  double initial_residual = 0.0;

  unsigned int       n_time_steps = 0;
  unsigned long long n_iterations = 0;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_DIVERGENCE_CORRECTION_ITERATIONS_H_ \
        */
