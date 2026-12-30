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
#include <functional>
#include <vector>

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
 * are affine functions of c for a given transport velocity and viscosity. The next pass uses c + r,
 * where c and r are linear combinations of all passes such that r is minimal. This is the principle
 * of the GMRES method. The update is measured by the energy norm of the pressure that it causes.
 * The L2 norm of the divergence would be dominated by few small cells, and would increase the error
 * of the pressure in the rest of the domain.
 */
template<typename VectorType>
class DivergenceCorrectionIterations
{
public:
  typedef typename VectorType::value_type Number;

  /*
   * `do_sub_steps` computes the solution for the current correction. `compute_update` computes the
   * update of the correction, the update tested with the shape functions of the pressure, and an
   * approximate solution of the pressure Poisson equation with the latter as right-hand side.
   *
   * The solution is the one of the last pass. `correction` is the one for the next time step.
   */
  static void
  solve(VectorType &                                                          correction,
        unsigned int const                                                    n_additional_passes,
        std::function<void(unsigned int const)> const &                       do_sub_steps,
        std::function<void(VectorType &, VectorType &, VectorType &)> const & compute_update)
  {
    std::vector<Pass> passes;

    for(unsigned int i = 0; i <= n_additional_passes; ++i)
    {
      do_sub_steps(i);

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
    }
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
};

} // namespace IncNS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_DIVERGENCE_CORRECTION_ITERATIONS_H_ \
        */
