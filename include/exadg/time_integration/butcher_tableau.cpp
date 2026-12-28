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
#include <cmath>
#include <numeric>

// deal.II
#include <deal.II/base/exceptions.h>

// ExaDG
#include <exadg/time_integration/butcher_tableau.h>

namespace ExaDG
{
namespace
{
// tolerance for the conditions on the coefficients, which may be given with
// a limited number of digits
double constexpr tolerance = 1.e-10;

std::vector<double>
compute_row_sums(std::vector<std::vector<double>> const & A)
{
  std::vector<double> sums;
  for(auto const & row : A)
    sums.push_back(std::accumulate(row.begin(), row.end(), 0.0));
  return sums;
}
} // namespace

ButcherTableau::ButcherTableau(std::vector<std::vector<double>> const & A_in,
                               std::vector<double> const &              b_in,
                               std::vector<double> const &              c_in)
  : A(A_in), b(b_in), c(c_in)
{
  initialize();
}

ButcherTableau::ButcherTableau(std::vector<std::vector<double>> const & A_in,
                               std::vector<double> const &              b_in)
  : A(A_in), b(b_in), c(compute_row_sums(A_in))
{
  initialize();
}

ButcherTableau::ButcherTableau(RungeKuttaScheme const scheme)
{
  switch(scheme)
  {
    case RungeKuttaScheme::ExplicitEuler1:
      A = {{0.}};
      b = {1.};
      break;
    case RungeKuttaScheme::Heun2:
      A = {{0., 0.}, {1., 0.}};
      b = {0.5, 0.5};
      break;
    case RungeKuttaScheme::SSPRK3:
      A = {{0., 0., 0.}, {1., 0., 0.}, {0.25, 0.25, 0.}};
      b = {1. / 6., 1. / 6., 2. / 3.};
      break;
    case RungeKuttaScheme::ClassicalRK4:
      A = {{0., 0., 0., 0.}, {0.5, 0., 0., 0.}, {0., 0.5, 0., 0.}, {0., 0., 1., 0.}};
      b = {1. / 6., 1. / 3., 1. / 3., 1. / 6.};
      break;
    case RungeKuttaScheme::ImplicitEuler1:
      A = {{1.}};
      b = {1.};
      break;
    case RungeKuttaScheme::Trapezoidal2:
      A = {{0., 0.}, {0.5, 0.5}};
      b = {0.5, 0.5};
      break;
    case RungeKuttaScheme::SDIRK2:
    {
      double const gamma = 1. - 1. / std::sqrt(2.);
      A                  = {{gamma, 0.}, {1. - gamma, gamma}};
      b                  = {1. - gamma, gamma};
      break;
    }
    case RungeKuttaScheme::SDIRK3:
    {
      // root of gamma^3 - 3 gamma^2 + 3/2 gamma - 1/6 = 0
      double const gamma = 0.435866521508458999416;
      double const b_1   = -0.25 * (6. * gamma * gamma - 16. * gamma + 1.);
      double const b_2   = 0.25 * (6. * gamma * gamma - 20. * gamma + 5.);
      A                  = {{gamma, 0., 0.}, {0.5 * (1. - gamma), gamma, 0.}, {b_1, b_2, gamma}};
      b                  = {b_1, b_2, gamma};
      break;
    }
    case RungeKuttaScheme::RadauIIA3:
      A = {{5. / 12., -1. / 12.}, {0.75, 0.25}};
      b = {0.75, 0.25};
      break;
    case RungeKuttaScheme::RadauIIA5:
    {
      double const s = std::sqrt(6.);
      A              = {{(88. - 7. * s) / 360., (296. - 169. * s) / 1800., (-2. + 3. * s) / 225.},
           {(296. + 169. * s) / 1800., (88. + 7. * s) / 360., (-2. - 3. * s) / 225.},
           {(16. - s) / 36., (16. + s) / 36., 1. / 9.}};
      b              = A.back();
      break;
    }
    default:
      AssertThrow(false, dealii::ExcMessage("Runge-Kutta scheme is not implemented."));
  }

  c = compute_row_sums(A);

  initialize();
}

bool
ButcherTableau::is_stiffly_accurate() const
{
  for(unsigned int i = 0; i < n_stages(); ++i)
    if(std::abs(A.back()[i] - b[i]) > tolerance)
      return false;

  return true;
}

void
ButcherTableau::initialize()
{
  unsigned int const s = n_stages();

  AssertThrow(s > 0, dealii::ExcMessage("Butcher tableau: b has no entries."));
  AssertThrow(A.size() == s and c.size() == s,
              dealii::ExcMessage("Butcher tableau: A, b, and c need the same number of rows."));

  for(unsigned int i = 0; i < s; ++i)
    AssertThrow(A[i].size() == s,
                dealii::ExcMessage("Butcher tableau: row " + std::to_string(i) + " of A has " +
                                   std::to_string(A[i].size()) + " instead of " +
                                   std::to_string(s) + " entries."));

  std::vector<double> const row_sums = compute_row_sums(A);
  for(unsigned int i = 0; i < s; ++i)
    AssertThrow(std::abs(row_sums[i] - c[i]) < tolerance,
                dealii::ExcMessage("Butcher tableau: c_i has to be the sum of row i of A, which is "
                                   "not fulfilled for i = " +
                                   std::to_string(i) + " (rows are counted from 0)."));

  AssertThrow(std::abs(std::accumulate(b.begin(), b.end(), 0.0) - 1.0) < tolerance,
              dealii::ExcMessage("Butcher tableau: the sum of all b_i has to be 1."));

  type  = compute_type();
  order = compute_order();
}

ButcherTableauType
ButcherTableau::compute_type() const
{
  ButcherTableauType result = ButcherTableauType::Explicit;

  for(unsigned int i = 0; i < n_stages(); ++i)
  {
    for(unsigned int j = i + 1; j < n_stages(); ++j)
      if(A[i][j] != 0.0)
        return ButcherTableauType::FullyImplicit;

    if(A[i][i] != 0.0)
      result = ButcherTableauType::DiagonallyImplicit;
  }

  return result;
}

unsigned int
ButcherTableau::compute_order() const
{
  unsigned int const s = n_stages();

  auto const multiply_A = [&](std::vector<double> const & v) {
    std::vector<double> result(s, 0.0);
    for(unsigned int i = 0; i < s; ++i)
      for(unsigned int j = 0; j < s; ++j)
        result[i] += A[i][j] * v[j];
    return result;
  };

  // sum_i b_i u_i v_i == value
  auto const condition =
    [&](std::vector<double> const & u, std::vector<double> const & v, double const value) {
      double sum = 0.0;
      for(unsigned int i = 0; i < s; ++i)
        sum += b[i] * u[i] * v[i];
      return std::abs(sum - value) < tolerance;
    };

  std::vector<double> const one(s, 1.0);
  std::vector<double>       c2(s);
  for(unsigned int i = 0; i < s; ++i)
    c2[i] = c[i] * c[i];
  std::vector<double> const Ac = multiply_A(c);

  if(not condition(c, one, 1. / 2.))
    return 1;

  if(not(condition(c, c, 1. / 3.) and condition(Ac, one, 1. / 6.)))
    return 2;

  if(not(condition(c2, c, 1. / 4.) and condition(c, Ac, 1. / 8.) and
         condition(multiply_A(c2), one, 1. / 12.) and condition(multiply_A(Ac), one, 1. / 24.)))
    return 3;

  return 4;
}

} // namespace ExaDG
