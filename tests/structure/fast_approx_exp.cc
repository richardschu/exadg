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

/*
 * Accuracy of fast_approx_exp() in double precision, used for the
 * exponential strain energy of the fibrous tissue. The test prints the
 * maximal relative error to std::exp() on [-20, 20] and the relative jump
 * where x / ln(2) is an integer, the end points of the polynomial on the
 * fractional part. Newton's method needs a continuous residual, so both have
 * to be far below the tolerances of the nonlinear solver.
 */

// C/C++
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

// ExaDG
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>

namespace
{
double
fast_exp(double const x)
{
  return ExaDG::Structure::fast_approx_exp<double>(dealii::make_vectorized_array<double>(x))[0];
}
} // namespace

int
main()
{
  double max_error = 0.0;
  for(unsigned int i = 0; i <= 400000; ++i)
  {
    double const x = -20.0 + 1.0e-4 * i;
    max_error      = std::max(max_error, std::abs(fast_exp(x) / std::exp(x) - 1.0));
  }

  double max_jump = 0.0;
  for(int k = -20; k <= 20; ++k)
  {
    double const x     = k * std::log(2.0);
    double const left  = fast_exp(std::nextafter(x, -std::numeric_limits<double>::infinity()));
    double const right = fast_exp(std::nextafter(x, std::numeric_limits<double>::infinity()));
    max_jump           = std::max(max_jump, std::abs(right / left - 1.0));
  }

  std::cout << "Relative error below 1e-9: " << (max_error < 1.0e-9 ? "ok" : "failed") << std::endl
            << "Relative jump below 1e-9:  " << (max_jump < 1.0e-9 ? "ok" : "failed") << std::endl;

  return 0;
}
