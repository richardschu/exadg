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

#ifndef EXADG_TIME_INTEGRATION_BUTCHER_TABLEAU_H_
#define EXADG_TIME_INTEGRATION_BUTCHER_TABLEAU_H_

// C/C++
#include <vector>

namespace ExaDG
{
/*
 * Runge-Kutta schemes with a predefined Butcher tableau. The number is the
 * order of accuracy.
 */
enum class RungeKuttaScheme
{
  // explicit
  ExplicitEuler1,
  Heun2,
  SSPRK3,
  ClassicalRK4,
  // diagonally implicit
  ImplicitEuler1,
  Trapezoidal2,
  SDIRK2,
  SDIRK3,
  // fully implicit
  RadauIIA3,
  RadauIIA5
};

enum class ButcherTableauType
{
  Explicit,
  DiagonallyImplicit,
  FullyImplicit
};

/*
 * Butcher tableau of a Runge-Kutta scheme with s stages
 *
 *   c | A
 *  -------
 *     | b^T
 *
 *   k_i     = f(t_n + c_i dt, y_n + dt sum_j a_ij k_j) ,  i = 1, ..., s ,
 *   y_{n+1} = y_n + dt sum_i b_i k_i .
 *
 * The constructor checks the dimensions, the consistency conditions
 * sum_i b_i = 1 and c_i = sum_j a_ij, and determines the type and the order of
 * the scheme.
 */
class ButcherTableau
{
public:
  ButcherTableau(std::vector<std::vector<double>> const & A,
                 std::vector<double> const &              b,
                 std::vector<double> const &              c);

  /*
   * The coefficients c_i = sum_j a_ij are computed.
   */
  ButcherTableau(std::vector<std::vector<double>> const & A, std::vector<double> const & b);

  explicit ButcherTableau(RungeKuttaScheme const scheme);

  unsigned int
  n_stages() const
  {
    return b.size();
  }

  double
  get_a(unsigned int const i, unsigned int const j) const
  {
    return A[i][j];
  }

  double
  get_b(unsigned int const i) const
  {
    return b[i];
  }

  double
  get_c(unsigned int const i) const
  {
    return c[i];
  }

  ButcherTableauType
  get_type() const
  {
    return type;
  }

  bool
  is_explicit() const
  {
    return type == ButcherTableauType::Explicit;
  }

  /*
   * Order of accuracy according to the order conditions up to order 4, i.e.
   * the result is 4 for schemes of order 4 and higher.
   */
  unsigned int
  get_order() const
  {
    return order;
  }

  /*
   * The last stage is the solution at the end of the time step. Implicit
   * schemes with this property and a regular matrix A damp stiff components.
   */
  bool
  is_stiffly_accurate() const;

private:
  void
  initialize();

  ButcherTableauType
  compute_type() const;

  unsigned int
  compute_order() const;

  std::vector<std::vector<double>> A;
  std::vector<double>              b;
  std::vector<double>              c;

  ButcherTableauType type;
  unsigned int       order;
};

} // namespace ExaDG

#endif /* EXADG_TIME_INTEGRATION_BUTCHER_TABLEAU_H_ */
