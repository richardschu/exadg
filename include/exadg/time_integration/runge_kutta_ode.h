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

#ifndef EXADG_TIME_INTEGRATION_RUNGE_KUTTA_ODE_H_
#define EXADG_TIME_INTEGRATION_RUNGE_KUTTA_ODE_H_

// C/C++
#include <memory>
#include <vector>

// deal.II
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

// ExaDG
#include <exadg/time_integration/butcher_tableau.h>

namespace ExaDG
{
/*
 * System of ordinary differential equations y' = f(t, y) of moderate size that
 * is not distributed, e.g. a network of reduced-order models.
 */
class ODESystem
{
public:
  using VectorType = dealii::Vector<double>;

  struct MatrixEntry
  {
    unsigned int row;
    unsigned int column;
    double       value;
  };

  virtual ~ODESystem() = default;

  virtual unsigned int
  size() const = 0;

  virtual void
  evaluate(VectorType & f, VectorType const & y, double const time) const = 0;

  /*
   * Non-zero entries of the Jacobian df/dy. Entries given several times are
   * added. By default, the Jacobian is computed by finite differences, which
   * needs one evaluation of f per unknown.
   */
  virtual void
  compute_jacobian(std::vector<MatrixEntry> & jacobian,
                   VectorType const &         y,
                   double const               time) const;

  /*
   * True if f is a linear function of y and compute_jacobian() is exact.
   * Newton's method then needs only one iteration.
   */
  virtual bool
  is_linear() const
  {
    return false;
  }

  /*
   * Typical magnitude of the unknowns, which may have different units. Used for
   * the tolerance of Newton's method and for finite differences.
   */
  virtual double
  get_scale(unsigned int const i) const
  {
    (void)i;
    return 1.0;
  }

  /*
   * Estimate of the largest stable time step size of an explicit scheme for a
   * CFL number of 1. By default, there is no limit.
   */
  virtual double
  get_max_time_step_size(VectorType const & y, double const time) const;
};

struct RungeKuttaData
{
  // Fraction of ODESystem::get_max_time_step_size() used by explicit schemes
  double cfl = 0.5;

  // Lower limit for the number of sub-steps
  unsigned int min_n_sub_steps = 1;

  // Upper limit for the number of sub-steps, an error is thrown if more
  // sub-steps are needed
  unsigned int max_n_sub_steps = 100000;

  // Newton's method of implicit schemes: tolerance relative to the magnitude
  // and to ODESystem::get_scale() of each unknown
  double       newton_tolerance = 1.e-10;
  unsigned int newton_max_iter  = 50;
};

/*
 * Runge-Kutta scheme for an ODESystem. A scheme has no memory of previous time
 * steps, i.e. a time step can be repeated with another right-hand side.
 */
class RungeKuttaBase
{
public:
  using VectorType = ODESystem::VectorType;

  RungeKuttaBase(ButcherTableau const & tableau, RungeKuttaData const & data);

  virtual ~RungeKuttaBase() = default;

  /*
   * Number of sub-steps of equal size that are needed to advance the solution
   * from time_start to time_end. It depends on the solution y. Use the same number
   * if the results of several solutions are compared, e.g. to compute a
   * derivative by finite differences.
   */
  virtual unsigned int
  compute_n_sub_steps(ODESystem const &  ode,
                      VectorType const & y,
                      double const       time_start,
                      double const       time_end) const;

  /*
   * Advances the solution y from time_start to time_end.
   */
  void
  advance(ODESystem const &  ode,
          VectorType &       y,
          double const       time_start,
          double const       time_end,
          unsigned int const n_sub_steps);

  void
  advance(ODESystem const & ode, VectorType & y, double const time_start, double const time_end);

  ButcherTableau const &
  get_tableau() const
  {
    return tableau;
  }

protected:
  /*
   * Computes the stage derivatives k_i of one time step.
   */
  virtual void
  compute_stages(ODESystem const &  ode,
                 VectorType const & y,
                 double const       time,
                 double const       time_step_size) = 0;

  /*
   * Argument of f in stage i: dst = y + dt sum_{j < n_stages} a_ij k_j
   */
  void
  compute_stage_solution(VectorType &       dst,
                         VectorType const & y,
                         double const       time_step_size,
                         unsigned int const i,
                         unsigned int const n_stages) const;

  ButcherTableau const tableau;
  RungeKuttaData const data;

  std::vector<VectorType> k;

  VectorType stage_solution;
};

class ExplicitRungeKutta : public RungeKuttaBase
{
public:
  ExplicitRungeKutta(ButcherTableau const & tableau, RungeKuttaData const & data);

  unsigned int
  compute_n_sub_steps(ODESystem const &  ode,
                      VectorType const & y,
                      double const       time_start,
                      double const       time_end) const final;

private:
  void
  compute_stages(ODESystem const &  ode,
                 VectorType const & y,
                 double const       time,
                 double const       time_step_size) final;
};

/*
 * Diagonally implicit schemes solve for one stage after the other, fully
 * implicit schemes for all stages at once. The nonlinear systems
 *
 *   k_i - f(t + c_i dt, y + dt sum_j a_ij k_j) = 0
 *
 * are solved by Newton's method. The Jacobian of f is evaluated once per time
 * step and evaluated again only if Newton's method converges slowly.
 */
class ImplicitRungeKutta : public RungeKuttaBase
{
public:
  ImplicitRungeKutta(ButcherTableau const & tableau, RungeKuttaData const & data);

  /*
   * Average number of Newton iterations per nonlinear system and total number
   * of factorizations since the construction.
   */
  double
  get_average_newton_iterations() const;

  unsigned int
  get_n_factorizations() const
  {
    return n_factorizations;
  }

private:
  void
  compute_stages(ODESystem const &  ode,
                 VectorType const & y,
                 double const       time,
                 double const       time_step_size) final;

  /*
   * Solves for the coupled stages first, ..., first + n - 1.
   */
  void
  solve_stages(ODESystem const &  ode,
               VectorType const & y,
               double const       time,
               double const       time_step_size,
               unsigned int const first,
               unsigned int const n);

  /*
   * Factorizes the matrix I - dt A x J with the Jacobian J at (time, y) and the
   * rows and columns first, ..., first + n - 1 of A.
   */
  void
  factorize(ODESystem const &  ode,
            VectorType const & y,
            double const       time,
            double const       time_step_size,
            unsigned int const first,
            unsigned int const n);

  std::vector<ODESystem::MatrixEntry> jacobian;
  dealii::SparsityPattern             sparsity_pattern;
  dealii::SparseMatrix<double>        matrix;

  std::unique_ptr<dealii::SparseDirectUMFPACK> direct_solver;

  // product of time step size and diagonal entry of A for which the matrix has
  // been factorized in the current time step, zero if there is none
  double factorized_dt_a = 0.0;

  unsigned int n_newton_iterations = 0;
  unsigned int n_nonlinear_systems = 0;
  unsigned int n_factorizations    = 0;
};

/*
 * Creates an explicit or an implicit scheme depending on the Butcher tableau.
 */
std::shared_ptr<RungeKuttaBase>
create_runge_kutta(ButcherTableau const & tableau, RungeKuttaData const & data = RungeKuttaData());

} // namespace ExaDG

#endif /* EXADG_TIME_INTEGRATION_RUNGE_KUTTA_ODE_H_ */
