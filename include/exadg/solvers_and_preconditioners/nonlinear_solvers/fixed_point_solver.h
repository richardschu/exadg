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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_NONLINEAR_SOLVERS_FIXED_POINT_SOLVER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_NONLINEAR_SOLVERS_FIXED_POINT_SOLVER_H_

// deal.II
#include <deal.II/base/conditional_ostream.h>

// ExaDG
#include <exadg/utilities/print_functions.h>
#include <exadg/utilities/timer_tree.h>

namespace ExaDG
{
namespace FixedPointSolver
{
enum class AccelerationMethod
{
  Undefined,
  FixedRelaxation,
  Aitken,
  IQN_ILS,
  IQN_IMVLS,
  Armijo,
  ArmijoAitken
};

struct Parameters
{
  Parameters()
    : acceleration_method(AccelerationMethod::Undefined),
      abs_tol(1.e-12),
      rel_tol(1.e-3),
      omega_init(0.1),
      omega_min(0.1),
      omega_max(2.0),
      reused_time_steps(0),
      max_iter(100),
      delay_acceleration(0),
      drop_tol_QR(1.0e-2),
      drop_tol_QR_max_norm(1.0e-6),
      armijo_vector_size(4),
      print_solver_info(true)
  {
  }

  void
  print(dealii::ConditionalOStream const & pcout) const
  {
    print_parameter(pcout, "Maximum number of iterations", max_iter);
    print_parameter(pcout, "Absolute solver tolerance", abs_tol);
    print_parameter(pcout, "Relative solver tolerance", rel_tol);
    print_parameter(pcout, "Initial relaxation parameter", omega_init);
    if(acceleration_method == AccelerationMethod::ArmijoAitken)
    {
      print_parameter(pcout, "Minimum relaxation parameter", omega_min);
      print_parameter(pcout, "Maximum relaxation parameter", omega_max);
    }
    print_parameter(pcout, "Reused time steps", reused_time_steps);
    print_parameter(pcout, "Acceleration method", acceleration_method);
    print_parameter(pcout, "Delay acceleration", delay_acceleration);
    print_parameter(pcout, "QR decomposition tolerance", drop_tol_QR);
    print_parameter(pcout, "QR decomposition tolerance max. norm", drop_tol_QR_max_norm);
    print_parameter(pcout, "Armijo vector size", armijo_vector_size);
  }

  AccelerationMethod acceleration_method;
  double             abs_tol;
  double             rel_tol;
  double             omega_init;
  // Bounds of the Aitken relaxation parameter in `ArmijoAitken`.
  double       omega_min;
  double       omega_max;
  unsigned int reused_time_steps;
  unsigned int max_iter;
  unsigned int delay_acceleration;
  double       drop_tol_QR;
  double       drop_tol_QR_max_norm;
  unsigned int armijo_vector_size;
  bool         print_solver_info;
};

/**
 * Class implementing a fixed-point iteration with various acceleration methods. The actual
 * (single!) fixed-point iteration is performed in the provided lambda function
 * `lambda_fixed_point_iteration` which is called in each iteration of the fixed-point scheme. The
 * class itself only handles the fixed-point scheme including acceleration methods, but does not
 * know anything about the actual problem to be solved.
 */
template<typename Number, typename VectorType>
class FixedPointSolver
{
public:
  FixedPointSolver(Parameters const &           parameters,
                   dealii::ConditionalOStream & pcout,
                   std::shared_ptr<TimerTree> & timer_tree);

  /**
   * Solve function which requires lambda functions to manipulate data likely stored in operators
   * `lambda_set_up_vector`         set up a zero vector identical to the iterate
   * `lambda_get_iterate`           copy the iterate vector data into the provided vector
   * `lambda_set_iterate`           copy the data of the provided vector into the iterate vector
   * `lambda_fixed_point_iteration` perform a single fixed point iteration
   * `lambda_check_convergence`     check convergence of the fixed point scheme
   * `lambda_residual_scaling`      optional positive factor the residual of the last evaluation is
   *                                divided by in the Aitken update and the Armijo criterion of
   *                                `Armijo` and `ArmijoAitken` (default: 1)
   * `lambda_notify_rejection`      optional, called with `true` before `lambda_set_iterate` if
   *                                `Armijo` or `ArmijoAitken` rejected the last step and with
   *                                `false` otherwise
   * The parameter `force_relaxation` forces the relaxation step, even if the new iterate
   * `x_tilde = fixed_point_iteration(x_old)` fulfills the convergence criterion. This option is
   * introduced for a warm start of two separate `FixedPointSolver`s solving the same problem.
   */
  unsigned int
  solve(std::function<void(VectorType &)> const &                     lambda_set_up_vector,
        std::function<void(VectorType &, unsigned int const)> const & lambda_get_iterate,
        std::function<void(VectorType const &)> const &               lambda_set_iterate,
        std::function<void(VectorType &, VectorType const &, unsigned int const)> const &
                                                        lambda_fixed_point_iteration,
        std::function<bool(VectorType const &)> const & lambda_check_convergence,
        bool const                                      force_relaxation        = false,
        std::function<double()> const &                 lambda_residual_scaling = {},
        std::function<void(bool const)> const &         lambda_notify_rejection = {});

  /**
   * Enable or disable printing the solver info in subsequent calls to `solve()`, e.g., to print
   * only in certain time steps.
   */
  void
  set_print_solver_info(bool const print_solver_info);

private:
  void
  print_solver_info_header(unsigned int const iteration) const;

  void
  print_solver_info_converged(unsigned int const iteration) const;

  Parameters                 parameters;
  dealii::ConditionalOStream pcout;
  std::shared_ptr<TimerTree> timer_tree;

  // Persistent storage and initialization flag required for quasi-Newton methods.
  bool                                                  iqn_initial_call;
  std::vector<std::shared_ptr<std::vector<VectorType>>> D_history, R_history, Z_history;
};

} // namespace FixedPointSolver
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_NONLINEAR_SOLVERS_FIXED_POINT_SOLVER_H_ */
