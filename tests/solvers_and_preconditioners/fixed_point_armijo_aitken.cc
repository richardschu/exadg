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
 * FixedPointSolver with `ArmijoAitken` on the scalar affine map
 * G(x) = j x + b with the fixed point x* = b / (1 - j). The test records the
 * evaluation points and checks
 *
 *  1) the relaxed update x_1 = x_0 + omega_init (G(x_0) - x_0) and
 *     convergence to x*,
 *  2) the Aitken factor is bounded by omega_max: for j = 0.9, Aitken yields
 *     1 / (1 - j) = 10,
 *  3) a step increasing the residual is rejected and halved from the last
 *     accepted point, and the Aitken factor uses the step taken,
 *  4) a residual increase between evaluations with different residual
 *     scaling, e.g., of different load factors, is accepted,
 *  5) an evaluation that throws rejects the last step likewise.
 */

// C/C++
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/fixed_point_solver.h>

namespace ExaDG
{
namespace
{
using VectorType = dealii::LinearAlgebra::distributed::Vector<double>;

struct Result
{
  std::vector<double> evaluation_points;
  std::vector<bool>   rejections;
  double              solution = 0.0;
};

// Solve x = G(x) = j x + b from x_0 = 0. The evaluation throws for x larger
// than `x_max` and the residual is divided by `scaling(i)` in evaluation i.
Result
solve(double const                                    j,
      double const                                    b,
      double const                                    omega_init,
      double const                                    x_max,
      std::function<double(unsigned int const)> const scaling)
{
  FixedPointSolver::Parameters parameters;
  parameters.acceleration_method = FixedPointSolver::AccelerationMethod::ArmijoAitken;
  parameters.omega_init          = omega_init;
  parameters.omega_min           = 0.1;
  parameters.omega_max           = 2.0;
  parameters.max_iter            = 200;
  parameters.armijo_vector_size  = 4;
  parameters.print_solver_info   = false;

  dealii::ConditionalOStream pcout(std::cout, false);
  std::shared_ptr<TimerTree> timer_tree = std::make_shared<TimerTree>();

  FixedPointSolver::FixedPointSolver<double, VectorType> solver(parameters, pcout, timer_tree);

  Result       result;
  VectorType   iterate(1);
  unsigned int n_evaluations = 0;

  auto const lambda_set_up_vector = [&](VectorType & vector) { vector.reinit(1); };

  auto const lambda_get_iterate = [&](VectorType & vector, unsigned int const) {
    vector = iterate;
  };

  auto const lambda_set_iterate = [&](VectorType const & vector) { iterate = vector; };

  auto const lambda_fixed_point_iteration =
    [&](VectorType & dst, VectorType const & src, unsigned int const) {
      double const x = src[0];
      result.evaluation_points.push_back(x);
      ++n_evaluations;
      if(x > x_max)
        throw std::runtime_error("evaluation failed");
      dst[0] = j * x + b;
    };

  auto const lambda_check_convergence = [&](VectorType const & residual) {
    return std::abs(residual[0]) < 1.0e-12;
  };

  auto const lambda_residual_scaling = [&]() { return scaling(n_evaluations - 1); };

  auto const lambda_notify_rejection = [&](bool const rejected) {
    result.rejections.push_back(rejected);
  };

  solver.solve(lambda_set_up_vector,
               lambda_get_iterate,
               lambda_set_iterate,
               lambda_fixed_point_iteration,
               lambda_check_convergence,
               false /* force_relaxation */,
               lambda_residual_scaling,
               lambda_notify_rejection);

  result.solution = iterate[0];

  return result;
}

void
check(std::string const & label, bool const passed)
{
  std::cout << "  " << std::left << std::setw(56) << label << (passed ? "ok" : "FAILED")
            << std::endl;
}

bool
close(double const a, double const b)
{
  return std::abs(a - b) < 1.0e-10 * (1.0 + std::abs(b));
}

bool
evaluated(Result const & result, unsigned int const i, double const x)
{
  return result.evaluation_points.size() > i and close(result.evaluation_points[i], x);
}

bool
rejected(Result const & result, unsigned int const i)
{
  return result.rejections.size() > i and result.rejections[i];
}

bool
no_rejection(Result const & result)
{
  for(bool const r : result.rejections)
    if(r)
      return false;
  return true;
}

void
run()
{
  auto const   unit_scaling = [](unsigned int const) { return 1.0; };
  double const huge         = 1.0e30;

  {
    // x* = 2, r_0 = 2, x_1 = 0.6
    std::cout << "Relaxed update:" << std::endl;
    Result const result = solve(0.0, 2.0, 0.3, huge, unit_scaling);
    check("x_1 = x_0 + omega_init r_0", evaluated(result, 1, 0.6));
    check("converged to x*", close(result.solution, 2.0));
    check("no rejection", no_rejection(result));
  }

  {
    // j = 0.9, b = 1: x* = 10, r_0 = 1, x_1 = 0.5, r_1 = 0.95, Aitken yields
    // omega = 10, bounded to 2: x_2 = 0.5 + 2 * 0.95 = 2.4
    std::cout << "Bounded Aitken factor:" << std::endl;
    Result const result = solve(0.9, 1.0, 0.5, huge, unit_scaling);
    check("x_2 = x_1 + omega_max r_1", evaluated(result, 2, 2.4));
    check("converged to x*", close(result.solution, 10.0));
  }

  {
    // j = -0.9, b = 1.9: x* = 1, r_0 = 1.9, x_1 = 3.61, r_1 = -4.959 rejected,
    // x_2 = 0 + 0.5 * 1.9 * 1.9 = 1.805, r_2 = -1.5295 accepted, Aitken with
    // the step taken 0.95 yields the exact factor 1 / 1.9: x_3 = x* = 1
    std::cout << "Rejection of a residual increase:" << std::endl;
    Result const result = solve(-0.9, 1.9, 1.9, huge, unit_scaling);
    check("step 1 rejected", rejected(result, 1));
    check("x_2 = x_0 + omega_init / 2 r_0", evaluated(result, 2, 1.805));
    check("step 2 accepted", result.rejections.size() > 2 and not(result.rejections[2]));
    check("x_3 = x* with the Aitken factor of the step taken", evaluated(result, 3, 1.0));
  }

  {
    // as above, but the residual scaling changes between the evaluations
    std::cout << "Residual increase with changed scaling:" << std::endl;
    auto const   scaling = [](unsigned int const i) { return 1.0 + i; };
    Result const result  = solve(-0.9, 1.9, 1.9, huge, scaling);
    check("step 1 accepted", result.rejections.size() > 1 and not(result.rejections[1]));
    check("converged to x*", close(result.solution, 1.0));
  }

  {
    // j = 0, b = 1: x* = 1, x_1 = 1.9 fails, x_2 = 0.95
    std::cout << "Rejection of a failed evaluation:" << std::endl;
    Result const result = solve(0.0, 1.0, 1.9, 1.5, unit_scaling);
    check("x_1 = x_0 + omega_init r_0 evaluated", evaluated(result, 1, 1.9));
    check("step 1 rejected", rejected(result, 1));
    check("x_2 = x_0 + omega_init / 2 r_0", evaluated(result, 2, 0.95));
    check("converged to x*", close(result.solution, 1.0));
  }
}

} // namespace
} // namespace ExaDG

int
main(int argc, char * argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  ExaDG::run();

  return 0;
}
