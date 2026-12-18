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

#include <exadg/structure/postprocessor/postprocessor.h>
#include <exadg/structure/spatial_discretization/interface.h>
#include <exadg/structure/time_integration/driver_inverse_analysis.h>
#include <exadg/structure/user_interface/parameters.h>
#include <exadg/utilities/print_solver_results.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
DriverInverseAnalysis<dim, Number>::DriverInverseAnalysis(
  std::shared_ptr<Interface::Operator<Number>> operator_in,
  std::shared_ptr<PostProcessor<dim, Number>>  postprocessor_in,
  Parameters const &                           param_in,
  MPI_Comm const &                             mpi_comm_in,
  bool const                                   is_test_in)
  : pde_operator(operator_in),
    postprocessor(postprocessor_in),
    param(param_in),
    mpi_comm(mpi_comm_in),
    is_test(is_test_in),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm_in) == 0),
    last_load_increment(param.load_increment),
    step_number(1),
    inverse_analysis_solver_parameters(param.inverse_analysis_solver_parameters),
    timer_tree(new TimerTree()),
    timer_tree_fixed_point_solver_ramp(new TimerTree()),
    timer_tree_fixed_point_solver_final(new TimerTree()),
    iterations({0, {0, 0}})
{
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::setup()
{
  AssertThrow(param.large_deformation,
              dealii::ExcMessage("DriverInverseAnalysis makes only sense for nonlinear problems. "
                                 "For linear problems, use DriverSteady instead."));

  // initialize global solution vectors (allocation)
  initialize_vectors();

  // initialize solution by interpolation of initial data
  initialize_solution();
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::solve()
{
  dealii::Timer timer;
  timer.restart();

  postprocessing(true /* errors_only */, false /* export_configuration */);

  do_solve();

  postprocessing(false /* errors_only */, true /* export_configuration */);

  timer_tree->insert({"DriverInverseAnalysis"}, timer.wall_time());
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::print_iterations() const
{
  std::vector<std::string> names;
  std::vector<double>      iterations_avg;

  if(param.large_deformation)
  {
    names = {"Nonlinear iterations",
             "Linear iterations (accumulated)",
             "Linear iterations (per nonlinear it.)"};

    iterations_avg.resize(3);
    iterations_avg[0] =
      (double)std::get<0>(iterations.second) / std::max(1., (double)iterations.first);
    iterations_avg[1] =
      (double)std::get<1>(iterations.second) / std::max(1., (double)iterations.first);
    if(iterations_avg[0] > std::numeric_limits<double>::min())
      iterations_avg[2] = iterations_avg[1] / iterations_avg[0];
    else
      iterations_avg[2] = iterations_avg[1];
  }
  else // linear
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented."));
  }

  print_list_of_iterations(pcout, names, iterations_avg);
}

template<int dim, typename Number>
std::shared_ptr<TimerTree>
DriverInverseAnalysis<dim, Number>::get_timings() const
{
  return timer_tree;
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::set_external_force(
  std::function<void(VectorType &)> const & assemble_force)
{
  assemble_external_force = assemble_force;
}

template<int dim, typename Number>
dealii::LinearAlgebra::distributed::Vector<Number> const &
DriverInverseAnalysis<dim, Number>::get_displacement() const
{
  return solution;
}

template<int dim, typename Number>
unsigned int
DriverInverseAnalysis<dim, Number>::get_number_of_fixed_point_iterations() const
{
  return iterations.first;
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::update_fiber_directions(VectorType const & displacement) const
{
  if(param.inverse_analysis_pull_back_fiber_directions)
    pde_operator->update_material_fiber_directions(displacement);
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::do_solve()
{
  dealii::Timer timer;
  timer.restart();

  pcout << std::endl << "Solving inverse problem ..." << std::endl << std::flush;

  // perform time loop
  double load_factor    = 0.0;
  double load_increment = param.load_increment;
  // Step 0 is a pre step with a smaller load factor in order to make solving
  // step 1 easier.
  step_number = 0;
  // In the first load step, we can not extrapolate the solution, so we solve
  // the problem for a much smaller load factor and afterwards extrapolate the
  // solution to the actual load factor in order to solve the first load step.
  double const reduction_load_factor_step_0 = 0.01;
  if(step_number == 0)
    load_increment *= reduction_load_factor_step_0;

  // Define lambda functions for fixed-point iteration. Note that these lambda
  // functions receive their arguments by reference.
  auto const lambda_set_up_vector = [&](VectorType & vector) {
    pde_operator->initialize_dof_vector(vector);
  };

  // Predictor in the ramp phase: the iterates set at the load factors
  // `load_factor_current` and `load_factor_previous` are extrapolated linearly
  // to the load factor of the next evaluation. The reference configuration is
  // moved with the extrapolated iterate, such that the residual of the next
  // evaluation measures the error of the predicted iterate. An iterate set
  // after a rejected step replaces the current one and keeps its load factor.
  VectorType iterate_current, iterate_previous;
  pde_operator->initialize_dof_vector(iterate_current);
  pde_operator->initialize_dof_vector(iterate_previous);
  iterate_current = solution;

  double load_factor_current   = 0.0;
  double load_factor_previous  = 0.0;
  bool   has_previous_iterate  = false;
  double load_factor_evaluated = 0.0;
  bool   last_step_rejected    = false;

  // The last iterate evaluated successfully and the iterate of a failed
  // evaluation, to restart the final phase after a failed evaluation.
  VectorType iterate_evaluated, iterate_failed;
  pde_operator->initialize_dof_vector(iterate_evaluated);
  pde_operator->initialize_dof_vector(iterate_failed);
  bool has_iterate_evaluated = false;
  bool evaluation_failed     = false;

  auto const extrapolation_factor = [&]() {
    double const load_factor_next = load_factor + load_increment;
    if(param.use_extrapolation_continuation and has_previous_iterate and not(last_step_rejected) and
       load_factor_current - load_factor_previous > eps_load_factor and
       load_factor_next > load_factor_current + eps_load_factor)
    {
      return (load_factor_next - load_factor_current) /
             (load_factor_current - load_factor_previous);
    }
    return 0.0;
  };

  auto const move_reference_configuration = [&](VectorType const & vector) {
    // set linearization vector
    solution = vector;

    // move domain to the desired position
    solution *= -1.0;
    pde_operator->shift_reference_configuration(solution);
    solution *= -1.0;

    // The iterate maps the shifted reference configuration to the
    // configuration the inverse problem is solved for, in which the fiber
    // directions are given.
    update_fiber_directions(solution);
  };

  auto const lambda_get_iterate = [&](VectorType & vector, unsigned int const iteration_counter) {
    (void)iteration_counter;

    double const factor = extrapolation_factor();
    last_step_rejected  = false;
    if(factor > 0.0)
    {
      vector = iterate_current;
      vector.add(factor, iterate_current, -factor, iterate_previous);
      move_reference_configuration(vector);
    }
    else
    {
      vector = solution;
    }
  };

  auto const lambda_notify_rejection = [&](bool const rejected) { last_step_rejected = rejected; };

  auto const lambda_set_iterate = [&](VectorType const & vector) {
    if(not(last_step_rejected))
    {
      iterate_previous     = iterate_current;
      load_factor_previous = load_factor_current;
      load_factor_current  = load_factor_evaluated;
      has_previous_iterate = true;
    }
    iterate_current = vector;

    // The reference configuration is moved in `lambda_get_iterate()` if the
    // iterate is extrapolated. The iterate set after a rejected step is not
    // extrapolated, since the extrapolation might have caused the rejection.
    if(extrapolation_factor() > 0.0)
      solution = vector;
    else
      move_reference_configuration(vector);
  };

  // The residual grows with the load in the ramp phase, hence the Aitken
  // update and the Armijo criterion use the residual divided by the load
  // factor of the evaluation.
  auto const lambda_residual_scaling = [&]() { return load_factor_evaluated; };

  auto const lambda_fixed_point_iteration = [&](VectorType &       dst,
                                                VectorType const & src,
                                                unsigned int const iteration_counter) {
    (void)iteration_counter;

    // Single fixed point iteration including recovery
    std::tuple<unsigned int, unsigned int> iter;

    // update linearization vector
    solution = src;

    bool const update_preconditioner =
      param.update_preconditioner and
      ((this->step_number - 1) % param.update_preconditioner_every_time_steps == 0);

    // compute displacement for current load factor, catch non-converging load
    // step
    bool         success                = false;
    unsigned int retry_counter          = 0;
    double const load_increment_initial = load_increment;
    while(not(success) and retry_counter <= param.inverse_analysis_max_retries_per_step)
    {
      try
      {
        iter    = solve_step(solution, load_factor + load_increment, update_preconditioner);
        success = true;
      }
      catch(std::exception & exc)
      {
        pcout << "  Exception thrown when solving the current load step:" << std::endl
              << std::endl
              << "  " << exc.what() << std::endl
              << std::flush;

        // undo changes in solution vector
        solution = src;
        ++retry_counter;

        // A retry with the same load would fail again, hence stop if the load
        // is fully applied already.
        if(load_increment < eps_load_factor)
          break;

        // reduce load increment in factors of 2 until the current step can be
        // solved successfully
        load_increment *= 0.5;
        pcout << std::endl
              << "  Could not solve non-linear problem. Reduce load increment to " << load_increment
              << "." << std::endl
              << std::flush;
      }
      catch(...)
      {
        AssertThrow(false,
                    dealii::ExcMessage("Unknown exception thrown within current load step solve."));
      }
    }

    // The caller might retry with a different iterate and the same load.
    if(not(success))
    {
      load_increment    = load_increment_initial;
      iterate_failed    = src;
      evaluation_failed = true;
    }

    AssertThrow(success,
                dealii::ExcMessage(
                  std::string("Could not solve load step in inverse problem within ") +
                  std::to_string(retry_counter) + std::string(" tries.")));

    // copy solution vector to output
    dst = solution;

    iterate_evaluated     = src;
    has_iterate_evaluated = true;

    // load factor of this evaluation
    load_factor_evaluated = std::min(load_factor + load_increment, 1.0);

    // The solution was adapted in the call to `solve_step()`, so the domain
    // position is out of sync. However, we do not solve the problem before
    // `lambda_set_iterate()` is called within the fixed point solver. In case
    // the implementation is changed, we need to update the domain.
    bool constexpr force_domain_update = false;
    if(force_domain_update)
    {
      solution *= -1.0;
      pde_operator->shift_reference_configuration(solution);
      solution *= -1.0;
    }

    // calculate increment in solution to be used in initial guess extrapolation
    displacement_increment = solution;
    displacement_increment.add(-1.0, src);

    // copy iteration counts for postprocessing
    iterations.first += 1;
    std::get<0>(iterations.second) += std::get<0>(iter);
    std::get<1>(iterations.second) += std::get<1>(iter);

    // Load step control: prepare for next fixed point iteration; initial ramp
    // followed by constant
    if(load_factor + load_increment >= 1.0 - eps_load_factor)
    {
      load_factor    = 1.0;
      load_increment = 0.0;
    }
    else
    {
      // increment load factor
      last_load_increment = load_increment;
      load_factor += load_increment;

      // re-init increment for next load step
      if(step_number == 0)
        load_increment = param.load_increment - last_load_increment;
      else
        load_increment = param.load_increment;

      // make sure to hit maximum load exactly
      if(load_factor + load_increment >= 1.0)
        load_increment = 1.0 - load_factor;
    }

    // finally, increment step number
    ++step_number;
  };

  auto const lambda_check_convergence = [&](VectorType const & residual) {
    // Check if the update and definition of the residual is consistent.
    displacement_increment -= residual;
    AssertThrow(displacement_increment.l2_norm() < 1e-18,
                dealii::ExcMessage("Update error: displacement increment "
                                   "has to be equal to residual."));
    displacement_increment = residual;

    return check_convergence(residual, solution, step_number, load_factor);
  };

  auto const lambda_check_load_applied = [&](VectorType const & residual) {
    // Check if the load was fully applied in the last evaluation, such that
    // the ramp phase includes the first evaluation with the full load; this
    // does *not* check the residual!
    (void)residual;

    return load_factor_evaluated >= 1.0 - eps_load_factor;
  };

  // Set up and execute fixed-point solver. Since we call `do_solve()` only
  // once, there is no need to setup the `FixedPointSolver` in the constructor
  // to track history over calls.
  if(param.inverse_analysis_use_separate_ramp_solver)
  {
    pcout << std::endl << "... executing loading phase ..." << std::endl;

    // The ramping phase utilizes a different acceleration method.
    FixedPointSolver::Parameters solver_param = param.inverse_analysis_solver_parameters;
    solver_param.acceleration_method          = param.inverse_analysis_acceleration_method_ramp;
    FixedPointSolver::FixedPointSolver<Number, VectorType> fixed_point_solver(
      solver_param, pcout, timer_tree_fixed_point_solver_ramp);

    fixed_point_solver.solve(lambda_set_up_vector,
                             lambda_get_iterate,
                             lambda_set_iterate,
                             lambda_fixed_point_iteration,
                             lambda_check_load_applied,
                             true /* force_relaxation */,
                             lambda_residual_scaling,
                             lambda_notify_rejection);
  }

  // Execute final phase with constant loading.
  {
    pcout << std::endl << "... solving inverse problem up to tolerance ..." << std::endl;

    FixedPointSolver::Parameters solver_param = param.inverse_analysis_solver_parameters;
    solver_param.acceleration_method          = param.inverse_analysis_acceleration_method_final;

    // A failed evaluation, e.g., after a large step from the end of the ramp
    // phase, restarts the solver from the step halved towards the last
    // iterate evaluated successfully, discarding the history of the solver.
    unsigned int const max_restarts = 4;
    for(unsigned int restart = 0;; ++restart)
    {
      FixedPointSolver::FixedPointSolver<Number, VectorType> fixed_point_solver(
        solver_param, pcout, timer_tree_fixed_point_solver_final);

      evaluation_failed = false;
      try
      {
        fixed_point_solver.solve(lambda_set_up_vector,
                                 lambda_get_iterate,
                                 lambda_set_iterate,
                                 lambda_fixed_point_iteration,
                                 lambda_check_convergence,
                                 false /* force_relaxation */,
                                 lambda_residual_scaling,
                                 lambda_notify_rejection);
        break;
      }
      catch(std::exception const &)
      {
        if(not(evaluation_failed and has_iterate_evaluated) or restart == max_restarts)
          throw;

        VectorType iterate(iterate_failed);
        iterate.add(1.0, iterate_evaluated);
        iterate *= 0.5;
        move_reference_configuration(iterate);

        pcout << std::endl
              << "  Restart with the step halved towards the last iterate evaluated." << std::endl;
      }
    }
  }

  pcout << std::endl << "... done!" << std::endl;

  pcout << "\n"
        << "The entire ramp/solve phase took:\n"
        << "  " << std::to_string(iterations.first) << " fixed point evaluations"
        << "\n";

  // The accumulated number of Newton iterations is sensitive to round-off,
  // since the initial residuals in the last fixed-point iterations are close
  // to the absolute Newton tolerance. Hence, we do not print it in tests.
  if(not(is_test))
  {
    pcout << "  " << std::to_string(std::get<0>(iterations.second)) << " nonlinear iterations."
          << "\n";
  }

  timer_tree->insert({"DriverInverseAnalysis", "Solve"}, timer.wall_time());
}

template<int dim, typename Number>
bool
DriverInverseAnalysis<dim, Number>::check_convergence(VectorType const & update,
                                                      VectorType const & iterate,
                                                      unsigned int const step_number,
                                                      double const       load_factor_plus_increment)
{
  // Compute relative and absolute errors once load is fully applied.
  bool const load_fully_applied = (load_factor_plus_increment >= 1.0 - eps_load_factor);
  if(load_fully_applied)
  {
    double const abs_error = update.l2_norm();
    double const rel_error = abs_error / iterate.l2_norm();

    bool const converged = (abs_error < inverse_analysis_solver_parameters.abs_tol) or
                           (rel_error < inverse_analysis_solver_parameters.rel_tol);

    // Print the errors of the converged iterate only, the errors of the
    // previous iterates are sensitive to round-off.
    if(converged and inverse_analysis_solver_parameters.print_solver_info)
    {
      pcout << "\n"
            << "Inverse analysis errors :\n"
            << std::scientific << std::setprecision(5)
            << "  ||d_k+1 - d_k||           = " << abs_error << "\n"
            << "  ||d_k+1 - d_k||/||d_k+1|| = " << rel_error << "\n"
            << "  ||d_k+1||                 = " << iterate.l2_norm() << "\n";
    }

    if(not(converged))
    {
      AssertThrow(step_number < inverse_analysis_solver_parameters.max_iter,
                  dealii::ExcMessage(
                    "Inverse analysis did not converge within the maximum number of iterations."
                    "Consider increasing the number of load steps or relaxing the tolerances."));
    }

    return converged;
  }
  else
  {
    return false;
  }
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::initialize_vectors()
{
  pde_operator->initialize_dof_vector(solution);

  pde_operator->initialize_dof_vector(displacement_increment);
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::initialize_solution()
{
  pde_operator->prescribe_initial_displacement(solution, 0.0 /* time */);
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::output_solver_info_header(double const load_factor)
{
  pcout << " solve non-linear problem for load factor = " << std::scientific << std::setprecision(4)
        << load_factor << "\n";
}

template<int dim, typename Number>
std::tuple<unsigned int, unsigned int>
DriverInverseAnalysis<dim, Number>::solve_step(VectorType & iterate,
                                               double const load_factor,
                                               bool const   update_preconditioner)
{
  dealii::Timer timer;
  timer.restart();

  output_solver_info_header(load_factor);

  VectorType const const_vector; // will not be used

  // External nodal force scaled with the load factor, assembled in the current
  // reference configuration.
  if(assemble_external_force)
  {
    VectorType force;
    pde_operator->initialize_dof_vector(force);
    assemble_external_force(force);
    force *= load_factor;
    pde_operator->set_fsi_interface_force(force);
  }

  auto const iter = pde_operator->solve_nonlinear(iterate,
                                                  const_vector,
                                                  0.0 /* no acceleration term */,
                                                  0.0 /* no damping term */,
                                                  load_factor /* = time */,
                                                  update_preconditioner);

  unsigned int const N_iter_nonlinear = std::get<0>(iter);
  unsigned int const N_iter_linear    = std::get<1>(iter);

  if(not(is_test))
    print_solver_info_nonlinear(pcout, N_iter_nonlinear, N_iter_linear, timer.wall_time());

  return iter;
}

template<int dim, typename Number>
void
DriverInverseAnalysis<dim, Number>::postprocessing(bool const errors_only,
                                                   bool const export_configuration) const
{
  dealii::Timer timer;
  timer.restart();

  // The solution postprocessed is the displacement vector describing the
  // mapping from the initial reference configuration to the stress-free
  // configuration. Since the `solution` is the solution to the forward
  // elasticity problem from the iteratively updated current reference
  // configuration, the vector`s sign is inverted for the standard output such
  // that one can get the final reference configuration by mapping with the
  // solution vector provided in the output.
  VectorType tmp(solution);
  tmp *= -1.0;
  postprocessor->do_postprocessing(tmp, errors_only);

  // For comparison, output the current reference configuration considered and
  // the `solution` vector. Mapping the current reference configuration with
  // that vector will yield the initial reference configuration up to the
  // specified tolerance. The mapping is not immediately available after setup,
  // only after calling `NonLinearOperator::set_solution_linearization()`.
  if(export_configuration)
  {
    pde_operator->export_configuration(postprocessor->get_data().output_data, solution);
  }

  timer_tree->insert({"DriverInverseAnalysis", "Postprocessing"}, timer.wall_time());
}

template class DriverInverseAnalysis<2, float>;
template class DriverInverseAnalysis<2, double>;

template class DriverInverseAnalysis<3, float>;
template class DriverInverseAnalysis<3, double>;

} // namespace Structure
} // namespace ExaDG
