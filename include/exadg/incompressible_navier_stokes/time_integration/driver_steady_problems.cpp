/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

// deal.II
#include <deal.II/base/conditional_ostream.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor_interface.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_coupled.h>
#include <exadg/incompressible_navier_stokes/time_integration/driver_steady_problems.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/utilities/print_solver_results.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
DriverSteadyProblems<dim, Number>::DriverSteadyProblems(
  std::shared_ptr<OperatorCoupled<dim, Number>>   operator_,
  std::shared_ptr<PostProcessorInterface<Number>> postprocessor_,
  Parameters const &                              param_,
  MPI_Comm const &                                mpi_comm_,
  bool const                                      is_test_)
  : pde_operator(operator_),
    param(param_),
    mpi_comm(mpi_comm_),
    is_test(is_test_),
    timer_tree(new TimerTree()),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm_) == 0),
    postprocessor(postprocessor_),
    iterations({0, {0, 0}})
{
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::setup()
{
  // initialize global solution vectors (allocation)
  initialize_vectors();

  // initialize solution by using the analytical solution
  // or a guess of the velocity and pressure field
  initialize_solution();
}

template<int dim, typename Number>
dealii::LinearAlgebra::distributed::Vector<Number> const &
DriverSteadyProblems<dim, Number>::get_velocity() const
{
  return solution.block(0);
}

template<int dim, typename Number>
dealii::LinearAlgebra::distributed::Vector<Number> const &
DriverSteadyProblems<dim, Number>::get_pressure() const
{
  return solution.block(1);
}

template<int dim, typename Number>
std::shared_ptr<TimerTree>
DriverSteadyProblems<dim, Number>::get_timings() const
{
  return timer_tree;
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::initialize_vectors()
{
  // solution
  pde_operator->initialize_block_vector_velocity_pressure(solution);

  // rhs_vector of the linear problems (Stokes equations or fixed-point
  // iteration)
  if(not this->param.nonlinear_problem_has_to_be_solved())
    pde_operator->initialize_block_vector_velocity_pressure(rhs_vector);
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::initialize_solution()
{
  double time = 0.0;
  pde_operator->prescribe_initial_conditions(solution.block(0), solution.block(1), time);
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::solve(double const time, bool unsteady_problem)
{
  dealii::Timer timer;
  timer.restart();

  postprocessing(time, unsteady_problem);

  if(this->param.n_continuation_steps > 1)
  {
    AssertThrow(not unsteady_problem,
                dealii::ExcMessage("Continuation is only implemented for steady problems."));

    // Solve at the continuation times, each starting from the last solution,
    // and write the output after each step.
    unsigned int const n_steps = this->param.n_continuation_steps;
    for(unsigned int i = 0; i < n_steps; ++i)
    {
      double const continuation_time =
        this->param.start_time +
        (this->param.end_time - this->param.start_time) * double(i) / double(n_steps - 1);

      pcout << std::endl
            << "Continuation step " << i + 1 << " of " << n_steps << ", time " << std::scientific
            << std::setprecision(5) << continuation_time << ":" << std::endl;

      do_solve(continuation_time, false /* steady problem: print solver info */);

      postprocessing(continuation_time, true /* time control with time and step number */);
    }
  }
  else
  {
    do_solve(time, unsteady_problem);

    postprocessing(time, unsteady_problem);
  }

  timer_tree->insert({"DriverSteady"}, timer.wall_time());
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::solve_single_cycle(bool const do_initial_postprocessing)
{
  dealii::Timer timer;
  timer.restart();

  if(do_initial_postprocessing)
    postprocessing(0.0, false);

  if(this->param.n_continuation_steps > 1)
  {
    unsigned int const n_steps = this->param.n_continuation_steps;
    for(unsigned int i = 0; i < n_steps; ++i)
    {
      double const continuation_time =
        this->param.start_time +
        (this->param.end_time - this->param.start_time) * double(i) / double(n_steps - 1);

      pcout << std::endl
            << "Continuation step " << i + 1 << " of " << n_steps << ", time " << std::scientific
            << std::setprecision(5) << continuation_time << ":" << std::endl;

      do_solve(continuation_time, false);
      postprocessing(continuation_time, true);
    }
  }
  else
  {
    do_solve(0.0, false);
    postprocessing(0.0, false);
  }

  timer_tree->insert({"DriverSteady"}, timer.wall_time());
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::prepare_coarsening_and_refinement()
{
  std::vector<VectorType *> vectors_u = {&solution.block(0)};
  std::vector<VectorType *> vectors_p = {&solution.block(1)};
  pde_operator->prepare_coarsening_and_refinement(vectors_u, vectors_p);
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::interpolate_after_coarsening_and_refinement()
{
  std::vector<VectorType *> vectors_u = {&solution.block(0)};
  std::vector<VectorType *> vectors_p = {&solution.block(1)};
  pde_operator->interpolate_after_coarsening_and_refinement(vectors_u, vectors_p);
  solution.collect_sizes();

  if(not this->param.nonlinear_problem_has_to_be_solved())
    pde_operator->initialize_block_vector_velocity_pressure(rhs_vector);

  pde_operator->set_velocity_dirichlet_normal_values(solution.block(0), 0.0);

  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
    pde_operator->update_viscosity(solution.block(0));
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::do_solve(double const time, bool unsteady_problem)
{
  if(iterations.first == 0)
    global_timer.restart();

  dealii::Timer timer;
  timer.restart();

  if(print_solver_info(time, unsteady_problem))
    pcout << std::endl << "Solve steady state problem:" << std::endl;

  pde_operator->update_immersed_obstacle(time, 0.0 /* scaling_factor_mass */);

  // Update divergence and continuity penalty operator in case
  // that these terms are added to the monolithic system of equations
  // instead of applying these terms in a postprocessing step.
  if(this->param.use_divergence_penalty == true or this->param.use_continuity_penalty == true)
  {
    AssertThrow(this->param.apply_penalty_terms_in_postprocessing_step == false,
                dealii::ExcMessage(
                  "Penalty terms have to be applied in momentum equation for steady problems."));

    if(this->param.use_divergence_penalty == true)
      pde_operator->update_divergence_penalty_operator(solution.block(0));
    if(this->param.use_continuity_penalty == true)
      pde_operator->update_continuity_penalty_operator(solution.block(0));
  }

  // explicit or prescribed spatial viscosity update
  if(this->param.viscous_problem() and this->param.viscosity_is_variable() and
     (this->param.treatment_of_variable_viscosity == TreatmentOfVariableViscosity::Explicit or
      this->param.prescribed_viscosity))
  {
    dealii::Timer timer_viscosity_update;
    timer_viscosity_update.restart();

    pde_operator->update_viscosity(solution.block(0));

    if(print_solver_info(time, unsteady_problem) and not(this->is_test))
    {
      this->pcout << std::endl << "Update of variable viscosity:";
      print_wall_time(this->pcout, timer_viscosity_update.wall_time());
    }
  }

  if(this->param.nonlinear_problem_has_to_be_solved())
  {
    VectorType rhs(solution.block(0));
    rhs = 0.0;
    if(this->param.right_hand_side)
      pde_operator->evaluate_add_body_force_term(rhs, time);

    // HDIV: Dirichlet data in the identity rows of the normal velocity DoFs
    pde_operator->set_velocity_dirichlet_normal_values(rhs, time);

    // Newton solver
    auto const iter = pde_operator->solve_nonlinear_problem(
      solution, rhs, this->param.update_preconditioner_coupled, time);

    if(print_solver_info(time, unsteady_problem) and not(this->is_test))
      print_solver_info_nonlinear(pcout, std::get<0>(iter), std::get<1>(iter), timer.wall_time());

    iterations.first += 1;
    std::get<0>(iterations.second) += std::get<0>(iter);
    std::get<1>(iterations.second) += std::get<1>(iter);
  }
  else if(this->param.convective_problem()) // linearly implicit convective term
  {
    auto const iter = solve_fixed_point(time);

    if(print_solver_info(time, unsteady_problem) and not(this->is_test))
      print_solver_info_nonlinear(pcout, std::get<0>(iter), std::get<1>(iter), timer.wall_time());

    iterations.first += 1;
    std::get<0>(iterations.second) += std::get<0>(iter);
    std::get<1>(iterations.second) += std::get<1>(iter);
  }
  else // linear problem
  {
    // Stokes equations without convective term, but we need to pass a vector
    // to the functions rhs_linear_problem() and solve_linear_problem()
    VectorType transport_velocity;

    // calculate rhs vector
    pde_operator->rhs_linear_problem(rhs_vector, transport_velocity, time);

    // HDIV: Dirichlet data in the identity rows of the normal velocity DoFs
    pde_operator->set_velocity_dirichlet_normal_values(rhs_vector.block(0), time);

    // solve coupled system of equations
    unsigned int const n_iter = pde_operator->solve_linear_problem(
      solution, rhs_vector, transport_velocity, this->param.update_preconditioner_coupled, time);

    if(print_solver_info(time, unsteady_problem) and not(this->is_test))
      print_solver_info_linear(pcout, n_iter, timer.wall_time());

    iterations.first += 1;
    std::get<1>(iterations.second) += n_iter;
  }

  pde_operator->adjust_pressure_level_if_undefined(solution.block(1), time);

  timer_tree->insert({"DriverSteady", "Solve"}, timer.wall_time());
}

template<int dim, typename Number>
std::tuple<unsigned int, unsigned int>
DriverSteadyProblems<dim, Number>::solve_fixed_point(double const time)
{
  Newton::SolverData const & solver_data = this->param.newton_solver_data_coupled;
  double const               omega       = this->param.relaxation_factor_fixed_point;

  BlockVectorType residual, solution_linear;
  residual.reinit(solution, true /* omit_zeroing_entries */);
  solution_linear.reinit(solution, true /* omit_zeroing_entries */);
  VectorType transport_velocity;

  pde_operator->evaluate_nonlinear_residual_steady(residual, solution, time);
  double const norm_r_0 = residual.l2_norm();
  double       norm_r   = norm_r_0;

  bool const print = solver_data.print_iterations;
  if(print)
    pcout << "  Fixed-point iteration 0: residual " << norm_r_0 << std::endl;

  unsigned int  n_iter = 0, n_iter_linear = 0;
  unsigned int  n_prec_updates   = 0;
  unsigned int  ref_linear_iter  = 0;
  unsigned int  prev_linear_iter = 0;
  dealii::Timer timer;
  while(norm_r > solver_data.abs_tol and norm_r / norm_r_0 > solver_data.rel_tol and
        n_iter < solver_data.max_iter)
  {
    // Oseen problem linearized about the last iterate, which is also the
    // initial guess of the linear solver. The operators read the transport
    // velocity including the ghost values.
    transport_velocity = solution.block(0);
    transport_velocity.update_ghost_values();
    pde_operator->rhs_linear_problem(rhs_vector, transport_velocity, time);
    solution_linear = solution;

    bool const periodic_trigger =
      (this->param.update_preconditioner_coupled_every_newton_iter > 0) and
      (n_iter % this->param.update_preconditioner_coupled_every_newton_iter == 0);
    bool const krylov_trigger =
      (n_iter > 0) and (this->param.update_preconditioner_coupled_krylov_growth_factor > 0.0) and
      (ref_linear_iter > 0) and
      (double(prev_linear_iter) >
       this->param.update_preconditioner_coupled_krylov_growth_factor * double(ref_linear_iter));
    bool const update_preconditioner = this->param.update_preconditioner_coupled and
                                       (n_iter == 0 or periodic_trigger or krylov_trigger);
    if(update_preconditioner)
      ++n_prec_updates;

    timer.restart();
    unsigned int const n_iter_linear_current =
      pde_operator->solve_linear_problem(solution_linear,
                                         rhs_vector,
                                         transport_velocity,
                                         update_preconditioner,
                                         1.0 /* no mass term in steady problems */);
    double const time_linear = timer.wall_time();

    if(update_preconditioner)
      ref_linear_iter = std::max(1u, n_iter_linear_current);
    prev_linear_iter = n_iter_linear_current;

    // relaxed update
    solution.sadd(1.0 - omega, omega, solution_linear);

    pde_operator->evaluate_nonlinear_residual_steady(residual, solution, time);
    norm_r = residual.l2_norm();

    ++n_iter;
    n_iter_linear += n_iter_linear_current;

    if(print)
      pcout << "  Fixed-point iteration " << n_iter << ": residual " << norm_r << ", relative "
            << norm_r / norm_r_0 << ", linear iterations " << n_iter_linear_current
            << " (prec_update=" << update_preconditioner
            << "), wall time linear solver (incl. preconditioner update) " << time_linear << " s"
            << std::endl;
  }

  if(print)
    pcout << "  Fixed-point summary: " << n_iter << " iterations, " << n_prec_updates
          << " preconditioner updates, " << n_iter_linear << " linear iterations" << std::endl;

  // A single iteration is one Oseen solve with the initial velocity as
  // advector, without a convergence requirement.
  AssertThrow(solver_data.max_iter == 1 or norm_r <= solver_data.abs_tol or
                norm_r / norm_r_0 <= solver_data.rel_tol,
              dealii::ExcMessage("Fixed-point iteration did not converge in " +
                                 std::to_string(solver_data.max_iter) + " iterations."));

  return {n_iter, n_iter_linear};
}

template<int dim, typename Number>
bool
DriverSteadyProblems<dim, Number>::print_solver_info(double const time, bool unsteady_problem) const
{
  return not(unsteady_problem) or param.solver_info_data.write(this->global_timer.wall_time(),
                                                               time - param.start_time,
                                                               iterations.first + 1);
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::print_iterations() const
{
  std::vector<std::string> names;
  std::vector<double>      iterations_avg;

  if(this->param.nonlinear_problem_has_to_be_solved() or this->param.convective_problem())
  {
    names = {"Coupled system (nonlinear)",
             "Coupled system (linear accumulated)",
             "Coupled system (linear per nonlinear)"};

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
  else // linear problem
  {
    names = {"Coupled system"};
    iterations_avg.resize(1);
    iterations_avg[0] =
      (double)std::get<1>(iterations.second) / std::max(1., (double)iterations.first);
  }

  print_list_of_iterations(this->pcout, names, iterations_avg);
}

template<int dim, typename Number>
void
DriverSteadyProblems<dim, Number>::postprocessing(double const time, bool unsteady_problem) const
{
  dealii::Timer timer;
  timer.restart();

  pde_operator->distribute_constraint_u(const_cast<VectorType &>(solution.block(0)));

  if(unsteady_problem)
    postprocessor->do_postprocessing(solution.block(0),
                                     solution.block(1),
                                     (Number)time,
                                     (int)iterations.first);
  else
    postprocessor->do_postprocessing(solution.block(0), solution.block(1));

  timer_tree->insert({"DriverSteady", "Postprocessing"}, timer.wall_time());
}


template class DriverSteadyProblems<2, float>;
template class DriverSteadyProblems<2, double>;

template class DriverSteadyProblems<3, float>;
template class DriverSteadyProblems<3, double>;

} // namespace IncNS
} // namespace ExaDG
