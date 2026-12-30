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

#include <deal.II/numerics/vector_tools_mean_value.h>

#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_pressure_correction.h>
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf_pressure_correction.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/time_integration/restart.h>
#include <exadg/time_integration/time_step_calculation.h>
#include <exadg/time_integration/vector_handling.h>
#include <exadg/utilities/print_solver_results.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
TimeIntBDFPressureCorrection<dim, Number>::TimeIntBDFPressureCorrection(
  std::shared_ptr<Operator>                       operator_in,
  std::shared_ptr<HelpersALE<dim, Number> const>  helpers_ale_in,
  std::shared_ptr<PostProcessorInterface<Number>> postprocessor_in,
  Parameters const &                              param_in,
  MPI_Comm const &                                mpi_comm_in,
  bool const                                      is_test_in)
  : Base(operator_in, helpers_ale_in, postprocessor_in, param_in, mpi_comm_in, is_test_in),
    pde_operator(operator_in),
    velocity(param_in.order_time_integrator),
    pressure(param_in.order_time_integrator),
    vector_projection_velocity(
      this->get_n_vectors_projection_additional(param_in.initial_guess_type_momentum,
                                                param_in.n_vectors_projection_momentum)),
    vector_projection_pressure(
      this->get_n_vectors_projection_additional(param_in.initial_guess_type_pressure_poisson,
                                                param_in.n_vectors_projection_pressure_poisson)),
    order_pressure_extrapolation(param_in.order_pressure_extrapolation),
    extra_pressure_gradient(param_in.order_pressure_extrapolation, param_in.start_with_low_order),
    pressure_dbc(param_in.order_pressure_extrapolation),
    iterations_momentum({0, {0, 0}}),
    iterations_pressure({0, 0}),
    iterations_projection({0, 0})
{
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::update_time_integrator_constants()
{
  // call function of base class to update the standard time integrator constants
  Base::update_time_integrator_constants();

  // update time integrator constants for extrapolation scheme of pressure gradient term

  // if start_with_low_order == true (no analytical solution available)
  // the pressure is unknown at t = t_0:
  // -> use no extrapolation (order=0, non-incremental) in first time step (the pressure solution is
  // calculated in the second sub step)
  // -> use first order extrapolation in second time step, second order extrapolation in third time
  // step, etc.

  // the "-1" indicates that the order of extrapolation of the pressure gradient is one order
  // lower than the order of the BDF time integration scheme
  extra_pressure_gradient.update(this->get_time_step_number() - 1,
                                 this->adaptive_time_stepping,
                                 this->get_time_step_vector());

  // use this function to check the correctness of the time integrator constants
  //    std::cout << "Coefficients extrapolation scheme pressure: Time step = "
  //              << this->get_time_step_number() << std::endl;
  //    extra_pressure_gradient.print(this->pcout);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::setup_derived()
{
  Base::setup_derived();

  // pressure_dbc does not have to be initialized in case of a restart, where
  // the vectors are read from memory.
  if(this->param.restarted_simulation == false)
  {
    initialize_pressure_on_boundary();
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::get_vectors_serialization(
  std::vector<VectorType const *> & vectors_velocity,
  std::vector<VectorType const *> & vectors_pressure) const
{
  for(unsigned int i = 0; i < pressure_dbc.size(); i++)
  {
    vectors_pressure.push_back(&pressure_dbc[i]);
  }

  // Older solutions for the projection of the initial guess.
  for(unsigned int i = 0; i < vector_projection_velocity.size(); i++)
  {
    vectors_velocity.push_back(&vector_projection_velocity[i]);
  }
  for(unsigned int i = 0; i < vector_projection_pressure.size(); i++)
  {
    vectors_pressure.push_back(&vector_projection_pressure[i]);
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::set_vectors_deserialization(
  std::vector<VectorType> const & vectors_velocity,
  std::vector<VectorType> const & vectors_pressure)
{
  for(unsigned int i = 0; i < pressure_dbc.size(); i++)
  {
    pressure_dbc[i] = vectors_pressure[i];
  }

  // Sequence as in `get_vectors_serialization()`.
  for(unsigned int i = 0; i < vector_projection_velocity.size(); i++)
  {
    vector_projection_velocity[i] = vectors_velocity[i];
  }
  for(unsigned int i = 0; i < vector_projection_pressure.size(); i++)
  {
    vector_projection_pressure[i] = vectors_pressure[pressure_dbc.size() + i];
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::update_after_deserialization()
{
  // Update the stored viscosity parameter.
  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
    pde_operator->update_viscosity(velocity[0]);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::collect_amr_vectors(
  std::vector<VectorType *> & vectors_velocity,
  std::vector<VectorType *> & vectors_pressure)
{
  vectors_velocity.push_back(&velocity_np);
  for(auto & v : velocity)
    vectors_velocity.push_back(&v);

  for(auto & v : vector_projection_velocity)
    vectors_velocity.push_back(&v);

  if(velocity_momentum_last_iter.size() > 0)
    vectors_velocity.push_back(&velocity_momentum_last_iter);
  if(velocity_projection_last_iter.size() > 0)
    vectors_velocity.push_back(&velocity_projection_last_iter);

  vectors_pressure.push_back(&pressure_np);
  for(auto & p : pressure)
    vectors_pressure.push_back(&p);

  for(auto & p : pressure_dbc)
    vectors_pressure.push_back(&p);

  for(auto & p : vector_projection_pressure)
    vectors_pressure.push_back(&p);

  if(pressure_increment_last_iter.size() > 0)
    vectors_pressure.push_back(&pressure_increment_last_iter);
  if(monolithic_div_bc_base.size() > 0)
    vectors_pressure.push_back(&monolithic_div_bc_base);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::post_amr_transfer()
{
  if(products_projection_velocity.is_stored())
    products_projection_velocity.initialize(velocity.size() + vector_projection_velocity.size(),
                                            true /* with_scaled_part */);
  if(products_projection_pressure.is_stored())
    products_projection_pressure.initialize(pressure.size() + vector_projection_pressure.size(),
                                            false /* with_scaled_part */);

  pde_operator->set_velocity_dirichlet_normal_values(velocity_np, this->get_next_time());

  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
    pde_operator->update_viscosity(velocity_np);

  if(this->needs_vector_convective_term and not this->param.ale_formulation)
  {
    pde_operator->evaluate_convective_term(this->convective_term_np,
                                           velocity_np,
                                           this->get_next_time());
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::allocate_vectors()
{
  Base::allocate_vectors();

  // velocity
  for(unsigned int i = 0; i < velocity.size(); ++i)
    pde_operator->initialize_vector_velocity(velocity[i]);
  pde_operator->initialize_vector_velocity(velocity_np);

  // pressure
  for(unsigned int i = 0; i < pressure.size(); ++i)
    pde_operator->initialize_vector_pressure(pressure[i]);
  pde_operator->initialize_vector_pressure(pressure_np);

  // zero vectors are dropped by the projection until they are filled
  for(unsigned int i = 0; i < vector_projection_velocity.size(); ++i)
    pde_operator->initialize_vector_velocity(vector_projection_velocity[i]);
  for(unsigned int i = 0; i < vector_projection_pressure.size(); ++i)
    pde_operator->initialize_vector_pressure(vector_projection_pressure[i]);

  // the momentum operator is A(c) = A_0 + c A_1, where c is the scaling of the
  // time derivative term, while the Laplace operator has no scaled part
  if(this->param.initial_guess_type_momentum == InitialGuessType::Projection and
     this->param.store_products_projection_momentum)
    products_projection_velocity.initialize(velocity.size() + vector_projection_velocity.size(),
                                            true /* with_scaled_part */);
  if(this->param.initial_guess_type_pressure_poisson == InitialGuessType::Projection and
     this->param.store_products_projection_pressure_poisson)
    products_projection_pressure.initialize(pressure.size() + vector_projection_pressure.size(),
                                            false /* with_scaled_part */);

  for(unsigned int i = 0; i < pressure_dbc.size(); ++i)
    pde_operator->initialize_vector_pressure(pressure_dbc[i]);
}


template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::initialize_current_solution()
{
  if(this->param.ale_formulation)
    this->helpers_ale->move_grid(this->get_time());

  pde_operator->prescribe_initial_conditions(velocity[0], pressure[0], this->get_time());

  // Update the variable viscosity.
  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
  {
    pde_operator->update_viscosity(velocity[0]);
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::initialize_former_multistep_dof_vectors()
{
  // note that the loop begins with i=1! (we could also start with i=0 but this is not necessary)
  for(unsigned int i = 1; i < velocity.size(); ++i)
  {
    if(this->param.ale_formulation)
      this->helpers_ale->move_grid(this->get_previous_time(i));

    pde_operator->prescribe_initial_conditions(velocity[i],
                                               pressure[i],
                                               this->get_previous_time(i));
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::initialize_pressure_on_boundary()
{
  // If start_with_low_order == true, no pressure extrapolation is used in the first time step
  // even for the incremental pressure-correction scheme. Hence, there is no need to initialize
  // the pressure_dbc vector in this case.

  if(this->param.start_with_low_order == false)
  {
    for(unsigned int i = 0; i < pressure_dbc.size(); ++i)
    {
      double const time = this->get_time() - double(i) * this->get_time_step_size();
      if(this->param.ale_formulation)
      {
        this->helpers_ale->move_grid(time);
        this->helpers_ale->update_pde_operator_after_grid_motion();
      }

      pde_operator->interpolate_pressure_dirichlet_bc(pressure_dbc[i], time);
    }
  }
}

template<int dim, typename Number>
typename TimeIntBDFPressureCorrection<dim, Number>::VectorType const &
TimeIntBDFPressureCorrection<dim, Number>::get_velocity() const
{
  return velocity[0];
}

template<int dim, typename Number>
typename TimeIntBDFPressureCorrection<dim, Number>::VectorType const &
TimeIntBDFPressureCorrection<dim, Number>::get_velocity_np() const
{
  return velocity_np;
}

template<int dim, typename Number>
typename TimeIntBDFPressureCorrection<dim, Number>::VectorType const &
TimeIntBDFPressureCorrection<dim, Number>::get_pressure() const
{
  return pressure[0];
}

template<int dim, typename Number>
typename TimeIntBDFPressureCorrection<dim, Number>::VectorType const &
TimeIntBDFPressureCorrection<dim, Number>::get_pressure_np() const
{
  return pressure_np;
}

template<int dim, typename Number>
typename TimeIntBDFPressureCorrection<dim, Number>::VectorType const &
TimeIntBDFPressureCorrection<dim, Number>::get_velocity(unsigned int i) const
{
  return velocity[i];
}

template<int dim, typename Number>
typename TimeIntBDFPressureCorrection<dim, Number>::VectorType const &
TimeIntBDFPressureCorrection<dim, Number>::get_pressure(unsigned int i) const
{
  return pressure[i];
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::set_velocity(VectorType const & velocity_in,
                                                        unsigned int const i)
{
  velocity[i] = velocity_in;
  products_projection_velocity.set_outdated(i);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::set_pressure(VectorType const & pressure_in,
                                                        unsigned int const i)
{
  pressure[i] = pressure_in;
  products_projection_pressure.set_outdated(i);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::postprocessing_stability_analysis()
{
  AssertThrow(this->order == 1,
              dealii::ExcMessage("Order of BDF scheme has to be 1 for this stability analysis."));

  AssertThrow(this->param.convective_problem() == false,
              dealii::ExcMessage(
                "Stability analysis can not be performed for nonlinear convective problems."));

  AssertThrow(velocity[0].l2_norm() < 1.e-15 and pressure[0].l2_norm() < 1.e-15,
              dealii::ExcMessage("Solution vector has to be zero for this stability analysis."));

  AssertThrow(dealii::Utilities::MPI::n_mpi_processes(this->mpi_comm) == 1,
              dealii::ExcMessage("Number of MPI processes has to be 1."));

  std::cout << std::endl << "Analysis of eigenvalue spectrum:" << std::endl;

  unsigned int const size = velocity[0].locally_owned_size();

  dealii::LAPACKFullMatrix<Number> propagation_matrix(size, size);

  // loop over all columns of propagation matrix
  for(unsigned int j = 0; j < size; ++j)
  {
    // set j-th element to 1
    velocity[0].local_element(j) = 1.0;

    // solve time step
    this->do_timestep_solve();

    // dst-vector velocity_np is j-th column of propagation matrix
    for(unsigned int i = 0; i < size; ++i)
    {
      propagation_matrix(i, j) = velocity_np.local_element(i);
    }

    // reset j-th element to 0
    velocity[0].local_element(j) = 0.0;
  }

  // compute eigenvalues
  propagation_matrix.compute_eigenvalues();

  double norm_max = 0.0;

  std::cout << "List of all eigenvalues:" << std::endl;

  for(unsigned int i = 0; i < size; ++i)
  {
    double norm = std::abs(propagation_matrix.eigenvalue(i));
    if(norm > norm_max)
      norm_max = norm;

    // print eigenvalues
    std::cout << std::scientific << std::setprecision(5) << propagation_matrix.eigenvalue(i)
              << std::endl;
  }

  std::cout << std::endl << std::endl << "Maximum eigenvalue = " << norm_max << std::endl;
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::do_timestep_solve()
{
  pde_operator->update_immersed_obstacle(this->get_next_time(),
                                         this->get_scaling_factor_time_derivative_term());

  if(this->first_coupling_iteration or (this->update_velocity and this->update_pressure))
    this->prepare_reduced_order_network_step(this->first_coupling_iteration);

  // perform the sub-steps of the pressure-correction scheme
  if(this->update_velocity)
  {
    momentum_step();
  }

  VectorType pressure_increment;
  if(this->update_pressure)
  {
    pressure_increment.reinit(pressure_np, false /* omit_zeroing_entries */);
    pressure_step(pressure_increment);
  }
  else
  {
    AssertThrow(pressure_increment_last_iter.size() > 0,
                dealii::ExcMessage("Previous pressure step required to "
                                   "use `pressure_increment_last_iter`."));
    pressure_increment = pressure_increment_last_iter;
  }

  if(this->update_velocity)
  {
    projection_step(pressure_increment);
  }

  // evaluate convective term once the final solution at time t_{n+1} is known
  if(this->update_velocity)
  {
    evaluate_convective_term();
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::prepare_penalty_terms_momentum_step()
{
  if(not(this->param.use_divergence_penalty or this->param.use_continuity_penalty) or
     not(this->param.penalty_terms_in_momentum_equation() or
         this->param.use_incremental_penalty_step()))
    return;

  // extrapolate velocity to time t_n+1 and use this velocity field to calculate the penalty
  // parameters
  VectorType velocity_extrapolated;
  velocity_extrapolated.reinit(velocity[0], true /* omit_zeroing_entries */);
  // The separate step uses the velocity of the last coupling iteration.
  if(this->first_coupling_iteration or this->param.penalty_terms_in_momentum_equation())
  {
    velocity_extrapolated.equ(this->extra.get_beta(0), velocity[0]);
    for(unsigned int i = 1; i < velocity.size(); ++i)
      velocity_extrapolated.add(this->extra.get_beta(i), velocity[i]);
  }
  else
  {
    velocity_extrapolated = velocity_projection_last_iter;
  }
  if(this->param.penalty_terms_in_momentum_equation())
  {
    pde_operator->update_penalty_terms_momentum_step(velocity_extrapolated);
  }
  else
  {
    pde_operator->update_projection_operator(velocity_extrapolated,
                                             this->get_time_step_size_penalty_step());
    penalty_terms_previous_velocity.reinit(velocity[0], true /* omit_zeroing_entries */);
    pde_operator->apply_penalty_terms(penalty_terms_previous_velocity, velocity[0]);
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::rhs_add_penalty_terms(VectorType & rhs) const
{
  if(this->param.use_incremental_penalty_step())
    rhs.add(-1.0, penalty_terms_previous_velocity);

  if(this->param.penalty_terms_in_momentum_equation() or this->param.use_incremental_penalty_step())
    pde_operator->rhs_add_penalty_terms(rhs, this->get_next_time());
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::momentum_step()
{
  ProfilerScope const scope("Momentum step");

  dealii::Timer timer;
  timer.restart();

  prepare_penalty_terms_momentum_step();

  // in case we need to iteratively solve a linear or nonlinear system of equations
  if(this->param.viscous_problem() or this->param.non_explicit_convective_problem())
  {
    // Extrapolate old solutions, used by the explicitly treated terms below and, by default, as the
    // initial guess for the solver.
    if(this->first_coupling_iteration)
    {
      velocity_np = 0.0;
      for(unsigned int i = 0; i < velocity.size(); ++i)
      {
        velocity_np.add(this->extra.get_beta(i), velocity[i]);
      }
    }
    else
    {
      velocity_np = velocity_momentum_last_iter;
    }

    // explicit viscosity update or initial guess for viscosity
    if(this->param.viscous_problem() and this->param.viscosity_is_variable())
    {
      dealii::Timer timer_viscosity_update;
      timer_viscosity_update.restart();

      pde_operator->update_viscosity(velocity_np);

      if(this->print_solver_info() and not(this->is_test))
      {
        this->pcout << std::endl << "Update of variable viscosity:";
        print_wall_time(this->pcout, timer_viscosity_update.wall_time());
      }
    }

    // linearly implicit convective term: use extrapolated/stored velocity as transport velocity
    VectorType transport_velocity;
    if(this->param.convective_problem() and
       this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
    {
      transport_velocity = velocity_np;
    }

    // `velocity_np` holds the extrapolation needed by the explicitly treated terms above, which is
    // also the initial guess for `InitialGuessType::Extrapolation`. `InitialGuessType::Zero` and
    // `InitialGuessType::LastTimeStep` overwrite it here, `InitialGuessType::Projection` overwrites
    // it below once the right-hand side is available.
    if(this->first_coupling_iteration and
       this->param.initial_guess_type_momentum != InitialGuessType::Extrapolation and
       this->param.initial_guess_type_momentum != InitialGuessType::Projection)
    {
      this->compute_initial_guess(velocity_np, velocity, this->param.initial_guess_type_momentum);
    }

    bool const update_preconditioner =
      this->param.update_preconditioner_momentum and
      ((this->time_step_number - 1) % this->param.update_preconditioner_momentum_every_time_steps ==
       0);

    if(this->param.implicit_nonlinear_convective_problem())
    {
      /*
       *  Calculate the vector that is constant when solving the nonlinear momentum equation
       *  (where constant means that the vector does not change from one Newton iteration
       *  to the next, i.e., it does not depend on the current solution of the nonlinear solver)
       */
      VectorType rhs(velocity_np);
      VectorType transport_velocity_dummy;
      rhs_momentum(rhs, transport_velocity_dummy);

      // solve non-linear system of equations
      auto const iter = pde_operator->solve_nonlinear_momentum_equation(
        velocity_np,
        rhs,
        this->get_next_time(),
        update_preconditioner,
        this->get_scaling_factor_time_derivative_term());

      iterations_momentum.first += 1;
      std::get<0>(iterations_momentum.second) += std::get<0>(iter);
      std::get<1>(iterations_momentum.second) += std::get<1>(iter);

      if(this->print_solver_info() and not(this->is_test))
      {
        this->pcout << std::endl << "Solve momentum step:";
        print_solver_info_nonlinear(this->pcout,
                                    std::get<0>(iter),
                                    std::get<1>(iter),
                                    timer.wall_time());
      }
    }
    else // convective term is linear, viscous term might not be.
    {
      // Picard iteration to converge the nonlinear viscous term, as in the dual
      // splitting scheme.
      bool constexpr apply_aitken_relaxation = true;
      unsigned int picard_iterations         = 0;
      unsigned int linear_iterations         = 0;
      bool         converged                 = false;
      double       norm_0                    = 1.0;
      double       relaxation                = 1.0;
      double       relaxation_old            = 1.0;

      VectorType rhs(velocity_np), residual, residual_old, delta_residual, velocity_np_old;

      // Compute the initial residual and update the viscosity.
      if(this->param.nonlinear_viscous_problem())
      {
        residual.reinit(velocity_np, false /* omit_zeroing_entries */);
        if constexpr(apply_aitken_relaxation)
        {
          residual_old.reinit(velocity_np, false /* omit_zeroing_entries */);
          delta_residual.reinit(velocity_np, false /* omit_zeroing_entries */);
          velocity_np_old = velocity_np;
        }

        rhs_momentum(rhs, transport_velocity, true /* residual_evaluation */);
        pde_operator->evaluate_linearized_residual(residual,
                                                   velocity_np,
                                                   transport_velocity,
                                                   &rhs,
                                                   this->get_next_time(),
                                                   this->get_scaling_factor_time_derivative_term());

        norm_0 = residual.l2_norm();

        residual_old = residual;
      }

      while(not converged)
      {
        // Calculate the right-hand side of the linear system of equations.
        rhs_momentum(rhs, transport_velocity);

        // the projection initial guess needs the right-hand side, so it is computed here
        if(this->first_coupling_iteration and
           this->param.initial_guess_type_momentum == InitialGuessType::Projection)
        {
          this->compute_initial_guess_projection(
            velocity_np,
            velocity,
            vector_projection_velocity,
            this->param.eps_projection_momentum,
            rhs,
            [&](VectorType & dst, VectorType const & src, double const scaling_factor) {
              pde_operator->apply_linear_momentum_operator(dst,
                                                           src,
                                                           transport_velocity,
                                                           scaling_factor);
            },
            this->get_scaling_factor_time_derivative_term(),
            products_projection_velocity);
        }

        // solve linear system of equations
        linear_iterations += pde_operator->solve_linear_momentum_equation(
          velocity_np,
          rhs,
          transport_velocity,
          update_preconditioner,
          this->get_scaling_factor_time_derivative_term());

        if(this->param.nonlinear_viscous_problem())
        {
          // Update the viscosity and compute the residual.
          rhs_momentum(rhs, transport_velocity, true /* residual_evaluation */);
          pde_operator->evaluate_linearized_residual(
            residual,
            velocity_np,
            transport_velocity,
            &rhs,
            this->get_next_time(),
            this->get_scaling_factor_time_derivative_term());

          // Compute convergence criteria.
          double norm_abs = residual.l2_norm();
          double norm_rel = norm_abs / (std::abs(norm_0) > 1e-16 ? norm_0 : 1.0e-16);

          picard_iterations += 1;
          auto const [picard_rel_tol, picard_abs_tol] =
            this->get_effective_picard_tolerances(this->param.newton_solver_data_momentum.rel_tol,
                                                  this->param.newton_solver_data_momentum.abs_tol);
          if(norm_rel < picard_rel_tol or norm_abs < picard_abs_tol)
          {
            converged = true;
          }
          else
          {
            AssertThrow(picard_iterations <= this->param.newton_solver_data_momentum.max_iter,
                        dealii::ExcMessage(
                          "Picard solver to resolve nonlinear viscous term did not converge."));

            // Apply relaxation
            if constexpr(apply_aitken_relaxation)
            {
              delta_residual = residual;
              delta_residual -= residual_old;
              relaxation =
                -relaxation_old * (residual_old * delta_residual) / delta_residual.norm_sqr();

              velocity_np.sadd(relaxation, 1.0 - relaxation, velocity_np_old);

              // Update old values for next iteration.
              velocity_np_old = velocity_np;
              residual_old    = residual;
              relaxation_old  = relaxation;
            }
          }
        }
        else
        {
          converged = true;
        }
      }

      iterations_momentum.first += 1;
      std::get<0>(iterations_momentum.second) +=
        this->param.nonlinear_viscous_problem() ? picard_iterations : 0;
      std::get<1>(iterations_momentum.second) += linear_iterations;

      if(this->print_solver_info() and not(this->is_test))
      {
        if(this->param.nonlinear_viscous_problem())
        {
          this->pcout << std::endl << "Solve momentum step (Picard):";
          print_solver_info_nonlinear(this->pcout,
                                      picard_iterations,
                                      linear_iterations,
                                      timer.wall_time());
        }
        else
        {
          this->pcout << std::endl << "Solve momentum step:";
          print_solver_info_linear(this->pcout, linear_iterations, timer.wall_time());
        }
      }
    }

    if(this->store_solution)
      velocity_momentum_last_iter = velocity_np;
  }
  else // no viscous term and no (linearly) implicit convective term, i.e. we only need to invert
       // the mass matrix
  {
    /*
     *  Calculate the right-hand side vector.
     */
    VectorType rhs(velocity_np);
    VectorType transport_velocity_dummy;
    rhs_momentum(rhs, transport_velocity_dummy);

    // the identity rows hold the Dirichlet data of the solution, which is
    // scaled by dt / gamma0 below
    if(pde_operator->has_velocity_dirichlet_normal_rows())
      for(auto const row : pde_operator->get_velocity_dirichlet_normal_dofs())
        rhs(row) *= this->bdf.get_gamma0() / this->get_time_step_size();

    pde_operator->apply_inverse_mass_operator_dirichlet_normal(velocity_np, rhs);
    velocity_np *= this->get_time_step_size() / this->bdf.get_gamma0();

    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << "Explicit momentum step:";
      print_wall_time(this->pcout, timer.wall_time());
    }
  }

  this->timer_tree->insert({"Timeloop", "Momentum step"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::rhs_momentum(VectorType &       rhs,
                                                        VectorType const & transport_velocity,
                                                        bool const         residual_evaluation)
{
  ProfilerScope const scope("Right-hand side");

  rhs = 0.0;

  /*
   *  Add extrapolation of pressure gradient term to the rhs in case of incremental formulation
   */
  if(extra_pressure_gradient.get_order() > 0)
  {
    for(unsigned int i = 0; i < extra_pressure_gradient.get_order(); ++i)
    {
      VectorType temp(velocity[0]);
      temp = 0.0;

      pde_operator->evaluate_pressure_gradient_term_dirichlet_bc_from_dof_vector(temp,
                                                                                 pressure[i],
                                                                                 pressure_dbc[i]);

      rhs.add(-extra_pressure_gradient.get_beta(i), temp);
    }
  }

  /*
   *  Body force term
   */
  if(this->param.right_hand_side == true)
  {
    pde_operator->evaluate_add_body_force_term(rhs, this->get_next_time());
  }

  /*
   *  Convective term formulated explicitly (additive decomposition):
   *  Evaluate convective term and add extrapolation of convective term to the rhs
   */
  if(this->param.convective_problem())
  {
    if(this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
    {
      if(this->param.ale_formulation)
      {
        for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
        {
          // in a general setting, we only know the boundary conditions at time t_{n+1}
          pde_operator->evaluate_convective_term(this->vec_convective_term[i],
                                                 velocity[i],
                                                 this->get_next_time());
        }
      }

      for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
        rhs.add(-this->extra.get_beta(i), this->vec_convective_term[i]);
    }

    if(this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit and
       not(residual_evaluation))
    {
      pde_operator->rhs_add_convective_term(rhs, transport_velocity, this->get_next_time());
    }
  }

  /*
   *  calculate sum (alpha_i/dt * u_i) and apply mass operator to this vector
   */
  VectorType sum_alphai_ui(velocity[0]);

  // calculate sum (alpha_i/dt * u_i)
  sum_alphai_ui.equ(this->bdf.get_alpha(0) / this->get_time_step_size(), velocity[0]);
  for(unsigned int i = 1; i < velocity.size(); ++i)
  {
    sum_alphai_ui.add(this->bdf.get_alpha(i) / this->get_time_step_size(), velocity[i]);
  }

  pde_operator->apply_mass_operator_momentum_add(rhs, sum_alphai_ui);

  // penalty term of an obstacle
  pde_operator->rhs_immersed_obstacle_add(rhs);

  /*
   *  Right-hand side viscous term:
   *  If there is no nonlinearity, we solve a linear system of equations, where
   *  inhomogeneous parts of boundary face integrals of the viscous operator
   *  have to be shifted to the right-hand side of the equation.
   */
  if(this->param.viscous_problem() and not(this->param.implicit_nonlinear_convective_problem()) and
     not(residual_evaluation))
  {
    pde_operator->rhs_add_viscous_term(rhs, this->get_next_time());
  }

  rhs_add_penalty_terms(rhs);

  // HDIV: values of the normal velocity on Dirichlet boundaries, see
  // SpatialOperatorBase::has_velocity_dirichlet_normal_rows()
  pde_operator->set_velocity_dirichlet_normal_values(rhs, this->get_next_time());
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::pressure_step(VectorType & pressure_increment)
{
  ProfilerScope const scope("Pressure step");

  dealii::Timer timer;
  timer.restart();

  // compute right-hand side vector
  VectorType   rhs(pressure_np);
  auto const & port_ops      = pde_operator->get_reduced_order_port_operators();
  bool const   implicit_port = port_ops.has_implicit_coupling();
  double const dt_over_g0    = this->get_time_step_size() / this->bdf.get_gamma0();

  if(implicit_port)
  {
    struct ScopedOverrideGuard
    {
      ReducedOrderNetworkInterface & net;
      explicit ScopedOverrideGuard(ReducedOrderNetworkInterface & n,
                                   std::vector<double> const &    vals)
        : net(n)
      {
        net.set_override_port_pressures(vals);
      }
      ~ScopedOverrideGuard()
      {
        net.clear_override_port_pressures();
      }
    };

    bool const use_penalized_proj = this->param.penalty_terms_in_separate_step();
    if(use_penalized_proj)
    {
      VectorType velocity_extrapolated;
      if(this->first_coupling_iteration)
      {
        velocity_extrapolated.reinit(velocity[0]);
        for(unsigned int i = 0; i < velocity.size(); ++i)
          velocity_extrapolated.add(this->extra.get_beta(i), velocity[i]);
      }
      else
      {
        velocity_extrapolated = velocity_projection_last_iter;
      }
      pde_operator->update_projection_operator(velocity_extrapolated,
                                               this->get_time_step_size_penalty_step());
    }

    std::vector<double> const zeros(port_ops.n_ports(), 0.0);
    VectorType                zero_phi(pressure_np);
    zero_phi = 0.0;
    VectorType r_proj_base(velocity_np);
    {
      ScopedOverrideGuard zero_guard(*port_ops.get_network(), zeros);
      rhs_projection(r_proj_base, zero_phi);
      if(not this->update_velocity)
      {
        VectorType delta_m(velocity_np);
        VectorType diff_u(velocity_momentum_last_iter);
        diff_u -= velocity_np;
        pde_operator->apply_mass_operator(delta_m, diff_u);
        r_proj_base += delta_m;
      }
      if(use_penalized_proj and this->param.use_continuity_penalty and
         this->param.continuity_penalty_use_boundary_data and
         not this->param.use_incremental_penalty_step())
      {
        pde_operator->rhs_add_projection_operator(r_proj_base, this->get_next_time());
      }
    }

    pde_operator->prepare_implicit_port_ppe_step(r_proj_base, dt_over_g0, use_penalized_proj);

    ScopedOverrideGuard gp0_guard(*port_ops.get_network(), port_ops.get_ppe_base_port_pressures());
    rhs_pressure(rhs);
  }
  else
  {
    rhs_pressure(rhs);
  }

  // calculate initial guess for pressure solve
  if(this->first_coupling_iteration)
  {
    if(this->param.initial_guess_type_pressure_poisson == InitialGuessType::Projection)
    {
      // the extrapolation of the pressure subtracted for the other initial guesses is in the span
      // of the previous pressures, so the projection initial guess is computed for the pressure
      // increment directly
      this->compute_initial_guess_projection(
        pressure_increment,
        pressure,
        vector_projection_pressure,
        this->param.eps_projection_pressure_poisson,
        rhs,
        [&](VectorType & dst, VectorType const & src, double const /* scaling_factor */) {
          pde_operator->apply_laplace_operator(dst, src);
        },
        0.0 /* no scaled part */,
        products_projection_pressure);
    }
    else
    {
      // compute initial guess for the pressure solution p_{n+1} at time t^{n+1} from the
      // previous time steps
      this->compute_initial_guess(pressure_increment,
                                  pressure,
                                  this->param.initial_guess_type_pressure_poisson);

      // incremental formulation
      if(extra_pressure_gradient.get_order() > 0)
      {
        // Subtract extrapolation of pressure since the PPE is solved for the
        // pressure increment phi = p_{n+1} - sum_i (beta_pressure_extra_i * pressure_i),
        // where p_{n+1} is approximated by the initial guess computed above.
        // Note that the divergence correction term in case of the rotational formulation is not
        // considered when calculating a good initial guess for the solution of the PPE,
        // which will slightly increase the number of iterations compared to the standard
        // formulation of the pressure-correction scheme.
        for(unsigned int i = 0; i < extra_pressure_gradient.get_order(); ++i)
        {
          pressure_increment.add(-extra_pressure_gradient.get_beta(i), pressure[i]);
        }
      }
    }
  }
  else
  {
    pressure_increment = pressure_increment_last_iter;
  }

  // solve linear system of equations
  bool const update_preconditioner =
    this->param.update_preconditioner_pressure_poisson and
    ((this->time_step_number - 1) %
       this->param.update_preconditioner_pressure_poisson_every_time_steps ==
     0);

  unsigned int const n_iter =
    implicit_port ? pde_operator->do_solve_pressure_with_implicit_ports(pressure_increment,
                                                                        rhs,
                                                                        update_preconditioner) :
                    pde_operator->solve_pressure(pressure_increment, rhs, update_preconditioner);

  iterations_pressure.first += 1;
  iterations_pressure.second += n_iter;

  // Special case: pressure level is undefined
  // The constant contained in the solution of the singular system of equations is arbitrary. Remove
  // it, since the discrete gradient of a constant entering the projection step does not vanish
  // exactly on curved cells.
  if(pde_operator->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(pressure_increment);

  if(this->store_solution)
    pressure_increment_last_iter = pressure_increment;

  // calculate pressure p^{n+1} from pressure increment
  pressure_update(pressure_increment);

  // Special case: pressure level is undefined
  // Adjust the pressure level in order to allow a calculation of the pressure error.
  // This is necessary because otherwise the pressure solution moves away from the exact solution.
  pde_operator->adjust_pressure_level_if_undefined(pressure_np, this->get_next_time());

  // write output
  if(this->print_solver_info() and not(this->is_test))
  {
    this->pcout << std::endl << "Solve pressure step:";
    print_solver_info_linear(this->pcout, n_iter, timer.wall_time());
  }

  this->timer_tree->insert({"Timeloop", "Pressure step"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::calculate_chi(double & chi) const
{
  if(this->param.formulation_viscous_term == FormulationViscousTerm::LaplaceFormulation)
  {
    chi = 1.0;
  }
  else if(this->param.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation)
  {
    chi = 2.0;
  }
  else
  {
    AssertThrow(this->param.formulation_viscous_term ==
                    FormulationViscousTerm::LaplaceFormulation and
                  this->param.formulation_viscous_term ==
                    FormulationViscousTerm::DivergenceFormulation,
                dealii::ExcMessage("Not implemented!"));
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::rhs_pressure(VectorType & rhs) const
{
  ProfilerScope const scope("Right-hand side");

  /*
   *  I. calculate divergence term
   */
  // divergence of the intermediate velocity of the momentum step. In coupling
  // iterations without an update of the velocity, velocity_np holds the final
  // velocity of an earlier coupling iteration.
  VectorType const & velocity_intermediate =
    this->update_velocity ? velocity_np : velocity_momentum_last_iter;
  VectorType temp(pressure_np);
  pde_operator->evaluate_velocity_divergence_term(temp,
                                                  velocity_intermediate,
                                                  this->get_next_time());

  rhs.equ(-this->bdf.get_gamma0() / this->get_time_step_size(), temp);


  /*
   *  II. calculate terms originating from inhomogeneous parts of boundary face integrals,
   *  i.e., pressure Dirichlet boundary conditions on Gamma_N and
   *  pressure Neumann boundary conditions on Gamma_D (always h=0 for pressure-correction scheme!)
   */
  pde_operator->rhs_ppe_laplace_add(rhs, this->get_next_time());

  // incremental formulation of pressure-correction scheme
  for(unsigned int i = 0; i < extra_pressure_gradient.get_order(); ++i)
  {
    // set temp to zero since rhs_ppe_laplace_add() adds into the vector
    temp = 0.0;
    pde_operator->rhs_ppe_laplace_add_dirichlet_bc_from_dof_vector(temp, pressure_dbc[i]);

    rhs.add(-extra_pressure_gradient.get_beta(i), temp);
  }

  // special case: pressure level is undefined
  // Unclear if this is really necessary, because from a theoretical
  // point of view one would expect that the mean value of the rhs of the
  // presssure Poisson equation is zero if consistent Dirichlet boundary
  // conditions are prescribed.
  // In principle, it works (since the linear system of equations is consistent)
  // but we detected no convergence for some test cases and specific parameters.
  // Hence, for reasons of robustness we also solve a transformed linear system of equations
  // in case of the pressure-correction scheme.

  if(pde_operator->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(rhs);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::pressure_update(VectorType const & pressure_increment)
{
  // First set pressure solution to zero.
  pressure_np = 0.0;

  // Rotational formulation only (this step is performed first in order
  // to avoid the storage of another temporary variable).
  if(this->param.rotational_formulation == true)
  {
    // Automatically sets pressure_np to zero before operator evaluation. The
    // intermediate velocity of the momentum step enters, see rhs_pressure().
    VectorType const & velocity_intermediate =
      this->update_velocity ? velocity_np : velocity_momentum_last_iter;
    pde_operator->evaluate_velocity_divergence_term(pressure_np,
                                                    velocity_intermediate,
                                                    this->get_next_time());

    pde_operator->apply_inverse_pressure_mass_operator(pressure_np, pressure_np);

    double chi = 0.0;
    calculate_chi(chi);

    pressure_np *= -chi * this->param.viscosity;
  }

  // This is done for both the incremental and the non-incremental formulation,
  // the standard and the rotational formulation.
  pressure_np.add(1.0, pressure_increment);

  // Incremental formulation only.

  // add extrapolation of pressure to the pressure-increment solution in order to obtain
  // the pressure solution at the end of the time step, i.e.,
  // p^{n+1} = (pressure_increment)^{n+1} + sum_i (beta_pressure_extrapolation_i * p^{n-i});
  for(unsigned int i = 0; i < extra_pressure_gradient.get_order(); ++i)
  {
    pressure_np.add(extra_pressure_gradient.get_beta(i), pressure[i]);
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::rhs_projection(
  VectorType &       rhs,
  VectorType const & pressure_increment) const
{
  ProfilerScope const scope("Right-hand side");

  /*
   *  I. apply mass operator
   */
  pde_operator->apply_mass_operator(rhs, velocity_np);

  // penalty term of an obstacle, which is part of the inverse mass operator
  pde_operator->apply_immersed_obstacle_add(rhs,
                                            velocity_np,
                                            this->get_time_step_size() / this->bdf.get_gamma0());

  /*
   *  II. calculate pressure gradient term including boundary condition g_p(t_{n+1})
   */
  VectorType temp(rhs);
  pde_operator->evaluate_pressure_gradient_term(temp, pressure_increment, this->get_next_time());

  rhs.add(-this->get_time_step_size() / this->bdf.get_gamma0(), temp);

  /*
   *  III. pressure gradient term: boundary conditions g_p(t_{n-i})
   *       in case of incremental formulation of pressure-correction scheme
   */
  if(this->param.gradp_integrated_by_parts == true and this->param.gradp_use_boundary_data == true)
  {
    for(unsigned int i = 0; i < extra_pressure_gradient.get_order(); ++i)
    {
      // evaluate inhomogeneous parts of boundary face integrals
      // note that the function rhs_...() already includes a factor of -1.0
      pde_operator->rhs_pressure_gradient_term_dirichlet_bc_from_dof_vector(temp, pressure_dbc[i]);

      rhs.add(-extra_pressure_gradient.get_beta(i) * this->get_time_step_size() /
                this->bdf.get_gamma0(),
              temp);
    }
  }

  // The momentum equation contains the penalty terms of the previous velocity and the boundary
  // data already.
  if(this->param.use_incremental_penalty_step())
    rhs.add(this->get_time_step_size_penalty_step(), penalty_terms_previous_velocity);

  // HDIV: values of the normal velocity on Dirichlet boundaries, see
  // SpatialOperatorBase::has_velocity_dirichlet_normal_rows()
  pde_operator->set_velocity_dirichlet_normal_values(rhs, this->get_next_time());
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::projection_step(VectorType const & pressure_increment)
{
  ProfilerScope const scope("Projection step");

  dealii::Timer timer;
  timer.restart();

  // compute right-hand-side vector
  VectorType rhs(velocity_np);
  rhs_projection(rhs, pressure_increment);

  // apply inverse mass operator: this is the solution if no penalty terms are applied
  // and serves as a good initial guess for the case with penalty terms
  pde_operator->apply_inverse_mass_operator_dirichlet_normal(velocity_np, rhs);

  if(this->param.penalty_terms_in_separate_step())
  {
    // The operator with the penalty terms does not contain the obstacle.
    if(pde_operator->has_immersed_obstacle())
    {
      pde_operator->apply_mass_operator(rhs, velocity_np);
      pde_operator->set_velocity_dirichlet_normal_values(rhs, this->get_next_time());
    }

    // extrapolate velocity to time t_{n+1} and use this velocity field to
    // calculate the penalty parameter for the divergence and continuity penalty terms
    VectorType velocity_extrapolated;
    if(this->first_coupling_iteration)
    {
      velocity_extrapolated.reinit(velocity[0]);
      for(unsigned int i = 0; i < velocity.size(); ++i)
        velocity_extrapolated.add(this->extra.get_beta(i), velocity[i]);
    }
    else
    {
      velocity_extrapolated = velocity_projection_last_iter;
    }

    pde_operator->update_projection_operator(velocity_extrapolated,
                                             this->get_time_step_size_penalty_step());

    // add inhomogeneous contributions of continuity penalty term after computing
    // the initial guess for the linear system of equations to make sure that the initial
    // guess is as accurate as possible
    if(this->param.use_continuity_penalty and this->param.continuity_penalty_use_boundary_data and
       not this->param.use_incremental_penalty_step())
      pde_operator->rhs_add_projection_operator(rhs, this->get_next_time());

    // solve linear system of equations
    bool const update_preconditioner =
      this->param.update_preconditioner_projection and
      ((this->time_step_number - 1) %
         this->param.update_preconditioner_projection_every_time_steps ==
       0);

    if(this->first_coupling_iteration == false)
      velocity_np = velocity_projection_last_iter;

    unsigned int const n_iter =
      pde_operator->solve_projection(velocity_np, rhs, update_preconditioner);

    iterations_projection.first += 1;
    iterations_projection.second += n_iter;

    if(this->store_solution)
      velocity_projection_last_iter = velocity_np;

    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << "Solve projection step:";
      print_solver_info_linear(this->pcout, n_iter, timer.wall_time());
    }
  }
  else // no penalty terms
  {
    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << "Solve projection step:";
      print_wall_time(this->pcout, timer.wall_time());
    }
  }

  this->timer_tree->insert({"Timeloop", "Projection step"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::evaluate_convective_term()
{
  dealii::Timer timer;
  timer.restart();

  // evaluate convective term once solution_np is known
  if(this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
  {
    if(this->param.ale_formulation == false) // Eulerian case
    {
      pde_operator->evaluate_convective_term(this->convective_term_np,
                                             velocity_np,
                                             this->get_next_time());
    }
  }

  this->timer_tree->insert({"Timeloop", "Momentum step"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::prepare_vectors_for_next_timestep()
{
  // Record the exact Dirichlet boundary data with which `pressure_np` was solved
  // before committing the end-of-step velocity to the reduced-order network so
  // incremental pressure extrapolation always subtracts the exact boundary trace
  // of `pressure[0]` (including at the end of step 1 when start_with_low_order
  // transitions from order 0 to order 1 on step 2).
  if(order_pressure_extrapolation > 0)
  {
    swap_back_one_step(pressure_dbc);

    // no need to move the mesh here since we still have the mesh Omega_{n+1} at this point!
    pde_operator->interpolate_pressure_dirichlet_bc(pressure_dbc[0], this->get_next_time());
  }

  this->commit_reduced_order_network_step(velocity_np);

  Base::prepare_vectors_for_next_timestep();

  // keep the oldest velocity and pressure for the projection initial guess,
  // the oldest vectors stored for the projection are overwritten below
  if(not vector_projection_velocity.empty())
  {
    swap_back_one_step(vector_projection_velocity);
    vector_projection_velocity[0].swap(velocity.back());
  }
  if(not vector_projection_pressure.empty())
  {
    swap_back_one_step(vector_projection_pressure);
    vector_projection_pressure[0].swap(pressure.back());
  }

  swap_back_one_step(velocity);
  velocity[0].swap(velocity_np);
  products_projection_velocity.swap_back_one_step();

  swap_back_one_step(pressure);
  pressure[0].swap(pressure_np);
  products_projection_pressure.swap_back_one_step();
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::solve_steady_problem()
{
  this->pcout << std::endl << "Starting time loop ..." << std::endl;

  // pseudo-time integration in order to solve steady-state problem
  bool converged = false;

  if(this->param.convergence_criterion_steady_problem ==
     ConvergenceCriterionSteadyProblem::SolutionIncrement)
  {
    VectorType velocity_tmp;
    VectorType pressure_tmp;

    while(not(converged) and this->time < (this->end_time - this->eps) and
          this->get_time_step_number() <= this->param.max_number_of_time_steps)
    {
      // save solution from previous time step
      velocity_tmp = velocity[0];
      pressure_tmp = pressure[0];

      // calculate norm of solution
      double const norm_u = velocity_tmp.l2_norm();
      double const norm_p = pressure_tmp.l2_norm();
      double const norm   = std::sqrt(norm_u * norm_u + norm_p * norm_p);

      // solve time step
      this->do_timestep();

      // calculate increment:
      // increment = solution_{n+1} - solution_{n}
      //           = solution[0] - solution_tmp
      velocity_tmp *= -1.0;
      pressure_tmp *= -1.0;
      velocity_tmp.add(1.0, velocity[0]);
      pressure_tmp.add(1.0, pressure[0]);

      double const incr_u   = velocity_tmp.l2_norm();
      double const incr_p   = pressure_tmp.l2_norm();
      double const incr     = std::sqrt(incr_u * incr_u + incr_p * incr_p);
      double       incr_rel = 1.0;
      if(norm > 1.0e-10)
        incr_rel = incr / norm;

      // write output
      if(this->print_solver_info())
      {
        this->pcout << std::endl
                    << "Norm of solution increment:" << std::endl
                    << "  ||incr_abs|| = " << std::scientific << std::setprecision(10) << incr
                    << std::endl
                    << "  ||incr_rel|| = " << std::scientific << std::setprecision(10) << incr_rel
                    << std::endl;
      }

      // check convergence
      if(incr < this->param.abs_tol_steady or incr_rel < this->param.rel_tol_steady)
      {
        converged = true;
      }
    }
  }
  else if(this->param.convergence_criterion_steady_problem ==
          ConvergenceCriterionSteadyProblem::ResidualSteadyNavierStokes)
  {
    double const initial_residual = evaluate_residual();

    while(not(converged) and this->time < (this->end_time - this->eps) and
          this->get_time_step_number() <= this->param.max_number_of_time_steps)
    {
      this->do_timestep();

      // check convergence by evaluating the residual of
      // the steady-state incompressible Navier-Stokes equations
      double const residual = evaluate_residual();

      if(residual < this->param.abs_tol_steady or
         residual / initial_residual < this->param.rel_tol_steady)
      {
        converged = true;
      }
    }
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("not implemented."));
  }

  AssertThrow(
    converged == true,
    dealii::ExcMessage(
      "Maximum number of time steps or end time exceeded! This might be due to the fact that "
      "(i) the maximum number of time steps is simply too small to reach a steady solution, "
      "(ii) the problem is unsteady so that the applied solution approach is inappropriate, "
      "(iii) some of the solver tolerances are in conflict."));

  this->pcout << std::endl << "... done!" << std::endl;
}

template<int dim, typename Number>
double
TimeIntBDFPressureCorrection<dim, Number>::evaluate_residual()
{
  pde_operator->evaluate_nonlinear_residual_steady(
    velocity_np, pressure_np, velocity[0], pressure[0], this->get_time());

  double const norm_u = velocity_np.l2_norm();
  double const norm_p = pressure_np.l2_norm();

  double residual = std::sqrt(norm_u * norm_u + norm_p * norm_p);

  // write output
  if(this->print_solver_info())
  {
    this->pcout << std::endl
                << "Norm of residual of steady Navier-Stokes equations:" << std::endl
                << "  ||r|| = " << std::scientific << std::setprecision(10) << residual
                << std::endl;
  }

  return residual;
}


template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::print_iterations() const
{
  std::vector<std::string> names;
  std::vector<double>      iterations_avg;

  if(this->param.nonlinear_problem_has_to_be_solved())
  {
    names = {"Momentum (nonlinear)",
             "Momentum (linear accumulated)",
             "Momentum (linear per nonlinear)",
             "Pressure",
             "Projection"};

    iterations_avg.resize(5);
    iterations_avg[0] = (double)std::get<0>(iterations_momentum.second) /
                        std::max(1., (double)iterations_momentum.first);
    iterations_avg[1] = (double)std::get<1>(iterations_momentum.second) /
                        std::max(1., (double)iterations_momentum.first);
    if(iterations_avg[0] > std::numeric_limits<double>::min())
      iterations_avg[2] = iterations_avg[1] / iterations_avg[0];
    else
      iterations_avg[2] = iterations_avg[1];
    iterations_avg[3] =
      (double)iterations_pressure.second / std::max(1., (double)iterations_pressure.first);
    iterations_avg[4] =
      (double)iterations_projection.second / std::max(1., (double)iterations_projection.first);
  }
  else // linear problem
  {
    names = {"Momentum step", "Pressure step", "Projection step"};

    iterations_avg.resize(3);
    iterations_avg[0] = (double)std::get<1>(iterations_momentum.second) /
                        std::max(1., (double)iterations_momentum.first);
    iterations_avg[1] =
      (double)iterations_pressure.second / std::max(1., (double)iterations_pressure.first);
    iterations_avg[2] =
      (double)iterations_projection.second / std::max(1., (double)iterations_projection.first);
  }

  print_list_of_iterations(this->pcout, names, iterations_avg);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::get_monolithic_ppe_initial_guess(
  VectorType & ppe_unknown) const
{
  ppe_unknown.reinit(pressure_np, true /* omit_zeroing_entries */);
  ppe_unknown.copy_locally_owned_data_from(pressure_increment_last_iter);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::evaluate_monolithic_pressure_poisson_rhs(
  VectorType & ppe_rhs)
{
  this->update_velocity = false;

  VectorType zero_velocity;
  pde_operator->initialize_vector_velocity(zero_velocity);
  monolithic_div_bc_base.reinit(pressure_np);
  pde_operator->evaluate_velocity_divergence_term(monolithic_div_bc_base,
                                                  zero_velocity,
                                                  this->get_next_time());

  ppe_rhs.reinit(pressure_np);
  auto const & port_ops = pde_operator->get_reduced_order_port_operators();
  if(port_ops.has_implicit_coupling())
  {
    struct ScopedOverrideGuard
    {
      ReducedOrderNetworkInterface & net;
      explicit ScopedOverrideGuard(ReducedOrderNetworkInterface & n,
                                   std::vector<double> const &    vals)
        : net(n)
      {
        net.set_override_port_pressures(vals);
      }
      ~ScopedOverrideGuard()
      {
        net.clear_override_port_pressures();
      }
    };

    bool const use_penalized_proj = this->param.penalty_terms_in_separate_step();
    if(use_penalized_proj)
    {
      pde_operator->update_projection_operator(velocity_projection_last_iter,
                                               this->get_time_step_size_penalty_step());
    }

    double const              dt_over_g0 = this->get_time_step_size() / this->bdf.get_gamma0();
    std::vector<double> const zeros(port_ops.n_ports(), 0.0);
    VectorType                zero_phi(pressure_np);
    zero_phi = 0.0;
    VectorType r_proj_base(velocity_np);
    {
      ScopedOverrideGuard zero_guard(*port_ops.get_network(), zeros);
      rhs_projection(r_proj_base, zero_phi);
      VectorType delta_m(velocity_np);
      VectorType diff_u(velocity_momentum_last_iter);
      diff_u -= velocity_np;
      pde_operator->apply_mass_operator(delta_m, diff_u);
      r_proj_base += delta_m;
      if(use_penalized_proj and this->param.use_continuity_penalty and
         this->param.continuity_penalty_use_boundary_data and
         not this->param.use_incremental_penalty_step())
      {
        pde_operator->rhs_add_projection_operator(r_proj_base, this->get_next_time());
      }
    }

    pde_operator->prepare_implicit_port_ppe_step(r_proj_base, dt_over_g0, use_penalized_proj);
    ScopedOverrideGuard gp0_guard(*port_ops.get_network(), port_ops.get_ppe_base_port_pressures());
    rhs_pressure(ppe_rhs);
  }
  else
  {
    rhs_pressure(ppe_rhs);
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::evaluate_monolithic_pressure_poisson_rhs_delta(
  VectorType & delta_ppe_rhs,
  VectorType & delta_pressure_rotational,
  bool &       has_rotational_pressure_delta)
{
  VectorType zero_velocity;
  pde_operator->initialize_vector_velocity(zero_velocity);
  VectorType delta_div(pressure_np);
  pde_operator->evaluate_velocity_divergence_term(delta_div, zero_velocity, this->get_next_time());
  delta_div -= monolithic_div_bc_base;

  delta_ppe_rhs.reinit(pressure_np, true /* omit_zeroing_entries */);
  delta_ppe_rhs.equ(-this->bdf.get_gamma0() / this->get_time_step_size(), delta_div);

  if(pde_operator->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(delta_ppe_rhs);

  if(this->param.rotational_formulation)
  {
    has_rotational_pressure_delta = true;
    delta_pressure_rotational.reinit(pressure_np);
    pde_operator->apply_inverse_pressure_mass_operator(delta_pressure_rotational, delta_div);
    double chi = 0.0;
    calculate_chi(chi);
    delta_pressure_rotational *= -chi * this->param.viscosity;
  }
  else
  {
    has_rotational_pressure_delta = false;
  }
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::set_monolithic_pressure_from_ppe_unknown(
  VectorType const & ppe_unknown)
{
  this->update_velocity = false;
  pde_operator->update_implicit_ports_from_ppe_solution(ppe_unknown);
  pressure_update(ppe_unknown);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::apply_monolithic_pressure_poisson_operator(
  VectorType &       dst,
  VectorType const & src) const
{
  pde_operator->apply_monolithic_ppe_operator_with_ports(dst, src);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::apply_monolithic_pressure_poisson_preconditioner(
  VectorType &       dst,
  VectorType const & src,
  bool const         include_ports) const
{
  pde_operator->apply_monolithic_ppe_preconditioner_with_ports(dst, src, include_ports);
}

template<int dim, typename Number>
void
TimeIntBDFPressureCorrection<dim, Number>::commit_monolithic_pressure_structure_step(
  VectorType const & ppe_unknown,
  unsigned int const krylov_iterations)
{
  this->update_velocity = false;
  pde_operator->update_implicit_ports_from_ppe_solution(ppe_unknown);
  pressure_increment_last_iter = ppe_unknown;

  // the constant is arbitrary if the pressure level is undefined, see pressure_step()
  if(pde_operator->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(pressure_increment_last_iter);

  pressure_update(pressure_increment_last_iter);
  pde_operator->adjust_pressure_level_if_undefined(pressure_np, this->get_next_time());

  iterations_pressure.first += 1;
  iterations_pressure.second += krylov_iterations;
}

// instantiations

template class TimeIntBDFPressureCorrection<2, float>;
template class TimeIntBDFPressureCorrection<2, double>;

template class TimeIntBDFPressureCorrection<3, float>;
template class TimeIntBDFPressureCorrection<3, double>;

} // namespace IncNS
} // namespace ExaDG
