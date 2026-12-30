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

#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_dual_splitting.h>
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf_dual_splitting.h>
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
TimeIntBDFDualSplitting<dim, Number>::TimeIntBDFDualSplitting(
  std::shared_ptr<Operator>                       operator_in,
  std::shared_ptr<HelpersALE<dim, Number> const>  helpers_ale_in,
  std::shared_ptr<PostProcessorInterface<Number>> postprocessor_in,
  Parameters const &                              param_in,
  MPI_Comm const &                                mpi_comm_in,
  bool const                                      is_test_in)
  : Base(operator_in, helpers_ale_in, postprocessor_in, param_in, mpi_comm_in, is_test_in),
    pde_operator(operator_in),
    velocity(this->order),
    pressure(this->order),
    vector_projection_velocity(
      this->get_n_vectors_projection_additional(param_in.initial_guess_type_momentum,
                                                param_in.n_vectors_projection_momentum)),
    vector_projection_pressure(
      this->get_n_vectors_projection_additional(param_in.initial_guess_type_pressure_poisson,
                                                param_in.n_vectors_projection_pressure_poisson)),
    velocity_dbc(this->order),
    iterations_pressure({0, 0}),
    iterations_projection({0, 0}),
    iterations_viscous({0, {0, 0}}),
    iterations_penalty({0, 0}),
    iterations_mass({0, 0}),
    extra_pressure_nbc(this->param.order_extrapolation_pressure_nbc,
                       this->param.start_with_low_order)
{
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::update_time_integrator_constants()
{
  // call function of base class to update the standard time integrator constants
  Base::update_time_integrator_constants();

  // update time integrator constants for extrapolation scheme of pressure Neumann bc
  extra_pressure_nbc.update(this->get_time_step_number(),
                            this->adaptive_time_stepping,
                            this->get_time_step_vector());

  // use this function to check the correctness of the time integrator constants
  //    std::cout << "Coefficients extrapolation scheme pressure NBC:" << std::endl;
  //    extra_pressure_nbc.print(this->pcout);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::setup_derived()
{
  Base::setup_derived();

  // velocity_dbc vectors do not have to be initialized in case of a restart, where
  // the vectors are read from restart files.
  if(this->param.restarted_simulation == false)
  {
    initialize_velocity_dbc();
  }
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::get_vectors_serialization(
  std::vector<VectorType const *> & vectors_velocity,
  std::vector<VectorType const *> & vectors_pressure) const
{
  for(unsigned int i = 0; i < velocity_dbc.size(); i++)
  {
    vectors_velocity.push_back(&velocity_dbc[i]);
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

  if(this->param.use_divergence_correction())
    vectors_pressure.push_back(&divergence_correction);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::set_vectors_deserialization(
  std::vector<VectorType> const & vectors_velocity,
  std::vector<VectorType> const & vectors_pressure)
{
  for(unsigned int i = 0; i < velocity_dbc.size(); i++)
  {
    velocity_dbc[i] = vectors_velocity[i];
  }

  // Sequence as in `get_vectors_serialization()`.
  for(unsigned int i = 0; i < vector_projection_velocity.size(); i++)
  {
    vector_projection_velocity[i] = vectors_velocity[velocity_dbc.size() + i];
  }
  for(unsigned int i = 0; i < vector_projection_pressure.size(); i++)
  {
    vector_projection_pressure[i] = vectors_pressure[i];
  }

  if(this->param.use_divergence_correction())
    divergence_correction = vectors_pressure[vector_projection_pressure.size()];
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::update_after_deserialization()
{
  // Update the stored viscosity parameter.
  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
    pde_operator->update_viscosity(velocity[0]);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::collect_amr_vectors(
  std::vector<VectorType *> & vectors_velocity,
  std::vector<VectorType *> & vectors_pressure)
{
  vectors_velocity.push_back(&velocity_np);
  for(auto & v : velocity)
    vectors_velocity.push_back(&v);

  vectors_velocity.push_back(&velocity_dbc_np);
  for(auto & v : velocity_dbc)
    vectors_velocity.push_back(&v);

  for(auto & v : vector_projection_velocity)
    vectors_velocity.push_back(&v);

  if(velocity_convective_last_iter.size() > 0)
    vectors_velocity.push_back(&velocity_convective_last_iter);
  if(velocity_projection_last_iter.size() > 0)
    vectors_velocity.push_back(&velocity_projection_last_iter);
  if(velocity_viscous_last_iter.size() > 0)
    vectors_velocity.push_back(&velocity_viscous_last_iter);

  if(this->param.use_divergence_correction())
    vectors_pressure.push_back(&divergence_correction);

  vectors_pressure.push_back(&pressure_np);
  for(auto & p : pressure)
    vectors_pressure.push_back(&p);

  for(auto & p : vector_projection_pressure)
    vectors_pressure.push_back(&p);

  if(pressure_last_iter.size() > 0)
    vectors_pressure.push_back(&pressure_last_iter);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::post_amr_transfer()
{
  if(products_projection_velocity.is_stored())
    products_projection_velocity.initialize(velocity.size() + vector_projection_velocity.size(),
                                            true /* with_scaled_part */);
  if(products_projection_pressure.is_stored())
    products_projection_pressure.initialize(pressure.size() + vector_projection_pressure.size(),
                                            false /* with_scaled_part */);

  pde_operator->set_velocity_dirichlet_normal_values(velocity_np, this->get_next_time());

  if(pde_operator->get_boundary_descriptor()->velocity->dirichlet_cached_bc.empty())
    pde_operator->interpolate_velocity_dirichlet_bc(velocity_dbc_np, this->get_next_time());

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
TimeIntBDFDualSplitting<dim, Number>::allocate_vectors()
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
  if(this->param.use_divergence_correction())
    pde_operator->initialize_vector_pressure(divergence_correction);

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

  // velocity_dbc
  for(unsigned int i = 0; i < velocity_dbc.size(); ++i)
    pde_operator->initialize_vector_velocity(velocity_dbc[i]);
  pde_operator->initialize_vector_velocity(velocity_dbc_np);
}


template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::initialize_current_solution()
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
TimeIntBDFDualSplitting<dim, Number>::initialize_former_multistep_dof_vectors()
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
TimeIntBDFDualSplitting<dim, Number>::initialize_velocity_dbc()
{
  // fill vector velocity_dbc: The first entry [0] is already needed if start_with_low_order ==
  // true
  if(this->param.ale_formulation)
  {
    this->helpers_ale->move_grid(this->get_time());
    this->helpers_ale->update_pde_operator_after_grid_motion();
  }
  pde_operator->interpolate_velocity_dirichlet_bc(velocity_dbc[0], this->get_time());

  // ... and previous times if start_with_low_order == false
  if(this->start_with_low_order == false)
  {
    for(unsigned int i = 1; i < velocity_dbc.size(); ++i)
    {
      double const time = this->get_time() - double(i) * this->get_time_step_size();
      if(this->param.ale_formulation)
      {
        this->helpers_ale->move_grid(time);
        this->helpers_ale->update_pde_operator_after_grid_motion();
      }
      pde_operator->interpolate_velocity_dirichlet_bc(velocity_dbc[i], time);
    }
  }
}

template<int dim, typename Number>
typename TimeIntBDFDualSplitting<dim, Number>::VectorType const &
TimeIntBDFDualSplitting<dim, Number>::get_velocity() const
{
  return velocity[0];
}

template<int dim, typename Number>
typename TimeIntBDFDualSplitting<dim, Number>::VectorType const &
TimeIntBDFDualSplitting<dim, Number>::get_velocity_np() const
{
  return velocity_np;
}

template<int dim, typename Number>
typename TimeIntBDFDualSplitting<dim, Number>::VectorType const &
TimeIntBDFDualSplitting<dim, Number>::get_pressure() const
{
  return pressure[0];
}

template<int dim, typename Number>
typename TimeIntBDFDualSplitting<dim, Number>::VectorType const &
TimeIntBDFDualSplitting<dim, Number>::get_pressure_np() const
{
  return pressure_np;
}

template<int dim, typename Number>
typename TimeIntBDFDualSplitting<dim, Number>::VectorType const &
TimeIntBDFDualSplitting<dim, Number>::get_velocity(unsigned int i) const
{
  return velocity[i];
}

template<int dim, typename Number>
typename TimeIntBDFDualSplitting<dim, Number>::VectorType const &
TimeIntBDFDualSplitting<dim, Number>::get_pressure(unsigned int i) const
{
  return pressure[i];
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::set_velocity(VectorType const & velocity_in,
                                                   unsigned int const i)
{
  velocity[i] = velocity_in;
  products_projection_velocity.set_outdated(i);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::set_pressure(VectorType const & pressure_in,
                                                   unsigned int const i)
{
  pressure[i] = pressure_in;
  products_projection_pressure.set_outdated(i);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::postprocessing_stability_analysis()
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
TimeIntBDFDualSplitting<dim, Number>::ale_update()
{
  Base::ale_update();

  rhs_pressure_explicit_is_valid = false;
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::do_timestep_solve()
{
  if(this->param.divergence_correction_iterations.is_active())
  {
    AssertThrow(this->update_velocity and this->update_pressure and not(this->jfnk_probe_active),
                dealii::ExcMessage("These iterations of the divergence correction are not "
                                   "implemented for partitioned schemes that update velocity and "
                                   "pressure separately, or for Jacobian-free Newton methods."));

    // The explicit terms and the transport velocity are the same in all passes: the velocity of
    // the first passes is not divergence-free enough to be used there, which would be unstable for
    // high Reynolds numbers.
    if(this->first_coupling_iteration)
      this->divergence_correction_begin = divergence_correction;
    else
      divergence_correction = this->divergence_correction_begin;

    bool const store_solution = this->store_solution;
    this->store_solution      = true;

    if(this->first_coupling_iteration)
      this->divergence_correction_iterations.start();
    else
      start_divergence_correction_iterations();

    bool converged = false;
    while(not converged)
    {
      do_sub_steps();
      converged =
        update_divergence_correction_iterations(this->param.divergence_correction_iterations);
    }

    this->store_solution   = store_solution;
    this->is_repeated_pass = false;
  }
  else
  {
    do_sub_steps();
  }
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::start_divergence_correction_iterations()
{
  this->divergence_correction_iterations.start();
  this->velocity_last_coupling_iteration = velocity_viscous_last_iter;
}

template<int dim, typename Number>
bool
TimeIntBDFDualSplitting<dim, Number>::update_divergence_correction_iterations(
  DivergenceCorrectionIterationsData const & data)
{
  bool const converged = this->divergence_correction_iterations.update(
    divergence_correction,
    [&](VectorType & update, VectorType & rhs, VectorType & pressure_change) {
      pde_operator->compute_divergence_correction(update,
                                                  rhs,
                                                  velocity_np,
                                                  this->get_next_time(),
                                                  this->bdf.get_gamma0() /
                                                    this->get_time_step_size());
      pde_operator->initialize_vector_pressure(pressure_change);
      pde_operator->apply_pressure_poisson_preconditioner(pressure_change, rhs);
    },
    data);
  pde_operator->get_reduced_order_port_operators().update_flow_rate_change(velocity_np);

  this->is_repeated_pass         = true;
  rhs_pressure_explicit_is_valid = false;

  this->print_divergence_correction_iterations(converged);

  return converged;
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::do_sub_steps()
{
  pde_operator->update_immersed_obstacle(this->get_next_time(),
                                         this->get_scaling_factor_time_derivative_term());

  if(this->first_coupling_iteration or (this->update_velocity and this->update_pressure))
    this->prepare_reduced_order_network_step(this->first_coupling_iteration and
                                             not(this->is_repeated_pass));

  // update the vector holding the time derivative of Dirichlet data
  pde_operator->interpolate_velocity_dirichlet_bc(velocity_dbc_np, this->get_next_time());

  // perform the sub-steps of the dual-splitting method
  if(this->update_velocity)
  {
    convective_step();
  }

  if(this->update_pressure)
  {
    pressure_step();
  }

  if(this->update_velocity)
  {
    projection_step();

    viscous_step();

    if(this->param.penalty_terms_in_separate_step())
    {
      penalty_step();
    }

    // evaluate convective term once the final solution at time t_{n+1} is known
    evaluate_convective_term();
  }
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::convective_step()
{
  ProfilerScope const scope("Convective step");

  dealii::Timer timer;
  timer.restart();

  // compute convective term and extrapolate convective term (if not Stokes equations)
  if(this->param.convective_problem())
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

    velocity_np.equ(-this->extra.get_beta(0), this->vec_convective_term[0]);
    for(unsigned int i = 1; i < this->vec_convective_term.size(); ++i)
      velocity_np.add(-this->extra.get_beta(i), this->vec_convective_term[i]);
  }
  else
  {
    velocity_np = 0.0;
  }

  // compute body force vector
  if(this->param.right_hand_side == true)
  {
    // The vector may still be ghosted, e.g., from its use as transport velocity.
    velocity_np.zero_out_ghost_values();

    pde_operator->evaluate_add_body_force_term(velocity_np, this->get_next_time());
  }

  // solve for a combined variable
  // xi := gamma0/dt * u_hat - sum( alpha_i/dt * u_i )
  // apply inverse mass operator
  unsigned int const n_iter_mass =
    pde_operator->apply_inverse_mass_operator(velocity_np, velocity_np);
  iterations_mass.first += 1;
  iterations_mass.second += n_iter_mass;

  // recover gamma0/dt * u_hat from xi by adding
  // sum (alpha_i/dt * u_i),
  // where the last addition is merged with scaling below
  for(unsigned int i = 0; i < velocity.size() - 1; ++i)
  {
    velocity_np.add(this->bdf.get_alpha(i) / this->get_time_step_size(), velocity[i]);
  }

  // compute intermediate velocity u_hat by scaling merged with last
  // addition from above
  velocity_np.sadd(this->get_time_step_size() / this->bdf.get_gamma0(),
                   this->bdf.get_alpha(velocity.size() - 1) / this->bdf.get_gamma0(),
                   velocity.back());

  pde_operator->apply_immersed_obstacle_to_intermediate_velocity(velocity_np);

  if(this->store_solution)
    velocity_convective_last_iter = velocity_np;

  rhs_pressure_explicit_is_valid = false;

  if(this->print_solver_info() and not(this->is_test))
  {
    if(this->param.spatial_discretization == SpatialDiscretization::HDIV)
    {
      this->pcout << std::endl << "Convective step:";
      print_solver_info_linear(this->pcout, n_iter_mass, timer.wall_time());
    }
    else if(this->param.spatial_discretization == SpatialDiscretization::L2)
    {
      this->pcout << std::endl << "Explicit convective step:";
      print_wall_time(this->pcout, timer.wall_time());
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Not implemented."));
    }
  }

  this->timer_tree->insert({"Timeloop", "Convective step"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::evaluate_convective_term()
{
  dealii::Timer timer;
  timer.restart();

  if(this->param.convective_problem())
  {
    if(this->param.ale_formulation == false) // Eulerian case
    {
      pde_operator->evaluate_convective_term(this->convective_term_np,
                                             velocity_np,
                                             this->get_next_time());
    }
  }

  this->timer_tree->insert({"Timeloop", "Convective step"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::pressure_step()
{
  ProfilerScope const scope("Pressure step");

  dealii::Timer timer;
  timer.restart();

  // compute right-hand-side vector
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

    std::vector<double> const zeros(port_ops.n_ports(), 0.0);
    VectorType const          saved_p_np(pressure_np);
    pressure_np = 0.0;
    VectorType r_proj_base(velocity_np);
    {
      ScopedOverrideGuard zero_guard(*port_ops.get_network(), zeros);
      rhs_projection(r_proj_base);
      if(not this->update_velocity)
      {
        VectorType delta_m(velocity_np);
        VectorType diff_u(velocity_convective_last_iter);
        diff_u -= velocity_np;
        pde_operator->apply_mass_operator(delta_m, diff_u);
        r_proj_base += delta_m;
      }
    }
    pressure_np = saved_p_np;

    pde_operator->prepare_implicit_port_ppe_step(r_proj_base, dt_over_g0);
    ScopedOverrideGuard gp0_guard(*port_ops.get_network(), port_ops.get_ppe_base_port_pressures());
    rhs_pressure(rhs);
  }
  else
  {
    rhs_pressure(rhs);
  }

  // compute initial guess for the solver from the previous time steps
  if(this->first_coupling_iteration and not(this->is_repeated_pass))
  {
    if(this->param.initial_guess_type_pressure_poisson == InitialGuessType::Projection)
      this->compute_initial_guess_projection(
        pressure_np,
        pressure,
        vector_projection_pressure,
        this->param.eps_projection_pressure_poisson,
        rhs,
        [&](VectorType & dst, VectorType const & src, double const /* scaling_factor */) {
          pde_operator->apply_laplace_operator(dst, src);
        },
        0.0 /* no scaled part */,
        products_projection_pressure);
    else
      this->compute_initial_guess(pressure_np,
                                  pressure,
                                  this->param.initial_guess_type_pressure_poisson);
  }
  else
  {
    pressure_np = pressure_last_iter;
  }

  // solve linear system of equations
  bool const update_preconditioner =
    this->param.update_preconditioner_pressure_poisson and
    ((this->time_step_number - 1) %
       this->param.update_preconditioner_pressure_poisson_every_time_steps ==
     0);

  unsigned int const n_iter =
    implicit_port ?
      pde_operator->do_solve_pressure_with_implicit_ports(pressure_np, rhs, update_preconditioner) :
      pde_operator->solve_pressure(pressure_np, rhs, update_preconditioner);
  iterations_pressure.first += 1;
  iterations_pressure.second += n_iter;

  // special case: pressure level is undefined
  // Adjust the pressure level in order to allow a calculation of the pressure error.
  // This is necessary because otherwise the pressure solution moves away from the exact solution.
  pde_operator->adjust_pressure_level_if_undefined(pressure_np, this->get_next_time());

  if(this->store_solution)
    pressure_last_iter = pressure_np;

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
TimeIntBDFDualSplitting<dim, Number>::rhs_pressure(VectorType & rhs) const
{
  ProfilerScope const scope("Right-hand side");

  /*
   *  I. calculate all terms that only depend on the intermediate velocity of the
   *  convective step and on solutions of previous time steps. These terms do not
   *  change in coupling iterations without an update of the velocity.
   */
  if(this->update_velocity)
  {
    rhs_pressure_explicit_terms(rhs, velocity_np);
  }
  else
  {
    // velocity_np holds the final velocity of an earlier coupling iteration
    if(not rhs_pressure_explicit_is_valid)
    {
      rhs_pressure_explicit.reinit(rhs, true /* omit_zeroing_entries */);
      rhs_pressure_explicit_terms(rhs_pressure_explicit, velocity_convective_last_iter);
      // the viscosity of the operator is updated by the function above
      rhs_pressure_explicit_is_valid = not this->param.viscosity_is_variable();
    }
    rhs.copy_locally_owned_data_from(rhs_pressure_explicit);
  }

  /*
   *  II. calculate terms originating from inhomogeneous parts of boundary face integrals of Laplace
   *  operator with boundary data at the end of the time step
   */

  // II.1. pressure Dirichlet boundary conditions
  {
    ProfilerScope const scope_laplace("Laplace operator, boundary terms");
    pde_operator->rhs_ppe_laplace_add(rhs, this->get_next_time());
  }

  // II.2. pressure Neumann boundary condition: temporal derivative of velocity,
  //       contribution of the velocity at the end of the time step
  {
    ProfilerScope const scope_acceleration("Acceleration of the boundary");

    VectorType acceleration;
    acceleration.reinit(velocity_dbc_np, true /* omit_zeroing_entries */);
    acceleration.equ(this->bdf.get_gamma0() / this->get_time_step_size(), velocity_dbc_np);
    pde_operator->rhs_ppe_nbc_numerical_time_derivative_add(rhs, acceleration);
  }

  // special case: pressure level is undefined
  // Set mean value of rhs to zero in order to obtain a consistent linear system of equations.
  // This is really necessary for the dual-splitting scheme in contrast to the pressure-correction
  // scheme and coupled solution approach due to the Dirichlet BC prescribed for the intermediate
  // velocity field and the pressure Neumann BC in case of the dual-splitting scheme.
  if(pde_operator->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(rhs);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::rhs_pressure_explicit_terms(
  VectorType &       rhs,
  VectorType const & velocity_intermediate) const
{
  // sum alpha_i/dt * u_i for the velocity on Dirichlet boundaries
  VectorType velocity_dbc_history;
  velocity_dbc_history.reinit(velocity_dbc_np, true /* omit_zeroing_entries */);
  velocity_dbc_history.equ(this->bdf.get_alpha(0) / this->get_time_step_size(), velocity_dbc[0]);
  for(unsigned int i = 1; i < velocity_dbc.size(); ++i)
    velocity_dbc_history.add(this->bdf.get_alpha(i) / this->get_time_step_size(), velocity_dbc[i]);

  /*
   *  I. divergence term
   */

  // homogeneous part of velocity divergence operator
  {
    ProfilerScope const scope_divergence("Divergence");
    pde_operator->apply_velocity_divergence_term(rhs, velocity_intermediate);
    rhs *= -this->bdf.get_gamma0() / this->get_time_step_size();
  }

  // correction of the divergence error of the previous time steps
  if(this->param.use_divergence_correction())
    pde_operator->rhs_ppe_divergence_correction_add(rhs, divergence_correction);

  // inhomogeneous parts of boundary face integrals of velocity divergence operator
  if(this->param.divu_integrated_by_parts == true and this->param.divu_use_boundary_data == true)
  {
    ProfilerScope const scope_boundary("Divergence, boundary terms");

    // sum alpha_i * u_i term: note that the minus sign related to this term is already taken into
    // account in the function rhs() of the divergence operator
    VectorType temp;
    temp.reinit(rhs, true /* omit_zeroing_entries */);
    pde_operator->rhs_velocity_divergence_term_dirichlet_bc_from_dof_vector(temp,
                                                                            velocity_dbc_history);
    rhs.add(1.0, temp);

    // convective term
    if(this->param.convective_problem())
    {
      for(unsigned int i = 0; i < velocity.size(); ++i)
      {
        temp = 0.0;
        pde_operator->rhs_ppe_div_term_convective_term_add(temp, velocity[i]);
        pde_operator->scale_ppe_boundary_term_by_immersed_obstacle_coefficient(temp);
        rhs.add(this->extra.get_beta(i), temp);
      }
    }

    // body force term
    if(this->param.right_hand_side)
      pde_operator->rhs_ppe_div_term_body_forces_add(rhs, this->get_next_time());
  }

  /*
   *  II. pressure Neumann boundary condition
   */

  // II.1. body force vector
  if(this->param.right_hand_side)
  {
    pde_operator->rhs_ppe_nbc_body_force_term_add(rhs, this->get_next_time());
  }

  // II.2. temporal derivative of velocity, contribution of previous time steps
  {
    ProfilerScope const scope_acceleration("Acceleration of the boundary");

    velocity_dbc_history *= -1.0;
    pde_operator->rhs_ppe_nbc_numerical_time_derivative_add(rhs, velocity_dbc_history);
  }

  // II.3. convective term of pressure Neumann boundary condition on Gamma_D:
  //       evaluate convective term and subsequently extrapolate rhs vectors
  //       (the convective term is nonlinear!)
  if(this->param.convective_problem())
  {
    if(this->param.order_extrapolation_pressure_nbc > 0)
    {
      ProfilerScope const scope_convective("Convective term");

      VectorType temp(rhs);
      for(unsigned int i = 0; i < extra_pressure_nbc.get_order(); ++i)
      {
        temp = 0.0;
        pde_operator->rhs_ppe_nbc_convective_add(temp, velocity[i]);
        pde_operator->scale_ppe_boundary_term_by_immersed_obstacle_coefficient(temp);
        rhs.add(this->extra_pressure_nbc.get_beta(i), temp);
      }
    }
  }

  if(this->param.order_extrapolation_pressure_nbc > 0 and this->param.viscous_problem())
  {
    ProfilerScope const scope_viscous("Viscous term");

    // II.4. viscous term of pressure Neumann boundary condition on Gamma_D:
    //       extrapolate velocity, evaluate vorticity, and subsequently evaluate boundary
    //       face integral (this is possible since pressure Neumann BC is linear in vorticity)

    // Prepare velocity extrapolation of lower (stable) order
    VectorType velocity_extrapolated_ppe;
    pde_operator->initialize_vector_velocity(velocity_extrapolated_ppe);
    for(unsigned int i = 0; i < extra_pressure_nbc.get_order(); ++i)
    {
      velocity_extrapolated_ppe.add(this->extra_pressure_nbc.get_beta(i), velocity[i]);
    }

    // Add curl-curl term
    VectorType vorticity_extrapolated_ppe;
    pde_operator->initialize_vector_velocity(vorticity_extrapolated_ppe);
    pde_operator->compute_vorticity(vorticity_extrapolated_ppe, velocity_extrapolated_ppe);

    // The viscous term uses the viscosity of the extrapolated velocity, i.e.,
    // at the same time as the vorticity, and not the one of the previous time
    // step, which is not restored at a restart.
    if(this->param.viscosity_is_variable())
      pde_operator->update_viscosity(velocity_extrapolated_ppe);

    if(pde_operator->has_immersed_obstacle())
    {
      // The equation is multiplied by the coefficient of the Laplace operator.
      VectorType temp;
      temp.reinit(rhs, false /* omit_zeroing_entries */);
      pde_operator->rhs_ppe_nbc_viscous_add(temp, vorticity_extrapolated_ppe);
      pde_operator->scale_ppe_boundary_term_by_immersed_obstacle_coefficient(temp);
      rhs.add(1.0, temp);
    }
    else
    {
      pde_operator->rhs_ppe_nbc_viscous_add(rhs, vorticity_extrapolated_ppe);
    }

    VectorType viscosity_extrapolated_ppe;
    if(this->param.viscosity_is_variable() or this->param.pressure_dirichlet_bc_with_viscous_stress)
    {
      pde_operator->initialize_vector_velocity_scalar(viscosity_extrapolated_ppe);
      pde_operator->access_viscosity(viscosity_extrapolated_ppe);
    }

    // Add variable viscosity terms
    if(this->param.viscosity_is_variable())
    {
      pde_operator->rhs_ppe_variable_viscosity_add(rhs,
                                                   velocity_extrapolated_ppe,
                                                   vorticity_extrapolated_ppe,
                                                   viscosity_extrapolated_ppe);
    }

    // III. normal viscous stress as part of the pressure Dirichlet data
    if(this->param.pressure_dirichlet_bc_with_viscous_stress)
    {
      pde_operator->rhs_ppe_laplace_add_viscous_stress(rhs,
                                                       velocity_extrapolated_ppe,
                                                       viscosity_extrapolated_ppe);
    }

    // Note: the divergence of the convective and body force terms and the
    // divergence of the viscous term for constant viscosity are neglected.
  }
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::projection_step()
{
  ProfilerScope const scope("Projection step");

  dealii::Timer timer;
  timer.restart();

  // compute right-hand-side vector
  VectorType rhs(velocity_np);
  rhs_projection(rhs);

  // The penalty terms are part of the viscous step or a separate step, see
  // Parameters::apply_penalty_terms_in_postprocessing_step.
  unsigned int const n_iter_mass =
    pde_operator->apply_inverse_mass_operator_dirichlet_normal(velocity_np, rhs);
  iterations_mass.first += 1;
  iterations_mass.second += n_iter_mass;

  if(this->print_solver_info() and not(this->is_test))
  {
    if(this->param.spatial_discretization == SpatialDiscretization::HDIV)
    {
      this->pcout << std::endl << "Projection step:";
      print_solver_info_linear(this->pcout, n_iter_mass, timer.wall_time());
    }
    else if(this->param.spatial_discretization == SpatialDiscretization::L2)
    {
      this->pcout << std::endl << "Explicit projection step:";
      print_wall_time(this->pcout, timer.wall_time());
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Not implemented."));
    }
  }

  this->timer_tree->insert({"Timeloop", "Projection step"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::rhs_projection(VectorType & rhs) const
{
  ProfilerScope const scope("Right-hand side");

  /*
   *  I. calculate pressure gradient term
   */
  pde_operator->evaluate_pressure_gradient_term(rhs, pressure_np, this->get_next_time());

  rhs *= -this->get_time_step_size() / this->bdf.get_gamma0();

  /*
   *  II. add mass operator term
   */
  pde_operator->apply_mass_operator_add(rhs, velocity_np);

  // penalty term of an obstacle, which is part of the inverse mass operator
  pde_operator->apply_immersed_obstacle_add(rhs,
                                            velocity_np,
                                            this->get_time_step_size() / this->bdf.get_gamma0());

  // HDIV: values of the normal velocity on Dirichlet boundaries, see
  // SpatialOperatorBase::has_velocity_dirichlet_normal_rows()
  pde_operator->set_velocity_dirichlet_normal_values(rhs, this->get_next_time());
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::prepare_penalty_terms_momentum_step()
{
  if(not(this->param.use_divergence_penalty or this->param.use_continuity_penalty) or
     not(this->param.penalty_terms_in_momentum_equation() or
         this->param.use_incremental_penalty_step()))
    return;

  // extrapolate velocity to time t_n+1 and use this velocity field to calculate the penalty
  // parameters
  VectorType velocity_extrapolated;
  velocity_extrapolated.reinit(velocity[0], true /* omit_zeroing_entries */);
  velocity_extrapolated.equ(this->extra.get_beta(0), velocity[0]);
  for(unsigned int i = 1; i < velocity.size(); ++i)
    velocity_extrapolated.add(this->extra.get_beta(i), velocity[i]);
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
TimeIntBDFDualSplitting<dim, Number>::rhs_add_penalty_terms(VectorType & rhs) const
{
  if(this->param.use_incremental_penalty_step())
    rhs.add(-1.0, penalty_terms_previous_velocity);

  if(this->param.penalty_terms_in_momentum_equation() or this->param.use_incremental_penalty_step())
    pde_operator->rhs_add_penalty_terms(rhs, this->get_next_time());
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::viscous_step()
{
  ProfilerScope const scope("Viscous step");

  dealii::Timer timer;
  timer.restart();

  prepare_penalty_terms_momentum_step();

  // in case we need to iteratively solve a linear or nonlinear system of equations
  if(this->param.viscous_problem() or this->param.non_explicit_convective_problem())
  {
    // store the velocity vector that is needed to compute the rhs vector
    VectorType velocity_rhs = velocity_np;

    // Extrapolate old solution, used by the explicitly treated terms below and, by default, as the
    // initial guess for the solver.
    if(this->first_coupling_iteration)
    {
      velocity_np.equ(this->extra.get_beta(0), velocity[0]);
      for(unsigned int i = 1; i < velocity.size(); ++i)
        velocity_np.add(this->extra.get_beta(i), velocity[i]);
    }
    else
    {
      velocity_np = this->is_repeated_pass ? this->velocity_last_coupling_iteration :
                                             velocity_viscous_last_iter;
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

    if(this->is_repeated_pass)
      velocity_np = velocity_viscous_last_iter;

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
      VectorType rhs(velocity_rhs);
      VectorType transport_velocity_dummy;
      rhs_viscous(rhs, velocity_rhs, transport_velocity_dummy);

      // solve non-linear system of equations
      auto const iter = pde_operator->solve_nonlinear_momentum_equation(
        velocity_np,
        rhs,
        this->get_next_time(),
        update_preconditioner,
        this->get_scaling_factor_time_derivative_term());

      iterations_viscous.first += 1;
      std::get<0>(iterations_viscous.second) += std::get<0>(iter);
      std::get<1>(iterations_viscous.second) += std::get<1>(iter);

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
      // Picard iteration to converge the nonlinear viscous term.
      bool constexpr apply_aitken_relaxation = true;
      unsigned int picard_iterations         = 0;
      unsigned int linear_iterations         = 0;
      bool         converged                 = false;
      double       norm_0                    = 1.0;
      double       relaxation                = 1.0;
      double       relaxation_old            = 1.0;

      VectorType rhs, residual, residual_old, delta_residual, velocity_np_old;
      rhs.reinit(velocity_rhs, false /* omit_zeroing_entries */);

      // Compute the initial residual and update the viscosity.
      if(this->param.nonlinear_viscous_problem())
      {
        residual.reinit(velocity_rhs, false /* omit_zeroing_entries */);
        if constexpr(apply_aitken_relaxation)
        {
          residual_old.reinit(velocity_rhs, false /* omit_zeroing_entries */);
          delta_residual.reinit(velocity_rhs, false /* omit_zeroing_entries */);
          velocity_np_old = velocity_np;
        }

        residual_rhs_viscous(rhs, velocity_rhs);
        this->pde_operator->evaluate_linearized_residual(
          residual,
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
        rhs_viscous(rhs, velocity_rhs, transport_velocity);

        // the projection initial guess needs the right-hand side, so it is computed here
        if(this->first_coupling_iteration and not(this->is_repeated_pass) and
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

        // Solve the linearized problem.
        linear_iterations += pde_operator->solve_linear_momentum_equation(
          velocity_np,
          rhs,
          transport_velocity,
          update_preconditioner,
          this->get_scaling_factor_time_derivative_term());

        if(this->param.nonlinear_viscous_problem())
        {
          // Update the viscosity and compute the residual.
          residual_rhs_viscous(rhs, velocity_rhs);
          this->pde_operator->evaluate_linearized_residual(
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

      iterations_viscous.first += 1;
      std::get<0>(iterations_viscous.second) +=
        this->param.nonlinear_viscous_problem() ? picard_iterations : 0;
      std::get<1>(iterations_viscous.second) += linear_iterations;

      if(this->print_solver_info() and not(this->is_test))
      {
        if(this->param.nonlinear_viscous_problem())
        {
          this->pcout << std::endl << "Solve viscous step (Picard):";
          print_solver_info_nonlinear(this->pcout,
                                      picard_iterations,
                                      linear_iterations,
                                      timer.wall_time());
        }
        else
        {
          this->pcout << std::endl << "Solve viscous step:";
          print_solver_info_linear(this->pcout, linear_iterations, timer.wall_time());
        }
      }
    }

    if(this->store_solution)
      velocity_viscous_last_iter = velocity_np;
  }
  else // no viscous term and no (linearly) implicit convective term, i.e. there is nothing to do in
       // this step of the dual splitting scheme
  {
    // nothing to do
    AssertThrow(this->param.equation_type == EquationType::Euler and
                  this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit,
                dealii::ExcMessage("Logical error."));
  }

  this->timer_tree->insert({"Timeloop", "Viscous step"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::rhs_viscous(VectorType &       rhs,
                                                  VectorType const & velocity_mass_operator,
                                                  VectorType const & transport_velocity) const
{
  ProfilerScope const scope("Right-hand side");

  /*
   *  apply mass operator
   */
  pde_operator->apply_mass_operator_momentum(rhs, velocity_mass_operator);
  rhs *= this->bdf.get_gamma0() / this->get_time_step_size();

  // The projection step contains the penalty term of an obstacle, which is replaced by the implicit
  // term of this step.
  pde_operator->apply_immersed_obstacle_add(rhs, velocity_mass_operator);

  // compensate for explicit convective term taken into account in the first sub-step of the
  // dual-splitting scheme
  if(this->param.non_explicit_convective_problem())
  {
    for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
      rhs.add(this->extra.get_beta(i), this->vec_convective_term[i]);
  }

  if(this->param.implicit_nonlinear_convective_problem())
  {
    // for a nonlinear problem, inhomogeneous contributions are taken into account when evaluating
    // the nonlinear residual
  }
  else // linear problem
  {
    // compute inhomogeneous contributions of linearly implicit convective term
    if(this->param.convective_problem() and
       this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
    {
      pde_operator->rhs_add_convective_term(rhs, transport_velocity, this->get_next_time());
    }

    // inhomogeneous parts of boundary face integrals of viscous operator
    pde_operator->rhs_add_viscous_term(rhs, this->get_next_time());
  }

  rhs_add_penalty_terms(rhs);

  // HDIV: values of the normal velocity on Dirichlet boundaries, see
  // SpatialOperatorBase::has_velocity_dirichlet_normal_rows()
  pde_operator->set_velocity_dirichlet_normal_values(rhs, this->get_next_time());
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::residual_rhs_viscous(
  VectorType &       rhs,
  VectorType const & velocity_mass_operator) const
{
  // Intermediate velocity contribution.
  pde_operator->apply_mass_operator_momentum(rhs, velocity_mass_operator);
  rhs *= this->bdf.get_gamma0() / this->get_time_step_size();

  // The projection step contains the penalty term of an obstacle, which is replaced by the implicit
  // term of this step.
  pde_operator->apply_immersed_obstacle_add(rhs, velocity_mass_operator);

  // compensate for explicit convective term taken into account in the first sub-step of the
  // dual-splitting scheme
  if(this->param.non_explicit_convective_problem())
  {
    for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
    {
      rhs.add(this->extra.get_beta(i), this->vec_convective_term[i]);
    }
  }

  rhs_add_penalty_terms(rhs);

  // HDIV: values of the normal velocity on Dirichlet boundaries, see
  // SpatialOperatorBase::has_velocity_dirichlet_normal_rows()
  pde_operator->set_velocity_dirichlet_normal_values(rhs, this->get_next_time());
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::penalty_step()
{
  ProfilerScope const scope("Penalty step");

  if(this->param.use_divergence_penalty == true or this->param.use_continuity_penalty == true)
  {
    dealii::Timer timer;
    timer.restart();

    // compute right-hand-side vector
    VectorType rhs;
    rhs.reinit(velocity_np, true /* omit_zeroing_entries */);
    pde_operator->apply_mass_operator(rhs, velocity_np);

    // The momentum equation contains the penalty terms of the previous velocity and the
    // boundary data already.
    double const time_step_size_penalty = this->get_time_step_size_penalty_step();
    if(this->param.use_incremental_penalty_step())
      rhs.add(time_step_size_penalty, penalty_terms_previous_velocity);

    // HDIV: values of the normal velocity on Dirichlet boundaries, see
    // SpatialOperatorBase::has_velocity_dirichlet_normal_rows()
    pde_operator->set_velocity_dirichlet_normal_values(rhs, this->get_next_time());

    // extrapolate velocity to time t_n+1 and use this velocity field to
    // calculate the penalty parameter for the divergence and continuity penalty term
    VectorType velocity_extrapolated;
    velocity_extrapolated.reinit(velocity_np, true /* omit_zeroing_entries */);
    velocity_extrapolated.equ(this->extra.get_beta(0), velocity[0]);
    for(unsigned int i = 1; i < velocity.size(); ++i)
      velocity_extrapolated.add(this->extra.get_beta(i), velocity[i]);

    pde_operator->update_projection_operator(velocity_extrapolated, time_step_size_penalty);

    // right-hand side term: add inhomogeneous contributions of continuity penalty operator to
    // rhs-vector if desired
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

    iterations_penalty.first += 1;
    iterations_penalty.second += n_iter;

    if(this->store_solution)
      velocity_projection_last_iter = velocity_np;

    // write output
    if(this->print_solver_info() and not(this->is_test))
    {
      this->pcout << std::endl << "Solve penalty step:";
      print_solver_info_linear(this->pcout, n_iter, timer.wall_time());
    }

    this->timer_tree->insert({"Timeloop", "Penalty step"}, timer.wall_time());
  }
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::prepare_vectors_for_next_timestep()
{
  if(this->param.use_divergence_correction() and
     this->divergence_correction_iterations.get_number_of_passes() == 0)
    pde_operator->update_divergence_correction(divergence_correction,
                                               velocity_np,
                                               this->get_next_time(),
                                               this->bdf.get_gamma0() / this->get_time_step_size());
  pde_operator->get_reduced_order_port_operators().update_flow_rate_change(velocity_np);
  this->commit_reduced_order_network_step(velocity_np);

  this->divergence_correction_iterations.start();
  this->is_repeated_pass = false;

  Base::prepare_vectors_for_next_timestep();

  rhs_pressure_explicit_is_valid = false;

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

  // We also have to care about the history of velocity Dirichlet boundary conditions.
  // Note that velocity_dbc_np has already been updated.
  swap_back_one_step(velocity_dbc);
  velocity_dbc[0].swap(velocity_dbc_np);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::solve_steady_problem()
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
      velocity_tmp = this->velocity[0];
      pressure_tmp = this->pressure[0];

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
      velocity_tmp.add(1.0, this->velocity[0]);
      pressure_tmp.add(1.0, this->pressure[0]);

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
    AssertThrow(this->param.convergence_criterion_steady_problem !=
                  ConvergenceCriterionSteadyProblem::ResidualSteadyNavierStokes,
                dealii::ExcMessage(
                  "This option is not available for the dual splitting scheme. "
                  "Due to splitting errors the solution does not fulfill the "
                  "residual of the steady, incompressible Navier-Stokes equations."));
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
void
TimeIntBDFDualSplitting<dim, Number>::print_iterations() const
{
  std::vector<std::string> names;
  std::vector<double>      iterations_avg;

  if(this->param.nonlinear_problem_has_to_be_solved())
  {
    names = {"Convective step",
             "Pressure step",
             "Projection step",
             "Viscous step (nonlinear)",
             "Viscous step (accumulated)",
             "Viscous step (linear per nonlinear)"};

    iterations_avg.resize(6);
    iterations_avg[0] = 0.0; // explicit convective step
    iterations_avg[1] =
      (double)iterations_pressure.second / std::max(1., (double)iterations_pressure.first);
    iterations_avg[2] =
      (double)iterations_projection.second / std::max(1., (double)iterations_projection.first);
    iterations_avg[3] = (double)std::get<0>(iterations_viscous.second) /
                        std::max(1., (double)iterations_viscous.first);
    iterations_avg[4] = (double)std::get<1>(iterations_viscous.second) /
                        std::max(1., (double)iterations_viscous.first);

    if(iterations_avg[3] > std::numeric_limits<double>::min())
      iterations_avg[5] = iterations_avg[4] / iterations_avg[3];
    else
      iterations_avg[5] = iterations_avg[4];
  }
  else
  {
    names = {"Convective step", "Pressure step", "Projection step", "Viscous step"};

    iterations_avg.resize(4);
    iterations_avg[0] = 0.0; // explicit convective step
    iterations_avg[1] =
      (double)iterations_pressure.second / std::max(1., (double)iterations_pressure.first);
    iterations_avg[2] =
      (double)iterations_projection.second / std::max(1., (double)iterations_projection.first);
    iterations_avg[3] = (double)std::get<1>(iterations_viscous.second) /
                        std::max(1., (double)iterations_viscous.first);
  }

  if(this->param.spatial_discretization == SpatialDiscretization::HDIV)
  {
    names.push_back("Mass solver");
    iterations_avg.push_back(iterations_mass.second / std::max(1., (double)iterations_mass.first));
  }

  if(this->param.penalty_terms_in_separate_step())
  {
    names.push_back("Penalty step");
    iterations_avg.push_back((double)iterations_penalty.second /
                             std::max(1., (double)iterations_penalty.first));
  }

  if(this->divergence_correction_iterations.has_been_used())
  {
    names.push_back("Divergence correction");
    iterations_avg.push_back(
      this->divergence_correction_iterations.get_average_number_of_iterations());
  }

  print_list_of_iterations(this->pcout, names, iterations_avg);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::get_monolithic_ppe_initial_guess(
  VectorType & ppe_unknown) const
{
  ppe_unknown.reinit(pressure_np, true /* omit_zeroing_entries */);
  ppe_unknown.copy_locally_owned_data_from(pressure_last_iter);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::evaluate_monolithic_pressure_poisson_rhs(VectorType & ppe_rhs)
{
  this->update_velocity          = false;
  rhs_pressure_explicit_is_valid = false;
  pde_operator->interpolate_velocity_dirichlet_bc(velocity_dbc_np, this->get_next_time());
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

    double const              dt_over_g0 = this->get_time_step_size() / this->bdf.get_gamma0();
    std::vector<double> const zeros(port_ops.n_ports(), 0.0);
    VectorType const          saved_p_np(pressure_np);
    pressure_np = 0.0;
    VectorType r_proj_base(velocity_np);
    {
      ScopedOverrideGuard zero_guard(*port_ops.get_network(), zeros);
      rhs_projection(r_proj_base);
      VectorType delta_m(velocity_np);
      VectorType diff_u(velocity_convective_last_iter);
      diff_u -= velocity_np;
      pde_operator->apply_mass_operator(delta_m, diff_u);
      r_proj_base += delta_m;
    }
    pressure_np = saved_p_np;

    pde_operator->prepare_implicit_port_ppe_step(r_proj_base, dt_over_g0);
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
TimeIntBDFDualSplitting<dim, Number>::evaluate_monolithic_pressure_poisson_rhs_delta(
  VectorType & delta_ppe_rhs,
  VectorType &,
  bool & has_rotational_pressure_delta)
{
  has_rotational_pressure_delta = false;

  VectorType delta_dbc(velocity_dbc_np);
  pde_operator->interpolate_velocity_dirichlet_bc(delta_dbc, this->get_next_time());
  delta_dbc -= velocity_dbc_np;
  delta_dbc *= this->bdf.get_gamma0() / this->get_time_step_size();

  delta_ppe_rhs.reinit(pressure_np);
  pde_operator->rhs_ppe_nbc_numerical_time_derivative_add(delta_ppe_rhs, delta_dbc);

  if(pde_operator->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(delta_ppe_rhs);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::set_monolithic_pressure_from_ppe_unknown(
  VectorType const & ppe_unknown)
{
  pde_operator->update_implicit_ports_from_ppe_solution(ppe_unknown);
  pressure_np.copy_locally_owned_data_from(ppe_unknown);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::apply_monolithic_pressure_poisson_operator(
  VectorType &       dst,
  VectorType const & src) const
{
  pde_operator->apply_monolithic_ppe_operator_with_ports(dst, src);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::apply_monolithic_pressure_poisson_preconditioner(
  VectorType &       dst,
  VectorType const & src,
  bool const         include_ports) const
{
  pde_operator->apply_monolithic_ppe_preconditioner_with_ports(dst, src, include_ports);
}

template<int dim, typename Number>
void
TimeIntBDFDualSplitting<dim, Number>::commit_monolithic_pressure_structure_step(
  VectorType const & ppe_unknown,
  unsigned int const krylov_iterations)
{
  pde_operator->update_implicit_ports_from_ppe_solution(ppe_unknown);
  pressure_np.copy_locally_owned_data_from(ppe_unknown);
  pde_operator->adjust_pressure_level_if_undefined(pressure_np, this->get_next_time());
  pressure_last_iter = pressure_np;

  iterations_pressure.first += 1;
  iterations_pressure.second += krylov_iterations;
}

// instantiations

template class TimeIntBDFDualSplitting<2, float>;
template class TimeIntBDFDualSplitting<2, double>;

template class TimeIntBDFDualSplitting<3, float>;
template class TimeIntBDFDualSplitting<3, double>;

} // namespace IncNS
} // namespace ExaDG
