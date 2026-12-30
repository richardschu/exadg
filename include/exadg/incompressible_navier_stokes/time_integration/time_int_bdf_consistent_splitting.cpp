/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2025 by the ExaDG authors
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

#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_consistent_splitting.h>
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf_consistent_splitting.h>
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
TimeIntBDFConsistentSplitting<dim, Number>::TimeIntBDFConsistentSplitting(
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
    velocity_divergence(this->order),
    vec_convective_term_div(this->order),
    velocity_dbc(param_in.apply_leray_projection ? 0 : this->order),
    iterations_pressure({0, 0}),
    iterations_projection({0, 0}),
    iterations_viscous({0, {0, 0}}),
    iterations_penalty({0, 0}),
    iterations_mass({0, 0}),
    extra_pressure_nbc(this->param.order_extrapolation_pressure_nbc,
                       this->param.start_with_low_order),
    extra_pressure_rhs(this->param.order_extrapolation_pressure_rhs,
                       this->param.start_with_low_order)
{
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::update_time_integrator_constants()
{
  // call function of base class to update the standard time integrator constants
  Base::update_time_integrator_constants();

  // update time integrator constants for extrapolation scheme of pressure Neumann bc
  extra_pressure_nbc.update(this->get_time_step_number(),
                            this->adaptive_time_stepping,
                            this->get_time_step_vector());

  extra_pressure_rhs.update(this->get_time_step_number(),
                            this->adaptive_time_stepping,
                            this->get_time_step_vector());

  // use this function to check the correctness of the time integrator constants
  //    std::cout << "Coefficients extrapolation scheme pressure NBC:" << std::endl;
  //    extra_pressure_nbc.print(this->pcout);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::setup_derived()
{
  Base::setup_derived();

  // velocity_dbc vectors do not have to be initialized in case of a restart,
  // where the vectors are read from restart files.
  if(this->param.restarted_simulation == false)
  {
    initialize_velocity_dbc();
  }
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::get_vectors_serialization(
  std::vector<VectorType const *> & vectors_velocity,
  std::vector<VectorType const *> & vectors_pressure) const
{
  for(unsigned int i = 0; i < velocity_dbc.size(); i++)
  {
    vectors_velocity.push_back(&velocity_dbc[i]);
  }

  if(this->param.use_divergence_correction())
    vectors_pressure.push_back(&divergence_correction);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::set_vectors_deserialization(
  std::vector<VectorType> const & vectors_velocity,
  std::vector<VectorType> const & vectors_pressure)
{
  for(unsigned int i = 0; i < velocity_dbc.size(); i++)
  {
    velocity_dbc[i] = vectors_velocity[i];
  }

  if(this->param.use_divergence_correction())
    divergence_correction = vectors_pressure[0];
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::allocate_vectors()
{
  Base::allocate_vectors();

  // velocity
  pde_operator->initialize_vector_velocity(velocity_np);
  for(unsigned int i = 0; i < velocity.size(); ++i)
    pde_operator->initialize_vector_velocity(velocity[i]);

  // pressure
  pde_operator->initialize_vector_pressure(pressure_np);
  if(this->param.use_divergence_correction())
    pde_operator->initialize_vector_pressure(divergence_correction);
  for(unsigned int i = 0; i < pressure.size(); ++i)
    pde_operator->initialize_vector_pressure(pressure[i]);

  // velocity divergence
  for(unsigned int i = 0; i < velocity_divergence.size(); ++i)
    pde_operator->initialize_vector_pressure(velocity_divergence[i]);

  // convective term divergence
  for(unsigned int i = 0; i < vec_convective_term_div.size(); ++i)
    pde_operator->initialize_vector_pressure(vec_convective_term_div[i]);

  // velocity_dbc
  if(not this->param.apply_leray_projection)
  {
    for(unsigned int i = 0; i < velocity_dbc.size(); ++i)
      pde_operator->initialize_vector_velocity(velocity_dbc[i]);
    pde_operator->initialize_vector_velocity(velocity_dbc_np);
  }
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::initialize_velocity_dbc()
{
  // Without the Leray projection, the time derivative in the pressure Poisson
  // equation is evaluated from the Dirichlet data of the current and previous
  // time steps. The data is stored at the nodes of the mesh of the respective
  // time, i.e., at fixed mesh points on a moving mesh.
  if(this->param.apply_leray_projection)
    return;

  // fill vector velocity_dbc: The first entry [0] is already needed if
  // start_with_low_order == true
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
void
TimeIntBDFConsistentSplitting<dim, Number>::initialize_current_solution()
{
  if(this->param.ale_formulation)
    this->helpers_ale->move_grid(this->get_time());

  pde_operator->prescribe_initial_conditions(velocity[0], pressure[0], this->get_time());

  // Update the variable viscosity.
  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
    pde_operator->update_viscosity(velocity[0]);

  // Now compute divergence of velocity and convective term. On a moving mesh,
  // they are computed in every time step on the current mesh, see
  // pressure_step().
  if(not this->param.ale_formulation)
  {
    pde_operator->apply_velocity_divergence_term(velocity_divergence[0], velocity[0]);

    pde_operator->apply_convective_divergence_term(vec_convective_term_div[0], velocity[0]);
  }
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::update_after_deserialization()
{
  // Update the stored viscosity parameter.
  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
    pde_operator->update_viscosity(velocity[0]);

  // The divergence terms are not serialized, but recomputed from the velocities
  // as in prepare_vectors_for_next_timestep(). On a moving mesh, they are
  // computed in every time step anyway.
  if(not this->param.ale_formulation)
  {
    for(unsigned int i = 0; i < velocity.size(); ++i)
    {
      if(this->param.apply_leray_projection)
        pde_operator->apply_velocity_divergence_term(velocity_divergence[i], velocity[i]);

      if(this->param.convective_problem())
        pde_operator->apply_convective_divergence_term(vec_convective_term_div[i], velocity[i]);
    }
  }
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::collect_amr_vectors(
  std::vector<VectorType *> & vectors_velocity,
  std::vector<VectorType *> & vectors_pressure)
{
  vectors_velocity.push_back(&velocity_np);
  for(auto & v : velocity)
    vectors_velocity.push_back(&v);

  if(not this->param.apply_leray_projection)
  {
    vectors_velocity.push_back(&velocity_dbc_np);
    for(auto & v : velocity_dbc)
      vectors_velocity.push_back(&v);
  }

  if(velocity_momentum_last_iter.size() > 0)
    vectors_velocity.push_back(&velocity_momentum_last_iter);
  if(velocity_penalty_last_iter.size() > 0)
    vectors_velocity.push_back(&velocity_penalty_last_iter);
  if(monolithic_r_proj_base.size() > 0)
    vectors_velocity.push_back(&monolithic_r_proj_base);

  if(this->param.use_divergence_correction())
    vectors_pressure.push_back(&divergence_correction);

  vectors_pressure.push_back(&pressure_np);
  for(auto & p : pressure)
    vectors_pressure.push_back(&p);

  // The divergence terms of the velocity and of the convective term are
  // computed again after the transfer, see post_amr_transfer() and, for ALE,
  // pressure_step().

  if(pressure_last_iter.size() > 0)
    vectors_pressure.push_back(&pressure_last_iter);
  if(monolithic_ppe_nbc_base.size() > 0)
    vectors_pressure.push_back(&monolithic_ppe_nbc_base);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::post_amr_transfer()
{
  for(auto & d : velocity_divergence)
    pde_operator->initialize_vector_pressure(d);
  for(auto & d : vec_convective_term_div)
    pde_operator->initialize_vector_pressure(d);

  pde_operator->set_velocity_dirichlet_normal_values(velocity_np, this->get_next_time());

  if(not this->param.apply_leray_projection and
     pde_operator->get_boundary_descriptor()->velocity->dirichlet_cached_bc.empty())
  {
    pde_operator->interpolate_velocity_dirichlet_bc(velocity_dbc_np, this->get_next_time());
  }

  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
    pde_operator->update_viscosity(velocity_np);

  if(not this->param.ale_formulation)
  {
    for(unsigned int i = 0; i < velocity.size(); ++i)
    {
      if(this->param.apply_leray_projection)
        pde_operator->apply_velocity_divergence_term(velocity_divergence[i], velocity[i]);

      if(this->param.convective_problem())
        pde_operator->apply_convective_divergence_term(vec_convective_term_div[i], velocity[i]);
    }

    if(this->needs_vector_convective_term)
    {
      pde_operator->evaluate_convective_term(this->convective_term_np,
                                             velocity_np,
                                             this->get_next_time());
    }
  }
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::initialize_former_multistep_dof_vectors()
{
  // Note that the loop begins with i=1.
  for(unsigned int i = 1; i < velocity.size(); ++i)
  {
    if(this->param.ale_formulation)
      this->helpers_ale->move_grid(this->get_previous_time(i));

    pde_operator->prescribe_initial_conditions(velocity[i],
                                               pressure[i],
                                               this->get_previous_time(i));

    // We need to compute this, see initialize_current_solution() for ALE.
    if(not this->param.ale_formulation)
    {
      pde_operator->apply_velocity_divergence_term(velocity_divergence[i], velocity[i]);

      pde_operator->apply_convective_divergence_term(vec_convective_term_div[i], velocity[i]);
    }
  }
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_velocity() const
{
  return velocity[0];
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_velocity_np() const
{
  return velocity_np;
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_pressure() const
{
  return pressure[0];
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_pressure_np() const
{
  return pressure_np;
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_velocity(unsigned int i) const
{
  return velocity[i];
}

template<int dim, typename Number>
typename TimeIntBDFConsistentSplitting<dim, Number>::VectorType const &
TimeIntBDFConsistentSplitting<dim, Number>::get_pressure(unsigned int i) const
{
  return pressure[i];
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::set_velocity(VectorType const & velocity_in,
                                                         unsigned int const i)
{
  velocity[i] = velocity_in;
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::set_pressure(VectorType const & pressure_in,
                                                         unsigned int const i)
{
  pressure[i] = pressure_in;
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::postprocessing_stability_analysis()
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
TimeIntBDFConsistentSplitting<dim, Number>::do_timestep_solve()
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
TimeIntBDFConsistentSplitting<dim, Number>::start_divergence_correction_iterations()
{
  this->divergence_correction_iterations.start();
  this->velocity_last_coupling_iteration = velocity_momentum_last_iter;
}

template<int dim, typename Number>
bool
TimeIntBDFConsistentSplitting<dim, Number>::update_divergence_correction_iterations(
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

  this->is_repeated_pass = true;
  this->print_divergence_correction_iterations(converged);

  return converged;
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::do_sub_steps()
{
  pde_operator->update_immersed_obstacle(this->get_next_time(),
                                         this->get_scaling_factor_time_derivative_term());

  if(this->first_coupling_iteration or (this->update_pressure and this->update_velocity))
    this->prepare_reduced_order_network_step(this->first_coupling_iteration and
                                             not(this->is_repeated_pass));

  // update the vector holding the time derivative of Dirichlet data
  if(not this->param.apply_leray_projection)
    pde_operator->interpolate_velocity_dirichlet_bc(velocity_dbc_np, this->get_next_time());

  auto const &        port_ops      = pde_operator->get_reduced_order_port_operators();
  bool const          implicit_port = port_ops.has_implicit_coupling();
  std::vector<double> gp_ppe;

  // In a partitioned scheme (FSI), a field that is not updated keeps its
  // solution of the previous coupling iteration in pressure_np or velocity_np.
  // gp_ppe holds the port pressures that the outlet traces of pressure_np
  // correspond to: those of this pressure step, or, if the pressure is not
  // updated, the current trial port pressures, which were set together with
  // pressure_np (e.g. by commit_monolithic_pressure_structure_step()).
  if(this->update_pressure)
    pressure_step();
  if(implicit_port)
    gp_ppe = port_ops.get_network()->get_trial_pressure_vector();

  if(this->update_velocity)
  {
    momentum_step();

    if(this->param.penalty_terms_in_separate_step())
      penalty_step();

    this->update_reduced_order_network_trial_velocity(velocity_np);

    // Reconcile the PPE-first pressure field with the final committed momentum/penalty
    // port pressure `g_p(u_{n+1})` using the cached exact harmonic port lifts (0 extra solves).
    // This also applies to a velocity-only update, e.g. the end-of-step velocity
    // pass of `UpdateMethod::ImplicitPressureStructure`.
    if(implicit_port)
    {
      std::vector<double> const & gp_final = port_ops.get_network()->get_trial_pressure_vector();
      std::vector<double>         delta_gp(gp_final.size(), 0.0);
      double                      max_delta = 0.0;
      for(std::size_t k = 0; k < gp_final.size(); ++k)
      {
        delta_gp[k] = gp_final[k] - (k < gp_ppe.size() ? gp_ppe[k] : 0.0);
        max_delta   = std::max(max_delta, std::abs(delta_gp[k]));
      }
      if(max_delta > 0.0)
      {
        pde_operator->apply_harmonic_port_pressure_shift(pressure_np, delta_gp);
        if(this->store_solution)
          pressure_last_iter = pressure_np;
      }
    }

    // evaluate convective term once the final solution at time
    // t_{n+1} is known in the explicit case (Eulerian case only, see
    // momentum_step() for ALE)
    if(this->param.convective_problem() and
       this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit and
       not this->param.ale_formulation)
      evaluate_convective_term();
  }
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::evaluate_convective_term()
{
  dealii::Timer timer;
  timer.restart();

  pde_operator->evaluate_convective_term(this->convective_term_np,
                                         velocity_np,
                                         this->get_next_time());

  this->timer_tree->insert({"Timeloop", "Convective step"}, timer.wall_time());
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::pressure_step()
{
  ProfilerScope const scope("Pressure step");

  dealii::Timer timer;
  timer.restart();

  // On a moving mesh, the divergence of the velocity and of the convective
  // term of the previous time steps are computed on the current mesh, see
  // prepare_vectors_for_next_timestep() for the Eulerian case.
  if(this->param.ale_formulation)
  {
    if(this->param.apply_leray_projection)
      for(unsigned int i = 0; i < velocity_divergence.size(); ++i)
        pde_operator->apply_velocity_divergence_term(velocity_divergence[i], velocity[i]);

    if(this->param.convective_problem())
      for(unsigned int i = 0; i < extra_pressure_rhs.get_order(); ++i)
        pde_operator->apply_convective_divergence_term(vec_convective_term_div[i], velocity[i]);
  }

  // compute right-hand-side vector
  VectorType rhs;
  rhs.reinit(pressure_np, true);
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

    if(this->param.ale_formulation and this->param.convective_problem() and
       this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
    {
      for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
        pde_operator->evaluate_convective_term(this->vec_convective_term[i],
                                               velocity[i],
                                               this->get_next_time());
    }

    prepare_penalty_terms_momentum_step();

    VectorType r_proj_base(velocity_np);
    r_proj_base = 0.0;
    if(this->param.right_hand_side)
      pde_operator->evaluate_add_body_force_term(r_proj_base, this->get_next_time());
    if(this->param.convective_problem() and
       this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
    {
      for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
        r_proj_base.add(-this->extra.get_beta(i), this->vec_convective_term[i]);
    }
    VectorType sum_alphai_ui(velocity[0]);
    sum_alphai_ui.equ(this->bdf.get_alpha(0) / this->get_time_step_size(), velocity[0]);
    for(unsigned int i = 1; i < velocity.size(); ++i)
      sum_alphai_ui.add(this->bdf.get_alpha(i) / this->get_time_step_size(), velocity[i]);
    pde_operator->apply_mass_operator_add(r_proj_base, sum_alphai_ui);
    if(this->param.viscous_problem() and not this->param.implicit_nonlinear_convective_problem())
    {
      VectorType velocity_extra(velocity[0]);
      velocity_extra.equ(this->extra.get_beta(0), velocity[0]);
      for(unsigned int i = 1; i < velocity.size(); ++i)
        velocity_extra.add(this->extra.get_beta(i), velocity[i]);
      if(this->param.viscosity_is_variable())
        pde_operator->update_viscosity(velocity_extra);
      pde_operator->rhs_add_viscous_term(r_proj_base, this->get_next_time());
      VectorType visc_u_extra(velocity_np);
      pde_operator->apply_linear_momentum_operator(visc_u_extra,
                                                   velocity_extra,
                                                   velocity_extra,
                                                   0.0 /* scaling_factor_mass */);
      r_proj_base -= visc_u_extra;
    }

    // Penalty terms, which change the flow rates at the outlets: the momentum operator applied
    // above contains the homogeneous part if the terms are part of the momentum equation.
    if(this->param.use_incremental_penalty_step())
    {
      VectorType velocity_extra(velocity[0]);
      velocity_extra.equ(this->extra.get_beta(0), velocity[0]);
      for(unsigned int i = 1; i < velocity.size(); ++i)
        velocity_extra.add(this->extra.get_beta(i), velocity[i]);
      VectorType penalty_terms(velocity_np);
      pde_operator->apply_penalty_terms(penalty_terms, velocity_extra);
      r_proj_base -= penalty_terms;
    }
    if(this->param.penalty_terms_in_momentum_equation() or
       this->param.use_incremental_penalty_step())
      pde_operator->rhs_add_penalty_terms(r_proj_base, this->get_next_time());

    r_proj_base *= dt_over_g0;
    pde_operator->set_velocity_dirichlet_normal_values(r_proj_base, this->get_next_time());
    if(this->store_solution)
      monolithic_r_proj_base = r_proj_base;

    pde_operator->prepare_implicit_port_ppe_step(r_proj_base, dt_over_g0);
    ScopedOverrideGuard gp0_guard(*port_ops.get_network(), port_ops.get_ppe_base_port_pressures());
    rhs_pressure(rhs);
  }
  else
  {
    rhs_pressure(rhs);
  }

  // extrapolate old solution to get a good initial estimate for the solver
  if(this->first_coupling_iteration and not(this->is_repeated_pass))
  {
    pressure_np.equ(this->extra.get_beta(0), pressure[0]);
    for(unsigned int i = 1; i < pressure.size(); ++i)
    {
      pressure_np.add(this->extra.get_beta(i), pressure[i]);
    }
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
      pde_operator->do_solve_pressure(pressure_np, rhs, update_preconditioner);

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
TimeIntBDFConsistentSplitting<dim, Number>::rhs_pressure(VectorType & rhs) const
{
  ProfilerScope const scope("Right-hand side");

  /*
   *  I. convective extrapolation
   */
  rhs = 0.0;
  if(this->param.convective_problem())
    for(unsigned int i = 0; i < extra_pressure_rhs.get_order(); ++i)
      rhs.add(extra_pressure_rhs.get_beta(i), this->vec_convective_term_div[i]);

  /*
   *  II. forcing term
   */
  if(this->param.right_hand_side)
    pde_operator->rhs_ppe_div_term_body_forces_add(rhs, this->get_next_time());

  /*
   *  III. calculate Leray projection
   */
  if(this->param.apply_leray_projection)
    for(unsigned int i = 0; i < velocity_divergence.size(); ++i)
      rhs.add(-this->bdf.get_alpha(i) / this->get_time_step_size(), velocity_divergence[i]);

  // correction of the divergence error of the previous time steps
  if(this->param.use_divergence_correction())
    pde_operator->rhs_ppe_divergence_correction_add(rhs, divergence_correction);

  /*
   *  IV. handle consistent boundary condition
   */
  /*
   *  IV.1 extrapolate speed and compute curl-curl term and time derivative term
   */
  VectorType velocity_extra;
  velocity_extra.reinit(velocity_np, true);
  velocity_extra.equ(this->extra_pressure_nbc.get_beta(0), velocity[0]);
  for(unsigned int i = 1; i < extra_pressure_nbc.get_order(); ++i)
  {
    velocity_extra.add(this->extra_pressure_nbc.get_beta(i), velocity[i]);
  }

  VectorType vorticity;
  vorticity.reinit(velocity_extra);
  pde_operator->compute_vorticity(vorticity, velocity_extra);

  // The viscous terms use the viscosity of the extrapolated velocity, i.e., at
  // the same time as the vorticity.
  bool const variable_viscosity =
    this->param.viscous_problem() and this->param.viscosity_is_variable();
  if(variable_viscosity)
    pde_operator->update_viscosity(velocity_extra);

  // Now actually add the curl-curl term and the time derivative to the rhs.
  // With the Leray projection, the contributions of the previous time steps
  // are part of the Leray projection term, such that only the Dirichlet data
  // at t_{n+1} enters here.
  if(this->param.apply_leray_projection)
  {
    pde_operator->rhs_ppe_nbc_add(rhs,
                                  vorticity,
                                  this->get_next_time(),
                                  this->bdf.get_gamma0() / this->get_time_step_size());
  }
  else
  {
    pde_operator->rhs_ppe_nbc_add(rhs, vorticity, this->get_next_time(), 0.0 /* gamma0_dt */);

    // Without the Leray projection, the full BDF time derivative of the
    // Dirichlet data is used. On a moving mesh, this is the time derivative at
    // fixed mesh points, and the temporal order of accuracy is reduced, see
    // OperatorConsistentSplitting::use_ale_form_convective_term().
    VectorType acceleration(velocity_dbc_np);
    compute_bdf_time_derivative(
      acceleration, velocity_dbc_np, velocity_dbc, this->bdf, this->get_time_step_size());
    pde_operator->rhs_ppe_nbc_numerical_time_derivative_add(rhs, acceleration);
  }

  // IV.2. terms of a variable viscosity, using the viscosity gradient of the
  // viscosity projected onto the velocity scalar field
  if(variable_viscosity)
  {
    VectorType viscosity;
    pde_operator->initialize_vector_velocity_scalar(viscosity);
    pde_operator->access_viscosity(viscosity);
    pde_operator->rhs_ppe_variable_viscosity_add(rhs, velocity_extra, viscosity);
  }

  // IV.3. pressure Dirichlet boundary conditions
  pde_operator->do_rhs_ppe_laplace_add(rhs, this->get_next_time());

  // IV.4. normal viscous stress as part of the pressure Dirichlet data
  if(this->param.viscous_problem() and this->param.pressure_dirichlet_bc_with_viscous_stress)
  {
    VectorType viscosity;
    pde_operator->initialize_vector_velocity_scalar(viscosity);
    pde_operator->access_viscosity(viscosity);
    pde_operator->rhs_ppe_laplace_add_viscous_stress(rhs, velocity_extra, viscosity);
  }

  // V. penalty term of an obstacle
  if(pde_operator->has_immersed_obstacle())
    rhs_pressure_add_immersed_obstacle(rhs, vorticity);

  // special case: pressure level is undefined
  // Set mean value of rhs to zero in order to obtain a consistent linear system of equations.
  // This is really necessary for the Consistent-splitting scheme in contrast to the
  // pressure-correction scheme and coupled solution approach due to the Dirichlet BC prescribed for
  // the intermediate velocity field and the pressure Neumann BC in case of the Consistent-splitting
  // scheme.
  if(pde_operator->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(rhs);
}


template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::rhs_pressure_add_immersed_obstacle(
  VectorType &       rhs,
  VectorType const & vorticity) const
{
  // velocity u_hat of an explicit time step without pressure gradient, viscous term, and obstacle
  VectorType velocity_hat;
  velocity_hat.reinit(velocity_np, false /* omit_zeroing_entries */);

  if(this->param.convective_problem())
  {
    VectorType velocity_extra;
    velocity_extra.reinit(velocity_np, true /* omit_zeroing_entries */);
    velocity_extra.equ(extra_pressure_rhs.get_beta(0), velocity[0]);
    for(unsigned int i = 1; i < extra_pressure_rhs.get_order(); ++i)
      velocity_extra.add(extra_pressure_rhs.get_beta(i), velocity[i]);
    pde_operator->evaluate_convective_term(velocity_hat, velocity_extra, this->get_next_time());
    velocity_hat *= -1.0;
  }
  if(this->param.right_hand_side)
    pde_operator->evaluate_add_body_force_term(velocity_hat, this->get_next_time());

  pde_operator->apply_inverse_mass_operator(velocity_hat, velocity_hat);

  for(unsigned int i = 0; i < velocity.size(); ++i)
    velocity_hat.add(this->bdf.get_alpha(i) / this->get_time_step_size(), velocity[i]);
  velocity_hat *= this->get_time_step_size() / this->bdf.get_gamma0();

  // The obstacle changes this velocity, and hence the divergence that the pressure has to remove.
  VectorType velocity_change(velocity_hat);
  pde_operator->apply_immersed_obstacle_to_intermediate_velocity(velocity_change);
  velocity_change -= velocity_hat;

  VectorType divergence;
  divergence.reinit(rhs, true /* omit_zeroing_entries */);
  pde_operator->apply_velocity_divergence_term(divergence, velocity_change);
  rhs.add(-this->bdf.get_gamma0() / this->get_time_step_size(), divergence);

  VectorType viscous_term;
  viscous_term.reinit(rhs, false /* omit_zeroing_entries */);
  pde_operator->rhs_ppe_nbc_add(viscous_term,
                                vorticity,
                                this->get_next_time(),
                                0.0 /* gamma0_dt */);
  rhs.add(-1.0, viscous_term);
  pde_operator->scale_ppe_boundary_term_by_immersed_obstacle_coefficient(viscous_term);
  rhs.add(1.0, viscous_term);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::prepare_penalty_terms_momentum_step()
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
TimeIntBDFConsistentSplitting<dim, Number>::rhs_add_penalty_terms(VectorType & rhs) const
{
  if(this->param.use_incremental_penalty_step())
    rhs.add(-1.0, penalty_terms_previous_velocity);

  if(this->param.penalty_terms_in_momentum_equation() or this->param.use_incremental_penalty_step())
    pde_operator->rhs_add_penalty_terms(rhs, this->get_next_time());
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::momentum_step()
{
  ProfilerScope const scope("Momentum step");

  dealii::Timer timer;
  timer.restart();

  // Implicit coupling to reduced-order models at the outlets: the models are part of the
  // momentum equation. With the correction of the divergence error, the pressures at the
  // outlets are the ones of the pressure step, which fulfills the equations of the models
  // already. The models use flow rates without the part caused by the divergence of the
  // velocity, which is only known for the previous time step here. Models with a large
  // resistance as part of the momentum equation would then be unstable.
  struct ScopedMomentumPortGuard
  {
    ReducedOrderPortOperators<dim, Number> & port_ops;
    bool                                     active;

    ScopedMomentumPortGuard(ReducedOrderPortOperators<dim, Number> & ops,
                            bool const                               use_pressures_of_pressure_step)
      : port_ops(ops), active(ops.has_implicit_coupling())
    {
      if(active)
      {
        std::vector<double> const pressures =
          use_pressures_of_pressure_step ? port_ops.get_network()->get_trial_pressure_vector() :
                                           port_ops.get_history_pressures();
        port_ops.get_network()->set_evaluation_stage(PortPressureEvaluationStage::ImplicitRhs);
        port_ops.get_network()->set_override_port_pressures(pressures);
        port_ops.set_momentum_coupling_active(not use_pressures_of_pressure_step);
      }
    }

    ~ScopedMomentumPortGuard()
    {
      if(active)
      {
        port_ops.set_momentum_coupling_active(false);
        port_ops.get_network()->clear_override_port_pressures();
        port_ops.get_network()->set_evaluation_stage(
          PortPressureEvaluationStage::PredictorOrCurrent);
      }
    }
  };

  ScopedMomentumPortGuard port_guard(pde_operator->get_reduced_order_port_operators(),
                                     this->param.use_divergence_correction());

  // On a moving mesh, the explicit convective term of the previous time steps
  // is evaluated on the current mesh, see do_timestep_solve() for the Eulerian
  // case.
  if(this->param.ale_formulation and this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
  {
    for(unsigned int i = 0; i < this->vec_convective_term.size(); ++i)
    {
      // in a general setting, we only know the boundary conditions at time
      // t_{n+1}
      pde_operator->evaluate_convective_term(this->vec_convective_term[i],
                                             velocity[i],
                                             this->get_next_time());
    }
  }

  prepare_penalty_terms_momentum_step();

  // in case we need to iteratively solve a linear or nonlinear system of equations
  if(this->param.viscous_problem() or this->param.non_explicit_convective_problem())
  {
    // Extrapolate old solutions to get a good initial estimate for the solver.
    if(this->first_coupling_iteration)
    {
      velocity_np.equ(this->extra.get_beta(0), velocity[0]);
      for(unsigned int i = 1; i < velocity.size(); ++i)
      {
        velocity_np.add(this->extra.get_beta(i), velocity[i]);
      }
    }
    else
    {
      velocity_np = this->is_repeated_pass ? this->velocity_last_coupling_iteration :
                                             velocity_momentum_last_iter;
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
      VectorType rhs;
      rhs.reinit(velocity_np, true /* omit_zeroing_entries */);
      VectorType transport_velocity_dummy;
      rhs_momentum(rhs, transport_velocity_dummy);

      if(this->is_repeated_pass)
        velocity_np = velocity_momentum_last_iter;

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
      // linearly implicit convective term: use extrapolated/stored velocity as transport velocity
      VectorType transport_velocity;
      if(this->param.convective_problem() and
         this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
      {
        transport_velocity = velocity_np;
      }

      if(this->is_repeated_pass)
        velocity_np = velocity_momentum_last_iter;

      // Picard iteration to converge the nonlinear viscous term, as in the dual
      // splitting and pressure-correction schemes.
      bool constexpr apply_aitken_relaxation = true;
      unsigned int picard_iterations         = 0;
      unsigned int linear_iterations         = 0;
      bool         converged                 = false;
      double       norm_0                    = 1.0;
      double       relaxation                = 1.0;
      double       relaxation_old            = 1.0;

      VectorType rhs, residual, residual_old, delta_residual, velocity_np_old;
      rhs.reinit(velocity_np, true /* omit_zeroing_entries */);

      // Compute the initial residual.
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

      iterations_viscous.first += 1;
      std::get<0>(iterations_viscous.second) +=
        this->param.nonlinear_viscous_problem() ? picard_iterations : 0;
      std::get<1>(iterations_viscous.second) += linear_iterations;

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
    VectorType rhs;
    rhs.reinit(velocity_np, true /* omit_zeroing_entries */);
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
TimeIntBDFConsistentSplitting<dim, Number>::rhs_momentum(VectorType &       rhs,
                                                         VectorType const & transport_velocity,
                                                         bool const residual_evaluation) const
{
  ProfilerScope const scope("Right-hand side");

  /*
   *  Pressure gradient term
   */
  pde_operator->evaluate_pressure_gradient_term(rhs, pressure_np, this->get_next_time());

  rhs *= -1.0;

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
TimeIntBDFConsistentSplitting<dim, Number>::penalty_step()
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

    if(not this->first_coupling_iteration)
      velocity_np = velocity_penalty_last_iter;

    unsigned int const n_iter =
      pde_operator->solve_projection(velocity_np, rhs, update_preconditioner);

    iterations_penalty.first += 1;
    iterations_penalty.second += n_iter;

    if(this->store_solution)
      velocity_penalty_last_iter = velocity_np;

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
TimeIntBDFConsistentSplitting<dim, Number>::prepare_vectors_for_next_timestep()
{
  if(this->param.use_divergence_correction() and
     this->divergence_correction_iterations.get_number_of_passes() == 0)
    pde_operator->update_divergence_correction(divergence_correction,
                                               velocity_np,
                                               this->get_next_time(),
                                               this->bdf.get_gamma0() / this->get_time_step_size());
  this->commit_reduced_order_network_step(velocity_np);

  this->divergence_correction_iterations.start();
  this->is_repeated_pass = false;

  Base::prepare_vectors_for_next_timestep();

  swap_back_one_step(velocity);
  velocity[0].swap(velocity_np);

  swap_back_one_step(pressure);
  pressure[0].swap(pressure_np);

  // Note that velocity_dbc_np has already been updated.
  if(not this->param.apply_leray_projection)
  {
    swap_back_one_step(velocity_dbc);
    velocity_dbc[0].swap(velocity_dbc_np);
  }

  // On a moving mesh, the divergence terms are computed on the current mesh in
  // pressure_step().
  if(not this->param.ale_formulation)
  {
    // Compute the divergence of the velocity for the next timestep
    if(this->param.apply_leray_projection)
    {
      swap_back_one_step(velocity_divergence);
      pde_operator->apply_velocity_divergence_term(velocity_divergence[0], velocity[0]);
    }

    // Compute divergence of convective term
    if(this->param.convective_problem())
    {
      swap_back_one_step(vec_convective_term_div);
      pde_operator->apply_convective_divergence_term(vec_convective_term_div[0], velocity[0]);
    }
  }
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::solve_steady_problem()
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
                  "This option is not available for the consistent splitting scheme. "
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
TimeIntBDFConsistentSplitting<dim, Number>::print_iterations() const
{
  std::vector<std::string> names;
  std::vector<double>      iterations_avg;

  if(this->param.nonlinear_problem_has_to_be_solved())
  {
    names = {"Pressure step",
             "Momentum step (nonlinear)",
             "Momentum step (accumulated)",
             "Momentum step (linear per nonlinear)"};

    iterations_avg.resize(4);
    iterations_avg[0] =
      (double)iterations_pressure.second / std::max(1., (double)iterations_pressure.first);
    iterations_avg[1] = (double)std::get<0>(iterations_viscous.second) /
                        std::max(1., (double)iterations_viscous.first);
    iterations_avg[2] = (double)std::get<1>(iterations_viscous.second) /
                        std::max(1., (double)iterations_viscous.first);

    if(iterations_avg[1] > std::numeric_limits<double>::min())
      iterations_avg[3] = iterations_avg[2] / iterations_avg[1];
    else
      iterations_avg[3] = iterations_avg[2];
  }
  else
  {
    names = {"Pressure step", "Momentum step"};

    iterations_avg.resize(2);
    iterations_avg[0] =
      (double)iterations_pressure.second / std::max(1., (double)iterations_pressure.first);
    iterations_avg[1] = (double)std::get<1>(iterations_viscous.second) /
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
TimeIntBDFConsistentSplitting<dim, Number>::get_monolithic_ppe_initial_guess(
  VectorType & ppe_unknown) const
{
  ppe_unknown.reinit(pressure_np, true /* omit_zeroing_entries */);
  ppe_unknown.copy_locally_owned_data_from(pressure_last_iter);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::evaluate_monolithic_pressure_poisson_rhs(
  VectorType & ppe_rhs)
{
  this->update_velocity = false;

  if(this->param.apply_leray_projection)
  {
    VectorType zero_vorticity;
    pde_operator->initialize_vector_velocity(zero_vorticity);
    monolithic_ppe_nbc_base.reinit(pressure_np);
    pde_operator->rhs_ppe_nbc_add(monolithic_ppe_nbc_base,
                                  zero_vorticity,
                                  this->get_next_time(),
                                  this->bdf.get_gamma0() / this->get_time_step_size());
  }
  else
  {
    pde_operator->interpolate_velocity_dirichlet_bc(velocity_dbc_np, this->get_next_time());
  }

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

    double const dt_over_g0 = this->get_time_step_size() / this->bdf.get_gamma0();
    pde_operator->prepare_implicit_port_ppe_step(monolithic_r_proj_base, dt_over_g0);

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
TimeIntBDFConsistentSplitting<dim, Number>::evaluate_monolithic_pressure_poisson_rhs_delta(
  VectorType & delta_ppe_rhs,
  VectorType &,
  bool & has_rotational_pressure_delta)
{
  has_rotational_pressure_delta = false;
  delta_ppe_rhs.reinit(pressure_np);

  if(this->param.apply_leray_projection)
  {
    VectorType zero_vorticity;
    pde_operator->initialize_vector_velocity(zero_vorticity);
    pde_operator->rhs_ppe_nbc_add(delta_ppe_rhs,
                                  zero_vorticity,
                                  this->get_next_time(),
                                  this->bdf.get_gamma0() / this->get_time_step_size());
    delta_ppe_rhs -= monolithic_ppe_nbc_base;
  }
  else
  {
    VectorType delta_dbc(velocity_dbc_np);
    pde_operator->interpolate_velocity_dirichlet_bc(delta_dbc, this->get_next_time());
    delta_dbc -= velocity_dbc_np;
    delta_dbc *= this->bdf.get_gamma0() / this->get_time_step_size();
    pde_operator->rhs_ppe_nbc_numerical_time_derivative_add(delta_ppe_rhs, delta_dbc);
  }

  if(pde_operator->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(delta_ppe_rhs);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::set_monolithic_pressure_from_ppe_unknown(
  VectorType const & ppe_unknown)
{
  pde_operator->update_implicit_ports_from_ppe_solution(ppe_unknown);
  pressure_np.copy_locally_owned_data_from(ppe_unknown);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::apply_monolithic_pressure_poisson_operator(
  VectorType &       dst,
  VectorType const & src) const
{
  pde_operator->apply_monolithic_ppe_operator_with_ports(dst, src);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::apply_monolithic_pressure_poisson_preconditioner(
  VectorType &       dst,
  VectorType const & src,
  bool const         include_ports) const
{
  pde_operator->apply_monolithic_ppe_preconditioner_with_ports(dst, src, include_ports);
}

template<int dim, typename Number>
void
TimeIntBDFConsistentSplitting<dim, Number>::commit_monolithic_pressure_structure_step(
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

template class TimeIntBDFConsistentSplitting<2, float>;
template class TimeIntBDFConsistentSplitting<2, double>;

template class TimeIntBDFConsistentSplitting<3, float>;
template class TimeIntBDFConsistentSplitting<3, double>;

} // namespace IncNS
} // namespace ExaDG
