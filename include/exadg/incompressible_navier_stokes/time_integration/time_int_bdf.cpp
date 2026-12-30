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

#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor_interface.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/spatial_operator_base.h>
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/solvers_and_preconditioners/utilities/linear_algebra.h>
#include <exadg/time_integration/restart.h>
#include <exadg/time_integration/time_step_calculation.h>
#include <exadg/time_integration/vector_handling.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
double
TimeIntBDF<dim, Number>::get_time_step_size_penalty_step() const
{
  return param.use_incremental_penalty_step() ?
           this->get_time_step_size() / this->bdf.get_gamma0() :
           this->get_time_step_size();
}

template<int dim, typename Number>
TimeIntBDF<dim, Number>::TimeIntBDF(
  std::shared_ptr<SpatialOperatorBase<dim, Number>> operator_in,
  std::shared_ptr<HelpersALE<dim, Number> const>    helpers_ale_in,
  std::shared_ptr<PostProcessorInterface<Number>>   postprocessor_in,
  Parameters const &                                param_in,
  MPI_Comm const &                                  mpi_comm_in,
  bool const                                        is_test_in)
  : TimeIntBDFBase(param_in.start_time,
                   param_in.end_time,
                   param_in.max_number_of_time_steps,
                   param_in.order_time_integrator,
                   param_in.start_with_low_order,
                   param_in.adaptive_time_stepping,
                   param_in.restart_data,
                   mpi_comm_in,
                   is_test_in),
    param(param_in),
    refine_steps_time(param_in.n_refine_time),
    cfl(param.cfl / std::pow(2.0, refine_steps_time)),
    operator_base(operator_in),
    vec_convective_term(this->order),
    first_coupling_iteration(true),
    store_solution(false),
    is_repeated_pass(false),
    update_velocity(true),
    update_pressure(true),
    helpers_ale(helpers_ale_in),
    postprocessor(postprocessor_in),
    vec_grid_coordinates(param_in.order_time_integrator)
{
  needs_vector_convective_term =
    this->param.convective_problem() and
    (this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit or
     this->param.temporal_discretization == TemporalDiscretization::BDFDualSplitting);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::allocate_vectors()
{
  // convective term
  if(needs_vector_convective_term)
  {
    for(unsigned int i = 0; i < vec_convective_term.size(); ++i)
      this->operator_base->initialize_vector_velocity(vec_convective_term[i]);

    if(param.ale_formulation == false)
    {
      this->operator_base->initialize_vector_velocity(convective_term_np);
    }
  }

  if(param.ale_formulation == true)
  {
    this->operator_base->initialize_vector_velocity(grid_velocity);

    this->operator_base->initialize_vector_velocity(grid_coordinates_np);

    for(unsigned int i = 0; i < vec_grid_coordinates.size(); ++i)
      this->operator_base->initialize_vector_velocity(vec_grid_coordinates[i]);
  }
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::setup_derived()
{
  // In the case of an arbitrary Lagrangian-Eulerian formulation:
  if(param.ale_formulation and param.restarted_simulation == false)
  {
    // compute the grid coordinates at start time (and at previous times in case of
    // start_with_low_order == false)

    helpers_ale->move_grid(this->get_time());
    helpers_ale->fill_grid_coordinates_vector(vec_grid_coordinates[0],
                                              this->operator_base->get_dof_handler_u());

    if(this->start_with_low_order == false)
    {
      // compute grid coordinates at previous times (start with 1!)
      for(unsigned int i = 1; i < this->order; ++i)
      {
        helpers_ale->move_grid(this->get_previous_time(i));
        helpers_ale->fill_grid_coordinates_vector(vec_grid_coordinates[i],
                                                  this->operator_base->get_dof_handler_u());
      }
    }
  }
  else if(param.ale_formulation and param.restarted_simulation and
          param.mesh_movement_type == MeshMovementType::Function)
  {
    helpers_ale->move_grid(this->get_time());
    helpers_ale->update_pde_operator_after_grid_motion();
  }

  if(needs_vector_convective_term)
  {
    // vec_convective_term does not have to be initialized in ALE case (the convective
    // term is recomputed in each time step for all previous times on the new mesh).
    // vec_convective_term does not have to be initialized in case of a restart, where
    // the vectors are read from memory.
    if(this->param.ale_formulation == false and this->param.restarted_simulation == false)
    {
      initialize_vec_convective_term();
    }
  }

  if(this->param.restarted_simulation == false)
  {
    initialize_reduced_order_network();
  }
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::initialize_reduced_order_network()
{
  auto const & port_ops = this->operator_base->get_reduced_order_port_operators();
  if(not port_ops.has_ports())
    return;

  auto const & network = port_ops.get_network();
  if(not network->has_time_integrator_managed_ports())
    return;

  std::vector<double> Q_init;
  port_ops.compute_flow_rates(this->get_velocity(), Q_init);
  network->initialize_from_initial_flow_rates(Q_init, this->get_time(), this->order);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::prepare_reduced_order_network_step(bool const reset_trial_to_prediction)
{
  auto const & port_ops = this->operator_base->get_reduced_order_port_operators();
  if(not port_ops.has_ports())
    return;

  port_ops.get_network()->prepare_time_step(
    this->get_time(), this->get_next_time(), this->bdf, this->extra, reset_trial_to_prediction);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::update_reduced_order_network_trial_velocity(
  VectorType const & velocity_trial_np)
{
  auto const & port_ops = this->operator_base->get_reduced_order_port_operators();
  if(not port_ops.has_implicit_coupling())
    return;

  std::vector<double> Q_trial;
  port_ops.compute_flow_rates(velocity_trial_np, Q_trial);
  port_ops.subtract_flow_rate_divergence(Q_trial);
  port_ops.get_network()->update_trial_flow_rates(Q_trial);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::commit_reduced_order_network_step(VectorType const & velocity_final_np)
{
  auto const & port_ops = this->operator_base->get_reduced_order_port_operators();
  if(not port_ops.has_ports())
    return;

  auto const & network = port_ops.get_network();
  if(not network->has_time_integrator_managed_ports())
    return;

  std::vector<double> Q_final;
  port_ops.compute_flow_rates(velocity_final_np, Q_final);
  port_ops.subtract_flow_rate_divergence(Q_final);
  network->commit_time_step(Q_final, this->get_next_time(), this->bdf);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::prepare_vectors_for_next_timestep()
{
  if(needs_vector_convective_term)
  {
    if(this->param.ale_formulation == false)
    {
      swap_back_one_step(this->vec_convective_term);
      vec_convective_term[0].swap(convective_term_np);
    }
  }

  if(param.ale_formulation)
  {
    swap_back_one_step(vec_grid_coordinates);
    vec_grid_coordinates[0].swap(grid_coordinates_np);
  }
}

template<typename VectorTypeLocal>
void
compute_initial_guess_from_history(VectorTypeLocal &                    dst,
                                   std::vector<VectorTypeLocal> const & history,
                                   InitialGuessType const               initial_guess_type,
                                   ExtrapolationConstants const &       extra)
{
  if(initial_guess_type == InitialGuessType::Zero)
  {
    dst = 0.0;
  }
  else if(initial_guess_type == InitialGuessType::LastTimeStep)
  {
    dst = history[0];
  }
  else if(initial_guess_type == InitialGuessType::Extrapolation)
  {
    // zeroing first also resets the ghost values, see `dealii::LinearAlgebra::distributed::Vector`
    dst = 0.0;
    for(unsigned int i = 0; i < history.size(); ++i)
      dst.add(extra.get_beta(i), history[i]);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("InitialGuessType not implemented."));
  }
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::compute_initial_guess(VectorType &                    dst,
                                               std::vector<VectorType> const & history,
                                               InitialGuessType const initial_guess_type) const
{
  compute_initial_guess_from_history(dst, history, initial_guess_type, this->extra);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::compute_initial_guess(BlockVectorType &                    dst,
                                               std::vector<BlockVectorType> const & history,
                                               InitialGuessType const initial_guess_type) const
{
  compute_initial_guess_from_history(dst, history, initial_guess_type, this->extra);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::compute_initial_guess_projection(
  VectorType &                                                                dst,
  std::vector<VectorType> const &                                             history,
  std::vector<VectorType> const &                                             history_projection,
  double const                                                                eps,
  VectorType const &                                                          rhs,
  std::function<void(VectorType &, VectorType const &, double const)> const & vmult,
  double const                                                                scaling_factor,
  ProductsProjection &                                                        products_stored) const
{
  // all previous solutions, ordered from the newest to the oldest
  std::vector<VectorType const *> vectors;
  for(VectorType const & vector : history)
    vectors.push_back(&vector);
  for(VectorType const & vector : history_projection)
    vectors.push_back(&vector);

  // Minimize |A (sum_i gamma_i x_i) - b| with x_i = *vectors[i] via the QR
  // decomposition A X = Q R, i.e., solve R gamma = Q^T b. This avoids the
  // squared condition number of the normal equations.
  unsigned int const      m = vectors.size();
  std::vector<VectorType> products(m);
  AssertThrow(not products_stored.is_stored() or products_stored.up_to_date.size() == m,
              dealii::ExcMessage("Number of stored products does not match number of vectors."));
  for(unsigned int i = 0; i < m; ++i)
  {
    products[i].reinit(rhs, true /* omit_zeroing_entries */);
    if(products_stored.is_stored())
    {
      // A_1 x_i = A(1) x_i - A(0) x_i
      if(not products_stored.up_to_date[i])
      {
        products_stored.products_0[i].reinit(rhs, true /* omit_zeroing_entries */);
        vmult(products_stored.products_0[i], *vectors[i], 0.0);
        if(not products_stored.products_1.empty())
        {
          products_stored.products_1[i].reinit(rhs, true /* omit_zeroing_entries */);
          vmult(products_stored.products_1[i], *vectors[i], 1.0);
          products_stored.products_1[i] -= products_stored.products_0[i];
        }
        products_stored.up_to_date[i] = true;
      }

      products[i] = products_stored.products_0[i];
      if(not products_stored.products_1.empty())
        products[i].add(scaling_factor, products_stored.products_1[i]);
    }
    else
    {
      vmult(products[i], *vectors[i], scaling_factor);
    }
  }

  // A vector whose product is (numerically) linearly dependent on the products
  // of the newer ones, based on the relative tolerance `eps`, gets a zero
  // coefficient, while older vectors are kept.
  LinearAlgebra::Matrix<double> R(m);
  LinearAlgebra::compute_QR_decomposition(products, R, eps);

  std::vector<double> Q_T_rhs(m), gamma(m);
  for(unsigned int i = 0; i < m; ++i)
    Q_T_rhs[i] = products[i] * rhs;
  LinearAlgebra::backward_substitution(R, gamma, Q_T_rhs);

  // zeroing first also resets the ghost values, see `dealii::LinearAlgebra::distributed::Vector`
  dst = 0.0;
  for(unsigned int i = 0; i < m; ++i)
    dst.add(gamma[i], *vectors[i]);
}

template<int dim, typename Number>
unsigned int
TimeIntBDF<dim, Number>::get_n_vectors_projection_additional(
  InitialGuessType const initial_guess_type,
  unsigned int const     n_vectors_projection) const
{
  if(initial_guess_type == InitialGuessType::Projection and n_vectors_projection > this->order)
    return n_vectors_projection - this->order;
  else
    return 0;
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::ale_update()
{
  // and compute grid coordinates at the end of the current time step t_{n+1}
  helpers_ale->fill_grid_coordinates_vector(grid_coordinates_np,
                                            this->operator_base->get_dof_handler_u());

  // and update grid velocity using BDF time derivative
  compute_bdf_time_derivative(grid_velocity,
                              grid_coordinates_np,
                              vec_grid_coordinates,
                              this->bdf,
                              this->get_time_step_size());

  // hand grid velocity over to spatial discretization
  operator_base->set_grid_velocity(grid_velocity);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::ale_update_after_remeshing()
{
  VectorType grid_coordinates_change(grid_coordinates_np);
  helpers_ale->fill_grid_coordinates_vector(grid_coordinates_np,
                                            this->operator_base->get_dof_handler_u());
  grid_coordinates_change.sadd(-1.0, 1.0, grid_coordinates_np);
  for(auto & v : vec_grid_coordinates)
    v += grid_coordinates_change;

  // the BDF coefficients sum up to zero, so the grid velocity is the one of the
  // grid coordinates before the change
  compute_bdf_time_derivative(grid_velocity,
                              grid_coordinates_np,
                              vec_grid_coordinates,
                              this->bdf,
                              this->get_time_step_size());

  operator_base->set_grid_velocity(grid_velocity);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::collect_all_amr_vectors(std::vector<VectorType *> & vectors_velocity,
                                                 std::vector<VectorType *> & vectors_pressure)
{
  vectors_velocity.clear();
  vectors_pressure.clear();

  // The convective terms are computed again after the transfer, see
  // interpolate_after_coarsening_and_refinement().

  if(param.ale_formulation)
  {
    vectors_velocity.push_back(&grid_coordinates_np);
    for(auto & v : vec_grid_coordinates)
      if(v.size() > 0)
        vectors_velocity.push_back(&v);
  }

  collect_amr_vectors(vectors_velocity, vectors_pressure);

  for(VectorType * vec : additional_restart_vectors_velocity)
  {
    if(vec != nullptr and vec->size() > 0)
      vectors_velocity.push_back(vec);
  }

  for(VectorType * vec : additional_amr_vectors_velocity)
  {
    if(vec != nullptr and vec->size() > 0)
      vectors_velocity.push_back(vec);
  }

  auto deduplicate = [](std::vector<VectorType *> & ptrs) {
    std::vector<VectorType *> unique_ptrs;
    unique_ptrs.reserve(ptrs.size());
    for(VectorType * ptr : ptrs)
    {
      if(ptr != nullptr and
         std::find(unique_ptrs.begin(), unique_ptrs.end(), ptr) == unique_ptrs.end())
      {
        unique_ptrs.push_back(ptr);
      }
    }
    ptrs.swap(unique_ptrs);
  };

  deduplicate(vectors_velocity);
  deduplicate(vectors_pressure);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::prepare_coarsening_and_refinement()
{
  std::vector<VectorType *> vectors_u;
  std::vector<VectorType *> vectors_p;
  collect_all_amr_vectors(vectors_u, vectors_p);

  operator_base->prepare_coarsening_and_refinement(vectors_u, vectors_p);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::interpolate_after_coarsening_and_refinement()
{
  std::vector<VectorType *> vectors_u;
  std::vector<VectorType *> vectors_p;
  collect_all_amr_vectors(vectors_u, vectors_p);

  operator_base->interpolate_after_coarsening_and_refinement(vectors_u, vectors_p);

  if(needs_vector_convective_term)
  {
    for(auto & v : vec_convective_term)
      operator_base->initialize_vector_velocity(v);

    if(not param.ale_formulation)
      operator_base->initialize_vector_velocity(convective_term_np);
  }

  if(param.ale_formulation)
  {
    operator_base->initialize_vector_velocity(grid_velocity);

    // the mesh motion on the adapted mesh can differ from the transferred
    // grid coordinates
    ale_update_after_remeshing();

    operator_base->update_after_grid_motion(false);
  }

  post_amr_transfer();

  // The convective terms are integrated against the test functions and cannot
  // be interpolated. In the ALE case, they are evaluated on the current mesh in
  // each time step, and post_amr_transfer() computes convective_term_np.
  if(needs_vector_convective_term and not param.ale_formulation)
    recompute_convective_terms();
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::recompute_convective_terms()
{
  this->operator_base->evaluate_convective_term(vec_convective_term[0],
                                                get_velocity(),
                                                this->get_time());
  for(unsigned int i = 1; i < vec_convective_term.size(); ++i)
    this->operator_base->evaluate_convective_term(vec_convective_term[i],
                                                  get_velocity(i),
                                                  this->get_previous_time(i));
}

template<int dim, typename Number>
typename TimeIntBDF<dim, Number>::VectorType const &
TimeIntBDF<dim, Number>::get_grid_coordinates(unsigned int const i) const
{
  AssertThrow(param.ale_formulation and i < vec_grid_coordinates.size(),
              dealii::ExcMessage("Grid coordinates requested out of range or without ALE."));
  return vec_grid_coordinates[i];
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::register_additional_restart_vector_velocity(VectorType * vector)
{
  AssertThrow(vector != nullptr, dealii::ExcMessage("Null pointer registered for restart."));
  additional_restart_vectors_velocity.push_back(vector);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::register_additional_amr_vector_velocity(VectorType * vector)
{
  AssertThrow(vector != nullptr, dealii::ExcMessage("Null pointer registered for AMR."));
  additional_amr_vectors_velocity.push_back(vector);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::advance_one_timestep_partitioned_solve(bool const first_coupling_iteration,
                                                                bool const update_velocity,
                                                                bool const update_pressure,
                                                                bool const store_solution_in)
{
  this->first_coupling_iteration = first_coupling_iteration;
  this->store_solution           = store_solution_in;
  this->update_velocity          = update_velocity;
  this->update_pressure          = update_pressure;

  if(this->param.temporal_discretization == TemporalDiscretization::BDFCoupledSolution)
  {
    AssertThrow(this->update_velocity and this->update_pressure,
                dealii::ExcMessage("TemporalDiscretization::BDFCoupledSolution cannot "
                                   "recover velocity and pressure independently."));
  }

  if(update_velocity or update_pressure)
  {
    struct ScopedProbePortTrialGuard
    {
      ReducedOrderNetworkInterface * net;
      std::vector<double>            saved_trial;

      ScopedProbePortTrialGuard(ReducedOrderNetworkInterface * net_in, bool const active)
        : net(active ? net_in : nullptr)
      {
        if(net != nullptr)
          saved_trial = net->get_trial_pressure_vector();
      }

      ~ScopedProbePortTrialGuard()
      {
        if(net != nullptr)
          net->set_trial_port_pressures(saved_trial);
      }
    };

    auto const &              port_ops = this->operator_base->get_reduced_order_port_operators();
    ScopedProbePortTrialGuard probe_port_guard(port_ops.has_implicit_coupling() ?
                                                 port_ops.get_network().get() :
                                                 nullptr,
                                               not store_solution_in);

    Base::advance_one_timestep_solve();
  }
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::set_jfnk_probe_mode(bool const            active,
                                             double const          probe_rel_tol,
                                             double const          probe_abs_tol,
                                             RelTolReference const probe_rel_tol_ref,
                                             bool const            allow_relaxation)
{
  jfnk_probe_active           = active;
  jfnk_probe_rel_tol          = probe_rel_tol;
  jfnk_probe_abs_tol          = probe_abs_tol;
  jfnk_probe_allow_relaxation = allow_relaxation;
  operator_base->set_jfnk_probe_mode(
    active, probe_rel_tol, probe_abs_tol, probe_rel_tol_ref, allow_relaxation);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::start_divergence_correction_iterations()
{
  AssertThrow(false,
              dealii::ExcMessage("Iterations of the divergence correction are not "
                                 "supported by this fluid time integrator."));
}

template<int dim, typename Number>
bool
TimeIntBDF<dim, Number>::update_divergence_correction_iterations(
  DivergenceCorrectionIterationsData const &)
{
  AssertThrow(false,
              dealii::ExcMessage("Iterations of the divergence correction are not "
                                 "supported by this fluid time integrator."));
  return true;
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::print_divergence_correction_iterations(bool const converged) const
{
  if(this->print_solver_info() and not(this->is_test))
  {
    this->pcout << std::endl
                << "Divergence correction, iteration "
                << divergence_correction_iterations.get_number_of_iterations() << ": residual "
                << std::scientific << std::setprecision(2)
                << divergence_correction_iterations.get_residual() << " (absolute), "
                << divergence_correction_iterations.get_relative_residual() << " (relative)"
                << (converged ? ", converged" : "") << std::endl;
  }
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::get_monolithic_ppe_initial_guess(VectorType &) const
{
  AssertThrow(false,
              dealii::ExcMessage("Monolithic pressure-structure coupling is not "
                                 "supported by this fluid time integrator."));
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::evaluate_monolithic_pressure_poisson_rhs(VectorType &)
{
  AssertThrow(false,
              dealii::ExcMessage("Monolithic pressure-structure coupling is not "
                                 "supported by this fluid time integrator."));
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::evaluate_monolithic_pressure_poisson_rhs_delta(VectorType &,
                                                                        VectorType &,
                                                                        bool &)
{
  AssertThrow(false,
              dealii::ExcMessage("Monolithic pressure-structure coupling is not "
                                 "supported by this fluid time integrator."));
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::set_monolithic_pressure_from_ppe_unknown(VectorType const &)
{
  AssertThrow(false,
              dealii::ExcMessage("Monolithic pressure-structure coupling is not "
                                 "supported by this fluid time integrator."));
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::apply_monolithic_pressure_poisson_operator(VectorType &,
                                                                    VectorType const &) const
{
  AssertThrow(false,
              dealii::ExcMessage("Monolithic pressure-structure coupling is not "
                                 "supported by this fluid time integrator."));
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::apply_monolithic_pressure_poisson_preconditioner(VectorType &,
                                                                          VectorType const &,
                                                                          bool const) const
{
  AssertThrow(false,
              dealii::ExcMessage("Monolithic pressure-structure coupling is not "
                                 "supported by this fluid time integrator."));
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::commit_monolithic_pressure_structure_step(VectorType const &,
                                                                   unsigned int const)
{
  AssertThrow(false,
              dealii::ExcMessage("Monolithic pressure-structure coupling is not "
                                 "supported by this fluid time integrator."));
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::get_quantities_and_times(
  std::vector<VectorType const *> &                             quantities,
  std::vector<double> &                                         times,
  std::function<VectorType const *(unsigned int const)> const & get_quantity) const
{
  /*
   *
   *   time t
   *  -------->   t_{n-2}        t_{n-1}         t_{n}         t_{n+1}
   *  _______________|______________|______________|______________|___________\
   *                 |              |              |              |           /
   *           quantities[2]  quantities[1]  quantities[0]
   *              times[2]       times[1]       times[0]
   */

  unsigned int const current_order = this->get_current_order();

  quantities.resize(current_order);
  times.resize(current_order);

  for(unsigned int i = 0; i < current_order; ++i)
  {
    quantities[i] = get_quantity(i);
    times[i]      = this->get_previous_time(i);
  }
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::get_quantities_and_times_np(
  std::vector<VectorType const *> &                             quantities,
  std::vector<double> &                                         times,
  std::function<VectorType const *(unsigned int const)> const & get_quantity,
  std::function<VectorType const *()> const &                   get_quantity_np) const
{
  /*
   *
   *   time t
   *  -------->   t_{n-2}        t_{n-1}         t_{n}         t_{n+1}
   *  _______________|______________|______________|______________|___________\
   *                 |              |              |              |           /
   *           quantities[3]  quantities[2]  quantities[1]  quantities[0]
   *              times[3]       times[2]       times[1]       times[0]
   */

  get_quantities_and_times(quantities, times, get_quantity);

  quantities.insert(quantities.begin(), get_quantity_np());
  times.insert(times.begin(), this->get_next_time());
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::initialize_vec_convective_term()
{
  this->operator_base->evaluate_convective_term(vec_convective_term[0],
                                                get_velocity(),
                                                this->get_time());

  if(this->param.start_with_low_order == false)
  {
    for(unsigned int i = 1; i < vec_convective_term.size(); ++i)
    {
      this->operator_base->evaluate_convective_term(vec_convective_term[i],
                                                    get_velocity(i),
                                                    this->get_previous_time(i));
    }
  }
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::read_restart_vectors()
{
  // Setup vectors locally to read into.
  std::vector<VectorType> vectors_velocity;
  std::vector<VectorType> vectors_pressure;
  for(unsigned int i = 0; i < this->order; i++)
  {
    vectors_velocity.push_back(get_velocity(i));
    vectors_pressure.push_back(get_pressure(i));
  }

  std::vector<VectorType *> vectors_velocity_ptr;
  std::vector<VectorType *> vectors_pressure_ptr;
  for(unsigned int i = 0; i < this->order; i++)
  {
    vectors_velocity_ptr.push_back(&vectors_velocity[i]);
    vectors_pressure_ptr.push_back(&vectors_pressure[i]);
  }

  if(needs_vector_convective_term)
  {
    if(this->param.ale_formulation == false)
    {
      for(unsigned int i = 0; i < this->order; i++)
      {
        vectors_velocity_ptr.push_back(&vec_convective_term[i]);
      }
    }
  }

  if(this->param.ale_formulation)
  {
    for(unsigned int i = 0; i < vec_grid_coordinates.size(); i++)
    {
      vectors_velocity_ptr.push_back(&vec_grid_coordinates[i]);
    }
  }

  // Add vectors potentially defined in derived class.
  std::vector<VectorType const *> vectors_velocity_add_ptr;
  std::vector<VectorType const *> vectors_pressure_add_ptr;
  this->get_vectors_serialization(vectors_velocity_add_ptr, vectors_pressure_add_ptr);
  std::vector<VectorType> vectors_velocity_add;
  std::vector<VectorType> vectors_pressure_add;
  for(unsigned int i = 0; i < vectors_velocity_add_ptr.size(); ++i)
  {
    vectors_velocity_add.push_back(*vectors_velocity_add_ptr[i]);
  }
  for(unsigned int i = 0; i < vectors_pressure_add_ptr.size(); ++i)
  {
    vectors_pressure_add.push_back(*vectors_pressure_add_ptr[i]);
  }
  for(unsigned int i = 0; i < vectors_velocity_add.size(); ++i)
  {
    vectors_velocity_ptr.push_back(&vectors_velocity_add[i]);
  }
  // The correction of the divergence error is the last of these vectors. The restart files
  // might not contain it, or it might not be needed.
  unsigned int n_vectors_pressure_add = vectors_pressure_add.size();
  if(param.use_divergence_correction() and not divergence_correction_in_restart_files)
    --n_vectors_pressure_add;
  for(unsigned int i = 0; i < n_vectors_pressure_add; ++i)
  {
    vectors_pressure_ptr.push_back(&vectors_pressure_add[i]);
  }
  VectorType unused_divergence_correction;
  if(divergence_correction_in_restart_files and not param.use_divergence_correction())
  {
    operator_base->initialize_vector_pressure(unused_divergence_correction);
    vectors_pressure_ptr.push_back(&unused_divergence_correction);
  }

  for(VectorType * vector : additional_restart_vectors_velocity)
  {
    vectors_velocity_ptr.push_back(vector);
  }

  // Add vectors of the postprocessor, same sequence as in `write_restart_vectors()`.
  std::vector<VectorType const *> vectors_velocity_postprocessor_ptr;
  std::vector<VectorType const *> vectors_pressure_postprocessor_ptr;
  if(postprocessor)
  {
    postprocessor->get_vectors_serialization(vectors_velocity_postprocessor_ptr,
                                             vectors_pressure_postprocessor_ptr);
  }
  std::vector<VectorType> vectors_velocity_postprocessor;
  std::vector<VectorType> vectors_pressure_postprocessor;
  for(VectorType const * vector : vectors_velocity_postprocessor_ptr)
  {
    vectors_velocity_postprocessor.push_back(*vector);
  }
  for(VectorType const * vector : vectors_pressure_postprocessor_ptr)
  {
    vectors_pressure_postprocessor.push_back(*vector);
  }
  for(VectorType & vector : vectors_velocity_postprocessor)
  {
    vectors_velocity_ptr.push_back(&vector);
  }
  for(VectorType & vector : vectors_pressure_postprocessor)
  {
    vectors_pressure_ptr.push_back(&vector);
  }

  operator_base->deserialize_vectors(vectors_velocity_ptr, vectors_pressure_ptr);

  // Copy contents from deserialized to used vectors.
  for(unsigned int i = 0; i < this->order; i++)
  {
    set_velocity(vectors_velocity[i], i);
  }
  for(unsigned int i = 0; i < this->order; i++)
  {
    set_pressure(vectors_pressure[i], i);
  }

  // The convective terms are integrated against the test functions and cannot be
  // projected onto a different discretization.
  if(needs_vector_convective_term and not param.ale_formulation and
     not param.restart_data.discretization_identical)
    recompute_convective_terms();

  this->set_vectors_deserialization(vectors_velocity_add, vectors_pressure_add);

  if(postprocessor)
  {
    postprocessor->set_vectors_deserialization(vectors_velocity_postprocessor,
                                               vectors_pressure_postprocessor);
  }

  this->update_after_deserialization();
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::write_restart_header_extension(JsonMetadata & header) const
{
  Base::write_restart_header_extension(header);

  header.put("divergence_error_correction", param.use_divergence_correction());
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::read_restart_header_extension(JsonMetadata const & header)
{
  Base::read_restart_header_extension(header);

  // Files without this entry were written without the correction
  divergence_correction_in_restart_files =
    header.has("divergence_error_correction") and header.get_bool("divergence_error_correction");

  if(param.use_divergence_correction() and not divergence_correction_in_restart_files)
    this->pcout << std::endl
                << "The restart files do not contain the correction of the divergence error. "
                << "It starts from zero." << std::endl;
}

template<int dim, typename Number>
std::string
TimeIntBDF<dim, Number>::get_postprocessor_restart_state() const
{
  if(postprocessor)
  {
    return postprocessor->get_restart_state();
  }
  return std::string();
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::set_postprocessor_restart_state(std::string const & state)
{
  if(postprocessor)
  {
    postprocessor->set_restart_state(state);
  }
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::write_restart_vectors() const
{
  std::vector<VectorType const *> vectors_velocity;
  std::vector<VectorType const *> vectors_pressure;

  for(unsigned int i = 0; i < this->order; i++)
  {
    vectors_velocity.push_back(&get_velocity(i));
    vectors_pressure.push_back(&get_pressure(i));
  }

  if(needs_vector_convective_term)
  {
    if(this->param.ale_formulation == false)
    {
      for(unsigned int i = 0; i < this->order; i++)
      {
        vectors_velocity.push_back(&vec_convective_term[i]);
      }
    }
  }

  if(this->param.ale_formulation)
  {
    for(unsigned int i = 0; i < vec_grid_coordinates.size(); i++)
    {
      vectors_velocity.push_back(&vec_grid_coordinates[i]);
    }
  }

  // Add vectors potentially defined in derived class.
  std::vector<VectorType const *> vectors_velocity_add;
  std::vector<VectorType const *> vectors_pressure_add;
  this->get_vectors_serialization(vectors_velocity_add, vectors_pressure_add);
  vectors_velocity.insert(vectors_velocity.end(),
                          vectors_velocity_add.begin(),
                          vectors_velocity_add.end());
  vectors_pressure.insert(vectors_pressure.end(),
                          vectors_pressure_add.begin(),
                          vectors_pressure_add.end());

  for(VectorType const * vector : additional_restart_vectors_velocity)
  {
    vectors_velocity.push_back(vector);
  }

  // Add vectors of the postprocessor, after the ones of the derived class.
  std::vector<VectorType const *> vectors_velocity_postprocessor;
  std::vector<VectorType const *> vectors_pressure_postprocessor;
  if(postprocessor)
  {
    postprocessor->get_vectors_serialization(vectors_velocity_postprocessor,
                                             vectors_pressure_postprocessor);
  }
  vectors_velocity.insert(vectors_velocity.end(),
                          vectors_velocity_postprocessor.begin(),
                          vectors_velocity_postprocessor.end());
  vectors_pressure.insert(vectors_pressure.end(),
                          vectors_pressure_postprocessor.begin(),
                          vectors_pressure_postprocessor.end());

  operator_base->serialize_vectors(vectors_velocity, vectors_pressure);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::get_vectors_serialization(
  std::vector<VectorType const *> & vectors_velocity,
  std::vector<VectorType const *> & vectors_pressure) const
{
  // Overwrite this method in the derived class to attach additional vectors for serialization.
  (void)vectors_velocity;
  (void)vectors_pressure;
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::set_vectors_deserialization(
  std::vector<VectorType> const & vectors_velocity,
  std::vector<VectorType> const & vectors_pressure)
{
  // Overwrite this method in the derived class to process the attached vectors after
  // deserialization.
  (void)vectors_velocity;
  (void)vectors_pressure;
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::update_after_deserialization()
{
  // Overwrite this method in the derived class to update data structures after deserialization.
}

template<int dim, typename Number>
double
TimeIntBDF<dim, Number>::calculate_time_step_size()
{
  double time_step = 1.0;

  if(param.calculation_of_time_step_size == TimeStepCalculation::UserSpecified)
  {
    time_step = calculate_const_time_step(param.time_step_size, refine_steps_time);

    this->pcout << std::endl << "User specified time step size:" << std::endl << std::endl;
    print_parameter(this->pcout, "time step size", time_step);
  }
  else if(param.calculation_of_time_step_size == TimeStepCalculation::CFL)
  {
    double time_step_global = operator_base->calculate_time_step_cfl_global();
    time_step_global *= cfl;

    this->pcout << std::endl
                << "Calculation of time step size according to CFL condition:" << std::endl
                << std::endl;
    print_parameter(this->pcout, "CFL", cfl);
    print_parameter(this->pcout, "Time step size (global)", time_step_global);

    if(this->adaptive_time_stepping == true)
    {
      // if u(x,t=0)=0, this time step size will tend to infinity
      // Note that in the ALE case there is no possibility to know the grid velocity at this point
      // and to use it for the calculation of the time step size.
      double time_step_adap = operator_base->calculate_time_step_cfl(get_velocity());
      time_step_adap *= cfl;

      // use adaptive time step size only if it is smaller, otherwise use temporary time step size
      time_step = std::min(time_step_adap, time_step_global);

      // make sure that the maximum allowable time step size is not exceeded
      time_step = std::min(time_step, param.time_step_size_max);

      print_parameter(this->pcout, "Time step size (adaptive)", time_step);
    }
    else
    {
      time_step =
        adjust_time_step_to_hit_end_time(param.start_time, param.end_time, time_step_global);

      this->pcout << std::endl
                  << "Adjust time step size to hit end time:" << std::endl
                  << std::endl;
      print_parameter(this->pcout, "Time step size", time_step);
    }
  }
  else if(param.calculation_of_time_step_size == TimeStepCalculation::MaxEfficiency)
  {
    time_step          = operator_base->calculate_time_step_max_efficiency(this->order);
    double const c_eff = param.c_eff / std::pow(2., refine_steps_time);
    time_step *= c_eff;

    time_step = adjust_time_step_to_hit_end_time(param.start_time, param.end_time, time_step);

    this->pcout << std::endl
                << "Calculation of time step size (max efficiency):" << std::endl
                << std::endl;
    print_parameter(this->pcout, "C_eff", c_eff);
    print_parameter(this->pcout, "Time step size", time_step);
  }
  else
  {
    AssertThrow(false,
                dealii::ExcMessage("Specified type of time step calculation is not implemented."));
  }

  return time_step;
}

template<int dim, typename Number>
double
TimeIntBDF<dim, Number>::recalculate_time_step_size() const
{
  AssertThrow(param.calculation_of_time_step_size == TimeStepCalculation::CFL,
              dealii::ExcMessage(
                "Adaptive time step is not implemented for this type of time step calculation."));

  VectorType u_relative = get_velocity();
  if(param.ale_formulation == true)
    u_relative -= grid_velocity;

  double new_time_step_size = operator_base->calculate_time_step_cfl(u_relative);
  new_time_step_size *= cfl;

  // make sure that time step size does not exceed maximum allowable time step size
  new_time_step_size = std::min(new_time_step_size, param.time_step_size_max);

  bool use_limiter = true;
  if(use_limiter)
  {
    double last_time_step_size = this->get_time_step_size();
    double factor              = param.adaptive_time_stepping_limiting_factor;
    limit_time_step_change(new_time_step_size, last_time_step_size, factor);
  }

  return new_time_step_size;
}

template<int dim, typename Number>
bool
TimeIntBDF<dim, Number>::print_solver_info() const
{
  return param.solver_info_data.write(this->global_timer.wall_time(),
                                      this->time - this->start_time,
                                      this->get_total_time_step_number());
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::get_velocities_and_times(std::vector<VectorType const *> & velocities,
                                                  std::vector<double> &             times) const
{
  get_quantities_and_times(velocities, times, [&](const auto i) { return &get_velocity(i); });
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::get_velocities_and_times_np(std::vector<VectorType const *> & velocities,
                                                     std::vector<double> &             times) const
{
  get_quantities_and_times_np(
    velocities,
    times,
    [&](const auto i) { return &get_velocity(i); },
    [&]() { return &get_velocity_np(); });
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::get_pressures_and_times(std::vector<VectorType const *> & pressures,
                                                 std::vector<double> &             times) const
{
  get_quantities_and_times(pressures, times, [&](const auto i) { return &get_pressure(i); });
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::get_pressures_and_times_np(std::vector<VectorType const *> & pressures,
                                                    std::vector<double> &             times) const
{
  get_quantities_and_times_np(
    pressures,
    times,
    [&](const auto i) { return &get_pressure(i); },
    [&]() { return &get_pressure_np(); });
}


template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::postprocessing_steady_problem() const
{
  // pseudo-time stepping for steady problems: postprocessing of the initial
  // data and of the steady state as for a steady problem, see
  // TimeIntBDF::postprocessing() for the constraints. The time-dependent data,
  // e.g., boundary conditions, are those of the current pseudo time.
  operator_base->distribute_constraint_u(const_cast<VectorType &>(get_velocity(0)));

  postprocessor->do_postprocessing(get_velocity(0),
                                   get_pressure(0),
                                   this->get_time(),
                                   numbers::steady_timestep);
}

template<int dim, typename Number>
void
TimeIntBDF<dim, Number>::postprocessing() const
{
  dealii::Timer timer;
  timer.restart();

  // To allow a computation of errors at start_time (= if time step number is 1 and if the
  // simulation is not a restarted one), the mesh has to be at the correct position
  if(this->param.ale_formulation and this->get_time_step_number() == 1 and
     not this->param.restarted_simulation)
  {
    helpers_ale->move_grid(this->get_time());
    helpers_ale->update_pde_operator_after_grid_motion();
  }

  // We need to distribute the dofs before computing the error since
  // `dealii::VectorTools::integrate_difference()` does not take constraints into account like
  // `dealii::MatrixFree` does, hence reading the wrong values. `distribute_constraint_u()` updates
  // the constrained values for the velocity.
  operator_base->distribute_constraint_u(const_cast<VectorType &>(get_velocity(0)));

  bool constexpr postprocess_solution_else_error = true;
  if(postprocess_solution_else_error)
  {
    postprocessor->do_postprocessing(get_velocity(0),
                                     get_pressure(0),
                                     this->get_time(),
                                     this->get_total_time_step_number());
  }
  else // consider velocity and pressure errors instead
  {
    VectorType velocity_error;
    operator_base->initialize_vector_velocity(velocity_error);

    VectorType pressure_error;
    operator_base->initialize_vector_pressure(pressure_error);

    operator_base->prescribe_initial_conditions(velocity_error, pressure_error, this->get_time());

    velocity_error.add(-1.0, get_velocity(0));
    pressure_error.add(-1.0, get_pressure(0));

    postprocessor->do_postprocessing(velocity_error, // error!
                                     pressure_error, // error!
                                     this->get_time(),
                                     this->get_total_time_step_number());
  }

  this->timer_tree->insert({"Timeloop", "Postprocessing"}, timer.wall_time());
}

// instantiations

template class TimeIntBDF<2, float>;
template class TimeIntBDF<2, double>;

template class TimeIntBDF<3, float>;
template class TimeIntBDF<3, double>;

} // namespace IncNS
} // namespace ExaDG
