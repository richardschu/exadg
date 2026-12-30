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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_H_

// deal.II
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/time_integration/divergence_correction_iterations.h>
#include <exadg/time_integration/enum_types.h>
#include <exadg/time_integration/lambda_functions_ale.h>
#include <exadg/time_integration/time_int_bdf_base.h>

namespace ExaDG
{
namespace IncNS
{
class Parameters;

template<int dim, typename Number>
class SpatialOperatorBase;

template<typename Number>
class PostProcessorInterface;

template<int dim, typename Number>
class TimeIntBDF : public TimeIntBDFBase
{
public:
  using Base            = TimeIntBDFBase;
  using VectorType      = dealii::LinearAlgebra::distributed::Vector<Number>;
  using BlockVectorType = dealii::LinearAlgebra::distributed::BlockVector<Number>;

  TimeIntBDF(std::shared_ptr<SpatialOperatorBase<dim, Number>> operator_in,
             std::shared_ptr<HelpersALE<dim, Number> const>    helpers_ale_in,
             std::shared_ptr<PostProcessorInterface<Number>>   postprocessor_in,
             Parameters const &                                param_in,
             MPI_Comm const &                                  mpi_comm_in,
             bool const                                        is_test_in);

  virtual ~TimeIntBDF()
  {
  }

  virtual VectorType const &
  get_velocity() const = 0;

  virtual VectorType const &
  get_velocity_np() const = 0;

  virtual VectorType const &
  get_pressure() const = 0;

  virtual VectorType const &
  get_pressure_np() const = 0;

  void
  get_velocities_and_times(std::vector<VectorType const *> & velocities,
                           std::vector<double> &             times) const;

  void
  get_velocities_and_times_np(std::vector<VectorType const *> & velocities,
                              std::vector<double> &             times) const;

  void
  get_pressures_and_times(std::vector<VectorType const *> & pressures,
                          std::vector<double> &             times) const;

  void
  get_pressures_and_times_np(std::vector<VectorType const *> & pressures,
                             std::vector<double> &             times) const;

  virtual void
  ale_update();

  /*
   * Use after the grid coordinates at the end of the current time step changed
   * without a time step, e.g. after adaptive mesh refinement. The history of
   * grid coordinates is moved by the same amount, so the grid velocity does not
   * see this change.
   */
  void
  ale_update_after_remeshing();

  void
  prepare_coarsening_and_refinement() override;

  void
  interpolate_after_coarsening_and_refinement() override;

  VectorType const &
  get_grid_coordinates(unsigned int const i = 0) const;

  void
  register_additional_restart_vector_velocity(VectorType * vector);

  void
  register_additional_amr_vector_velocity(VectorType * vector);

  void
  advance_one_timestep_partitioned_solve(bool const first_coupling_iteration,
                                         bool const update_velocity,
                                         bool const update_pressure,
                                         bool const store_solution_in = true);

  void
  set_jfnk_probe_mode(bool const            active,
                      double const          probe_rel_tol,
                      double const          probe_abs_tol     = 1.e-13,
                      RelTolReference const probe_rel_tol_ref = RelTolReference::InitialResidual,
                      bool const            allow_relaxation  = false);

  struct FluidWorkStats
  {
    unsigned long long momentum_or_coupled_calls        = 0;
    unsigned long long momentum_or_coupled_newton_iters = 0;
    unsigned long long momentum_or_coupled_linear_iters = 0;
    unsigned long long pressure_calls                   = 0;
    unsigned long long pressure_linear_iters            = 0;
    unsigned long long projection_or_penalty_calls      = 0;
    unsigned long long projection_or_penalty_iters      = 0;
  };

  virtual FluidWorkStats
  get_fluid_work_stats() const
  {
    return FluidWorkStats{};
  }

  /*
   * Iterations of the divergence correction for a coupling scheme that updates pressure and
   * velocity separately. The first function has to be called before the velocity is updated for the
   * first time with the pressure of the coupling iterations, the second one after each update of
   * the velocity. If it returns false, the solution of the pressure and the velocity has to be
   * repeated.
   */
  virtual void
  start_divergence_correction_iterations();

  virtual bool
  update_divergence_correction_iterations(DivergenceCorrectionIterationsData const & data);

  virtual bool
  supports_monolithic_pressure_structure() const
  {
    return false;
  }

  virtual void
  get_monolithic_ppe_initial_guess(VectorType & ppe_unknown) const;

  virtual void
  evaluate_monolithic_pressure_poisson_rhs(VectorType & ppe_rhs);

  virtual void
  evaluate_monolithic_pressure_poisson_rhs_delta(VectorType & delta_ppe_rhs,
                                                 VectorType & delta_pressure_rotational,
                                                 bool &       has_rotational_pressure_delta);

  virtual void
  set_monolithic_pressure_from_ppe_unknown(VectorType const & ppe_unknown);

  virtual void
  apply_monolithic_pressure_poisson_operator(VectorType & dst, VectorType const & src) const;

  virtual void
  apply_monolithic_pressure_poisson_preconditioner(VectorType &       dst,
                                                   VectorType const & src,
                                                   bool const         include_ports = true) const;

  virtual void
  commit_monolithic_pressure_structure_step(VectorType const & ppe_unknown,
                                            unsigned int const krylov_iterations);

  /*
   * Whether the port pressures of the PPE port model, see
   * set_monolithic_pressure_from_ppe_unknown(), equal those of the velocity
   * update that follows the PPE. This is the case for a projection of the
   * velocity with the PPE solution, but not if a momentum step follows the
   * PPE.
   */
  virtual bool
  monolithic_ppe_port_model_is_exact() const
  {
    return true;
  }

  virtual void
  print_iterations() const = 0;

  bool
  print_solver_info() const final;

protected:
  /*
   * Factor of the penalty terms in a separate step, see Parameters::incremental_penalty_step.
   */
  double
  get_time_step_size_penalty_step() const;

  void
  allocate_vectors() override;

  void
  setup_derived() override;

  void
  read_restart_vectors() final;

  void
  write_restart_vectors() const final;

  virtual void
  get_vectors_serialization(std::vector<VectorType const *> & vectors_velocity,
                            std::vector<VectorType const *> & vectors_pressure) const;

  virtual void
  set_vectors_deserialization(std::vector<VectorType> const & vectors_velocity,
                              std::vector<VectorType> const & vectors_pressure);

  /*
   * The restart vectors depend on whether the divergence error is corrected.
   */
  void
  write_restart_header_extension(JsonMetadata & header) const final;

  void
  read_restart_header_extension(JsonMetadata const & header) final;

  std::string
  get_postprocessor_restart_state() const final;

  void
  set_postprocessor_restart_state(std::string const & state) final;

  virtual void
  update_after_deserialization();

  virtual void
  collect_amr_vectors(std::vector<VectorType *> & vectors_velocity,
                      std::vector<VectorType *> & vectors_pressure) = 0;

  virtual void
  post_amr_transfer() = 0;

  void
  prepare_vectors_for_next_timestep() override;

  void
  initialize_reduced_order_network();

  void
  prepare_reduced_order_network_step(bool const reset_trial_to_prediction);

  void
  update_reduced_order_network_trial_velocity(VectorType const & velocity_trial_np);

  void
  commit_reduced_order_network_step(VectorType const & velocity_final_np);

  /*
   * Overwrites `dst` by the initial guess of type `initial_guess_type` for an iterative solver,
   * computed from the solutions at previous time steps, `history`, where history[i] is the
   * solution at t_{n-i}.
   */
  void
  compute_initial_guess(VectorType &                    dst,
                        std::vector<VectorType> const & history,
                        InitialGuessType const          initial_guess_type) const;

  void
  compute_initial_guess(BlockVectorType &                    dst,
                        std::vector<BlockVectorType> const & history,
                        InitialGuessType const               initial_guess_type) const;

  /*
   * Products of the operator A(c) = A_0 + c A_1 of
   * `compute_initial_guess_projection()` with the previous solutions, where the
   * scaling factor `c` may change in time, e.g., the scaling of the mass matrix
   * by the time step size. Storing the products avoids recomputing them in each
   * time step, which requires A_0 and A_1 to be constant in time.
   */
  struct ProductsProjection
  {
    // stores the products for `n_vectors` previous solutions, A_1 = 0 if not
    // `with_scaled_part`
    void
    initialize(unsigned int const n_vectors, bool const with_scaled_part)
    {
      products_0.resize(n_vectors);
      products_1.resize(with_scaled_part ? n_vectors : 0);
      up_to_date.assign(n_vectors, false);
    }

    bool
    is_stored() const
    {
      return not up_to_date.empty();
    }

    // shifts the products along with the previous solutions, see
    // `swap_back_one_step()`, the products of the newest solution are outdated
    void
    swap_back_one_step()
    {
      for(int i = int(up_to_date.size()) - 1; i > 0; --i)
      {
        products_0[i].swap(products_0[i - 1]);
        if(not products_1.empty())
          products_1[i].swap(products_1[i - 1]);
        up_to_date[i] = up_to_date[i - 1];
      }
      set_outdated(0);
    }

    // the products of solution `i` are recomputed when needed
    void
    set_outdated(unsigned int const i)
    {
      if(i < up_to_date.size())
        up_to_date[i] = false;
    }

    // products_0[i] = A_0 x_i and products_1[i] = A_1 x_i, newest first
    std::vector<VectorType> products_0;
    std::vector<VectorType> products_1;
    std::vector<bool>       up_to_date;
  };

  /*
   * Overwrites `dst` by the linear combination of the solutions at previous time steps,
   * `history`, minimizing the residual of the linear system with operator `vmult` and right-hand
   * side `rhs`, see `InitialGuessType::Projection`.
   * `vmult(dst, src, c)` applies A(c) with the current scaling factor
   * `c = scaling_factor`, see `ProductsProjection`. The products of A(c) with
   * the previous solutions are recomputed in each call, unless
   * `products_stored` stores them.
   * `history_projection` holds older solutions, which the time integrator no
   * longer needs and which are stored for the projection only; it may be empty.
   * `eps` is the relative tolerance below which a vector is considered linearly
   * dependent on the newer ones and dropped, see `compute_QR_decomposition()`.
   */
  void
  compute_initial_guess_projection(
    VectorType &                                                                dst,
    std::vector<VectorType> const &                                             history,
    std::vector<VectorType> const &                                             history_projection,
    double const                                                                eps,
    VectorType const &                                                          rhs,
    std::function<void(VectorType &, VectorType const &, double const)> const & vmult,
    double const                                                                scaling_factor,
    ProductsProjection & products_stored) const;

  /*
   * Returns the number of older solutions to be stored for the projection
   * initial guess in addition to the `order` solutions of the time integrator.
   */
  unsigned int
  get_n_vectors_projection_additional(InitialGuessType const initial_guess_type,
                                      unsigned int const     n_vectors_projection) const;

  Parameters const & param;

  // number of refinement steps, where the time step size is reduced in
  // factors of 2 with each refinement
  unsigned int const refine_steps_time;

  // global cfl number
  double const cfl;

  // spatial discretization operator
  std::shared_ptr<SpatialOperatorBase<dim, Number>> operator_base;

  // convective term formulated explicitly
  bool                    needs_vector_convective_term;
  std::vector<VectorType> vec_convective_term;
  VectorType              convective_term_np;

  // required for strongly-coupled partitioned iteration
  bool first_coupling_iteration;
  bool store_solution;

  // Splitting schemes: the sub-steps are repeated within a time step, see
  // Parameters::divergence_correction_iterations. The linear solvers start from the solution of
  // the previous pass.
  DivergenceCorrectionIterations<VectorType> divergence_correction_iterations;

  bool is_repeated_pass;

  void
  print_divergence_correction_iterations(bool const converged) const;

  // The passes use the same transport velocity and viscosity. These are the velocity of the
  // previous coupling iteration in a partitioned scheme, in which every coupling iteration starts
  // with the same correction.
  VectorType velocity_last_coupling_iteration;
  VectorType divergence_correction_begin;

  bool   update_velocity;
  bool   update_pressure;
  bool   jfnk_probe_active           = false;
  double jfnk_probe_rel_tol          = 1.0;
  double jfnk_probe_abs_tol          = 0.0;
  bool   jfnk_probe_allow_relaxation = false;

  std::pair<double, double>
  get_effective_picard_tolerances(double const base_rel_tol, double const base_abs_tol) const
  {
    if(not jfnk_probe_active)
      return {base_rel_tol, base_abs_tol};

    double const eff_rel = jfnk_probe_allow_relaxation ?
                             std::max(base_rel_tol, jfnk_probe_rel_tol) :
                             std::min(base_rel_tol, jfnk_probe_rel_tol);
    double const eff_abs =
      (jfnk_probe_abs_tol <= 0.0) ?
        base_abs_tol :
        (jfnk_probe_allow_relaxation ? jfnk_probe_abs_tol :
                                       std::min(base_abs_tol, jfnk_probe_abs_tol));
    return {eff_rel, eff_abs};
  }

  // This object allows to access utility functions needed for ALE
  std::shared_ptr<HelpersALE<dim, Number> const> helpers_ale;

private:
  void
  get_quantities_and_times(
    std::vector<VectorType const *> &                             quantities,
    std::vector<double> &                                         times,
    std::function<VectorType const *(unsigned int const)> const & get_quantity) const;

  void
  get_quantities_and_times_np(
    std::vector<VectorType const *> &                             quantities,
    std::vector<double> &                                         times,
    std::function<VectorType const *(unsigned int const)> const & get_quantity,
    std::function<VectorType const *()> const &                   get_quantity_np) const;

  void
  initialize_vec_convective_term();

  /*
   * Evaluates the explicit convective terms of all times again, e.g., after the
   * velocities have been transferred to a different discretization.
   */
  void
  recompute_convective_terms();

  void
  collect_all_amr_vectors(std::vector<VectorType *> & vectors_velocity,
                          std::vector<VectorType *> & vectors_pressure);

  double
  calculate_time_step_size() final;

  double
  recalculate_time_step_size() const final;

  virtual VectorType const &
  get_velocity(unsigned int i /* t_{n-i} */) const = 0;

  virtual VectorType const &
  get_pressure(unsigned int i /* t_{n-i} */) const = 0;

  virtual void
  set_velocity(VectorType const & velocity, unsigned int const i /* t_{n-i} */) = 0;

  virtual void
  set_pressure(VectorType const & pressure, unsigned int const i /* t_{n-i} */) = 0;

  void
  postprocessing() const final;

  void
  postprocessing_steady_problem() const final;

  // postprocessor
  std::shared_ptr<PostProcessorInterface<Number>> postprocessor;

  // ALE
  VectorType              grid_velocity;
  std::vector<VectorType> vec_grid_coordinates;
  VectorType              grid_coordinates_np;

  // see read_restart_header_extension()
  bool divergence_correction_in_restart_files = false;

  std::vector<VectorType *> additional_restart_vectors_velocity;
  std::vector<VectorType *> additional_amr_vectors_velocity;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_H_ */
