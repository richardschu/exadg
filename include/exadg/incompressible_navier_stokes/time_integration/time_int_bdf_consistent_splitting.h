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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_CONSISTENT_SPLITTING_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_CONSISTENT_SPLITTING_H_

#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf.h>

namespace ExaDG
{
namespace IncNS
{
// forward declarations
template<int dim, typename Number>
class OperatorConsistentSplitting;

template<int dim, typename Number>
class TimeIntBDFConsistentSplitting : public TimeIntBDF<dim, Number>
{
private:
  typedef TimeIntBDF<dim, Number> Base;

  typedef typename Base::VectorType VectorType;

  typedef OperatorConsistentSplitting<dim, Number> Operator;

public:
  TimeIntBDFConsistentSplitting(std::shared_ptr<Operator>                       operator_in,
                                std::shared_ptr<HelpersALE<dim, Number> const>  helpers_ale_in,
                                std::shared_ptr<PostProcessorInterface<Number>> postprocessor_in,
                                Parameters const &                              param_in,
                                MPI_Comm const &                                mpi_comm_in,
                                bool const                                      is_test_in);

  virtual ~TimeIntBDFConsistentSplitting()
  {
  }

  void
  postprocessing_stability_analysis();

  void
  print_iterations() const final;

  typename Base::FluidWorkStats
  get_fluid_work_stats() const final
  {
    typename Base::FluidWorkStats s;
    s.momentum_or_coupled_calls        = iterations_viscous.first;
    s.momentum_or_coupled_newton_iters = std::get<0>(iterations_viscous.second);
    s.momentum_or_coupled_linear_iters = std::get<1>(iterations_viscous.second);
    s.pressure_calls                   = iterations_pressure.first;
    s.pressure_linear_iters            = iterations_pressure.second;
    s.projection_or_penalty_calls =
      iterations_projection.first + iterations_penalty.first + iterations_mass.first;
    s.projection_or_penalty_iters =
      iterations_projection.second + iterations_penalty.second + iterations_mass.second;
    return s;
  }

  VectorType const &
  get_velocity() const final;

  VectorType const &
  get_velocity_np() const final;

  VectorType const &
  get_pressure() const final;

  VectorType const &
  get_pressure_np() const final;

  bool
  supports_monolithic_pressure_structure() const final
  {
    return true;
  }

  void
  get_monolithic_ppe_initial_guess(VectorType & ppe_unknown) const final;

  void
  evaluate_monolithic_pressure_poisson_rhs(VectorType & ppe_rhs) final;

  void
  evaluate_monolithic_pressure_poisson_rhs_delta(VectorType & delta_ppe_rhs,
                                                 VectorType & delta_pressure_rotational,
                                                 bool &       has_rotational_pressure_delta) final;

  void
  set_monolithic_pressure_from_ppe_unknown(VectorType const & ppe_unknown) final;

  void
  apply_monolithic_pressure_poisson_operator(VectorType & dst, VectorType const & src) const final;

  void
  apply_monolithic_pressure_poisson_preconditioner(VectorType &       dst,
                                                   VectorType const & src,
                                                   bool const include_ports = true) const final;

  void
  commit_monolithic_pressure_structure_step(VectorType const & ppe_unknown,
                                            unsigned int const krylov_iterations) final;

  // The PPE port model approximates the response of the momentum and
  // penalty steps that follow the PPE.
  bool
  monolithic_ppe_port_model_is_exact() const final
  {
    return false;
  }

private:
  void
  allocate_vectors() final;

  void
  setup_derived() final;

  void
  get_vectors_serialization(std::vector<VectorType const *> & vectors_velocity,
                            std::vector<VectorType const *> & vectors_pressure) const final;

  void
  set_vectors_deserialization(std::vector<VectorType> const & vectors_velocity,
                              std::vector<VectorType> const & vectors_pressure) final;

  void
  do_timestep_solve() final;

  // one pass of all sub-steps of the splitting scheme
  void
  do_sub_steps();

  void
  start_divergence_correction_iterations() final;

  bool
  update_divergence_correction_iterations(DivergenceCorrectionIterationsData const & data) final;

  void
  prepare_vectors_for_next_timestep() final;

  void
  evaluate_convective_term();

  void
  update_time_integrator_constants() final;

  void
  initialize_current_solution() final;

  void
  initialize_former_multistep_dof_vectors() final;

  void
  update_after_deserialization() final;

  void
  collect_amr_vectors(std::vector<VectorType *> & vectors_velocity,
                      std::vector<VectorType *> & vectors_pressure) final;

  void
  post_amr_transfer() final;

  void
  initialize_velocity_dbc();

  void
  pressure_step();

  void
  rhs_pressure(VectorType & rhs) const;

  /*
   * Penalty term of an obstacle: u_hat fulfills
   *
   *   gamma_0/dt u_hat = sum_i alpha_i/dt u_i - (u . grad) u + f ,
   *
   * and the momentum equation divided by gamma_0/dt + sigma has the velocity u of
   * SpatialOperatorBase::apply_immersed_obstacle_to_intermediate_velocity() instead of u_hat. The
   * other terms contain the divergence of u_hat, i.e., -gamma_0/dt div(u - u_hat) is added. The
   * viscous term is neglected in the obstacle, and the viscous part of the Neumann boundary
   * condition is multiplied by the coefficient of the Laplace operator.
   */
  void
  rhs_pressure_add_immersed_obstacle(VectorType & rhs, VectorType const & vorticity) const;

  void
  momentum_step();

  // penalty parameters and penalty terms of the momentum equation, see
  // Parameters::apply_penalty_terms_in_postprocessing_step
  void
  prepare_penalty_terms_momentum_step();

  void
  rhs_add_penalty_terms(VectorType & rhs) const;

  // With `residual_evaluation`, the inhomogeneous parts of the linearly
  // implicit convective term and of the viscous term are omitted, since they
  // are part of `evaluate_linearized_residual()`.
  void
  rhs_momentum(VectorType &       rhs,
               VectorType const & transport_velocity,
               bool const         residual_evaluation = false) const;

  void
  penalty_step();

  void
  solve_steady_problem() final;

  double
  evaluate_residual();

  VectorType const &
  get_velocity(unsigned int i /* t_{n-i} */) const final;

  VectorType const &
  get_pressure(unsigned int i /* t_{n-i} */) const final;

  void
  set_velocity(VectorType const & velocity, unsigned int const i /* t_{n-i} */) final;

  void
  set_pressure(VectorType const & pressure, unsigned int const i /* t_{n-i} */) final;

  std::shared_ptr<Operator> pde_operator;

  std::vector<VectorType> velocity;

  VectorType velocity_np;

  std::vector<VectorType> pressure;

  VectorType pressure_np;

  // see OperatorProjectionMethods::update_divergence_correction()
  VectorType divergence_correction;

  std::vector<VectorType> velocity_divergence;

  std::vector<VectorType> vec_convective_term_div;

  // Dirichlet data of the velocity, only used without the Leray projection
  std::vector<VectorType> velocity_dbc;
  VectorType              velocity_dbc_np;

  // solutions of the previous coupling iteration in a partitioned scheme (FSI)
  VectorType pressure_last_iter;
  VectorType velocity_momentum_last_iter;
  VectorType velocity_penalty_last_iter;

  // see Parameters::incremental_penalty_step
  VectorType penalty_terms_previous_velocity;
  VectorType monolithic_ppe_nbc_base;
  VectorType monolithic_r_proj_base;

  // iteration counts
  std::pair<unsigned int /* calls */, unsigned long long /* iteration counts */>
    iterations_pressure;
  std::pair<unsigned int /* calls */, unsigned long long /* iteration counts */>
    iterations_projection;
  std::pair<
    unsigned int /* calls */,
    std::tuple<unsigned long long, unsigned long long> /* iteration counts {Newton, linear} */>
    iterations_viscous;

  std::pair<unsigned int /* calls */, unsigned long long /* iteration counts */> iterations_penalty;
  std::pair<unsigned int /* calls */, unsigned long long /* iteration counts */> iterations_mass;

  // time integrator constants: extrapolation scheme
  ExtrapolationConstants extra_pressure_nbc;
  ExtrapolationConstants extra_pressure_rhs;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* INCLUDE_EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_Consistent_SPLITTING_H_ \
        */
