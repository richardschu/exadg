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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_PRESSURE_CORRECTION_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_PRESSURE_CORRECTION_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/time_integration/time_int_bdf.h>

namespace ExaDG
{
namespace IncNS
{
// forward declarations
template<int dim, typename Number>
class OperatorPressureCorrection;

template<int dim, typename Number>
class TimeIntBDFPressureCorrection : public TimeIntBDF<dim, Number>
{
private:
  typedef TimeIntBDF<dim, Number> Base;

  typedef typename Base::VectorType VectorType;

  typedef OperatorPressureCorrection<dim, Number> Operator;

public:
  TimeIntBDFPressureCorrection(std::shared_ptr<Operator>                       operator_in,
                               std::shared_ptr<HelpersALE<dim, Number> const>  helpers_ale_in,
                               std::shared_ptr<PostProcessorInterface<Number>> postprocessor_in,
                               Parameters const &                              param_in,
                               MPI_Comm const &                                mpi_comm_in,
                               bool const                                      is_test_in);

  virtual ~TimeIntBDFPressureCorrection()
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
    s.momentum_or_coupled_calls        = iterations_momentum.first;
    s.momentum_or_coupled_newton_iters = std::get<0>(iterations_momentum.second);
    s.momentum_or_coupled_linear_iters = std::get<1>(iterations_momentum.second);
    s.pressure_calls                   = iterations_pressure.first;
    s.pressure_linear_iters            = iterations_pressure.second;
    s.projection_or_penalty_calls      = iterations_projection.first;
    s.projection_or_penalty_iters      = iterations_projection.second;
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

private:
  void
  allocate_vectors() final;

  void
  setup_derived() final;

  void
  update_time_integrator_constants() final;

  void
  initialize_current_solution() final;

  void
  initialize_former_multistep_dof_vectors() final;

  void
  get_vectors_serialization(std::vector<VectorType const *> & vectors_velocity,
                            std::vector<VectorType const *> & vectors_pressure) const final;

  void
  set_vectors_deserialization(std::vector<VectorType> const & vectors_velocity,
                              std::vector<VectorType> const & vectors_pressure) final;

  void
  update_after_deserialization() final;

  void
  collect_amr_vectors(std::vector<VectorType *> & vectors_velocity,
                      std::vector<VectorType *> & vectors_pressure) final;

  void
  post_amr_transfer() final;

  void
  initialize_pressure_on_boundary();

  void
  do_timestep_solve() final;

  void
  solve_steady_problem() final;

  double
  evaluate_residual();

  void
  momentum_step();

  // penalty parameters and penalty terms of the momentum equation, see
  // Parameters::apply_penalty_terms_in_postprocessing_step
  void
  prepare_penalty_terms_momentum_step();

  void
  rhs_add_penalty_terms(VectorType & rhs) const;

  // With `residual_evaluation`, the inhomogeneous parts of the linearly implicit
  // convective term and of the viscous term are omitted, since they are part of
  // `evaluate_linearized_residual()`.
  void
  rhs_momentum(VectorType &       rhs,
               VectorType const & transport_velocity,
               bool const         residual_evaluation = false);

  void
  pressure_step(VectorType & pressure_increment);

  void
  projection_step(VectorType const & pressure_increment);

  void
  evaluate_convective_term();

  void
  rhs_projection(VectorType & rhs, VectorType const & pressure_increment) const;

  void
  pressure_update(VectorType const & pressure_increment);

  void
  calculate_chi(double & chi) const;

  void
  rhs_pressure(VectorType & rhs) const;

  void
  prepare_vectors_for_next_timestep() final;

  VectorType const &
  get_velocity(unsigned int i /* t_{n-i} */) const final;

  VectorType const &
  get_pressure(unsigned int i /* t_{n-i} */) const final;

  void
  set_velocity(VectorType const & velocity, unsigned int const i /* t_{n-i} */) final;

  void
  set_pressure(VectorType const & pressure, unsigned int const i /* t_{n-i} */) final;

  std::shared_ptr<Operator> pde_operator;

  VectorType              velocity_np;
  std::vector<VectorType> velocity;

  VectorType              pressure_np;
  std::vector<VectorType> pressure;

  // velocities and pressures older than `velocity` and `pressure`, stored for
  // `InitialGuessType::Projection` only
  std::vector<VectorType> vector_projection_velocity;
  std::vector<VectorType> vector_projection_pressure;

  // products of the momentum operator with `velocity` and
  // `vector_projection_velocity` and of the Laplace operator with `pressure`
  // and `vector_projection_pressure`, stored for `InitialGuessType::Projection`
  // only
  typename Base::ProductsProjection products_projection_velocity;
  typename Base::ProductsProjection products_projection_pressure;

  // incremental formulation of pressure-correction scheme
  unsigned int order_pressure_extrapolation;

  // time integrator constants: extrapolation scheme
  ExtrapolationConstants extra_pressure_gradient;

  // stores pressure Dirichlet boundary values at previous times
  std::vector<VectorType> pressure_dbc;

  // required for strongly-coupled partitioned FSI
  VectorType pressure_increment_last_iter;
  VectorType velocity_momentum_last_iter;
  VectorType velocity_projection_last_iter;

  // see Parameters::incremental_penalty_step
  VectorType penalty_terms_previous_velocity;
  VectorType monolithic_div_bc_base;

  // iteration counts
  std::pair<
    unsigned int /* calls */,
    std::tuple<unsigned long long, unsigned long long> /* iteration counts {Newton, linear} */>
    iterations_momentum;
  std::pair<unsigned int /* calls */, unsigned long long /* iteration counts */>
    iterations_pressure;
  std::pair<unsigned int /* calls */, unsigned long long /* iteration counts */>
    iterations_projection;
};

} // namespace IncNS
} // namespace ExaDG


#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_TIME_INTEGRATION_TIME_INT_BDF_PRESSURE_CORRECTION_H_ \
        */
