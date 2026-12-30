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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_DRIVER_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_DRIVER_H_

// ExaDG
#include <exadg/fluid_structure_interaction/acceleration_schemes/parameters.h>
#include <exadg/fluid_structure_interaction/acceleration_schemes/partitioned_solver.h>
#include <exadg/fluid_structure_interaction/monolithic/monolithic_schur_solver.h>
#include <exadg/fluid_structure_interaction/monolithic/pressure_structure_monolithic_solver.h>
#include <exadg/fluid_structure_interaction/single_field_solvers/fluid.h>
#include <exadg/fluid_structure_interaction/single_field_solvers/structure.h>
#include <exadg/fluid_structure_interaction/user_interface/application_base.h>
#include <exadg/functions_and_boundary_conditions/interface_coupling.h>
#include <exadg/utilities/timer_tree.h>

// deal.II
#include <deal.II/base/timer.h>

// C/C++
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace FSI
{
struct OperatorVerificationReport;
template<int dim, typename Number>
class Driver
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

public:
  Driver(std::string const &                           input_file,
         MPI_Comm const &                              comm,
         std::shared_ptr<ApplicationBase<dim, Number>> application,
         bool const                                    is_test);

  void
  setup();

  void
  solve() const;

  void
  print_performance_results(double const total_time) const;

  std::shared_ptr<SolverFluid<dim, Number>>
  get_fluid() const
  {
    return fluid;
  }

  std::shared_ptr<SolverStructure<dim, Number>>
  get_structure() const
  {
    return structure;
  }

  std::shared_ptr<InterfaceCoupling<1, dim, Number>>
  get_structure_to_fluid() const
  {
    return structure_to_fluid;
  }

  std::shared_ptr<InterfaceCoupling<1, dim, Number>>
  get_fluid_to_structure() const
  {
    return fluid_to_structure;
  }

  std::shared_ptr<InterfaceCoupling<1, dim, Number>>
  get_structure_to_ale() const
  {
    return structure_to_ale;
  }

  Parameters const &
  get_parameters() const
  {
    return parameters;
  }

  void
  move_fluid_mesh(VectorType const & displacement_structure) const
  {
    solve_subproblem_mesh(displacement_structure);
  }

  std::shared_ptr<OperatorVerificationReport>
  get_last_operator_report() const
  {
    return last_operator_report;
  }

  VectorType const &
  get_traction_fluid_n() const
  {
    return traction_fluid_n;
  }

  VectorType const *
  get_last_initial_wall_residual() const
  {
    if(pressure_structure_monolithic_solver.get() != nullptr)
      return &pressure_structure_monolithic_solver->get_last_initial_wall_residual();
    if(monolithic_schur_solver.get() != nullptr)
      return &monolithic_schur_solver->get_last_initial_wall_residual();
    return nullptr;
  }

private:
  void
  setup_interface_coupling() const;

  bool
  do_adaptive_refinement() const;

  void
  set_start_time() const;

  void
  synchronize_time_step_size() const;

  /*
   * The fluid mesh moves with the displacement of the structure relative to
   * the imaged geometry, i.e., with `displacement_structure` minus the
   * displacement u_dia of a prestressed start, see `PrestressMode::Read`.
   */
  void
  coupling_structure_to_ale(VectorType const & displacement_structure) const;

  /*
   * `PrestressMode::Compute`: compute the load of the fluid on the imaged
   * geometry, solve the inverse problem for the stress-free reference
   * configuration of the structure, and store the prestress state.
   */
  void
  solve_prestress() const;

  /*
   * Force of the fluid state (velocity, pressure) on the structure at the
   * interface quadrature points of the fluid, computed as in the coupling with
   * `TractionTransfer::Residual`.
   */
  void
  compute_fluid_force_points(std::vector<dealii::Tensor<1, dim, double>> & force_points,
                             VectorType const &                            velocity_fluid,
                             VectorType const &                            pressure_fluid) const;

  /*
   * Nodal force on the structure of the force at the interface quadrature
   * points of the fluid, condensed with the constraints of the structure in
   * its current reference configuration.
   */
  void
  assemble_force_on_structure(
    VectorType &                                        force_structure,
    std::vector<dealii::Tensor<1, dim, double>> const & force_points) const;

  /*
   * Print the equilibrium of the prestressed start at the start time, i.e.,
   * the residual of the structure without inertia relative to the force of
   * the prestress state.
   */
  void
  print_prestress_equilibrium() const;

  void
  coupling_structure_to_fluid(unsigned int const iteration) const;

  void
  coupling_fluid_to_structure(bool const end_of_time_step,
                              bool const first_coupling_iteration) const;

  void
  solve_subproblem_mesh(VectorType const & displacement_structure) const;

  void
  solve_subproblem_fluid(unsigned int const iteration,
                         bool const         update_velocity,
                         bool const         update_pressure) const;

  void
  solve_subproblem_structure(unsigned int const iteration) const;

  double
  compute_robin_parameter() const;

  void
  update_robin_parameters(double const & robin_parameter_in) const;

  /*
   * Solves the coupled problem of a time step. With `is_repetition`, the problem is solved again in
   * the same time step, starting from the last solution.
   */
  void
  solve_coupled_problem(bool const is_repetition) const;

  /*
   * Final update of the fluid velocity for `UpdateMethod::ImplicitPressureStructure`, including the
   * iterations of the divergence correction.
   */
  void
  solve_fluid_velocity() const;

  void
  apply_dirichlet_robin_scheme(VectorType &       displacement_structure_tilde,
                               VectorType const & displacement_structure,
                               unsigned int const iteration) const;

  double
  evaluate_unpenalized_coupled_force_residual(VectorType const & d_np_candidate,
                                              double const       active_robin_parameter) const;

  double
  compute_interface_velocity_jump_l2() const;

  /*
   * Cumulative solver work counters (name, value) in a fixed order. The
   * difference of two calls gives the work of the steps in between.
   */
  std::vector<std::pair<std::string, double>>
  collect_cumulative_work_counters() const;

  void
  assemble_interface_net_volume_vector(VectorType & c_gamma) const;

  double
  compute_parallel_port_net_resistance_pa() const;

  double
  compute_fluid_interface_power_uh(
    std::vector<dealii::Tensor<1, dim, double>> const & force_q) const;

  double
  compute_fluid_domain_volume() const;

  void
  print_multigrid_summary_line(std::string const &             tag,
                               std::string const &             field_name,
                               MultigridDiagnosticInfo const & info) const;

  // MPI communicator
  MPI_Comm const mpi_comm;

  // output to std::cout
  dealii::ConditionalOStream pcout;

  // do not print wall times if is_test
  bool const is_test;

  // application
  std::shared_ptr<ApplicationBase<dim, Number>> application;

  std::shared_ptr<SolverStructure<dim, Number>> structure;

  std::shared_ptr<SolverFluid<dim, Number>> fluid;

  // interface coupling
  mutable std::shared_ptr<InterfaceCoupling<1 /* rank */, dim, Number>> structure_to_fluid;
  mutable std::shared_ptr<InterfaceCoupling<1 /* rank */, dim, Number>> structure_to_ale;
  mutable std::shared_ptr<InterfaceCoupling<1 /* rank */, dim, Number>> fluid_to_structure;

  // `TractionTransfer::Residual`: velocity and pressure part of the fluid force
  // in the quadrature points of the fluid interface, and whether the fluid
  // velocity and pressure have been updated in the last fluid solve. Before
  // the first fluid solve, both parts are computed.
  mutable std::vector<dealii::Tensor<1, dim, double>> force_fluid_velocity;
  mutable std::vector<dealii::Tensor<1, dim, double>> force_fluid_pressure;
  mutable bool                                        fluid_velocity_updated = true;
  mutable bool                                        fluid_pressure_updated = true;

  // Fluid traction at t_n and t_{n+1} for the time integration of the
  // structure, see coupling_fluid_to_structure(): the fluid stress for
  // `TractionTransfer::PointEvaluation`, the force vector of the structure for
  // `TractionTransfer::Residual`.
  mutable VectorType traction_fluid_n;
  mutable VectorType traction_fluid_np;

  // Parameters for partitioned FSI schemes
  Parameters parameters;

  // Computation time
  mutable TimerTree timer_tree;

  // Partitioned FSI solver
  std::shared_ptr<PartitionedSolver<dim, Number>> partitioned_solver;

  // Monolithic pressure-structure FSI solver (Mode 1)
  std::shared_ptr<PressureStructureMonolithicSolver<dim, Number>>
    pressure_structure_monolithic_solver;

  // General monolithic Schur Newton-Krylov FSI solver (Mode 2)
  std::shared_ptr<MonolithicSchurSolver<dim, Number>> monolithic_schur_solver;

  // Per-step state for fair partitioned coupled-residual stopping and inexact inner solves
  mutable double       active_partitioned_robin_parameter = 0.0;
  mutable double       part_step_coupled_res_0            = -1.0;
  mutable double       part_step_latest_coupled_res       = 0.0;
  mutable double       part_step_prev_rel_ratio           = 1.0;
  mutable bool         part_step_force_converged          = false;
  mutable bool         part_iter_used_inexact_solvers     = false;
  mutable unsigned int part_step_iter_counter             = 0;

  // End-of-step parity diagnostics accumulated when print_detailed_work_stats is enabled
  mutable double       max_end_step_coupled_residual        = 0.0;
  mutable double       sum_sq_end_step_coupled_residual     = 0.0;
  mutable double       max_end_step_interface_vel_jump_l2   = 0.0;
  mutable double       sum_sq_end_step_interface_vel_jump   = 0.0;
  mutable double       cum_interface_work_solid_genalpha    = 0.0;
  mutable double       cum_interface_work_fluid_trace_np    = 0.0;
  mutable double       cum_interface_work_fluid_uh_np       = 0.0;
  mutable double       max_end_step_port_bc_defect_pa       = 0.0;
  mutable double       sum_sq_end_step_port_bc_defect_pa    = 0.0;
  mutable double       max_end_step_port_trace_defect_pa    = 0.0;
  mutable double       sum_sq_end_step_port_trace_defect_pa = 0.0;
  mutable unsigned int n_diagnostic_steps                   = 0;

  // Per-step work and wall time for the [FSI_STEP] lines and the list of
  // steps (step, time, end-of-step coupled residual) that did not converge.
  mutable dealii::Timer                                         step_timer;
  mutable std::vector<std::pair<std::string, double>>           step_counters_begin;
  mutable std::vector<std::tuple<unsigned int, double, double>> unconverged_step_list;

  // Per-step rank-1 scalar net-volume Robin filter state for partitioned coupling
  mutable VectorType         part_net_vol_c_gamma;
  mutable VectorType         part_net_vol_z_gamma;
  mutable double             part_net_vol_alpha                = 0.0;
  mutable double             part_net_vol_denom                = 1.0;
  mutable unsigned long long n_net_vol_robin_structure_vcycles = 0;

  mutable std::shared_ptr<OperatorVerificationReport> last_operator_report;
};

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_DRIVER_H_ */
