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

#ifndef EXADG_STRUCTURE_USER_INTERFACE_PARAMETERS_H_
#define EXADG_STRUCTURE_USER_INTERFACE_PARAMETERS_H_

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/operators/adaptive_mesh_refinement.h>
#include <exadg/operators/enum_types.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/fixed_point_solver.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/newton_solver_data.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>
#include <exadg/structure/user_interface/enum_types.h>
#include <exadg/time_integration/enum_types.h>
#include <exadg/time_integration/restart_data.h>
#include <exadg/time_integration/solver_info_data.h>
#include <exadg/utilities/device.h>

namespace ExaDG
{
namespace Structure
{
class Parameters
{
public:
  // standard constructor that initializes parameters with default values
  Parameters();

  void
  check() const;

  /**
   * Selects the devices, see `device` and `preconditioner_device`. To be called before check().
   */
  void
  set_devices(Device const device, Device const preconditioner_device);

  bool
  involves_h_multigrid() const;

  void
  print(dealii::ConditionalOStream const & pcout, std::string const & name) const;

private:
  void
  print_parameters_mathematical_model(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_physical_quantities(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_temporal_discretization(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_spatial_discretization(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_solver(dealii::ConditionalOStream const & pcout) const;

public:
  /****************************************************************************/
  /*                                                                          */
  /* MATHEMATICAL MODEL                                                       */
  /*                                                                          */
  /****************************************************************************/

  // description: see enum declaration
  ProblemType problem_type;

  // set true in order to consider body forces
  bool body_force;

  // are large deformations to be expected, than compute with non linear method
  bool large_deformation;

  // For nonlinear problems with large deformations, it is important to specify
  // whether the body forces are formulated with respect to the current deformed
  // configuration or the reference configuration.
  //
  // Option 1: pull_back_body_force = false
  // In this case, the body force is specified as force per undeformed volume. A
  // typical use case are density-proportional forces such as the gravitational
  // force. The body is then directly described in reference space,
  // b_0 = rho_0 * g, and the pull-back to the reference configuration is
  // deactivated.
  //
  // Option 2: pull_back_body_force = true
  // The body force is specified as force per deformed volume, and the body
  // force needs to be pulled-back according to b_0 = dv/dV * b, where the
  // volume ratio dv/dV depends on the current state of deformation.
  bool pull_back_body_force;

  // For nonlinear problems with large deformations, it is important to specify
  // whether the traction Neumann boundary condition is formulated with respect
  // to the current deformed configuration or the reference configuration. Both
  // cases appear in practice, so it needs to be specified by the user which
  // formulation is to be used.
  //
  // Option 1: pull_back_traction = false
  // In this case, the traction is specified as a force per undeformed area,
  // e.g., a force of fixed amount distributed uniformly over a surface of the
  // body. The force per deformed area is an unknown. Hence, it is more natural
  // to specify the traction in the reference configuration and deactivate the
  // pull-back from the current to the reference configuration.
  //
  // Option 2: pull_back_traction = true
  // The traction is known as a force per area of the deformed body. In this
  // case, the traction needs to be pulled-back to the reference configuration,
  // i.e., t_0 = da/dA * t, where the surface area ratio da/dA depends on the
  // current state of deformation. A typical use case would be fluid-structure
  // interaction problems where the fluid stresses are applied as traction
  // boundary conditions for the structure. Note that the direction of the
  // traction vector does not change by this pull-back operation.
  bool pull_back_traction;

  // For finite strain problems, integrate the stress terms in the spatial
  // configuration and if so, possibly force the residual to be evaluated in the
  // material configuration
  bool spatial_integration;
  bool force_material_residual;

  // Adopt numerically stable variants of the material models.
  bool stable_formulation;

  // For nonlinear material models, treatment of inadmissible deformation
  // states with J <= jacobian_tolerance, see InvalidJacobianTreatment.
  InvalidJacobianTreatment invalid_jacobian_treatment;

  // Lower bound tol > 0 below or equal to which the deformation Jacobian
  // J = det(F) at an integration point is treated as inadmissible
  // (J <= jacobian_tolerance), see InvalidJacobianTreatment and
  // NonLinearOperator::valid_deformation().
  double jacobian_tolerance;

  // For nonlinear problems, data precomputed and stored in the integration
  // points, see CacheLevel. The implementation depends on the material model.
  CacheLevel cache_level;

  /****************************************************************************/
  /*                                                                          */
  /* PHYSICAL QUANTITIES                                                      */
  /*                                                                          */
  /****************************************************************************/

  // density `rho_0` in material configuration; only relevant for unsteady
  // problems
  double density;

  // linear weak damping coefficient (mass proportional) for unsteady problems
  bool   weak_damping_active;
  double weak_damping_coefficient;

  /****************************************************************************/
  /*                                                                          */
  /* TEMPORAL DISCRETIZATION                                                  */
  /*                                                                          */
  /****************************************************************************/

  double       start_time;
  double       end_time;
  double       time_step_size;
  unsigned int max_number_of_time_steps;

  // number of refinements for temporal discretization
  unsigned int n_refine_time;

  // time integration architecture for unsteady problems
  TemporalDiscretizationScheme temporal_discretization;

  // BDF order (1 or 2) and startup mode for BDFConsistentSplitting
  unsigned int bdf_order;
  bool         bdf_start_with_low_order;

  GenAlphaType gen_alpha_type;

  // spectral radius rho_infty for generalized alpha time integration scheme
  double spectral_radius;

  // configure printing of solver performance (wall time, number of iterations)
  SolverInfoData solver_info_data;

  // set this variable to true to start the simulation from restart files
  bool restarted_simulation;

  // restart
  RestartData restart_data;

  // quasi-static solver

  // choose a value in [0,1] where 1 = maximum load (Neumann or Dirichlet)
  double load_increment;

  // Enable the use of extrapolation in continuation methods like
  // `ProblemType::InverseAnalysis` and `ProblemType::QuasiStatic` to obtain an
  // improved initial guess for the Newton solver executed in each load step. In
  // `ProblemType::InverseAnlysis`, the extrapolation is only used up until the
  // point where the full load is applied.
  bool use_extrapolation_continuation;

  /****************************************************************************/
  /*                                                                          */
  /* SPATIAL DISCRETIZATION                                                   */
  /*                                                                          */
  /****************************************************************************/

  // Grid data
  GridData grid;

  // Mapping
  unsigned int mapping_degree;

  // mapping degree for coarser grids in h-multigrid
  unsigned int mapping_degree_coarse_grids;

  // polynomial degree of shape functions
  unsigned int degree;

  // enable adaptive mesh refinement
  bool                       enable_adaptivity;
  AdaptiveMeshRefinementData amr_data;

  // pressure degree selection for BDFConsistentSplitting
  PressureDegree pressure_degree;

  // consistent splitting formulation and stabilization parameters
  CofactorTreatment        splitting_cofactor_treatment;
  StressDivergenceRecovery splitting_stress_divergence_recovery;
  bool                     splitting_include_geometric_rate;
  bool                     splitting_isochoric_traction_bc;
  bool                     splitting_leray_use_bdf_history;
  double                   splitting_leray_factor;
  double                   splitting_volume_penalty_factor;
  // Crossover time step dt_* of the Baumgarte cap (in the time units of the
  // problem): if positive, the volume penalty factors (main and startup) are
  // scaled by min(1, (dt / dt_*)^2), i.e. c0(dt) = c0 min(1, (dt/dt_*)^2) and
  // the PPE relaxation coefficient c0/dt^2 is capped at omega^2 = c0 / dt_*^2.
  // The scheme is unchanged for dt >= dt_*; for smaller steps the penalty
  // stays bounded as dt -> 0 on a fixed mesh, so that the scheme converges in
  // time. Main and startup factors share the same crossover. Zero disables
  // the cap (fixed c0). The default 0.02 corresponds to omega = 25 for the
  // BDF2 factor c0 = 0.25; problems with other time scales should set dt_*
  // relative to their own time scale (e.g. a fraction of the slowest period).
  double splitting_volume_penalty_crossover_time_step;
  // (c1, c0) used in the first-order startup steps of a higher-order BDF
  // scheme (default (1.0, 0.5), stable for BDF1); negative values select
  // splitting_leray_factor and splitting_volume_penalty_factor
  double splitting_leray_factor_startup;
  double splitting_volume_penalty_factor_startup;
  // augmentation beta_aug = factor * mu in the momentum step (default 10,
  // i.e. nu_eff = 0.45; 2 restores the complementing condition, but is
  // unstable with the dashpot in the pressure trace on fine meshes)
  double splitting_augmented_lagrangian_factor;
  double splitting_grad_div_parameter;
  // include the Robin dashpot traction in the isochoric traction trace of
  // the pressure Poisson equation (required for consistency in transients;
  // use together with splitting_augmented_lagrangian_factor of about 10,
  // since it is unstable for large dashpot coefficients relative to the mesh
  // size with weak augmentation)
  bool splitting_dashpot_in_pressure_trace;
  // number of momentum/pressure solves per time step: 1 is the two-step
  // splitting scheme; m > 1 re-solves the momentum step with the latest
  // pressure p^{n+1,(m-1)} in place of the extrapolation p^* (fixed-point
  // coupling of both substeps within the time step)
  unsigned int splitting_subiterations;
  // print one machine-readable [SPLIT_STEP] line per time step with solver
  // work, wall times, and constraint violation norms
  bool splitting_print_step_diagnostics;

  // use a matrix-based implementation of linear(ized) operators
  // Note that this parameter only decides about the implementation of the operator in the Krylov
  // solver. The decision whether a matrix-based or a matrix-free implementation within multigrid is
  // considered is separate.
  bool use_matrix_based_operator;

  // this parameter is only relevant if `use_matrix_based_operator == true`
  SparseMatrixType sparse_matrix_type;

  /****************************************************************************/
  /*                                                                          */
  /* SOLVER                                                                   */
  /*                                                                          */
  /****************************************************************************/

  // Inverse analysis solver parameters only relevant for
  // `ProblemType::InverseAnalysis`.
  FixedPointSolver::Parameters inverse_analysis_solver_parameters;
  // acceleration methods used *in* or *after* ramp phase
  bool                                 inverse_analysis_use_separate_ramp_solver;
  FixedPointSolver::AccelerationMethod inverse_analysis_acceleration_method_ramp;
  FixedPointSolver::AccelerationMethod inverse_analysis_acceleration_method_final;
  unsigned int                         inverse_analysis_max_retries_per_step;

  // Pull back the fiber directions, which are given in the configuration the
  // inverse analysis is solved for, to the iteratively updated reference
  // configuration in every fixed-point iteration, see
  // `Material::update_fiber_directions()`.
  bool inverse_analysis_pull_back_fiber_directions;

  // The Robin springs are at rest in the configuration the inverse analysis
  // is solved for instead of in the reference configuration, see
  // `Operator::set_robin_spring_rest_displacement()`.
  bool inverse_analysis_robin_springs_at_target;

  // Newton solver data (only relevant for nonlinear problems)
  Newton::SolverData newton_solver_data;

  // solver data
  SolverData solver_data;

  // description: see enum declaration
  Preconditioner preconditioner;

  // Device used to solve linear systems of equations. The setup, the evaluation of the residual,
  // and the linearization are always computed on the CPU.
  Device device;

  // Device used to apply the preconditioner, only relevant for `device == Device::GPU`. The
  // preconditioners that are only implemented for the CPU can be used with Device::CPU, where one
  // vector is copied in each direction in every iteration.
  Device preconditioner_device;

  // maximum polynomial degree for `device == Device::GPU`
  static unsigned int
  get_max_degree_device(ElementType const element_type)
  {
    return element_type == ElementType::Hypercube ? 4 : 3;
  }

  // Applies to time-dependent OR nonlinear problems: update of preconditioner

  // Should the preconditioner be updated at all (set to false to never update
  // the preconditioner)?
  bool update_preconditioner;
  // If the above option is set to true, one can specify in more detail when to
  // update the preconditioner exactly:
  // - every ... time steps (or load steps for QuasiStatic problems)
  unsigned int update_preconditioner_every_time_steps;
  // and within a time step or load step:
  // - every ... Newton iterations (first update is invoked in the first Newton
  // iteration)
  unsigned int update_preconditioner_every_newton_iterations;
  // - or once the Newton solver converged successfully (this option is
  // currently used in order to avoid invalid deformation states in
  // non-converged Newton iterations)
  bool update_preconditioner_once_newton_converged;

  // description: see declaration of MultigridData
  MultigridData multigrid_data;

  // Nonlinear problems with multigrid preconditioner: lower bound of the
  // deformation Jacobian J = det(I + Grad(d)) at the integration points of the
  // linearization vector interpolated to the coarse multigrid levels. Whenever
  // a coarse level falls below this bound (independently of the fine level's
  // min J, which may belong to an inadmissible trial iterate), its
  // linearization vector is halved (at most 5 times) or set to zero, and the
  // same safeguarded level vector is used for both the coarse tangent and any
  // deformation-dependent stiffness scaling. This avoids strongly indefinite
  // or inconsistently stiffened coarse-level operators if restricting a curved
  // high-order deformation to a lower degree (e.g., p = 2 -> 1 in thin boundary
  // layers) artificially inverts coarse cells. Setting it to 0 disables this
  // safeguard.
  double multigrid_coarse_level_min_jacobian;

  // Treatment of inadmissible deformation states (J <= jacobian_tolerance at
  // integration points) on the multigrid preconditioner levels. Defaults to
  // MultigridLevelInvalidJacobianTreatment::SameAsFine.
  MultigridLevelInvalidJacobianTreatment multigrid_level_invalid_jacobian_treatment;

  // Linear solver and preconditioner for the physical-pressure Poisson
  // equation in BDFConsistentSplitting.
  SolverData     pressure_solver_data;
  Preconditioner pressure_preconditioner;

  // Multigrid parameters of the pressure Poisson preconditioner (the momentum
  // step uses multigrid_data).
  MultigridData pressure_multigrid_data;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_USER_INTERFACE_PARAMETERS_H_ */
