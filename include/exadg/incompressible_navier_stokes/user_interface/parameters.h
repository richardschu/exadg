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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_PARAMETERS_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_PARAMETERS_H_

// deal.II
#include <deal.II/base/conditional_ostream.h>

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/incompressible_navier_stokes/user_interface/divergence_correction_iterations_data.h>
#include <exadg/incompressible_navier_stokes/user_interface/enum_types.h>
#include <exadg/incompressible_navier_stokes/user_interface/viscosity_model_data.h>
#include <exadg/operators/adaptive_mesh_refinement.h>
#include <exadg/operators/inverse_mass_parameters.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/newton_solver_data.h>
#include <exadg/solvers_and_preconditioners/preconditioners/enum_types.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>
#include <exadg/time_integration/enum_types.h>
#include <exadg/time_integration/restart_data.h>
#include <exadg/time_integration/solver_info_data.h>
#include <exadg/utilities/device.h>

namespace ExaDG
{
namespace IncNS
{
class Parameters
{
public:
  // standard constructor that initializes parameters
  Parameters();

  void
  check(dealii::ConditionalOStream const & pcout) const;

  bool
  convective_problem() const;

  bool
  viscous_problem() const;

  bool
  viscosity_is_variable() const;

  bool
  non_explicit_convective_problem() const;

  bool
  implicit_nonlinear_convective_problem() const;

  // see divergence_error_correction
  bool
  use_divergence_correction() const;

  // see apply_penalty_terms_in_postprocessing_step
  bool
  penalty_terms_in_momentum_equation() const;

  bool
  penalty_terms_in_separate_step() const;

  // see incremental_penalty_step
  bool
  use_incremental_penalty_step() const;

  bool
  nonlinear_viscous_problem() const;

  bool
  nonlinear_problem_has_to_be_solved() const;

  // grad-div term gamma G in the operator and the residual
  bool
  grad_div_penalty() const;

  // exact augmentation gamma B^T M_p^{-1} B in the operator and the residual
  bool
  grad_div_augmentation() const;

  // grad-div term gamma G in the preconditioner of the velocity block
  bool
  grad_div_in_velocity_preconditioner() const;

  // exact augmentation term gamma B^T M_p^{-1} B in the preconditioner of the velocity block
  bool
  grad_div_augmentation_in_velocity_preconditioner() const;

  bool
  involves_h_multigrid() const;

  unsigned int
  get_degree_p(unsigned int const degree_u) const;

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
  print_parameters_numerical_parameters(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_pressure_poisson(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_projection_step(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_momentum_step(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_dual_splitting(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_consistent_splitting(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_pressure_correction(dealii::ConditionalOStream const & pcout) const;

  void
  print_parameters_coupled_solver(dealii::ConditionalOStream const & pcout) const;

  // coupled solver
  bool
  involves_h_multigrid_velocity_block() const;

  bool
  involves_h_multigrid_pressure_block() const;


  // penalty step (coupled solver or projection methods)
  bool
  involves_h_multigrid_penalty_step() const;

  // projection methods
  bool
  involves_h_multigrid_pressure_step() const;

  bool
  involves_h_multigrid_momentum_step() const;

public:
  /**************************************************************************************/
  /*                                                                                    */
  /*                                 MATHEMATICAL MODEL                                 */
  /*                                                                                    */
  /**************************************************************************************/

  // description: see enum declaration
  ProblemType problem_type;

  // description: see enum declaration
  EquationType equation_type;

  // description: see enum declaration
  FormulationViscousTerm formulation_viscous_term;

  // description: see enum declaration
  FormulationConvectiveTerm formulation_convective_term;

  // use stable outflow boundary condition for convective term according to
  // Gravemeier et al. (2012)
  bool use_outflow_bc_convective_term;

  // if the body force vector on the right-hand side of the momentum equation of the
  // Navier-Stokes equations is unequal zero, set right_hand_side = true
  // This parameter also has to be true when considering the Boussinesq term.
  bool right_hand_side;

  // Boussinesq term (natural convection through buoyancy forces)
  bool boussinesq_term;

  // If Boussinesq term is activated: solves only for dynamic pressure variations if true,
  // and includes hydrostatic component if false.
  bool boussinesq_dynamic_part_only;

  /**************************************************************************************/
  /*                                                                                    */
  /*                 Arbitrary Lagrangian-Eulerian formulation (ALE)                    */
  /*                                                                                    */
  /**************************************************************************************/

  // use true to activate ALE formulation, otherwise the standard Eulerian formulation
  // with fixed mesh will be used
  bool ale_formulation;

  MeshMovementType mesh_movement_type;

  bool neumann_with_variable_normal_vector;

  /**************************************************************************************/
  /*                                                                                    */
  /*                                 PHYSICAL QUANTITIES                                */
  /*                                                                                    */
  /**************************************************************************************/

  // start time of simulation
  double start_time;

  // end time of simulation
  double end_time;

  // kinematic viscosity
  double viscosity;

  // density (not required by fluid solver which is formulated in terms of the kinematic
  // viscosity only, but for the calculation of the fluid stress for FSI problems)
  double density;

  // Boussinesq term
  double thermal_expansion_coefficient;
  double reference_temperature;

  /**************************************************************************************/
  /*                                                                                    */
  /*                             TEMPORAL DISCRETIZATION                                */
  /*                                                                                    */
  /**************************************************************************************/

  // description: see enum declaration
  SolverType solver_type;

  // description: see enum declaration
  TemporalDiscretization temporal_discretization;

  // description: see enum declaration
  TreatmentOfConvectiveTerm treatment_of_convective_term;

  // description: see enum declaration
  TimeStepCalculation calculation_of_time_step_size;

  // use adaptive time stepping?
  bool adaptive_time_stepping;

  // This parameter defines by which factor the time step size is allowed to increase
  // or to decrease in case of adaptive time step, e.g., if one wants to avoid large
  // jumps in the time step size. A factor of 1 implies that the time step size can not
  // change at all, while a factor towards infinity implies that arbitrary changes in
  // the time step size are allowed from one time step to the next.
  double adaptive_time_stepping_limiting_factor;

  // specify a maximum time step size in case of adaptive time stepping since the adaptive
  // time stepping algorithm would choose arbitrarily large time step sizes if the velocity field
  // is close to zero. This variable is only used for adaptive time stepping.
  double time_step_size_max;

  // Different variants are available for calculating the time step size based on a local CFL
  // criterion.
  CFLConditionType adaptive_time_stepping_cfl_type;

  // maximum velocity needed when calculating the time step according to cfl-condition
  double max_velocity;

  // cfl number: note that this cfl number is the first in a series of cfl numbers
  // when performing temporal convergence tests, i.e., cfl_real = cfl, cfl/2, cfl/4, ...
  // ("global" CFL number, can be larger than critical CFL in case
  // of operator-integration-factor splitting)
  double cfl;

  // dt = CFL/k_u^{exp} * h / || u ||
  double cfl_exponent_fe_degree_velocity;

  // C_eff: constant that has to be specified for time step calculation method
  // MaxEfficiency, which means that the time step is selected such that the errors of
  // the temporal and spatial discretization are comparable
  double c_eff;

  // user specified time step size:  note that this time_step_size is the first
  // in a series of time_step_size's when performing temporal convergence tests,
  // i.e., delta_t = time_step_size, time_step_size/2, ...
  double time_step_size;

  // maximum number of time steps
  unsigned int max_number_of_time_steps;

  // number of refinements for temporal discretization
  unsigned int n_refine_time;

  // order of BDF time integration scheme and extrapolation scheme
  unsigned int order_time_integrator;

  // start time integrator with low order time integrator, i.e., first order Euler method
  bool start_with_low_order;

  // description: see enum declaration
  ConvergenceCriterionSteadyProblem convergence_criterion_steady_problem;

  // Pseudo-timestepping for steady-state problems: These tolerances are only relevant
  // when using an unsteady solver to solve the steady Navier-Stokes equations.
  //
  // option ResidualNavierStokes:
  // - these tolerances refer to the norm of the residual of the steady
  //   Navier-Stokes equations.
  //
  // option SolutionIncrement:
  // - these tolerances refer to the norm of the increment of the solution
  //   vector from one time step to the next.
  double abs_tol_steady;
  double rel_tol_steady;

  // show solver performance (wall time, number of iterations) every ... timesteps
  SolverInfoData solver_info_data;

  // set this variable to true to start the simulation from restart files
  bool restarted_simulation;

  // restart
  RestartData restart_data;


  /**************************************************************************************/
  /*                                                                                    */
  /*                              SPATIAL DISCRETIZATION                                */
  /*                                                                                    */
  /**************************************************************************************/

  // Grid data
  GridData grid;

  // Mapping
  unsigned int mapping_degree;

  // mapping degree for coarser grids in h-multigrid
  unsigned int mapping_degree_coarse_grids;

  // type of spatial discretization approach
  SpatialDiscretization spatial_discretization;

  // Polynomial degree of velocity shape functions. In case of H-div Raviart-Thomas 'degree_u' is
  // the polynomial degree in normal direction and (degree_u - 1) is the degree in tangential
  // direction.
  unsigned int degree_u;

  // Polynomial degree of pressure shape functions
  DegreePressure degree_p;

  // Adaptive mesh refinement
  bool                       enable_adaptivity;
  AdaptiveMeshRefinementData amr_data;

  // convective term: upwind factor describes the scaling factor in front of the
  // stabilization term (which is strictly dissipative) of the numerical function
  // of the convective term. For the divergence formulation of the convective term with
  // local Lax-Friedrichs flux, a value of upwind_factor = 1.0 corresponds to the
  // theoretical value (e.g., maximum eigenvalue of the flux Jacobian, lambda = 2 |u*n|)
  // but a lower value (e.g., upwind_factor = 0.5, lambda = |u*n|) might be much more
  // advantages in terms of computational costs by allowing significantly larger time
  // step sizes.
  double upwind_factor;

  // Newton linearization of the convective term (implicit treatment): if true,
  // the factor of the upwind term, |u*n| for the convective formulation and
  // lambda for the divergence formulation, is linearized as well, such that
  // the linearized operator is the derivative of the nonlinear operator. If
  // false, this factor is kept fixed. Where |u*n| is not differentiable,
  // sign(0) = 0 is used.
  bool exact_linearization_upwind;

  // description: see enum declaration
  TypeDirichletBCs type_dirichlet_bc_convective;

  // description: see enum declaration
  InteriorPenaltyFormulation IP_formulation_viscous;

  // description: see enum declaration
  PenaltyTermDivergenceFormulation penalty_term_div_formulation;

  // interior penalty parameter scaling factor for Helmholtz equation of viscous step
  double IP_factor_viscous;

  // integration by parts of grad(P)
  bool gradp_integrated_by_parts;

  // type for formulation
  FormulationPressureGradientTerm gradp_formulation;

  // use boundary data if integrated by parts
  bool gradp_use_boundary_data;

  // integration by parts of div(U)
  bool divu_integrated_by_parts;

  // type of formulation
  FormulationVelocityDivergenceTerm divu_formulation;

  // use boundary data if integrated by parts
  bool divu_use_boundary_data;

  // For certain setups and types of boundary conditions, the pressure level is undefined,
  // e.g., if the velocity is prescribed on the whole boundary or in case of periodic
  // boundary conditions. This variable defines the method used to adjust the pressure level
  // in or to obtain a well-defined pressure solution.
  // If you observe convergence in the velocity error, but no convergence in the pressure
  // error, this might likely be related to the fact that this parameter has not been set
  // as intended.
  AdjustPressureLevel adjust_pressure_level;

  // use div-div penalty term
  bool use_divergence_penalty;

  // penalty factor of divergence penalty term
  double divergence_penalty_factor;

  // use continuity penalty term
  bool use_continuity_penalty;

  // penalty factor of continuity penalty term
  double continuity_penalty_factor;

  // If false, the divergence and continuity penalty terms are part of the momentum equation,
  // i.e., of the momentum step of the pressure-correction scheme and the consistent splitting
  // scheme, of the viscous step of the dual splitting scheme, and of the monolithic system of
  // equations of the coupled solver. There is no additional system of equations to be solved.
  //
  // If true, the penalty terms are applied in a separate step after the momentum equation has
  // been solved (pressure-correction scheme: as part of the projection step). A separate step is
  // always used if there is no system of equations to be solved in the momentum step, e.g., for
  // the Euler equations with an explicit convective term.
  bool apply_penalty_terms_in_postprocessing_step;

  // Only relevant for penalty terms in a separate step, which changes the velocity by a term
  // proportional to the time step size after the momentum equation has been solved and thereby
  // reduces the order of accuracy in time to one. If true, the momentum equation contains the
  // penalty terms of the previous velocity, and the separate step only corrects them, which is
  // of second order. The penalty terms are then multiplied by the time step size divided by
  // gamma_0 of the BDF scheme, i.e., by the same factor as in the momentum equation.
  bool incremental_penalty_step;

  // specify which components of the velocity field to penalize, i.e., normal
  // components only or all components
  ContinuityPenaltyComponents continuity_penalty_components;

  // specify whether boundary conditions prescribed for the velocity should be
  // used in continuity penalty operator. Otherwise, boundary faces are ignored.
  bool continuity_penalty_use_boundary_data;

  // type of penalty parameter (see enum declaration for more information)
  TypePenaltyParameter type_penalty_parameter;

  // Include the divergence and continuity penalty terms in the velocity-block
  // multigrid preconditioner when they are active in the monolithic coupled system.
  bool include_penalty_terms_in_velocity_preconditioner;

  // Coefficient gamma of the grad-div term, which is added to the momentum
  // operator of the coupled solver if gamma > 0, see GradDivKernel. It
  // enables the augmented Lagrangian approximation -S^{-1} ~ (nu + gamma)
  // M_p^{-1} of the Schur complement (SchurComplementPreconditioner::
  // InverseMassMatrix and CahouetChabard). Same unit as the viscosity.
  double grad_div_coefficient;

  // factor of the penalty parameter of the normal jumps in the grad-div term
  double grad_div_penalty_factor;

  // formulation of the grad-div term, see GradDivFormulation
  GradDivFormulation grad_div_formulation;

  // weighting of the augmented Lagrangian mass matrix, see GradDivWeighting
  GradDivWeighting grad_div_weighting;

  // optional divergence correction of phMG/pMG intergrid transfers for the
  // augmented momentum preconditioner, see GradDivTransferCorrection
  GradDivTransferCorrection grad_div_transfer_correction;
  unsigned int              grad_div_transfer_correction_iterations;

  /**************************************************************************************/
  /*                                                                                    */
  /*                            Variable viscosity models                               */
  /*                                                                                    */
  /**************************************************************************************/

  TreatmentOfVariableViscosity  treatment_of_variable_viscosity;
  TurbulenceModelData           turbulence_model_data;
  GeneralizedNewtonianModelData generalized_newtonian_model_data;
  bool                          prescribed_viscosity;

  /**************************************************************************************/
  /*                                                                                    */
  /*                              NUMERICAL PARAMETERS                                  */
  /*                                                                                    */
  /**************************************************************************************/

  // Implement block diagonal (block Jacobi) preconditioner in a matrix-free way
  // by solving the block Jacobi problems elementwise using iterative solvers and
  // matrix-free operator evaluation. By default, this variable should be set to true
  // because the matrix-based variant (which is used otherwise) is very slow and the
  // matrix-free variant can be expected to be much faster.
  // Only in case that convergence problems occur or for reasons of testing/debugging
  // the matrix-based variant should be used.
  bool implement_block_diagonal_preconditioner_matrix_free;

  // By default, the matrix-free implementation performs separate loops over all cells,
  // interior faces, and boundary faces. For a certain type of operations, however, it
  // is necessary to perform the face-loop as a loop over all faces of a cell with an
  // outer loop over all cells, e.g., preconditioners operating on the level of
  // individual cells (for example block Jacobi). With this parameter, the loop structure
  // can be changed to such an algorithm (cell_based_face_loops).
  bool use_cell_based_face_loops;

  // Solver data for block Jacobi preconditioner. Accordingly, this parameter is only
  // relevant if the block diagonal preconditioner is implemented in a matrix-free way
  // using an elementwise iterative solution procedure for which solver tolerances have to
  // be provided by the user. It was found that rather coarse relative solver  tolerances
  // of around 1.e-2 are enough and for lower tolerances one would 'over-solve' the local
  // preconditioning problems without a further benefit in global iteration counts.
  SolverData solver_data_block_diagonal;

  // Quadrature rule used to integrate the linearized convective term. This parameter is
  // therefore only relevant if linear systems of equations have to be solved involving
  // the convective term. The quadrature rule specified by this parameter is also used in
  // case of a linearly implicit formulation of the convective term.
  // Note that if the convective term is not involved in the momentum operator, this
  // parameter does not have any effect and the standard quadrature rule will be used
  // for the momentum operator.
  // For reasons of computational efficiency, it might be advantageous to use a standard
  // quadrature rule for the linear(ized) momentum operator in order to speed up
  // the computation. However, it was found that choosing a lower order quadrature rule
  // for the linearized problem only, increases the number of iterations significantly. It
  // was found that the quadrature rules used for the nonlinear and linear problems should
  // be the same. Hence, although this parameter speeds up the operator evaluation (i.e.
  // the wall time per iteration), it is unclear whether a lower order quadrature rule
  // really allows to achieve a more efficient method overall.
  QuadratureRuleLinearization quad_rule_linearization;

  // Device used to solve linear systems of equations: pressure Poisson equation, projection, and
  // momentum equation. The coupled solver runs on the CPU, but uses the GPU for the multigrid
  // preconditioners of both blocks, which take most of the time, and for an iterative solution of
  // the pressure block. The setup and the evaluation of the right-hand sides are always computed on
  // the CPU.
  Device device;

  // Devices used to apply the preconditioners of the pressure Poisson equation, the projection
  // step, and the momentum equation (coupled solver: multigrid for the pressure block, projection
  // step, and multigrid for the velocity block), only relevant for `device == Device::GPU`.
  Device preconditioner_device_pressure_poisson;
  Device preconditioner_device_projection;
  Device preconditioner_device_momentum;

  /**
   * Selects the devices, to be called before check(). Set `coarse_triangulations_needed` if the
   * mesh motion uses multigrid on the GPU, since it uses the same grid.
   */
  void
  set_devices(Device const device,
              Device const preconditioner_device_pressure_poisson,
              Device const preconditioner_device_projection,
              Device const preconditioner_device_momentum,
              bool const   coarse_triangulations_needed);

  // Steady solver or coupled solution of velocity and pressure in every time step
  bool
  is_coupled_solver() const;

  // Multigrid for the Laplace operator is part of the preconditioner of the pressure block.
  bool
  pressure_block_uses_multigrid() const;

  // Multigrid on the GPU needs global coarsening, i.e. `GridData::create_coarse_triangulations`.
  bool
  involves_h_multigrid_device() const;

  // Momentum equation and projection step: compute the corrections of the velocity in single
  // precision, see MixedPrecision. This is requested by `solver_data_momentum.mixed_precision` and
  // `solver_data_projection.mixed_precision`.
  bool
  iterative_refinement_momentum() const;

  bool
  iterative_refinement_projection() const;

  // maximum polynomial degree for `device == Device::GPU`
  static unsigned int constexpr max_degree_device = 6;
  // Same for all types of cells except hypercubes, and for SpatialDiscretization::HDIV. The shape
  // functions are applied as dense matrices in this case.
  static unsigned int constexpr max_degree_device_general = 3;

  /**************************************************************************************/
  /*                                                                                    */
  /*                 Solver parameters for mass matrix problem                          */
  /*                                                                                    */
  /**************************************************************************************/
  // These parameters are relevant if the inverse mass can not be realized as a cell-wise
  // matrix-free operator evaluation. The typical use case is a DG formulation with non hypercube
  // elements (e.g. simplex) or a continuous finite element space.
  InverseMassParameters inverse_mass_operator;

  /**************************************************************************************/
  /*                                                                                    */
  /*                            InverseMassPreconditioner                               */
  /*                                                                                    */
  /**************************************************************************************/

  // This parameter is used for all inverse mass preconditioners used for incompressible
  // Navier-Stokes solvers. Note that there is a separate parameter above for the inverse
  // mass operator (which needs to be inverted "exactly" for reasons of accuracy).
  // This parameter is only relevant if the mass operator is block diagonal and if the
  // inverse mass operator can not be realized as a matrix-free operator evaluation. The
  // typical use case is a DG formulation with non hypercube elements (e.g. simplex). In
  // these cases, however, you should think about replacing the inverse mass preconditioner
  // by a simple point Jacobi preconditioner as an efficient alternative to the (exact)
  // inverse mass preconditioner. This type of preconditioner is not available for an
  // H(div)-conforming formulation.

  InverseMassParameters inverse_mass_preconditioner;

  /**************************************************************************************/
  /*                                                                                    */
  /*                                 PROJECTION METHODS                                 */
  /*                                                                                    */
  /**************************************************************************************/

  // PRESSURE POISSON EQUATION

  // interior penalty parameter scaling factor for pressure Poisson equation
  double IP_factor_pressure;

  // solver data for pressure Poisson equation
  SolverData solver_data_pressure_poisson;

  // initial guess of the pressure Poisson solver
  InitialGuessType initial_guess_type_pressure_poisson;

  // number of previous pressures spanning the space of
  // `InitialGuessType::Projection`; the `order_time_integrator` vectors of the
  // time integrator are always used, larger values also store older pressures
  unsigned int n_vectors_projection_pressure_poisson;

  // relative tolerance below which a previous pressure is considered linearly
  // dependent on the newer ones and dropped from the projection space
  double eps_projection_pressure_poisson;

  // store the products of the Laplace operator with the previous pressures of
  // `InitialGuessType::Projection` instead of recomputing them in each time
  // step, which requires a constant operator, i.e., no ALE formulation
  bool store_products_projection_pressure_poisson;

  // description: see enum declaration
  PreconditionerPressurePoisson preconditioner_pressure_poisson;

  // update of preconditioner for this equation is currently not provided and not needed

  // description: see declaration of MultigridData
  MultigridData multigrid_data_pressure_poisson;

  // Update preconditioner before solving the linear system of equations.
  bool update_preconditioner_pressure_poisson;

  // Update preconditioner every ... time steps.
  // This variable is only used if update of preconditioner is true.
  unsigned int update_preconditioner_pressure_poisson_every_time_steps;

  // Dual splitting and consistent splitting: add the normal viscous stress
  // n . (2 nu eps(u)) n (divergence formulation) or nu n . grad(u) n (Laplace
  // formulation) of the extrapolated velocity to the pressure Dirichlet data of
  // the pressure Poisson equation. With a traction boundary condition split
  // into velocity Neumann data h_u and pressure Dirichlet data g_p, the exact
  // pressure on this boundary is g_p plus the normal viscous stress, not g_p.
  bool pressure_dirichlet_bc_with_viscous_stress;

  // PROJECTION STEP

  // description: see enum declaration
  SolverProjection solver_projection;

  // solver data for projection step
  SolverData solver_data_projection;

  // description: see enum declaration
  PreconditionerProjection preconditioner_projection;

  // description: see declaration of MultigridData
  MultigridData multigrid_data_projection;

  // Update preconditioner before solving the linear system of equations.
  // Note that this variable is only used when using an iterative method
  // to solve the global projection equation.
  bool update_preconditioner_projection;

  // Update preconditioner every ... time steps.
  // This variable is only used if update of preconditioner is true.
  unsigned int update_preconditioner_projection_every_time_steps;

  // description: see enum declaration (only relevant if block diagonal is used as
  // preconditioner)
  Elementwise::Preconditioner preconditioner_block_diagonal_projection;

  // solver data for block Jacobi preconditioner (only relevant if elementwise
  // iterative solution procedure is used for block diagonal preconditioner)
  SolverData solver_data_block_diagonal_projection;

  // MOMENTUM STEP

  // Newton solver data
  Newton::SolverData newton_solver_data_momentum;

  // Solver data for (linearized) momentum equation
  SolverData solver_data_momentum;

  // initial guess of the momentum solver
  InitialGuessType initial_guess_type_momentum;

  // number of previous velocities spanning the space of
  // `InitialGuessType::Projection`, see `n_vectors_projection_pressure_poisson`
  unsigned int n_vectors_projection_momentum;

  // see `eps_projection_pressure_poisson`
  double eps_projection_momentum;

  // see `store_products_projection_pressure_poisson`, the momentum operator has
  // to be constant apart from the scaling of the time derivative term, i.e., a
  // Newtonian fluid, no ALE formulation and no implicit convective term
  bool store_products_projection_momentum;

  // description: see enum declaration
  MomentumPreconditioner preconditioner_momentum;

  // update preconditioner before solving the linear system of equations
  // only necessary if the operator changes during the simulation
  bool update_preconditioner_momentum;

  // Update preconditioner every ... Newton iterations (only relevant for
  // nonlinear problems, i.e., if the convective term is formulated implicitly)
  // This variable is only used if update_preconditioner_coupled = true.
  unsigned int update_preconditioner_momentum_every_newton_iter;

  // Update preconditioner every ... time steps.
  // This variable is only used if update_preconditioner_coupled = true.
  unsigned int update_preconditioner_momentum_every_time_steps;

  // description: see declaration of MultigridData
  MultigridData multigrid_data_momentum;

  // description: see enum declaration
  MultigridOperatorType multigrid_operator_type_momentum;

  /**************************************************************************************/
  /*                                                                                    */
  /*                        HIGH-ORDER DUAL SPLITTING SCHEME                            */
  /*                                                                                    */
  /**************************************************************************************/

  // FORMULATIONS

  // order of extrapolation of viscous term and convective term in pressure Neumann BC
  unsigned int order_extrapolation_pressure_nbc;

  // The viscous step changes the flow rates at outlets with implicitly coupled
  // reduced-order models after the pressure step has used them. If true, the pressure
  // step takes into account the change of the previous time step. The difference between
  // the pressure at these outlets and the pressure of the reduced-order model is then of
  // second order instead of first order in time.
  bool extrapolate_flow_rate_change_of_viscous_step;

  // The divergence of the velocity at the end of a time step is of first order in time
  // for the dual splitting and the consistent splitting scheme (with Leray projection),
  // see OperatorProjectionMethods::update_divergence_correction(). The correction of the
  // pressure step makes it of second order. The same holds for the flow rates and
  // pressures at outlets with reduced-order models, which then fulfill the mass balance
  // exactly. For convection-dominated flows, the largest stable time step becomes smaller,
  // by up to a factor of two for the dual splitting scheme.
  // Equal-order polynomials are not possible, since the divergence error stabilizes the
  // pressure in this case.
  DivergenceErrorCorrection divergence_error_correction;

  // Iterations of all sub-steps in every time step of the dual splitting and the consistent
  // splitting scheme. After each pass, the divergence of the new velocity corrects the pressure of
  // the same time step, i.e. the solution converges to the one of the coupled solution approach,
  // see DivergenceCorrectionIterations. One iteration reduces the splitting error by a factor of
  // five to ten and allows larger time steps for high Reynolds numbers. Three iterations give
  // second order in time also at re-entrant corners. Requires the correction of the divergence
  // error. For FSI with UpdateMethod::ImplicitPressureStructure, use the parameters of the coupling
  // scheme instead.
  DivergenceCorrectionIterationsData divergence_correction_iterations;

  // description: see enum declaration
  // The formulation of the convective term in the boundary conditions for the dual
  // splitting scheme (there are two occurrences, the g_u_hat term
  // arising from the divergence term on the right-hand side of the pressure Poisson
  // equation as well as the pressure NBC for the dual splitting scheme)can be chosen
  // independently from the type of formulation used for the discretization of the
  // convective term in the Navier-Stokes equations.
  // As a default parameter, FormulationConvectiveTerm::ConvectiveFormulation is
  // used (exploiting that div(u)=0 holds in the continuous case).
  FormulationConvectiveTerm formulation_convective_term_bc;

  /**************************************************************************************/
  /*                                                                                    */
  /*                        CONSISTENT SPLITTING SCHEME                                 */
  /*                                                                                    */
  /**************************************************************************************/

  // FORMULATIONS

  // order of extrapolation of viscous term and convective term in the pressure righthandside
  unsigned int order_extrapolation_pressure_rhs;

  // use of Leray projection (recommended): without the Leray projection, the
  // temporal order of accuracy is reduced on a moving mesh (ALE).
  bool apply_leray_projection;

  /**************************************************************************************/
  /*                                                                                    */
  /*                            PRESSURE-CORRECTION SCHEME                              */
  /*                                                                                    */
  /**************************************************************************************/

  // order of pressure extrapolation in case of incremental formulation
  // a value of 0 corresponds to non-incremental formulation
  // and a value >=1 to incremental formulation
  unsigned int order_pressure_extrapolation;

  // rotational formulation
  bool rotational_formulation;


  /**************************************************************************************/
  /*                                                                                    */
  /*                            COUPLED NAVIER-STOKES SOLVER                            */
  /*                                                                                    */
  /**************************************************************************************/

  // use a scaling of the continuity equation
  bool use_scaling_continuity;

  // scaling factor continuity equation
  double scaling_factor_continuity;

  // solver tolerances Newton solver, also the tolerances and the maximum
  // number of iterations of the fixed-point iteration of the steady solver
  // (max_iter = 1: one Oseen solve without a convergence requirement)
  Newton::SolverData newton_solver_data_coupled;

  // SolverType::Steady with TreatmentOfConvectiveTerm::LinearlyImplicit:
  // fixed-point (Picard) iteration, each iteration solves the Oseen problem
  // linearized about the last iterate and relaxes the update by this factor in
  // (0, 1].
  double relaxation_factor_fixed_point;

  // SolverType::Steady: continuation, i.e., the steady problem is solved at
  // n_continuation_steps times equally spaced in [start_time, end_time], both
  // ends included, each starting from the solution at the previous time. The
  // application defines what depends on the time, e.g., the boundary data. One
  // step solves at time 0 without continuation.
  unsigned int n_continuation_steps;

  // Solver data for coupled solver
  SolverData solver_data_coupled;

  // initial guess of the coupled solver
  InitialGuessType initial_guess_type_coupled;

  // description: see enum declaration
  PreconditionerCoupled preconditioner_coupled;

  // Update preconditioner
  bool update_preconditioner_coupled;

  // Update preconditioner every ... Newton iterations (only relevant for
  // nonlinear problems, i.e., if the convective term is formulated implicitly)
  // or fixed-point iterations of the steady solver.
  // This variable is only used if update_preconditioner_coupled = true.
  unsigned int update_preconditioner_coupled_every_newton_iter;

  // Optional adaptive preconditioner rebuild trigger: when > 0, rebuilds the
  // coupled preconditioner whenever the previous linear iteration count exceeds
  // update_preconditioner_coupled_krylov_growth_factor * (linear iterations at last rebuild).
  double update_preconditioner_coupled_krylov_growth_factor;

  // Update preconditioner every ... time steps.
  // This variable is only used if update_preconditioner_coupled = true.
  unsigned int update_preconditioner_coupled_every_time_steps;

  // description: see enum declaration
  MomentumPreconditioner preconditioner_velocity_block;

  // description: see enum declaration
  MultigridOperatorType multigrid_operator_type_velocity_block;

  // description: see declaration
  MultigridData multigrid_data_velocity_block;

  // The momentum block is inverted "exactly" in block preconditioner
  // by solving the velocity convection-diffusion problem to a given
  // relative tolerance
  bool iterative_solve_of_velocity_block;

  // solver data for velocity block (only relevant if velocity block
  // is inverted exactly)
  SolverData solver_data_velocity_block;

  // description: see enum declaration
  SchurComplementPreconditioner preconditioner_pressure_block;

  // Consider the penalty coefficient of an immersed obstacle in the Laplace operator of the
  // preconditioners LaplaceOperator and CahouetChabard (only relevant for unsteady problems).
  bool consider_immersed_obstacle_in_pressure_block;

  // Diagnostic ordering toggle for variable-viscosity PCD:
  // false (default): KLW ordering M_p(1/nu)^{-1} + M_p^{-1} C_p (-L_p)^{-1},
  // true: reverse ordering M_p(1/nu)^{-1} + (-L_p)^{-1} C_p M_p^{-1}.
  bool pcd_reverse_ordering;

  // description: see declaration
  MultigridData multigrid_data_pressure_block;

  // The Laplace operator is inverted "exactly" in block preconditioner
  // by solving the Laplace problem to a given relative tolerance
  bool iterative_solve_of_pressure_block;

  // solver data for Schur complement
  // (only relevant if iterative_solve_of_pressure_block == true)
  SolverData solver_data_pressure_block;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_PARAMETERS_H_ */
