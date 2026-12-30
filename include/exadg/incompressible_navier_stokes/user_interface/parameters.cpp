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

// deal.II
#include <deal.II/base/exceptions.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
namespace IncNS
{
// standard constructor that initializes parameters
Parameters::Parameters()
  : // MATHEMATICAL MODEL
    problem_type(ProblemType::Undefined),
    equation_type(EquationType::Undefined),
    formulation_viscous_term(FormulationViscousTerm::LaplaceFormulation),
    formulation_convective_term(FormulationConvectiveTerm::DivergenceFormulation),
    use_outflow_bc_convective_term(false),
    right_hand_side(false),
    boussinesq_term(false),
    boussinesq_dynamic_part_only(false),

    // ALE
    ale_formulation(false),
    mesh_movement_type(MeshMovementType::Function),
    neumann_with_variable_normal_vector(false),

    // PHYSICAL QUANTITIES
    start_time(0.),
    end_time(-1.),
    viscosity(-1.),
    density(1.),
    thermal_expansion_coefficient(1.0),
    reference_temperature(0.0),

    // TEMPORAL DISCRETIZATION
    solver_type(SolverType::Undefined),
    temporal_discretization(TemporalDiscretization::Undefined),
    treatment_of_convective_term(TreatmentOfConvectiveTerm::Undefined),
    calculation_of_time_step_size(TimeStepCalculation::Undefined),
    adaptive_time_stepping(false),
    adaptive_time_stepping_limiting_factor(1.2),
    time_step_size_max(std::numeric_limits<double>::max()),
    adaptive_time_stepping_cfl_type(CFLConditionType::VelocityNorm),
    max_velocity(-1.),
    cfl(-1.),
    cfl_exponent_fe_degree_velocity(2.0),
    c_eff(-1.),
    time_step_size(-1.),
    max_number_of_time_steps(std::numeric_limits<unsigned int>::max()),
    n_refine_time(0),
    order_time_integrator(1),
    start_with_low_order(true),

    // pseudo time-stepping
    convergence_criterion_steady_problem(ConvergenceCriterionSteadyProblem::Undefined),
    abs_tol_steady(1.e-20),
    rel_tol_steady(1.e-12),

    // output of solver information
    solver_info_data(SolverInfoData()),

    // restart
    restarted_simulation(false),
    restart_data(RestartData()),

    // SPATIAL DISCRETIZATION

    // grid
    grid(GridData()),
    // mapping
    mapping_degree(1),
    mapping_degree_coarse_grids(1),

    // finite element
    spatial_discretization(SpatialDiscretization::L2),

    // polynomial degrees
    degree_u(2),
    degree_p(DegreePressure::MixedOrder),

    // adaptive mesh refinement
    enable_adaptivity(false),
    amr_data(AdaptiveMeshRefinementData()),

    // convective term
    upwind_factor(1.0),
    exact_linearization_upwind(false),
    type_dirichlet_bc_convective(TypeDirichletBCs::Mirror),

    // viscous term
    IP_formulation_viscous(InteriorPenaltyFormulation::Undefined),
    penalty_term_div_formulation(PenaltyTermDivergenceFormulation::Symmetrized),
    IP_factor_viscous(1.),

    // gradient term
    gradp_integrated_by_parts(true),
    gradp_formulation(FormulationPressureGradientTerm::Weak),
    gradp_use_boundary_data(true),

    // divergence term
    divu_integrated_by_parts(true),
    divu_formulation(FormulationVelocityDivergenceTerm::Weak),
    divu_use_boundary_data(true),

    // special case: pure DBC's
    adjust_pressure_level(AdjustPressureLevel::ApplyZeroMeanValue),

    // div-div and continuity penalty terms
    use_divergence_penalty(true),
    divergence_penalty_factor(1.),
    use_continuity_penalty(true),
    continuity_penalty_factor(1.),
    apply_penalty_terms_in_postprocessing_step(false),
    incremental_penalty_step(true),
    continuity_penalty_components(ContinuityPenaltyComponents::Normal),
    continuity_penalty_use_boundary_data(false),
    type_penalty_parameter(TypePenaltyParameter::ConvectiveTerm),
    include_penalty_terms_in_velocity_preconditioner(false),
    grad_div_coefficient(0.0),
    grad_div_penalty_factor(1.0),
    grad_div_formulation(GradDivFormulation::Penalty),
    grad_div_weighting(GradDivWeighting::Constant),
    grad_div_transfer_correction(GradDivTransferCorrection::None),
    grad_div_transfer_correction_iterations(2),

    // VARIABLE VISCOSITY MODELS
    treatment_of_variable_viscosity(TreatmentOfVariableViscosity::Undefined),
    prescribed_viscosity(false),

    // NUMERICAL PARAMETERS
    implement_block_diagonal_preconditioner_matrix_free(false),
    use_cell_based_face_loops(false),
    solver_data_block_diagonal(SolverData(1000, 1.e-12, 1.e-2, LinearSolver::Undefined, 1000)),
    quad_rule_linearization(QuadratureRuleLinearization::Overintegration32k),
    device(Device::CPU),
    preconditioner_device_pressure_poisson(Device::GPU),
    preconditioner_device_projection(Device::GPU),
    preconditioner_device_momentum(Device::GPU),

    // PROJECTION METHODS

    // pressure Poisson equation
    IP_factor_pressure(1.),
    solver_data_pressure_poisson(SolverData(1e4, 1.e-12, 1.e-6, LinearSolver::CG, 100)),
    initial_guess_type_pressure_poisson(InitialGuessType::Extrapolation),
    n_vectors_projection_pressure_poisson(0),
    eps_projection_pressure_poisson(1.e-6),
    store_products_projection_pressure_poisson(false),
    preconditioner_pressure_poisson(PreconditionerPressurePoisson::Multigrid),
    multigrid_data_pressure_poisson(MultigridData()),
    update_preconditioner_pressure_poisson(false),
    update_preconditioner_pressure_poisson_every_time_steps(1),
    pressure_dirichlet_bc_with_viscous_stress(false),

    // projection step
    solver_data_projection(SolverData(1000, 1.e-12, 1.e-6, LinearSolver::CG, 100)),
    preconditioner_projection(PreconditionerProjection::InverseMassMatrix),
    multigrid_data_projection(MultigridData()),
    update_preconditioner_projection(false),
    update_preconditioner_projection_every_time_steps(1),
    preconditioner_block_diagonal_projection(Elementwise::Preconditioner::InverseMassMatrix),
    solver_data_block_diagonal_projection(
      SolverData(1000, 1.e-12, 1.e-2, LinearSolver::Undefined, 1000)),

    // momentum step
    newton_solver_data_momentum(Newton::SolverData(1e2, 1.e-12, 1.e-6)),
    solver_data_momentum(SolverData(1e4, 1.e-12, 1.e-6, LinearSolver::GMRES, 100)),
    initial_guess_type_momentum(InitialGuessType::Extrapolation),
    n_vectors_projection_momentum(0),
    eps_projection_momentum(1.e-6),
    store_products_projection_momentum(false),
    preconditioner_momentum(MomentumPreconditioner::InverseMassMatrix),
    update_preconditioner_momentum(false),
    update_preconditioner_momentum_every_newton_iter(1),
    update_preconditioner_momentum_every_time_steps(1),
    multigrid_data_momentum(MultigridData()),
    multigrid_operator_type_momentum(MultigridOperatorType::Undefined),

    // HIGH-ORDER DUAL SPLITTING SCHEME

    // formulations
    order_extrapolation_pressure_nbc((order_time_integrator <= 2) ? order_time_integrator : 2),
    extrapolate_flow_rate_change_of_viscous_step(true),
    divergence_error_correction(DivergenceErrorCorrection::Automatic),
    formulation_convective_term_bc(FormulationConvectiveTerm::ConvectiveFormulation),

    // CONSISTENT SPLITTING SCHEME
    order_extrapolation_pressure_rhs((order_time_integrator <= 2) ? order_time_integrator :
                                                                    order_time_integrator - 1),
    apply_leray_projection(true),

    // PRESSURE-CORRECTION SCHEME

    // formulations
    order_pressure_extrapolation(1),
    rotational_formulation(false),


    // COUPLED NAVIER-STOKES SOLVER

    // scaling of continuity equation
    use_scaling_continuity(false),
    scaling_factor_continuity(1.0),

    // nonlinear solver (Newton solver)
    newton_solver_data_coupled(Newton::SolverData(1e2, 1.e-12, 1.e-6)),
    relaxation_factor_fixed_point(1.0),
    n_continuation_steps(1),

    // linear solver
    solver_data_coupled(SolverData(1e4, 1.e-12, 1.e-6, LinearSolver::GMRES, 100)),
    initial_guess_type_coupled(InitialGuessType::Extrapolation),

    // preconditioning linear solver
    preconditioner_coupled(PreconditionerCoupled::BlockTriangular),
    update_preconditioner_coupled(false),
    update_preconditioner_coupled_every_newton_iter(1),
    update_preconditioner_coupled_krylov_growth_factor(0.0),
    update_preconditioner_coupled_every_time_steps(1),

    // preconditioner velocity/momentum block
    preconditioner_velocity_block(MomentumPreconditioner::InverseMassMatrix),
    multigrid_operator_type_velocity_block(MultigridOperatorType::Undefined),
    multigrid_data_velocity_block(MultigridData()),
    iterative_solve_of_velocity_block(false),
    solver_data_velocity_block(SolverData(1e4, 1.e-12, 1.e-6, LinearSolver::FGMRES, 100)),

    // preconditioner pressure/Schur-complement block
    preconditioner_pressure_block(SchurComplementPreconditioner::PressureConvectionDiffusion),
    consider_immersed_obstacle_in_pressure_block(true),
    pcd_reverse_ordering(false),
    multigrid_data_pressure_block(MultigridData()),
    iterative_solve_of_pressure_block(false),
    solver_data_pressure_block(SolverData(1e4, 1.e-12, 1.e-6, LinearSolver::CG, 100))
{
  // a preconditioner does not need the tight tolerance of the inverse mass
  // operator
  inverse_mass_preconditioner.solver_data.rel_tol = 1e-6;
}

void
Parameters::check(dealii::ConditionalOStream const & pcout) const
{
  // MATHEMATICAL MODEL
  AssertThrow(problem_type != ProblemType::Undefined,
              dealii::ExcMessage("parameter must be defined"));
  AssertThrow(equation_type != EquationType::Undefined,
              dealii::ExcMessage("parameter must be defined"));

  if(equation_type == EquationType::Euler)
  {
    AssertThrow(std::abs(viscosity) < 1.e-15,
                dealii::ExcMessage(
                  "Make sure that the viscosity is zero when solving the Euler equations."));
  }

  AssertThrow(formulation_viscous_term != FormulationViscousTerm::Undefined,
              dealii::ExcMessage("parameter must be defined"));
  AssertThrow(formulation_convective_term != FormulationConvectiveTerm::Undefined,
              dealii::ExcMessage("parameter must be defined"));

  // ALE
  if(ale_formulation)
  {
    AssertThrow(spatial_discretization == SpatialDiscretization::L2,
                dealii::ExcMessage(
                  "ALE is currently only implemented for L2 conforming function spaces."));

    AssertThrow(
      formulation_convective_term == FormulationConvectiveTerm::ConvectiveFormulation,
      dealii::ExcMessage(
        "Convective formulation of convective operator has to be used for ALE formulation."));

    AssertThrow(
      problem_type == ProblemType::Unsteady and solver_type == SolverType::Unsteady,
      dealii::ExcMessage(
        "Both problem type and solver type have to be Unsteady when using ALE formulation."));

    AssertThrow(
      convective_problem() == true,
      dealii::ExcMessage(
        "ALE formulation only implemented for equations that include the convective operator, "
        "e.g., ALE is currently not available for the Stokes equations."));

    AssertThrow(
      treatment_of_convective_term != TreatmentOfConvectiveTerm::LinearlyImplicit,
      dealii::ExcMessage(
        "ALE formulation is currently not implemented for a linearly implicit convective term."));

    // The matrix-free cell-wise inverse mass operator on non-hypercube elements requires affine
    // cells, which do not remain affine on a moving mesh.
    if(grid.element_type != ElementType::Hypercube)
    {
      AssertThrow(
        inverse_mass_operator.implementation_type != InverseMassType::MatrixfreeOperator,
        dealii::ExcMessage(
          "InverseMassType::MatrixfreeOperator requires affine non-hypercube elements and "
          "can not be used for inverse_mass_operator with ALE formulation. Use "
          "InverseMassType::BlockMatrices or InverseMassType::ElementwiseKrylovSolver."));

      bool const coupled = temporal_discretization == TemporalDiscretization::BDFCoupledSolution;
      bool const inverse_mass_preconditioner_used =
        preconditioner_projection == PreconditionerProjection::InverseMassMatrix or
        (not coupled and preconditioner_momentum == MomentumPreconditioner::InverseMassMatrix) or
        (coupled and preconditioner_velocity_block == MomentumPreconditioner::InverseMassMatrix) or
        (coupled and
         (preconditioner_pressure_block == SchurComplementPreconditioner::InverseMassMatrix or
          preconditioner_pressure_block == SchurComplementPreconditioner::CahouetChabard or
          preconditioner_pressure_block ==
            SchurComplementPreconditioner::PressureConvectionDiffusion));
      if(inverse_mass_preconditioner_used)
      {
        AssertThrow(
          inverse_mass_preconditioner.implementation_type != InverseMassType::MatrixfreeOperator,
          dealii::ExcMessage(
            "InverseMassType::MatrixfreeOperator requires affine non-hypercube elements and can not "
            "be used for inverse_mass_preconditioner with ALE formulation. Use "
            "InverseMassType::BlockMatrices or InverseMassType::ElementwiseKrylovSolver."));
      }
    }
  }

  // PHYSICAL QUANTITIES
  AssertThrow(end_time > start_time, dealii::ExcMessage("parameter end_time must be defined"));
  AssertThrow(viscosity >= 0.0, dealii::ExcMessage("parameter must be defined"));

  // TEMPORAL DISCRETIZATION

  if(problem_type == ProblemType::Steady)
  {
    AssertThrow(solver_type != SolverType::Undefined,
                dealii::ExcMessage(
                  "The parameter solver_type must be defined for ProblemType::Steady."));
  }

  if(problem_type == ProblemType::Unsteady)
  {
    AssertThrow(solver_type == SolverType::Unsteady,
                dealii::ExcMessage(
                  "An unsteady solver has to be used to solve unsteady problems."));
  }

  if(solver_type == SolverType::Steady)
  {
    if(convective_problem())
    {
      AssertThrow(treatment_of_convective_term == TreatmentOfConvectiveTerm::Implicit or
                    treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit,
                  dealii::ExcMessage(
                    "Convective term has to be formulated implicitly (Newton) or linearly "
                    "implicitly (fixed-point iteration) when using a steady solver."));
    }

    AssertThrow(relaxation_factor_fixed_point > 0.0 and relaxation_factor_fixed_point <= 1.0,
                dealii::ExcMessage("The relaxation factor has to be in (0, 1]."));

    AssertThrow(n_continuation_steps >= 1,
                dealii::ExcMessage("At least one continuation step is required."));
    if(n_continuation_steps > 1)
    {
      AssertThrow(end_time > start_time,
                  dealii::ExcMessage("Continuation requires end_time > start_time."));
    }
  }

  // In case of a steady solver, the parameter temporal_discretization does not have to be
  // specified, since we always choose a coupled/monolithic solution approach).
  if(solver_type == SolverType::Unsteady)
  {
    AssertThrow(temporal_discretization != TemporalDiscretization::Undefined,
                dealii::ExcMessage("parameter must be defined"));
  }

  if(convective_problem())
  {
    AssertThrow(treatment_of_convective_term != TreatmentOfConvectiveTerm::Undefined,
                dealii::ExcMessage("parameter must be defined"));
  }

  AssertThrow(calculation_of_time_step_size != TimeStepCalculation::Undefined,
              dealii::ExcMessage("parameter must be defined"));

  if(calculation_of_time_step_size == TimeStepCalculation::CFL)
  {
    AssertThrow(cfl > 0., dealii::ExcMessage("parameter must be defined"));
    AssertThrow(max_velocity > 0., dealii::ExcMessage("parameter must be defined"));
  }

  if(calculation_of_time_step_size == TimeStepCalculation::UserSpecified)
    AssertThrow(time_step_size > 0., dealii::ExcMessage("parameter must be defined"));

  if(calculation_of_time_step_size == TimeStepCalculation::MaxEfficiency)
    AssertThrow(c_eff > 0., dealii::ExcMessage("parameter must be defined"));

  if(adaptive_time_stepping)
  {
    AssertThrow(calculation_of_time_step_size == TimeStepCalculation::CFL,
                dealii::ExcMessage(
                  "Adaptive time stepping is only implemented for TimeStepCalculation::CFL."));
  }

  // SPATIAL DISCRETIZATION

  grid.check();

  if(enable_adaptivity)
  {
    check_adaptivity(amr_data, grid);
    AssertThrow(
      not(problem_type == ProblemType::Steady and solver_type == SolverType::Unsteady),
      dealii::ExcMessage(
        "Adaptive mesh refinement for steady problems requires SolverType::Steady rather than "
        "pseudo-time stepping (SolverType::Unsteady)."));
    // the CFL condition of the initial mesh does not hold after refinement
    if(solver_type == SolverType::Unsteady and
       treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
      AssertThrow(adaptive_time_stepping or
                    calculation_of_time_step_size == TimeStepCalculation::UserSpecified,
                  dealii::ExcMessage(
                    "A time step size computed from the CFL condition on the initial mesh is "
                    "unstable after refinement. Use adaptive_time_stepping with adaptive mesh "
                    "refinement and an explicit convective term."));
  }

  // For the coupled solution approach, degree_p = 0 is allowed in principle.
  // For projection-type methods, degree_p > 0 has to be fulfilled (the SIPG discretization
  // of the pressure Poisson equation would be inconsistent for degree_p = 0).
  if(temporal_discretization != TemporalDiscretization::BDFCoupledSolution)
  {
    AssertThrow(
      get_degree_p(degree_u) > 0,
      dealii::ExcMessage(
        "Polynomial degree of pressure has to be larger than zero for projection-type methods."));
  }

  AssertThrow(IP_formulation_viscous != InteriorPenaltyFormulation::Undefined,
              dealii::ExcMessage("parameter must be defined"));

  if(formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation)
  {
    AssertThrow(penalty_term_div_formulation != PenaltyTermDivergenceFormulation::Undefined,
                dealii::ExcMessage("parameter must be defined"));
  }

  if(equation_type == EquationType::NavierStokes)
  {
    AssertThrow(upwind_factor >= 0.0, dealii::ExcMessage("Upwind factor must not be negative."));
  }

  if(use_continuity_penalty == true)
  {
    AssertThrow(continuity_penalty_components != ContinuityPenaltyComponents::Undefined,
                dealii::ExcMessage("Parameter must be defined"));
  }

  if(use_divergence_penalty == true or use_continuity_penalty == true)
  {
    AssertThrow(type_penalty_parameter != TypePenaltyParameter::Undefined,
                dealii::ExcMessage("Parameter must be defined"));
  }

  AssertThrow(grad_div_coefficient >= 0.0,
              dealii::ExcMessage("The grad-div coefficient must not be negative."));
  if(grad_div_coefficient > 0.0)
  {
    AssertThrow(temporal_discretization == TemporalDiscretization::BDFCoupledSolution,
                dealii::ExcMessage("The grad-div term is only implemented for the coupled "
                                   "solver (TemporalDiscretization::BDFCoupledSolution)."));
    AssertThrow(grad_div_penalty_factor > 0.0,
                dealii::ExcMessage("The grad-div penalty factor must be positive."));
    AssertThrow(not(grad_div_formulation != GradDivFormulation::Penalty and ale_formulation),
                dealii::ExcMessage("GradDivFormulation::Augmentation, "
                                   "AugmentationPenaltyPreconditioner, and "
                                   "AugmentationExactPreconditioner are not implemented "
                                   "for the ALE formulation."));
    AssertThrow(grad_div_formulation != GradDivFormulation::AugmentationPenaltyPreconditioner or
                  preconditioner_velocity_block == MomentumPreconditioner::Multigrid,
                dealii::ExcMessage("GradDivFormulation::AugmentationPenaltyPreconditioner "
                                   "requires MomentumPreconditioner::Multigrid."));
    AssertThrow(grad_div_weighting == GradDivWeighting::Constant or
                  grad_div_formulation != GradDivFormulation::Penalty or
                  spatial_discretization == SpatialDiscretization::HDIV,
                dealii::ExcMessage("GradDivWeighting::Viscosity is only implemented for "
                                   "augmented-Lagrangian grad-div formulations, and for "
                                   "GradDivFormulation::Penalty with HDIV."));
    if(grad_div_formulation == GradDivFormulation::AugmentationExactPreconditioner)
    {
      AssertThrow(preconditioner_velocity_block == MomentumPreconditioner::Multigrid,
                  dealii::ExcMessage("GradDivFormulation::AugmentationExactPreconditioner "
                                     "requires MomentumPreconditioner::Multigrid."));
      AssertThrow(multigrid_data_velocity_block.type == MultigridType::pMG or
                    multigrid_data_velocity_block.type == MultigridType::phMG or
                    multigrid_data_velocity_block.type == MultigridType::hMG,
                  dealii::ExcMessage(
                    "GradDivFormulation::AugmentationExactPreconditioner "
                    "requires MultigridType::pMG, phMG, or hMG for the velocity block."));
      PreconditionerSmoother const smoother_prec =
        multigrid_data_velocity_block.smoother_data.preconditioner;
      AssertThrow(smoother_prec == PreconditionerSmoother::None or
                    smoother_prec == PreconditionerSmoother::AdditiveSchwarz or
                    (smoother_prec == PreconditionerSmoother::VertexPatch and
                     (multigrid_data_velocity_block.smoother_data.vertex_patch.solver ==
                        VertexPatchSolver::Direct or
                      multigrid_data_velocity_block.smoother_data.vertex_patch.solver ==
                        VertexPatchSolver::Woodbury)),
                  dealii::ExcMessage(
                    "GradDivFormulation::AugmentationExactPreconditioner requires "
                    "VertexPatchSolver::Direct or Woodbury (or AdditiveSchwarz / None) as "
                    "smoother preconditioner of the velocity block."));
      bool const coarse_is_direct =
        multigrid_data_velocity_block.coarse_problem.solver == MultigridCoarseGridSolver::Direct;
      bool const coarse_is_vp_krylov =
        (multigrid_data_velocity_block.coarse_problem.solver == MultigridCoarseGridSolver::GMRES or
         multigrid_data_velocity_block.coarse_problem.solver == MultigridCoarseGridSolver::CG) and
        multigrid_data_velocity_block.coarse_problem.preconditioner ==
          MultigridCoarseGridPreconditioner::VertexPatch;
      AssertThrow(coarse_is_direct or coarse_is_vp_krylov,
                  dealii::ExcMessage("GradDivFormulation::AugmentationExactPreconditioner "
                                     "requires MultigridCoarseGridSolver::Direct or "
                                     "GMRES/CG with VertexPatch coarse preconditioner."));
    }
  }

  if(solver_type == SolverType::Steady)
  {
    if(use_divergence_penalty == true or use_continuity_penalty == true)
    {
      AssertThrow(apply_penalty_terms_in_postprocessing_step == false,
                  dealii::ExcMessage(
                    "Use apply_penalty_terms_in_postprocessing_step = false, "
                    "otherwise the penalty terms will be ignored by the steady solver."));
    }
  }

  if(device == Device::CPU)
  {
    auto const uses_iterative_refinement = [](SolverData const & solver_data) {
      return solver_data.mixed_precision == MixedPrecision::IterativeRefinement;
    };

    AssertThrow(not(uses_iterative_refinement(solver_data_projection)) or
                  (use_continuity_penalty and spatial_discretization == SpatialDiscretization::L2),
                dealii::ExcMessage("MixedPrecision::IterativeRefinement is only implemented for "
                                   "the global solver of the projection step, i.e., for "
                                   "SpatialDiscretization::L2 with the continuity penalty term."));

    AssertThrow(is_coupled_solver() or not(uses_iterative_refinement(solver_data_momentum)) or
                  spatial_discretization == SpatialDiscretization::L2,
                dealii::ExcMessage("MixedPrecision::IterativeRefinement is only implemented for "
                                   "the momentum equation with SpatialDiscretization::L2."));
  }

  if(spatial_discretization == SpatialDiscretization::HDIV)
  {
    AssertThrow(use_continuity_penalty == false,
                dealii::ExcMessage("The use of the continuity penalty term does not make "
                                   "sense in the case of HDIV since it evaluates to zero. "
                                   "It should therefore be deactivated."));

    if(use_divergence_penalty)
    {
      AssertThrow(preconditioner_projection == PreconditionerProjection::InverseMassMatrix or
                    preconditioner_projection == PreconditionerProjection::PointJacobi or
                    preconditioner_projection == PreconditionerProjection::Multigrid,
                  dealii::ExcMessage("Using HDIV and divergence penalty, "
                                     "preconditioner options are limited."));
    }

    if(temporal_discretization == TemporalDiscretization::BDFCoupledSolution)
    {
      AssertThrow(not use_divergence_penalty,
                  dealii::ExcMessage("Using the divergence penalty term in the "
                                     "coupled solution scheme does not make sense."));

      AssertThrow(preconditioner_velocity_block == MomentumPreconditioner::None or
                    preconditioner_velocity_block == MomentumPreconditioner::PointJacobi or
                    preconditioner_velocity_block == MomentumPreconditioner::Multigrid,
                  dealii::ExcMessage("Use None, PointJacobi, or Multigrid as preconditioner "
                                     "for the momentum block in the case of HDIV."));
    }
  }

  if(viscous_problem() and viscosity_is_variable())
  {
    AssertThrow(quad_rule_linearization == QuadratureRuleLinearization::Standard,
                dealii::ExcMessage(
                  "Only the standard integration rule is supported for variable viscosity. "
                  "Variable viscosity with multiple integration rules is not yet implemented."));
  }

  // PROJECTION METHODS
  if(preconditioner_momentum == MomentumPreconditioner::Multigrid)
  {
    AssertThrow(multigrid_operator_type_momentum != MultigridOperatorType::Undefined,
                dealii::ExcMessage("Parameter must be defined"));

    if(treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
    {
      AssertThrow(multigrid_operator_type_momentum !=
                    MultigridOperatorType::ReactionConvectionDiffusion,
                  dealii::ExcMessage("Invalid parameter. Convective term is treated explicitly."));
    }
  }

  // the projection initial guess is implemented for linear momentum equations only
  if(initial_guess_type_momentum == InitialGuessType::Projection)
  {
    AssertThrow(not nonlinear_problem_has_to_be_solved(),
                dealii::ExcMessage("`InitialGuessType::Projection` is not implemented for a "
                                   "nonlinear momentum equation."));

    // A(c) = A_0 + c A_1 with constant A_0 and A_1, see `ProductsProjection`
    if(store_products_projection_momentum)
    {
      AssertThrow(not ale_formulation,
                  dealii::ExcMessage("Stored products for `InitialGuessType::Projection` "
                                     "require a constant operator, i.e., no ALE formulation."));
      AssertThrow(not(viscous_problem() and viscosity_is_variable()),
                  dealii::ExcMessage("Stored products for `InitialGuessType::Projection` "
                                     "require a constant viscosity, i.e., a Newtonian fluid."));
      AssertThrow(not non_explicit_convective_problem(),
                  dealii::ExcMessage("Stored products for `InitialGuessType::Projection` "
                                     "require an explicit convective term."));
    }
  }

  // the Laplace operator is constant unless the mesh moves
  if(initial_guess_type_pressure_poisson == InitialGuessType::Projection and
     store_products_projection_pressure_poisson)
  {
    AssertThrow(not ale_formulation,
                dealii::ExcMessage("Stored products for `InitialGuessType::Projection` "
                                   "require a constant operator, i.e., no ALE formulation."));
  }

  // HIGH-ORDER DUAL SPLITTING SCHEME
  if(temporal_discretization == TemporalDiscretization::BDFDualSplitting)
  {
    if(spatial_discretization == SpatialDiscretization::HDIV)
    {
      pcout
        << "WARNING:" << std::endl
        << "Using the dual splitting scheme with HDIV does not produce an exactly divergence-free"
        << std::endl
        << "solution. Use the coupled scheme instead if this is desired." << std::endl;

      AssertThrow(preconditioner_momentum == MomentumPreconditioner::None or
                    preconditioner_momentum == MomentumPreconditioner::PointJacobi or
                    preconditioner_momentum == MomentumPreconditioner::Multigrid,
                  dealii::ExcMessage("Use None, PointJacobi, or Multigrid as preconditioner "
                                     "for the momentum step in the case of HDIV."));
    }

    AssertThrow(order_extrapolation_pressure_nbc <= order_time_integrator,
                dealii::ExcMessage("Invalid parameter order_extrapolation_pressure_nbc!"));

    if(order_extrapolation_pressure_nbc > 2)
    {
      pcout
        << "WARNING:" << std::endl
        << "Order of extrapolation of viscous and convective terms in pressure Neumann boundary"
        << std::endl
        << "condition is larger than 2 which leads to a scheme that is only conditionally stable."
        << std::endl;
    }

    AssertThrow(formulation_convective_term_bc ==
                    FormulationConvectiveTerm::DivergenceFormulation or
                  formulation_convective_term_bc ==
                    FormulationConvectiveTerm::ConvectiveFormulation,
                dealii::ExcMessage("Not implemented."));
  }

  // DIVERGENCE CORRECTION
  divergence_correction_iterations.check();
  if(use_divergence_correction())
  {
    AssertThrow(degree_p != DegreePressure::EqualOrder,
                dealii::ExcMessage("The divergence error stabilizes the pressure for equal-order "
                                   "polynomials. Set divergence_error_correction = Off."));
  }
  else
  {
    AssertThrow(not divergence_correction_iterations.is_active(),
                dealii::ExcMessage("The iterations need the correction of the divergence error."));
  }

  // CONSISTENT SPLITTING SCHEME
  if(temporal_discretization == TemporalDiscretization::BDFConsistentSplitting)
  {
    AssertThrow(order_extrapolation_pressure_rhs <= order_time_integrator,
                dealii::ExcMessage("Invalid parameter order_extrapolation_pressure_rhs!"));

    AssertThrow(order_extrapolation_pressure_nbc <= order_time_integrator,
                dealii::ExcMessage("Invalid parameter order_extrapolation_pressure_nbc!"));

    AssertThrow(initial_guess_type_pressure_poisson == InitialGuessType::Extrapolation and
                  initial_guess_type_momentum == InitialGuessType::Extrapolation,
                dealii::ExcMessage("Only `InitialGuessType::Extrapolation` is implemented for "
                                   "`TemporalDiscretization::BDFConsistentSplitting`."));

    AssertThrow(divu_integrated_by_parts, dealii::ExcMessage("Needed for optimal convergence."));
    AssertThrow(divu_formulation == FormulationVelocityDivergenceTerm::Weak,
                dealii::ExcMessage("Strong formulation not supported."));
    AssertThrow(divu_use_boundary_data,
                dealii::ExcMessage("Boundary data needed for the consistent boundary condition."));
  }

  // PRESSURE-CORRECTION SCHEME
  if(temporal_discretization == TemporalDiscretization::BDFPressureCorrection)
  {
    AssertThrow(order_pressure_extrapolation <= order_time_integrator,
                dealii::ExcMessage("Invalid parameter order_pressure_extrapolation!"));
  }

  // COUPLED NAVIER-STOKES SOLVER
  if(temporal_discretization == TemporalDiscretization::BDFCoupledSolution)
  {
    if(use_scaling_continuity == true)
      AssertThrow(scaling_factor_continuity > 0.0, dealii::ExcMessage("Invalid parameter"));

    AssertThrow(initial_guess_type_coupled != InitialGuessType::Projection,
                dealii::ExcMessage(
                  "`InitialGuessType::Projection` is not implemented for the coupled solver."));

    if(preconditioner_velocity_block == MomentumPreconditioner::Multigrid)
    {
      AssertThrow(multigrid_operator_type_velocity_block != MultigridOperatorType::Undefined,
                  dealii::ExcMessage("Parameter must be defined"));

      if(equation_type == EquationType::Stokes)
      {
        AssertThrow(multigrid_operator_type_velocity_block !=
                      MultigridOperatorType::ReactionConvectionDiffusion,
                    dealii::ExcMessage(
                      "Invalid parameter (the specified equation type is Stokes)."));
      }

      if(treatment_of_convective_term == TreatmentOfConvectiveTerm::Explicit)
      {
        AssertThrow(multigrid_operator_type_velocity_block !=
                      MultigridOperatorType::ReactionConvectionDiffusion,
                    dealii::ExcMessage(
                      "Invalid parameter. Convective term is treated explicitly."));
      }
    }
  }

  // NUMERICAL PARAMETERS
  if(implement_block_diagonal_preconditioner_matrix_free)
  {
    AssertThrow(spatial_discretization == SpatialDiscretization::L2,
                dealii::ExcMessage("Not implemented."));
  }

  if(device == Device::GPU)
  {
    unsigned int const max_degree = grid.element_type == ElementType::Hypercube and
                                        spatial_discretization == SpatialDiscretization::L2 ?
                                      max_degree_device :
                                      max_degree_device_general;
    AssertThrow(degree_u <= max_degree and get_degree_p(degree_u) >= 1,
                dealii::ExcMessage("Device = GPU is only implemented up to degree " +
                                   std::to_string(max_degree) + " for this type of elements, " +
                                   "and for a degree of the pressure of at least 1."));
    auto const check_multigrid_device = [&](MultigridData const & data, std::string const & name) {
      data.check_device(true /* is_dg */, grid.create_coarse_triangulations, name);
    };

    bool const coupled = is_coupled_solver();

    AssertThrow(spatial_discretization == SpatialDiscretization::L2 or
                  preconditioner_device_momentum == Device::CPU or
                  (coupled ? preconditioner_velocity_block : preconditioner_momentum) !=
                    MomentumPreconditioner::Multigrid,
                dealii::ExcMessage("Multigrid for the velocity is not implemented on the GPU for "
                                   "SpatialDiscretization::HDIV. Use "
                                   "PreconditionerDeviceMomentum = CPU."));

    if(coupled and preconditioner_device_momentum == Device::GPU and
       preconditioner_velocity_block == MomentumPreconditioner::Multigrid)
    {
      check_multigrid_device(multigrid_data_velocity_block, "PreconditionerDeviceMomentum");
      AssertThrow(not(grad_div_in_velocity_preconditioner()),
                  dealii::ExcMessage("The grad-div penalty term in the preconditioner of the "
                                     "velocity block is not implemented on the GPU. Use "
                                     "GradDivFormulation::AugmentationExactPreconditioner or "
                                     "PreconditionerDeviceMomentum = CPU."));

      SmootherData const & smoother = multigrid_data_velocity_block.smoother_data;
      bool const uses_woodbury = smoother.preconditioner == PreconditionerSmoother::VertexPatch and
                                 smoother.vertex_patch.solver == VertexPatchSolver::Woodbury;
      bool const uses_augmentation = grad_div_augmentation_in_velocity_preconditioner();
      AssertThrow(uses_woodbury == uses_augmentation or
                    (uses_augmentation and smoother.preconditioner == PreconditionerSmoother::None),
                  dealii::ExcMessage(
                    "VertexPatchSolver::Woodbury has to be used on the GPU for "
                    "GradDivFormulation::AugmentationExactPreconditioner, and only "
                    "for this formulation. Use PreconditionerDeviceMomentum = CPU "
                    "for other settings."));
      AssertThrow(not(uses_augmentation) or
                    grad_div_transfer_correction == GradDivTransferCorrection::None,
                  dealii::ExcMessage("GradDivTransferCorrection is not implemented on the GPU. Use "
                                     "PreconditionerDeviceMomentum = CPU."));
    }

    if(coupled and preconditioner_device_pressure_poisson == Device::GPU and
       pressure_block_uses_multigrid())
      check_multigrid_device(multigrid_data_pressure_block, "PreconditionerDevicePressurePoisson");

    if(not(coupled) and preconditioner_device_pressure_poisson == Device::GPU)
    {
      AssertThrow(preconditioner_pressure_poisson != PreconditionerPressurePoisson::BlockJacobi,
                  dealii::ExcMessage("BlockJacobi is not implemented on the GPU. Use "
                                     "PreconditionerDevicePressurePoisson = CPU."));
      if(preconditioner_pressure_poisson == PreconditionerPressurePoisson::Multigrid)
        check_multigrid_device(multigrid_data_pressure_poisson,
                               "PreconditionerDevicePressurePoisson");
    }

    // For H(div) elements, the projection step always runs on the CPU.
    if(preconditioner_device_projection == Device::GPU and
       spatial_discretization == SpatialDiscretization::L2)
      AssertThrow(preconditioner_projection != PreconditionerProjection::BlockJacobi and
                    preconditioner_projection != PreconditionerProjection::Multigrid,
                  dealii::ExcMessage("The preconditioner of the projection step is not implemented "
                                     "on the GPU. Use PreconditionerDeviceProjection = CPU."));

    if(not(coupled) and preconditioner_device_momentum == Device::GPU)
    {
      AssertThrow(preconditioner_momentum != MomentumPreconditioner::BlockJacobi,
                  dealii::ExcMessage("BlockJacobi is not implemented on the GPU. Use "
                                     "PreconditionerDeviceMomentum = CPU."));
      if(preconditioner_momentum == MomentumPreconditioner::Multigrid)
        check_multigrid_device(multigrid_data_momentum, "PreconditionerDeviceMomentum");
    }
  }

  // TURBULENCE
  if(turbulence_model_data.is_active)
  {
    AssertThrow(turbulence_model_data.turbulence_model != TurbulenceEddyViscosityModel::Undefined,
                dealii::ExcMessage("Parameter must be defined."));
    AssertThrow(treatment_of_variable_viscosity != TreatmentOfVariableViscosity::Undefined,
                dealii::ExcMessage("Parameter must be defined."));
  }

  // GENERALIZED NEWTONIAN MODEL
  if(generalized_newtonian_model_data.is_active)
  {
    AssertThrow(generalized_newtonian_model_data.generalized_newtonian_model !=
                  GeneralizedNewtonianViscosityModel::Undefined,
                dealii::ExcMessage("Parameter must be defined."));
    AssertThrow(treatment_of_variable_viscosity != TreatmentOfVariableViscosity::Undefined,
                dealii::ExcMessage("Parameter must be defined."));
  }
}

bool
Parameters::convective_problem() const
{
  return (equation_type == EquationType::NavierStokes or equation_type == EquationType::Euler);
}

bool
Parameters::viscous_problem() const
{
  return (equation_type == EquationType::Stokes or equation_type == EquationType::NavierStokes or
          turbulence_model_data.is_active);
}

bool
Parameters::viscosity_is_variable() const
{
  return (prescribed_viscosity or turbulence_model_data.is_active or
          generalized_newtonian_model_data.is_active);
}

bool
Parameters::non_explicit_convective_problem() const
{
  if(convective_problem())
  {
    if(solver_type == SolverType::Steady or
       (solver_type == SolverType::Unsteady and
        (treatment_of_convective_term != TreatmentOfConvectiveTerm::Explicit)))
    {
      return true;
    }
  }

  return false;
}

bool
Parameters::penalty_terms_in_momentum_equation() const
{
  return (use_divergence_penalty or use_continuity_penalty) and
         not apply_penalty_terms_in_postprocessing_step and
         (is_coupled_solver() or viscous_problem() or non_explicit_convective_problem());
}

bool
Parameters::penalty_terms_in_separate_step() const
{
  return (use_divergence_penalty or use_continuity_penalty) and
         not penalty_terms_in_momentum_equation();
}

bool
Parameters::use_incremental_penalty_step() const
{
  // The viscous step of the dual splitting scheme is skipped if there is no system of equations.
  return incremental_penalty_step and penalty_terms_in_separate_step() and
         (temporal_discretization != TemporalDiscretization::BDFDualSplitting or
          viscous_problem() or non_explicit_convective_problem());
}

bool
Parameters::use_divergence_correction() const
{
  if(divergence_error_correction == DivergenceErrorCorrection::Off)
    return false;

  // the correction is only implemented for these schemes
  if(temporal_discretization != TemporalDiscretization::BDFDualSplitting and
     not(temporal_discretization == TemporalDiscretization::BDFConsistentSplitting and
         apply_leray_projection))
    return false;

  return divergence_error_correction == DivergenceErrorCorrection::On or
         degree_p == DegreePressure::MixedOrder;
}

bool
Parameters::implicit_nonlinear_convective_problem() const
{
  if(convective_problem())
  {
    if((solver_type == SolverType::Steady or solver_type == SolverType::Unsteady) and
       treatment_of_convective_term == TreatmentOfConvectiveTerm::Implicit)
    {
      return true;
    }
  }

  return false;
}

bool
Parameters::nonlinear_viscous_problem() const
{
  bool const velocity_dependent_viscosity =
    turbulence_model_data.is_active or generalized_newtonian_model_data.is_active;
  return (viscous_problem() and velocity_dependent_viscosity and
          treatment_of_variable_viscosity == TreatmentOfVariableViscosity::Implicit);
}

bool
Parameters::nonlinear_problem_has_to_be_solved() const
{
  return (implicit_nonlinear_convective_problem() or nonlinear_viscous_problem());
}

bool
Parameters::grad_div_penalty() const
{
  return grad_div_coefficient > 0.0 and grad_div_formulation == GradDivFormulation::Penalty;
}

bool
Parameters::grad_div_augmentation() const
{
  return grad_div_coefficient > 0.0 and grad_div_formulation != GradDivFormulation::Penalty;
}

bool
Parameters::grad_div_in_velocity_preconditioner() const
{
  return grad_div_coefficient > 0.0 and
         (grad_div_formulation == GradDivFormulation::Penalty or
          grad_div_formulation == GradDivFormulation::AugmentationPenaltyPreconditioner);
}

bool
Parameters::grad_div_augmentation_in_velocity_preconditioner() const
{
  return grad_div_coefficient > 0.0 and
         grad_div_formulation == GradDivFormulation::AugmentationExactPreconditioner;
}

void
Parameters::set_devices(Device const device_in,
                        Device const preconditioner_device_pressure_poisson_in,
                        Device const preconditioner_device_projection_in,
                        Device const preconditioner_device_momentum_in,
                        bool const   coarse_triangulations_needed)
{
  device                                 = device_in;
  preconditioner_device_pressure_poisson = preconditioner_device_pressure_poisson_in;
  preconditioner_device_projection       = preconditioner_device_projection_in;
  preconditioner_device_momentum         = preconditioner_device_momentum_in;

  // Multigrid on the GPU needs global coarsening.
  if(involves_h_multigrid_device() or coarse_triangulations_needed)
    grid.create_coarse_triangulations = true;
}

bool
Parameters::is_coupled_solver() const
{
  return solver_type == SolverType::Steady or
         temporal_discretization == TemporalDiscretization::BDFCoupledSolution;
}

namespace
{
// Multigrid uses single precision anyway, i.e. there is little to gain for the solver.
bool
use_iterative_refinement(MixedPrecision const        mixed_precision,
                         Device const                device,
                         SpatialDiscretization const spatial_discretization,
                         bool const                  uses_multigrid)
{
  if(mixed_precision == MixedPrecision::Automatic)
    return device == Device::GPU or
           (spatial_discretization == SpatialDiscretization::L2 and not(uses_multigrid));

  return mixed_precision == MixedPrecision::IterativeRefinement;
}
} // namespace

bool
Parameters::iterative_refinement_momentum() const
{
  return not(is_coupled_solver()) and
         use_iterative_refinement(solver_data_momentum.mixed_precision,
                                  device,
                                  spatial_discretization,
                                  preconditioner_momentum == MomentumPreconditioner::Multigrid);
}

bool
Parameters::iterative_refinement_projection() const
{
  // The continuity penalty term couples the elements, i.e. there is no elementwise solver.
  bool const is_global_solver = use_continuity_penalty or device == Device::GPU;

  return is_global_solver and
         use_iterative_refinement(solver_data_projection.mixed_precision,
                                  device,
                                  spatial_discretization,
                                  preconditioner_projection == PreconditionerProjection::Multigrid);
}

bool
Parameters::pressure_block_uses_multigrid() const
{
  return preconditioner_pressure_block == SchurComplementPreconditioner::LaplaceOperator or
         preconditioner_pressure_block == SchurComplementPreconditioner::CahouetChabard or
         preconditioner_pressure_block ==
           SchurComplementPreconditioner::PressureConvectionDiffusion;
}

bool
Parameters::involves_h_multigrid_device() const
{
  if(device == Device::CPU or not(involves_h_multigrid()))
    return false;

  bool const coupled = is_coupled_solver();

  bool const multigrid_pressure =
    coupled ? pressure_block_uses_multigrid() :
              preconditioner_pressure_poisson == PreconditionerPressurePoisson::Multigrid;
  bool const multigrid_momentum =
    (coupled ? preconditioner_velocity_block : preconditioner_momentum) ==
    MomentumPreconditioner::Multigrid;

  return (multigrid_pressure and preconditioner_device_pressure_poisson == Device::GPU) or
         (multigrid_momentum and preconditioner_device_momentum == Device::GPU);
}

bool
Parameters::involves_h_multigrid() const
{
  bool involves_h_mg = false;

  // Coupled solver
  if(solver_type == SolverType::Steady or
     (solver_type == SolverType::Unsteady and
      temporal_discretization == TemporalDiscretization::BDFCoupledSolution))
  {
    // block preconditioner: velocity block
    if(involves_h_multigrid_velocity_block())
    {
      involves_h_mg = true;
    }

    // only those Schur complement preconditioners that involve multigrid
    if(involves_h_multigrid_pressure_block())
    {
      involves_h_mg = true;
    }

    // if an additional penalty step has to be solved
    if(penalty_terms_in_separate_step())
    {
      if(involves_h_multigrid_penalty_step())
      {
        involves_h_mg = true;
      }
    }
  }
  else if(temporal_discretization == TemporalDiscretization::BDFDualSplitting or
          temporal_discretization == TemporalDiscretization::BDFConsistentSplitting or
          temporal_discretization == TemporalDiscretization::BDFPressureCorrection)
  {
    // pressure step is the same for both time discretization schemes
    if(involves_h_multigrid_pressure_step())
    {
      involves_h_mg = true;
    }

    // penalty step is the same for both discretization schemes
    if(penalty_terms_in_separate_step())
    {
      if(involves_h_multigrid_penalty_step())
      {
        involves_h_mg = true;
      }
    }

    // momentum step
    if(viscous_problem() or non_explicit_convective_problem())
    {
      if(involves_h_multigrid_momentum_step())
      {
        involves_h_mg = true;
      }
    }
  }
  else if(temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
  {
    // no system of equations is solved
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("not implemented."));
  }

  return involves_h_mg;
}


unsigned int
Parameters::get_degree_p(unsigned int const degree_u) const
{
  unsigned int k = 1;

  if(degree_p == DegreePressure::MixedOrder)
  {
    AssertThrow(degree_u > 0,
                dealii::ExcMessage("The polynomial degree of the velocity shape functions"
                                   " has to be larger than zero for a mixed-order formulation."));

    k = degree_u - 1;
  }
  else if(degree_p == DegreePressure::EqualOrder)
  {
    k = degree_u;
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented."));
  }

  return k;
}

void
Parameters::print(dealii::ConditionalOStream const & pcout, std::string const & name) const
{
  pcout << std::endl << name << std::endl;

  // MATHEMATICAL MODEL
  print_parameters_mathematical_model(pcout);

  // PHYSICAL QUANTITIES
  print_parameters_physical_quantities(pcout);

  // TEMPORAL DISCRETIZATION
  if(solver_type == SolverType::Unsteady)
    print_parameters_temporal_discretization(pcout);

  // SPATIAL DISCRETIZATION
  print_parameters_spatial_discretization(pcout);

  // TURBULENCE
  turbulence_model_data.print(pcout);

  // GENERALIZED NEWTONIAN MODELS
  generalized_newtonian_model_data.print(pcout);

  // NUMERICAL PARAMTERS
  print_parameters_numerical_parameters(pcout);

  // HIGH-ORDER DUAL SPLITTING SCHEME
  if(temporal_discretization == TemporalDiscretization::BDFDualSplitting)
    print_parameters_dual_splitting(pcout);

  // CONSISTENT SPLITTING SCHEME
  if(temporal_discretization == TemporalDiscretization::BDFConsistentSplitting)
    print_parameters_consistent_splitting(pcout);

  // PRESSURE-CORRECTION  SCHEME
  if(temporal_discretization == TemporalDiscretization::BDFPressureCorrection)
    print_parameters_pressure_correction(pcout);

  // COUPLED NAVIER-STOKES SOLVER
  if(solver_type == SolverType::Steady or
     (solver_type == SolverType::Unsteady and
      temporal_discretization == TemporalDiscretization::BDFCoupledSolution))
  {
    print_parameters_coupled_solver(pcout);
  }
}

void
Parameters::print_parameters_mathematical_model(dealii::ConditionalOStream const & pcout) const
{
  // nothing to print if we bypass the PDE solver by
  // TemporalDiscretization::InterpolateAnalyticalSolution
  if(solver_type == SolverType::Unsteady and
     temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
    return;

  pcout << std::endl << "Mathematical model:" << std::endl;

  print_parameter(pcout, "Problem type", problem_type);
  print_parameter(pcout, "Equation type", equation_type);

  if(this->viscous_problem())
  {
    print_parameter(pcout, "Formulation of viscous term", formulation_viscous_term);
  }

  if(this->convective_problem())
  {
    print_parameter(pcout, "Formulation of convective term", formulation_convective_term);
    print_parameter(pcout, "Outflow BC for convective term", use_outflow_bc_convective_term);
  }

  print_parameter(pcout, "Right-hand side", right_hand_side);
  print_parameter(pcout, "Boussinesq term", boussinesq_term);
  print_parameter(pcout, "Boussinesq - dynamic part only", boussinesq_dynamic_part_only);

  print_parameter(pcout, "Use ALE formulation", ale_formulation);
  if(ale_formulation)
  {
    print_parameter(pcout, "Mesh movement type", mesh_movement_type);
    print_parameter(pcout, "NBC with variable normal vector", neumann_with_variable_normal_vector);
  }
}


void
Parameters::print_parameters_physical_quantities(dealii::ConditionalOStream const & pcout) const
{
  pcout << std::endl << "Physical quantities:" << std::endl;

  // start and end time
  if(solver_type == SolverType::Unsteady)
  {
    print_parameter(pcout, "Start time", start_time);
    print_parameter(pcout, "End time", end_time);
  }

  // nothing to print if we bypass the PDE solver by
  // TemporalDiscretization::InterpolateAnalyticalSolution
  if(solver_type == SolverType::Unsteady and
     temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
    return;

  // viscosity
  print_parameter(pcout, "Viscosity", viscosity);

  // density
  print_parameter(pcout, "Density", density);

  if(boussinesq_term)
  {
    print_parameter(pcout, "Thermal expansion coefficient", thermal_expansion_coefficient);
    print_parameter(pcout, "Reference temperature", reference_temperature);
  }
}

void
Parameters::print_parameters_temporal_discretization(dealii::ConditionalOStream const & pcout) const
{
  pcout << std::endl << "Temporal discretization:" << std::endl;

  print_parameter(pcout, "Temporal discretization method", temporal_discretization);

  print_parameter(pcout, "Calculation of time step size", calculation_of_time_step_size);

  print_parameter(pcout, "Adaptive time stepping", adaptive_time_stepping);

  if(adaptive_time_stepping)
  {
    print_parameter(pcout,
                    "Adaptive time stepping limiting factor",
                    adaptive_time_stepping_limiting_factor);

    print_parameter(pcout, "Maximum allowable time step size", time_step_size_max);

    print_parameter(pcout, "Type of CFL condition", adaptive_time_stepping_cfl_type);
  }


  // here we do not print quantities such as max_velocity, cfl, time_step_size
  // because this is done by the time integration scheme (or the functions that
  // calculate the time step size)

  print_parameter(pcout, "Maximum number of time steps", max_number_of_time_steps);
  print_parameter(pcout, "Temporal refinements", n_refine_time);

  // nothing to print if we bypass the PDE solver by
  // TemporalDiscretization::InterpolateAnalyticalSolution
  if(solver_type == SolverType::Unsteady and
     temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
    return;

  print_parameter(pcout, "Order of time integration scheme", order_time_integrator);
  print_parameter(pcout, "Start with low order method", start_with_low_order);

  print_parameter(pcout, "Treatment of convective term", treatment_of_convective_term);

  if(this->viscosity_is_variable())
    print_parameter(pcout, "Treatment of nonlinear viscosity", treatment_of_variable_viscosity);

  if(problem_type == ProblemType::Steady)
  {
    print_parameter(pcout,
                    "Convergence criterion steady problems",
                    convergence_criterion_steady_problem);

    print_parameter(pcout, "Absolute tolerance", abs_tol_steady);
    print_parameter(pcout, "Relative tolerance", rel_tol_steady);
  }

  // output of solver information
  solver_info_data.print(pcout);

  // restart
  print_parameter(pcout, "Restarted simulation", restarted_simulation);
  restart_data.print(pcout);
}

void
Parameters::print_parameters_spatial_discretization(dealii::ConditionalOStream const & pcout) const
{
  pcout << std::endl << "Spatial discretization:" << std::endl;

  grid.print(pcout);

  print_parameter(pcout, "Mapping degree", mapping_degree);

  if(involves_h_multigrid())
    print_parameter(pcout, "Mapping degree coarse grids", mapping_degree_coarse_grids);

  print_parameter(pcout, "FE space", spatial_discretization);

  if(spatial_discretization == SpatialDiscretization::L2)
  {
    print_parameter(pcout, "Polynomial degree velocity", degree_u);
  }
  else if(spatial_discretization == SpatialDiscretization::HDIV)
  {
    print_parameter(pcout, "Polynomial degree velocity (normal)", degree_u);
    print_parameter(pcout, "Polynomial degree velocity (tangential)", degree_u - 1);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented."));
  }

  print_parameter(pcout, "Polynomial degree pressure", degree_p);

  if(enable_adaptivity)
    amr_data.print(pcout, solver_type == SolverType::Unsteady);

  // nothing to print if we bypass the PDE solver by
  // TemporalDiscretization::InterpolateAnalyticalSolution
  if(solver_type == SolverType::Unsteady and
     temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
    return;

  if(this->convective_problem())
  {
    print_parameter(pcout, "Convective term - Upwind factor", upwind_factor);
    if(exact_linearization_upwind)
      print_parameter(pcout,
                      "Convective term - Exact linearization of upwind term",
                      exact_linearization_upwind);
    print_parameter(pcout,
                    "Convective term - Type of Dirichlet BC's",
                    type_dirichlet_bc_convective);
  }

  if(this->viscous_problem())
  {
    print_parameter(pcout, "Viscous term - IP formulation", IP_formulation_viscous);
    print_parameter(pcout, "Viscous term - IP factor", IP_factor_viscous);

    if(formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation)
    {
      print_parameter(pcout, "Penalty term formulation viscous term", penalty_term_div_formulation);
    }
  }

  // pressure gradient term
  print_parameter(pcout, "Grad(p) - integration by parts", gradp_integrated_by_parts);
  if(gradp_integrated_by_parts)
  {
    print_parameter(pcout, "Grad(p) - formulation", gradp_formulation);
    print_parameter(pcout, "Grad(p) - use boundary data", gradp_use_boundary_data);
  }

  // divergence term
  print_parameter(pcout, "Div(u) . integration by parts", divu_integrated_by_parts);
  if(divu_integrated_by_parts)
  {
    print_parameter(pcout, "Div(u) - formulation", divu_formulation);
    print_parameter(pcout, "Div(u) - use boundary data", divu_use_boundary_data);
  }

  print_parameter(pcout, "Adjust pressure level (if undefined)", adjust_pressure_level);

  print_parameter(pcout, "Use divergence penalty term", use_divergence_penalty);

  if(use_divergence_penalty == true)
  {
    print_parameter(pcout, "Penalty factor divergence", divergence_penalty_factor);
  }

  print_parameter(pcout, "Use continuity penalty term", use_continuity_penalty);

  if(use_divergence_penalty == true or use_continuity_penalty == true)
  {
    print_parameter(pcout,
                    "Apply penalty terms in postprocessing step",
                    penalty_terms_in_separate_step());
    if(penalty_terms_in_separate_step())
      print_parameter(pcout, "Incremental penalty step", use_incremental_penalty_step());
  }

  if(use_continuity_penalty == true)
  {
    print_parameter(pcout, "Use boundary data", continuity_penalty_use_boundary_data);
    print_parameter(pcout, "Penalty factor continuity", continuity_penalty_factor);

    print_parameter(pcout, "Continuity penalty term components", continuity_penalty_components);
  }

  if(use_divergence_penalty == true or use_continuity_penalty == true)
  {
    print_parameter(pcout, "Type of penalty parameter", type_penalty_parameter);
    if(include_penalty_terms_in_velocity_preconditioner)
    {
      print_parameter(pcout,
                      "Include penalty terms in velocity preconditioner",
                      include_penalty_terms_in_velocity_preconditioner);
    }
  }

  if(grad_div_coefficient > 0.0)
  {
    print_parameter(pcout, "Grad-div coefficient", grad_div_coefficient);
    print_parameter(pcout, "Grad-div penalty factor", grad_div_penalty_factor);
    print_parameter(pcout, "Grad-div formulation", grad_div_formulation);
    if(grad_div_weighting != GradDivWeighting::Constant)
      print_parameter(pcout, "Grad-div weighting", grad_div_weighting);
    if(grad_div_transfer_correction != GradDivTransferCorrection::None)
    {
      print_parameter(pcout, "Grad-div transfer correction", grad_div_transfer_correction);
      print_parameter(pcout,
                      "Grad-div transfer correction iterations",
                      grad_div_transfer_correction_iterations);
    }
  }
}

void
Parameters::print_parameters_numerical_parameters(dealii::ConditionalOStream const & pcout) const
{
  // nothing to print if we bypass the PDE solver by
  // TemporalDiscretization::InterpolateAnalyticalSolution
  if(solver_type == SolverType::Unsteady and
     temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
    return;

  pcout << std::endl << "Numerical parameters:" << std::endl;

  print_parameter(pcout,
                  "Block Jacobi matrix-free",
                  implement_block_diagonal_preconditioner_matrix_free);

  print_parameter(pcout, "Use cell-based face loops", use_cell_based_face_loops);

  if(implement_block_diagonal_preconditioner_matrix_free)
  {
    solver_data_block_diagonal.print(pcout);
  }

  print_parameter(pcout, "Quadrature rule linearization", quad_rule_linearization);

  // Print only if active, such that outputs of existing tests do not change.
  if(device == Device::GPU)
  {
    print_parameter(pcout, "Device", device);
    print_parameter(pcout,
                    "Preconditioner device, pressure Poisson equation",
                    preconditioner_device_pressure_poisson);
    print_parameter(pcout,
                    "Preconditioner device, projection step",
                    preconditioner_device_projection);
    print_parameter(pcout,
                    "Preconditioner device, momentum equation",
                    preconditioner_device_momentum);
  }
}

void
Parameters::print_parameters_pressure_poisson(dealii::ConditionalOStream const & pcout) const
{
  // pressure Poisson equation
  pcout << std::endl << "  Pressure Poisson equation (PPE):" << std::endl;

  print_parameter(pcout, "interior penalty factor", IP_factor_pressure);

  solver_data_pressure_poisson.print(pcout);
  print_parameter(pcout, "Initial guess type", initial_guess_type_pressure_poisson);
  if(initial_guess_type_pressure_poisson == InitialGuessType::Projection)
  {
    print_parameter(pcout, "Number of vectors projection", n_vectors_projection_pressure_poisson);
    print_parameter(pcout, "Tolerance projection", eps_projection_pressure_poisson);
    print_parameter(pcout, "Store products projection", store_products_projection_pressure_poisson);
  }

  print_parameter(pcout, "Preconditioner", preconditioner_pressure_poisson);

  print_parameter(pcout,
                  "Update preconditioner pressure step",
                  update_preconditioner_pressure_poisson);

  if(update_preconditioner_pressure_poisson)
  {
    print_parameter(pcout,
                    "Update preconditioner every time steps",
                    update_preconditioner_pressure_poisson_every_time_steps);
  }

  if(preconditioner_pressure_poisson == PreconditionerPressurePoisson::Multigrid)
  {
    multigrid_data_pressure_poisson.print(pcout);
  }

  if(pressure_dirichlet_bc_with_viscous_stress)
    print_parameter(pcout,
                    "Pressure Dirichlet BC with viscous stress",
                    pressure_dirichlet_bc_with_viscous_stress);
}

void
Parameters::print_parameters_projection_step(dealii::ConditionalOStream const & pcout) const
{
  if(use_divergence_penalty == true)
  {
    solver_data_projection.print(pcout);

    // a globally coupled problem
    if(use_continuity_penalty == true or spatial_discretization == SpatialDiscretization::HDIV)
    {
      print_parameter(pcout, "Preconditioner projection step", preconditioner_projection);

      print_parameter(pcout,
                      "Update preconditioner projection step",
                      update_preconditioner_projection);

      if(update_preconditioner_projection)
      {
        print_parameter(pcout,
                        "Update preconditioner every time steps",
                        update_preconditioner_projection_every_time_steps);
      }

      if(preconditioner_projection == PreconditionerProjection::BlockJacobi and
         implement_block_diagonal_preconditioner_matrix_free)
      {
        print_parameter(pcout,
                        "Preconditioner block diagonal",
                        preconditioner_block_diagonal_projection);

        solver_data_block_diagonal_projection.print(pcout);
      }

      if(preconditioner_projection == PreconditionerProjection::Multigrid)
      {
        multigrid_data_projection.print(pcout);
      }
    }
  }
}

void
Parameters::print_parameters_dual_splitting(dealii::ConditionalOStream const & pcout) const
{
  // nothing to print if we bypass the PDE solver by
  // TemporalDiscretization::InterpolateAnalyticalSolution
  if(solver_type == SolverType::Unsteady and
     temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
    return;

  pcout << std::endl << "High-order dual splitting scheme:" << std::endl;

  // formulations
  print_parameter(pcout, "Order of extrapolation pressure NBC", order_extrapolation_pressure_nbc);
  if(not extrapolate_flow_rate_change_of_viscous_step)
    print_parameter(pcout,
                    "Extrapolate change of outlet flow rate",
                    extrapolate_flow_rate_change_of_viscous_step);
  print_parameter(pcout, "Correct divergence error", use_divergence_correction());
  divergence_correction_iterations.print(pcout);

  if(this->convective_problem())
  {
    print_parameter(pcout, "Formulation convective term in BC", formulation_convective_term_bc);
  }

  // projection method

  // pressure step
  print_parameters_pressure_poisson(pcout);

  // projection step
  pcout << std::endl << "  Projection step:" << std::endl;
  print_parameters_projection_step(pcout);

  // momentum step
  if(viscous_problem() or non_explicit_convective_problem())
  {
    print_parameters_momentum_step(pcout);
  }
}



void
Parameters::print_parameters_consistent_splitting(dealii::ConditionalOStream const & pcout) const
{
  // nothing to print if we bypass the PDE solver by
  // TemporalDiscretization::InterpolateAnalyticalSolution
  if(solver_type == SolverType::Unsteady and
     temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
    return;

  pcout << std::endl << "Consistent splitting scheme:" << std::endl;

  print_parameter(pcout, "Correct divergence error", use_divergence_correction());
  divergence_correction_iterations.print(pcout);

  // Leray projection
  if(apply_leray_projection)
    pcout << "  Apply Leray projection in the PPE" << std::endl;

  // formulations
  pcout << "  Order of extrapolation ..." << std::endl;
  print_parameter(pcout, " ...convective terms in pressure rhs", order_extrapolation_pressure_rhs);
  print_parameter(pcout, " ... of viscous term in pressure NBC", order_extrapolation_pressure_nbc);


  // projection method

  // pressure step
  print_parameters_pressure_poisson(pcout);

  // projection step
  if(penalty_terms_in_separate_step())
  {
    pcout << std::endl << "  Projection step:" << std::endl;
    print_parameters_projection_step(pcout);
  }

  // momentum step
  if(viscous_problem() or non_explicit_convective_problem())
  {
    print_parameters_momentum_step(pcout);
  }
}

void
Parameters::print_parameters_momentum_step(dealii::ConditionalOStream const & pcout) const
{
  // Momentum step
  pcout << std::endl << "  Momentum step:" << std::endl;

  // Newton solver

  if(nonlinear_problem_has_to_be_solved())
  {
    pcout << "  Newton solver:" << std::endl;

    newton_solver_data_momentum.print(pcout);

    pcout << std::endl;
  }

  // Solver linear(ized) problem
  pcout << "  Linear solver:" << std::endl;

  solver_data_momentum.print(pcout);
  print_parameter(pcout, "Initial guess type", initial_guess_type_momentum);
  if(initial_guess_type_momentum == InitialGuessType::Projection)
  {
    print_parameter(pcout, "Number of vectors projection", n_vectors_projection_momentum);
    print_parameter(pcout, "Tolerance projection", eps_projection_momentum);
    print_parameter(pcout, "Store products projection", store_products_projection_momentum);
  }

  print_parameter(pcout, "Preconditioner", preconditioner_momentum);

  print_parameter(pcout, "Update of preconditioner", update_preconditioner_momentum);

  if(update_preconditioner_momentum == true)
  {
    if(nonlinear_problem_has_to_be_solved())
    {
      print_parameter(pcout,
                      "Update every Newton iterations",
                      update_preconditioner_momentum_every_newton_iter);
    }

    print_parameter(pcout,
                    "Update every time steps",
                    update_preconditioner_momentum_every_time_steps);
  }

  if(preconditioner_momentum == MomentumPreconditioner::Multigrid)
  {
    print_parameter(pcout, "Multigrid operator type", multigrid_operator_type_momentum);

    multigrid_data_momentum.print(pcout);
  }
}

void
Parameters::print_parameters_pressure_correction(dealii::ConditionalOStream const & pcout) const
{
  // nothing to print if we bypass the PDE solver by
  // TemporalDiscretization::InterpolateAnalyticalSolution
  if(solver_type == SolverType::Unsteady and
     temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
    return;

  pcout << std::endl << "Pressure-correction scheme:" << std::endl;

  // formulations of pressure-correction scheme
  pcout << std::endl << "  Formulation of pressure-correction scheme:" << std::endl;
  print_parameter(pcout, "Order of pressure extrapolation", order_pressure_extrapolation);
  print_parameter(pcout, "Rotational formulation", rotational_formulation);

  // projection method

  // momentum step
  print_parameters_momentum_step(pcout);

  // pressure step
  print_parameters_pressure_poisson(pcout);

  // projection step
  pcout << std::endl << "  Projection step:" << std::endl;
  print_parameters_projection_step(pcout);
}


void
Parameters::print_parameters_coupled_solver(dealii::ConditionalOStream const & pcout) const
{
  // nothing to print if we bypass the PDE solver by
  // TemporalDiscretization::InterpolateAnalyticalSolution
  if(solver_type == SolverType::Unsteady and
     temporal_discretization == TemporalDiscretization::InterpolateAnalyticalSolution)
    return;

  pcout << std::endl << "Coupled Navier-Stokes solver:" << std::endl;

  print_parameter(pcout, "Use scaling of continuity equation", use_scaling_continuity);
  if(use_scaling_continuity == true)
    print_parameter(pcout, "Scaling factor continuity equation", scaling_factor_continuity);

  pcout << std::endl;

  // Newton solver

  if(nonlinear_problem_has_to_be_solved())
  {
    pcout << "Newton solver:" << std::endl;

    newton_solver_data_coupled.print(pcout);

    pcout << std::endl;
  }

  // fixed-point solver and continuation of the steady solver
  if(solver_type == SolverType::Steady)
  {
    if(convective_problem() and
       treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
    {
      pcout << "Fixed-point solver:" << std::endl;

      newton_solver_data_coupled.print(pcout);
      print_parameter(pcout, "Relaxation factor", relaxation_factor_fixed_point);

      pcout << std::endl;
    }

    if(n_continuation_steps > 1)
    {
      pcout << "Continuation:" << std::endl;

      print_parameter(pcout, "Number of steps", n_continuation_steps);
      print_parameter(pcout, "Start time", start_time);
      print_parameter(pcout, "End time", end_time);

      pcout << std::endl;
    }
  }

  // Solver linearized problem
  pcout << "Linear solver:" << std::endl;

  solver_data_coupled.print(pcout);
  print_parameter(pcout, "Initial guess type", initial_guess_type_coupled);

  print_parameter(pcout, "Preconditioner", preconditioner_coupled);

  print_parameter(pcout, "Update preconditioner", update_preconditioner_coupled);

  if(update_preconditioner_coupled == true)
  {
    // also used by the fixed-point iteration of the steady solver
    if(nonlinear_problem_has_to_be_solved() or
       (solver_type == SolverType::Steady and convective_problem()))
    {
      print_parameter(pcout,
                      "Update every Newton iterations",
                      update_preconditioner_coupled_every_newton_iter);
      if(update_preconditioner_coupled_krylov_growth_factor > 0.0)
      {
        print_parameter(pcout,
                        "Update Krylov growth factor",
                        update_preconditioner_coupled_krylov_growth_factor);
      }
    }

    print_parameter(pcout,
                    "Update every time steps",
                    update_preconditioner_coupled_every_time_steps);
  }

  pcout << std::endl << "  Velocity/momentum block:" << std::endl;

  print_parameter(pcout, "Preconditioner", preconditioner_velocity_block);

  if(preconditioner_velocity_block == MomentumPreconditioner::Multigrid)
  {
    print_parameter(pcout, "Multigrid operator type", multigrid_operator_type_velocity_block);

    multigrid_data_velocity_block.print(pcout);

    print_parameter(pcout, "Exact inversion of velocity block", iterative_solve_of_velocity_block);

    if(iterative_solve_of_velocity_block == true)
    {
      solver_data_velocity_block.print(pcout);
    }
  }

  pcout << std::endl << "  Pressure/Schur-complement block:" << std::endl;

  print_parameter(pcout, "Preconditioner", preconditioner_pressure_block);

  if(preconditioner_pressure_block == SchurComplementPreconditioner::BFBT)
    solver_data_pressure_block.print(pcout);

  if(preconditioner_pressure_block == SchurComplementPreconditioner::LaplaceOperator or
     preconditioner_pressure_block == SchurComplementPreconditioner::CahouetChabard or
     preconditioner_pressure_block == SchurComplementPreconditioner::PressureConvectionDiffusion)
  {
    multigrid_data_pressure_block.print(pcout);

    print_parameter(pcout,
                    "Exact inversion of Laplace operator",
                    iterative_solve_of_pressure_block);

    if(iterative_solve_of_pressure_block)
    {
      solver_data_pressure_block.print(pcout);
    }
  }

  // projection_step
  if(penalty_terms_in_separate_step())
  {
    pcout << std::endl << "Postprocessing of velocity (penalty terms):" << std::endl;
    print_parameters_projection_step(pcout);
  }
}

bool
Parameters::involves_h_multigrid_velocity_block() const
{
  bool involves_h_mg = false;

  if(preconditioner_velocity_block == MomentumPreconditioner::Multigrid and
     multigrid_data_velocity_block.involves_h_transfer())
  {
    involves_h_mg = true;
  }

  return involves_h_mg;
}

bool
Parameters::involves_h_multigrid_pressure_block() const
{
  bool involves_h_mg = false;

  if(pressure_block_uses_multigrid())
  {
    if(multigrid_data_pressure_block.involves_h_transfer())
    {
      involves_h_mg = true;
    }
  }

  return involves_h_mg;
}

bool
Parameters::involves_h_multigrid_penalty_step() const
{
  bool involves_h_mg = false;
  if(preconditioner_projection == PreconditionerProjection::Multigrid and
     multigrid_data_projection.involves_h_transfer())
  {
    involves_h_mg = true;
  }

  return involves_h_mg;
}

bool
Parameters::involves_h_multigrid_pressure_step() const
{
  bool involves_h_mg = false;

  if(preconditioner_pressure_poisson == PreconditionerPressurePoisson::Multigrid and
     multigrid_data_pressure_poisson.involves_h_transfer())
  {
    involves_h_mg = true;
  }

  return involves_h_mg;
}

bool
Parameters::involves_h_multigrid_momentum_step() const
{
  bool involves_h_mg = false;

  if(preconditioner_momentum == MomentumPreconditioner::Multigrid and
     multigrid_data_momentum.involves_h_transfer())
  {
    involves_h_mg = true;
  }

  return involves_h_mg;
}

} // namespace IncNS
} // namespace ExaDG
