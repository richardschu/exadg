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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_BELTRAMI_APPLICATION_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_BELTRAMI_APPLICATION_H_

// ExaDG
#include <exadg/grid/deformed_cube_manifold.h>
#include <exadg/grid/hyper_rectangle.h>

namespace ExaDG
{
namespace IncNS
{
enum class MeshType
{
  Cartesian,
  Deformed,
  Curved
};

enum class BoundaryConditionType
{
  Dirichlet,
  Mixed
};

template<int dim>
class AnalyticalSolutionVelocity : public dealii::Function<dim>
{
public:
  AnalyticalSolutionVelocity(double const viscosity, bool const steady_in = false)
    : dealii::Function<dim>(dim, 0.0), nu(viscosity), steady(steady_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    double const t     = steady ? 0.0 : this->get_time();
    double const a     = 0.25 * dealii::numbers::PI;
    double const d     = 2.0 * a;
    double const decay = std::exp(-nu * d * d * t);

    double result = 0.0;
    // clang-format off
    if(component == 0)
      result = -a * (std::exp(a * p[0]) * std::sin(a * p[1] + d * p[2]) + std::exp(a * p[2]) * std::cos(a * p[0] + d * p[1])) * decay;
    else if(component == 1)
      result = -a * (std::exp(a * p[1]) * std::sin(a * p[2] + d * p[0]) + std::exp(a * p[0]) * std::cos(a * p[1] + d * p[2])) * decay;
    else if(component == 2)
      result = -a * (std::exp(a * p[2]) * std::sin(a * p[0] + d * p[1]) + std::exp(a * p[1]) * std::cos(a * p[2] + d * p[0])) * decay;
    // clang-format on

    return result;
  }

private:
  double const nu;
  bool const   steady;
};

template<int dim>
class AnalyticalSolutionPressure : public dealii::Function<dim>
{
public:
  AnalyticalSolutionPressure(double const viscosity, bool const steady_in = false)
    : dealii::Function<dim>(1 /*n_components*/, 0.0), nu(viscosity), steady(steady_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/) const final
  {
    double const t     = steady ? 0.0 : this->get_time();
    double const a     = 0.25 * dealii::numbers::PI;
    double const d     = 2.0 * a;
    double const decay = std::exp(-2.0 * nu * d * d * t);

    // clang-format off
    double result = -a * a * 0.5 * (std::exp(2.0 * a * p[0]) + std::exp(2.0 * a * p[1]) + std::exp(2.0 * a * p[2]) +
                     2.0 * std::sin(a * p[0] + d * p[1]) * std::cos(a * p[2] + d * p[0]) * std::exp(a * (p[1] + p[2])) +
                     2.0 * std::sin(a * p[1] + d * p[2]) * std::cos(a * p[0] + d * p[1]) * std::exp(a * (p[2] + p[0])) +
                     2.0 * std::sin(a * p[2] + d * p[0]) * std::cos(a * p[1] + d * p[2]) * std::exp(a * (p[0] + p[1]))) * decay;
    // clang-format on

    return result;
  }

private:
  double const nu;
  bool const   steady;
};

/*
 * Exact steady body force for the t = 0 3D Ethier-Steinman Beltrami field:
 *   -Navier-Stokes / Oseen: -nu * Delta u_0 + (u_0 . grad) u_0 + grad p_0 = nu * d^2 * u_0
 *   -Stokes:                -nu * Delta u_0 + grad p_0 = nu * d^2 * u_0 - (u_0 . grad) u_0
 * because div u_0 = 0, curl u_0 = d * u_0 => -Delta u_0 = d^2 * u_0, and
 * (u_0 . grad) u_0 + grad p_0 = 0.
 */
template<int dim>
class BodyForceSteady : public dealii::Function<dim>
{
public:
  BodyForceSteady(double const viscosity, EquationType const equation_type_in)
    : dealii::Function<dim>(dim, 0.0), nu(viscosity), equation_type(equation_type_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    double const a   = 0.25 * dealii::numbers::PI;
    double const d   = 2.0 * a;
    double const eax = std::exp(a * p[0]);
    double const eay = std::exp(a * p[1]);
    double const eaz = std::exp(a * p[2]);
    double const s0  = std::sin(a * p[1] + d * p[2]);
    double const c0  = std::cos(a * p[1] + d * p[2]);
    double const s1  = std::sin(a * p[2] + d * p[0]);
    double const c1  = std::cos(a * p[2] + d * p[0]);
    double const s2  = std::sin(a * p[0] + d * p[1]);
    double const c2  = std::cos(a * p[0] + d * p[1]);

    double const u0 = -a * (eax * s0 + eaz * c2);
    double const u1 = -a * (eay * s1 + eax * c0);
    double const u2 = -a * (eaz * s2 + eay * c1);

    double const u_comp = (component == 0) ? u0 : ((component == 1) ? u1 : u2);
    double       f      = nu * d * d * u_comp;

    if(equation_type == EquationType::Stokes)
    {
      double conv = 0.0;
      if(component == 0)
      {
        double const du0_dx = -a * (a * eax * s0 - a * eaz * s2);
        double const du0_dy = -a * (a * eax * c0 - d * eaz * s2);
        double const du0_dz = -a * (d * eax * c0 + a * eaz * c2);
        conv                = u0 * du0_dx + u1 * du0_dy + u2 * du0_dz;
      }
      else if(component == 1)
      {
        double const du1_dx = -a * (d * eay * c1 + a * eax * c0);
        double const du1_dy = -a * (a * eay * s1 - a * eax * s0);
        double const du1_dz = -a * (a * eay * c1 - d * eax * s0);
        conv                = u0 * du1_dx + u1 * du1_dy + u2 * du1_dz;
      }
      else if(component == 2)
      {
        double const du2_dx = -a * (a * eaz * c2 - d * eay * s1);
        double const du2_dy = -a * (d * eaz * c2 + a * eay * c1);
        double const du2_dz = -a * (a * eaz * s2 - a * eay * s1);
        conv                = u0 * du2_dx + u1 * du2_dy + u2 * du2_dz;
      }
      f -= conv;
    }

    return f;
  }

private:
  double const       nu;
  EquationType const equation_type;
};

/*
 * Exact velocity Neumann boundary value grad(u_0) * n on the outflow face x = +1
 * (n = e_x) for LaplaceFormulation.
 */
template<int dim>
class NeumannBoundaryVelocity : public dealii::Function<dim>
{
public:
  NeumannBoundaryVelocity(double const viscosity, bool const steady_in = false)
    : dealii::Function<dim>(dim, 0.0), nu(viscosity), steady(steady_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    double const t     = steady ? 0.0 : this->get_time();
    double const a     = 0.25 * dealii::numbers::PI;
    double const d     = 2.0 * a;
    double const decay = std::exp(-nu * d * d * t);

    double const eax = std::exp(a * p[0]);
    double const eay = std::exp(a * p[1]);
    double const eaz = std::exp(a * p[2]);

    double result = 0.0;
    if(component == 0)
      result =
        -a * (a * eax * std::sin(a * p[1] + d * p[2]) - a * eaz * std::sin(a * p[0] + d * p[1]));
    else if(component == 1)
      result =
        -a * (d * eay * std::cos(a * p[2] + d * p[0]) + a * eax * std::cos(a * p[1] + d * p[2]));
    else if(component == 2)
      result =
        -a * (a * eaz * std::cos(a * p[0] + d * p[1]) - d * eay * std::sin(a * p[2] + d * p[0]));

    return result * decay;
  }

private:
  double const nu;
  bool const   steady;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
    // Defaults for steady coupled vertex-patch runs (used only if selected)
    patch_data.solver         = VertexPatchSolver::Direct;
    patch_data.preconditioner = VertexPatchSolverPreconditioner::BlockJacobi;
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("ProblemType", problem_type, "Steady or Unsteady Beltrami flow.");
      prm.add_parameter("EquationType",
                        equation_type,
                        "NavierStokes or Stokes (Steady mode uses exact body force).");
      prm.add_parameter("SolverType",
                        solver_type,
                        "Solver type (Steady or Unsteady); defaults to ProblemType if Steady.");
      prm.add_parameter("TemporalDiscretization",
                        temporal_discretization,
                        "Temporal / coupled discretization scheme.");
      prm.add_parameter("FrozenAdvector",
                        frozen_advector,
                        "One fixed-point iteration from the analytical velocity (frozen Oseen).");
      prm.add_parameter("ZeroInitialGuess",
                        zero_initial_guess,
                        "Start steady nonlinear Newton solve from zero velocity/pressure.");
      prm.add_parameter("ElementType",
                        element_type,
                        "Element type of the grid (Hypercube, Simplex, or Mixed).");
      prm.add_parameter("SimplexSubdivisions",
                        simplex_subdivisions,
                        "Base cube subdivisions per axis for ElementType = Simplex.");
      prm.add_parameter("Viscosity", viscosity, "Kinematic viscosity.");
      prm.add_parameter("BoundaryCondition",
                        boundary_condition,
                        "Dirichlet (all 6 faces) or Mixed (Neumann outflow on x = +1).");
      prm.add_parameter("MeshType",
                        mesh_type,
                        "Mesh geometry: Cartesian, Deformed (MappingQ1), or Curved (MappingQ).");
      prm.add_parameter("MeshDeformation",
                        mesh_deformation,
                        "Interior deformation amplitude for Deformed and Curved meshes.");
      prm.add_parameter("UseDivergencePenalty",
                        use_divergence_penalty,
                        "Include ExaDG divergence penalty term.");
      prm.add_parameter("UseContinuityPenalty",
                        use_continuity_penalty,
                        "Include ExaDG continuity penalty term.");
      prm.add_parameter("PenaltyTermsInVelocityPreconditioner",
                        penalty_terms_in_velocity_preconditioner,
                        "Include divergence and continuity penalty terms in velocity multigrid.");
      prm.add_parameter("GradDivCoefficient",
                        grad_div_coefficient,
                        "Coefficient of the grad-div term (augmented Lagrangian), 0: off.");
      prm.add_parameter("GradDivFormulation",
                        grad_div_formulation,
                        "Formulation of the grad-div term (GradDivCoefficient > 0).");
      prm.add_parameter("GradDivTransferCorrection",
                        grad_div_transfer_correction,
                        "Divergence correction of the transfer between the multigrid levels.");
      prm.add_parameter("GradDivTransferCorrectionIterations",
                        grad_div_transfer_correction_iterations,
                        "Iterations of the smoother for GradDivTransferCorrection.");
      prm.add_parameter("LinearSolverAbsoluteTolerance",
                        linear_solver_abs_tol,
                        "Absolute tolerance of the linear solver of the coupled system.");
      prm.add_parameter("LinearSolverRelativeTolerance",
                        linear_solver_rel_tol,
                        "Relative tolerance of the linear solver of the coupled system.");
      prm.add_parameter("PreconditionerPressureBlock",
                        preconditioner_pressure_block,
                        "Schur complement preconditioner of the coupled solver.");
      prm.add_parameter("IterativeSolveOfVelocityBlock",
                        iterative_solve_of_velocity_block,
                        "Solve the velocity block of the block preconditioner iteratively.");
      prm.add_parameter("MultigridTypeVelocityBlock",
                        multigrid_type_velocity_block,
                        "Multigrid type of the velocity block.");
      prm.add_parameter("MultigridPSequenceVelocityBlock",
                        multigrid_p_sequence_velocity_block,
                        "p-sequence of the velocity-block multigrid.");
      prm.add_parameter("MultigridCoarseDegreeVelocityBlock",
                        multigrid_coarse_degree_velocity_block,
                        "Minimum (coarse) polynomial degree of the velocity-block p-multigrid.");
      prm.add_parameter("MultigridCoarseSolverVelocityBlock",
                        multigrid_coarse_solver_velocity_block,
                        "Coarse-grid solver of the velocity-block multigrid.");
      prm.add_parameter("MultigridCoarseDirectSolverVelocityBlock",
                        multigrid_coarse_direct_solver_velocity_block,
                        "Direct solver backend for MultigridCoarseSolverVelocityBlock = Direct.");
      prm.add_parameter("MultigridCoarsePreconditionerVelocityBlock",
                        multigrid_coarse_preconditioner_velocity_block,
                        "Coarse-grid preconditioner for iterative coarse velocity solver.");
      prm.add_parameter("MultigridCoarseSolverMaxIter",
                        multigrid_coarse_solver_max_iter,
                        "Max iterations for iterative coarse velocity solver (0 = default).",
                        dealii::Patterns::Integer(0));
      prm.add_parameter("MultigridCoarseSolverRelTol",
                        multigrid_coarse_solver_rel_tol,
                        "Relative tolerance for iterative coarse velocity solver (< 0 = default).",
                        dealii::Patterns::Double(-1.0, 1.0));
      prm.add_parameter("SmootherVelocityBlock",
                        smoother_velocity_block,
                        "Multigrid smoother of the velocity block.");
      prm.add_parameter("SmootherPreconditionerVelocityBlock",
                        smoother_preconditioner_velocity_block,
                        "Preconditioner of the multigrid smoother of the velocity block.");
      prm.add_parameter("SmootherIterations",
                        smoother_iterations_velocity_block,
                        "Multigrid smoother iterations of the velocity block.");
      prm.add_parameter("SmootherRelaxationFactor",
                        smoother_relaxation_factor_velocity_block,
                        "Relaxation factor of the Jacobi smoother of the velocity block.");
      prm.add_parameter("VertexPatchCombination",
                        patch_data.combination,
                        "Combination of the vertex patch solutions.");
      prm.add_parameter("VertexPatchOrdering",
                        patch_data.ordering,
                        "Order of the vertex patches (not for VertexPatchCombination = Additive).");
      prm.add_parameter("PatchSolver", patch_data.solver, "Solver of the vertex patch problems.");
      prm.add_parameter("PatchLUPrecision",
                        patch_data.lu_precision,
                        "Number type of the LU factorizations (PatchSolver = Direct).");
      prm.add_parameter("PatchWoodburyInnerIterations",
                        patch_data.woodbury_inner_iterations,
                        "Inner local patch GMRES iterations (0 = single Woodbury apply).");
      prm.add_parameter("PatchPreconditioner",
                        patch_data.preconditioner,
                        "Preconditioner of the iterative vertex patch solver.");
      prm.add_parameter("PatchMaxIterations",
                        patch_data.solver_data.max_iter,
                        "Maximum iterations of the iterative vertex patch solver.");
      prm.add_parameter("PatchRelativeTolerance",
                        patch_data.solver_data.rel_tol,
                        "Relative tolerance of the iterative vertex patch solver.");
    }
    prm.leave_subsection();
  }

private:
  void
  set_parameters() final
  {
    // MATHEMATICAL MODEL
    this->param.problem_type                = problem_type;
    this->param.equation_type               = equation_type;
    this->param.formulation_viscous_term    = FormulationViscousTerm::LaplaceFormulation;
    this->param.formulation_convective_term = FormulationConvectiveTerm::DivergenceFormulation;
    this->param.right_hand_side             = (problem_type == ProblemType::Steady);

    // PHYSICAL QUANTITIES
    this->param.start_time = start_time;
    this->param.end_time   = end_time;
    this->param.viscosity  = viscosity;

    // TEMPORAL / STEADY DISCRETIZATION
    this->param.solver_type =
      (problem_type == ProblemType::Steady) ? SolverType::Steady : solver_type;
    this->param.temporal_discretization = (problem_type == ProblemType::Steady) ?
                                            TemporalDiscretization::BDFCoupledSolution :
                                            temporal_discretization;
    if(problem_type == ProblemType::Steady)
    {
      this->param.treatment_of_convective_term = frozen_advector ?
                                                   TreatmentOfConvectiveTerm::LinearlyImplicit :
                                                   TreatmentOfConvectiveTerm::Implicit;
    }
    else
    {
      this->param.treatment_of_convective_term = TreatmentOfConvectiveTerm::Explicit;
    }

    this->param.calculation_of_time_step_size = TimeStepCalculation::UserSpecified;
    this->param.max_velocity                  = 3.5;
    this->param.cfl                           = 1.0e-1;
    this->param.time_step_size                = 1.0e-3;
    this->param.order_time_integrator         = 2;
    this->param.start_with_low_order          = false;

    // output of solver information
    this->param.solver_info_data.interval_time =
      (this->param.end_time - this->param.start_time) / 10;

    // SPATIAL DISCRETIZATION
    this->param.grid.element_type = element_type;
    AssertThrow(element_type != ElementType::Mixed or mesh_type == MeshType::Cartesian,
                dealii::ExcMessage("Only Cartesian meshes are available for ElementType::Mixed."));
    if(element_type != ElementType::Hypercube)
    {
      this->param.grid.triangulation_type           = TriangulationType::FullyDistributed;
      this->param.grid.create_coarse_triangulations = (element_type == ElementType::Simplex);
      this->param.mapping_degree = (mesh_type == MeshType::Curved) ? this->param.degree_u : 1;
      this->param.mapping_degree_coarse_grids                     = 1;
      this->param.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      this->param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }
    else
    {
      this->param.grid.triangulation_type = TriangulationType::Distributed;
      if(grad_div_formulation == GradDivFormulation::AugmentationExactPreconditioner and
         (multigrid_type_velocity_block == MultigridType::phMG or
          multigrid_type_velocity_block == MultigridType::hMG))
        this->param.grid.create_coarse_triangulations = true;
      this->param.mapping_degree = (mesh_type == MeshType::Deformed) ? 1 : this->param.degree_u;
      this->param.mapping_degree_coarse_grids = this->param.mapping_degree;
    }
    this->param.degree_p = DegreePressure::MixedOrder;

    // viscous term
    this->param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    // penalty terms
    if(problem_type == ProblemType::Steady)
    {
      this->param.use_divergence_penalty                     = use_divergence_penalty;
      this->param.use_continuity_penalty                     = use_continuity_penalty;
      this->param.apply_penalty_terms_in_postprocessing_step = false;
      this->param.type_penalty_parameter = (equation_type == EquationType::Stokes) ?
                                             TypePenaltyParameter::ViscousTerm :
                                             TypePenaltyParameter::ConvectiveTerm;
      this->param.include_penalty_terms_in_velocity_preconditioner =
        penalty_terms_in_velocity_preconditioner;
    }

    // pressure level (used automatically only when pressure level is undefined)
    this->param.adjust_pressure_level = AdjustPressureLevel::ApplyAnalyticalMeanValue;

    // PROJECTION METHODS
    this->param.solver_data_pressure_poisson =
      SolverData(1000, 1.e-12, 1.e-8, LinearSolver::CG, 100);
    this->param.preconditioner_pressure_poisson = PreconditionerPressurePoisson::Multigrid;

    this->param.solver_data_projection    = SolverData(1000, 1.e-20, 1.e-12, LinearSolver::CG);
    this->param.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;

    // HIGH-ORDER DUAL SPLITTING SCHEME
    this->param.order_extrapolation_pressure_nbc =
      this->param.order_time_integrator <= 2 ? this->param.order_time_integrator : 2;

    if(this->param.temporal_discretization == TemporalDiscretization::BDFDualSplitting)
    {
      this->param.solver_data_momentum    = SolverData(1000, 1.e-12, 1.e-8, LinearSolver::CG);
      this->param.preconditioner_momentum = MomentumPreconditioner::Multigrid;
      this->param.multigrid_operator_type_momentum = MultigridOperatorType::ReactionDiffusion;
    }

    // PRESSURE-CORRECTION SCHEME
    if(this->param.temporal_discretization == TemporalDiscretization::BDFPressureCorrection)
    {
      this->param.newton_solver_data_momentum = Newton::SolverData(100, 1.e-10, 1.e-8);
      this->param.solver_data_momentum = SolverData(1e4, 1.e-12, 1.e-8, LinearSolver::GMRES, 100);
      this->param.preconditioner_momentum        = MomentumPreconditioner::InverseMassMatrix;
      this->param.update_preconditioner_momentum = false;
    }

    this->param.order_pressure_extrapolation = 1;
    this->param.rotational_formulation       = true;

    // COUPLED NAVIER-STOKES SOLVER
    this->param.use_scaling_continuity = false;

    this->param.newton_solver_data_coupled = Newton::SolverData(100, 1.e-12, 1.e-8);
    if(frozen_advector)
      this->param.newton_solver_data_coupled.max_iter = 1;

    this->param.solver_data_coupled =
      (problem_type == ProblemType::Steady) ?
        SolverData(1e4, linear_solver_abs_tol, linear_solver_rel_tol, LinearSolver::FGMRES, 1000) :
        SolverData(1e3, 1.e-12, 1.e-8, LinearSolver::GMRES, 100);

    this->param.preconditioner_coupled        = PreconditionerCoupled::BlockTriangular;
    this->param.update_preconditioner_coupled = true;

    // preconditioner velocity/momentum block
    this->param.preconditioner_velocity_block = MomentumPreconditioner::Multigrid;
    this->param.multigrid_operator_type_velocity_block =
      (equation_type == EquationType::Stokes) ? MultigridOperatorType::ReactionDiffusion :
                                                MultigridOperatorType::ReactionConvectionDiffusion;
    this->param.multigrid_data_velocity_block.type       = multigrid_type_velocity_block;
    this->param.multigrid_data_velocity_block.p_sequence = multigrid_p_sequence_velocity_block;
    this->param.multigrid_data_velocity_block.coarse_degree =
      multigrid_coarse_degree_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.smoother = smoother_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.preconditioner =
      smoother_preconditioner_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.iterations =
      smoother_iterations_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.relaxation_factor =
      smoother_relaxation_factor_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.vertex_patch = patch_data;
    this->param.multigrid_data_velocity_block.coarse_problem.solver =
      multigrid_coarse_solver_velocity_block;
    this->param.multigrid_data_velocity_block.coarse_problem.direct_solver =
      multigrid_coarse_direct_solver_velocity_block;
    if(multigrid_coarse_preconditioner_velocity_block != MultigridCoarseGridPreconditioner::None)
      this->param.multigrid_data_velocity_block.coarse_problem.preconditioner =
        multigrid_coarse_preconditioner_velocity_block;
    if(multigrid_coarse_solver_max_iter > 0)
    {
      this->param.multigrid_data_velocity_block.coarse_problem.solver_data.max_iter =
        multigrid_coarse_solver_max_iter;
      this->param.multigrid_data_velocity_block.coarse_problem.solver_data.max_krylov_size =
        std::min(multigrid_coarse_solver_max_iter, 100u);
    }
    if(multigrid_coarse_solver_rel_tol >= 0.0)
      this->param.multigrid_data_velocity_block.coarse_problem.solver_data.rel_tol =
        multigrid_coarse_solver_rel_tol;

    this->param.iterative_solve_of_velocity_block = iterative_solve_of_velocity_block;

    // preconditioner Schur-complement block
    this->param.preconditioner_pressure_block = preconditioner_pressure_block;

    // grad-div term for augmented Lagrangian preconditioning
    this->param.grad_div_coefficient    = grad_div_coefficient;
    this->param.grad_div_penalty_factor = 1.0;
    this->param.grad_div_formulation    = grad_div_formulation;

    this->param.grad_div_transfer_correction            = grad_div_transfer_correction;
    this->param.grad_div_transfer_correction_iterations = grad_div_transfer_correction_iterations;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim, dim> &                        tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> & periodic_face_pairs,
          unsigned int const                                       global_refinements,
          std::vector<unsigned int> const &                        vector_local_refinements) {
        (void)periodic_face_pairs;
        (void)vector_local_refinements;

        double const       left = -1.0, right = 1.0;
        unsigned int const frequency = 2;

        if(element_type == ElementType::Mixed)
        {
          // wedges and pyramids can not be refined
          std::vector<unsigned int> const repetitions(dim, 1 << global_refinements);
          dealii::Point<dim>              p1, p2;
          for(unsigned int d = 0; d < dim; ++d)
          {
            p1[d] = left;
            p2[d] = right;
          }
          create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, element_type);

          if(boundary_condition == BoundaryConditionType::Mixed)
          {
            for(auto cell : tria.active_cell_iterators())
              for(auto const & f : cell->face_indices())
                if(cell->at_boundary(f) and std::fabs(cell->face(f)->center()(0) - right) < 1e-12)
                  cell->face(f)->set_boundary_id(1);
          }
        }
        else if(element_type == ElementType::Simplex)
        {
          // Create and refine on the undeformed cube so FullyDistributed
          // avoids shortest-diagonal re-cutting (F6); deformation and manifold
          // attachment are applied directly on the distributed triangulations
          // below so both fine and hMG coarse grids share exact geometry.
          dealii::GridGenerator::subdivided_hyper_cube_with_simplices(tria,
                                                                      simplex_subdivisions,
                                                                      left,
                                                                      right);
          tria.refine_global(global_refinements);

          if(boundary_condition == BoundaryConditionType::Mixed)
          {
            for(auto cell : tria.active_cell_iterators())
              for(auto const & f : cell->face_indices())
                if(cell->at_boundary(f) and std::fabs(cell->face(f)->center()(0) - right) < 1e-12)
                  cell->face(f)->set_boundary_id(1);
          }
        }
        else
        {
          dealii::GridGenerator::hyper_cube(tria, left, right);

          if(boundary_condition == BoundaryConditionType::Mixed)
          {
            for(auto cell : tria.cell_iterators())
              for(auto const & f : cell->face_indices())
                if(std::fabs(cell->face(f)->center()(0) - right) < 1e-12)
                  cell->face(f)->set_boundary_id(1);
          }

          if(mesh_type == MeshType::Deformed or mesh_type == MeshType::Curved)
          {
            AssertThrow(this->param.grid.triangulation_type != TriangulationType::FullyDistributed,
                        dealii::ExcMessage("Deformed and Curved meshes require Distributed or "
                                           "Serial triangulations."));
            apply_deformed_cube_manifold(tria, left, right, mesh_deformation, frequency);
          }

          tria.refine_global(global_refinements);

          if(mesh_type == MeshType::Deformed)
            GridUtilities::remove_manifolds(tria);
        }
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

    // Apply deterministic interior deformation and manifold directly on the
    // distributed simplex triangulations (manifold_id = 1) so vertex moves and
    // high-order curved FE_SimplexP(k) nodes survive FullyDistributed creation.
    if(element_type == ElementType::Simplex and
       (mesh_type == MeshType::Deformed or mesh_type == MeshType::Curved))
    {
      auto deform_simplex_tria = [&](dealii::Triangulation<dim> & tria) {
        apply_deformed_cube_manifold(tria, -1.0, 1.0, mesh_deformation, 2);
        if(mesh_type == MeshType::Deformed)
          GridUtilities::remove_manifolds(tria);
      };
      deform_simplex_tria(*grid.triangulation);
      for(auto const & coarse_tria : grid.coarse_triangulations)
        deform_simplex_tria(const_cast<dealii::Triangulation<dim> &>(*coarse_tria));
    }

    // mappings
    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 this->param.involves_h_multigrid());
  }

  void
  set_boundary_descriptor() final
  {
    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      pair;

    bool const steady = (problem_type == ProblemType::Steady);

    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(0, new AnalyticalSolutionVelocity<dim>(viscosity, steady)));
    this->boundary_descriptor->pressure->neumann_bc.insert(0);

    if(boundary_condition == BoundaryConditionType::Mixed)
    {
      this->boundary_descriptor->velocity->neumann_bc.insert(
        pair(1, new NeumannBoundaryVelocity<dim>(viscosity, steady)));
      this->boundary_descriptor->pressure->dirichlet_bc.insert(
        pair(1, new AnalyticalSolutionPressure<dim>(viscosity, steady)));
    }
  }

  void
  set_field_functions() final
  {
    bool const steady = (problem_type == ProblemType::Steady);

    if(steady and zero_initial_guess and not frozen_advector)
    {
      this->field_functions->initial_solution_velocity.reset(
        new dealii::Functions::ZeroFunction<dim>(dim));
      this->field_functions->initial_solution_pressure.reset(
        new dealii::Functions::ZeroFunction<dim>(1));
    }
    else
    {
      this->field_functions->initial_solution_velocity.reset(
        new AnalyticalSolutionVelocity<dim>(viscosity, steady));
      this->field_functions->initial_solution_pressure.reset(
        new AnalyticalSolutionPressure<dim>(viscosity, steady));
    }
    this->field_functions->analytical_solution_pressure.reset(
      new AnalyticalSolutionPressure<dim>(viscosity, steady));

    if(steady)
      this->field_functions->right_hand_side.reset(
        new BodyForceSteady<dim>(viscosity, equation_type));
    else
      this->field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    bool const steady = (problem_type == ProblemType::Steady);

    PostProcessorData<dim> pp_data;

    // write output for visualization of results
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = start_time;
    pp_data.output_data.time_control_data.trigger_interval = (end_time - start_time) / 10.0;
    pp_data.output_data.directory        = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename         = this->output_parameters.filename;
    pp_data.output_data.write_divergence = false;
    pp_data.output_data.degree           = this->param.degree_u;

    // calculation of velocity error
    pp_data.error_data_u.time_control_data.is_active        = true;
    pp_data.error_data_u.time_control_data.start_time       = start_time;
    pp_data.error_data_u.time_control_data.trigger_interval = (end_time - start_time) / 10.0;
    pp_data.error_data_u.analytical_solution.reset(
      new AnalyticalSolutionVelocity<dim>(viscosity, steady));
    pp_data.error_data_u.name = "velocity";

    // ... pressure error
    pp_data.error_data_p.time_control_data.is_active        = true;
    pp_data.error_data_p.time_control_data.start_time       = start_time;
    pp_data.error_data_p.time_control_data.trigger_interval = (end_time - start_time) / 10.0;
    pp_data.error_data_p.analytical_solution.reset(
      new AnalyticalSolutionPressure<dim>(viscosity, steady));
    pp_data.error_data_p.name = "pressure";

    // L2 broken divergence and interior normal jump diagnostics in steady mode
    if(steady)
    {
      pp_data.mass_data.time_control_data.is_active        = true;
      pp_data.mass_data.time_control_data.start_time       = start_time;
      pp_data.mass_data.time_control_data.trigger_interval = (end_time - start_time) / 10.0;
      pp_data.mass_data.directory                          = this->output_parameters.directory;
      pp_data.mass_data.filename                           = this->output_parameters.filename;
    }

    std::shared_ptr<PostProcessorBase<dim, Number>> pp;
    pp.reset(new PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return pp;
  }

  ProblemType            problem_type            = ProblemType::Unsteady;
  EquationType           equation_type           = EquationType::NavierStokes;
  SolverType             solver_type             = SolverType::Unsteady;
  TemporalDiscretization temporal_discretization = TemporalDiscretization::BDFPressureCorrection;
  bool                   frozen_advector         = false;
  bool                   zero_initial_guess      = false;
  ElementType            element_type            = ElementType::Hypercube;
  unsigned int           simplex_subdivisions    = 1;

  double viscosity = 0.1;

  BoundaryConditionType boundary_condition = BoundaryConditionType::Dirichlet;
  MeshType              mesh_type          = MeshType::Cartesian;
  double                mesh_deformation   = 0.15;

  bool use_divergence_penalty                   = true;
  bool use_continuity_penalty                   = true;
  bool penalty_terms_in_velocity_preconditioner = false;

  double             grad_div_coefficient = 0.0;
  GradDivFormulation grad_div_formulation = GradDivFormulation::Penalty;

  GradDivTransferCorrection grad_div_transfer_correction = GradDivTransferCorrection::None;

  unsigned int grad_div_transfer_correction_iterations = 2;

  double linear_solver_abs_tol = 1.e-14;
  double linear_solver_rel_tol = 1.e-10;

  SchurComplementPreconditioner preconditioner_pressure_block =
    SchurComplementPreconditioner::PressureConvectionDiffusion;
  bool iterative_solve_of_velocity_block = false;

  MultigridType             multigrid_type_velocity_block          = MultigridType::hMG;
  PSequenceType             multigrid_p_sequence_velocity_block    = PSequenceType::Bisect;
  unsigned int              multigrid_coarse_degree_velocity_block = 1;
  MultigridCoarseGridSolver multigrid_coarse_solver_velocity_block =
    MultigridCoarseGridSolver::GMRES;
  MultigridCoarseGridDirectSolver multigrid_coarse_direct_solver_velocity_block =
    MultigridCoarseGridDirectSolver::AmesosKLU;
  MultigridCoarseGridPreconditioner multigrid_coarse_preconditioner_velocity_block =
    MultigridCoarseGridPreconditioner::None;
  unsigned int multigrid_coarse_solver_max_iter = 0;
  double       multigrid_coarse_solver_rel_tol  = -1.0;

  MultigridSmoother      smoother_velocity_block = MultigridSmoother::Chebyshev;
  PreconditionerSmoother smoother_preconditioner_velocity_block =
    PreconditionerSmoother::PointJacobi;
  unsigned int smoother_iterations_velocity_block        = 5;
  double       smoother_relaxation_factor_velocity_block = 0.8;

  VertexPatchData patch_data;

  double const start_time = 0.0;
  double const end_time   = 1.0;
};

} // namespace IncNS

} // namespace ExaDG

#include <exadg/incompressible_navier_stokes/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_BELTRAMI_APPLICATION_H_ */
