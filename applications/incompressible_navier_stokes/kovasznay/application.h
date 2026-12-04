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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_KOVASZNAY_APPLICATION_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_KOVASZNAY_APPLICATION_H_

// ExaDG
#include <exadg/grid/deformed_cube_manifold.h>

namespace ExaDG
{
namespace IncNS
{
enum class InitializeSolutionWith
{
  ZeroFunction,
  AnalyticalSolution
};

enum class MeshType
{
  Cartesian,
  Deformed,
  Curved
};

template<int dim>
class AnalyticalSolutionVelocity : public dealii::Function<dim>
{
public:
  AnalyticalSolutionVelocity(double const lambda) : dealii::Function<dim>(dim, 0.0), lambda(lambda)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    double const pi = dealii::numbers::PI;

    double result = 0.0;
    if(component == 0)
      result = 1.0 - std::exp(lambda * p[0]) * std::cos(2 * pi * p[1]);
    else if(component == 1)
      result = lambda / 2.0 / pi * std::exp(lambda * p[0]) * std::sin(2 * pi * p[1]);

    return result;
  }

private:
  double const lambda;
};

template<int dim>
class AnalyticalSolutionPressure : public dealii::Function<dim>
{
public:
  AnalyticalSolutionPressure(double const lambda)
    : dealii::Function<dim>(1 /*n_components*/, 0.0), lambda(lambda)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/) const final
  {
    double const result = 0.5 * (1.0 - std::exp(2.0 * lambda * p[0]));

    return result;
  }

private:
  double const lambda;
};

// body force f = - (u * grad) u of the analytical velocity: with it, the
// Kovasznay solution also solves the Stokes equations
template<int dim>
class BodyForceStokes : public dealii::Function<dim>
{
public:
  BodyForceStokes(double const lambda) : dealii::Function<dim>(dim, 0.0), lambda(lambda)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    double const pi = dealii::numbers::PI;
    double const e  = std::exp(lambda * p[0]);

    double result = 0.0;
    if(component == 0)
      result = lambda * e * (std::cos(2 * pi * p[1]) - e);
    else if(component == 1)
      result = -lambda * lambda / 2.0 / pi * e * std::sin(2 * pi * p[1]);

    return result;
  }

private:
  double const lambda;
};

template<int dim>
class NeumannBoundaryVelocity : public dealii::Function<dim>
{
public:
  NeumannBoundaryVelocity(FormulationViscousTerm const & formulation_viscous, double const lambda)
    : dealii::Function<dim>(dim, 0.0), formulation_viscous(formulation_viscous), lambda(lambda)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    double const pi = dealii::numbers::PI;

    double result = 0.0;
    if(formulation_viscous == FormulationViscousTerm::LaplaceFormulation)
    {
      if(component == 0)
        result = -lambda * std::exp(lambda) * std::cos(2 * pi * p[1]);
      else if(component == 1)
        result = std::pow(lambda, 2.0) / 2 / pi * std::exp(lambda) * std::sin(2 * pi * p[1]);
    }
    else if(formulation_viscous == FormulationViscousTerm::DivergenceFormulation)
    {
      if(component == 0)
        result = -2.0 * lambda * std::exp(lambda) * std::cos(2 * pi * p[1]);
      else if(component == 1)
        result =
          (std::pow(lambda, 2.0) / 2 / pi + 2.0 * pi) * std::exp(lambda) * std::sin(2 * pi * p[1]);
    }
    else
    {
      AssertThrow(formulation_viscous == FormulationViscousTerm::LaplaceFormulation or
                    formulation_viscous == FormulationViscousTerm::DivergenceFormulation,
                  dealii::ExcMessage("Specified formulation of viscous term is not implemented!"));
    }

    return result;
  }

private:
  FormulationViscousTerm const formulation_viscous;
  double const                 lambda;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
    // matrix-free vertex patch solver for convection-dominated problems
    patch_data.solver                     = VertexPatchSolver::GMRES;
    patch_data.preconditioner             = VertexPatchSolverPreconditioner::BlockJacobi;
    patch_data.solver_data.max_iter       = 6;
    patch_data.divergence_free_correction = VertexPatchDivergenceFreeCorrection::Multiplicative;
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("ProblemType",
                        problem_type,
                        "Steady: steady solver or pseudo-time stepping (SolverType).");
      prm.add_parameter("SolverType", solver_type, "Steady or Unsteady solver.");
      prm.add_parameter("EquationType",
                        equation_type,
                        "NavierStokes or Stokes (body force - (u * grad) u of the "
                        "analytical velocity).");
      prm.add_parameter("FrozenAdvector",
                        frozen_advector,
                        "Steady solver: one Oseen solve with the analytical velocity as "
                        "advector (one fixed-point iteration, LinearlyImplicit).");
      prm.add_parameter("TemporalDiscretization",
                        temporal_discretization,
                        "Time integration scheme.");
      prm.add_parameter("TreatmentOfConvectiveTerm",
                        treatment_of_convective_term,
                        "Treatment of the convective term.");
      prm.add_parameter("Viscosity", viscosity, "Kinematic viscosity, Re = 1 / viscosity.");
      prm.add_parameter("MeshType",
                        mesh_type,
                        "Type of mesh (Cartesian, Deformed bilinear, or Curved high-order).");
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
      prm.add_parameter("PatchSolver",
                        patch_data.solver,
                        "Solver of the vertex patch problems (SmootherPreconditioner"
                        "VelocityBlock = VertexPatch).");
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
      prm.add_parameter("PatchDivergenceFreeCorrection",
                        patch_data.divergence_free_correction,
                        "Divergence-free correction of the Krylov vertex patch solver (2d).");
      prm.add_parameter("PatchMultigridSmootherIterations",
                        patch_data.multigrid.smoother_iterations,
                        "Iterations of the patch multigrid smoother.");
      prm.add_parameter("PatchMultigridSmoother",
                        patch_data.multigrid.smoother,
                        "Smoother of the patch multigrid method.");
      prm.add_parameter("PatchMultigridSmootherRelaxation",
                        patch_data.multigrid.relaxation_factor,
                        "Relaxation factor of the (block) Jacobi patch multigrid smoother.");
      prm.add_parameter("PatchMultigridCellBlocks",
                        patch_data.multigrid.cell_blocks,
                        "Inverse cell blocks of the block patch multigrid smoothers.");
      prm.add_parameter("PatchMultigridCoarseCorrection",
                        patch_data.multigrid.coarse_correction,
                        "Coarse correction of the patch multigrid method.");
      prm.add_parameter("UseCellBasedFaceLoops",
                        use_cell_based_face_loops,
                        "Cell-based face loops.");
      prm.add_parameter("PatchMultigridCoarseSolver",
                        patch_data.multigrid.coarse_solver,
                        "Coarse solver of the patch multigrid method.");
      prm.add_parameter("PatchMultigridDivergenceFreeCorrection",
                        patch_data.multigrid.divergence_free_correction,
                        "Divergence-free correction of the patch multigrid method (2d).");
      prm.add_parameter("PatchMultigridCycles",
                        patch_data.multigrid.n_cycles,
                        "Number of patch multigrid cycles (PatchSolver = Multigrid).");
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
    this->param.formulation_viscous_term    = formulation_viscous;
    this->param.formulation_convective_term = FormulationConvectiveTerm::DivergenceFormulation;
    this->param.right_hand_side             = equation_type == EquationType::Stokes;

    AssertThrow(equation_type == EquationType::NavierStokes or
                  equation_type == EquationType::Stokes,
                dealii::ExcMessage("EquationType: NavierStokes or Stokes."));


    // PHYSICAL QUANTITIES
    this->param.start_time = start_time;
    this->param.end_time   = end_time;
    this->param.viscosity  = viscosity;

    lambda =
      0.5 / viscosity -
      std::pow(0.25 / std::pow(viscosity, 2.0) + 4.0 * std::pow(dealii::numbers::PI, 2.0), 0.5);

    // pseudo-time stepping: the end time only limits the pseudo time
    if(problem_type == ProblemType::Steady)
      this->param.end_time = 1.0e3;


    // TEMPORAL DISCRETIZATION
    this->param.solver_type                  = solver_type;
    this->param.temporal_discretization      = temporal_discretization;
    this->param.treatment_of_convective_term = treatment_of_convective_term;
    if(frozen_advector)
    {
      AssertThrow(problem_type == ProblemType::Steady and solver_type == SolverType::Steady and
                    equation_type == EquationType::NavierStokes,
                  dealii::ExcMessage("FrozenAdvector needs the steady solver of the steady "
                                     "Navier-Stokes equations."));
      this->param.treatment_of_convective_term = TreatmentOfConvectiveTerm::LinearlyImplicit;
    }
    this->param.calculation_of_time_step_size = TimeStepCalculation::CFL;
    this->param.max_velocity                  = 3.6;
    this->param.cfl                           = 1.0e-2;
    this->param.time_step_size                = 1.0e-3;
    this->param.order_time_integrator         = 3;    // 1; // 2; // 3;
    this->param.start_with_low_order          = true; // true; // false;

    // pseudo-time stepping for steady problems: implicit Euler with large time
    // steps
    if(problem_type == ProblemType::Steady)
    {
      this->param.cfl                   = 100.0;
      this->param.order_time_integrator = 1;
    }
    this->param.convergence_criterion_steady_problem =
      ConvergenceCriterionSteadyProblem::ResidualSteadyNavierStokes;
    this->param.abs_tol_steady = 1.e-12;
    this->param.rel_tol_steady = 1.e-8;

    // output of solver information
    this->param.solver_info_data.interval_time =
      (this->param.end_time - this->param.start_time) / 10;

    // SPATIAL DISCRETIZATION
    this->param.grid.triangulation_type = TriangulationType::Distributed;
    this->param.mapping_degree = (mesh_type == MeshType::Deformed) ? 1 : this->param.degree_u;
    this->param.mapping_degree_coarse_grids = this->param.mapping_degree;
    this->param.degree_p                    = DegreePressure::MixedOrder;

    this->param.use_cell_based_face_loops = use_cell_based_face_loops;

    // convective term

    // viscous term
    this->param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    // divergence and continuity penalty terms
    this->param.use_divergence_penalty               = use_divergence_penalty;
    this->param.divergence_penalty_factor            = 1.0;
    this->param.use_continuity_penalty               = use_continuity_penalty;
    this->param.continuity_penalty_factor            = 1.0;
    this->param.continuity_penalty_components        = ContinuityPenaltyComponents::Normal;
    this->param.continuity_penalty_use_boundary_data = false;
    this->param.type_penalty_parameter               = TypePenaltyParameter::ConvectiveTerm;
    this->param.include_penalty_terms_in_velocity_preconditioner =
      penalty_terms_in_velocity_preconditioner;

    // penalty terms in the system of equations for steady problems, i.e., also
    // in the residual of the steady problem
    this->param.apply_penalty_terms_in_postprocessing_step = problem_type != ProblemType::Steady;

    // PROJECTION METHODS

    // pressure Poisson equation
    this->param.solver_data_pressure_poisson =
      SolverData(1000, 1.e-20, 1.e-6, LinearSolver::CG, 100);
    this->param.preconditioner_pressure_poisson = PreconditionerPressurePoisson::Multigrid;

    // projection step
    this->param.solver_data_projection    = SolverData(1000, 1.e-20, 1.e-12, LinearSolver::CG);
    this->param.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;

    // HIGH-ORDER DUAL SPLITTING SCHEME

    // formulations
    this->param.order_extrapolation_pressure_nbc =
      this->param.order_time_integrator <= 2 ? this->param.order_time_integrator : 2;

    if(this->param.temporal_discretization == TemporalDiscretization::BDFDualSplitting)
    {
      this->param.solver_data_momentum    = SolverData(1000, 1.e-20, 1.e-6, LinearSolver::CG);
      this->param.preconditioner_momentum = MomentumPreconditioner::Multigrid;
      this->param.multigrid_operator_type_momentum = MultigridOperatorType::ReactionDiffusion;
    }


    // PRESSURE-CORRECTION SCHEME

    // momentum step
    if(this->param.temporal_discretization == TemporalDiscretization::BDFPressureCorrection)
    {
      // Newton solver
      this->param.newton_solver_data_momentum = Newton::SolverData(100, 1.e-20, 1.e-6);

      // linear solver
      this->param.solver_data_momentum = SolverData(1e4, 1.e-20, 1.e-4, LinearSolver::GMRES, 100);
      this->param.preconditioner_momentum        = MomentumPreconditioner::InverseMassMatrix;
      this->param.update_preconditioner_momentum = false;
    }

    // formulation
    this->param.order_pressure_extrapolation = 1;
    this->param.rotational_formulation       = true;

    // COUPLED NAVIER-STOKES SOLVER

    // nonlinear solver (Newton solver)
    this->param.newton_solver_data_coupled = Newton::SolverData(1e2, 1.e-12, 1.e-6);
    // one fixed-point iteration from the initial solution
    if(frozen_advector)
      this->param.newton_solver_data_coupled.max_iter = 1;

    // linear solver
    this->param.solver_data_coupled =
      SolverData(1e4, linear_solver_abs_tol, linear_solver_rel_tol, LinearSolver::FGMRES, 1000);

    // preconditioning linear solver
    this->param.preconditioner_coupled        = PreconditionerCoupled::BlockTriangular;
    this->param.update_preconditioner_coupled = true;

    // preconditioner velocity/momentum block
    this->param.preconditioner_velocity_block = MomentumPreconditioner::Multigrid;
    this->param.multigrid_operator_type_velocity_block =
      equation_type == EquationType::Stokes ? MultigridOperatorType::ReactionDiffusion :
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

    // velocity block solved to a relative tolerance in the block preconditioner
    this->param.iterative_solve_of_velocity_block = iterative_solve_of_velocity_block;

    // preconditioner Schur-complement block
    this->param.preconditioner_pressure_block = preconditioner_pressure_block;

    // grad-div term for augmented Lagrangian preconditioning
    this->param.grad_div_coefficient    = grad_div_coefficient;
    this->param.grad_div_penalty_factor = 1.0;
    this->param.grad_div_formulation    = grad_div_formulation;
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

        double const left = -1.0, right = 1.0;
        dealii::GridGenerator::hyper_cube(tria, left, right);

        // set boundary indicator
        for(auto cell : tria.cell_iterators())
        {
          for(auto const & f : cell->face_indices())
          {
            if((std::fabs(cell->face(f)->center()(0) - right) < 1e-12))
              cell->face(f)->set_boundary_id(1);
          }
        }

        if(mesh_type == MeshType::Deformed or mesh_type == MeshType::Curved)
        {
          AssertThrow(this->param.grid.triangulation_type != TriangulationType::FullyDistributed,
                      dealii::ExcMessage("Deformed and Curved meshes require Distributed or Serial "
                                         "triangulations."));
          unsigned int const frequency = 2;
          apply_deformed_cube_manifold(tria, left, right, mesh_deformation, frequency);
        }

        tria.refine_global(global_refinements);

        if(mesh_type == MeshType::Deformed)
        {
          GridUtilities::remove_manifolds(tria);
        }
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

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

    // fill boundary descriptor velocity
    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(0, new AnalyticalSolutionVelocity<dim>(lambda)));
    this->boundary_descriptor->velocity->neumann_bc.insert(
      pair(1, new NeumannBoundaryVelocity<dim>(formulation_viscous, lambda)));

    // fill boundary descriptor pressure
    this->boundary_descriptor->pressure->neumann_bc.insert(0);
    this->boundary_descriptor->pressure->dirichlet_bc.insert(
      pair(1, new AnalyticalSolutionPressure<dim>(lambda)));
  }

  void
  set_field_functions() final
  {
    std::shared_ptr<dealii::Function<dim>> initial_solution_velocity;
    std::shared_ptr<dealii::Function<dim>> initial_solution_pressure;
    if(initialize_solution_with == InitializeSolutionWith::ZeroFunction)
    {
      initial_solution_velocity.reset(new dealii::Functions::ZeroFunction<dim>(dim));
      initial_solution_pressure.reset(new dealii::Functions::ZeroFunction<dim>(1));
    }
    else if(initialize_solution_with == InitializeSolutionWith::AnalyticalSolution)
    {
      initial_solution_velocity.reset(new AnalyticalSolutionVelocity<dim>(lambda));
      initial_solution_pressure.reset(new AnalyticalSolutionPressure<dim>(lambda));
    }

    this->field_functions->initial_solution_velocity = initial_solution_velocity;
    this->field_functions->initial_solution_pressure = initial_solution_pressure;
    this->field_functions->analytical_solution_pressure.reset(
      new AnalyticalSolutionPressure<dim>(lambda));
    if(equation_type == EquationType::Stokes)
      this->field_functions->right_hand_side.reset(new BodyForceStokes<dim>(lambda));
    else
      this->field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;

    // write output for visualization of results
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = start_time;
    pp_data.output_data.time_control_data.trigger_interval = (end_time - start_time) / 20.0;
    pp_data.output_data.directory        = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename         = this->output_parameters.filename;
    pp_data.output_data.write_divergence = true;
    pp_data.output_data.degree           = this->param.degree_u;

    // calculation of velocity error
    pp_data.error_data_u.time_control_data.is_active        = true;
    pp_data.error_data_u.time_control_data.start_time       = start_time;
    pp_data.error_data_u.time_control_data.trigger_interval = (end_time - start_time) / 20.0;
    pp_data.error_data_u.analytical_solution.reset(new AnalyticalSolutionVelocity<dim>(lambda));
    pp_data.error_data_u.name = "velocity";

    // ... pressure error
    pp_data.error_data_p.time_control_data.is_active        = true;
    pp_data.error_data_p.time_control_data.start_time       = start_time;
    pp_data.error_data_p.time_control_data.trigger_interval = (end_time - start_time) / 20.0;
    pp_data.error_data_p.analytical_solution.reset(new AnalyticalSolutionPressure<dim>(lambda));
    pp_data.error_data_p.name = "pressure";

    // divergence and mass error, file in the output directory
    pp_data.mass_data.time_control_data.is_active        = true;
    pp_data.mass_data.time_control_data.start_time       = start_time;
    pp_data.mass_data.time_control_data.trigger_interval = (end_time - start_time) / 20.0;
    pp_data.mass_data.directory                          = this->output_parameters.directory;
    pp_data.mass_data.filename                           = this->output_parameters.filename;

    std::shared_ptr<PostProcessorBase<dim, Number>> pp;
    pp.reset(new PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return pp;
  }

  ProblemType               problem_type                 = ProblemType::Unsteady;
  SolverType                solver_type                  = SolverType::Unsteady;
  TemporalDiscretization    temporal_discretization      = TemporalDiscretization::BDFDualSplitting;
  TreatmentOfConvectiveTerm treatment_of_convective_term = TreatmentOfConvectiveTerm::Explicit;

  EquationType equation_type = EquationType::NavierStokes;

  bool frozen_advector = false;

  InitializeSolutionWith const initialize_solution_with =
    InitializeSolutionWith::AnalyticalSolution;

  FormulationViscousTerm const formulation_viscous = FormulationViscousTerm::LaplaceFormulation;

  double viscosity = 2.5e-2;

  MeshType mesh_type        = MeshType::Cartesian;
  double   mesh_deformation = 0.15;

  bool use_divergence_penalty                   = true;
  bool use_continuity_penalty                   = true;
  bool penalty_terms_in_velocity_preconditioner = false;

  // parameter of the analytical solution, depends on the viscosity
  double lambda = 0.0;

  double grad_div_coefficient = 0.0;

  GradDivFormulation grad_div_formulation = GradDivFormulation::Penalty;

  double linear_solver_abs_tol = 1.e-12;
  double linear_solver_rel_tol = 1.e-3;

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

  MultigridSmoother      smoother_velocity_block = MultigridSmoother::Jacobi;
  PreconditionerSmoother smoother_preconditioner_velocity_block =
    PreconditionerSmoother::BlockJacobi;
  unsigned int smoother_iterations_velocity_block        = 5;
  double       smoother_relaxation_factor_velocity_block = 0.7;

  bool use_cell_based_face_loops = false;

  VertexPatchData patch_data;

  double const start_time = 0.0;
  double const end_time   = 1.0;
};

} // namespace IncNS

} // namespace ExaDG

#include <exadg/incompressible_navier_stokes/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_KOVASZNAY_APPLICATION_H_ */
