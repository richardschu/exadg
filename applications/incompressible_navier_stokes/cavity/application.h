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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_CAVITY_APPLICATION_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_CAVITY_APPLICATION_H_

// ExaDG
#include <exadg/grid/deformed_cube_manifold.h>

namespace ExaDG
{
namespace IncNS
{
enum class CavityMeshType
{
  Cartesian,
  Curved
};

template<int dim>
class SmoothLidVelocity : public dealii::Function<dim>
{
public:
  SmoothLidVelocity(double const L_in) : dealii::Function<dim>(dim, 0.0), L(L_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    if(component != 0)
      return 0.0;
    double const sx = 4.0 * (p[0] / L) * (1.0 - p[0] / L);
    if(dim == 3)
    {
      double const sz = 4.0 * (p[2] / L) * (1.0 - p[2] / L);
      return sx * sz;
    }
    return sx;
  }

private:
  double const L;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
    patch_data.solver         = VertexPatchSolver::Direct;
    patch_data.preconditioner = VertexPatchSolverPreconditioner::BlockJacobi;
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("ProblemType", problem_type, "Steady or Unsteady cavity.");
      prm.add_parameter("EquationType", equation_type, "NavierStokes or Stokes.");
      prm.add_parameter("SolverType", solver_type, "Steady or Unsteady solver.");
      prm.add_parameter("EndTime", end_time, "End time for unsteady runs.");
      prm.add_parameter("TimeStepSize", time_step_size, "Fixed time step size (<=0: CFL).");
      prm.add_parameter("MaxNumberOfTimeSteps",
                        max_number_of_time_steps,
                        "Maximum number of time steps.");
      prm.add_parameter("ElementType", element_type, "Hypercube or Simplex.");
      prm.add_parameter("SimplexSubdivisions",
                        simplex_subdivisions,
                        "Base subdivisions per axis for ElementType = Simplex.");
      prm.add_parameter("MeshType", mesh_type, "Cartesian or Curved.");
      prm.add_parameter("MeshDeformation", mesh_deformation, "Deformation amplitude.");
      prm.add_parameter("SmoothLid", smooth_lid, "Use smooth parabolic lid profile.");
      prm.add_parameter("Viscosity", viscosity, "Newtonian / infinite-shear viscosity nu_inf.");
      prm.add_parameter("UseGeneralizedNewtonianModel",
                        use_generalized_newtonian,
                        "Enable Generalized Carreau-Yasuda rheology.");
      prm.add_parameter("ViscosityMargin",
                        viscosity_margin,
                        "Carreau-Yasuda viscosity margin (nu_0 - nu_inf).");
      prm.add_parameter("CarreauKappa", carreau_kappa, "Carreau-Yasuda kappa.");
      prm.add_parameter("CarreauLambda", carreau_lambda, "Carreau-Yasuda lambda.");
      prm.add_parameter("CarreauA", carreau_a, "Carreau-Yasuda a.");
      prm.add_parameter("CarreauN", carreau_n, "Carreau-Yasuda n.");
      prm.add_parameter("TreatmentOfVariableViscosity",
                        treatment_of_variable_viscosity,
                        "Implicit, LinearlyImplicit, or Explicit treatment of variable viscosity.");
      prm.add_parameter("PenaltyTermsInVelocityPreconditioner",
                        penalty_terms_in_velocity_preconditioner,
                        "Include divergence and continuity penalties in velocity multigrid.");
      prm.add_parameter("GradDivCoefficient",
                        grad_div_coefficient,
                        "Grad-div / augmented Lagrangian coefficient gamma.");
      prm.add_parameter("GradDivFormulation", grad_div_formulation, "Grad-div formulation.");
      prm.add_parameter("GradDivWeighting",
                        grad_div_weighting,
                        "Grad-div weighting: Constant or Viscosity.");
      prm.add_parameter("NewtonSolverRelativeTolerance",
                        newton_rel_tol,
                        "Relative tolerance of the coupled Newton solver.");
      prm.add_parameter("LinearSolverRelativeTolerance",
                        linear_solver_rel_tol,
                        "Relative tolerance of the coupled linear solver.");
      prm.add_parameter("LinearSolverAbsoluteTolerance",
                        linear_solver_abs_tol,
                        "Absolute tolerance of the coupled linear solver.");
      prm.add_parameter("PreconditionerPressureBlock",
                        preconditioner_pressure_block,
                        "Schur complement preconditioner.");
      prm.add_parameter("MultigridTypeVelocityBlock",
                        multigrid_type_velocity_block,
                        "Multigrid type of the velocity block.");
      prm.add_parameter("MultigridCoarseSolverVelocityBlock",
                        multigrid_coarse_solver_velocity_block,
                        "Coarse-grid solver of the velocity block.");
      prm.add_parameter("MultigridCoarseDirectSolverVelocityBlock",
                        multigrid_coarse_direct_solver_velocity_block,
                        "Direct backend for coarse velocity solve.");
      prm.add_parameter("MultigridCoarsePreconditionerVelocityBlock",
                        multigrid_coarse_preconditioner_velocity_block,
                        "Preconditioner for coarse-grid Krylov velocity solve.");
      prm.add_parameter("MultigridCoarseSolverMaxIter",
                        multigrid_coarse_solver_max_iter,
                        "Maximum iterations for coarse-grid Krylov velocity solve (0 = default).");
      prm.add_parameter("MultigridCoarseSolverRelTol",
                        multigrid_coarse_solver_rel_tol,
                        "Relative tolerance for coarse-grid Krylov velocity solve (<0 = default).");
      prm.add_parameter("SmootherVelocityBlock",
                        smoother_velocity_block,
                        "Smoother of the velocity block.");
      prm.add_parameter("SmootherPreconditionerVelocityBlock",
                        smoother_preconditioner_velocity_block,
                        "Smoother preconditioner of the velocity block.");
      prm.add_parameter("SmootherIterations",
                        smoother_iterations_velocity_block,
                        "Number of smoother iterations.");
      prm.add_parameter("VertexPatchCombination",
                        patch_data.combination,
                        "Vertex patch combination.");
      prm.add_parameter("PatchSolver", patch_data.solver, "Vertex patch solver.");
      prm.add_parameter("PatchWoodburyInnerIterations",
                        patch_data.woodbury_inner_iterations,
                        "Inner patch GMRES iterations for Woodbury.");
      prm.add_parameter("UpdatePreconditionerEveryNewtonIterations",
                        update_preconditioner_every_newton_iter,
                        "Update coupled preconditioner every N nonlinear iterations.",
                        dealii::Patterns::Integer(1));
      prm.add_parameter("UpdatePreconditionerEveryTimeSteps",
                        update_preconditioner_every_time_steps,
                        "Update coupled preconditioner every N time steps.",
                        dealii::Patterns::Integer(1));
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
    this->param.formulation_viscous_term    = use_generalized_newtonian ?
                                                FormulationViscousTerm::DivergenceFormulation :
                                                FormulationViscousTerm::LaplaceFormulation;
    this->param.formulation_convective_term = FormulationConvectiveTerm::DivergenceFormulation;
    this->param.right_hand_side             = false;


    // PHYSICAL QUANTITIES
    this->param.start_time = start_time;
    this->param.end_time   = end_time;
    this->param.viscosity  = viscosity;

    // GENERALIZED NEWTONIAN RHEOLOGY
    this->param.generalized_newtonian_model_data.is_active = use_generalized_newtonian;
    this->param.generalized_newtonian_model_data.generalized_newtonian_model =
      GeneralizedNewtonianViscosityModel::GeneralizedCarreauYasuda;
    this->param.generalized_newtonian_model_data.viscosity_margin = viscosity_margin;
    this->param.generalized_newtonian_model_data.kappa            = carreau_kappa;
    this->param.generalized_newtonian_model_data.lambda           = carreau_lambda;
    this->param.generalized_newtonian_model_data.a                = carreau_a;
    this->param.generalized_newtonian_model_data.n                = carreau_n;
    if(use_generalized_newtonian)
      this->param.treatment_of_variable_viscosity = treatment_of_variable_viscosity;


    // TEMPORAL DISCRETIZATION
    this->param.solver_type                  = solver_type;
    this->param.temporal_discretization      = TemporalDiscretization::BDFCoupledSolution;
    this->param.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
    this->param.adaptive_time_stepping       = false;
    this->param.calculation_of_time_step_size =
      (time_step_size > 0.0) ? TimeStepCalculation::UserSpecified : TimeStepCalculation::CFL;
    this->param.max_velocity                    = 1.0;
    this->param.cfl_exponent_fe_degree_velocity = 1.5;
    // Explicit: CFL_crit = 0.35 (0.4 unstable)
    this->param.cfl                      = 3.0;
    this->param.time_step_size           = (time_step_size > 0.0) ? time_step_size : 1.0e-1;
    this->param.max_number_of_time_steps = max_number_of_time_steps;
    this->param.order_time_integrator    = 2;
    this->param.start_with_low_order     = true;

    // pseudo-timestepping for steady-state problems
    this->param.convergence_criterion_steady_problem =
      ConvergenceCriterionSteadyProblem::ResidualSteadyNavierStokes;
    this->param.abs_tol_steady = 1.e-12;
    this->param.rel_tol_steady = 1.e-8;

    // restart
    this->param.restart_data.write_restart       = false;
    this->param.restart_data.interval_time       = 5.0;
    this->param.restart_data.interval_wall_time  = 1.e6;
    this->param.restart_data.interval_time_steps = 1e8;
    this->param.restart_data.filename            = "results/cavity/cavity_restart";

    // output of solver information
    this->param.solver_info_data.interval_time_steps = 1;
    this->param.solver_info_data.interval_time =
      (this->param.end_time - this->param.start_time) / 10;


    // SPATIAL DISCRETIZATION
    this->param.grid.element_type = element_type;
    if(element_type == ElementType::Simplex)
    {
      this->param.grid.triangulation_type           = TriangulationType::FullyDistributed;
      this->param.grid.create_coarse_triangulations = true;
      this->param.mapping_degree = (mesh_type == CavityMeshType::Curved) ? this->param.degree_u : 1;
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
      this->param.mapping_degree              = this->param.degree_u;
      this->param.mapping_degree_coarse_grids = this->param.mapping_degree;
    }
    this->param.degree_p = DegreePressure::MixedOrder;

    // convective term
    if(this->param.formulation_convective_term == FormulationConvectiveTerm::DivergenceFormulation)
      this->param.upwind_factor = 0.5;

    // viscous term
    this->param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    // div-div and continuity penalty
    this->param.use_divergence_penalty                     = true;
    this->param.divergence_penalty_factor                  = 1.0e0;
    this->param.use_continuity_penalty                     = true;
    this->param.continuity_penalty_factor                  = this->param.divergence_penalty_factor;
    this->param.apply_penalty_terms_in_postprocessing_step = false;
    this->param.type_penalty_parameter = (equation_type == EquationType::Stokes) ?
                                           TypePenaltyParameter::ViscousTerm :
                                           TypePenaltyParameter::ConvectiveTerm;
    this->param.include_penalty_terms_in_velocity_preconditioner =
      penalty_terms_in_velocity_preconditioner;

    // NUMERICAL PARAMETERS
    this->param.implement_block_diagonal_preconditioner_matrix_free = false;
    this->param.use_cell_based_face_loops                           = false;
    this->param.solver_data_block_diagonal =
      SolverData(1000, 1.e-12, 1.e-2, LinearSolver::Undefined, 1000);
    this->param.quad_rule_linearization = use_generalized_newtonian ?
                                            QuadratureRuleLinearization::Standard :
                                            QuadratureRuleLinearization::Overintegration32k;

    // PROJECTION METHODS

    // pressure Poisson equation
    this->param.solver_data_pressure_poisson =
      SolverData(1000, 1.e-12, 1.e-8, LinearSolver::CG, 100);
    this->param.preconditioner_pressure_poisson = PreconditionerPressurePoisson::Multigrid;

    // projection step
    this->param.solver_data_projection    = SolverData(1000, 1.e-12, 1.e-8, LinearSolver::CG);
    this->param.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;


    // HIGH-ORDER DUAL SPLITTING SCHEME

    // formulations
    this->param.order_extrapolation_pressure_nbc =
      this->param.order_time_integrator <= 2 ? this->param.order_time_integrator : 2;

    if(this->param.temporal_discretization == TemporalDiscretization::BDFDualSplitting)
    {
      this->param.solver_data_momentum    = SolverData(1000, 1.e-12, 1.e-8, LinearSolver::CG);
      this->param.preconditioner_momentum = MomentumPreconditioner::InverseMassMatrix;
    }


    // PRESSURE-CORRECTION SCHEME

    // momentum step
    if(this->param.temporal_discretization == TemporalDiscretization::BDFPressureCorrection)
    {
      // Newton solver
      this->param.newton_solver_data_momentum = Newton::SolverData(100, 1.e-20, 1.e-6);

      // linear solver
      if(this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Implicit)
        this->param.solver_data_momentum = SolverData(1e4, 1.e-12, 1.e-2, LinearSolver::GMRES, 100);
      else
        this->param.solver_data_momentum = SolverData(1e4, 1.e-12, 1.e-6, LinearSolver::GMRES, 100);
      this->param.preconditioner_momentum        = MomentumPreconditioner::InverseMassMatrix;
      this->param.update_preconditioner_momentum = true;
      this->param.multigrid_data_momentum.smoother_data.smoother = MultigridSmoother::Jacobi;
      this->param.multigrid_data_momentum.smoother_data.preconditioner =
        PreconditionerSmoother::BlockJacobi;
      this->param.multigrid_data_momentum.smoother_data.iterations        = 5;
      this->param.multigrid_data_momentum.smoother_data.relaxation_factor = 0.7;
      this->param.multigrid_data_momentum.coarse_problem.solver = MultigridCoarseGridSolver::GMRES;
    }

    // formulation
    this->param.order_pressure_extrapolation = 1;
    this->param.rotational_formulation       = true;


    // COUPLED NAVIER-STOKES SOLVER

    // nonlinear solver (Newton solver)
    this->param.newton_solver_data_coupled = Newton::SolverData(100, 1.e-12, newton_rel_tol);

    // linear solver
    this->param.solver_data_coupled =
      SolverData(1e4, linear_solver_abs_tol, linear_solver_rel_tol, LinearSolver::FGMRES, 500);

    // preconditioning linear solver
    this->param.preconditioner_coupled        = PreconditionerCoupled::BlockTriangular;
    this->param.update_preconditioner_coupled = true;
    this->param.update_preconditioner_coupled_every_newton_iter =
      update_preconditioner_every_newton_iter;
    this->param.update_preconditioner_coupled_every_time_steps =
      update_preconditioner_every_time_steps;

    // preconditioner velocity/momentum block
    this->param.preconditioner_velocity_block = MomentumPreconditioner::Multigrid;
    this->param.multigrid_operator_type_velocity_block =
      (equation_type == EquationType::Stokes) ? MultigridOperatorType::ReactionDiffusion :
                                                MultigridOperatorType::ReactionConvectionDiffusion;
    this->param.multigrid_data_velocity_block.type = multigrid_type_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.smoother = smoother_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.preconditioner =
      smoother_preconditioner_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.iterations =
      smoother_iterations_velocity_block;
    this->param.multigrid_data_velocity_block.smoother_data.relaxation_factor = 0.7;
    this->param.multigrid_data_velocity_block.smoother_data.vertex_patch      = patch_data;

    this->param.multigrid_data_velocity_block.coarse_problem.solver =
      multigrid_coarse_solver_velocity_block;
    this->param.multigrid_data_velocity_block.coarse_problem.direct_solver =
      multigrid_coarse_direct_solver_velocity_block;
    this->param.multigrid_data_velocity_block.coarse_problem.preconditioner =
      multigrid_coarse_preconditioner_velocity_block;
    if(multigrid_coarse_solver_max_iter > 0)
      this->param.multigrid_data_velocity_block.coarse_problem.solver_data.max_iter =
        multigrid_coarse_solver_max_iter;
    if(multigrid_coarse_solver_rel_tol >= 0.0)
      this->param.multigrid_data_velocity_block.coarse_problem.solver_data.rel_tol =
        multigrid_coarse_solver_rel_tol;

    this->param.iterative_solve_of_velocity_block = false;
    this->param.solver_data_velocity_block =
      SolverData(1e4, 1.e-12, 1.e-6, LinearSolver::FGMRES, 100);

    // preconditioner Schur-complement block
    this->param.preconditioner_pressure_block = preconditioner_pressure_block;
    this->param.multigrid_data_pressure_block.coarse_problem.solver =
      MultigridCoarseGridSolver::Chebyshev;
    this->param.iterative_solve_of_pressure_block = false;
    this->param.solver_data_pressure_block = SolverData(1e4, 1.e-12, 1.e-6, LinearSolver::CG, 100);

    // grad-div / augmented Lagrangian
    this->param.grad_div_coefficient    = grad_div_coefficient;
    this->param.grad_div_penalty_factor = 1.0;
    this->param.grad_div_formulation    = grad_div_formulation;
    this->param.grad_div_weighting      = grad_div_weighting;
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

        double const left = 0.0, right = L;
        if(element_type == ElementType::Simplex)
        {
          dealii::GridGenerator::subdivided_hyper_cube_with_simplices(tria,
                                                                      simplex_subdivisions,
                                                                      left,
                                                                      right);
          tria.refine_global(global_refinements);
          for(auto cell : tria.active_cell_iterators())
            for(auto const & face : cell->face_indices())
              if(cell->at_boundary(face) and std::fabs(cell->face(face)->center()(1) - L) < 1e-12)
                cell->face(face)->set_boundary_id(1);
        }
        else
        {
          dealii::GridGenerator::hyper_cube(tria, left, right);
          for(auto cell : tria.cell_iterators())
            for(auto const & face : cell->face_indices())
              if(std::fabs(cell->face(face)->center()(1) - L) < 1e-12)
                cell->face(face)->set_boundary_id(1);

          if(mesh_type == CavityMeshType::Curved)
            apply_deformed_cube_manifold(tria, left, right, mesh_deformation, 2);

          tria.refine_global(global_refinements);
        }
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

    if(element_type == ElementType::Simplex and mesh_type == CavityMeshType::Curved)
    {
      auto deform_simplex = [&](dealii::Triangulation<dim> & tria) {
        apply_deformed_cube_manifold(tria, 0.0, L, mesh_deformation, 2);
      };
      deform_simplex(*grid.triangulation);
      for(auto const & coarse_tria : grid.coarse_triangulations)
        deform_simplex(const_cast<dealii::Triangulation<dim> &>(*coarse_tria));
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
    // all boundaries have ID = 0 by default -> Dirichlet boundaries

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      pair;

    // fill boundary descriptor velocity
    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));
    if(smooth_lid)
    {
      this->boundary_descriptor->velocity->dirichlet_bc.insert(
        pair(1, new SmoothLidVelocity<dim>(L)));
    }
    else
    {
      std::vector<double> velocity = std::vector<double>(dim, 0.0);
      velocity[0]                  = 1.0;
      this->boundary_descriptor->velocity->dirichlet_bc.insert(
        pair(1, new dealii::Functions::ConstantFunction<dim>(velocity)));
    }

    // fill boundary descriptor pressure
    this->boundary_descriptor->pressure->neumann_bc.insert(0);
    this->boundary_descriptor->pressure->neumann_bc.insert(1);
  }

  void
  set_field_functions() final
  {
    this->field_functions->initial_solution_velocity.reset(
      new dealii::Functions::ZeroFunction<dim>(dim));
    this->field_functions->initial_solution_pressure.reset(
      new dealii::Functions::ZeroFunction<dim>(1));
    this->field_functions->analytical_solution_pressure.reset(
      new dealii::Functions::ZeroFunction<dim>(1));
    this->field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;

    // write output for visualization of results
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = start_time;
    pp_data.output_data.time_control_data.trigger_interval = (end_time - start_time) / 100.0;
    pp_data.output_data.directory            = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename             = this->output_parameters.filename;
    pp_data.output_data.write_divergence     = true;
    pp_data.output_data.write_vorticity      = true;
    pp_data.output_data.write_streamfunction = true; // false;
    pp_data.output_data.write_processor_id   = true;
    pp_data.output_data.degree               = this->param.degree_u;

    // consider line plots only for two-dimensional case
    if(dim == 2)
    {
      // line plot data
      pp_data.line_plot_data.time_control_data.is_active                = false;
      pp_data.line_plot_data.time_control_data.start_time               = start_time;
      pp_data.line_plot_data.time_control_data.trigger_every_time_steps = 1;
      pp_data.line_plot_data.directory = this->output_parameters.directory;

      // which quantities
      std::shared_ptr<Quantity> quantity_u;
      quantity_u.reset(new Quantity());
      quantity_u->type = QuantityType::Velocity;
      std::shared_ptr<Quantity> quantity_p;
      quantity_p.reset(new Quantity());
      quantity_p->type = QuantityType::Pressure;

      // lines
      std::shared_ptr<Line<dim>> vert_line, hor_line;

      // vertical line
      vert_line.reset(new Line<dim>());
      vert_line->begin    = dealii::Point<dim>(0.5, 0.0);
      vert_line->end      = dealii::Point<dim>(0.5, 1.0);
      vert_line->name     = this->output_parameters.filename + "_vert_line";
      vert_line->n_points = 100001; // 2001;
      vert_line->quantities.push_back(quantity_u);
      vert_line->quantities.push_back(quantity_p);
      pp_data.line_plot_data.lines.push_back(vert_line);

      // horizontal line
      hor_line.reset(new Line<dim>());
      hor_line->begin    = dealii::Point<dim>(0.0, 0.5);
      hor_line->end      = dealii::Point<dim>(1.0, 0.5);
      hor_line->name     = this->output_parameters.filename + "_hor_line";
      hor_line->n_points = 10001; // 2001;
      hor_line->quantities.push_back(quantity_u);
      hor_line->quantities.push_back(quantity_p);
      pp_data.line_plot_data.lines.push_back(hor_line);
    }

    std::shared_ptr<PostProcessorBase<dim, Number>> pp;
    pp.reset(new PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return pp;
  }

  double const L = 1.0;

  double const start_time = 0.0;
  double       end_time   = 10.0;

  ProblemType  problem_type             = ProblemType::Steady;
  EquationType equation_type            = EquationType::NavierStokes;
  SolverType   solver_type              = SolverType::Steady;
  double       time_step_size           = -1.0;
  unsigned int max_number_of_time_steps = 100000000;

  ElementType    element_type         = ElementType::Hypercube;
  unsigned int   simplex_subdivisions = 1;
  CavityMeshType mesh_type            = CavityMeshType::Cartesian;
  double         mesh_deformation     = 0.10;
  bool           smooth_lid           = false;

  double                       viscosity                 = 1.0e-2;
  bool                         use_generalized_newtonian = false;
  double                       viscosity_margin          = 0.0;
  double                       carreau_kappa             = 1.0;
  double                       carreau_lambda            = 3.313;
  double                       carreau_a                 = 2.0;
  double                       carreau_n                 = 0.3568;
  TreatmentOfVariableViscosity treatment_of_variable_viscosity =
    TreatmentOfVariableViscosity::Implicit;

  bool               penalty_terms_in_velocity_preconditioner = false;
  double             grad_div_coefficient                     = 0.0;
  GradDivFormulation grad_div_formulation                     = GradDivFormulation::Penalty;
  GradDivWeighting   grad_div_weighting                       = GradDivWeighting::Constant;

  double newton_rel_tol        = 1.0e-8;
  double linear_solver_rel_tol = 1.0e-2;
  double linear_solver_abs_tol = 1.0e-12;

  SchurComplementPreconditioner preconditioner_pressure_block =
    SchurComplementPreconditioner::PressureConvectionDiffusion;
  MultigridType             multigrid_type_velocity_block = MultigridType::hMG;
  MultigridCoarseGridSolver multigrid_coarse_solver_velocity_block =
    MultigridCoarseGridSolver::GMRES;
  MultigridCoarseGridDirectSolver multigrid_coarse_direct_solver_velocity_block =
    MultigridCoarseGridDirectSolver::AmesosKLU;
  MultigridCoarseGridPreconditioner multigrid_coarse_preconditioner_velocity_block =
    MultigridCoarseGridPreconditioner::None;
  unsigned int           multigrid_coarse_solver_max_iter = 0;
  double                 multigrid_coarse_solver_rel_tol  = -1.0;
  MultigridSmoother      smoother_velocity_block          = MultigridSmoother::Jacobi;
  PreconditionerSmoother smoother_preconditioner_velocity_block =
    PreconditionerSmoother::BlockJacobi;
  unsigned int    smoother_iterations_velocity_block = 5;
  VertexPatchData patch_data;
  unsigned int    update_preconditioner_every_newton_iter = 1;
  unsigned int    update_preconditioner_every_time_steps  = 1;
};

} // namespace IncNS

} // namespace ExaDG

#include <exadg/incompressible_navier_stokes/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_CAVITY_APPLICATION_H_ */
