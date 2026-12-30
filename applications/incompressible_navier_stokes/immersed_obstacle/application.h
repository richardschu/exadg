/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2026 by the ExaDG authors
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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_APPLICATION_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_APPLICATION_H_

// application
#include "include/grid.h"
#include "include/obstacle.h"
#include "include/postprocessor.h"

namespace ExaDG
{
namespace IncNS
{
namespace ImmersedObstacleApplication
{
/*
 * Fitted: the block (or ball) is removed from the mesh
 * Immersed: the mesh covers the block as well, the cells outside of the block are those of `Fitted`
 */
enum class MeshType
{
  Fitted,
  Immersed
};

enum class ObstacleType
{
  None,
  Mask,
  SeedPoints
};

enum class InletType
{
  Velocity,
  Pressure
};

inline double
ramp(double const time, double const ramp_time)
{
  if(ramp_time > 0.0 and time < ramp_time)
    return 0.5 * (1.0 - std::cos(dealii::numbers::PI * time / ramp_time));
  return 1.0;
}

// parabolic profile with the given mean velocity in 2d
template<int dim>
class InflowVelocity : public dealii::Function<dim>
{
public:
  InflowVelocity(double const mean_velocity,
                 double const ramp_time,
                 double const height,
                 double const depth)
    : dealii::Function<dim>(dim, 0.0),
      mean_velocity(mean_velocity),
      ramp_time(ramp_time),
      height(height),
      depth(depth)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    if(component != 0)
      return 0.0;

    double profile = 6.0 * p[1] / height * (1.0 - p[1] / height);
    if constexpr(dim == 3)
      profile *= 6.0 * p[2] / depth * (1.0 - p[2] / depth);

    return mean_velocity * ramp(this->get_time(), ramp_time) * profile;
  }

private:
  double const mean_velocity, ramp_time, height, depth;
};

template<int dim>
class InflowPressure : public dealii::Function<dim>
{
public:
  InflowPressure(double const pressure, double const ramp_time)
    : dealii::Function<dim>(1, 0.0), pressure(pressure), ramp_time(ramp_time)
  {
  }

  double
  value(dealii::Point<dim> const & /* p */, unsigned int const /* component */ = 0) const final
  {
    return pressure * ramp(this->get_time(), ramp_time);
  }

private:
  double const pressure, ramp_time;
};

/*
 * Displacement of the mesh that vanishes on the boundary and after each period.
 */
template<int dim>
class MeshDisplacement : public dealii::Function<dim>
{
public:
  MeshDisplacement(double const amplitude,
                   double const period,
                   double const length,
                   double const height)
    : dealii::Function<dim>(dim, 0.0),
      amplitude(amplitude),
      period(period),
      length(length),
      height(height)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    if(component > 1)
      return 0.0;

    double const pi = dealii::numbers::PI;
    double const s  = 0.5 * (1.0 - std::cos(2.0 * pi * this->get_time() / period));

    return amplitude * s * std::sin((component == 0 ? 8.0 : 9.0) * pi * p[0] / length) *
           std::sin(pi * p[1] / height);
  }

private:
  double const amplitude, period, length, height;
};
} // namespace ImmersedObstacleApplication

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    // clang-format off
    prm.enter_subsection("Application");
    {
      // model
      prm.add_parameter("SolverType",               solver_type,               "Steady or Unsteady.");
      prm.add_parameter("TemporalDiscretization",   temporal_discretization,   "Time integration scheme.");
      prm.add_parameter("TreatmentOfConvectiveTerm",treatment_convective_term, "Explicit, Implicit, or LinearlyImplicit.");
      prm.add_parameter("SpatialDiscretization",    spatial_discretization,    "L2 or HDIV.");
      prm.add_parameter("OrderTimeIntegrator",      order_time_integrator,     "Order of the BDF scheme.");
      prm.add_parameter("TimeStepSize",             time_step_size,            "Time step size.");
      prm.add_parameter("CFL",                      cfl,                       "CFL number, 0 = constant time step size.");
      prm.add_parameter("EndTime",                  end_time,                  "End time.");
      prm.add_parameter("RampTime",                 ramp_time,                 "Duration of the smooth increase of the inflow.");
      prm.add_parameter("Density",                  density,                   "Density.");
      prm.add_parameter("DynamicViscosity",         dynamic_viscosity,         "Dynamic viscosity.");
      prm.add_parameter("InletType",                inlet_type,                "Velocity or Pressure.");
      prm.add_parameter("MeanVelocity",             mean_velocity,             "Mean velocity at the inlet.");
      prm.add_parameter("InletPressure",            inlet_pressure,            "Pressure at the inlet in Pa.");

      // mesh
      prm.add_parameter("MeshType",                 mesh_type,                 "Fitted or Immersed.");
      prm.add_parameter("ElementType",              element_type,              "Hypercube, Simplex, or Mixed.");
      prm.add_parameter("MeshMotionAmplitude",      mesh_motion_amplitude,     "Amplitude of the motion of the mesh, 0 = fixed mesh.");
      prm.add_parameter("MeshMotionPeriod",         mesh_motion_period,        "Period of the motion of the mesh.");
      prm.add_parameter("BlockHeight",              geometry.block_height,     "Height of the block.");
      prm.add_parameter("BlockWidth",               geometry.block_width,      "Width of the block.");
      prm.add_parameter("BallDiameter",             geometry.ball_diameter,    "Diameter of a ball in the center that replaces the block, 0 = block.");
      prm.add_parameter("BallCells",                geometry.n_cells_ball,     "Number of cells per edge of the box around the ball, 0 = mesh without curved cells (MeshType Immersed).");
      prm.add_parameter("ChannelHeight",            geometry.height,           "Height of the channel.");
      prm.add_parameter("LengthUpstream",           geometry.length_upstream,  "Length of the channel upstream of the block.");
      prm.add_parameter("LengthDownstream",         geometry.length_downstream,"Length of the channel downstream of the block.");
      prm.add_parameter("CellSizeWall",             geometry.cell_size_wall,   "Size of the first cell at walls and block.");
      prm.add_parameter("CellSizeGrowth",           geometry.growth,           "Growth factor of the cell size.");
      prm.add_parameter("CellSizeMax",              geometry.cell_size_max,    "Largest cell size.");

      // obstacle
      prm.add_parameter("ObstacleType",             obstacle_type,             "None, Mask, or SeedPoints.");
      prm.add_parameter("Sigma",                    box.sigma,                 "Penalty coefficient in 1/s.");
      prm.add_parameter("TransitionWidth",          box.transition_width,      "Mask: width of the smooth transition.");
      prm.add_parameter("PointDistance",            box.point_distance,        "SeedPoints: distance of the points.");
      prm.add_parameter("PointsOnSurface",          box.points_on_surface,     "SeedPoints: trapezoidal rule with points on the surface.");
      prm.add_parameter("ObstacleOffsetX",          offset_x,                  "Shift of the obstacle relative to the block of the mesh.");
      prm.add_parameter("ObstacleExtraHeight",      extra_height,              "Additional height of the obstacle relative to the block of the mesh.");
      prm.add_parameter("ObstacleDepthBelowWall",   depth_below_wall,          "Height of the obstacle below the lower wall, such that no gap opens if it moves up.");
      prm.add_parameter("Motion",                   box.motion,                "None, Translation, or Rotation.");
      prm.add_parameter("MotionAmplitude",          box.amplitude,             "Displacement in the vertical direction or angle.");
      prm.add_parameter("MotionPeriod",             box.period,                "Period of the motion.");

      // solver
      prm.add_parameter("AbsTol",                   abs_tol,                   "Absolute tolerance.");
      prm.add_parameter("RelTol",                   rel_tol,                   "Relative tolerance of the linear solvers.");
      prm.add_parameter("RelTolNewton",             rel_tol_newton,            "Relative tolerance of the Newton solver.");
      prm.add_parameter("MaxIterLinear",            max_iter,                  "Maximum number of linear iterations.");
      prm.add_parameter("PreconditionerVelocity",   preconditioner_velocity,   "Preconditioner of the velocity block/momentum equation.");
      prm.add_parameter("PreconditionerPressure",   preconditioner_pressure,   "Preconditioner of the pressure block (coupled solver).");
      prm.add_parameter("ObstacleInPressureBlock",  obstacle_in_pressure_block,"Consider the penalty coefficient in the pressure block.");
      prm.add_parameter("ExactSolveOfBlocks",       exact_blocks,              "Solve the velocity and pressure blocks iteratively.");
      prm.add_parameter("ExactSolveOfPressureBlock", exact_pressure_block,     "Solve the pressure block iteratively.");
      prm.add_parameter("RelTolPressureBlock",      rel_tol_pressure_block,    "Relative tolerance of the pressure block.");
      prm.add_parameter("MultigridType",            multigrid_type,            "Multigrid type of the velocity block.");
      prm.add_parameter("Smoother",                 smoother,                  "Smoother of the velocity block.");
      prm.add_parameter("SmootherPreconditioner",   smoother_preconditioner,   "Preconditioner of the smoother of the velocity block.");
      prm.add_parameter("SmootherIterations",       smoother_iterations,       "Smoothing steps of the velocity block.");
      prm.add_parameter("SmootherRelaxation",       smoother_relaxation,       "Relaxation factor of the smoother.");
      prm.add_parameter("PatchSolver",              patch_solver,              "Solver of the vertex patch smoother.");
      prm.add_parameter("CoarseSolver",             coarse_solver,             "Coarse grid solver of the velocity block.");
      prm.add_parameter("GradDivCoefficient",       grad_div_coefficient,      "Augmented Lagrangian coefficient (coupled solver).");
      prm.add_parameter("DivergenceErrorCorrection", divergence_error_correction, "Correct the divergence error of the splitting schemes.");
      prm.add_parameter("DivergenceCorrectionIterations", n_iterations_divergence_correction, "Additional passes of the sub-steps of dual and consistent splitting per time step.");
      prm.add_parameter("OrderExtrapolationPressure", order_extrapolation_pressure, "Order of extrapolation in the pressure equation of the splitting schemes.");

      prm.add_parameter("WriteSolution",            write_solution,            "Write the solution at the end of the simulation.");
      prm.add_parameter("PrintPressureDrop",        print_pressure_drop,       "Print the pressure drop in each time step.");
      prm.add_parameter("WriteRestart",             write_restart,             "Write restart files.");
      prm.add_parameter("ReadRestart",              read_restart,              "Start from restart files.");
      prm.add_parameter("RestartInterval",          restart_interval,          "Simulated time between two restart files.");
    }
    prm.leave_subsection();
    // clang-format on
  }

private:
  void
  set_parameters() final
  {
    kinematic_viscosity = dynamic_viscosity / density;

    // MATHEMATICAL MODEL
    this->param.problem_type                   = ProblemType::Unsteady;
    this->param.equation_type                  = EquationType::NavierStokes;
    this->param.formulation_viscous_term       = FormulationViscousTerm::LaplaceFormulation;
    this->param.formulation_convective_term    = mesh_motion_amplitude > 0.0 ?
                                                   FormulationConvectiveTerm::ConvectiveFormulation :
                                                   FormulationConvectiveTerm::DivergenceFormulation;
    this->param.use_outflow_bc_convective_term = true;
    this->param.ale_formulation                = mesh_motion_amplitude > 0.0;
    this->param.mesh_movement_type             = MeshMovementType::Function;
    if(this->param.ale_formulation and element_type != ElementType::Hypercube)
    {
      this->param.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      this->param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }
    this->param.right_hand_side = false;

    // PHYSICAL QUANTITIES
    this->param.start_time = 0.0;
    this->param.end_time   = end_time;
    this->param.viscosity  = kinematic_viscosity;
    this->param.density    = density;

    // TEMPORAL DISCRETIZATION
    if(solver_type == SolverType::Steady)
      this->param.problem_type = ProblemType::Steady;
    this->param.solver_type                     = solver_type;
    this->param.temporal_discretization         = temporal_discretization;
    this->param.treatment_of_convective_term    = treatment_convective_term;
    this->param.order_time_integrator           = order_time_integrator;
    this->param.start_with_low_order            = not read_restart;
    this->param.time_step_size                  = time_step_size;
    this->param.max_velocity                    = 3.0 * mean_velocity;
    this->param.cfl                             = cfl;
    this->param.cfl_exponent_fe_degree_velocity = 1.5;
    this->param.calculation_of_time_step_size =
      cfl > 0.0 ? TimeStepCalculation::CFL : TimeStepCalculation::UserSpecified;
    this->param.adaptive_time_stepping = cfl > 0.0;
    if(cfl > 0.0)
      this->param.time_step_size_max = time_step_size;

    this->param.solver_info_data.interval_time_steps = 20;

    this->param.restarted_simulation                        = read_restart;
    this->param.restart_data.write_restart                  = write_restart;
    this->param.restart_data.interval_time                  = restart_interval;
    this->param.restart_data.interval_wall_time             = 1.e6;
    this->param.restart_data.interval_time_steps            = 1e8;
    this->param.restart_data.directory                      = this->output_parameters.directory;
    this->param.restart_data.directory_coarse_triangulation = this->output_parameters.directory;
    this->param.restart_data.filename = this->output_parameters.filename + "_restart";
    this->param.restart_data.discretization_identical = true;

    // SPATIAL DISCRETIZATION
    this->param.grid.element_type                 = element_type;
    this->param.grid.triangulation_type           = element_type == ElementType::Hypercube ?
                                                      TriangulationType::Distributed :
                                                      TriangulationType::FullyDistributed;
    this->param.grid.create_coarse_triangulations = true;
    if(element_type != ElementType::Hypercube)
    {
      this->param.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      this->param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }
    this->param.mapping_degree              = geometry.is_ball() ? this->param.degree_u : 1;
    this->param.mapping_degree_coarse_grids = this->param.mapping_degree;
    this->param.degree_p                    = DegreePressure::MixedOrder;
    this->param.spatial_discretization      = spatial_discretization;

    this->param.upwind_factor          = 0.5;
    this->param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    bool const hdiv = spatial_discretization == SpatialDiscretization::HDIV;

    this->param.use_divergence_penalty                     = not hdiv;
    this->param.use_continuity_penalty                     = not hdiv;
    this->param.continuity_penalty_components              = ContinuityPenaltyComponents::Normal;
    this->param.continuity_penalty_use_boundary_data       = true;
    this->param.apply_penalty_terms_in_postprocessing_step = false;

    // PRESSURE POISSON EQUATION
    this->param.solver_data_pressure_poisson =
      SolverData(max_iter, abs_tol, rel_tol, LinearSolver::CG, 100);
    this->param.preconditioner_pressure_poisson      = PreconditionerPressurePoisson::Multigrid;
    this->param.multigrid_data_pressure_poisson.type = MultigridType::cphMG;
    set_coarse_problem(this->param.multigrid_data_pressure_poisson, false);

    // PROJECTION STEP
    this->param.solver_data_projection = SolverData(max_iter, abs_tol, rel_tol, LinearSolver::CG);
    this->param.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;

    // HIGH-ORDER DUAL SPLITTING, PRESSURE-CORRECTION, AND CONSISTENT SPLITTING SCHEME
    this->param.order_pressure_extrapolation = std::max(1u, order_time_integrator - 1);
    this->param.order_extrapolation_pressure_nbc =
      std::min(order_extrapolation_pressure, order_time_integrator);
    this->param.order_extrapolation_pressure_rhs =
      std::min(order_extrapolation_pressure, order_time_integrator);
    this->param.rotational_formulation             = true;
    this->param.divergence_error_correction        = divergence_error_correction;
    this->param.n_iterations_divergence_correction = n_iterations_divergence_correction;

    // MOMENTUM EQUATION
    bool const symmetric = treatment_convective_term == TreatmentOfConvectiveTerm::Explicit;

    this->param.newton_solver_data_momentum = Newton::SolverData(50, abs_tol, rel_tol_newton);
    this->param.solver_data_momentum        = SolverData(
      max_iter, abs_tol, rel_tol, symmetric ? LinearSolver::CG : LinearSolver::FGMRES, 200);
    this->param.preconditioner_momentum = preconditioner_velocity;
    this->param.multigrid_operator_type_momentum =
      symmetric ? MultigridOperatorType::ReactionDiffusion :
                  MultigridOperatorType::ReactionConvectionDiffusion;
    set_multigrid_velocity(this->param.multigrid_data_momentum, symmetric);
    this->param.update_preconditioner_momentum                   = true;
    this->param.update_preconditioner_momentum_every_newton_iter = 1;
    this->param.update_preconditioner_momentum_every_time_steps  = 1;

    // COUPLED SOLVER
    this->param.newton_solver_data_coupled = Newton::SolverData(50, abs_tol, rel_tol_newton);
    this->param.solver_data_coupled =
      SolverData(max_iter, abs_tol, rel_tol, LinearSolver::FGMRES, 200);
    this->param.use_scaling_continuity        = false;
    this->param.preconditioner_coupled        = PreconditionerCoupled::BlockTriangular;
    this->param.update_preconditioner_coupled = true;
    this->param.update_preconditioner_coupled_every_newton_iter = 1;
    this->param.update_preconditioner_coupled_every_time_steps  = 1;

    this->param.preconditioner_velocity_block = preconditioner_velocity;
    this->param.multigrid_operator_type_velocity_block =
      symmetric ? MultigridOperatorType::ReactionDiffusion :
                  MultigridOperatorType::ReactionConvectionDiffusion;
    set_multigrid_velocity(this->param.multigrid_data_velocity_block, symmetric);
    this->param.iterative_solve_of_velocity_block = exact_blocks;
    this->param.solver_data_velocity_block =
      SolverData(max_iter, 1.e-14, 1.e-6, LinearSolver::FGMRES, 200);

    this->param.preconditioner_pressure_block                = preconditioner_pressure;
    this->param.consider_immersed_obstacle_in_pressure_block = obstacle_in_pressure_block;
    this->param.multigrid_data_pressure_block.type           = MultigridType::cphMG;
    set_coarse_problem(this->param.multigrid_data_pressure_block, false);
    this->param.iterative_solve_of_pressure_block = exact_blocks or exact_pressure_block;
    this->param.solver_data_pressure_block =
      SolverData(max_iter, 1.e-14, rel_tol_pressure_block, LinearSolver::FGMRES, 200);

    this->param.grad_div_coefficient =
      temporal_discretization == TemporalDiscretization::BDFCoupledSolution ? grad_div_coefficient :
                                                                              0.0;
    this->param.grad_div_formulation = GradDivFormulation::AugmentationExactPreconditioner;
  }

  void
  set_coarse_problem(MultigridData & data, bool const nonsymmetric) const
  {
    data.coarse_problem.solver =
      nonsymmetric ? MultigridCoarseGridSolver::GMRES : MultigridCoarseGridSolver::CG;
    data.coarse_problem.preconditioner      = MultigridCoarseGridPreconditioner::AMG;
    data.coarse_problem.solver_data.rel_tol = 1.e-3;
  }

  void
  set_multigrid_velocity(MultigridData & data, bool const symmetric) const
  {
    data.type                              = multigrid_type;
    data.p_sequence                        = PSequenceType::DecreaseByOne;
    data.smoother_data.smoother            = smoother;
    data.smoother_data.preconditioner      = smoother_preconditioner;
    data.smoother_data.iterations          = smoother_iterations;
    data.smoother_data.relaxation_factor   = smoother_relaxation;
    data.smoother_data.vertex_patch.solver = patch_solver;
    set_coarse_problem(data, not symmetric);
    if(coarse_solver == MultigridCoarseGridSolver::Direct)
    {
      data.coarse_problem.solver        = MultigridCoarseGridSolver::Direct;
      data.coarse_problem.direct_solver = MultigridCoarseGridDirectSolver::AmesosKLU;
    }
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

        ImmersedObstacleApplication::create_channel(tria,
                                                    geometry,
                                                    mesh_type ==
                                                      ImmersedObstacleApplication::MeshType::Fitted,
                                                    this->param.grid.element_type);

        tria.refine_global(global_refinements);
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

    auto & velocity = *this->boundary_descriptor->velocity;
    auto & pressure = *this->boundary_descriptor->pressure;

    // inlet
    if(inlet_type == ImmersedObstacleApplication::InletType::Velocity)
    {
      velocity.dirichlet_bc.insert(
        pair(0,
             new ImmersedObstacleApplication::InflowVelocity<dim>(
               mean_velocity, ramp_time, geometry.height, geometry.depth)));
      pressure.neumann_bc.insert(0);
    }
    else
    {
      velocity.neumann_bc.insert(pair(0, new dealii::Functions::ZeroFunction<dim>(dim)));
      pressure.dirichlet_bc.insert(pair(
        0,
        new ImmersedObstacleApplication::InflowPressure<dim>(inlet_pressure / density, ramp_time)));
    }

    // outlet
    velocity.neumann_bc.insert(pair(1, new dealii::Functions::ZeroFunction<dim>(dim)));
    pressure.dirichlet_bc.insert(pair(1, new dealii::Functions::ZeroFunction<dim>(1)));

    // walls and surface of the block
    for(unsigned int const id : {2, 3})
    {
      if(id == 3 and mesh_type == ImmersedObstacleApplication::MeshType::Immersed)
        continue;
      velocity.dirichlet_bc.insert(pair(id, new dealii::Functions::ZeroFunction<dim>(dim)));
      pressure.neumann_bc.insert(id);
    }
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

    if(obstacle_type != ImmersedObstacleApplication::ObstacleType::None)
    {
      box.begin[0] = geometry.x_block_begin() + offset_x;
      box.end[0]   = geometry.x_block_end() + offset_x;
      box.begin[1] = -depth_below_wall;
      box.end[1]   = geometry.block_height + extra_height;
      if constexpr(dim == 3)
        box.end[2] = geometry.depth;
      if(geometry.is_ball())
      {
        box.is_ball = true;
        for(unsigned int d = 0; d < dim; ++d)
        {
          double const center = geometry.ball_center<dim>()[d] + (d == 0 ? offset_x : 0.0);
          box.begin[d]        = center - 0.5 * geometry.ball_diameter;
          box.end[d]          = center + 0.5 * geometry.ball_diameter;
        }
      }
      box.direction[1] = 1.0;
      box.center[0]    = 0.5 * (box.begin[0] + box.end[0]);

      this->field_functions->immersed_obstacle =
        std::make_shared<ImmersedObstacleApplication::BoxObstacle<dim>>(
          obstacle_type == ImmersedObstacleApplication::ObstacleType::Mask ?
            ImmersedObstacleType::Mask :
            ImmersedObstacleType::SeedPoints,
          box,
          this->mpi_comm);
    }
  }

  std::shared_ptr<dealii::Function<dim>>
  create_mesh_movement_function() final
  {
    return std::make_shared<ImmersedObstacleApplication::MeshDisplacement<dim>>(
      mesh_motion_amplitude, mesh_motion_period, geometry.length(), geometry.height);
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    std::string const name = this->output_parameters.filename + "_l" +
                             std::to_string(this->param.grid.n_refine_global) + "_k" +
                             std::to_string(this->param.degree_u);

    PostProcessorData<dim> pp_data;

    // write output for visualization of results
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = 0.0;
    pp_data.output_data.time_control_data.trigger_interval = end_time / 20.0;
    pp_data.output_data.directory          = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename           = name;
    pp_data.output_data.write_divergence   = true;
    pp_data.output_data.write_higher_order = true;
    pp_data.output_data.degree             = this->param.degree_u;

    if(mesh_type == ImmersedObstacleApplication::MeshType::Fitted)
    {
      pp_data.lift_and_drag_data.time_control_data.is_active                = true;
      pp_data.lift_and_drag_data.time_control_data.trigger_every_time_steps = 1;
      pp_data.lift_and_drag_data.viscosity                                  = kinematic_viscosity;
      pp_data.lift_and_drag_data.boundary_IDs                               = {3};
      pp_data.lift_and_drag_data.directory     = this->output_parameters.directory;
      pp_data.lift_and_drag_data.filename_lift = name + "_lift";
      pp_data.lift_and_drag_data.filename_drag = name + "_drag";
    }

    ImmersedObstacleApplication::MyPostProcessorData<dim> my_pp_data;
    my_pp_data.pp_data             = pp_data;
    my_pp_data.geometry            = geometry;
    my_pp_data.directory           = this->output_parameters.directory;
    my_pp_data.name                = name;
    my_pp_data.end_time            = end_time;
    my_pp_data.write_solution      = write_solution;
    my_pp_data.print_pressure_drop = print_pressure_drop;

    return std::make_shared<ImmersedObstacleApplication::MyPostProcessor<dim, Number>>(
      my_pp_data, this->mpi_comm);
  }

  // model
  SolverType                solver_type               = SolverType::Unsteady;
  TemporalDiscretization    temporal_discretization   = TemporalDiscretization::BDFCoupledSolution;
  TreatmentOfConvectiveTerm treatment_convective_term = TreatmentOfConvectiveTerm::Implicit;
  SpatialDiscretization     spatial_discretization    = SpatialDiscretization::L2;

  unsigned int order_time_integrator = 2;
  double       time_step_size        = 0.05;
  double       cfl                   = 0.0;
  double       end_time              = 1.0;
  double       ramp_time             = 0.0;

  // blood
  double density             = 1060.0;
  double dynamic_viscosity   = 3.5e-3;
  double kinematic_viscosity = 0.0;

  ImmersedObstacleApplication::InletType inlet_type =
    ImmersedObstacleApplication::InletType::Velocity;
  double mean_velocity  = 0.02;
  double inlet_pressure = 0.0;

  // mesh
  ImmersedObstacleApplication::MeshType mesh_type = ImmersedObstacleApplication::MeshType::Fitted;
  ElementType                           element_type = ElementType::Hypercube;
  ImmersedObstacleApplication::ChannelGeometry geometry;
  double                                       mesh_motion_amplitude = 0.0;
  double                                       mesh_motion_period    = 1.0;

  // obstacle
  ImmersedObstacleApplication::ObstacleType obstacle_type =
    ImmersedObstacleApplication::ObstacleType::None;
  ImmersedObstacleApplication::BoxData<dim> box;
  double                                    offset_x         = 0.0;
  double                                    extra_height     = 0.0;
  double                                    depth_below_wall = 0.0;

  // solver
  double       abs_tol        = 1.e-14;
  double       rel_tol        = 1.e-3;
  double       rel_tol_newton = 1.e-8;
  unsigned int max_iter       = 1000;

  MomentumPreconditioner        preconditioner_velocity = MomentumPreconditioner::Multigrid;
  SchurComplementPreconditioner preconditioner_pressure =
    SchurComplementPreconditioner::CahouetChabard;
  bool                      obstacle_in_pressure_block = true;
  bool                      exact_blocks               = false;
  bool                      exact_pressure_block       = false;
  double                    rel_tol_pressure_block     = 1.e-6;
  MultigridType             multigrid_type             = MultigridType::phMG;
  MultigridSmoother         smoother                   = MultigridSmoother::Jacobi;
  PreconditionerSmoother    smoother_preconditioner    = PreconditionerSmoother::BlockJacobi;
  unsigned int              smoother_iterations        = 2;
  double                    smoother_relaxation        = 0.7;
  VertexPatchSolver         patch_solver               = VertexPatchSolver::Direct;
  MultigridCoarseGridSolver coarse_solver              = MultigridCoarseGridSolver::Direct;
  double                    grad_div_coefficient       = 0.0;
  // Order 2 is less robust for moving obstacles and not more accurate.
  unsigned int              order_extrapolation_pressure = 1;
  DivergenceErrorCorrection divergence_error_correction  = DivergenceErrorCorrection::Automatic;
  unsigned int              n_iterations_divergence_correction = 0;

  bool   write_solution      = true;
  bool   print_pressure_drop = false;
  bool   write_restart       = false;
  bool   read_restart        = false;
  double restart_interval    = 1.e6;
};

} // namespace IncNS
} // namespace ExaDG

#include <exadg/incompressible_navier_stokes/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_APPLICATION_H_ */
