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

#ifndef APPLICATIONS_FLUID_STRUCTURE_INTERACTION_IMMERSED_OBSTACLE_APPLICATION_H_
#define APPLICATIONS_FLUID_STRUCTURE_INTERACTION_IMMERSED_OBSTACLE_APPLICATION_H_

// ExaDG
#include <exadg/grid/hyper_rectangle.h>

// application
#include "../../incompressible_navier_stokes/immersed_obstacle/include/grid.h"
#include "../../incompressible_navier_stokes/immersed_obstacle/include/obstacle.h"
#include "../../incompressible_navier_stokes/immersed_obstacle/include/postprocessor.h"

/*
 * Channel flow over a rigid block on the lower wall. The upper wall of the channel is elastic, its
 * ends are clamped and its outer surface is free of traction. The block is either removed from the
 * mesh of the fluid, or it is an immersed obstacle in a mesh that covers the block as well and is
 * deformed by the motion of the wall.
 */

namespace ExaDG
{
namespace ChannelWithObstacle
{
enum class ObstacleType
{
  // The block is removed from the mesh.
  Fitted,
  Mask,
  SeedPoints
};

// boundary IDs of the fluid
dealii::types::boundary_id const BOUNDARY_ID_INLET  = 0;
dealii::types::boundary_id const BOUNDARY_ID_OUTLET = 1;
dealii::types::boundary_id const BOUNDARY_ID_WALL   = 2;
dealii::types::boundary_id const BOUNDARY_ID_BLOCK  = 3;
// boundary IDs of the fluid and the structure
dealii::types::boundary_id const BOUNDARY_ID_FSI = 4;
// boundary IDs of the structure
dealii::types::boundary_id const BOUNDARY_ID_CLAMPED = 0;
dealii::types::boundary_id const BOUNDARY_ID_OUTER   = 1;

template<int dim>
struct Data
{
  Data()
  {
    geometry.length_upstream   = 0.02;
    geometry.length_downstream = 0.05;
  }

  void
  add_parameters(dealii::ParameterHandler & prm)
  {
    // clang-format off
    prm.enter_subsection("Application");
    {
      prm.add_parameter("EndTime",          end_time,                   "End time.");
      prm.add_parameter("TimeStepSize",     time_step_size,             "Time step size.");
      prm.add_parameter("RampTime",         ramp_time,                  "Duration of the smooth increase of the inflow.");
      prm.add_parameter("MeanVelocity",     mean_velocity,              "Mean velocity at the inlet.");
      prm.add_parameter("DensityFluid",     density_fluid,              "Density of the fluid.");
      prm.add_parameter("DynamicViscosity", dynamic_viscosity,          "Dynamic viscosity of the fluid.");
      prm.add_parameter("DensityStructure", density_structure,          "Density of the wall.");
      prm.add_parameter("YoungsModulus",    youngs_modulus,             "Young's modulus of the wall.");
      prm.add_parameter("PoissonsRatio",    poissons_ratio,             "Poisson's ratio of the wall.");
      prm.add_parameter("WallThickness",    wall_thickness,             "Thickness of the wall.");
      prm.add_parameter("SolverAbsTol",     abs_tol,                    "Absolute tolerance of all linear and nonlinear solvers.");
      prm.add_parameter("SolverRelTol",     rel_tol,                    "Relative tolerance of all linear and nonlinear solvers.");
      prm.add_parameter("SolverAbsTolStructure", abs_tol_structure,     "Absolute tolerance of the solvers of the wall.");
      prm.add_parameter("ElementType",      element_type,               "Element type: Hypercube, Simplex, or Mixed.");
      prm.add_parameter("LengthUpstream",   geometry.length_upstream,   "Length of the channel upstream of the block.");
      prm.add_parameter("LengthDownstream", geometry.length_downstream, "Length of the channel downstream of the block.");
      prm.add_parameter("CellSizeWall",     geometry.cell_size_wall,    "Size of the first cell at the walls and the block.");
      prm.add_parameter("ObstacleType",     obstacle_type,              "Fitted, Mask, or SeedPoints.");
      prm.add_parameter("Sigma",            box.sigma,                  "Penalty coefficient in 1/s.");
      prm.add_parameter("PointDistance",    box.point_distance,         "SeedPoints: distance of the points.");
      prm.add_parameter("PointsOnSurface",  box.points_on_surface,      "SeedPoints: trapezoidal rule with points on the surface.");
      prm.add_parameter("Motion",           box.motion,                 "None, Translation (vertical), or Rotation.");
      prm.add_parameter("MotionAmplitude",  box.amplitude,              "Displacement in the vertical direction or angle.");
      prm.add_parameter("MotionPeriod",     box.period,                 "Period of the motion.");
    }
    prm.leave_subsection();
    // clang-format on
  }

  IncNS::ImmersedObstacleApplication::ChannelGeometry geometry;

  ObstacleType                                     obstacle_type = ObstacleType::Fitted;
  IncNS::ImmersedObstacleApplication::BoxData<dim> box;

  double end_time       = 0.3;
  double time_step_size = 5.e-3;
  double ramp_time      = 0.1;
  double mean_velocity  = 0.02;

  // blood
  double density_fluid     = 1060.0;
  double dynamic_viscosity = 3.5e-3;

  // elastic wall
  double density_structure = 1100.0;
  double youngs_modulus    = 5.0e5;
  double poissons_ratio    = 0.3;
  double wall_thickness    = 0.002;

  double abs_tol = 1.e-12;
  double rel_tol = 1.e-6;
  // The residual of the wall is larger than the one of the fluid because of Young's modulus.
  double abs_tol_structure = 1.e-9;

  ElementType element_type = ElementType::Hypercube;
};

// parabolic profile in the vertical direction with a smooth increase in time
template<int dim>
class InflowVelocity : public dealii::Function<dim>
{
public:
  InflowVelocity(Data<dim> const & data) : dealii::Function<dim>(dim, 0.0), data(data)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    if(component != 0)
      return 0.0;

    double const y = p[1] / data.geometry.height;
    double const t = std::min(1.0, this->get_time() / data.ramp_time);

    double result =
      data.mean_velocity * 6.0 * y * (1.0 - y) * 0.5 * (1.0 - std::cos(dealii::numbers::PI * t));
    if constexpr(dim == 3)
    {
      double const z = p[2] / data.geometry.depth;
      result *= 6.0 * z * (1.0 - z);
    }
    return result;
  }

private:
  Data<dim> const data;
};

/*
 * Writes the vertical displacement of the wall at the interface (mean and maximum) into
 * <directory>/<name>_wall.csv.
 */
template<int dim, typename Number>
class PostProcessorWall : public Structure::PostProcessor<dim, Number>
{
public:
  typedef Structure::PostProcessor<dim, Number> Base;

  typedef typename Base::VectorType VectorType;

  PostProcessorWall(Structure::PostProcessorData<dim> const & pp_data,
                    std::string const &                       file_name,
                    MPI_Comm const &                          mpi_comm)
    : Base(pp_data, mpi_comm), file_name(file_name), mpi_comm(mpi_comm)
  {
  }

  void
  setup(Structure::Operator<dim, Number> const & pde_operator_in,
        bool const                               restarted_simulation) final
  {
    Base::setup(pde_operator_in, restarted_simulation);
    pde_operator = &pde_operator_in;
    if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
      std::ofstream(file_name) << "time,displacement_mean,displacement_max" << std::endl;
  }

  void
  do_postprocessing(VectorType const &     solution,
                    bool const             errors_only,
                    double const           time,
                    types::time_step const time_step_number) final
  {
    Base::do_postprocessing(solution, errors_only, time, time_step_number);

    if(errors_only)
      return;

    dealii::FEValuesExtractors::Vector const vector(0);

    std::vector<double> sum(2, 0.0);
    double              maximum = 0.0;

    solution.update_ghost_values();
    for(auto const & cell : pde_operator->get_dof_handler().active_cell_iterators())
    {
      if(not(cell->is_locally_owned()))
        continue;

      for(unsigned int const f : cell->face_indices())
      {
        if(not(cell->face(f)->at_boundary()) or cell->face(f)->boundary_id() != BOUNDARY_ID_FSI)
          continue;

        auto const quadrature =
          cell->reference_cell().face_reference_cell(f).get_gauss_type_quadrature(
            cell->get_fe().degree + 1);
        dealii::FEFaceValues<dim> fe_values(pde_operator->get_mapping(),
                                            cell->get_fe(),
                                            quadrature,
                                            dealii::update_values | dealii::update_JxW_values);
        fe_values.reinit(cell, f);
        std::vector<dealii::Tensor<1, dim>> values(quadrature.size());
        fe_values[vector].get_function_values(solution, values);
        for(unsigned int q = 0; q < quadrature.size(); ++q)
        {
          sum[0] += values[q][1] * fe_values.JxW(q);
          sum[1] += fe_values.JxW(q);
          maximum = std::max(maximum, std::abs(static_cast<double>(values[q][1])));
        }
      }
    }
    solution.zero_out_ghost_values();

    dealii::Utilities::MPI::sum(sum, mpi_comm, sum);
    maximum = dealii::Utilities::MPI::max(maximum, mpi_comm);

    if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
      std::ofstream(file_name, std::ios::app)
        << std::scientific << std::setprecision(12) << time << "," << sum[0] / sum[1] << ","
        << maximum << std::endl;
  }

private:
  std::string const file_name;
  MPI_Comm const    mpi_comm;

  dealii::ObserverPointer<Structure::Operator<dim, Number> const> pde_operator;
};

} // namespace ChannelWithObstacle

namespace FluidFSI
{
template<int dim, typename Number>
class Application : public FluidFSI::ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : FluidFSI::ApplicationBase<dim, Number>(input_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    data.add_parameters(prm);

    // clang-format off
    prm.enter_subsection("Fluid");
    {
      prm.add_parameter("TemporalDiscretization",    temporal_discretization,      "Temporal discretization.");
      prm.add_parameter("TreatmentOfConvectiveTerm", treatment_of_convective_term, "Treatment of the convective term.");
      prm.add_parameter("OrderTimeIntegrator",       order_time_integrator,        "Order of the BDF time integrator.",      dealii::Patterns::Integer(1, 3));
      prm.add_parameter("OrderExtrapolationPressure", order_extrapolation_pressure, "Order of extrapolation in the pressure equation of the splitting schemes.");
      prm.add_parameter("DivergenceCorrectionIterations", n_iterations_divergence_correction, "Additional passes of the splitting schemes in every time step.");
      prm.add_parameter("MeshMovementType",          mesh_movement_type,           "Mesh motion: Poisson or Elasticity.");
      prm.add_parameter("Smoother",                  smoother,                     "Smoother of the momentum equation.");
      prm.add_parameter("SmootherPreconditioner",    smoother_preconditioner,      "Preconditioner of the smoother.");
      prm.add_parameter("SmootherIterations",        smoother_iterations,          "Smoothing steps.");
      prm.add_parameter("ApplyLerayProjection",      apply_leray_projection,       "Consistent splitting: apply the Leray projection.", dealii::Patterns::Bool());
    }
    prm.leave_subsection();
    // clang-format on
  }

private:
  void
  set_parameters() final
  {
    using namespace IncNS;

    Parameters & param = this->param;

    // MATHEMATICAL MODEL
    param.problem_type                   = ProblemType::Unsteady;
    param.equation_type                  = EquationType::NavierStokes;
    param.formulation_viscous_term       = FormulationViscousTerm::LaplaceFormulation;
    param.formulation_convective_term    = FormulationConvectiveTerm::ConvectiveFormulation;
    param.use_outflow_bc_convective_term = true;
    param.right_hand_side                = false;

    // ALE
    param.ale_formulation                     = true;
    param.mesh_movement_type                  = mesh_movement_type;
    param.neumann_with_variable_normal_vector = false;

    // PHYSICAL QUANTITIES
    param.start_time = 0.0;
    param.end_time   = data.end_time;
    param.viscosity  = data.dynamic_viscosity / data.density_fluid;
    param.density    = data.density_fluid;

    // TEMPORAL DISCRETIZATION
    param.solver_type                   = SolverType::Unsteady;
    param.temporal_discretization       = temporal_discretization;
    param.treatment_of_convective_term  = treatment_of_convective_term;
    param.order_time_integrator         = order_time_integrator;
    param.start_with_low_order          = true;
    param.adaptive_time_stepping        = false;
    param.calculation_of_time_step_size = TimeStepCalculation::UserSpecified;
    param.time_step_size                = data.time_step_size;

    // output of solver information
    param.solver_info_data.interval_time = data.end_time / 10.0;

    // SPATIAL DISCRETIZATION
    param.grid.triangulation_type = data.element_type == ElementType::Hypercube ?
                                      TriangulationType::Distributed :
                                      TriangulationType::FullyDistributed;
    param.grid.element_type       = data.element_type;
    // The obstacle is located on the coarse levels as well.
    param.grid.create_coarse_triangulations = true;
    param.mapping_degree                    = param.degree_u;
    param.mapping_degree_coarse_grids       = param.mapping_degree;
    param.degree_p                          = DegreePressure::MixedOrder;

    // convective term
    param.upwind_factor = 1.0;

    // viscous term
    param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    // velocity pressure coupling terms
    param.gradp_integrated_by_parts = true;
    param.gradp_use_boundary_data   = true;
    param.gradp_formulation         = FormulationPressureGradientTerm::Weak;
    param.divu_integrated_by_parts  = true;
    param.divu_use_boundary_data    = true;
    param.divu_formulation          = FormulationVelocityDivergenceTerm::Weak;

    // div-div and continuity penalty
    param.use_divergence_penalty                     = true;
    param.divergence_penalty_factor                  = 1.0e0;
    param.use_continuity_penalty                     = true;
    param.continuity_penalty_factor                  = param.divergence_penalty_factor;
    param.continuity_penalty_components              = ContinuityPenaltyComponents::Normal;
    param.continuity_penalty_use_boundary_data       = true;
    param.apply_penalty_terms_in_postprocessing_step = false;

    // The matrix-free inverse mass operator on non-hypercube elements requires affine cells, which
    // is violated by the deformed mapping of the ALE formulation.
    if(param.grid.element_type != ElementType::Hypercube)
    {
      param.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }

    // PROJECTION METHODS

    // pressure Poisson equation
    param.solver_data_pressure_poisson =
      SolverData(1000, data.abs_tol, data.rel_tol, LinearSolver::CG, 100);
    param.preconditioner_pressure_poisson      = PreconditionerPressurePoisson::Multigrid;
    param.multigrid_data_pressure_poisson.type = MultigridType::cphMG;
    param.multigrid_data_pressure_poisson.smoother_data.smoother = MultigridSmoother::Chebyshev;
    param.multigrid_data_pressure_poisson.smoother_data.preconditioner =
      PreconditionerSmoother::PointJacobi;
    param.multigrid_data_pressure_poisson.coarse_problem.solver = MultigridCoarseGridSolver::CG;
    param.multigrid_data_pressure_poisson.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;

    // projection step
    param.solver_data_projection = SolverData(1000, data.abs_tol, data.rel_tol, LinearSolver::CG);
    param.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;

    // HIGH-ORDER DUAL SPLITTING SCHEME
    param.order_extrapolation_pressure_nbc =
      std::min(order_extrapolation_pressure, param.order_time_integrator);

    // CONSISTENT SPLITTING SCHEME
    param.order_extrapolation_pressure_rhs = param.order_extrapolation_pressure_nbc;

    param.n_iterations_divergence_correction = n_iterations_divergence_correction;
    param.apply_leray_projection             = apply_leray_projection;

    // viscous step of the dual splitting scheme, momentum step of the
    // consistent splitting and the pressure-correction schemes
    param.newton_solver_data_momentum = Newton::SolverData(100, data.abs_tol, data.rel_tol);
    param.solver_data_momentum =
      SolverData(1e4, data.abs_tol, data.rel_tol, LinearSolver::FGMRES, 100);
    param.preconditioner_momentum          = MomentumPreconditioner::Multigrid;
    param.multigrid_operator_type_momentum = MultigridOperatorType::ReactionDiffusion;
    param.update_preconditioner_momentum   = true;
    param.update_preconditioner_momentum_every_time_steps = 1;

    auto & multigrid_momentum                          = param.multigrid_data_momentum;
    multigrid_momentum.type                            = MultigridType::phMG;
    multigrid_momentum.p_sequence                      = PSequenceType::DecreaseByOne;
    multigrid_momentum.smoother_data.smoother          = smoother;
    multigrid_momentum.smoother_data.preconditioner    = smoother_preconditioner;
    multigrid_momentum.smoother_data.iterations        = smoother_iterations;
    multigrid_momentum.smoother_data.relaxation_factor = 0.7;
    multigrid_momentum.coarse_problem.solver           = MultigridCoarseGridSolver::Direct;
    multigrid_momentum.coarse_problem.direct_solver    = MultigridCoarseGridDirectSolver::AmesosKLU;

    // PRESSURE-CORRECTION SCHEME
    param.order_pressure_extrapolation = param.order_time_integrator - 1;
    param.rotational_formulation       = true;

    // COUPLED NAVIER-STOKES SOLVER
    param.newton_solver_data_coupled = Newton::SolverData(100, data.abs_tol, data.rel_tol);
    param.solver_data_coupled =
      SolverData(1e4, data.abs_tol, data.rel_tol, LinearSolver::FGMRES, 100);
    param.preconditioner_coupled                 = PreconditionerCoupled::BlockTriangular;
    param.update_preconditioner_coupled          = true;
    param.preconditioner_velocity_block          = param.preconditioner_momentum;
    param.multigrid_data_velocity_block          = param.multigrid_data_momentum;
    param.multigrid_operator_type_velocity_block = param.multigrid_operator_type_momentum;
    param.preconditioner_pressure_block          = SchurComplementPreconditioner::CahouetChabard;
    param.multigrid_data_pressure_block          = param.multigrid_data_pressure_poisson;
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

        IncNS::ImmersedObstacleApplication::create_channel(
          tria,
          data.geometry,
          data.obstacle_type == ChannelWithObstacle::ObstacleType::Fitted,
          this->param.grid.element_type);

        for(auto const & cell : tria.cell_iterators())
          for(auto const & face : cell->face_iterators())
            if(face->at_boundary() and
               std::abs(face->center()[1] - data.geometry.height) < 1.e-8 * data.geometry.height)
              face->set_boundary_id(ChannelWithObstacle::BOUNDARY_ID_FSI);

        tria.refine_global(global_refinements);
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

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
    using namespace ChannelWithObstacle;

    std::shared_ptr<IncNS::BoundaryDescriptor<dim>> boundary_descriptor = this->boundary_descriptor;

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      pair;

    // velocity
    boundary_descriptor->velocity->dirichlet_cached_bc.insert(BOUNDARY_ID_FSI);
    boundary_descriptor->velocity->dirichlet_bc.insert(
      pair(BOUNDARY_ID_INLET, new InflowVelocity<dim>(data)));
    boundary_descriptor->velocity->neumann_bc.insert(
      pair(BOUNDARY_ID_OUTLET, new dealii::Functions::ZeroFunction<dim>(dim)));
    for(auto const id : get_rigid_walls())
      boundary_descriptor->velocity->dirichlet_bc.insert(
        pair(id, new dealii::Functions::ZeroFunction<dim>(dim)));

    // pressure
    boundary_descriptor->pressure->neumann_bc.insert(BOUNDARY_ID_FSI);
    boundary_descriptor->pressure->neumann_bc.insert(BOUNDARY_ID_INLET);
    boundary_descriptor->pressure->dirichlet_bc.insert(
      pair(BOUNDARY_ID_OUTLET, new dealii::Functions::ZeroFunction<dim>(1)));
    for(auto const id : get_rigid_walls())
      boundary_descriptor->pressure->neumann_bc.insert(id);
  }

  std::vector<dealii::types::boundary_id>
  get_rigid_walls() const
  {
    using namespace ChannelWithObstacle;

    if(data.obstacle_type == ObstacleType::Fitted)
      return {BOUNDARY_ID_WALL, BOUNDARY_ID_BLOCK};
    return {BOUNDARY_ID_WALL};
  }

  void
  set_field_functions() final
  {
    std::shared_ptr<IncNS::FieldFunctions<dim>> field_functions = this->field_functions;

    field_functions->initial_solution_velocity.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_solution_pressure.reset(new dealii::Functions::ZeroFunction<dim>(1));
    field_functions->analytical_solution_pressure.reset(
      new dealii::Functions::ZeroFunction<dim>(1));
    field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));

    if(data.obstacle_type != ChannelWithObstacle::ObstacleType::Fitted)
    {
      auto box     = data.box;
      box.begin[0] = data.geometry.x_block_begin();
      box.end[0]   = data.geometry.x_block_end();
      box.end[1]   = data.geometry.block_height;
      // no gap between the block and the lower wall if the block moves upwards
      if(box.motion == IncNS::ImmersedObstacleApplication::MotionType::Translation)
        box.begin[1] = -std::abs(box.amplitude);
      if constexpr(dim == 3)
        box.end[2] = data.geometry.depth;
      box.direction[1] = 1.0;
      box.center[0]    = 0.5 * (box.begin[0] + box.end[0]);

      field_functions->immersed_obstacle =
        std::make_shared<IncNS::ImmersedObstacleApplication::BoxObstacle<dim>>(
          data.obstacle_type == ChannelWithObstacle::ObstacleType::Mask ?
            IncNS::ImmersedObstacleType::Mask :
            IncNS::ImmersedObstacleType::SeedPoints,
          box,
          this->mpi_comm);
    }
  }

  std::shared_ptr<IncNS::PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    IncNS::PostProcessorData<dim> pp_data;

    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = 0.0;
    pp_data.output_data.time_control_data.trigger_interval = data.end_time / 20.0;
    pp_data.output_data.directory          = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename           = this->output_parameters.filename + "_fluid";
    pp_data.output_data.write_boundary_IDs = true;
    pp_data.output_data.write_divergence   = true;
    pp_data.output_data.write_processor_id = true;
    pp_data.output_data.write_higher_order = data.element_type == ElementType::Hypercube;
    pp_data.output_data.degree             = this->param.degree_u;

    IncNS::ImmersedObstacleApplication::MyPostProcessorData<dim> my_pp_data;
    my_pp_data.pp_data        = pp_data;
    my_pp_data.geometry       = data.geometry;
    my_pp_data.directory      = this->output_parameters.directory;
    my_pp_data.name           = this->output_parameters.filename;
    my_pp_data.end_time       = data.end_time;
    my_pp_data.write_solution = true;

    return std::make_shared<IncNS::ImmersedObstacleApplication::MyPostProcessor<dim, Number>>(
      my_pp_data, this->mpi_comm);
  }

  void
  set_parameters_ale_poisson() final
  {
    using namespace Poisson;

    Parameters & param = this->ale_poisson_param;

    param.right_hand_side        = false;
    param.spatial_discretization = SpatialDiscretization::CG;
    param.degree                 = this->param.mapping_degree;

    param.solver_data         = SolverData(1e4, data.abs_tol, data.rel_tol, LinearSolver::CG, 100);
    param.preconditioner      = Preconditioner::Multigrid;
    param.multigrid_data.type = MultigridType::phMG;
    param.multigrid_data.smoother_data.smoother        = MultigridSmoother::Chebyshev;
    param.multigrid_data.coarse_problem.solver         = MultigridCoarseGridSolver::CG;
    param.multigrid_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::AMG;
  }

  void
  set_boundary_descriptor_ale_poisson() final
  {
    using namespace ChannelWithObstacle;

    std::shared_ptr<Poisson::BoundaryDescriptor<1, dim>> boundary_descriptor =
      this->ale_poisson_boundary_descriptor;

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
                                                                                  pair;
    typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

    boundary_descriptor->dirichlet_cached_bc.insert(BOUNDARY_ID_FSI);

    for(auto const id : get_fixed_boundaries())
    {
      boundary_descriptor->dirichlet_bc.insert(
        pair(id, new dealii::Functions::ZeroFunction<dim>(dim)));
      boundary_descriptor->dirichlet_bc_component_mask.insert(
        pair_mask(id, dealii::ComponentMask()));
    }
  }

  // boundaries of the mesh of the fluid that do not move
  std::vector<dealii::types::boundary_id>
  get_fixed_boundaries() const
  {
    std::vector<dealii::types::boundary_id> ids = get_rigid_walls();
    ids.push_back(ChannelWithObstacle::BOUNDARY_ID_INLET);
    ids.push_back(ChannelWithObstacle::BOUNDARY_ID_OUTLET);
    return ids;
  }

  void
  set_field_functions_ale_poisson() final
  {
    std::shared_ptr<Poisson::FieldFunctions<dim>> field_functions =
      this->ale_poisson_field_functions;

    field_functions->initial_solution.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  void
  set_parameters_ale_elasticity() final
  {
    using namespace Structure;

    Parameters & param = this->ale_elasticity_param;

    param.problem_type         = ProblemType::Steady;
    param.body_force           = false;
    param.pull_back_body_force = false;
    param.large_deformation    = false;
    param.pull_back_traction   = false;

    param.degree = this->param.mapping_degree;

    param.newton_solver_data  = Newton::SolverData(1e4, data.abs_tol, data.rel_tol);
    param.solver_data         = SolverData(1e4, data.abs_tol, data.rel_tol, LinearSolver::CG, 100);
    param.preconditioner      = Preconditioner::Multigrid;
    param.multigrid_data.type = MultigridType::phMG;
    param.multigrid_data.coarse_problem.solver         = MultigridCoarseGridSolver::CG;
    param.multigrid_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::AMG;
  }

  void
  set_boundary_descriptor_ale_elasticity() final
  {
    using namespace ChannelWithObstacle;

    std::shared_ptr<Structure::BoundaryDescriptor<dim>> boundary_descriptor =
      this->ale_elasticity_boundary_descriptor;

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
                                                                                  pair;
    typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

    boundary_descriptor->dirichlet_cached_bc.insert(BOUNDARY_ID_FSI);

    for(auto const id : get_fixed_boundaries())
    {
      boundary_descriptor->dirichlet_bc.insert(
        pair(id, new dealii::Functions::ZeroFunction<dim>(dim)));
      boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
        pair(id, new dealii::Functions::ZeroFunction<dim>(dim)));
      boundary_descriptor->dirichlet_bc_component_mask.insert(
        pair_mask(id, dealii::ComponentMask()));
    }
  }

  void
  set_material_descriptor_ale_elasticity() final
  {
    using namespace Structure;

    typedef std::pair<dealii::types::material_id, std::shared_ptr<MaterialData>> Pair;

    this->ale_elasticity_material_descriptor->insert(
      Pair(0,
           new StVenantKirchhoffData<dim>(MaterialType::StVenantKirchhoff,
                                          1.0 /* youngs_modulus */,
                                          0.3 /* poissons_ratio */,
                                          Type2D::PlaneStrain)));
  }

  void
  set_field_functions_ale_elasticity() final
  {
    std::shared_ptr<Structure::FieldFunctions<dim>> field_functions =
      this->ale_elasticity_field_functions;

    field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_displacement.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_velocity.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  ChannelWithObstacle::Data<dim> data;

  IncNS::TemporalDiscretization temporal_discretization =
    IncNS::TemporalDiscretization::BDFCoupledSolution;
  IncNS::TreatmentOfConvectiveTerm treatment_of_convective_term =
    IncNS::TreatmentOfConvectiveTerm::Explicit;
  unsigned int order_time_integrator = 2;
  // Order 2 is less robust for moving obstacles and not more accurate.
  unsigned int            order_extrapolation_pressure       = 1;
  unsigned int            n_iterations_divergence_correction = 0;
  IncNS::MeshMovementType mesh_movement_type                 = IncNS::MeshMovementType::Poisson;
  bool                    apply_leray_projection             = true;

  // The GPU requires the preconditioner PointJacobi.
  MultigridSmoother      smoother                = MultigridSmoother::Jacobi;
  PreconditionerSmoother smoother_preconditioner = PreconditionerSmoother::BlockJacobi;
  unsigned int           smoother_iterations     = 2;
};
} // namespace FluidFSI

namespace StructureFSI
{
template<int dim, typename Number>
class Application : public StructureFSI::ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : StructureFSI::ApplicationBase<dim, Number>(input_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    data.add_parameters(prm);

    // clang-format off
    prm.enter_subsection("Structure");
    {
      prm.add_parameter("GenAlphaType",   gen_alpha_type,  "Type of the generalized-alpha method.");
      prm.add_parameter("SpectralRadius", spectral_radius, "Spectral radius of the generalized-alpha method.", dealii::Patterns::Double(0.0, 1.0));
    }
    prm.leave_subsection();
    // clang-format on
  }

private:
  void
  set_parameters() final
  {
    using namespace Structure;

    Parameters & param = this->param;

    param.problem_type         = ProblemType::Unsteady;
    param.body_force           = false;
    param.pull_back_body_force = false;
    param.large_deformation    = true;
    param.pull_back_traction   = true;

    param.density = data.density_structure;

    param.start_time                     = 0.0;
    param.end_time                       = data.end_time;
    param.time_step_size                 = data.time_step_size;
    param.gen_alpha_type                 = gen_alpha_type;
    param.spectral_radius                = spectral_radius;
    param.solver_info_data.interval_time = data.end_time / 10.0;

    param.grid.triangulation_type = data.element_type == ElementType::Hypercube ?
                                      TriangulationType::Distributed :
                                      TriangulationType::FullyDistributed;
    param.grid.element_type       = data.element_type;
    if(data.element_type != ElementType::Hypercube)
      param.grid.create_coarse_triangulations = true;
    param.mapping_degree              = 1;
    param.mapping_degree_coarse_grids = param.mapping_degree;

    param.newton_solver_data = Newton::SolverData(1e4, data.abs_tol_structure, data.rel_tol);
    param.solver_data =
      SolverData(1e4, data.abs_tol_structure, data.rel_tol, LinearSolver::CG, 100);
    param.preconditioner                               = Preconditioner::Multigrid;
    param.multigrid_data.type                          = MultigridType::phMG;
    param.multigrid_data.coarse_problem.solver         = MultigridCoarseGridSolver::CG;
    param.multigrid_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::AMG;
    param.update_preconditioner                        = false;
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

        auto const & geometry = data.geometry;

        dealii::Point<dim> p1, p2;
        p1[1] = geometry.height;
        p2[0] = geometry.length();
        p2[1] = geometry.height + data.wall_thickness;

        std::vector<unsigned int> repetitions = {
          static_cast<unsigned int>(std::ceil(geometry.length() / (1.5 * data.wall_thickness))),
          data.element_type == ElementType::Mixed ? 2u : 1u};
        if constexpr(dim == 3)
        {
          p2[2] = geometry.depth;
          repetitions.push_back(4);
        }

        create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, data.element_type);

        double const tol = 1.e-8 * geometry.height;
        for(auto const & cell : tria.cell_iterators())
          for(auto const & face : cell->face_iterators())
            if(face->at_boundary())
            {
              dealii::Point<dim> const center = face->center();
              if(std::abs(center[1] - p1[1]) < tol)
                face->set_boundary_id(ChannelWithObstacle::BOUNDARY_ID_FSI);
              else if(std::abs(center[1] - p2[1]) < tol)
                face->set_boundary_id(ChannelWithObstacle::BOUNDARY_ID_OUTER);
              else
                face->set_boundary_id(ChannelWithObstacle::BOUNDARY_ID_CLAMPED);
            }

        tria.refine_global(global_refinements);
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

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
    using namespace ChannelWithObstacle;

    std::shared_ptr<Structure::BoundaryDescriptor<dim>> boundary_descriptor =
      this->boundary_descriptor;

    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
                                                                                  pair;
    typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

    // clamped
    boundary_descriptor->dirichlet_bc.insert(
      pair(BOUNDARY_ID_CLAMPED, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_initial_acceleration.insert(
      pair(BOUNDARY_ID_CLAMPED, new dealii::Functions::ZeroFunction<dim>(dim)));
    boundary_descriptor->dirichlet_bc_component_mask.insert(
      pair_mask(BOUNDARY_ID_CLAMPED, dealii::ComponentMask()));

    // outer surface
    boundary_descriptor->neumann_bc.insert(
      pair(BOUNDARY_ID_OUTER, new dealii::Functions::ZeroFunction<dim>(dim)));

    // fluid-structure interface
    boundary_descriptor->neumann_cached_bc.insert(BOUNDARY_ID_FSI);
  }

  void
  set_material_descriptor() final
  {
    using namespace Structure;

    typedef std::pair<dealii::types::material_id, std::shared_ptr<MaterialData>> Pair;

    this->material_descriptor->insert(
      Pair(0,
           new StVenantKirchhoffData<dim>(MaterialType::StVenantKirchhoff,
                                          data.youngs_modulus,
                                          data.poissons_ratio,
                                          Type2D::PlaneStrain)));
  }

  void
  set_field_functions() final
  {
    std::shared_ptr<Structure::FieldFunctions<dim>> field_functions = this->field_functions;

    field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_displacement.reset(new dealii::Functions::ZeroFunction<dim>(dim));
    field_functions->initial_velocity.reset(new dealii::Functions::ZeroFunction<dim>(dim));
  }

  std::shared_ptr<Structure::PostProcessor<dim, Number>>
  create_postprocessor() final
  {
    using namespace Structure;

    PostProcessorData<dim> pp_data;

    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = 0.0;
    pp_data.output_data.time_control_data.trigger_interval = data.end_time / 20.0;
    pp_data.output_data.directory          = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename           = this->output_parameters.filename + "_structure";
    pp_data.output_data.write_higher_order = data.element_type == ElementType::Hypercube;
    pp_data.output_data.degree             = this->param.degree;

    return std::make_shared<ChannelWithObstacle::PostProcessorWall<dim, Number>>(
      pp_data,
      this->output_parameters.directory + this->output_parameters.filename + "_wall.csv",
      this->mpi_comm);
  }

  ChannelWithObstacle::Data<dim> data;

  GenAlphaType gen_alpha_type  = GenAlphaType::GenAlpha;
  double       spectral_radius = 0.0;
};

} // namespace StructureFSI

namespace FSI
{
template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
  {
    this->structure = std::make_shared<StructureFSI::Application<dim, Number>>(input_file, comm);
    this->fluid     = std::make_shared<FluidFSI::Application<dim, Number>>(input_file, comm);
  }
};
} // namespace FSI

} // namespace ExaDG

#include <exadg/fluid_structure_interaction/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_FLUID_STRUCTURE_INTERACTION_IMMERSED_OBSTACLE_APPLICATION_H_ */
