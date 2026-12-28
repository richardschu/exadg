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

#ifndef APPLICATIONS_INCOMPRESSIBLE_FLOW_WITH_TRANSPORT_VERTICAL_SLOT_APPLICATION_H_
#define APPLICATIONS_INCOMPRESSIBLE_FLOW_WITH_TRANSPORT_VERTICAL_SLOT_APPLICATION_H_

/*
 * Natural convection in a vertical slot with an oscillating temperature,
 * an analytical solution of the Boussinesq equations.
 *
 * The domain is (-L/2,L/2) x (0,L)^{dim-1} with gravity in negative
 * y-direction. The temperature is linear in space and the vertical velocity is
 * cubic in x,
 *   T(x,y,t) = T_ref + delta_T (x/L + s y/L) cos(omega t),
 *   u_2(x,t) = U x (L^2/4 - x^2) cos(omega t),
 *   U = g beta delta_T / (6 nu L),
 * where s is the stratification. The viscous term balances the horizontal
 * temperature difference, and the pressure
 *   p(y,t) = g beta delta_T s y^2 / (2 L) cos(omega t)
 * balances the vertical one. The right-hand sides are the time derivatives, and
 * the vertical transport u_2 dT/dy in the equation of the temperature.
 *
 * The spatial discretization is exact for velocities of degree 3, such that the
 * errors are the ones of the time integration and do not depend on the mesh.
 */

// ExaDG
#include <exadg/grid/hyper_rectangle.h>

namespace ExaDG
{
namespace FTI
{
struct SlotData
{
  void
  add_parameters(dealii::ParameterHandler & prm)
  {
    // clang-format off
    prm.enter_subsection("Application");
    {
      prm.add_parameter("ElementType",    element_type,    "Element type: Hypercube, Simplex, or Mixed.");
      prm.add_parameter("EndTime",        end_time,        "End time.",                                             dealii::Patterns::Double(0.0));
      prm.add_parameter("TimeStepSize",   time_step_size,  "Time step size.",                                       dealii::Patterns::Double(0.0));
      prm.add_parameter("Stratification", stratification,  "Vertical relative to horizontal temperature gradient.", dealii::Patterns::Double());
      prm.add_parameter("WriteRestart",   write_restart,   "Write restart files after 80% of the simulation time.", dealii::Patterns::Bool());
      prm.add_parameter("ReadRestart",    read_restart,    "Is this a restarted simulation?",                       dealii::Patterns::Bool());
      prm.add_parameter("RestartIdenticalDiscretization", restart_identical_discretization, "Is the discretization the same as in the restart files?", dealii::Patterns::Bool());
    }
    prm.leave_subsection();
    // clang-format on
  }

  double
  velocity(double const x, double const t) const
  {
    return amplitude() * x * (0.25 * L * L - x * x) * std::cos(omega * t);
  }

  double
  velocity_time_derivative(double const x, double const t) const
  {
    return -omega * amplitude() * x * (0.25 * L * L - x * x) * std::sin(omega * t);
  }

  double
  pressure(double const y, double const t) const
  {
    return g * beta * delta_T * stratification * y * y / (2.0 * L) * std::cos(omega * t);
  }

  double
  temperature(double const x, double const y, double const t) const
  {
    return T_ref + delta_T * (x + stratification * y) / L * std::cos(omega * t);
  }

  double
  source_temperature(double const x, double const y, double const t) const
  {
    return -omega * delta_T * (x + stratification * y) / L * std::sin(omega * t) +
           velocity(x, t) * delta_T * stratification / L * std::cos(omega * t);
  }

  void
  set_restart_data(RestartData &       restart_data,
                   std::string const & directory,
                   std::string const & filename) const
  {
    restart_data.write_restart                  = write_restart;
    restart_data.interval_time                  = 0.8 * end_time;
    restart_data.directory                      = directory;
    restart_data.directory_coarse_triangulation = directory;
    restart_data.filename                       = filename;
    restart_data.discretization_identical       = restart_identical_discretization;
  }

  double const L                   = 1.0;
  double const T_ref               = 300.0;
  double const delta_T             = 1.0;
  double const g                   = 10.0;
  double const beta                = 0.1;
  double const omega               = dealii::numbers::PI;
  double const viscosity           = 0.1;
  double const thermal_diffusivity = 0.1;

  double end_time       = 0.5;
  double time_step_size = 0.02;
  double stratification = 0.5;

  // absolute tolerance, since the solution is close to zero at certain times
  double const abs_tol = 1.e-12;
  double const rel_tol = 1.e-10;

  ElementType element_type = ElementType::Hypercube;

  bool write_restart                    = false;
  bool read_restart                     = false;
  bool restart_identical_discretization = true;

private:
  double
  amplitude() const
  {
    return g * beta * delta_T / (6.0 * viscosity * L);
  }
};

template<int dim>
class SolutionVelocity : public dealii::Function<dim>
{
public:
  SolutionVelocity(SlotData const & data) : dealii::Function<dim>(dim, 0.0), data(data)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    return component == 1 ? data.velocity(p[0], this->get_time()) : 0.0;
  }

private:
  SlotData const data;
};

template<int dim>
class SolutionPressure : public dealii::Function<dim>
{
public:
  SolutionPressure(SlotData const & data) : dealii::Function<dim>(1, 0.0), data(data)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /* component */) const final
  {
    return data.pressure(p[1], this->get_time());
  }

private:
  SlotData const data;
};

template<int dim>
class RightHandSideVelocity : public dealii::Function<dim>
{
public:
  RightHandSideVelocity(SlotData const & data) : dealii::Function<dim>(dim, 0.0), data(data)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    return component == 1 ? data.velocity_time_derivative(p[0], this->get_time()) : 0.0;
  }

private:
  SlotData const data;
};

template<int dim>
class SolutionTemperature : public dealii::Function<dim>
{
public:
  SolutionTemperature(SlotData const & data) : dealii::Function<dim>(1, 0.0), data(data)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /* component */) const final
  {
    return data.temperature(p[0], p[1], this->get_time());
  }

private:
  SlotData const data;
};

template<int dim>
class RightHandSideTemperature : public dealii::Function<dim>
{
public:
  RightHandSideTemperature(SlotData const & data) : dealii::Function<dim>(1, 0.0), data(data)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /* component */) const final
  {
    return data.source_temperature(p[0], p[1], this->get_time());
  }

private:
  SlotData const data;
};

template<int dim, typename Number>
class Fluid : public FluidBase<dim, Number>
{
public:
  Fluid(std::string parameter_file, MPI_Comm const & comm)
    : FluidBase<dim, Number>(parameter_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler &       prm,
                 std::vector<std::string> const & subsection_names) final
  {
    FluidBase<dim, Number>::add_parameters(prm, subsection_names);

    data.add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("TemporalDiscretizationFluid",
                        temporal_discretization,
                        "Temporal discretization of the incompressible Navier-Stokes equations.");
    }
    prm.leave_subsection();
  }

private:
  void
  set_parameters() final
  {
    using namespace IncNS;

    // MATHEMATICAL MODEL
    this->param.problem_type                 = ProblemType::Unsteady;
    this->param.equation_type                = EquationType::NavierStokes;
    this->param.formulation_viscous_term     = FormulationViscousTerm::LaplaceFormulation;
    this->param.formulation_convective_term  = FormulationConvectiveTerm::DivergenceFormulation;
    this->param.right_hand_side              = true;
    this->param.boussinesq_term              = true;
    this->param.boussinesq_dynamic_part_only = true;

    // PHYSICAL QUANTITIES
    this->param.start_time                    = 0.0;
    this->param.end_time                      = data.end_time;
    this->param.viscosity                     = data.viscosity;
    this->param.thermal_expansion_coefficient = data.beta;
    this->param.reference_temperature         = data.T_ref;

    // TEMPORAL DISCRETIZATION
    this->param.solver_type                   = SolverType::Unsteady;
    this->param.temporal_discretization       = temporal_discretization;
    this->param.treatment_of_convective_term  = TreatmentOfConvectiveTerm::Explicit;
    this->param.order_time_integrator         = 2;
    this->param.start_with_low_order          = not data.read_restart;
    this->param.calculation_of_time_step_size = TimeStepCalculation::UserSpecified;
    this->param.time_step_size                = data.time_step_size;

    // output of solver information
    this->param.solver_info_data.interval_time = data.end_time;

    // restart
    this->param.restarted_simulation = data.read_restart;
    data.set_restart_data(this->param.restart_data,
                          this->output_parameters.directory,
                          this->output_parameters.filename + "_restart_fluid");

    // SPATIAL DISCRETIZATION
    this->param.grid.triangulation_type = data.element_type == ElementType::Hypercube ?
                                            TriangulationType::Distributed :
                                            TriangulationType::FullyDistributed;
    this->param.grid.element_type       = data.element_type;
    if(data.element_type != ElementType::Hypercube)
      this->param.grid.create_coarse_triangulations = true;
    this->param.mapping_degree              = 1;
    this->param.mapping_degree_coarse_grids = this->param.mapping_degree;
    this->param.degree_p                    = DegreePressure::MixedOrder;

    // convective term
    this->param.upwind_factor = 0.5;

    // viscous term
    this->param.IP_formulation_viscous = InteriorPenaltyFormulation::SIPG;

    // pressure level is undefined
    this->param.adjust_pressure_level = AdjustPressureLevel::ApplyAnalyticalMeanValue;

    // div-div and continuity penalty
    this->param.use_divergence_penalty                     = true;
    this->param.divergence_penalty_factor                  = 1.0e0;
    this->param.use_continuity_penalty                     = true;
    this->param.continuity_penalty_factor                  = this->param.divergence_penalty_factor;
    this->param.continuity_penalty_components              = ContinuityPenaltyComponents::Normal;
    this->param.continuity_penalty_use_boundary_data       = true;
    this->param.apply_penalty_terms_in_postprocessing_step = false;

    // PROJECTION METHODS

    // pressure Poisson equation
    this->param.solver_data_pressure_poisson =
      SolverData(1000, data.abs_tol, data.rel_tol, LinearSolver::CG, 100);
    this->param.preconditioner_pressure_poisson      = PreconditionerPressurePoisson::Multigrid;
    this->param.multigrid_data_pressure_poisson.type = MultigridType::cphMG;
    this->param.multigrid_data_pressure_poisson.smoother_data.smoother =
      MultigridSmoother::Chebyshev;
    this->param.multigrid_data_pressure_poisson.smoother_data.preconditioner =
      PreconditionerSmoother::PointJacobi;
    this->param.multigrid_data_pressure_poisson.coarse_problem.solver =
      MultigridCoarseGridSolver::CG;
    this->param.multigrid_data_pressure_poisson.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;

    // projection step
    this->param.solver_data_projection =
      SolverData(1000, data.abs_tol, data.rel_tol, LinearSolver::CG);
    this->param.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;

    // HIGH-ORDER DUAL SPLITTING SCHEME
    this->param.order_extrapolation_pressure_nbc = 2;

    // PRESSURE-CORRECTION SCHEME
    this->param.order_pressure_extrapolation = 1;
    this->param.rotational_formulation       = true;

    // momentum step
    this->param.newton_solver_data_momentum = Newton::SolverData(100, data.abs_tol, data.rel_tol);
    this->param.solver_data_momentum =
      SolverData(1000, data.abs_tol, data.rel_tol, LinearSolver::FGMRES, 100);
    this->param.preconditioner_momentum = MomentumPreconditioner::InverseMassMatrix;

    // COUPLED NAVIER-STOKES SOLVER
    this->param.newton_solver_data_coupled = Newton::SolverData(100, data.abs_tol, data.rel_tol);
    this->param.solver_data_coupled =
      SolverData(1000, data.abs_tol, data.rel_tol, LinearSolver::FGMRES, 100);
    this->param.preconditioner_coupled                 = PreconditionerCoupled::BlockTriangular;
    this->param.preconditioner_velocity_block          = MomentumPreconditioner::Multigrid;
    this->param.multigrid_operator_type_velocity_block = MultigridOperatorType::ReactionDiffusion;
    this->param.multigrid_data_velocity_block = this->param.multigrid_data_pressure_poisson;
    this->param.preconditioner_pressure_block = SchurComplementPreconditioner::CahouetChabard;
    this->param.multigrid_data_pressure_block = this->param.multigrid_data_pressure_poisson;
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

        dealii::Point<dim> p1, p2;
        p1[0] = -0.5 * data.L;
        p2[0] = 0.5 * data.L;
        for(unsigned int d = 1; d < dim; ++d)
          p2[d] = data.L;

        // four layers in the last direction contain all types of cells in 3d
        std::vector<unsigned int> repetitions(dim, 2);
        if(data.element_type == ElementType::Mixed and dim == 3)
          repetitions[dim - 1] = 4;

        create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, data.element_type);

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
    this->boundary_descriptor->velocity->dirichlet_bc.insert(
      {0, std::make_shared<SolutionVelocity<dim>>(data)});
    this->boundary_descriptor->pressure->neumann_bc.insert(0);
  }

  void
  set_field_functions() final
  {
    this->field_functions->initial_solution_velocity =
      std::make_shared<SolutionVelocity<dim>>(data);
    this->field_functions->initial_solution_pressure =
      std::make_shared<SolutionPressure<dim>>(data);
    this->field_functions->analytical_solution_pressure =
      std::make_shared<SolutionPressure<dim>>(data);
    this->field_functions->right_hand_side = std::make_shared<RightHandSideVelocity<dim>>(data);

    std::vector<double> gravity(dim, 0.0);
    gravity[1] = -data.g;
    this->field_functions->gravitational_force =
      std::make_shared<dealii::Functions::ConstantFunction<dim>>(gravity);
  }

  std::shared_ptr<IncNS::PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    IncNS::PostProcessorData<dim> pp_data;

    // write output for visualization of results
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.trigger_interval = data.end_time / 10.0;
    pp_data.output_data.directory = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename  = this->output_parameters.filename;
    pp_data.output_data.degree    = this->param.degree_u;

    // errors in the absolute L2 norm at the end of the simulation
    pp_data.error_data_u.time_control_data.is_active        = true;
    pp_data.error_data_u.time_control_data.start_time       = data.end_time;
    pp_data.error_data_u.time_control_data.trigger_interval = data.end_time;
    pp_data.error_data_u.analytical_solution       = std::make_shared<SolutionVelocity<dim>>(data);
    pp_data.error_data_u.calculate_relative_errors = false;
    pp_data.error_data_u.name                      = "velocity";

    pp_data.error_data_p.time_control_data         = pp_data.error_data_u.time_control_data;
    pp_data.error_data_p.analytical_solution       = std::make_shared<SolutionPressure<dim>>(data);
    pp_data.error_data_p.calculate_relative_errors = false;
    pp_data.error_data_p.name                      = "pressure";

    return std::make_shared<IncNS::PostProcessor<dim, Number>>(pp_data, this->mpi_comm);
  }

  SlotData data;

  IncNS::TemporalDiscretization temporal_discretization =
    IncNS::TemporalDiscretization::BDFDualSplitting;
};

template<int dim, typename Number>
class Scalar : public ScalarBase<dim, Number>
{
public:
  Scalar(std::string parameter_file, MPI_Comm const & comm)
    : ScalarBase<dim, Number>(parameter_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler &       prm,
                 std::vector<std::string> const & subsection_names) final
  {
    ScalarBase<dim, Number>::add_parameters(prm, subsection_names);

    data.add_parameters(prm);
  }

private:
  void
  set_parameters() final
  {
    using namespace ConvDiff;

    // MATHEMATICAL MODEL
    this->param.problem_type                = ProblemType::Unsteady;
    this->param.equation_type               = EquationType::ConvectionDiffusion;
    this->param.formulation_convective_term = FormulationConvectiveTerm::ConvectiveFormulation;
    this->param.analytical_velocity_field   = false;
    this->param.right_hand_side             = true;

    // PHYSICAL QUANTITIES
    this->param.start_time  = 0.0;
    this->param.end_time    = data.end_time;
    this->param.diffusivity = data.thermal_diffusivity;

    // TEMPORAL DISCRETIZATION
    this->param.temporal_discretization       = TemporalDiscretization::BDF;
    this->param.treatment_of_convective_term  = TreatmentOfConvectiveTerm::Explicit;
    this->param.order_time_integrator         = 2;
    this->param.start_with_low_order          = not data.read_restart;
    this->param.calculation_of_time_step_size = TimeStepCalculation::UserSpecified;
    this->param.time_step_size                = data.time_step_size;

    // output of solver information
    this->param.solver_info_data.interval_time = data.end_time;

    // restart
    this->param.restarted_simulation = data.read_restart;
    data.set_restart_data(this->param.restart_data,
                          this->output_parameters.directory,
                          this->output_parameters.filename + "_restart_scalar");

    // SPATIAL DISCRETIZATION
    this->param.grid.triangulation_type = data.element_type == ElementType::Hypercube ?
                                            TriangulationType::Distributed :
                                            TriangulationType::FullyDistributed;
    this->param.grid.element_type       = data.element_type;
    if(data.element_type != ElementType::Hypercube)
      this->param.grid.create_coarse_triangulations = true;
    this->param.mapping_degree              = 1;
    this->param.mapping_degree_coarse_grids = this->param.mapping_degree;

    // convective term
    this->param.numerical_flux_convective_operator =
      NumericalFluxConvectiveOperator::LaxFriedrichsFlux;

    // viscous term
    this->param.IP_factor = 1.0;

    // SOLVER
    this->param.solver_data = SolverData(1000, data.abs_tol, data.rel_tol, LinearSolver::CG, 100);
    this->param.preconditioner                       = Preconditioner::Multigrid;
    this->param.multigrid_data.type                  = MultigridType::phMG;
    this->param.multigrid_data.coarse_problem.solver = MultigridCoarseGridSolver::CG;
    this->param.multigrid_data.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::AMG;
    this->param.mg_operator_type = MultigridOperatorType::ReactionDiffusion;
  }

  void
  set_boundary_descriptor() final
  {
    this->boundary_descriptor->dirichlet_bc.insert(
      {0, std::make_shared<SolutionTemperature<dim>>(data)});
  }

  void
  set_field_functions() final
  {
    this->field_functions->initial_solution = std::make_shared<SolutionTemperature<dim>>(data);
    this->field_functions->right_hand_side  = std::make_shared<RightHandSideTemperature<dim>>(data);
    this->field_functions->velocity = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  }

  std::shared_ptr<ConvDiff::PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    ConvDiff::PostProcessorData<dim> pp_data;

    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.trigger_interval = data.end_time / 10.0;
    pp_data.output_data.directory = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename  = this->output_parameters.filename;
    pp_data.output_data.degree    = this->param.degree;

    pp_data.error_data.time_control_data.is_active        = true;
    pp_data.error_data.time_control_data.start_time       = data.end_time;
    pp_data.error_data.time_control_data.trigger_interval = data.end_time;
    pp_data.error_data.analytical_solution       = std::make_shared<SolutionTemperature<dim>>(data);
    pp_data.error_data.calculate_relative_errors = false;
    pp_data.error_data.name                      = "temperature";

    return std::make_shared<ConvDiff::PostProcessor<dim, Number>>(pp_data, this->mpi_comm);
  }

  SlotData data;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
    this->fluid = std::make_shared<Fluid<dim, Number>>(input_file, comm);

    this->scalars.resize(1);
    this->scalars[0] = std::make_shared<Scalar<dim, Number>>(input_file, comm);
  }
};

} // namespace FTI

} // namespace ExaDG

#include <exadg/incompressible_flow_with_transport/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_INCOMPRESSIBLE_FLOW_WITH_TRANSPORT_VERTICAL_SLOT_APPLICATION_H_ */
