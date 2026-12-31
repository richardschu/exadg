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

#ifndef EXADG_TESTS_GPU_INCOMPRESSIBLE_NAVIER_STOKES_H_
#define EXADG_TESTS_GPU_INCOMPRESSIBLE_NAVIER_STOKES_H_

/*
 * Tools for the tests that compare the incompressible Navier-Stokes solver on the device (GPU, or
 * CPU if deal.II is not compiled for a GPU) with the one on the CPU on a mesh with curved cells,
 * hanging nodes, and periodic boundaries, on simplices, and on mixed meshes, and for H(div)
 * elements.
 *   1. test_operators(): Operators of the momentum equation and the projection step, their
 *      diagonals, the inverse mass preconditioner, and vertex patches for H(div) elements.
 *   2. test_solve(): Solution after a few time steps.
 */

// C/C++
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/grid/mapping_deformation_function.h>
#include <exadg/incompressible_navier_stokes/device/velocity_operators.h>
#include <exadg/incompressible_navier_stokes/driver.h>
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor_base.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_dual_splitting.h>
#include <exadg/incompressible_navier_stokes/user_interface/application_base.h>
#include <exadg/matrix_free/portable/mass_operator.h>
#include <exadg/solvers_and_preconditioners/portable/patch_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz_preconditioner.h>

namespace ExaDG
{
namespace
{
using namespace IncNS;

/**
 * Smooth function with an amplitude of the order of 1.
 */
template<int dim>
class Wave : public dealii::Function<dim>
{
public:
  Wave(unsigned int const n_components, double const phase, double const scaling = 1.0)
    : dealii::Function<dim>(n_components), phase(phase), scaling(scaling)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    double const z = dim == 3 ? p[dim - 1] : 0.0;
    return scaling * std::sin(2.0 * dealii::numbers::PI * p[0] + phase + component) *
           std::cos(1.5 * p[1] + 0.7 * z + phase + component + this->get_time());
  }

private:
  double const phase, scaling;
};

/**
 * Displacement of the mesh that is periodic in the first direction and zero at the boundaries.
 */
template<int dim>
class Displacement : public dealii::Function<dim>
{
public:
  Displacement() : dealii::Function<dim>(dim)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    double result = 0.04 * std::sin(2.0 * dealii::numbers::PI * p[0] + component) *
                    std::sin(20.0 * this->get_time() + 0.3);
    for(unsigned int d = 1; d < dim; ++d)
      result *= 4.0 * p[d] * (1.0 - p[d]);
    return result;
  }
};

enum class Obstacle
{
  None,
  Mask,
  SeedPoints
};

/**
 * Circle or sphere that moves in the first direction and rotates.
 */
template<int dim>
class MovingSphere : public ImmersedObstacle<dim>
{
public:
  MovingSphere(ImmersedObstacleType const type, double const radius) : type(type), radius(radius)
  {
  }

  ImmersedObstacleType
  get_type() const final
  {
    return type;
  }

  bool
  is_time_dependent() const final
  {
    return true;
  }

  double
  get_coefficient(dealii::Point<dim> const & p, double const time) const final
  {
    return p.distance(get_center(time)) < radius ? sigma : 0.0;
  }

  dealii::Tensor<1, dim>
  get_velocity(dealii::Point<dim> const & p, double const time) const final
  {
    dealii::Tensor<1, dim> const x = p - get_center(time);
    dealii::Tensor<1, dim>       velocity;
    velocity[0] = velocity_center - 2.0 * x[1];
    velocity[1] = 2.0 * x[0];
    return velocity;
  }

  ImmersedObstaclePoints<dim>
  get_points(double const time) const final
  {
    ImmersedObstaclePoints<dim> points;
    if(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) > 0)
      return points;

    unsigned int const n      = 8;
    double const       h      = 2.0 * radius / n;
    double const       volume = dealii::Utilities::fixed_power<dim>(h);
    for(unsigned int i = 0; i < dealii::Utilities::pow(n, dim); ++i)
    {
      dealii::Point<dim> p = get_center(time);
      for(unsigned int d = 0, index = i; d < dim; ++d, index /= n)
        p[d] += (index % n + 0.5) * h - radius;
      if(get_coefficient(p, time) > 0.0)
      {
        points.positions.push_back(p);
        points.coefficients.push_back(sigma * volume);
        points.volumes.push_back(volume);
        points.velocities.push_back(get_velocity(p, time));
      }
    }
    return points;
  }

private:
  dealii::Point<dim>
  get_center(double const time) const
  {
    dealii::Point<dim> center;
    for(unsigned int d = 0; d < dim; ++d)
      center[d] = 0.47;
    center[0] += velocity_center * time;
    return center;
  }

  ImmersedObstacleType const type;

  double const radius, sigma = 1.0e4, velocity_center = 5.0;
};

template<int dim, typename Number>
class PostProcessorTest : public PostProcessorBase<dim, Number>
{
public:
  typedef typename PostProcessorBase<dim, Number>::VectorType VectorType;

  void
  setup(SpatialOperatorBase<dim, Number> const &, bool const) final
  {
  }

  void
  do_postprocessing(VectorType const & velocity_in,
                    VectorType const & pressure_in,
                    double const,
                    types::time_step const) final
  {
    velocity = velocity_in;
    pressure = pressure_in;
  }

  VectorType velocity, pressure;
};

struct Configuration
{
  unsigned int degree = 3;

  TemporalDiscretization temporal_discretization = TemporalDiscretization::BDFDualSplitting;

  FormulationViscousTerm formulation_viscous_term = FormulationViscousTerm::LaplaceFormulation;
  PenaltyTermDivergenceFormulation penalty_formulation =
    PenaltyTermDivergenceFormulation::Symmetrized;
  bool variable_viscosity = false;
  bool implicit_viscosity = false;

  // convective term
  TreatmentOfConvectiveTerm treatment_of_convective_term = TreatmentOfConvectiveTerm::Explicit;
  FormulationConvectiveTerm formulation_convective_term =
    FormulationConvectiveTerm::DivergenceFormulation;
  TypeDirichletBCs            type_dirichlet_bc          = TypeDirichletBCs::Mirror;
  bool                        exact_linearization_upwind = false;
  bool                        use_outflow_bc             = false;
  QuadratureRuleLinearization quadrature                 = QuadratureRuleLinearization::Standard;
  LinearSolver                solver_momentum            = LinearSolver::CG;

  bool                        use_divergence_penalty = true;
  bool                        use_continuity_penalty = true;
  ContinuityPenaltyComponents continuity_components  = ContinuityPenaltyComponents::Normal;
  // otherwise part of the momentum equation
  bool separate_penalty_step = false;
  // multigrid preconditioner of the coupled solver
  bool penalty_terms_in_preconditioner = false;

  PreconditionerPressurePoisson preconditioner_pressure = PreconditionerPressurePoisson::Multigrid;
  PreconditionerProjection preconditioner_projection = PreconditionerProjection::InverseMassMatrix;
  MomentumPreconditioner   preconditioner_momentum   = MomentumPreconditioner::InverseMassMatrix;

  // smoother of the multigrid preconditioner of the momentum equation
  MultigridSmoother      smoother_momentum       = MultigridSmoother::Chebyshev;
  PreconditionerSmoother preconditioner_smoother = PreconditionerSmoother::PointJacobi;
  VertexPatchCombination patch_combination       = VertexPatchCombination::Additive;
  MultigridOperatorType  multigrid_operator_type = MultigridOperatorType::ReactionDiffusion;

  // coupled solver
  bool iterative_pressure_block = false;
  // The exact preconditioner uses vertex patches (VertexPatchSolver::Woodbury).
  double             grad_div_coefficient = 0.0;
  GradDivFormulation grad_div_formulation = GradDivFormulation::AugmentationExactPreconditioner;
  GradDivTransferCorrection grad_div_transfer_correction = GradDivTransferCorrection::None;

  bool moving_mesh    = false;
  bool only_dirichlet = false;
  // for hypercubes, meshes with other elements have no periodic boundaries
  bool periodic      = true;
  bool hanging_nodes = true;
  // also compare the vertex patches for H(div) elements in test_operators()
  bool compare_vertex_patches = false;
  // simplices or several types of cells (with p-multigrid only)
  ElementType element_type = ElementType::Hypercube;

  SpatialDiscretization spatial_discretization = SpatialDiscretization::L2;

  Obstacle obstacle = Obstacle::None;
  // the domain is the unit square or cube
  double obstacle_radius = 0.23;

  // preconditioner of the global mass solver for H(div) elements
  PreconditionerMass preconditioner_mass = PreconditionerMass::PointJacobi;

  // preconditioners that are applied on the CPU: "", "PressurePoisson", "Projection", "Momentum"
  std::vector<std::string> preconditioners_on_cpu;

  // algebraic multigrid as coarse grid solver of the pressure Poisson equation
  bool amg_coarse_solver = false;

  MixedPrecision mixed_precision_projection = MixedPrecision::Automatic;
  MixedPrecision mixed_precision_momentum   = MixedPrecision::Automatic;
  MixedPrecision mixed_precision_coupled    = MixedPrecision::Automatic;
};

template<int dim, typename Number>
class ApplicationTest : public IncNS::ApplicationBase<dim, Number>
{
public:
  ApplicationTest(Configuration const & config,
                  std::string const &   parameter_file,
                  MPI_Comm const &      mpi_comm)
    : IncNS::ApplicationBase<dim, Number>(parameter_file, mpi_comm), config(config)
  {
  }

  std::shared_ptr<PostProcessorTest<dim, Number>> postprocessor;

private:
  void
  parse_parameters() final
  {
  }

  void
  set_parameters() final
  {
    auto & param = this->param;

    param.problem_type                   = ProblemType::Unsteady;
    param.equation_type                  = EquationType::NavierStokes;
    param.formulation_viscous_term       = config.formulation_viscous_term;
    param.formulation_convective_term    = config.moving_mesh ?
                                             FormulationConvectiveTerm::ConvectiveFormulation :
                                             config.formulation_convective_term;
    param.type_dirichlet_bc_convective   = config.type_dirichlet_bc;
    param.exact_linearization_upwind     = config.exact_linearization_upwind;
    param.use_outflow_bc_convective_term = config.use_outflow_bc;
    param.right_hand_side                = true;
    param.ale_formulation                = config.moving_mesh;
    param.mesh_movement_type             = MeshMovementType::Function;
    param.start_time                     = 0.0;
    param.end_time                       = 4.0e-3;
    param.viscosity                      = 0.1;

    param.solver_type                     = SolverType::Unsteady;
    param.temporal_discretization         = config.temporal_discretization;
    param.treatment_of_convective_term    = config.treatment_of_convective_term;
    param.treatment_of_variable_viscosity = config.implicit_viscosity ?
                                              TreatmentOfVariableViscosity::Implicit :
                                              TreatmentOfVariableViscosity::Explicit;
    param.order_time_integrator           = 2;
    param.start_with_low_order            = true;
    param.calculation_of_time_step_size   = TimeStepCalculation::UserSpecified;
    param.time_step_size                  = 1.0e-3;
    param.max_velocity                    = 1.0;

    bool const is_hypercube = config.element_type == ElementType::Hypercube;
    bool const is_mixed     = config.element_type == ElementType::Mixed;

    param.grid.triangulation_type =
      is_hypercube ? TriangulationType::Distributed : TriangulationType::FullyDistributed;
    param.grid.element_type                 = config.element_type;
    param.grid.n_refine_global              = is_mixed ? 0 : 1;
    param.grid.create_coarse_triangulations = not(is_mixed);
    param.mapping_degree                    = 2;
    param.mapping_degree_coarse_grids       = 2;
    param.spatial_discretization            = config.spatial_discretization;
    param.degree_u                          = config.degree;
    param.degree_p                          = DegreePressure::MixedOrder;

    param.IP_formulation_viscous       = InteriorPenaltyFormulation::SIPG;
    param.penalty_term_div_formulation = config.penalty_formulation;

    param.use_divergence_penalty                           = config.use_divergence_penalty;
    param.use_continuity_penalty                           = config.use_continuity_penalty;
    param.continuity_penalty_components                    = config.continuity_components;
    param.continuity_penalty_use_boundary_data             = true;
    param.type_penalty_parameter                           = TypePenaltyParameter::ConvectiveTerm;
    param.apply_penalty_terms_in_postprocessing_step       = config.separate_penalty_step;
    param.include_penalty_terms_in_velocity_preconditioner = config.penalty_terms_in_preconditioner;

    if(config.variable_viscosity)
    {
      auto & model    = param.generalized_newtonian_model_data;
      model.is_active = true;
      model.generalized_newtonian_model =
        GeneralizedNewtonianViscosityModel::GeneralizedCarreauYasuda;
      model.viscosity_margin = 0.3;
      model.kappa            = 1.0;
      model.lambda           = 0.5;
      model.a                = 2.0;
      model.n                = 0.4;
    }

    if(not(is_hypercube))
    {
      param.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }

    param.inverse_mass_operator.preconditioner       = config.preconditioner_mass;
    param.inverse_mass_preconditioner.preconditioner = config.preconditioner_mass;

    // The solutions are only comparable if the errors of the solvers are small.
    SolverData const solver_data(1000, 1.e-14, 1.e-11, LinearSolver::CG, 100);

    param.solver_data_pressure_poisson    = solver_data;
    param.preconditioner_pressure_poisson = config.preconditioner_pressure;
    // also test the small levels on the GPU
    param.multigrid_data_pressure_poisson.min_unknowns_device = 0;
    param.multigrid_data_pressure_poisson.type =
      is_mixed ? MultigridType::cpMG : MultigridType::cphMG;
    param.multigrid_data_pressure_poisson.smoother_data.smoother = MultigridSmoother::Chebyshev;
    param.multigrid_data_pressure_poisson.smoother_data.preconditioner =
      PreconditionerSmoother::PointJacobi;
    param.multigrid_data_pressure_poisson.coarse_problem.solver = MultigridCoarseGridSolver::CG;
    param.multigrid_data_pressure_poisson.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::PointJacobi;
    param.multigrid_data_pressure_poisson.coarse_problem.solver_data =
      SolverData(1000, 1e-12, 1e-3);
    if(config.amg_coarse_solver)
    {
      auto & coarse_problem         = param.multigrid_data_pressure_poisson.coarse_problem;
      coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::AMG;
      coarse_problem.amg_data.ml_data.smoother_type   = "Chebyshev";
      coarse_problem.amg_data.ml_data.smoother_sweeps = 3;
      coarse_problem.amg_data.min_unknowns_device     = 0;
    }

    param.quad_rule_linearization = config.quadrature;

    // only relevant for a divergence penalty without continuity penalty
    if(not(config.use_continuity_penalty))
      param.solver_projection = SolverProjection::CG;
    param.solver_data_projection                 = solver_data;
    param.solver_data_projection.mixed_precision = config.mixed_precision_projection;

    param.preconditioner_projection        = config.preconditioner_projection;
    param.update_preconditioner_projection = true;

    param.order_extrapolation_pressure_nbc = 2;
    param.formulation_convective_term_bc   = FormulationConvectiveTerm::ConvectiveFormulation;
    param.order_pressure_extrapolation     = 1;
    param.rotational_formulation           = true;

    param.newton_solver_data_momentum          = Newton::SolverData(100, 1.e-12, 1.e-11);
    param.solver_data_momentum                 = solver_data;
    param.solver_data_momentum.linear_solver   = config.solver_momentum;
    param.solver_data_momentum.mixed_precision = config.mixed_precision_momentum;
    param.preconditioner_momentum              = config.preconditioner_momentum;
    param.update_preconditioner_momentum       = true;

    param.multigrid_operator_type_momentum               = config.multigrid_operator_type;
    param.multigrid_data_momentum                        = param.multigrid_data_pressure_poisson;
    param.multigrid_data_momentum.smoother_data.smoother = config.smoother_momentum;
    // no transfer to continuous elements
    if(config.spatial_discretization == SpatialDiscretization::HDIV)
      param.multigrid_data_momentum.type = MultigridType::phMG;
    else if(is_mixed and config.amg_coarse_solver)
      param.multigrid_data_momentum.type = MultigridType::pMG;
    if(config.smoother_momentum != MultigridSmoother::Chebyshev)
    {
      param.multigrid_data_momentum.smoother_data.iterations        = 3;
      param.multigrid_data_momentum.smoother_data.relaxation_factor = 0.6;
    }
    if(config.preconditioner_smoother != PreconditionerSmoother::PointJacobi)
    {
      auto & smoother_data                   = param.multigrid_data_momentum.smoother_data;
      smoother_data.preconditioner           = config.preconditioner_smoother;
      smoother_data.vertex_patch.combination = config.patch_combination;
      // discontinuous elements on coarser meshes are not implemented for periodic boundaries
      param.multigrid_data_momentum.type =
        is_mixed or (is_hypercube and config.periodic) ? MultigridType::pMG : MultigridType::phMG;
    }

    // consistent splitting scheme
    param.order_extrapolation_pressure_rhs = 2;
    param.apply_leray_projection           = true;

    // coupled solver
    param.newton_solver_data_coupled             = Newton::SolverData(100, 1.e-12, 1.e-10);
    param.solver_data_coupled                    = solver_data;
    param.solver_data_coupled.linear_solver      = LinearSolver::FGMRES;
    param.solver_data_coupled.mixed_precision    = config.mixed_precision_coupled;
    param.preconditioner_coupled                 = PreconditionerCoupled::BlockTriangular;
    param.update_preconditioner_coupled          = true;
    param.preconditioner_velocity_block          = config.preconditioner_momentum;
    param.multigrid_operator_type_velocity_block = config.multigrid_operator_type;
    param.multigrid_data_velocity_block          = param.multigrid_data_momentum;
    param.preconditioner_pressure_block          = SchurComplementPreconditioner::CahouetChabard;
    param.multigrid_data_pressure_block          = param.multigrid_data_pressure_poisson;
    param.iterative_solve_of_pressure_block      = config.iterative_pressure_block;
    param.solver_data_pressure_block = SolverData(1000, 1.e-12, 1.e-4, LinearSolver::CG);

    // see OperatorComparison for the other solvers
    if(config.grad_div_coefficient > 0.0 and
       config.temporal_discretization == TemporalDiscretization::BDFCoupledSolution)
    {
      param.grad_div_coefficient         = config.grad_div_coefficient;
      param.grad_div_formulation         = config.grad_div_formulation;
      param.grad_div_transfer_correction = config.grad_div_transfer_correction;
      if(config.variable_viscosity and
         (config.grad_div_formulation != GradDivFormulation::Penalty or
          config.spatial_discretization == SpatialDiscretization::HDIV))
        param.grad_div_weighting = GradDivWeighting::Viscosity;

      if(config.grad_div_formulation == GradDivFormulation::AugmentationExactPreconditioner)
      {
        auto & multigrid_data                            = param.multigrid_data_velocity_block;
        multigrid_data.smoother_data.vertex_patch.solver = VertexPatchSolver::Woodbury;
        multigrid_data.coarse_problem.solver             = MultigridCoarseGridSolver::Direct;
      }
    }
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim> &            tria,
          GridUtilities::PeriodicFacePairs<dim> & periodic_face_pairs,
          unsigned int const                      n_refine_global,
          std::vector<unsigned int> const &) {
        if(config.element_type != ElementType::Hypercube)
        {
          // no periodic boundaries and hanging nodes
          if(config.element_type == ElementType::Mixed)
          {
            dealii::Point<dim> p1, p2;
            for(unsigned int d = 0; d < dim; ++d)
              p2[d] = 1.0;
            create_subdivided_hyper_rectangle(
              tria, std::vector<unsigned int>(dim, 4), p1, p2, config.element_type, false);
          }
          else
            dealii::GridGenerator::subdivided_hyper_cube_with_simplices(tria, 2);
          for(auto const & cell : tria.cell_iterators())
            for(unsigned int const f : cell->face_indices())
              if(cell->face(f)->at_boundary())
              {
                dealii::Point<dim> const center = cell->face(f)->center();
                for(unsigned int d = 0; d < dim; ++d)
                  for(unsigned int side = 0; side < 2; ++side)
                    if(std::abs(center[d] - side) < 1.0e-10)
                      cell->face(f)->set_all_boundary_ids(2 * d + side +
                                                          ((d > 0 and center[0] > 0.5) ? 10 : 0));
              }
          tria.refine_global(n_refine_global);
          return;
        }

        // Every boundary has two cells in the direction of the first coordinate at least.
        dealii::GridGenerator::subdivided_hyper_cube(tria, 2, 0.0, 1.0, false);
        for(auto const & cell : tria.cell_iterators())
          for(unsigned int const f : cell->face_indices())
            if(cell->face(f)->at_boundary())
            {
              // Boundaries 0 and 1 are periodic. The others are divided into two parts to test all
              // types of boundary conditions in 2D.
              unsigned int id = f;
              if(f > 1)
                id += (cell->center()[0] > 0.5 ? 10 : 0);
              cell->face(f)->set_all_boundary_ids(id);
            }
        if(config.periodic)
        {
          dealii::GridTools::collect_periodic_faces(tria, 0, 1, 0, periodic_face_pairs);
          tria.add_periodicity(periodic_face_pairs);
        }
        tria.refine_global(n_refine_global);
        // hanging nodes, with the same refinement on both sides of the periodic boundary
        if(n_refine_global > 0 and config.hanging_nodes)
        {
          for(auto const & cell : tria.active_cell_iterators())
            if(cell->is_locally_owned() and cell->center()[1] > 0.5 and
               std::abs(cell->center()[0] - 0.5) < 0.25)
              cell->set_refine_flag();
          tria.execute_coarsening_and_refinement();
        }
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {});

    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 this->param.involves_h_multigrid());

    // curved cells, the moving mesh is deformed by the driver
    if(not(config.moving_mesh))
    {
      auto const deformed_mapping = std::make_shared<DeformedMappingFunction<dim, Number>>(
        mapping,
        this->param.mapping_degree,
        *grid.triangulation,
        std::make_shared<Displacement<dim>>(),
        0.0 /* time */);
      mapping = std::const_pointer_cast<dealii::Mapping<dim>>(deformed_mapping->get_mapping());
      multigrid_mappings =
        std::make_shared<MultigridMappings<dim, Number>>(deformed_mapping,
                                                         this->param.mapping_degree_coarse_grids);
    }
  }

  void
  set_boundary_descriptor() final
  {
    if(config.element_type != ElementType::Hypercube or not(config.periodic))
      for(unsigned int id = 0; id < 2; ++id)
      {
        this->boundary_descriptor->velocity->dirichlet_bc.emplace(id,
                                                                  std::make_shared<Wave<dim>>(dim,
                                                                                              1.1));
        this->boundary_descriptor->pressure->neumann_bc.insert(id);
      }

    unsigned int counter = 0;
    for(unsigned int f = 2; f < 2 * dim; ++f)
      for(unsigned int const id : {f, f + 10})
      {
        unsigned int type = config.only_dirichlet ? 0 : counter % 4;
        // The consistent splitting scheme does not support symmetry boundaries.
        if(type == 2 and
           config.temporal_discretization == TemporalDiscretization::BDFConsistentSplitting)
          type = 3;
        auto & velocity = *this->boundary_descriptor->velocity;
        auto & pressure = *this->boundary_descriptor->pressure;

        if(type == 1)
        {
          velocity.neumann_bc.emplace(id, std::make_shared<Wave<dim>>(dim, 0.4, 0.1));
          pressure.dirichlet_bc.emplace(id, std::make_shared<Wave<dim>>(1, 0.8, 0.1));
        }
        else if(type == 2)
        {
          velocity.symmetry_bc.emplace(id,
                                       std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
          pressure.neumann_bc.insert(id);
        }
        else
        {
          velocity.dirichlet_bc.emplace(
            id, std::make_shared<Wave<dim>>(dim, 1.1, type == 0 ? 0.0 : 1.0));
          pressure.neumann_bc.insert(id);
        }
        ++counter;
      }
  }

  void
  set_field_functions() final
  {
    this->field_functions->initial_solution_velocity = std::make_shared<Wave<dim>>(dim, 1.1);
    this->field_functions->initial_solution_pressure = std::make_shared<Wave<dim>>(1, 0.8);
    this->field_functions->analytical_solution_pressure =
      std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
    this->field_functions->right_hand_side = std::make_shared<Wave<dim>>(dim, 0.2);
    if(config.obstacle != Obstacle::None)
      this->field_functions->immersed_obstacle =
        std::make_shared<MovingSphere<dim>>(config.obstacle == Obstacle::Mask ?
                                              ImmersedObstacleType::Mask :
                                              ImmersedObstacleType::SeedPoints,
                                            config.obstacle_radius);
  }

  std::shared_ptr<dealii::Function<dim>>
  create_mesh_movement_function() final
  {
    return std::make_shared<Displacement<dim>>();
  }

  std::shared_ptr<IncNS::PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    postprocessor = std::make_shared<PostProcessorTest<dim, Number>>();
    return postprocessor;
  }

  Configuration const config;
};

template<int dim, typename Number>
std::shared_ptr<ApplicationTest<dim, Number>>
create_application(Configuration const & config, Device const device)
{
  // The device is selected by the input file.
  std::string const file = "incompressible_navier_stokes_test.json";
  if(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
  {
    std::ofstream stream(file);
    stream << "{\"General\": {\"Device\": \"" << (device == Device::GPU ? "GPU" : "CPU") << "\"";
    for(auto const & preconditioner : config.preconditioners_on_cpu)
      stream << ", \"PreconditionerDevice" << preconditioner << "\": \"CPU\"";
    stream << "}}" << std::endl;
  }
  MPI_Barrier(MPI_COMM_WORLD);

  return std::make_shared<ApplicationTest<dim, Number>>(config, file, MPI_COMM_WORLD);
}

/**
 * Silences the output as long as the object exists.
 */
class Silence
{
public:
  Silence() : buffer(std::cout.rdbuf(sink.rdbuf()))
  {
  }

  ~Silence()
  {
    std::cout.rdbuf(buffer);
  }

private:
  std::ostringstream sink;
  std::streambuf *   buffer;
};

template<typename VectorType>
double
relative_difference(VectorType const & reference, VectorType & result)
{
  double const norm = reference.l2_norm();
  result -= reference;
  if(std::getenv("VERBOSE") != nullptr)
  {
    double const difference = result.l2_norm();
    if(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << "    size " << reference.size() << ", norm " << norm << ", difference "
                << difference / norm << std::endl;
  }
  return (norm > 0.0 and std::isfinite(norm)) ? result.l2_norm() / norm : 1.0;
}

void
print_result(std::string const &          name,
             double const                 difference,
             double const                 tolerance,
             dealii::ConditionalOStream & pcout)
{
  bool const success = difference < tolerance;
  pcout << "  " << name << ": " << (success ? "OK" : "FAILED") << std::endl;
  if(not(success))
    pcout << "    difference " << difference << std::endl;
}

/**
 * Gives access to the operators.
 */
template<int dim, typename Number>
class OperatorTest : public OperatorDualSplitting<dim, Number>
{
public:
  using OperatorDualSplitting<dim, Number>::OperatorDualSplitting;
  using OperatorDualSplitting<dim, Number>::momentum_operator;
  using OperatorDualSplitting<dim, Number>::projection_operator;
  using OperatorDualSplitting<dim, Number>::mass_operator;
  using OperatorDualSplitting<dim, Number>::get_constraint_u;
  using OperatorDualSplitting<dim, Number>::get_quad_index_velocity_overintegration;
};

template<int dim, typename Number>
class OperatorComparison
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  OperatorComparison(std::string const &          name,
                     Configuration const &        config,
                     dealii::ConditionalOStream & pcout)
    : config(config),
      name(name + ", degree " + std::to_string(config.degree) +
           (std::is_same_v<Number, double> ? "" : ", float")),
      pcout(pcout)
  {
    Silence const silence;

    application = create_application<dim, Number>(config, Device::CPU);
    application->setup(grid, mapping, multigrid_mappings);

    // OperatorTest does not belong to the coupled solver, which is the only one with this term.
    parameters = application->get_parameters();
    if(config.grad_div_coefficient > 0.0)
    {
      parameters.grad_div_coefficient = config.grad_div_coefficient;
      parameters.grad_div_formulation = GradDivFormulation::Penalty;
      if(config.variable_viscosity and config.spatial_discretization == SpatialDiscretization::HDIV)
        parameters.grad_div_weighting = GradDivWeighting::Viscosity;
    }

    pde_operator =
      std::make_shared<OperatorTest<dim, Number>>(grid,
                                                  mapping,
                                                  multigrid_mappings,
                                                  application->get_boundary_descriptor(),
                                                  application->get_field_functions(),
                                                  parameters,
                                                  "fluid",
                                                  MPI_COMM_WORLD);
    pde_operator->setup();
  }

  void
  run()
  {
    VectorType velocity;
    pde_operator->initialize_vector_velocity(velocity);
    fill_random(velocity);

    if(application->get_parameters().viscosity_is_variable())
      pde_operator->update_viscosity(velocity);

    // momentum equation, the coefficients are changed once
    auto const & momentum = pde_operator->momentum_operator;
    pde_operator->momentum_operator.set_scaling_factor_mass_operator(1.0);
    auto const momentum_device =
      create_momentum_operator_device(momentum, true /* mixed_precision */);
    pde_operator->momentum_operator.set_scaling_factor_mass_operator(150.0);
    if(application->get_parameters().viscosity_is_variable())
    {
      velocity *= Number(3.0);
      pde_operator->update_viscosity(velocity);
    }
    if(momentum.get_data().convective_problem)
      pde_operator->momentum_operator.set_solution_linearization(velocity);
    momentum.update_penalty_parameters(velocity);
    compare("momentum operator", momentum, *momentum_device);

    // The multigrid levels only provide the velocity if the device computes the viscosity.
    MomentumOperator<dim, Number> momentum_level;
    momentum_level.initialize(momentum.get_matrix_free(),
                              pde_operator->get_constraint_u(),
                              momentum.get_data(),
                              *mapping);
    if(viscosity_is_computed_on_device(momentum_level))
    {
      momentum_level.set_scaling_factor_mass_operator(150.0);
      momentum_level.set_velocity_copy(velocity);
      momentum_level.update_penalty_parameters(velocity);
      auto const momentum_level_device =
        create_momentum_operator_device(momentum_level, false /* mixed_precision */);
      compare("momentum operator, multigrid level", momentum, *momentum_level_device);
    }

    if(application->get_parameters().spatial_discretization == SpatialDiscretization::HDIV)
    {
      auto const mass_device =
        Portable::create_mass_operator<dim, dim, Number>(pde_operator->mass_operator);
      compare("mass operator", pde_operator->mass_operator, *mass_device);

      if(config.compare_vertex_patches)
        compare_vertex_patches(momentum, momentum_device);
      return;
    }

    // projection step
    if(pde_operator->projection_operator != nullptr)
    {
      auto const & projection = *pde_operator->projection_operator;
      auto const   projection_device =
        create_projection_operator_device(projection, true /* mixed_precision */);
      pde_operator->update_projection_operator(velocity, 0.01);
      compare("projection operator", projection, *projection_device);
    }

    // inverse mass operator
    auto const preconditioner =
      create_inverse_mass_preconditioner_device(pde_operator->get_matrix_free(),
                                                pde_operator->get_dof_index_velocity(),
                                                pde_operator->get_quad_index_velocity_standard(),
                                                true /* mixed_precision */);
    VectorType src, dst, dst_device;
    momentum.initialize_dof_vector(src);
    momentum.initialize_dof_vector(dst);
    momentum.initialize_dof_vector(dst_device);
    fill_random(src);
    pde_operator->apply_inverse_mass_operator(dst, src);
    preconditioner->vmult(dst_device, src);
    // The inverse mass operator on the device is an approximation for curved cells that are not
    // hypercubes.
    double const tolerance_approximation =
      application->get_parameters().grid.element_type == ElementType::Hypercube ? 0.0 : 0.1;
    print_result(name + ", inverse mass",
                 relative_difference(dst, dst_device),
                 std::max(tolerance, tolerance_approximation),
                 pcout);

    auto const * const preconditioner_single =
      preconditioner->get_single_precision_preconditioner();
    if(preconditioner_single != nullptr)
    {
      auto const operator_single = momentum_device->get_single_precision_operator();

      Portable::VectorDevice<float> src_single, dst_single;
      operator_single->initialize_dof_vector(src_single);
      operator_single->initialize_dof_vector(dst_single);
      operator_single->get_group_partitioner().copy_to_device(src_single, src);
      preconditioner_single->vmult_device(dst_single, src_single);
      operator_single->get_group_partitioner().copy_to_host(dst_device, dst_single);
      print_result(name + ", inverse mass, single precision",
                   relative_difference(dst, dst_device),
                   std::max(tolerance_single, tolerance_approximation),
                   pcout);
    }
  }

private:
  static void
  fill_random(VectorType & vector)
  {
    std::mt19937 generator(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD));
    std::uniform_real_distribution<Number> distribution(-1.0, 1.0);
    for(unsigned int i = 0; i < vector.locally_owned_size(); ++i)
      vector.local_element(i) = distribution(generator);
  }

  template<typename OperatorHost>
  void
  compare(std::string const &              operator_name,
          OperatorHost const &             operator_host,
          Portable::OperatorBase<Number> & operator_device) const
  {
    VectorType src, dst, result;
    operator_host.initialize_dof_vector(src);
    operator_host.initialize_dof_vector(dst);
    operator_host.initialize_dof_vector(result);
    fill_random(src);
    // The rows of constrained degrees of freedom of H(div) elements are different.
    pde_operator->get_constraint_u().set_zero(src);

    Portable::VectorDevice<Number> src_device, dst_device;
    operator_device.initialize_dof_vector(src_device);
    operator_device.initialize_dof_vector(dst_device);
    operator_device.get_group_partitioner().copy_to_device(src_device, src);

    operator_device.set_update_needed(false /* geometry_has_changed */);
    operator_device.update_if_needed();
    operator_device.vmult(dst_device, src_device);
    operator_device.get_group_partitioner().copy_to_host(result, dst_device);
    operator_host.vmult(dst, src);
    double difference = relative_difference(dst, result);

    if(operator_device.get_single_precision_operator() != nullptr)
    {
      auto & operator_single = *operator_device.get_single_precision_operator();

      Portable::VectorDevice<float> src_single, dst_single;
      operator_single.initialize_dof_vector(src_single);
      operator_single.initialize_dof_vector(dst_single);
      operator_single.get_group_partitioner().copy_to_device(src_single, src);

      // has been marked by the operator in double precision
      operator_single.update_if_needed();
      operator_single.vmult(dst_single, src_single);
      operator_single.get_group_partitioner().copy_to_host(result, dst_single);
      print_result(name + ", " + operator_name + ", single precision",
                   relative_difference(dst, result),
                   tolerance_single,
                   pcout);
    }

    // diagonal
    operator_device.calculate_inverse_diagonal();
    operator_device.get_inverse_diagonal()->vmult(dst_device, src_device);
    operator_device.get_group_partitioner().copy_to_host(result, dst_device);
    operator_host.calculate_inverse_diagonal(dst);
    dst.scale(src);
    difference = std::max(difference, relative_difference(dst, result));

    print_result(name + ", " + operator_name, difference, tolerance, pcout);
  }

  void
  compare_vertex_patches(
    MomentumOperator<dim, Number> const &                   momentum,
    std::shared_ptr<Portable::OperatorBase<Number>> const & momentum_device) const
  {
    VectorType src, dst, result;
    momentum.initialize_dof_vector(src);
    momentum.initialize_dof_vector(dst);
    momentum.initialize_dof_vector(result);
    fill_random(src);

    Portable::VectorDevice<Number> src_device, dst_device;
    momentum_device->initialize_dof_vector(src_device);
    momentum_device->initialize_dof_vector(dst_device);
    momentum_device->get_group_partitioner().copy_to_device(src_device, src);

    for(auto const combination :
        {VertexPatchCombination::Additive, VertexPatchCombination::Multiplicative})
    {
      // The coloring of the patches is not implemented for periodic meshes.
      if(combination == VertexPatchCombination::Multiplicative and config.periodic)
        continue;

      VertexPatchData data;
      data.combination = combination;

      {
        Silence const silence;

        SchwarzPreconditioner<MomentumOperator<dim, Number>> const preconditioner(
          momentum, true /* initialize */, Schwarz::PatchType::Vertex, data, "");
        preconditioner.vmult(dst, src);
      }

      auto const preconditioner_device =
        Portable::create_patch_preconditioner<dim, Number>(momentum_device,
                                                           momentum.get_matrix_free(),
                                                           momentum.get_dof_index(),
                                                           PreconditionerSmoother::VertexPatch,
                                                           data);
      // The second call replaces the matrices.
      preconditioner_device->update();
      preconditioner_device->update();
      preconditioner_device->vmult(dst_device, src_device);
      momentum_device->get_group_partitioner().copy_to_host(result, dst_device);

      print_result(name + ", vertex patches, " +
                     (combination == VertexPatchCombination::Additive ? "additive" :
                                                                        "multiplicative"),
                   relative_difference(dst, result),
                   100.0 * tolerance,
                   pcout);
    }
  }

  double const tolerance        = std::is_same_v<Number, double> ? 1.0e-12 : 1.0e-4;
  double const tolerance_single = 1.0e-4;

  Configuration const config;

  std::string const            name;
  dealii::ConditionalOStream & pcout;

  std::shared_ptr<ApplicationTest<dim, Number>>   application;
  std::shared_ptr<Grid<dim>>                      grid;
  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;
  Parameters                                      parameters;
  std::shared_ptr<OperatorTest<dim, Number>>      pde_operator;
};

template<int dim, typename Number = double>
void
test_operators(std::string const &          name,
               Configuration const &        config,
               dealii::ConditionalOStream & pcout)
{
  OperatorComparison<dim, Number> comparison(name, config, pcout);
  comparison.run();
}

/**
 * Returns the velocity and the pressure after a few time steps.
 */
template<int dim>
std::pair<dealii::LinearAlgebra::distributed::Vector<double>,
          dealii::LinearAlgebra::distributed::Vector<double>>
solve(Configuration const & config, Device const device)
{
  Silence const silence;

  auto const application = create_application<dim, double>(config, device);

  Driver<dim, double> driver(MPI_COMM_WORLD, application, true /* is_test */, false);
  driver.setup();
  driver.solve();

  return {application->postprocessor->velocity, application->postprocessor->pressure};
}

/**
 * Compares the solution for `config` on `device` with the one for `config_reference` on the CPU.
 */
template<int dim>
void
test_solve(std::string const &          name,
           Configuration const &        config_reference,
           Configuration const &        config,
           Device const                 device,
           dealii::ConditionalOStream & pcout,
           double const                 tolerance = 1.0e-8)
{
  auto const reference = solve<dim>(config_reference, Device::CPU);
  auto       result    = solve<dim>(config, device);

  print_result(name,
               std::max(relative_difference(reference.first, result.first),
                        relative_difference(reference.second, result.second)),
               tolerance,
               pcout);
}

template<int dim>
void
test_solve(std::string const &          name,
           Configuration const &        config,
           dealii::ConditionalOStream & pcout)
{
  test_solve<dim>(name, config, config, Device::GPU, pcout);
}

} // namespace
} // namespace ExaDG

#endif /* EXADG_TESTS_GPU_INCOMPRESSIBLE_NAVIER_STOKES_H_ */
