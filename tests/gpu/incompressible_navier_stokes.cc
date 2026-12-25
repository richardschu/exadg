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

/*
 * Compares the incompressible Navier-Stokes solver on the device (GPU, or CPU if deal.II is not
 * compiled for a GPU) with the one on the CPU on a mesh with curved cells, hanging nodes, and
 * periodic boundaries, and on simplices.
 *   1. Operators of the momentum equation and the projection step, their diagonals, and the inverse
 *      mass preconditioner, for all formulations and types of boundary conditions.
 *   2. Solution after a few time steps for the dual splitting and the pressure-correction scheme,
 *      including moving meshes, variable viscosity, and the case without pressure boundaries.
 */

// C/C++
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/mapping_deformation_function.h>
#include <exadg/incompressible_navier_stokes/device/velocity_operators.h>
#include <exadg/incompressible_navier_stokes/driver.h>
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor_base.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_dual_splitting.h>
#include <exadg/incompressible_navier_stokes/user_interface/application_base.h>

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

  bool                        use_divergence_penalty = true;
  bool                        use_continuity_penalty = true;
  ContinuityPenaltyComponents continuity_components  = ContinuityPenaltyComponents::Normal;

  PreconditionerPressurePoisson preconditioner_pressure = PreconditionerPressurePoisson::Multigrid;
  PreconditionerProjection preconditioner_projection = PreconditionerProjection::InverseMassMatrix;
  MomentumPreconditioner   preconditioner_momentum   = MomentumPreconditioner::InverseMassMatrix;

  bool moving_mesh           = false;
  bool only_dirichlet        = false;
  bool preconditioner_on_cpu = false;
  bool mixed_precision       = true;
  bool simplices             = false;

  // algebraic multigrid as coarse grid solver of the pressure Poisson equation
  bool amg_coarse_solver = false;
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

    param.problem_type                = ProblemType::Unsteady;
    param.equation_type               = EquationType::NavierStokes;
    param.formulation_viscous_term    = config.formulation_viscous_term;
    param.formulation_convective_term = config.moving_mesh ?
                                          FormulationConvectiveTerm::ConvectiveFormulation :
                                          FormulationConvectiveTerm::DivergenceFormulation;
    param.right_hand_side             = true;
    param.ale_formulation             = config.moving_mesh;
    param.mesh_movement_type          = MeshMovementType::Function;
    param.start_time                  = 0.0;
    param.end_time                    = 4.0e-3;
    param.viscosity                   = 0.1;

    param.solver_type                     = SolverType::Unsteady;
    param.temporal_discretization         = config.temporal_discretization;
    param.treatment_of_convective_term    = TreatmentOfConvectiveTerm::Explicit;
    param.treatment_of_variable_viscosity = TreatmentOfVariableViscosity::Explicit;
    param.order_time_integrator           = 2;
    param.start_with_low_order            = true;
    param.calculation_of_time_step_size   = TimeStepCalculation::UserSpecified;
    param.time_step_size                  = 1.0e-3;
    param.max_velocity                    = 1.0;

    if(config.simplices)
    {
      param.grid.triangulation_type = TriangulationType::FullyDistributed;
      param.grid.element_type       = ElementType::Simplex;
    }
    else
      param.grid.triangulation_type = TriangulationType::Distributed;
    param.grid.n_refine_global              = 1;
    param.grid.create_coarse_triangulations = true;
    param.mapping_degree                    = 2;
    param.mapping_degree_coarse_grids       = 2;
    param.degree_u                          = config.degree;
    param.degree_p                          = DegreePressure::MixedOrder;

    param.IP_formulation_viscous       = InteriorPenaltyFormulation::SIPG;
    param.penalty_term_div_formulation = config.penalty_formulation;

    param.use_divergence_penalty                     = config.use_divergence_penalty;
    param.use_continuity_penalty                     = config.use_continuity_penalty;
    param.continuity_penalty_components              = config.continuity_components;
    param.continuity_penalty_use_boundary_data       = true;
    param.type_penalty_parameter                     = TypePenaltyParameter::ConvectiveTerm;
    param.apply_penalty_terms_in_postprocessing_step = true;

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

    if(config.simplices)
    {
      param.inverse_mass_operator.implementation_type       = InverseMassType::BlockMatrices;
      param.inverse_mass_preconditioner.implementation_type = InverseMassType::BlockMatrices;
    }

    // The solutions are only comparable if the errors of the solvers are small.
    SolverData const solver_data(1000, 1.e-14, 1.e-11, LinearSolver::CG, 100);

    param.solver_data_pressure_poisson                           = solver_data;
    param.preconditioner_pressure_poisson                        = config.preconditioner_pressure;
    param.multigrid_data_pressure_poisson.type                   = MultigridType::cphMG;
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

    param.quad_rule_linearization = QuadratureRuleLinearization::Standard;

    // only relevant for a divergence penalty without continuity penalty
    if(not(config.use_continuity_penalty))
      param.solver_projection = SolverProjection::CG;
    param.solver_data_projection = solver_data;
    param.mixed_precision_device = config.mixed_precision;

    param.preconditioner_projection        = config.preconditioner_projection;
    param.update_preconditioner_projection = true;

    param.order_extrapolation_pressure_nbc = 2;
    param.formulation_convective_term_bc   = FormulationConvectiveTerm::ConvectiveFormulation;
    param.order_pressure_extrapolation     = 1;
    param.rotational_formulation           = true;

    param.solver_data_momentum           = solver_data;
    param.preconditioner_momentum        = config.preconditioner_momentum;
    param.update_preconditioner_momentum = true;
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
        if(config.simplices)
        {
          // no periodic boundaries and hanging nodes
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
        dealii::GridTools::collect_periodic_faces(tria, 0, 1, 0, periodic_face_pairs);
        tria.add_periodicity(periodic_face_pairs);
        tria.refine_global(n_refine_global);
        // hanging nodes, with the same refinement on both sides of the periodic boundary
        if(n_refine_global > 0)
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
    if(config.simplices)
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
        unsigned int const type     = config.only_dirichlet ? 0 : counter % 4;
        auto &             velocity = *this->boundary_descriptor->velocity;
        auto &             pressure = *this->boundary_descriptor->pressure;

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
    stream << "{\"General\": {\"Device\": \"" << (device == Device::GPU ? "GPU" : "CPU") << "\""
           << (config.preconditioner_on_cpu ? ", \"PreconditionerDevice\": \"CPU\"" : "") << "}}"
           << std::endl;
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
};

template<int dim, typename Number>
class OperatorComparison
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  OperatorComparison(std::string const &          name,
                     Configuration const &        config,
                     dealii::ConditionalOStream & pcout)
    : name(name + ", degree " + std::to_string(config.degree) +
           (std::is_same_v<Number, double> ? "" : ", float")),
      pcout(pcout)
  {
    Silence const silence;

    application = create_application<dim, Number>(config, Device::CPU);
    application->setup(grid, mapping, multigrid_mappings);
    pde_operator =
      std::make_shared<OperatorTest<dim, Number>>(grid,
                                                  mapping,
                                                  multigrid_mappings,
                                                  application->get_boundary_descriptor(),
                                                  application->get_field_functions(),
                                                  application->get_parameters(),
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
    compare("momentum operator", momentum, *momentum_device);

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
    print_result(name + ", inverse mass", relative_difference(dst, dst_device), tolerance, pcout);

    auto const * const preconditioner_single =
      preconditioner->get_single_precision_preconditioner();
    if(preconditioner_single != nullptr)
    {
      auto const operator_single = momentum_device->get_single_precision_operator();

      Portable::VectorDevice<float> src_single, dst_single;
      operator_single->initialize_dof_vector(src_single);
      operator_single->initialize_dof_vector(dst_single);
      Portable::copy_to_device(src_single, src);
      preconditioner_single->vmult_device(dst_single, src_single);
      copy_to_host(dst_device, dst_single);
      print_result(name + ", inverse mass, single precision",
                   relative_difference(dst, dst_device),
                   tolerance_single,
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

    Portable::VectorDevice<Number> src_device, dst_device;
    operator_device.initialize_dof_vector(src_device);
    operator_device.initialize_dof_vector(dst_device);
    Portable::copy_to_device(src_device, src);

    operator_device.set_update_needed(false /* geometry_has_changed */);
    operator_device.update_if_needed();
    operator_device.vmult(dst_device, src_device);
    Portable::copy_to_host(result, dst_device);
    operator_host.vmult(dst, src);
    double difference = relative_difference(dst, result);

    if(operator_device.get_single_precision_operator() != nullptr)
    {
      auto & operator_single = *operator_device.get_single_precision_operator();

      Portable::VectorDevice<float> src_single, dst_single;
      operator_single.initialize_dof_vector(src_single);
      operator_single.initialize_dof_vector(dst_single);
      Portable::copy_to_device(src_single, src);

      // has been marked by the operator in double precision
      operator_single.update_if_needed();
      operator_single.vmult(dst_single, src_single);
      copy_to_host(result, dst_single);
      print_result(name + ", " + operator_name + ", single precision",
                   relative_difference(dst, result),
                   tolerance_single,
                   pcout);
    }

    // diagonal
    operator_device.calculate_inverse_diagonal();
    operator_device.get_inverse_diagonal()->vmult(dst_device, src_device);
    Portable::copy_to_host(result, dst_device);
    operator_host.calculate_inverse_diagonal(dst);
    dst.scale(src);
    difference = std::max(difference, relative_difference(dst, result));

    print_result(name + ", " + operator_name, difference, tolerance, pcout);
  }

  static void
  copy_to_host(VectorType & dst, Portable::VectorDevice<float> const & src)
  {
    dealii::LinearAlgebra::distributed::Vector<float> temp;
    temp.reinit(src.locally_owned_size());
    Portable::copy_to_host(temp, src);
    for(unsigned int i = 0; i < temp.locally_owned_size(); ++i)
      dst.local_element(i) = temp.local_element(i);
  }

  double const tolerance        = std::is_same_v<Number, double> ? 1.0e-12 : 1.0e-4;
  double const tolerance_single = 1.0e-4;

  std::string const            name;
  dealii::ConditionalOStream & pcout;

  std::shared_ptr<ApplicationTest<dim, Number>>   application;
  std::shared_ptr<Grid<dim>>                      grid;
  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;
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

template<int dim>
void
test_solve(std::string const &          name,
           Configuration const &        config,
           dealii::ConditionalOStream & pcout)
{
  typedef dealii::LinearAlgebra::distributed::Vector<double> VectorType;

  auto const solve = [&](Device const device) {
    Silence const silence;

    auto const application = create_application<dim, double>(config, device);

    Driver<dim, double> driver(MPI_COMM_WORLD, application, true /* is_test */, false);
    driver.setup();
    driver.solve();

    return std::pair<VectorType, VectorType>(application->postprocessor->velocity,
                                             application->postprocessor->pressure);
  };

  auto const reference = solve(Device::CPU);
  auto       result    = solve(Device::GPU);

  print_result(name,
               std::max(relative_difference(reference.first, result.first),
                        relative_difference(reference.second, result.second)),
               1.0e-8 /* tolerance */,
               pcout);
}

template<int dim>
void
run()
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  pcout << dim << "D, operators:" << std::endl;

  for(unsigned int degree = 2; degree <= (dim == 2 ? Parameters::max_degree_device : 4); ++degree)
  {
    Configuration config;
    config.degree = degree;
    test_operators<dim>("Laplace formulation", config, pcout);
    config.formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;
    test_operators<dim>("divergence formulation", config, pcout);
  }
  {
    Configuration config;
    config.formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;
    config.variable_viscosity       = true;
    test_operators<dim, float>("variable viscosity", config, pcout);
    test_operators<dim>("variable viscosity", config, pcout);
    config.penalty_formulation   = PenaltyTermDivergenceFormulation::NotSymmetrized;
    config.continuity_components = ContinuityPenaltyComponents::All;
    test_operators<dim>("not symmetrized, all components", config, pcout);
  }
  {
    Configuration config;
    config.variable_viscosity     = true;
    config.use_continuity_penalty = false;
    test_operators<dim>("Laplace formulation, variable viscosity, divergence penalty",
                        config,
                        pcout);
    config.use_continuity_penalty = true;
    config.use_divergence_penalty = false;
    test_operators<dim>("Laplace formulation, variable viscosity, continuity penalty",
                        config,
                        pcout);
  }

  pcout << dim << "D, time steps:" << std::endl;

  for(auto const scheme :
      {TemporalDiscretization::BDFDualSplitting, TemporalDiscretization::BDFPressureCorrection})
  {
    std::string const name =
      scheme == TemporalDiscretization::BDFDualSplitting ? "dual splitting" : "pressure correction";

    Configuration config;
    config.degree                  = dim == 2 ? 3 : 2;
    config.temporal_discretization = scheme;
    test_solve<dim>(name, config, pcout);

    config.preconditioner_on_cpu = true;
    test_solve<dim>(name + ", preconditioners on the CPU", config, pcout);
    config.preconditioner_on_cpu = false;

    config.amg_coarse_solver = true;
    test_solve<dim>(name + ", algebraic multigrid as coarse grid solver", config, pcout);
    config.only_dirichlet = true;
    test_solve<dim>(name + ", algebraic multigrid as coarse grid solver, no pressure boundary",
                    config,
                    pcout);
    config.only_dirichlet    = false;
    config.amg_coarse_solver = false;

    config.mixed_precision = false;
    test_solve<dim>(name + ", double precision", config, pcout);
    config.mixed_precision = true;

    config.preconditioner_pressure   = PreconditionerPressurePoisson::PointJacobi;
    config.preconditioner_projection = PreconditionerProjection::PointJacobi;
    config.preconditioner_momentum   = MomentumPreconditioner::PointJacobi;
    test_solve<dim>(name + ", point Jacobi", config, pcout);

    config.preconditioner_pressure   = PreconditionerPressurePoisson::Multigrid;
    config.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;
    config.preconditioner_momentum   = MomentumPreconditioner::InverseMassMatrix;
    config.formulation_viscous_term  = FormulationViscousTerm::DivergenceFormulation;
    config.variable_viscosity        = true;
    test_solve<dim>(name + ", variable viscosity", config, pcout);
    config.variable_viscosity = false;

    config.only_dirichlet = true;
    test_solve<dim>(name + ", no pressure boundary", config, pcout);
    config.only_dirichlet = false;

    config.use_continuity_penalty = false;
    test_solve<dim>(name + ", divergence penalty only", config, pcout);
    config.use_continuity_penalty = true;

    config.moving_mesh = true;
    test_solve<dim>(name + ", moving mesh", config, pcout);
    config.moving_mesh = false;

    config.simplices = true;
    test_solve<dim>(name + ", simplices", config, pcout);

    config.preconditioner_momentum = MomentumPreconditioner::PointJacobi;
    config.variable_viscosity      = true;
    test_solve<dim>(name + ", simplices, variable viscosity, point Jacobi", config, pcout);
  }
}

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  try
  {
    ExaDG::run<2>();
    ExaDG::run<3>();
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}
