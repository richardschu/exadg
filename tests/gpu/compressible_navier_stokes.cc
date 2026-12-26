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
 * Compares the compressible Navier-Stokes solver on the device (GPU, or CPU if deal.II is not
 * compiled for a GPU) with the one on the CPU on a mesh with curved cells, hanging nodes, and
 * periodic boundaries.
 *   1. Evaluation of the spatial operator (including body force, inverse mass operator) for the
 *      Euler and Navier-Stokes equations, all boundary conditions, and all quadrature rules.
 *   2. Solution after a few time steps with all time integration schemes.
 */

// C/C++
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/mapping_q_cache.h>
#include <deal.II/grid/grid_generator.h>

// ExaDG
#include <exadg/compressible_navier_stokes/device/operator_device.h>
#include <exadg/compressible_navier_stokes/postprocessor/postprocessor_base.h>
#include <exadg/compressible_navier_stokes/spatial_discretization/operator.h>
#include <exadg/compressible_navier_stokes/time_integration/time_int_explicit_runge_kutta.h>
#include <exadg/grid/grid_utilities.h>

namespace ExaDG
{
namespace
{
using namespace CompNS;

double constexpr gamma = 1.4;
double constexpr R     = 1.0;

// Smooth functions with values between 0.8 and 1.2.
double
wave(double const phase, double const x, double const y, double const z, double const time)
{
  return 1.0 + 0.2 * std::sin(2.0 * dealii::numbers::PI * x + phase) *
                 std::cos(1.5 * y + 0.7 * z + phase + time);
}

/**
 * The first component has the phase `phase`, and all components are scaled by `scaling`.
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
    return scaling *
           wave(phase + component, p[0], p[1], dim == 3 ? p[dim - 1] : 0.0, this->get_time());
  }

private:
  double const phase, scaling;
};

/**
 * Conserved variables with positive density and pressure.
 */
template<int dim>
class InitialSolution : public dealii::Function<dim>
{
public:
  InitialSolution() : dealii::Function<dim>(dim + 2)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    double const z   = dim == 3 ? p[dim - 1] : 0.0;
    double const rho = wave(0.0, p[0], p[1], z, 0.0);
    if(component == 0)
      return rho;
    else if(component <= dim)
      return rho * 0.5 * wave(component, p[0], p[1], z, 0.0);

    double kinetic_energy = 0.0;
    for(unsigned int d = 0; d < dim; ++d)
      kinetic_energy += 0.5 * std::pow(0.5 * wave(1.0 + d, p[0], p[1], z, 0.0), 2.0);
    double const temperature = wave(4.0, p[0], p[1], z, 0.0);

    return rho * (kinetic_energy + R * temperature / (gamma - 1.0));
  }
};

template<typename Number>
class PostProcessorTest : public PostProcessorInterface<Number>
{
public:
  typedef typename PostProcessorInterface<Number>::VectorType VectorType;

  void
  do_postprocessing(VectorType const & solution_in, double const, types::time_step const) final
  {
    solution = solution_in;
  }

  VectorType solution;
};

struct Configuration
{
  EquationType   equation_type         = EquationType::NavierStokes;
  QuadratureRule quadrature_convective = QuadratureRule::Standard;
  QuadratureRule quadrature_viscous    = QuadratureRule::Standard;
  bool           right_hand_side       = true;

  TemporalDiscretization temporal_discretization = TemporalDiscretization::ExplRK;
  unsigned int           order                   = 4;
  unsigned int           stages                  = 4;
};

template<int dim, typename Number>
struct Problem
{
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  Problem(Configuration const & config, unsigned int const degree, MPI_Comm const & mpi_comm)
    : mpi_comm(mpi_comm)
  {
    param.equation_type                 = config.equation_type;
    param.right_hand_side               = config.right_hand_side;
    param.start_time                    = 0.0;
    param.end_time                      = 2.0e-4;
    param.dynamic_viscosity             = 0.1;
    param.reference_density             = 1.0;
    param.heat_capacity_ratio           = gamma;
    param.thermal_conductivity          = 0.2;
    param.specific_gas_constant         = R;
    param.temporal_discretization       = config.temporal_discretization;
    param.order_time_integrator         = config.order;
    param.stages                        = config.stages;
    param.calculation_of_time_step_size = TimeStepCalculation::UserSpecified;
    param.time_step_size                = 5.0e-5;
    param.grid.triangulation_type       = TriangulationType::Distributed;
    param.grid.n_refine_global          = 1;
    param.mapping_degree                = 2;
    param.degree                        = degree;
    param.n_q_points_convective         = config.quadrature_convective;
    param.n_q_points_viscous            = config.quadrature_viscous;
    param.check();

    grid = std::make_shared<Grid<dim>>();
    GridUtilities::create_triangulation<dim>(
      *grid,
      mpi_comm,
      param.grid,
      [&](dealii::Triangulation<dim> &            tria,
          GridUtilities::PeriodicFacePairs<dim> & periodic_face_pairs,
          unsigned int const                      n_refine_global,
          std::vector<unsigned int> const &) {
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
        for(auto const & cell : tria.active_cell_iterators())
          if(cell->is_locally_owned() and cell->center()[1] > 0.5 and cell->center()[0] < 0.5)
            cell->set_refine_flag();
        tria.execute_coarsening_and_refinement();
      },
      {});

    // displacement that is periodic in the first direction
    auto const mapping_cache = std::make_shared<dealii::MappingQCache<dim>>(param.mapping_degree);
    mapping_cache->initialize(
      dealii::MappingQ1<dim>(),
      *grid->triangulation,
      [](auto const &, dealii::Point<dim> const & p) {
        dealii::Point<dim> displacement;
        for(unsigned int d = 0; d < dim; ++d)
          displacement[d] = 0.02 * std::sin(2.0 * dealii::numbers::PI * p[0] + d) *
                            std::cos(3.0 * p[1] + 2.0 * p[dim - 1] + d);
        return displacement;
      },
      true);
    mapping = mapping_cache;

    // boundary conditions: different combinations of the types for all boundaries
    boundary_descriptor           = std::make_shared<BoundaryDescriptor<dim>>();
    unsigned int boundary_counter = 0;
    for(unsigned int f = 2; f < 2 * dim; ++f)
      for(unsigned int const id : {f, f + 10})
      {
        unsigned int const i   = boundary_counter++;
        auto const         set = [&](auto &             descriptor,
                             bool const         dirichlet,
                             unsigned int const n_components,
                             double const       phase,
                             double const       scaling) {
          (dirichlet ? descriptor.dirichlet_bc : descriptor.neumann_bc)
            .emplace(id, std::make_shared<Wave<dim>>(n_components, phase, scaling));
        };
        auto & bc = *boundary_descriptor;
        set(bc.density, i % 2 == 0, 1, 0.1, 1.0);
        set(bc.velocity, i % 4 != 1, dim, 1.1, 0.5);
        set(bc.pressure, i % 3 == 1, 1, 3.1, 1.0);
        set(bc.energy, i % 4 != 3, 1, 4.1, i % 4 == 2 ? 3.0 : 1.0);
        bc.energy.boundary_variable.emplace(id,
                                            i % 4 == 2 ? EnergyBoundaryVariable::Energy :
                                                         EnergyBoundaryVariable::Temperature);
      }

    field_functions                           = std::make_shared<FieldFunctions<dim>>();
    field_functions->initial_solution         = std::make_shared<InitialSolution<dim>>();
    field_functions->right_hand_side_density  = std::make_shared<Wave<dim>>(1, 0.3);
    field_functions->right_hand_side_velocity = std::make_shared<Wave<dim>>(dim, 0.4);
    field_functions->right_hand_side_energy   = std::make_shared<Wave<dim>>(1, 0.5);

    pde_operator = std::make_shared<Operator<dim, Number>>(
      grid, mapping, boundary_descriptor, field_functions, param, "fluid", mpi_comm);
    pde_operator->setup();
  }

  // Solution at the end of the simulation.
  VectorType
  solve(Device const device)
  {
    param.device             = device;
    auto const postprocessor = std::make_shared<PostProcessorTest<Number>>();

    TimeIntExplRK<Number> time_integrator(pde_operator, param, mpi_comm, true, postprocessor);
    time_integrator.setup(false);
    time_integrator.timeloop();

    return postprocessor->solution;
  }

  MPI_Comm const mpi_comm;

  Parameters                               param;
  std::shared_ptr<Grid<dim>>               grid;
  std::shared_ptr<dealii::Mapping<dim>>    mapping;
  std::shared_ptr<BoundaryDescriptor<dim>> boundary_descriptor;
  std::shared_ptr<FieldFunctions<dim>>     field_functions;
  std::shared_ptr<Operator<dim, Number>>   pde_operator;
};

template<typename VectorType>
void
print_result(std::string const &          name,
             VectorType const &           reference,
             VectorType &                 result,
             double const                 tolerance,
             dealii::ConditionalOStream & pcout)
{
  double const norm = reference.l2_norm();
  result -= reference;
  double const difference = result.l2_norm() / norm;

  bool const success = norm > 0.0 and std::isfinite(norm) and difference < tolerance;
  pcout << "  " << name << ": " << (success ? "OK" : "FAILED") << std::endl;
  if(not(success) or std::getenv("VERBOSE") != nullptr)
    pcout << "    size " << reference.size() << ", norm " << norm << ", difference " << difference
          << std::endl;
}

template<int dim, typename Number>
std::shared_ptr<Problem<dim, Number>>
create_problem(Configuration const & config, unsigned int const degree)
{
  // silence the output of the setup
  std::ostringstream sink;
  std::streambuf *   buffer = std::cout.rdbuf(sink.rdbuf());
  auto const problem = std::make_shared<Problem<dim, Number>>(config, degree, MPI_COMM_WORLD);
  std::cout.rdbuf(buffer);
  return problem;
}

template<int dim, typename Number>
void
test_evaluate(std::string const &          name,
              Configuration const &        config,
              unsigned int const           degree,
              dealii::ConditionalOStream & pcout)
{
  auto const   problem = create_problem<dim, Number>(config, degree);
  auto const & op      = *problem->pde_operator;

  // Add noise to the solution to have jumps between the cells.
  typename Problem<dim, Number>::VectorType src, dst, dst_gpu;
  op.initialize_dof_vector(src);
  op.initialize_dof_vector(dst);
  op.initialize_dof_vector(dst_gpu);
  op.prescribe_initial_conditions(src, 0.0);
  std::mt19937 generator(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD));
  std::uniform_real_distribution<Number> distribution(0.98, 1.02);
  for(unsigned int i = 0; i < src.locally_owned_size(); ++i)
    src.local_element(i) *= distribution(generator);

  auto const op_device = op.create_operator_device();

  Portable::VectorDevice<Number> src_device, dst_device;
  op_device->initialize_dof_vector(src_device);
  op_device->initialize_dof_vector(dst_device);
  op_device->get_group_partitioner().copy_to_device(src_device, src);

  // The second evaluation is done for another time.
  for(double const time : {0.0, 0.8})
  {
    op.evaluate(dst, src, time);
    op_device->evaluate(dst_device, src_device, time);
  }
  op_device->get_group_partitioner().copy_to_host(dst_gpu, dst_device);

  print_result(name + ", degree " + std::to_string(degree) +
                 (std::is_same_v<Number, double> ? "" : ", float"),
               dst,
               dst_gpu,
               std::is_same_v<Number, double> ? 1.0e-11 : 1.0e-3,
               pcout);
}

template<int dim>
void
test_solve(std::string const &          name,
           Configuration const &        config,
           unsigned int const           degree,
           dealii::ConditionalOStream & pcout)
{
  auto const problem = create_problem<dim, double>(config, degree);

  std::ostringstream sink;
  std::streambuf *   buffer       = std::cout.rdbuf(sink.rdbuf());
  auto const         solution     = problem->solve(Device::CPU);
  auto               solution_gpu = problem->solve(Device::GPU);
  std::cout.rdbuf(buffer);

  print_result(name + ", degree " + std::to_string(degree), solution, solution_gpu, 1.0e-12, pcout);
}

template<int dim>
void
run()
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);
  pcout << dim << "D:" << std::endl;

  auto constexpr standard = QuadratureRule::Standard;
  auto constexpr over_32k = QuadratureRule::Overintegration32k;
  auto constexpr over_2k  = QuadratureRule::Overintegration2k;

  for(unsigned int degree = 1; degree <= (dim == 2 ? Parameters::max_degree_device : 4); ++degree)
  {
    test_evaluate<dim, double>("Euler", {EquationType::Euler, standard, standard}, degree, pcout);
    test_evaluate<dim, double>("Navier-Stokes", {}, degree, pcout);
  }
  test_evaluate<dim, float>("Navier-Stokes", {}, 3, pcout);

  unsigned int constexpr degree = 3;
  test_evaluate<dim, double>("Navier-Stokes without body force",
                             {EquationType::NavierStokes, standard, standard, false},
                             degree,
                             pcout);
  test_evaluate<dim, double>("Euler, 3/2-overintegration",
                             {EquationType::Euler, over_32k, standard},
                             degree,
                             pcout);
  test_evaluate<dim, double>("Navier-Stokes, 3/2-overintegration",
                             {EquationType::NavierStokes, over_32k, over_32k},
                             degree,
                             pcout);
  test_evaluate<dim, double>("Navier-Stokes, 2-overintegration of convective term",
                             {EquationType::NavierStokes, over_2k, standard},
                             degree,
                             pcout);
  test_evaluate<dim, double>("Navier-Stokes, different overintegration",
                             {EquationType::NavierStokes, over_2k, over_32k},
                             degree,
                             pcout);

  auto const solve = [&](std::string const &          name,
                         TemporalDiscretization const temporal_discretization,
                         unsigned int const           order  = 1,
                         unsigned int const           stages = 1) {
    test_solve<dim>(name,
                    {EquationType::NavierStokes,
                     standard,
                     standard,
                     true,
                     temporal_discretization,
                     order,
                     stages},
                    2,
                    pcout);
  };
  for(unsigned int order = 1; order <= 4; ++order)
    solve("ExplRK, order " + std::to_string(order), TemporalDiscretization::ExplRK, order);
  solve("ExplRK3Stage4Reg2C", TemporalDiscretization::ExplRK3Stage4Reg2C);
  solve("ExplRK3Stage7Reg2", TemporalDiscretization::ExplRK3Stage7Reg2);
  solve("ExplRK4Stage5Reg2C", TemporalDiscretization::ExplRK4Stage5Reg2C);
  solve("ExplRK4Stage8Reg2", TemporalDiscretization::ExplRK4Stage8Reg2);
  solve("ExplRK4Stage5Reg3C", TemporalDiscretization::ExplRK4Stage5Reg3C);
  solve("ExplRK5Stage9Reg2S", TemporalDiscretization::ExplRK5Stage9Reg2S);
  solve("SSPRK, order 4", TemporalDiscretization::SSPRK, 4, 8);
}
} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  ExaDG::run<2>();
  ExaDG::run<3>();

  return 0;
}
