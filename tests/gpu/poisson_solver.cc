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
 * Compares the Poisson solver on the device (GPU, or CPU if deal.II is not compiled for a GPU) with
 * the one on the CPU for all types of elements, scalar and vector-valued problems, and all
 * preconditioners of the device. The meshes have hanging nodes where they are implemented.
 *   1. The numbers of iterations are equal (up to one iteration, or 2 % for the hundreds of
 *      iterations needed without preconditioner, due to roundoff).
 *   2. The solutions are equal up to the tolerance of the solver.
 *   3. The residual on the CPU of the solution calculated on the device is small.
 */

// C/C++
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>

// ExaDG
#include <exadg/grid/deformed_cube_manifold.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/poisson/spatial_discretization/operator.h>

namespace ExaDG
{
namespace
{
using Number     = double;
using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;

using Poisson::Preconditioner;

struct Configuration
{
  std::string    name;
  ElementType    element_type;
  unsigned int   degree                = 2;
  Preconditioner preconditioner        = Preconditioner::PointJacobi;
  MultigridType  multigrid_type        = MultigridType::Undefined;
  Device         preconditioner_device = Device::GPU;
  bool           is_dg                 = false;
};

template<int dim>
class Coefficient : public dealii::Function<dim>
{
public:
  Coefficient(unsigned int const n_components) : dealii::Function<dim>(n_components)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    return 1.0 + (component + 1.0) * p[0] + std::sin(3.0 * p[1] + component);
  }
};

template<int dim, int n_components>
struct Problem
{
  static int constexpr rank = n_components == 1 ? 0 : 1;

  Poisson::Parameters                                           param;
  std::shared_ptr<Grid<dim>>                                    grid;
  std::shared_ptr<dealii::Mapping<dim>>                         mapping;
  std::shared_ptr<MultigridMappings<dim, Number>>               mg_mappings;
  std::shared_ptr<Poisson::BoundaryDescriptor<rank, dim>>       bc;
  std::shared_ptr<Poisson::FieldFunctions<dim>>                 field_functions;
  std::shared_ptr<Poisson::Operator<dim, n_components, Number>> op;
};

template<int dim, int n_components>
Problem<dim, n_components>
create_problem(Configuration const & config, Device const device, MPI_Comm const & mpi_comm)
{
  Problem<dim, n_components> P;
  auto &                     param = P.param;

  bool const is_hypercube = config.element_type == ElementType::Hypercube;
  bool const is_mixed     = config.element_type == ElementType::Mixed;

  param.right_hand_side = true;

  param.grid.triangulation_type =
    is_hypercube ? TriangulationType::Distributed : TriangulationType::FullyDistributed;
  param.grid.element_type                 = config.element_type;
  param.grid.n_refine_global              = is_mixed ? 0 : 1;
  param.grid.create_coarse_triangulations = not(is_mixed);
  param.spatial_discretization =
    config.is_dg ? Poisson::SpatialDiscretization::DG : Poisson::SpatialDiscretization::CG;
  param.degree                      = config.degree;
  param.mapping_degree              = 2;
  param.mapping_degree_coarse_grids = 2;

  param.solver_data    = SolverData(10000, 1.0e-14, 1.0e-11, LinearSolver::CG);
  param.preconditioner = config.preconditioner;
  if(config.preconditioner == Preconditioner::Multigrid)
  {
    param.multigrid_data.type                  = config.multigrid_type;
    param.multigrid_data.coarse_problem.solver = MultigridCoarseGridSolver::CG;
    param.multigrid_data.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::PointJacobi;
    param.multigrid_data.coarse_problem.solver_data = SolverData(10000, 1.0e-14, 1.0e-6);
  }

  param.device                = device;
  param.preconditioner_device = config.preconditioner_device;
  param.check();

  auto const create_triangulation =
    [&](
      dealii::Triangulation<dim> & tria,
      std::vector<
        dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>> &,
      unsigned int const n_refine_global,
      std::vector<unsigned int> const &) {
      if(is_hypercube)
      {
        dealii::GridGenerator::hyper_cube(tria, 0.0, 1.0, true /* colorize */);
        apply_deformed_cube_manifold(tria, 0.0, 1.0, 0.08 /* deformation */, 1 /* frequency */);
      }
      else
      {
        dealii::Point<dim> p1, p2;
        for(unsigned int d = 0; d < dim; ++d)
          p2[d] = 1.0;
        std::vector<unsigned int> const repetitions(dim, is_mixed ? 3 : 1);
        create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, config.element_type, true);
      }
      tria.refine_global(n_refine_global);
    };

  P.grid = std::make_shared<Grid<dim>>();
  GridUtilities::create_triangulation_with_multigrid<dim>(
    *P.grid, mpi_comm, param.grid, param.involves_h_multigrid(), create_triangulation, {});

  // hanging nodes
  if(not(is_mixed))
  {
    for(auto const & cell : P.grid->triangulation->active_cell_iterators())
      if(cell->is_locally_owned() and cell->center()[0] > 0.5 and cell->center()[1] > 0.5)
        cell->set_refine_flag();
    GridUtilities::execute_coarsening_and_refinement(*P.grid,
                                                     param.grid,
                                                     param.involves_h_multigrid());
  }

  GridUtilities::create_mapping_with_multigrid(P.mapping,
                                               P.mg_mappings,
                                               param.grid.element_type,
                                               param.mapping_degree,
                                               param.mapping_degree_coarse_grids,
                                               param.involves_h_multigrid());

  auto const function = std::make_shared<Coefficient<dim>>(n_components);

  // Dirichlet boundary conditions for all components (id = 0) and for one component (id = 3), and
  // Neumann boundary conditions.
  P.bc = std::make_shared<Poisson::BoundaryDescriptor<Problem<dim, n_components>::rank, dim>>();
  for(dealii::types::boundary_id id = 0; id < 2 * dim; ++id)
  {
    if(id == 0 or id == 3)
    {
      std::vector<bool> mask(n_components, id == 0);
      mask[n_components - 1] = true;
      P.bc->dirichlet_bc.emplace(id, function);
      P.bc->dirichlet_bc_component_mask.emplace(id, dealii::ComponentMask(mask));
    }
    else
      P.bc->neumann_bc.emplace(id, function);
  }

  P.field_functions = std::make_shared<Poisson::FieldFunctions<dim>>();
  P.field_functions->initial_solution =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(n_components);
  P.field_functions->right_hand_side = function;

  // silence the output of the setup
  std::ostringstream sink;
  std::streambuf *   buffer = std::cout.rdbuf(sink.rdbuf());
  P.op                      = std::make_shared<Poisson::Operator<dim, n_components, Number>>(
    P.grid, P.mapping, P.mg_mappings, P.bc, P.field_functions, P.param, "test", mpi_comm);
  P.op->setup();
  std::cout.rdbuf(buffer);

  return P;
}

template<int dim, int n_components>
void
run(Configuration const & config, MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  auto const cpu = create_problem<dim, n_components>(config, Device::CPU, mpi_comm);
  auto const gpu = create_problem<dim, n_components>(config, Device::GPU, mpi_comm);

  VectorType rhs, residual, solution_cpu, solution_gpu;
  for(VectorType * const vector : {&rhs, &residual, &solution_cpu, &solution_gpu})
    cpu.op->initialize_dof_vector(*vector);
  cpu.op->rhs(rhs);

  int const iterations_cpu = cpu.op->solve(solution_cpu, rhs, 0.0);
  int const iterations_gpu = gpu.op->solve(solution_gpu, rhs, 0.0);

  // The constrained values are set by solve().
  solution_cpu.zero_out_ghost_values();
  solution_gpu.zero_out_ghost_values();
  VectorType homogeneous(solution_gpu);
  cpu.op->get_constraints().set_zero(homogeneous);
  cpu.op->vmult(residual, homogeneous);
  residual -= rhs;
  cpu.op->get_constraints().set_zero(residual);
  cpu.op->get_constraints().set_zero(rhs);
  double const relative_residual = residual.l2_norm() / rhs.l2_norm();

  double const norm = solution_cpu.l2_norm();
  solution_gpu -= solution_cpu;
  double const difference = solution_gpu.l2_norm() / norm;

  bool const iterations_equal =
    std::abs(iterations_cpu - iterations_gpu) <= std::max(1, iterations_cpu / 50);
  bool const solution_equal = norm > 0.0 and difference < 1.0e-8;
  bool const residual_small = relative_residual < 1.0e-9;

  pcout << "  " << config.name << ", degree " << config.degree << ", " << n_components
        << " component(s): "
        << (iterations_equal and solution_equal and residual_small ? "OK" : "FAILED") << std::endl;
  if(std::getenv("VERBOSE") != nullptr or
     not(iterations_equal and solution_equal and residual_small))
    pcout << "    " << cpu.op->get_number_of_dofs() << " dofs, norm " << norm << ", iterations CPU "
          << iterations_cpu << ", GPU " << iterations_gpu << ", difference " << difference
          << ", residual " << relative_residual << std::endl;
}

template<int dim>
void
run_all(MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
  pcout << dim << "D:" << std::endl;

  std::vector<Configuration> configurations;
  for(auto const & [element_type, elements] : {std::make_pair(ElementType::Hypercube, "hypercubes"),
                                               std::make_pair(ElementType::Simplex, "simplices"),
                                               std::make_pair(ElementType::Mixed, "mixed")})
    for(unsigned int degree = 1; degree <= (element_type == ElementType::Mixed ? 2 : 3); ++degree)
    {
      std::string const name(elements);
      configurations.push_back({name + ", None", element_type, degree, Preconditioner::None});
      configurations.push_back({name + ", PointJacobi", element_type, degree});

      // The multigrid method on the device for hypercubes is different from the one on the CPU, see
      // the test poisson_device_solver. Only p-multigrid is implemented for several types of cells.
      if(element_type == ElementType::Hypercube)
        configurations.push_back({name + ", ph-multigrid on the CPU",
                                  element_type,
                                  degree,
                                  Preconditioner::Multigrid,
                                  MultigridType::phMG,
                                  Device::CPU});
      else if(element_type == ElementType::Simplex or degree > 1)
        for(Device const device : {Device::GPU, Device::CPU})
          configurations.push_back(
            {name + ", multigrid" + (device == Device::CPU ? " on the CPU" : ""),
             element_type,
             degree,
             Preconditioner::Multigrid,
             element_type == ElementType::Mixed ? MultigridType::pMG : MultigridType::phMG,
             device});
    }

  // discontinuous elements on hypercubes
  for(unsigned int degree = 1; degree <= 4; ++degree)
  {
    auto const add = [&](std::string const &  name,
                         Preconditioner const preconditioner,
                         MultigridType const  multigrid_type = MultigridType::Undefined) {
      configurations.push_back({"DG, hypercubes, " + name,
                                ElementType::Hypercube,
                                degree,
                                preconditioner,
                                multigrid_type,
                                Device::GPU,
                                true /* is_dg */});
    };
    add("None", Preconditioner::None);
    add("PointJacobi", Preconditioner::PointJacobi);
    add("cph-multigrid", Preconditioner::Multigrid, MultigridType::cphMG);
    if(degree > 1)
      add("ph-multigrid", Preconditioner::Multigrid, MultigridType::phMG);
    if(degree == 2)
    {
      add("h-multigrid", Preconditioner::Multigrid, MultigridType::hMG);
      add("cp-multigrid", Preconditioner::Multigrid, MultigridType::cpMG);
      add("pc-multigrid", Preconditioner::Multigrid, MultigridType::pcMG);
    }
  }

  // discontinuous elements on other types of cells
  for(auto const & [element_type, elements] : {std::make_pair(ElementType::Simplex, "simplices"),
                                               std::make_pair(ElementType::Mixed, "mixed")})
    for(unsigned int degree = 1; degree <= (element_type == ElementType::Mixed ? 2 : 3); ++degree)
    {
      auto const add = [&](std::string const &  name,
                           Preconditioner const preconditioner,
                           MultigridType const  multigrid_type = MultigridType::Undefined,
                           Device const         device         = Device::GPU) {
        configurations.push_back({"DG, " + std::string(elements) + ", " + name,
                                  element_type,
                                  degree,
                                  preconditioner,
                                  multigrid_type,
                                  device,
                                  true /* is_dg */});
      };
      add("None", Preconditioner::None);
      add("PointJacobi", Preconditioner::PointJacobi);
      if(element_type == ElementType::Mixed)
      {
        if(degree > 1)
          add("p-multigrid", Preconditioner::Multigrid, MultigridType::pMG);
        continue;
      }
      add("cph-multigrid", Preconditioner::Multigrid, MultigridType::cphMG);
      add("cph-multigrid on the CPU", Preconditioner::Multigrid, MultigridType::cphMG, Device::CPU);
      if(degree == 2)
      {
        add("ph-multigrid", Preconditioner::Multigrid, MultigridType::phMG);
        add("h-multigrid", Preconditioner::Multigrid, MultigridType::hMG);
        add("cp-multigrid", Preconditioner::Multigrid, MultigridType::cpMG);
        add("pc-multigrid", Preconditioner::Multigrid, MultigridType::pcMG);
      }
    }

  for(auto const & config : configurations)
  {
    run<dim, 1>(config, mpi_comm);
    if(config.degree == 2)
      run<dim, dim>(config, mpi_comm);
  }
}
} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  ExaDG::run_all<2>(MPI_COMM_WORLD);
  ExaDG::run_all<3>(MPI_COMM_WORLD);

  return 0;
}
