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

// Compares Poisson::Operator with Device = GPU and Device = CPU for scalar and vector-valued
// problems with periodic boundaries, hanging nodes, and inhomogeneous Dirichlet boundary
// conditions. In the vector-valued case, one of the Dirichlet boundaries only constrains the first
// component. The solver on the GPU is tested for all ways in which the MPI ranks may share the GPU:
// all ranks use it through one of them, groups of two ranks, and every rank uses it directly.

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/numerics/vector_tools.h>

// C/C++
#include <sstream>

// ExaDG
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/poisson/spatial_discretization/operator.h>

#include "periodic_mesh.h"

using namespace ExaDG;

// Periodic except for the last direction, where all components vanish at x = -1 and the normal
// derivative vanishes at x = 1.
template<int dim>
class Solution : public dealii::Function<dim>
{
public:
  Solution(unsigned int const n_components, bool const right_hand_side = false)
    : dealii::Function<dim>(n_components),
      factor(right_hand_side ? pi * pi * (dim - 1) + pi * pi / 16.0 : 1.0)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    double result = factor * std::cos(0.25 * pi * (p[dim - 1] - 1.0));
    for(unsigned int d = 0; d < dim - 1; ++d)
      result *= std::sin(pi * p[d] + 1.0 + d + component);
    return result;
  }

private:
  static double constexpr pi = dealii::numbers::PI;

  double const factor;
};

template<int dim, int n_components, typename Number>
void
test(unsigned int const degree, LocalRefinement const local_refinement)
{
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  MPI_Comm const             mpi_comm = MPI_COMM_WORLD;
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  pcout << dim << "D, degree " << degree << ", " << n_components << " component(s), "
        << (std::is_same_v<Number, double> ? "double" : "float") << ", "
        << (local_refinement == LocalRefinement::None ? "no hanging nodes" : "hanging nodes") << ":"
        << std::endl;

  double const tolerance = std::is_same_v<Number, double> ? 1.e-10 : 1.e-5;

  Poisson::Parameters param;
  param.right_hand_side                      = true;
  param.grid.triangulation_type              = TriangulationType::Distributed;
  param.grid.element_type                    = ElementType::Hypercube;
  param.grid.n_refine_global                 = dim == 2 ? 3 : 2;
  param.grid.create_coarse_triangulations    = true;
  param.mapping_degree                       = 2;
  param.mapping_degree_coarse_grids          = 2;
  param.spatial_discretization               = Poisson::SpatialDiscretization::CG;
  param.degree                               = degree;
  param.solver_data                          = SolverData(1e4, 1.e-20, tolerance, LinearSolver::CG);
  param.multigrid_data.type                  = MultigridType::hMG;
  param.multigrid_data.coarse_problem.solver = MultigridCoarseGridSolver::CG;
  param.multigrid_data.coarse_problem.preconditioner =
    MultigridCoarseGridPreconditioner::PointJacobi;

  auto const grid = std::make_shared<Grid<dim>>();
  GridUtilities::create_triangulation_with_multigrid<dim>(
    *grid,
    mpi_comm,
    param.grid,
    true /* involves_h_multigrid */,
    [&](dealii::Triangulation<dim> &            triangulation,
        GridUtilities::PeriodicFacePairs<dim> & periodic_face_pairs,
        unsigned int const                      n_refine_global,
        std::vector<unsigned int> const &) {
      create_periodic_mesh(
        triangulation, periodic_face_pairs, 1, n_refine_global, local_refinement);
    },
    {} /* vector_local_refinements */);

  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;
  GridUtilities::create_mapping_with_multigrid(mapping,
                                               multigrid_mappings,
                                               param.grid.element_type,
                                               param.mapping_degree,
                                               param.mapping_degree_coarse_grids,
                                               true /* involves_h_multigrid */);

  unsigned int constexpr rank = n_components == 1 ? 0 : 1;

  auto const solution_function = std::make_shared<Solution<dim>>(n_components);

  auto const boundary_descriptor = std::make_shared<Poisson::BoundaryDescriptor<rank, dim>>();
  for(dealii::types::boundary_id const id : {2 * (dim - 1), 2 * (dim - 1) + 1})
    boundary_descriptor->dirichlet_bc[id] = solution_function;
  if(n_components > 1)
  {
    std::vector<bool> mask(n_components, false);
    mask[0] = true;
    boundary_descriptor->dirichlet_bc_component_mask[2 * (dim - 1) + 1] =
      dealii::ComponentMask(mask);
  }

  auto const field_functions = std::make_shared<Poisson::FieldFunctions<dim>>();
  field_functions->initial_solution =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(n_components);
  field_functions->right_hand_side = std::make_shared<Solution<dim>>(n_components, true);

  auto const solve = [&](Device const                  device,
                         Device const                  preconditioner_device,
                         Poisson::Preconditioner const preconditioner,
                         unsigned int const            n_ranks_per_device,
                         VectorType &                  solution) {
    Portable::RankGroup::set_max_size(n_ranks_per_device);
    param.device                = device;
    param.preconditioner_device = preconditioner_device;
    param.preconditioner        = preconditioner;
    param.check();

    // no output of the operator
    std::cout.setstate(std::ios_base::failbit);
    Poisson::Operator<dim, n_components, Number> poisson_operator(grid,
                                                                  mapping,
                                                                  multigrid_mappings,
                                                                  boundary_descriptor,
                                                                  field_functions,
                                                                  param,
                                                                  "Poisson",
                                                                  mpi_comm);
    poisson_operator.setup();
    std::cout.clear();

    VectorType rhs;
    poisson_operator.initialize_dof_vector(rhs);
    poisson_operator.initialize_dof_vector(solution);
    poisson_operator.rhs(rhs);
    unsigned int const n_iterations = poisson_operator.solve(solution, rhs, 0.0 /* time */);

    dealii::Vector<double> error_per_cell(grid->triangulation->n_active_cells());
    dealii::LinearAlgebra::distributed::Vector<double> solution_double;
    solution_double = solution;
    solution_double.update_ghost_values();
    dealii::VectorTools::integrate_difference(*mapping,
                                              poisson_operator.get_dof_handler(),
                                              solution_double,
                                              *solution_function,
                                              error_per_cell,
                                              dealii::QGauss<dim>(degree + 2),
                                              dealii::VectorTools::L2_norm);
    double const error = dealii::VectorTools::compute_global_error(*grid->triangulation,
                                                                   error_per_cell,
                                                                   dealii::VectorTools::L2_norm);

    return std::make_pair(n_iterations, error);
  };

  auto const run = [&](Device const                  preconditioner_device,
                       Poisson::Preconditioner const preconditioner,
                       std::string const &           name) {
    // Preconditioner::None on the CPU dereferences a null pointer (assertion in Debug)
    bool const has_same_preconditioner = preconditioner != Poisson::Preconditioner::None;

    VectorType solution, solution_reference;
    auto const [n_iterations_reference, error_reference] =
      solve(Device::CPU,
            Device::CPU,
            has_same_preconditioner ? preconditioner : Poisson::Preconditioner::PointJacobi,
            1,
            solution_reference);

    bool solution_ok = true, error_ok = true, iterations_ok = true;

    std::ostringstream details;
    for(unsigned int const n_ranks_per_device : {0, 1, 2})
    {
      auto const [n_iterations, error] =
        solve(Device::GPU, preconditioner_device, preconditioner, n_ranks_per_device, solution);

      solution -= solution_reference;
      double const difference = solution.l2_norm() / solution_reference.l2_norm();

      solution_ok = solution_ok and difference < 1.e2 * tolerance;
      error_ok    = error_ok and error < 0.05;
      iterations_ok =
        iterations_ok and (not(has_same_preconditioner) or
                           std::abs(int(n_iterations) - int(n_iterations_reference)) <= 3);

      details << "    ranks per GPU " << n_ranks_per_device << ": difference to CPU " << difference
              << ", error " << error << " (CPU " << error_reference << "), iterations "
              << n_iterations << " (CPU " << n_iterations_reference << ")" << std::endl;
    }

    pcout << "  " << name << ": solution " << (solution_ok ? "ok" : "WRONG") << ", error "
          << (error_ok ? "ok" : "WRONG") << ", iterations " << (iterations_ok ? "ok" : "WRONG")
          << std::endl;
    if(not(solution_ok and error_ok and iterations_ok) or std::getenv("EXADG_TEST_VERBOSE"))
      pcout << details.str();
  };

  run(Device::GPU, Poisson::Preconditioner::None, "None");
  run(Device::GPU, Poisson::Preconditioner::PointJacobi, "PointJacobi");
  run(Device::GPU, Poisson::Preconditioner::Multigrid, "Multigrid");
  run(Device::CPU, Poisson::Preconditioner::Multigrid, "Multigrid on the CPU");

  // all ranks have to notice that the solver does not converge
  {
    SolverData const solver_data = param.solver_data;
    param.solver_data.max_iter   = 2;

    unsigned int n_ranks_stopped = 0;
    try
    {
      VectorType solution;
      solve(Device::GPU, Device::GPU, Poisson::Preconditioner::PointJacobi, 0, solution);
    }
    catch(dealii::SolverControl::NoConvergence const & exception)
    {
      n_ranks_stopped = exception.last_step == 2 ? 1 : 0;
    }
    n_ranks_stopped = dealii::Utilities::MPI::sum(n_ranks_stopped, mpi_comm);
    pcout << "  Too few iterations: "
          << (n_ranks_stopped == dealii::Utilities::MPI::n_mpi_processes(mpi_comm) ?
                "stopped as expected" :
                "did not stop")
          << std::endl;

    param.solver_data = solver_data;
  }

  // no Dirichlet boundary for the other components
  if(n_components > 1)
  {
    boundary_descriptor->dirichlet_bc_component_mask[2 * (dim - 1)] =
      boundary_descriptor->dirichlet_bc_component_mask[2 * (dim - 1) + 1];

    std::string message = "did not stop";
    try
    {
      VectorType solution;
      solve(Device::GPU, Device::GPU, Poisson::Preconditioner::PointJacobi, 0, solution);
    }
    catch(dealii::ExcMessage const & exception)
    {
      std::cout.clear();
      message = std::string(exception.what()).find("without Dirichlet") != std::string::npos ?
                  "stopped as expected" :
                  exception.what();
    }
    pcout << "  Component without Dirichlet boundary: " << message << std::endl;
  }
}

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  // the message is checked by the test
  dealii::deal_II_exceptions::disable_abort_on_exception();

  test<2, 1, double>(3, LocalRefinement::None);
  test<2, 1, double>(2, LocalRefinement::Symmetric);
  test<2, 2, double>(4, LocalRefinement::Symmetric);
  test<2, 2, float>(3, LocalRefinement::Symmetric);
  test<3, 1, double>(3, LocalRefinement::Symmetric);
  test<3, 1, float>(2, LocalRefinement::None);
  test<3, 3, double>(2, LocalRefinement::Symmetric);
  test<3, 3, float>(3, LocalRefinement::None);

  return 0;
}
