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

#ifndef EXADG_TESTS_GPU_STRUCTURE_SOLVER_H_
#define EXADG_TESTS_GPU_STRUCTURE_SOLVER_H_

/*
 * Compares the solvers of the structure module on the device (GPU, or CPU if deal.II is not
 * compiled for a GPU) with those on the CPU for linear and nonlinear problems, all material models,
 * and all preconditioners of the device. The curved mesh has hanging nodes in most cases, and the
 * problem has mass terms, body forces, tractions (also follower loads), and a Robin boundary. Some
 * cases are repeated for simplices (with hanging nodes as well) and for several types of cells.
 * Every problem is solved twice with different scaling factors of the mass terms, i.e. the
 * operators have to be updated.
 *   1. The numbers of iterations are equal (up to one iteration, or 2 % for hundreds of
 *      iterations, due to roundoff), or similar for algebraic multigrid.
 *   2. The solutions are equal up to the tolerance of the solver.
 *   3. The residual on the CPU of the solution calculated on the device is small.
 */

// C/C++
#include <cmath>
#include <functional>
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
#include <exadg/structure/material/library/compressible_neo_hookean.h>
#include <exadg/structure/material/library/incompressible_fibrous_tissue.h>
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/material/library/st_venant_kirchhoff.h>
#include <exadg/structure/material/stiffness_scaling.h>
#include <exadg/structure/spatial_discretization/operator.h>

namespace ExaDG
{
namespace
{
using Number     = double;
using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;

using Structure::MaterialType;
using Structure::Preconditioner;

struct Configuration
{
  std::string    name;
  MaterialType   material;
  bool           large_deformation     = true;
  unsigned int   degree                = 2;
  Preconditioner preconditioner        = Preconditioner::PointJacobi;
  MultigridType  multigrid_type        = MultigridType::Undefined;
  Device         preconditioner_device = Device::GPU;
  bool           spatial_integration   = false;
  bool           variable_stiffness    = false;
  bool           follower_loads        = false;
  bool           hanging_nodes         = true;
  ElementType    element_type          = ElementType::Hypercube;

  // vanishing normal component on a curved boundary instead of a vanishing cartesian component
  bool dirichlet_normal = false;

  // Algebraic multigrid: the aggregates on the device are different from the ones on the CPU, i.e.
  // the numbers of iterations are only similar. The solver of the coarsest level is replaced by AMG
  // if it is set to AMG, CG, or GMRES. MueLu needs more than 2000 unknowns to set up several
  // levels.
  MultigridCoarseGridSolver coarse_solver_amg = MultigridCoarseGridSolver::Chebyshev;
  std::string               smoother_amg      = "Chebyshev";
  unsigned int              n_cycles_amg      = 1;
  unsigned int              n_refine          = 1;

  bool
  uses_amg() const
  {
    return preconditioner == Preconditioner::AMG or
           coarse_solver_amg != MultigridCoarseGridSolver::Chebyshev;
  }
};

template<int dim>
class YoungsModulus : public dealii::Function<dim>
{
public:
  double
  value(dealii::Point<dim> const & p, unsigned int const) const final
  {
    return 100.0 * (1.0 + 2.0 * p[0] * p[1]);
  }
};

template<int dim>
struct Problem
{
  Structure::Parameters                               param;
  std::shared_ptr<Grid<dim>>                          grid;
  std::shared_ptr<dealii::Mapping<dim>>               mapping;
  std::shared_ptr<MultigridMappings<dim, Number>>     mg_mappings;
  std::shared_ptr<Structure::BoundaryDescriptor<dim>> bc;
  std::shared_ptr<Structure::FieldFunctions<dim>>     field_functions;
  std::shared_ptr<Structure::MaterialDescriptor>      materials;
  std::shared_ptr<Structure::Operator<dim, Number>>   op;
};

template<int dim>
std::shared_ptr<Structure::MaterialData>
create_material(Configuration const & config)
{
  using namespace Structure;

  Type2D const two_dim_type = dim == 2 ? Type2D::PlaneStrain : Type2D::Undefined;

  std::shared_ptr<dealii::Function<dim>> stiffness;
  if(config.variable_stiffness)
    stiffness = std::make_shared<YoungsModulus<dim>>();

  if(config.material == MaterialType::StVenantKirchhoff)
    return std::make_shared<StVenantKirchhoffData<dim>>(
      config.material, 100.0, 0.3, two_dim_type, stiffness);
  else if(config.material == MaterialType::CompressibleNeoHookean)
    return std::make_shared<CompressibleNeoHookeanData<dim>>(
      config.material, 100.0, 200.0, two_dim_type, stiffness);
  else if(config.material == MaterialType::IncompressibleNeoHookean)
    return std::make_shared<IncompressibleNeoHookeanData<dim>>(
      config.material, 100.0, 500.0, two_dim_type, stiffness);
  else
    return std::make_shared<IncompressibleFibrousTissueData<dim>>(config.material,
                                                                  100.0 /* shear modulus */,
                                                                  500.0 /* bulk modulus */,
                                                                  30.0 /* fiber angle */,
                                                                  0.9168 /* H_11 */,
                                                                  0.0759 /* H_22 */,
                                                                  0.0073 /* H_33 */,
                                                                  20.0 /* k_1 */,
                                                                  2.0 /* k_2 */,
                                                                  0.0 /* fiber switch limit */,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  nullptr,
                                                                  std::vector<unsigned int>(),
                                                                  0.0 /* point_tolerance */,
                                                                  two_dim_type);
}

template<int dim>
Problem<dim>
create_problem(Configuration const & config, Device const device, MPI_Comm const & mpi_comm)
{
  Problem<dim> P;
  auto &       param = P.param;

  param.problem_type         = Structure::ProblemType::Unsteady;
  param.density              = 1.0;
  param.start_time           = 0.0;
  param.end_time             = 1.0;
  param.time_step_size       = 1.0;
  param.large_deformation    = config.large_deformation;
  param.body_force           = true;
  param.pull_back_body_force = false;
  param.pull_back_traction   = config.follower_loads;
  param.spatial_integration  = config.spatial_integration;
  if(config.large_deformation)
    param.cache_level = Structure::CacheLevel::Scalars;

  bool const is_hypercube = config.element_type == ElementType::Hypercube;

  param.grid.triangulation_type =
    is_hypercube ? TriangulationType::Distributed : TriangulationType::FullyDistributed;
  param.grid.element_type    = config.element_type;
  param.grid.n_refine_global = config.element_type == ElementType::Mixed ? 0 : config.n_refine;
  param.grid.create_coarse_triangulations = config.element_type != ElementType::Mixed;
  param.degree                            = config.degree;
  param.mapping_degree                    = 2;
  param.mapping_degree_coarse_grids       = 2;

  param.newton_solver_data = Newton::SolverData(20, 1.0e-12, 1.0e-10);
  // The tangent of follower loads is not symmetric.
  param.solver_data = SolverData(
    10000, 1.0e-14, 1.0e-11, config.follower_loads ? LinearSolver::FGMRES : LinearSolver::CG, 200);

  param.update_preconditioner = true;
  param.preconditioner        = config.preconditioner;
  if(config.preconditioner == Preconditioner::Multigrid)
  {
    param.multigrid_data.type = config.multigrid_type;
    // also test the small levels on the GPU
    param.multigrid_data.min_unknowns_device   = 0;
    param.multigrid_data.coarse_problem.solver = MultigridCoarseGridSolver::CG;
    param.multigrid_data.coarse_problem.preconditioner =
      MultigridCoarseGridPreconditioner::PointJacobi;
    param.multigrid_data.coarse_problem.solver_data = SolverData(10000, 1.0e-14, 1.0e-6);

    if(config.coarse_solver_amg != MultigridCoarseGridSolver::Chebyshev)
    {
      param.multigrid_data.coarse_problem.solver         = config.coarse_solver_amg;
      param.multigrid_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::AMG;
    }
  }
  if(config.uses_amg())
  {
    auto & amg_data                  = param.multigrid_data.coarse_problem.amg_data;
    amg_data.ml_data.smoother_type   = config.smoother_amg;
    amg_data.ml_data.smoother_sweeps = 3;
    amg_data.ml_data.n_cycles        = config.n_cycles_amg;
    amg_data.min_unknowns_device     = 0;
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
        unsigned int const repetitions_mixed = config.uses_amg() ? (dim == 2 ? 24 : 8) : 3;
        std::vector<unsigned int> const repetitions(
          dim, config.element_type == ElementType::Mixed ? repetitions_mixed : 1);
        create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, config.element_type, true);
        for(auto const & cell : tria.active_cell_iterators())
          cell->set_material_id(0);
      }
      tria.refine_global(n_refine_global);
    };

  P.grid = std::make_shared<Grid<dim>>();
  GridUtilities::create_triangulation_with_multigrid<dim>(
    *P.grid, mpi_comm, param.grid, param.involves_h_multigrid(), create_triangulation, {});

  // hanging nodes
  if(config.hanging_nodes and config.element_type != ElementType::Mixed)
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

  auto const zero = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);

  dealii::Vector<double> load(dim);
  for(unsigned int d = 0; d < dim; ++d)
    load[d] = 1.0 * (d + 1);
  auto const constant = std::make_shared<dealii::Functions::ConstantFunction<dim>>(load);

  // Dirichlet boundary conditions for all components (id = 0) and for one component (id = 3, a
  // cartesian or the normal one), Robin boundary conditions in normal direction (id = 2), and
  // tractions. Robin boundary conditions and tractions are not implemented for spatial integration.
  P.bc = std::make_shared<Structure::BoundaryDescriptor<dim>>();
  for(dealii::types::boundary_id id = 0; id < 2 * dim; ++id)
  {
    if(id == 3 and config.dirichlet_normal)
      P.bc->dirichlet_normal_bc.insert(id);
    else if(id == 0 or id == 3)
    {
      std::vector<bool> mask(dim, id == 0);
      mask[1] = true;
      P.bc->dirichlet_bc.emplace(id, zero);
      P.bc->dirichlet_bc_initial_acceleration.emplace(id, zero);
      P.bc->dirichlet_bc_component_mask.emplace(id, dealii::ComponentMask(mask));
    }
    else if(id == 2 and not(config.spatial_integration))
      P.bc->robin_bc.emplace(id, Structure::RobinParameters(false, true, 3.0, 50.0, 0.0, 0.0));
    else
    {
      if(config.spatial_integration)
        P.bc->neumann_bc.emplace(id, zero);
      else
        P.bc->neumann_bc.emplace(id, constant);
    }
  }

  P.field_functions                       = std::make_shared<Structure::FieldFunctions<dim>>();
  P.field_functions->right_hand_side      = constant;
  P.field_functions->initial_displacement = zero;
  P.field_functions->initial_velocity     = zero;

  P.materials = std::make_shared<Structure::MaterialDescriptor>();
  P.materials->emplace(0, create_material<dim>(config));

  // silence the output of the setup
  std::ostringstream sink;
  std::streambuf *   buffer = std::cout.rdbuf(sink.rdbuf());
  P.op                      = std::make_shared<Structure::Operator<dim, Number>>(P.grid,
                                                            P.mapping,
                                                            P.mg_mappings,
                                                            P.bc,
                                                            P.field_functions,
                                                            P.materials,
                                                            P.param,
                                                            "test",
                                                            false,
                                                            false,
                                                            mpi_comm);
  P.op->setup();
  std::cout.rdbuf(buffer);

  return P;
}

struct Iterations
{
  unsigned int newton = 0;
  unsigned int linear = 0;
};

template<int dim>
Iterations
solve(Problem<dim> const & problem, VectorType & solution, double const factor)
{
  auto const & op = *problem.op;

  double const factor_acceleration = 40.0 * factor, factor_velocity = 5.0 * factor;

  Iterations iterations;
  if(problem.param.large_deformation)
  {
    VectorType const_vector;
    op.initialize_dof_vector(const_vector);
    std::tie(iterations.newton, iterations.linear) =
      op.solve_nonlinear(solution, const_vector, factor_acceleration, factor_velocity, 0.0, true);
  }
  else
  {
    VectorType rhs;
    op.initialize_dof_vector(rhs);
    op.rhs(rhs, 0.0);
    iterations.linear =
      op.solve_linear(solution, rhs, factor_acceleration, factor_velocity, 0.0, true);
  }

  return iterations;
}

// The residual on the CPU relative to the one of a vanishing displacement.
template<int dim>
double
calculate_residual(Problem<dim> const & problem, VectorType const & solution, double const factor)
{
  auto const & op = *problem.op;

  auto const evaluate = [&](VectorType const & displacement) {
    VectorType residual, zero;
    op.initialize_dof_vector(residual);
    op.initialize_dof_vector(zero);
    if(problem.param.large_deformation)
      op.evaluate_nonlinear_residual(
        residual, displacement, zero, 40.0 * factor, 5.0 * factor, 0.0);
    else
    {
      VectorType rhs;
      op.initialize_dof_vector(rhs);
      op.rhs(rhs, 0.0);
      op.update_elasticity_operator(40.0 * factor, 5.0 * factor, 0.0);
      op.apply_elasticity_operator(residual, displacement);
      residual -= rhs;
    }
    op.get_affine_constraints().set_zero(residual);
    return residual.l2_norm();
  };

  VectorType zero;
  op.initialize_dof_vector(zero);
  return evaluate(solution) / evaluate(zero);
}

template<int dim>
void
run(Configuration const & config, MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  bool const verbose = std::getenv("VERBOSE") != nullptr;

  Problem<dim> const cpu = create_problem<dim>(config, Device::CPU, mpi_comm);
  Problem<dim> const gpu = create_problem<dim>(config, Device::GPU, mpi_comm);

  bool iterations_equal = true, solution_equal = true, residual_small = true;

  for(double const factor : {1.0, 3.0})
  {
    VectorType solution_cpu, solution_gpu;
    cpu.op->initialize_dof_vector(solution_cpu);
    gpu.op->initialize_dof_vector(solution_gpu);

    Iterations const iterations_cpu = solve(cpu, solution_cpu, factor);
    Iterations const iterations_gpu = solve(gpu, solution_gpu, factor);

    double const residual = calculate_residual(cpu, solution_gpu, factor);

    double const norm = solution_cpu.l2_norm();
    solution_gpu -= solution_cpu;
    double const difference = solution_gpu.l2_norm() / norm;

    // one iteration per linear system, or 2 % for hundreds of iterations
    int const n_linear_systems = std::max(1u, iterations_cpu.newton);
    int const n_iterations     = iterations_cpu.linear;
    // The iterations with ILU as smoother strongly depend on roundoff, i.e. also on the BLAS
    // library.
    int const divisor_amg = config.smoother_amg == "ILU" ? 2 : 4;
    int const tolerance   = config.uses_amg() ? 2 * n_linear_systems + n_iterations / divisor_amg :
                                                std::max(n_linear_systems, n_iterations / 50);
    iterations_equal =
      iterations_equal and iterations_cpu.newton == iterations_gpu.newton and
      std::abs(int(iterations_cpu.linear) - int(iterations_gpu.linear)) <= tolerance;
    solution_equal = solution_equal and norm > 0.0 and difference < 1.0e-8;
    residual_small = residual_small and residual < 1.0e-9;

    if(verbose)
      pcout << "    " << cpu.op->get_number_of_dofs() << " dofs, norm " << norm
            << ", iterations CPU " << iterations_cpu.newton << "/" << iterations_cpu.linear
            << ", GPU " << iterations_gpu.newton << "/" << iterations_gpu.linear << ", difference "
            << difference << ", residual " << residual << std::endl;
  }

  pcout << "  " << config.name << ": iterations " << (iterations_equal ? "OK" : "FAILED")
        << ", solution " << (solution_equal ? "OK" : "FAILED") << ", residual "
        << (residual_small ? "OK" : "FAILED") << std::endl;
}

// Adds a modified copy of a configuration.
void
add(std::vector<Configuration> &                 configurations,
    Configuration                                config,
    std::string const &                          name,
    std::function<void(Configuration &)> const & modify)
{
  config.name += name;
  modify(config);
  configurations.push_back(config);
}

template<int dim>
void
run_all(std::vector<Configuration> const & configurations, MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
  pcout << "dim = " << dim << std::endl;

  for(auto const & config : configurations)
    run<dim>(config, mpi_comm);
}

template<int dim>
std::vector<Configuration>
create_configurations();

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  using namespace ExaDG;

  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    run_all<2>(create_configurations<2>(), MPI_COMM_WORLD);
    run_all<3>(create_configurations<3>(), MPI_COMM_WORLD);
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}

#endif /* EXADG_TESTS_GPU_STRUCTURE_SOLVER_H_ */
