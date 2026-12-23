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
 * Verifies the nonlinear structure operator on meshes with several types of
 * cells for all materials. The displacement and the test function are quadratic
 * polynomials contained in the finite element space on all meshes. Hence:
 *   1. The virtual work and the strain energy equal those on a hypercube mesh
 *      up to the quadrature error. The virtual work equals the directional
 *      derivative of the strain energy.
 *   2. The tangent equals a finite difference of the residual, including
 *      follower loads and a Robin boundary.
 *   3. The matrix-based operator equals the matrix-free operator.
 *   4. The Jacobian determinant and the maximum principal stress of an affine
 *      displacement are constant and equal those on a hypercube mesh.
 */

// C/C++
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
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

// Quadratic polynomial that vanishes at x = 0.
template<int dim>
class QuadraticFunction : public dealii::Function<dim>
{
public:
  QuadraticFunction(double const scale, double const shift)
    : dealii::Function<dim>(dim), scale(scale), shift(shift)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    double sum = shift;
    for(unsigned int d = 0; d < dim; ++d)
      sum += (0.3 + 0.2 * ((c + d) % dim)) * p[d];
    return scale * p[0] * sum * (c == 1 ? -0.5 : 1.0);
  }

private:
  double const scale, shift;
};

// Affine function that vanishes at x = 0.
template<int dim>
class AffineFunction : public dealii::Function<dim>
{
public:
  AffineFunction() : dealii::Function<dim>(dim)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    return (c == 0 ? 0.2 : 0.1) * p[0];
  }
};

struct Configuration
{
  Structure::MaterialType material;
  bool                    spatial_integration  = false;
  bool                    stiffness_scaling    = false;
  bool                    loads                = false;
  bool                    pull_back_body_force = false;
  Structure::CacheLevel   cache_level          = Structure::CacheLevel::None;
  bool                    stable_formulation   = false;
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

  std::shared_ptr<StiffnessScalingHook<dim> const> hook;
  if(config.stiffness_scaling)
  {
    MeshStiffeningData stiffening;
    stiffening.c_min               = 1.0;
    stiffening.c_max               = 20.0;
    stiffening.c_0                 = 10.0;
    stiffening.jacobian_stiffening = JacobianStiffeningType::InversePower;
    stiffening.exponent_jacobian   = 2.0;
    stiffening.jacobian_min        = 0.05;
    hook                           = make_mesh_stiffening_hook<dim>(stiffening);
  }

  if(config.material == MaterialType::StVenantKirchhoff)
    return std::make_shared<StVenantKirchhoffData<dim>>(config.material, 100.0, 0.3, two_dim_type);
  else if(config.material == MaterialType::CompressibleNeoHookean)
    return std::make_shared<CompressibleNeoHookeanData<dim>>(
      config.material, 100.0, 200.0, two_dim_type, nullptr, nullptr, hook);
  else if(config.material == MaterialType::IncompressibleNeoHookean)
    return std::make_shared<IncompressibleNeoHookeanData<dim>>(
      config.material, 100.0, 500.0, two_dim_type, nullptr, nullptr, hook);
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
create_problem(Configuration const & config,
               ElementType const     element_type,
               bool const            matrix_based,
               MPI_Comm const &      mpi_comm)
{
  Problem<dim> P;
  auto &       param = P.param;

  param.problem_type         = Structure::ProblemType::Unsteady;
  param.density              = 1.0;
  param.start_time           = 0.0;
  param.end_time             = 1.0;
  param.time_step_size       = 1.0;
  param.large_deformation    = true;
  param.body_force           = config.loads;
  param.pull_back_body_force = config.pull_back_body_force;
  param.pull_back_traction   = config.loads;
  param.spatial_integration  = config.spatial_integration;
  param.cache_level          = config.cache_level;
  param.stable_formulation   = config.stable_formulation;

  param.grid.triangulation_type     = TriangulationType::FullyDistributed;
  param.grid.element_type           = element_type;
  param.grid.n_refine_global        = 0;
  param.degree                      = 2;
  param.mapping_degree              = 2;
  param.mapping_degree_coarse_grids = 2;

  param.use_matrix_based_operator = matrix_based;
#ifdef DEAL_II_WITH_TRILINOS
  param.sparse_matrix_type = SparseMatrixType::Trilinos;
#else
  param.sparse_matrix_type = SparseMatrixType::PETSc;
#endif

  param.solver_data    = SolverData(1000, 1.0e-12, 1.0e-8, LinearSolver::FGMRES, 30);
  param.preconditioner = Structure::Preconditioner::PointJacobi;
  param.check();

  auto const create_triangulation =
    [&](
      dealii::Triangulation<dim> & tria,
      std::vector<
        dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>> &,
      unsigned int const,
      std::vector<unsigned int> const &) {
      dealii::Point<dim> p1, p2;
      for(unsigned int d = 0; d < dim; ++d)
        p2[d] = 1.0;
      // four layers in the last direction contain all types of cells in 3d
      std::vector<unsigned int> repetitions(dim, dim == 2 ? 4 : 2);
      repetitions[dim - 1] = 4;
      create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, element_type, true);
      for(auto const & cell : tria.active_cell_iterators())
        cell->set_material_id(0);
    };

  P.grid = std::make_shared<Grid<dim>>();
  GridUtilities::create_triangulation_with_multigrid<dim>(
    *P.grid, mpi_comm, param.grid, false, create_triangulation, {});
  GridUtilities::create_mapping_with_multigrid(P.mapping,
                                               P.mg_mappings,
                                               param.grid.element_type,
                                               param.mapping_degree,
                                               param.mapping_degree_coarse_grids,
                                               false);

  auto const zero = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);

  dealii::Tensor<1, dim> load;
  for(unsigned int d = 0; d < dim and config.loads; ++d)
    load[d] = 10.0 * (d + 1);
  auto const constant = std::make_shared<dealii::Functions::ConstantFunction<dim>>(
    dealii::Vector<double>(load.begin_raw(), load.end_raw()));

  P.bc = std::make_shared<Structure::BoundaryDescriptor<dim>>();
  P.bc->dirichlet_bc.emplace(0, zero);
  P.bc->dirichlet_bc_initial_acceleration.emplace(0, zero);
  P.bc->dirichlet_bc_component_mask.emplace(0, dealii::ComponentMask(dim, true));
  for(dealii::types::boundary_id id = 1; id < 2 * dim; ++id)
  {
    if(id == 2 and config.loads)
      P.bc->robin_bc.emplace(id, Structure::RobinParameters(false, true, 0.0, 50.0, 20.0, 0.0));
    else
      P.bc->neumann_bc.emplace(id, constant);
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
                                                            true,
                                                            true,
                                                            mpi_comm);
  P.op->setup();
  std::cout.rdbuf(buffer);

  return P;
}

template<int dim>
VectorType
interpolate(Structure::Operator<dim, Number> const & op, double const scale, double const shift)
{
  VectorType vector;
  op.initialize_dof_vector(vector);
  dealii::VectorTools::interpolate(op.get_mapping(),
                                   op.get_dof_handler(),
                                   QuadraticFunction<dim>(scale, shift),
                                   vector);
  return vector;
}

struct Results
{
  double virtual_work = 0.0;
  double energy       = 0.0;
  double derivative   = 0.0;
  double tangent      = 0.0;
  double matrix       = 0.0;

  // minimum and maximum over the mesh
  std::pair<double, double> jacobian;
  std::pair<double, double> stress;
};

template<int dim>
Results
evaluate(Configuration const & config, ElementType const element_type, MPI_Comm const & mpi_comm)
{
  Problem<dim> const problem = create_problem<dim>(config, element_type, false, mpi_comm);
  auto const &       op      = *problem.op;

  VectorType const u = interpolate(op, 0.2, 0.5);
  VectorType const v = interpolate(op, 1.0, -0.4);

  VectorType zero, residual, residual_plus, residual_minus, Kv;
  op.initialize_dof_vector(zero);
  residual       = zero;
  residual_plus  = zero;
  residual_minus = zero;
  Kv             = zero;

  Results results;

  op.evaluate_nonlinear_residual(residual, u, zero, 0.0, 0.0, 0.0);
  results.virtual_work = residual * v;
  results.energy       = op.compute_step_mechanical_diagnostics(u, zero).elastic_energy;

  double const epsilon = 1.0e-5;
  VectorType   u_plus = u, u_minus = u;
  u_plus.add(epsilon, v);
  u_minus.add(-epsilon, v);
  op.evaluate_nonlinear_residual(residual_plus, u_plus, zero, 0.0, 0.0, 0.0);
  op.evaluate_nonlinear_residual(residual_minus, u_minus, zero, 0.0, 0.0, 0.0);
  results.derivative = (op.compute_step_mechanical_diagnostics(u_plus, zero).elastic_energy -
                        op.compute_step_mechanical_diagnostics(u_minus, zero).elastic_energy) /
                       (2.0 * epsilon);
  residual_plus -= residual_minus;
  residual_plus /= 2.0 * epsilon;

  op.set_solution_linearization(u);
  op.apply_elasticity_operator(Kv, v);
  residual_plus -= Kv;
  results.tangent = residual_plus.l2_norm() / Kv.l2_norm();

  VectorType affine(zero), scalar;
  dealii::VectorTools::interpolate(op.get_mapping(),
                                   op.get_dof_handler(),
                                   AffineFunction<dim>(),
                                   affine);
  op.initialize_dof_vector_scalar_postprocessing(scalar);
  auto const get_range = [&]() {
    auto const range = std::minmax_element(scalar.begin(), scalar.end());
    return std::make_pair(dealii::Utilities::MPI::min(*range.first, mpi_comm),
                          dealii::Utilities::MPI::max(*range.second, mpi_comm));
  };
  op.compute_displacement_jacobian(scalar, affine);
  results.jacobian = get_range();
  op.compute_max_principal_stress(scalar, affine);
  results.stress = get_range();

  Problem<dim> const problem_matrix = create_problem<dim>(config, element_type, true, mpi_comm);
  VectorType         Kv_matrix(zero);
  problem_matrix.op->set_solution_linearization(u);
  problem_matrix.op->update_elasticity_operator(0.0, 0.0, 0.0);
  problem_matrix.op->assemble_matrix_if_matrix_based();
  problem_matrix.op->apply_elasticity_operator(Kv_matrix, v);
  Kv_matrix -= Kv;
  results.matrix = Kv_matrix.l2_norm() / Kv.l2_norm();

  return results;
}

template<int dim>
void
run(MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  bool const verbose = std::getenv("VERBOSE") != nullptr;

  using Structure::CacheLevel;
  using Structure::MaterialType;

  std::vector<Configuration> configurations;
  for(auto const material : {MaterialType::StVenantKirchhoff,
                             MaterialType::CompressibleNeoHookean,
                             MaterialType::IncompressibleNeoHookean,
                             MaterialType::IncompressibleFibrousTissue})
  {
    if(material == MaterialType::IncompressibleFibrousTissue and dim != 3)
      continue;

    configurations.push_back({material});
    configurations.push_back({material, false, false, true});
    configurations.push_back({material, false, false, true, true});
    if(material != MaterialType::StVenantKirchhoff)
    {
      configurations.push_back({material, false, false, false, false, CacheLevel::Scalars, true});
      configurations.push_back({material, true, false, false, false, CacheLevel::Scalars});
      configurations.push_back(
        {material, true, false, false, false, CacheLevel::ScalarsAndTensors});
    }
    if(material == MaterialType::CompressibleNeoHookean or
       material == MaterialType::IncompressibleNeoHookean)
      configurations.push_back({material, false, true, false, false, CacheLevel::Scalars});
  }

  for(auto const & config : configurations)
  {
    pcout << "  " << Utilities::enum_to_string(config.material)
          << (config.spatial_integration ? ", spatial integration" : "")
          << (config.stiffness_scaling ? ", stiffness scaling" : "")
          << (config.stable_formulation ? ", stable formulation" : "")
          << (config.loads ? ", loads" : "")
          << (config.pull_back_body_force ? ", pull back body force" : "") << ", cache level "
          << Utilities::enum_to_string(config.cache_level) << std::endl;

    Results const reference = evaluate<dim>(config, ElementType::Hypercube, mpi_comm);
    for(auto const type : {ElementType::Hypercube, ElementType::Simplex, ElementType::Mixed})
    {
      if(type != ElementType::Mixed and not verbose)
        continue;

      Results const results = evaluate<dim>(config, type, mpi_comm);

      double const work       = std::abs(results.virtual_work / reference.virtual_work - 1.0);
      double const energy     = std::abs(results.energy / reference.energy - 1.0);
      double const derivative = std::abs(results.derivative / results.virtual_work - 1.0);

      auto const deviation = [](std::pair<double, double> const & range,
                                std::pair<double, double> const & range_reference) {
        return std::max(std::abs(range.first / range_reference.first - 1.0),
                        std::abs(range.second / range_reference.first - 1.0));
      };
      double const jacobian = deviation(results.jacobian, reference.jacobian);
      double const stress   = deviation(results.stress, reference.stress);

      if(verbose)
        pcout << "    " << Utilities::enum_to_string(type) << " work " << work << " energy "
              << energy << " derivative " << derivative << " tangent " << results.tangent
              << " matrix " << results.matrix << " jacobian " << jacobian << " stress " << stress
              << " (" << reference.stress.first << ")" << std::endl;

      // The scaling of the stiffness depends on the mesh. The tangent does not
      // contain the derivative of the body force with respect to J. Powers of J
      // are approximated in the stress and the tangent if they are not stored.
      bool const   J_pow_approximated   = config.cache_level == Structure::CacheLevel::None;
      double const tolerance_tangent    = J_pow_approximated ? 1.0e-3 : 1.0e-6;
      double const tolerance_derivative = J_pow_approximated ? 5.0e-3 : 1.0e-6;
      if(type == ElementType::Mixed)
        pcout << "    virtual work: "
              << (config.stiffness_scaling ? "-" : (work < 1.0e-3 ? "ok" : "FAILED"))
              << ", strain energy: "
              << (config.stiffness_scaling ? "-" : (energy < 1.0e-3 ? "ok" : "FAILED"))
              << ", energy derivative: "
              << (config.loads ? "-" : (derivative < tolerance_derivative ? "ok" : "FAILED"))
              << ", tangent: "
              << (config.pull_back_body_force ?
                    "-" :
                    (results.tangent < tolerance_tangent ? "ok" : "FAILED"))
              << ", matrix: " << (results.matrix < 1.0e-10 ? "ok" : "FAILED")
              << ", Jacobian: " << (jacobian < 1.0e-9 ? "ok" : "FAILED") << ", principal stress: "
              << (config.stiffness_scaling ? "-" : (stress < 1.0e-4 ? "ok" : "FAILED"))
              << std::endl;
    }
  }
}
} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  bool const is_root = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;

  if(is_root)
    std::cout << "2d:" << std::endl;
  ExaDG::run<2>(MPI_COMM_WORLD);

  if(is_root)
    std::cout << "3d:" << std::endl;
  ExaDG::run<3>(MPI_COMM_WORLD);

  return 0;
}
