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
 * Verifies single-state consistency of Structure::Operator across all three
 * CacheLevel variants (None, Scalars, ScalarsAndTensors) for both material and
 * spatial integration (matrix-free and matrix-based):
 *  1) Evaluating the nonlinear residual at a distinct trial state d_trial != d_lin
 *     must not alter the linearized tangent operator K(d_lin).
 *  2) Computing the unconstrained tangent diagonal at d_trial != d_lin must not
 *     mutate the active linearization state d_lin.
 *  3) Updating deformation-dependent stiffness scaling c_J(d_stiff) must refresh
 *     all cached linearization quantities (c1, c2, S, tau) and assembled matrices
 *     at the active d_lin without requiring an extra set_solution_linearization().
 */

// C/C++
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/grid/deformed_cube_manifold.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/material/stiffness_scaling.h>
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/utilities/enum_utilities.h>

namespace ExaDG
{
namespace
{
constexpr int dim = 3;
using Number      = double;
using VectorType  = dealii::LinearAlgebra::distributed::Vector<Number>;

class SmoothDisplacementField : public dealii::Function<dim>
{
public:
  explicit SmoothDisplacementField(double const scale_in)
    : dealii::Function<dim>(dim), scale(scale_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const override
  {
    double const sx = std::sin(dealii::numbers::PI * p[0]);
    if(c == 0)
      return scale * (-0.18 * p[0] * (1.0 - 0.3 * p[1]));
    else if(c == 1)
      return scale * (0.14 * sx * (0.2 + p[1]));
    else
      return scale * (-0.10 * p[2] * sx);
  }

private:
  double scale;
};

struct OperatorBundle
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

OperatorBundle
build_operator(Structure::CacheLevel const cache_level,
               bool const                  spatial_integration,
               bool const                  force_material_residual,
               bool const                  stable_formulation,
               bool const                  use_matrix_based,
               MPI_Comm const &            mpi_comm)
{
  OperatorBundle B;
  auto &         P = B.param;

  P.problem_type               = Structure::ProblemType::Steady;
  P.body_force                 = false;
  P.large_deformation          = true;
  P.pull_back_body_force       = false;
  P.pull_back_traction         = false;
  P.spatial_integration        = spatial_integration;
  P.force_material_residual    = force_material_residual;
  P.stable_formulation         = stable_formulation;
  P.invalid_jacobian_treatment = Structure::InvalidJacobianTreatment::IdentityShift;
  P.cache_level                = cache_level;

  P.grid.triangulation_type     = TriangulationType::Distributed;
  P.grid.element_type           = ElementType::Hypercube;
  P.grid.n_refine_global        = 1;
  P.degree                      = 2;
  P.mapping_degree              = 2;
  P.mapping_degree_coarse_grids = 2;

  P.use_matrix_based_operator = use_matrix_based;
#ifdef DEAL_II_WITH_TRILINOS
  P.sparse_matrix_type = SparseMatrixType::Trilinos;
#elif defined(DEAL_II_WITH_PETSC)
  P.sparse_matrix_type = SparseMatrixType::PETSc;
#endif

  P.solver_data    = SolverData(100, 1.0e-12, 1.0e-8, LinearSolver::FGMRES, 30);
  P.preconditioner = Structure::Preconditioner::PointJacobi;
  P.check();

  B.grid = std::make_shared<Grid<dim>>();
  auto const create_tria =
    [](dealii::Triangulation<dim> & tria,
       std::vector<
         dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>> &
                                         periodic_faces,
       unsigned int const                global_refinements,
       std::vector<unsigned int> const & local_refinements) {
      (void)periodic_faces;
      (void)local_refinements;
      dealii::GridGenerator::hyper_cube(tria, 0.0, 1.0, true /* colorize */);
      apply_deformed_cube_manifold(tria, 0.0, 1.0, 0.08 /* deformation */, 1 /* frequency */);
      if(global_refinements > 0)
        tria.refine_global(global_refinements);
    };

  GridUtilities::create_triangulation_with_multigrid<dim>(
    *B.grid, mpi_comm, P.grid, P.involves_h_multigrid(), create_tria, {});
  GridUtilities::create_mapping_with_multigrid(B.mapping,
                                               B.mg_mappings,
                                               P.grid.element_type,
                                               P.mapping_degree,
                                               P.mapping_degree_coarse_grids,
                                               P.involves_h_multigrid());

  B.bc = std::make_shared<Structure::BoundaryDescriptor<dim>>();
  // Clamp left face (id = 0), traction-free on all remaining faces (1..5).
  B.bc->dirichlet_bc.emplace(0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
  B.bc->dirichlet_bc_initial_acceleration.emplace(
    0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
  B.bc->dirichlet_bc_component_mask.emplace(0, dealii::ComponentMask(dim, true));
  for(dealii::types::boundary_id bid = 1; bid < 2 * dim; ++bid)
    B.bc->neumann_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));

  B.field_functions                  = std::make_shared<Structure::FieldFunctions<dim>>();
  B.field_functions->right_hand_side = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  B.field_functions->initial_displacement =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  B.field_functions->initial_velocity = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);

  Structure::MeshStiffeningData stiffening;
  stiffening.c_min               = 1.0;
  stiffening.c_max               = 20.0;
  stiffening.c_0                 = 10.0;
  stiffening.jacobian_stiffening = Structure::JacobianStiffeningType::InversePower;
  stiffening.exponent_jacobian   = 2.0;
  stiffening.jacobian_min        = 0.05;

  auto const   hook  = Structure::make_mesh_stiffening_hook<dim>(stiffening);
  double const mu    = 10.0;
  double const kappa = 50.0;
  B.materials        = std::make_shared<Structure::MaterialDescriptor>();
  B.materials->emplace(0,
                       std::make_shared<Structure::IncompressibleNeoHookeanData<dim>>(
                         Structure::MaterialType::IncompressibleNeoHookean,
                         mu,
                         kappa,
                         Structure::Type2D::Undefined,
                         nullptr,
                         nullptr,
                         hook));

  // Silence setup banner from Operator::setup().
  std::streambuf *   old_buf = std::cout.rdbuf();
  std::ostringstream sink;
  std::cout.rdbuf(sink.rdbuf());
  B.op = std::make_shared<Structure::Operator<dim, Number>>(B.grid,
                                                            B.mapping,
                                                            B.mg_mappings,
                                                            B.bc,
                                                            B.field_functions,
                                                            B.materials,
                                                            B.param,
                                                            "test",
                                                            false,
                                                            false,
                                                            mpi_comm);
  B.op->setup();
  std::cout.rdbuf(old_buf);

  return B;
}

double
relative_diff(VectorType const & a, VectorType const & b)
{
  VectorType diff(a);
  diff -= b;
  double const denom = std::max(1.0e-30, b.l2_norm());
  return diff.l2_norm() / denom;
}

void
fill_interpolated(Structure::Operator<dim, Number> const & op,
                  double const                             scale,
                  VectorType &                             vec,
                  bool const                               zero_constrained)
{
  op.initialize_dof_vector(vec);
  SmoothDisplacementField fn(scale);
  dealii::VectorTools::interpolate(op.get_mapping(), op.get_dof_handler(), fn, vec);
  if(zero_constrained)
    op.get_affine_constraints().set_zero(vec);
}

void
run_case(std::string const & label,
         bool const          spatial_integration,
         bool const          force_material_residual,
         bool const          stable_formulation,
         bool const          use_matrix_based,
         MPI_Comm const &    mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
  pcout << "Case: " << label << "\n";

  std::array<Structure::CacheLevel, 3> const levels = {{Structure::CacheLevel::None,
                                                        Structure::CacheLevel::Scalars,
                                                        Structure::CacheLevel::ScalarsAndTensors}};

  std::array<OperatorBundle, 3> bundles;
  for(unsigned int i = 0; i < 3; ++i)
    bundles[i] = build_operator(levels[i],
                                spatial_integration,
                                force_material_residual,
                                stable_formulation,
                                use_matrix_based,
                                mpi_comm);

  VectorType d1, d2, d_stiff, v, zero;
  fill_interpolated(*bundles[0].op, 1.0, d1, true);
  fill_interpolated(*bundles[0].op, 2.1, d2, true);
  fill_interpolated(*bundles[0].op, 1.8, d_stiff, true);
  fill_interpolated(*bundles[0].op, 0.5, v, true);
  bundles[0].op->initialize_dof_vector(zero);

  // Reference after stiffness update + explicit re-linearization at d1.
  OperatorBundle ref_bundle = build_operator(Structure::CacheLevel::ScalarsAndTensors,
                                             spatial_integration,
                                             force_material_residual,
                                             stable_formulation,
                                             use_matrix_based,
                                             mpi_comm);
  ref_bundle.op->update_material_stiffness_scaling(d_stiff);
  ref_bundle.op->set_solution_linearization(d1);
  VectorType y_stiff_ref;
  ref_bundle.op->initialize_dof_vector(y_stiff_ref);
  ref_bundle.op->apply_elasticity_operator(y_stiff_ref, v);

  VectorType y_none_baseline;
  for(unsigned int i = 0; i < 3; ++i)
  {
    auto & op = *bundles[i].op;
    op.set_solution_linearization(d1);

    VectorType y_before, res, y_after_res, diag, y_after_diag, y_after_stiff;
    op.initialize_dof_vector(y_before);
    op.initialize_dof_vector(res);
    op.initialize_dof_vector(y_after_res);
    op.initialize_dof_vector(diag);
    op.initialize_dof_vector(y_after_diag);
    op.initialize_dof_vector(y_after_stiff);

    op.apply_elasticity_operator(y_before, v);
    if(i == 0)
      y_none_baseline = y_before;

    // 1) Residual evaluation at trial state d2 != d1 (tests F1).
    op.evaluate_nonlinear_residual(res, d2, zero, 0.0, 0.0, 0.0);
    op.apply_elasticity_operator(y_after_res, v);

    // Re-linearize cleanly at d1 to isolate check 2 (tests F3).
    op.set_solution_linearization(d1);
    op.compute_unconstrained_tangent_diagonal(diag, d2);
    op.apply_elasticity_operator(y_after_diag, v);

    // Re-linearize cleanly at d1 to isolate check 3 (tests F2).
    op.set_solution_linearization(d1);
    op.update_material_stiffness_scaling(d_stiff);
    op.apply_elasticity_operator(y_after_stiff, v);

    bool const ok_cache_eq    = relative_diff(y_before, y_none_baseline) < 1.0e-5;
    bool const ok_after_res   = relative_diff(y_after_res, y_before) < 1.0e-12;
    bool const ok_after_diag  = relative_diff(y_after_diag, y_before) < 1.0e-12;
    bool const ok_after_stiff = relative_diff(y_after_stiff, y_stiff_ref) < 1.0e-5;

    pcout << "  " << std::left << std::setw(18) << Utilities::enum_to_string(levels[i])
          << " cache_eq=" << (ok_cache_eq ? "OK" : "FAIL")
          << " after_residual=" << (ok_after_res ? "OK" : "FAIL")
          << " after_diagonal=" << (ok_after_diag ? "OK" : "FAIL")
          << " after_stiffness=" << (ok_after_stiff ? "OK" : "FAIL") << "\n";
  }
}

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  MPI_Comm const                           mpi_comm = MPI_COMM_WORLD;

  ExaDG::run_case("material_stable_mf",
                  false /* spatial */,
                  false /* force_material_residual */,
                  true /* stable */,
                  false /* matrix_based */,
                  mpi_comm);
  ExaDG::run_case("material_unstable_mf",
                  false /* spatial */,
                  false /* force_material_residual */,
                  false /* stable */,
                  false /* matrix_based */,
                  mpi_comm);
  ExaDG::run_case("spatial_full_mf",
                  true /* spatial */,
                  false /* force_material_residual */,
                  true /* stable */,
                  false /* matrix_based */,
                  mpi_comm);
  ExaDG::run_case("spatial_mat_res_mf",
                  true /* spatial */,
                  true /* force_material_residual */,
                  true /* stable */,
                  false /* matrix_based */,
                  mpi_comm);
#if defined(DEAL_II_WITH_TRILINOS) || defined(DEAL_II_WITH_PETSC)
  ExaDG::run_case("material_stable_mb",
                  false /* spatial */,
                  false /* force_material_residual */,
                  true /* stable */,
                  true /* matrix_based */,
                  mpi_comm);
#endif

  return 0;
}
