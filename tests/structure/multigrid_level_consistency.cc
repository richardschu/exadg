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
 * Verifies consistency and admissibility of the structure MultigridPreconditioner
 * across p-coarsened levels (p = 2 -> p = 1):
 *  1) F4: When nodal restriction artificially inverts coarse Q1 chords while the
 *     fine Q2 deformation is valid, both coarse-level c_J stiffness scaling and
 *     the coarse-level tangent use the exact same safeguarded coarse vector.
 *  2) F5: The coarse-level min-J safeguard remains active even when a trial
 *     iterate on the fine level itself has min J_fine <= 0.
 *  3) F6 / WP5: valid_deformation() and GlobalQuasiNewton enforce the runtime
 *     jacobian_tolerance parameter (default 1e-3 and custom 2e-2).
 *  4) WP4: All six MultigridLevelInvalidJacobianTreatment variants (SameAsFine,
 *     None, GlobalQuasiNewton, LocalQuasiNewton, ClampJacobian, IdentityShift)
 *     configure admissible level operators and converge cleanly in Newton + MG.
 */

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/matrix_free/integrators.h>
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/material/stiffness_scaling.h>
#include <exadg/structure/preconditioners/multigrid_preconditioner.h>
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>
#include <exadg/utilities/enum_utilities.h>

namespace ExaDG
{
namespace
{
constexpr int dim = 3;
using Number      = double;
using VectorType  = dealii::LinearAlgebra::distributed::Vector<Number>;

/*
 * Exact Q2 polynomial displacement on [0, 1] x [0, 0.1] x [0, 0.1]:
 *   s(x, y) = x * (1 - 5 * y),
 *   x'(x, y) = s,
 *   y'(x, y) = -s * (1 - s) + (1 + 1.5 * s) * y,
 *   z'(z)    = z.
 * For extra_x_compression = 0:
 *   det(F_Q2)(x, y) = (1 - 5 * y) * (1 + 1.5 * s) >= 0.50 everywhere,
 * whereas Q1 corner interpolation gives inverted coarse Gauss points (< 0).
 * Adding extra_x_compression = -1.5 drives fine min J_Q2 < 0 as well.
 */
class ChordInvertingQ2Field : public dealii::Function<dim>
{
public:
  explicit ChordInvertingQ2Field(double const extra_x_compression_in = 0.0)
    : dealii::Function<dim>(dim), extra_x_compression(extra_x_compression_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const override
  {
    double const x  = p[0];
    double const y  = p[1];
    double const s  = x * (1.0 - 5.0 * y);
    double const xp = s + extra_x_compression * x;
    double const yp = -s * (1.0 - s) + (1.0 + 1.5 * s) * y;
    if(c == 0)
      return xp - x;
    else if(c == 1)
      return yp - y;
    else
      return 0.0;
  }

private:
  double extra_x_compression;
};

class UniformCompressionField : public dealii::Function<dim>
{
public:
  explicit UniformCompressionField(double const J_target_in)
    : dealii::Function<dim>(dim), J_target(J_target_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const override
  {
    if(c == 0)
      return (J_target - 1.0) * p[0];
    return 0.0;
  }

private:
  double J_target;
};

class PrescribedRightCompression : public dealii::Function<dim>
{
public:
  explicit PrescribedRightCompression(double const ux_in, double const uy_in)
    : dealii::Function<dim>(dim), ux(ux_in), uy(uy_in)
  {
  }

  double
  value(dealii::Point<dim> const &, unsigned int const c) const override
  {
    if(c == 0)
      return ux;
    if(c == 1)
      return uy;
    return 0.0;
  }

private:
  double ux;
  double uy;
};

/*
 * Wraps MeshStiffeningData and records the integration-point min(J) and max(c_J)
 * seen on each MatrixFree object (keyed by global n_dofs) during
 * update_material_stiffness_scaling().
 */
class RecordingStiffeningHook final : public Structure::StiffnessScalingHook<dim>
{
public:
  struct Stats
  {
    double min_J      = 1.0;
    double max_factor = 1.0;
  };

  explicit RecordingStiffeningHook(Structure::MeshStiffeningData const & data)
    : inner(Structure::make_mesh_stiffening_hook<dim>(data))
  {
  }

  void
  evaluate(
    VariableCoefficients<dealii::VectorizedArray<double>> &          factors,
    dealii::MatrixFree<dim, double> const &                          matrix_free,
    unsigned int const                                               dof_index,
    unsigned int const                                               quad_index,
    dealii::LinearAlgebra::distributed::Vector<double> const * const displacement) const override
  {
    inner->evaluate(factors, matrix_free, dof_index, quad_index, displacement);
    record<double>(factors, matrix_free, dof_index, quad_index, displacement, stats_double);
  }

  void
  evaluate(
    VariableCoefficients<dealii::VectorizedArray<float>> &          factors,
    dealii::MatrixFree<dim, float> const &                          matrix_free,
    unsigned int const                                              dof_index,
    unsigned int const                                              quad_index,
    dealii::LinearAlgebra::distributed::Vector<float> const * const displacement) const override
  {
    inner->evaluate(factors, matrix_free, dof_index, quad_index, displacement);
    record<float>(factors, matrix_free, dof_index, quad_index, displacement, stats_float);
  }

  mutable std::map<dealii::types::global_dof_index, Stats> stats_double;
  mutable std::map<dealii::types::global_dof_index, Stats> stats_float;

private:
  template<typename T>
  static void
  record(VariableCoefficients<dealii::VectorizedArray<T>> const &    factors,
         dealii::MatrixFree<dim, T> const &                          matrix_free,
         unsigned int const                                          dof_index,
         unsigned int const                                          quad_index,
         dealii::LinearAlgebra::distributed::Vector<T> const * const displacement,
         std::map<dealii::types::global_dof_index, Stats> &          target_map)
  {
    MPI_Comm const mpi_comm = matrix_free.get_dof_handler(dof_index).get_mpi_communicator();
    double         min_J    = 1.0;
    if(displacement != nullptr)
    {
      dealii::LinearAlgebra::distributed::Vector<T> disp_ghosted;
      matrix_free.initialize_dof_vector(disp_ghosted, dof_index);
      disp_ghosted.copy_locally_owned_data_from(*displacement);
      disp_ghosted.update_ghost_values();

      unsigned int const          eff_dof_index = matrix_free.n_components() > 1 ? 1u : dof_index;
      CellIntegrator<dim, dim, T> integrator(matrix_free, eff_dof_index, quad_index);
      min_J = std::numeric_limits<double>::max();
      for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
      {
        integrator.reinit(cell);
        integrator.read_dof_values_plain(disp_ghosted);
        integrator.evaluate(dealii::EvaluationFlags::gradients);
        unsigned int const n_lanes = matrix_free.n_active_entries_per_cell_batch(cell);
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          auto const J = determinant(Structure::compute_F(integrator.get_gradient(q)));
          for(unsigned int v = 0; v < n_lanes; ++v)
            min_J = std::min(min_J, static_cast<double>(J[v]));
        }
      }
      min_J = dealii::Utilities::MPI::min(min_J, mpi_comm);
    }

    double             max_fac    = 0.0;
    unsigned int const n_q_points = matrix_free.get_n_q_points(quad_index);
    for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
    {
      unsigned int const n_lanes = matrix_free.n_active_entries_per_cell_batch(cell);
      for(unsigned int q = 0; q < n_q_points; ++q)
      {
        auto const f = factors.get_coefficient_cell(cell, q);
        for(unsigned int v = 0; v < n_lanes; ++v)
          max_fac = std::max(max_fac, static_cast<double>(f[v]));
      }
    }
    max_fac = dealii::Utilities::MPI::max(max_fac, mpi_comm);

    target_map[matrix_free.get_dof_handler(dof_index).n_dofs()] = Stats{min_J, max_fac};
  }

  std::shared_ptr<Structure::StiffnessScalingHook<dim> const> inner;
};

Structure::Parameters
make_base_parameters()
{
  Structure::Parameters P;
  P.problem_type                = Structure::ProblemType::Steady;
  P.body_force                  = false;
  P.large_deformation           = true;
  P.spatial_integration         = false;
  P.force_material_residual     = false;
  P.stable_formulation          = true;
  P.invalid_jacobian_treatment  = Structure::InvalidJacobianTreatment::IdentityShift;
  P.jacobian_tolerance          = 1.0e-3;
  P.cache_level                 = Structure::CacheLevel::ScalarsAndTensors;
  P.grid.triangulation_type     = TriangulationType::Distributed;
  P.grid.element_type           = ElementType::Hypercube;
  P.grid.n_refine_global        = 0;
  P.degree                      = 2;
  P.mapping_degree              = 1;
  P.mapping_degree_coarse_grids = 1;
  P.newton_solver_data          = Newton::SolverData(30, 1.0e-10, 1.0e-6);
  P.solver_data                 = SolverData(200, 1.0e-12, 1.0e-8, LinearSolver::FGMRES, 30);
  P.preconditioner              = Structure::Preconditioner::Multigrid;
  P.multigrid_data.type         = MultigridType::pMG;
  P.multigrid_data.p_sequence   = PSequenceType::DecreaseByOne;
  P.multigrid_data.smoother_data.smoother        = MultigridSmoother::GMRES;
  P.multigrid_data.smoother_data.preconditioner  = PreconditionerSmoother::PointJacobi;
  P.multigrid_data.smoother_data.iterations      = 4;
  P.multigrid_data.coarse_problem.solver         = MultigridCoarseGridSolver::GMRES;
  P.multigrid_data.coarse_problem.preconditioner = MultigridCoarseGridPreconditioner::PointJacobi;
  P.multigrid_data.coarse_problem.solver_data =
    SolverData(60, 1.0e-12, 1.0e-6, LinearSolver::Undefined, 30);
  P.multigrid_coarse_level_min_jacobian           = 0.85;
  P.update_preconditioner                         = true;
  P.update_preconditioner_every_newton_iterations = 1;
  return P;
}

void
run_mg_consistency_tests(MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  Structure::Parameters P = make_base_parameters();
  P.check();

  auto grid        = std::make_shared<Grid<dim>>();
  auto create_tria = [](dealii::Triangulation<dim> &                             tria,
                        std::vector<dealii::GridTools::PeriodicFacePair<
                          typename dealii::Triangulation<dim>::cell_iterator>> & periodic_faces,
                        unsigned int const                                       global_refinements,
                        std::vector<unsigned int> const & local_refinements) {
    (void)periodic_faces;
    (void)local_refinements;
    dealii::GridGenerator::subdivided_hyper_rectangle(tria,
                                                      {1u, 1u, 1u},
                                                      dealii::Point<dim>(0.0, 0.0, 0.0),
                                                      dealii::Point<dim>(1.0, 0.1, 0.1),
                                                      true);
    for(auto & cell : tria.active_cell_iterators())
      cell->set_material_id(0);
    if(global_refinements > 0)
      tria.refine_global(global_refinements);
  };

  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> mg_mappings;
  GridUtilities::create_triangulation_with_multigrid<dim>(
    *grid, mpi_comm, P.grid, P.involves_h_multigrid(), create_tria, {});
  GridUtilities::create_mapping_with_multigrid(mapping,
                                               mg_mappings,
                                               P.grid.element_type,
                                               P.mapping_degree,
                                               P.mapping_degree_coarse_grids,
                                               P.involves_h_multigrid());

  auto bc = std::make_shared<Structure::BoundaryDescriptor<dim>>();
  bc->dirichlet_bc.emplace(0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
  bc->dirichlet_bc_initial_acceleration.emplace(
    0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
  bc->dirichlet_bc_component_mask.emplace(0, dealii::ComponentMask(dim, true));
  for(dealii::types::boundary_id bid = 1; bid < 2 * dim; ++bid)
    bc->neumann_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));

  auto field_functions             = std::make_shared<Structure::FieldFunctions<dim>>();
  field_functions->right_hand_side = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  field_functions->initial_displacement =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  field_functions->initial_velocity = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);

  Structure::MeshStiffeningData stiffening;
  stiffening.jacobian_stiffening = Structure::JacobianStiffeningType::InversePower;
  stiffening.exponent_jacobian   = 2.5;
  stiffening.jacobian_min        = 0.02;
  auto const hook                = std::make_shared<RecordingStiffeningHook>(stiffening);

  auto materials = std::make_shared<Structure::MaterialDescriptor>();
  materials->emplace(0,
                     std::make_shared<Structure::IncompressibleNeoHookeanData<dim>>(
                       Structure::MaterialType::IncompressibleNeoHookean,
                       10.0,
                       50.0,
                       Structure::Type2D::Undefined,
                       nullptr,
                       nullptr,
                       hook));

  std::streambuf *   old_buf = std::cout.rdbuf();
  std::ostringstream sink;
  std::cout.rdbuf(sink.rdbuf());
  Structure::Operator<dim, Number> op(grid,
                                      mapping,
                                      mg_mappings,
                                      bc,
                                      field_functions,
                                      materials,
                                      P,
                                      "mg_test",
                                      false,
                                      false,
                                      mpi_comm);
  op.setup();
  std::cout.rdbuf(old_buf);

  Structure::OperatorData<dim> op_data;
  op_data.dof_index                  = op.get_dof_index();
  op_data.quad_index                 = op.get_quad_index();
  op_data.dof_index_inhomogeneous    = 1;
  op_data.bc                         = bc;
  op_data.material_descriptor        = materials;
  op_data.large_deformation          = true;
  op_data.stable_formulation         = true;
  op_data.invalid_jacobian_treatment = Structure::InvalidJacobianTreatment::IdentityShift;
  op_data.jacobian_tolerance         = P.jacobian_tolerance;
  op_data.cache_level                = Structure::CacheLevel::ScalarsAndTensors;
  op_data.mapping_degree             = 1;
  op_data.problem_type               = Structure::ProblemType::Steady;

  Structure::NonLinearOperator<dim, Number> fine_nl_op;
  fine_nl_op.initialize(*op.get_matrix_free(), op.get_affine_constraints(), op_data, false);

  Structure::MultigridPreconditioner<dim, Number> mg(mpi_comm);
  mg.initialize(P.multigrid_data,
                grid,
                mg_mappings,
                op.get_dof_handler().get_fe(),
                fine_nl_op,
                true /* nonlinear */,
                bc->dirichlet_bc,
                bc->dirichlet_bc_component_mask,
                P.multigrid_coarse_level_min_jacobian,
                Structure::MultigridLevelInvalidJacobianTreatment::SameAsFine,
                false /* print_level_info */);

  // 1) F4 check: valid fine Q2 state (min J_Q2 >= 0.50), inverted raw Q1 chord (-0.132 at Gauss).
  VectorType d_valid;
  op.initialize_dof_vector(d_valid);
  dealii::VectorTools::interpolate(op.get_mapping(),
                                   op.get_dof_handler(),
                                   ChordInvertingQ2Field(0.0),
                                   d_valid);
  op.get_affine_constraints().set_zero(d_valid);

  // The first entry belongs to the coarse level, which has the lowest number of unknowns.
  auto & stats_multigrid =
    std::is_same_v<PreconditionerNumber, float> ? hook->stats_float : hook->stats_double;

  double const min_J_fine_valid = fine_nl_op.min_deformation_jacobian(d_valid);
  stats_multigrid.clear();
  fine_nl_op.set_solution_linearization(d_valid, true, false, false);
  mg.update_material_stiffness_scaling(d_valid);
  mg.update();

  auto const   coarse_stats_f4 = stats_multigrid.begin()->second;
  auto const & rep_f4          = mg.get_last_level_reports()[0];
  bool const   f4_same_state =
    std::abs(coarse_stats_f4.min_J - rep_f4.min_J_after_safeguard) < 1.0e-5;
  bool const f4_coarse_admissible = coarse_stats_f4.min_J >= 0.85 - 1.0e-5;
  bool const f4_no_spurious_spike = coarse_stats_f4.max_factor < 10.0;

  pcout << std::fixed << std::setprecision(3);
  pcout << "F4 (valid fine Q2, chord-inverted raw Q1):\n"
        << "  fine min J > 0.45:          " << (min_J_fine_valid > 0.45 ? "yes" : "no") << "\n"
        << "  raw coarse min J < 0:       " << (rep_f4.min_J_raw < 0.0 ? "yes" : "no") << "\n"
        << "  c_J and tangent same state: " << (f4_same_state ? "OK" : "FAIL") << "\n"
        << "  coarse c_J min J >= 0.85:   " << (f4_coarse_admissible ? "OK" : "FAIL") << "\n"
        << "  coarse c_J no 1e4 spike:    " << (f4_no_spurious_spike ? "OK" : "FAIL") << "\n";

  // 2) F5 check: inadmissible fine Q2 trial iterate (min J_fine < 0).
  VectorType d_bad_fine;
  op.initialize_dof_vector(d_bad_fine);
  dealii::VectorTools::interpolate(op.get_mapping(),
                                   op.get_dof_handler(),
                                   ChordInvertingQ2Field(-1.5),
                                   d_bad_fine);
  op.get_affine_constraints().set_zero(d_bad_fine);

  double const min_J_fine_bad = fine_nl_op.min_deformation_jacobian(d_bad_fine);
  stats_multigrid.clear();
  std::cout.rdbuf(sink.rdbuf());
  fine_nl_op.set_solution_linearization(d_bad_fine, true, false, false);
  std::cout.rdbuf(old_buf);
  mg.update_material_stiffness_scaling(d_bad_fine);
  mg.update();

  auto const   coarse_stats_f5 = stats_multigrid.begin()->second;
  auto const & rep_f5          = mg.get_last_level_reports()[0];
  bool const   f5_safeguarded =
    rep_f5.min_J_after_safeguard >= 0.85 - 1.0e-5 and
    std::abs(coarse_stats_f5.min_J - rep_f5.min_J_after_safeguard) < 1.0e-5;
  pcout << "F5 (inadmissible fine Q2 iterate, min J_fine < 0):\n"
        << "  fine min J < 0:             " << (min_J_fine_bad < 0.0 ? "yes" : "no") << "\n"
        << "  coarse safeguarded >= 0.85: " << (f5_safeguarded ? "OK" : "FAIL") << "\n";

  // 3) F6 / WP5 check: runtime jacobian_tolerance (default 1e-3 and custom 2e-2).
  VectorType d_J_5e4, d_J_1e2, d_J_5e2;
  op.initialize_dof_vector(d_J_5e4);
  op.initialize_dof_vector(d_J_1e2);
  op.initialize_dof_vector(d_J_5e2);
  dealii::VectorTools::interpolate(op.get_mapping(),
                                   op.get_dof_handler(),
                                   UniformCompressionField(5.0e-4),
                                   d_J_5e4);
  dealii::VectorTools::interpolate(op.get_mapping(),
                                   op.get_dof_handler(),
                                   UniformCompressionField(1.0e-2),
                                   d_J_1e2);
  dealii::VectorTools::interpolate(op.get_mapping(),
                                   op.get_dof_handler(),
                                   UniformCompressionField(5.0e-2),
                                   d_J_5e2);
  op.get_affine_constraints().set_zero(d_J_5e4);
  op.get_affine_constraints().set_zero(d_J_1e2);
  op.get_affine_constraints().set_zero(d_J_5e2);

  Structure::OperatorData<dim> op_data_custom_tol = op_data;
  op_data_custom_tol.jacobian_tolerance           = 2.0e-2;
  Structure::NonLinearOperator<dim, Number> fine_nl_custom_tol;
  fine_nl_custom_tol.initialize(*op.get_matrix_free(),
                                op.get_affine_constraints(),
                                op_data_custom_tol,
                                false);

  bool const ok_default_tol =
    (not fine_nl_op.valid_deformation(d_J_5e4)) and fine_nl_op.valid_deformation(d_J_1e2);
  bool const ok_custom_tol = (not fine_nl_custom_tol.valid_deformation(d_J_1e2)) and
                             fine_nl_custom_tol.valid_deformation(d_J_5e2);
  pcout << "F6 & WP5 (runtime jacobian_tolerance in valid_deformation):\n"
        << "  default tol = 1e-3:         " << (ok_default_tol ? "OK" : "FAIL") << "\n"
        << "  custom  tol = 2e-2:         " << (ok_custom_tol ? "OK" : "FAIL") << "\n";

  // 4) GlobalQuasiNewton on MG levels without safeguard: retains last admissible coarse state
  //    without emitting per-level WARNING lines.
  Structure::MultigridPreconditioner<dim, Number> mg_gqn(mpi_comm);
  mg_gqn.initialize(P.multigrid_data,
                    grid,
                    mg_mappings,
                    op.get_dof_handler().get_fe(),
                    fine_nl_op,
                    true /* nonlinear */,
                    bc->dirichlet_bc,
                    bc->dirichlet_bc_component_mask,
                    0.0 /* coarse_level_min_jacobian = off */,
                    Structure::MultigridLevelInvalidJacobianTreatment::GlobalQuasiNewton,
                    false /* print_level_info */);
  std::ostringstream gqn_stdout;
  std::cout.rdbuf(gqn_stdout.rdbuf());
  fine_nl_op.set_solution_linearization(d_valid, true, false, false);
  mg_gqn.update_material_stiffness_scaling(d_valid);
  mg_gqn.update();
  std::cout.rdbuf(old_buf);

  auto const & rep_gqn = mg_gqn.get_last_level_reports()[0];
  bool const   ok_gqn  = rep_gqn.retained_previous_state and
                      (rep_gqn.min_J_after_safeguard > P.jacobian_tolerance) and
                      gqn_stdout.str().empty();
  pcout << "WP4 GlobalQuasiNewton level state retention:\n"
        << "  retained admissible & quiet:" << (ok_gqn ? " OK" : " FAIL") << "\n";

  // 5) WP4 end-to-end Newton + MG solve across all 6 MultigridLevelInvalidJacobianTreatment
  // variants.
  pcout << "WP4 per-level treatment variants (Newton + MG p=2->1):\n";
  auto bc_solve = std::make_shared<Structure::BoundaryDescriptor<dim>>();
  bc_solve->dirichlet_bc.emplace(0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
  bc_solve->dirichlet_bc_initial_acceleration.emplace(
    0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
  bc_solve->dirichlet_bc_component_mask.emplace(0, dealii::ComponentMask(dim, true));
  bc_solve->dirichlet_bc.emplace(1, std::make_shared<PrescribedRightCompression>(-0.32, 0.08));
  bc_solve->dirichlet_bc_initial_acceleration.emplace(
    1, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
  bc_solve->dirichlet_bc_component_mask.emplace(1, dealii::ComponentMask(dim, true));
  for(dealii::types::boundary_id bid = 2; bid < 2 * dim; ++bid)
    bc_solve->neumann_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));

  std::array<Structure::MultigridLevelInvalidJacobianTreatment, 6> const variants = {
    {Structure::MultigridLevelInvalidJacobianTreatment::SameAsFine,
     Structure::MultigridLevelInvalidJacobianTreatment::None,
     Structure::MultigridLevelInvalidJacobianTreatment::GlobalQuasiNewton,
     Structure::MultigridLevelInvalidJacobianTreatment::LocalQuasiNewton,
     Structure::MultigridLevelInvalidJacobianTreatment::ClampJacobian,
     Structure::MultigridLevelInvalidJacobianTreatment::IdentityShift}};

  for(auto const variant : variants)
  {
    Structure::Parameters P_var                      = make_base_parameters();
    P_var.multigrid_level_invalid_jacobian_treatment = variant;
    P_var.multigrid_coarse_level_min_jacobian        = 0.85;
    P_var.check();

    std::cout.rdbuf(sink.rdbuf());
    Structure::Operator<dim, Number> op_var(grid,
                                            mapping,
                                            mg_mappings,
                                            bc_solve,
                                            field_functions,
                                            materials,
                                            P_var,
                                            "mg_var",
                                            false,
                                            false,
                                            mpi_comm);
    op_var.setup();
    std::cout.rdbuf(old_buf);

    VectorType sol, zero_vec;
    op_var.initialize_dof_vector(sol);
    op_var.initialize_dof_vector(zero_vec);
    op_var.update_material_stiffness_scaling(sol);
    auto const [n_iter_nl, n_iter_lin] =
      op_var.solve_nonlinear(sol, zero_vec, 0.0, 0.0, 0.0, true /* update_preconditioner */);
    bool const valid_sol = op_var.valid_deformation(sol);

    pcout << "  " << std::left << std::setw(18) << Utilities::enum_to_string(variant)
          << " converged=" << ((n_iter_nl > 0 and n_iter_lin > 0 and valid_sol) ? "yes" : "no")
          << "\n";
  }
}

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  ExaDG::run_mg_consistency_tests(MPI_COMM_WORLD);
  return 0;
}
