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
 * Verification of quadrature-point active-set switch tracking and transverse-
 * dispersion recruitment energy jump for IncompressibleFibrousTissue on a
 * distributed 3D mesh (8 cells, Q2 elements, 27 quadrature points per cell =
 * 216 global quadrature points across 2 MPI ranks):
 *  1) initial linearization seeds the mask without counting transitions (0),
 *  2) transition from biaxial fiber tension (0b11) to compression (0b00) counts
 *     all 216 quadrature points, while staying in compression counts 0,
 *  3) non-mutating trial residual evaluation under extended diagnostics counts
 *     single-family shear transitions (216) without mutating stored masks,
 *  4) spatially varying stretch across z = 0.5 flips exactly half the mesh
 *     (108 of 216 quadrature points),
 *  5) crossing I_i^* = 1 under non-zero transverse dispersion (H_22, H_33 > 0)
 *     produces the analytical strain-energy jump
 *     2 * k_1 / (2 * k_2) * (exp(k_2 * E_i^2) - 1).
 */

// C/C++
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/structure/material/library/incompressible_fibrous_tissue.h>
#include <exadg/structure/spatial_discretization/operator.h>

namespace ExaDG
{
namespace
{
constexpr int dim = 3;
using Number      = double;
using VectorType  = dealii::LinearAlgebra::distributed::Vector<Number>;
using Tensor2     = dealii::Tensor<2, dim>;

double constexpr phi_deg = 27.47;
double constexpr H_11    = 0.9168;
double constexpr H_22    = 0.0759;
double constexpr H_33    = 0.0073;
double constexpr k_1     = 1400.0;
double constexpr k_2     = 22.1;

class HomogeneousDisplacement : public dealii::Function<dim>
{
public:
  explicit HomogeneousDisplacement(Tensor2 const & F_in) : dealii::Function<dim>(dim), F(F_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const override
  {
    double result = -p[c];
    for(unsigned int d = 0; d < dim; ++d)
      result += F[c][d] * p[d];
    return result;
  }

private:
  Tensor2 const F;
};

class HalfDomainStretchDisplacement : public dealii::Function<dim>
{
public:
  HalfDomainStretchDisplacement() : dealii::Function<dim>(dim)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const override
  {
    // u_x = 0.2 * (z - 0.5) * x: for z > 0.5 (top 4 cells), F_11 > 1 =>
    // I_i^* > 1; for z < 0.5 (bottom 4 cells), F_11 < 1 => I_i^* < 1.
    if(c == 0)
      return 0.2 * (p[2] - 0.5) * p[0];
    return 0.0;
  }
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
build_operator(MPI_Comm const & mpi_comm)
{
  OperatorBundle B;
  auto &         P = B.param;

  P.problem_type       = Structure::ProblemType::Unsteady;
  P.body_force         = false;
  P.large_deformation  = true;
  P.stable_formulation = true;
  P.cache_level        = Structure::CacheLevel::ScalarsAndTensors;
  P.density            = 1000.0;
  P.start_time         = 0.0;
  P.end_time           = 1.0;
  P.time_step_size     = 1.0;

  P.grid.triangulation_type     = TriangulationType::Distributed;
  P.grid.element_type           = ElementType::Hypercube;
  P.grid.n_refine_global        = 1;
  P.degree                      = 2;
  P.mapping_degree              = 1;
  P.mapping_degree_coarse_grids = 1;

  P.solver_data    = SolverData(100, 1.0e-12, 1.0e-8, LinearSolver::CG);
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
  for(dealii::types::boundary_id bid = 0; bid < 2 * dim; ++bid)
    B.bc->neumann_bc.emplace(bid, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));

  B.field_functions                  = std::make_shared<Structure::FieldFunctions<dim>>();
  B.field_functions->right_hand_side = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  B.field_functions->initial_displacement =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  B.field_functions->initial_velocity = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);

  B.materials = std::make_shared<Structure::MaterialDescriptor>();
  B.materials->emplace(0,
                       std::make_shared<Structure::IncompressibleFibrousTissueData<dim>>(
                         Structure::MaterialType::IncompressibleFibrousTissue,
                         62100.0 /* shear modulus */,
                         600300.0 /* bulk modulus */,
                         phi_deg,
                         H_11,
                         H_22,
                         H_33,
                         k_1,
                         k_2,
                         1.0 /* fiber switch limit */,
                         nullptr,
                         nullptr,
                         nullptr,
                         nullptr,
                         std::vector<unsigned int>{},
                         0.0,
                         Structure::Type2D::Undefined));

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

VectorType
interpolate_F(Structure::Operator<dim, Number> const & op, Tensor2 const & F)
{
  VectorType u;
  op.initialize_dof_vector(u);
  dealii::VectorTools::interpolate(op.get_mapping(),
                                   op.get_dof_handler(),
                                   HomogeneousDisplacement(F),
                                   u);
  return u;
}
} // namespace
} // namespace ExaDG

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
    MPI_Comm const                           mpi_comm(MPI_COMM_WORLD);
    bool const is_root = dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0;

    auto   B  = ExaDG::build_operator(mpi_comm);
    auto & op = *B.op;

    ExaDG::VectorType zero_vec;
    op.initialize_dof_vector(zero_vec);

    // 0. By default (extended diagnostics off), active-set tracking is gated
    //    off so production solves incur no extra cell loop or MPI reduction.
    ExaDG::Tensor2 F_id;
    for(unsigned int d = 0; d < 3; ++d)
      F_id[d][d] = 1.0;
    ExaDG::Tensor2 F_tens = F_id;
    F_tens[0][0]          = 1.10;
    F_tens[1][1]          = 1.10;
    F_tens[2][2]          = 1.0 / (1.10 * 1.10);
    auto const     u_tens = ExaDG::interpolate_F(op, F_tens);
    ExaDG::Tensor2 F_comp = F_id;
    F_comp[0][0]          = 0.90;
    F_comp[1][1]          = 0.90;
    F_comp[2][2]          = 1.0 / (0.90 * 0.90);
    auto const u_comp     = ExaDG::interpolate_F(op, F_comp);
    op.set_solution_linearization(u_tens);
    op.set_solution_linearization(u_comp);
    auto st = op.get_operator_eval_stats();
    AssertThrow(st.last_linearization_fiber_switch_changes == 0ull and
                  st.fiber_switch_changes == 0ull,
                dealii::ExcMessage("Switch tracking must stay inactive when diagnostics are off."));

    // Enable extended diagnostics for active-set tracking checks (suppressing
    // per-linearization diagnostic stdout lines).
    std::streambuf *   old_buf = std::cout.rdbuf();
    std::ostringstream sink;
    std::cout.rdbuf(sink.rdbuf());
    op.reset_fiber_switch_tracking();
    op.set_print_extended_diagnostics(true);

    // 1. Initial linearization in biaxial tension (both families active, 0
    //    transitions recorded on initial seeding).
    op.set_solution_linearization(u_tens);
    st = op.get_operator_eval_stats();
    AssertThrow(st.last_linearization_fiber_switch_changes == 0ull and
                  st.fiber_switch_changes == 0ull,
                dealii::ExcMessage("Initial linearization must record 0 transitions."));

    // 2. Homogeneous in-plane compression -> all 216 q-points switch off.
    op.set_solution_linearization(u_comp);
    st = op.get_operator_eval_stats();
    AssertThrow(st.last_linearization_fiber_switch_changes == 216ull and
                  st.fiber_switch_changes == 216ull,
                dealii::ExcMessage("Expected 216 active-to-compressed switch changes."));

    // 3. Another compressive state -> 0 transitions.
    ExaDG::Tensor2 F_comp2 = F_id;
    F_comp2[0][0]          = 0.95;
    F_comp2[1][1]          = 0.95;
    F_comp2[2][2]          = 1.0 / (0.95 * 0.95);
    auto const u_comp2     = ExaDG::interpolate_F(op, F_comp2);
    op.set_solution_linearization(u_comp2);
    st = op.get_operator_eval_stats();
    AssertThrow(st.last_linearization_fiber_switch_changes == 0ull and
                  st.fiber_switch_changes == 216ull,
                dealii::ExcMessage("Expected 0 switch changes within compressive cone."));

    // 4. Non-mutating trial check under simple shear (one family stretched,
    //    one compressed).
    ExaDG::Tensor2 F_shear = F_id;
    F_shear[0][1]          = 0.20;
    auto const u_shear     = ExaDG::interpolate_F(op, F_shear);

    ExaDG::VectorType res(zero_vec);
    op.evaluate_step_residual(res, u_shear, zero_vec, 1.0, 0.0, 0.0);
    st = op.get_operator_eval_stats();
    AssertThrow(st.last_trial_fiber_switch_changes == 216ull and st.fiber_switch_changes == 216ull,
                dealii::ExcMessage("Trial residual check must count 216 without mutating mask."));

    op.set_solution_linearization(u_shear);
    st = op.get_operator_eval_stats();
    AssertThrow(st.last_linearization_fiber_switch_changes == 216ull and
                  st.fiber_switch_changes == 432ull,
                dealii::ExcMessage("Linearization at shear state must advance total to 432."));

    // 5. Spatially varying stretch across z = 0.5 -> 108 of 216 q-points flip.
    op.reset_fiber_switch_tracking();
    op.set_solution_linearization(u_comp);
    ExaDG::VectorType u_half;
    op.initialize_dof_vector(u_half);
    dealii::VectorTools::interpolate(op.get_mapping(),
                                     op.get_dof_handler(),
                                     ExaDG::HalfDomainStretchDisplacement(),
                                     u_half);
    op.set_solution_linearization(u_half);
    op.set_print_extended_diagnostics(false);
    std::cout.rdbuf(old_buf);

    st = op.get_operator_eval_stats();
    AssertThrow(st.last_linearization_fiber_switch_changes == 108ull and
                  st.fiber_switch_changes == 108ull,
                dealii::ExcMessage("Half-domain stretch must switch 108 of 216 q-points."));

    // 6. Analytical energy jump across I_i^* = 1 under transverse dispersion
    //    (H_22, H_33 > 0): choose C_22 = 1.30 and C_11 so I_1^* = I_2^* = 1,
    //    with C_33 = 1 / (C_11 * C_22) so J = 1.
    double const phi_rad = ExaDG::phi_deg * dealii::numbers::PI / 180.0;
    double const c2      = std::cos(phi_rad) * std::cos(phi_rad);
    double const s2      = std::sin(phi_rad) * std::sin(phi_rad);
    double const C22     = 1.30;
    double const C11_0   = (1.0 - s2 * C22) / c2;
    double const C33_0   = 1.0 / (C11_0 * C22);
    // Principal frame: M_1 = (cos phi, -/+ sin phi, 0), M_2 = (sin phi,
    // +/- cos phi, 0), M_3 = (0, 0, 1), so H_i : (C - I) = H_22 * (I_m2 - 1) +
    // H_33 * (C_33 - 1) at I_1^* = I_2^* = 1.
    double const I_m2   = s2 * C11_0 + c2 * C22;
    double const E_jump = ExaDG::H_22 * (I_m2 - 1.0) + ExaDG::H_33 * (C33_0 - 1.0);
    double const dPsi_exact =
      2.0 * (ExaDG::k_1 / (2.0 * ExaDG::k_2)) * (std::exp(ExaDG::k_2 * E_jump * E_jump) - 1.0);

    double const   eps     = 1.0e-9;
    ExaDG::Tensor2 F_minus = F_id, F_plus = F_id;
    F_minus[0][0] = std::sqrt(C11_0 - eps / c2);
    F_minus[1][1] = std::sqrt(C22);
    F_minus[2][2] = 1.0 / (F_minus[0][0] * F_minus[1][1]);

    F_plus[0][0] = std::sqrt(C11_0 + eps / c2);
    F_plus[1][1] = std::sqrt(C22);
    F_plus[2][2] = 1.0 / (F_plus[0][0] * F_plus[1][1]);

    auto const diag_minus =
      op.compute_step_mechanical_diagnostics(ExaDG::interpolate_F(op, F_minus), zero_vec);
    auto const diag_plus =
      op.compute_step_mechanical_diagnostics(ExaDG::interpolate_F(op, F_plus), zero_vec);
    auto const tr_C = [](ExaDG::Tensor2 const & F_in) {
      return F_in[0][0] * F_in[0][0] + F_in[1][1] * F_in[1][1] + F_in[2][2] * F_in[2][2];
    };
    double const dPsi_iso = 0.5 * 62100.0 * (tr_C(F_plus) - tr_C(F_minus));
    double const dPsi_num = (diag_plus.elastic_energy - diag_minus.elastic_energy) - dPsi_iso;
    double const rel_err = std::abs(dPsi_num - dPsi_exact) / std::max(std::abs(dPsi_exact), 1.e-30);
    AssertThrow(dPsi_exact > 0.0 and rel_err < 1.0e-6,
                dealii::ExcMessage("Energy jump at I_i^* = 1 differed from analytical formula."));

    if(is_root)
    {
      std::cout
        << "HGO fiber-switch tracking verification:\n"
        << "  [PASS] Initial seeding and compressive active-set transitions (216 q-points)\n"
        << "  [PASS] Non-mutating trial active-set difference under shear (216 q-points)\n"
        << "  [PASS] Partial half-domain active-set transition (108 of 216 q-points)\n"
        << "  [PASS] Analytical strain-energy jump at I_i^* = 1 matched (< 1e-6)\n";
    }
  }
  catch(std::exception & exc)
  {
    std::cerr << "\nException: " << exc.what() << "\n";
    return 1;
  }
  return 0;
}
