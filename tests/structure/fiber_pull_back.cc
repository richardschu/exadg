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
 * Pull-back of the fiber directions of the HGO material,
 * Structure::Operator::update_material_fiber_directions(u): the fiber
 * directions m_i given in the current configuration are mapped to the
 * reference configuration with F = I + grad u as M_i = F^{-1} m_i / |..|, and
 * the second direction as M_2 = N x M_1 with the normal
 * N = F^T n / |F^T n| of the wall. The test uses homogeneous deformations of
 * a unit cube, which the displacement space represents exactly, and checks
 *
 *  1) zero displacement: the fiber directions are unchanged,
 *  2) rotation R: the pulled-back material deformed by F_c R has the strain
 *     energy and the fiber stretch of the original material deformed by F_c
 *     (checks M_1 and M_2),
 *  3) general F_a: the fiber stretch at F_a is max_i 1 / |F_a^{-1} m_i|, and
 *     scaling the current configuration with D, a stretch along x, scales the
 *     fiber stretch by |D m_i| (checks F^{-1} as opposed to F^T),
 *  4) the pull-back refers to the given fiber directions, i.e., it is not
 *     cumulative: pulling back with F_a twice is the same as once, and pulling
 *     back with zero displacement afterwards restores the original material.
 */

// C/C++
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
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
using Tensor1     = dealii::Tensor<1, dim>;

double const fiber_angle_in_degree = 30.0;

// u(X) = (F - I) X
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

// The orientation E_1 = e_x and E_2 = e_y given as DoF vectors on the fine
// level, as read from files in applications.
std::shared_ptr<std::vector<Structure::IncompressibleFibrousTissueData<dim>::VectorType> const>
create_orientation_vectors(Grid<dim> const &            grid,
                           dealii::Mapping<dim> const & mapping,
                           unsigned int const           degree,
                           unsigned int const           component)
{
  dealii::DoFHandler<dim> dof_handler(*grid.triangulation);
  dealii::FESystem<dim>   fe(dealii::FE_Q<dim>(degree), dim);
  dof_handler.distribute_dofs(fe);

  VectorType             vector(dof_handler.locally_owned_dofs(),
                    dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                    dof_handler.get_mpi_communicator());
  dealii::Vector<double> value(dim);
  value[component] = 1.0;
  dealii::VectorTools::interpolate(mapping,
                                   dof_handler,
                                   dealii::Functions::ConstantFunction<dim>(value),
                                   vector);

  auto vectors =
    std::make_shared<std::vector<Structure::IncompressibleFibrousTissueData<dim>::VectorType>>(1);
  (*vectors)[0].reinit(vector.locally_owned_elements(), vector.get_mpi_communicator());
  for(auto const i : vector.locally_owned_elements())
    (*vectors)[0][i] = vector[i];
  return vectors;
}

OperatorBundle
build_operator(MPI_Comm const & mpi_comm, bool const orientation_vectors = false)
{
  OperatorBundle B;
  auto &         P = B.param;

  P.problem_type        = Structure::ProblemType::Unsteady;
  P.body_force          = false;
  P.large_deformation   = true;
  P.pull_back_traction  = false;
  P.spatial_integration = false;
  P.density             = 1.0;
  P.start_time          = 0.0;
  P.end_time            = 1.0;
  P.time_step_size      = 1.0;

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

  // Dispersed fibers with H_22 != H_33, such that the strain energy depends on
  // the second fiber direction M_2. The orientation is E_1 = e_x and E_2 =
  // e_y, the default one or given as vectors, i.e., the fibers are m_i =
  // cos(phi) e_x -/+ sin(phi) e_y.
  std::shared_ptr<std::vector<Structure::IncompressibleFibrousTissueData<dim>::VectorType> const>
                            e1_orientations, e2_orientations;
  std::vector<unsigned int> degree_per_level;
  if(orientation_vectors)
  {
    e1_orientations  = create_orientation_vectors(*B.grid, *B.mapping, P.degree, 0);
    e2_orientations  = create_orientation_vectors(*B.grid, *B.mapping, P.degree, 1);
    degree_per_level = {P.degree};
  }

  B.materials = std::make_shared<Structure::MaterialDescriptor>();
  B.materials->emplace(0,
                       std::make_shared<Structure::IncompressibleFibrousTissueData<dim>>(
                         Structure::MaterialType::IncompressibleFibrousTissue,
                         100.0 /* shear modulus */,
                         2500.0 /* bulk modulus */,
                         fiber_angle_in_degree,
                         0.9168 /* H_11 */,
                         0.0759 /* H_22 */,
                         0.0073 /* H_33 */,
                         20.0 /* k_1 */,
                         2.0 /* k_2 */,
                         1.0 /* fiber switch limit */,
                         e1_orientations,
                         e2_orientations,
                         nullptr /* stiffness_scaling */,
                         nullptr /* robin_k_scaling */,
                         degree_per_level,
                         0.0 /* point_tolerance */,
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
interpolate_displacement(Structure::Operator<dim, Number> const & op, Tensor2 const & F)
{
  VectorType u;
  op.initialize_dof_vector(u);
  dealii::VectorTools::interpolate(op.get_mapping(),
                                   op.get_dof_handler(),
                                   HomogeneousDisplacement(F),
                                   u);
  return u;
}

// strain energy and maximum fiber stretch of the homogeneous deformation F
std::pair<double, double>
evaluate(Structure::Operator<dim, Number> const & op, Tensor2 const & F)
{
  VectorType const u = interpolate_displacement(op, F);
  VectorType       zero;
  op.initialize_dof_vector(zero);
  auto const diag = op.compute_step_mechanical_diagnostics(u, zero);
  return {diag.elastic_energy, diag.max_fiber_stretch};
}

Tensor2
rotation(Tensor1 axis, double const angle)
{
  axis /= axis.norm();
  Tensor2 R;
  for(unsigned int i = 0; i < dim; ++i)
    for(unsigned int j = 0; j < dim; ++j)
      R[i][j] = (i == j ? std::cos(angle) : 0.0) + (1.0 - std::cos(angle)) * axis[i] * axis[j];
  R[0][1] -= std::sin(angle) * axis[2];
  R[1][0] += std::sin(angle) * axis[2];
  R[0][2] += std::sin(angle) * axis[1];
  R[2][0] -= std::sin(angle) * axis[1];
  R[1][2] -= std::sin(angle) * axis[0];
  R[2][1] += std::sin(angle) * axis[0];
  return R;
}

void
print_check(dealii::ConditionalOStream & pcout,
            std::string const &          name,
            double const                 value,
            double const                 reference)
{
  double const error = std::abs(value - reference) / std::max(std::abs(reference), 1.0e-30);
  // Print words only, the comparison of the output ignores <, >, and =.
  pcout << "  " << std::left << std::setw(48) << name << " " << (error < 1.0e-10 ? "ok" : "FAILED")
        << std::endl;
}

void
run(MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  OperatorBundle reference = build_operator(mpi_comm);
  OperatorBundle bundle    = build_operator(mpi_comm);

  Structure::Operator<dim, Number> const & op_ref = *reference.op;
  Structure::Operator<dim, Number> &       op     = *bundle.op;

  // general deformation with stretch and shear
  Tensor2 F_a;
  F_a[0][0] = 1.10;
  F_a[0][1] = 0.25;
  F_a[0][2] = -0.05;
  F_a[1][0] = -0.10;
  F_a[1][1] = 0.95;
  F_a[1][2] = 0.15;
  F_a[2][0] = 0.05;
  F_a[2][1] = -0.20;
  F_a[2][2] = 1.05;

  // stretch along x
  Tensor2 D;
  D[0][0] = 1.3;
  D[1][1] = 1.0;
  D[2][2] = 1.0;

  Tensor2 const R = rotation(Tensor1({1.0, -2.0, 0.5}), 0.7);

  // 1) zero displacement
  {
    VectorType zero;
    op.initialize_dof_vector(zero);
    op.update_material_fiber_directions(zero);
    auto const result     = evaluate(op, F_a);
    auto const result_ref = evaluate(op_ref, F_a);
    pcout << "Zero displacement:" << std::endl;
    print_check(pcout, "strain energy at F_a", result.first, result_ref.first);
    print_check(pcout, "fiber stretch at F_a", result.second, result_ref.second);
  }

  // 2) rotation
  {
    op.update_material_fiber_directions(interpolate_displacement(op, R));
    auto const result     = evaluate(op, D * R);
    auto const result_ref = evaluate(op_ref, D);
    pcout << "Rotation R:" << std::endl;
    print_check(pcout, "strain energy at D R vs. original at D", result.first, result_ref.first);
    print_check(pcout, "fiber stretch at D R vs. original at D", result.second, result_ref.second);
  }

  // 3) general deformation
  {
    op.update_material_fiber_directions(interpolate_displacement(op, F_a));

    double const  phi              = fiber_angle_in_degree * dealii::numbers::PI / 180.0;
    Tensor2 const F_a_inv          = dealii::invert(F_a);
    double        stretch_expected = 0.0;
    for(double const sign : {-1.0, 1.0})
    {
      Tensor1 const m({std::cos(phi), sign * std::sin(phi), 0.0});
      stretch_expected = std::max(stretch_expected, 1.0 / (F_a_inv * m).norm());
    }
    Tensor1 const m({std::cos(phi), std::sin(phi), 0.0});
    double const  scaling = (D * m).norm();

    auto const result_a = evaluate(op, F_a);
    auto const result_c = evaluate(op, D * F_a);
    pcout << "General deformation F_a:" << std::endl;
    print_check(pcout,
                "fiber stretch at F_a vs. 1 / |F_a^{-1} m|",
                result_a.second,
                stretch_expected);
    print_check(pcout,
                "fiber stretch at D F_a vs. |D m| / |F_a^{-1} m|",
                result_c.second,
                scaling * stretch_expected);

    // 4) not cumulative
    op.update_material_fiber_directions(interpolate_displacement(op, F_a));
    auto const result_twice = evaluate(op, D * F_a);
    print_check(pcout, "pulled back twice vs. once", result_twice.first, result_c.first);

    VectorType zero;
    op.initialize_dof_vector(zero);
    op.update_material_fiber_directions(zero);
    auto const result_restored = evaluate(op, F_a);
    auto const result_ref      = evaluate(op_ref, F_a);
    print_check(pcout,
                "zero displacement afterwards vs. original",
                result_restored.first,
                result_ref.first);

    // 5) orientation given as vectors, which the pull-back has to keep
#if EXADG_WITH_EXADG_BIO
    OperatorBundle bundle_vectors = build_operator(mpi_comm, true /* orientation_vectors */);
    bundle_vectors.op->update_material_fiber_directions(
      interpolate_displacement(*bundle_vectors.op, F_a));
    auto const result_vectors = evaluate(*bundle_vectors.op, D * F_a);
    pcout << "Orientation vectors:" << std::endl;
    print_check(pcout,
                "strain energy at D F_a vs. default orientation",
                result_vectors.first,
                result_c.first);
#endif
  }
}

} // namespace
} // namespace ExaDG

int
main(int argc, char * argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  ExaDG::run(MPI_COMM_WORLD);

  return 0;
}
