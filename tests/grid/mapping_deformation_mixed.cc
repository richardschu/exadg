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
 * Solves the mesh deformation problems (Poisson, linear and nonlinear
 * elasticity) on meshes with several types of cells. The displacement
 * prescribed on the boundary is affine, which all problems reproduce exactly in
 * the interior, such that the Jacobian determinant is constant.
 */

// C/C++
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/mpi.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/grid/mapping_deformation_poisson.h>
#include <exadg/grid/mapping_deformation_structure.h>
#include <exadg/structure/material/library/st_venant_kirchhoff.h>

namespace ExaDG
{
namespace
{
using Number     = double;
using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;

enum class Problem
{
  Poisson,
  LinearElasticity,
  NonlinearElasticity
};

template<int dim>
dealii::Tensor<2, dim>
displacement_gradient()
{
  dealii::Tensor<2, dim> gradient;
  for(unsigned int i = 0; i < dim; ++i)
    for(unsigned int j = 0; j < dim; ++j)
      gradient[i][j] = (i == j ? 0.1 : -0.06) * (1.0 + i);
  return gradient;
}

// The displacement increases linearly in time.
template<int dim>
class AffineDisplacement : public dealii::Function<dim>
{
public:
  AffineDisplacement() : dealii::Function<dim>(dim)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const c) const final
  {
    return this->get_time() * (displacement_gradient<dim>()[c] * p);
  }
};

template<int dim>
void
run(Problem const problem, ElementType const element_type, MPI_Comm const & mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  unsigned int const degree = 2;

  GridData grid_data;
  grid_data.triangulation_type           = TriangulationType::FullyDistributed;
  grid_data.element_type                 = element_type;
  grid_data.n_refine_global              = 1;
  grid_data.create_coarse_triangulations = true;

  auto const create_triangulation =
    [&](
      dealii::Triangulation<dim> & tria,
      std::vector<
        dealii::GridTools::PeriodicFacePair<typename dealii::Triangulation<dim>::cell_iterator>> &,
      unsigned int const n_refine_global,
      std::vector<unsigned int> const &) {
      dealii::Point<dim> p1, p2;
      for(unsigned int d = 0; d < dim; ++d)
        p2[d] = 1.0;
      // four layers in the last direction contain all types of cells in 3d
      std::vector<unsigned int> repetitions(dim, 1);
      repetitions[dim - 1] = 4;
      create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, element_type);
      tria.refine_global(n_refine_global);
    };

  auto grid = std::make_shared<Grid<dim>>();
  GridUtilities::create_triangulation_with_multigrid<dim>(
    *grid, mpi_comm, grid_data, true, create_triangulation, {});

  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;
  GridUtilities::create_mapping_with_multigrid(
    mapping, multigrid_mappings, element_type, 1, 1, true);

  auto const zero         = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  auto const displacement = std::make_shared<AffineDisplacement<dim>>();

  SolverData const solver_data(1000, 1.0e-12, 1.0e-12, LinearSolver::CG);

  // silence the output of the setup
  std::ostringstream sink;
  std::streambuf *   buffer = std::cout.rdbuf(sink.rdbuf());

  // The operators keep a reference to the parameters.
  Poisson::Parameters   param_poisson;
  Structure::Parameters param_structure;

  std::shared_ptr<DeformedMappingBase<dim, Number>> deformed_mapping;
  if(problem == Problem::Poisson)
  {
    Poisson::Parameters & param  = param_poisson;
    param.right_hand_side        = false;
    param.grid                   = grid_data;
    param.degree                 = degree;
    param.mapping_degree         = 1;
    param.spatial_discretization = Poisson::SpatialDiscretization::CG;
    param.solver_data            = solver_data;
    param.preconditioner         = Poisson::Preconditioner::Multigrid;
    param.multigrid_data.type    = MultigridType::phMG;
    param.check();

    auto bc = std::make_shared<Poisson::BoundaryDescriptor<1, dim>>();
    bc->dirichlet_bc.emplace(0, displacement);
    bc->dirichlet_bc_component_mask.emplace(0, dealii::ComponentMask());

    auto field_functions             = std::make_shared<Poisson::FieldFunctions<dim>>();
    field_functions->right_hand_side = zero;

    deformed_mapping = std::make_shared<Poisson::DeformedMapping<dim, Number>>(
      grid, mapping, multigrid_mappings, bc, field_functions, param, "Poisson", mpi_comm);
  }
  else
  {
    Structure::Parameters & param = param_structure;
    param.problem_type            = Structure::ProblemType::Steady;
    param.large_deformation       = problem == Problem::NonlinearElasticity;
    param.pull_back_body_force    = false;
    param.pull_back_traction      = false;
    param.grid                    = grid_data;
    param.degree                  = degree;
    param.mapping_degree          = 1;
    param.newton_solver_data      = Newton::SolverData(100, 1.0e-12, 1.0e-12);
    param.solver_data             = solver_data;
    param.preconditioner          = Structure::Preconditioner::Multigrid;
    param.multigrid_data.type     = MultigridType::phMG;
    param.check();

    auto bc = std::make_shared<Structure::BoundaryDescriptor<dim>>();
    bc->dirichlet_bc.emplace(0, displacement);
    bc->dirichlet_bc_initial_acceleration.emplace(0, zero);
    bc->dirichlet_bc_component_mask.emplace(0, dealii::ComponentMask());

    auto field_functions                  = std::make_shared<Structure::FieldFunctions<dim>>();
    field_functions->right_hand_side      = zero;
    field_functions->initial_displacement = zero;
    field_functions->initial_velocity     = zero;

    auto material_descriptor = std::make_shared<Structure::MaterialDescriptor>();
    material_descriptor->emplace(0,
                                 std::make_shared<Structure::StVenantKirchhoffData<dim>>(
                                   Structure::MaterialType::StVenantKirchhoff,
                                   1.0,
                                   0.3,
                                   dim == 2 ? Structure::Type2D::PlaneStrain :
                                              Structure::Type2D::Undefined));

    deformed_mapping =
      std::make_shared<Structure::DeformedMapping<dim, Number>>(grid,
                                                                mapping,
                                                                multigrid_mappings,
                                                                bc,
                                                                field_functions,
                                                                material_descriptor,
                                                                param,
                                                                "elasticity",
                                                                false,
                                                                false,
                                                                mpi_comm);
  }
  std::cout.rdbuf(buffer);

  std::string const name = problem == Problem::Poisson          ? "Poisson" :
                           problem == Problem::LinearElasticity ? "linear elasticity" :
                                                                  "nonlinear elasticity";
  pcout << "  " << name << ", " << Utilities::enum_to_string(element_type) << ":" << std::endl;

  auto const              fe = create_finite_element<dim>(element_type, false, dim, degree);
  dealii::DoFHandler<dim> dof_handler(*grid->triangulation);
  distribute_dofs(dof_handler, *fe);

  for(unsigned int step = 1; step <= 2; ++step)
  {
    double const time = 0.5 * step;

    // The first Newton iterates may contain inverted cells, silence the warning.
    buffer = std::cout.rdbuf(sink.rdbuf());
    deformed_mapping->update(time, false, step);
    std::cout.rdbuf(buffer);

    // coordinates of the deformed grid
    VectorType coordinates, exact;
    coordinates.reinit(dof_handler.locally_owned_dofs(),
                       dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                       mpi_comm);
    exact.reinit(coordinates);
    deformed_mapping->fill_grid_coordinates_vector(coordinates, dof_handler);

    dealii::VectorTools::interpolate(*mapping,
                                     dof_handler,
                                     dealii::Functions::IdentityFunction<dim>(),
                                     exact);
    exact -= coordinates;

    displacement->set_time(time);
    VectorType u(exact);
    dealii::VectorTools::interpolate(*mapping, dof_handler, *displacement, u);
    exact += u;

    dealii::Tensor<2, dim> F = time * displacement_gradient<dim>();
    for(unsigned int d = 0; d < dim; ++d)
      F[d][d] += 1.0;
    double const J = deformed_mapping->compute_min_cell_jacobian();

    if(std::getenv("VERBOSE") != nullptr)
      pcout << "    " << exact.linfty_norm() << " " << J - dealii::determinant(F) << std::endl;

    pcout << "    time " << time
          << ", grid coordinates: " << (exact.linfty_norm() < 1.0e-9 ? "ok" : "FAILED")
          << ", minimum Jacobian: "
          << (std::abs(J - dealii::determinant(F)) < 1.0e-8 ? "ok" : "FAILED") << std::endl;
  }

  std::ostringstream iterations;
  buffer = std::cout.rdbuf(iterations.rdbuf());
  deformed_mapping->print_iterations();
  std::cout.rdbuf(buffer);
  if(std::getenv("VERBOSE") != nullptr)
    pcout << iterations.str() << std::endl;
}
} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  using namespace ExaDG;

  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  bool const is_root = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0;

  std::vector<ElementType> types = {ElementType::Mixed};
  if(std::getenv("VERBOSE") != nullptr)
    types = {ElementType::Hypercube, ElementType::Simplex, ElementType::Mixed};

  for(unsigned int const dim : {2, 3})
  {
    if(is_root)
      std::cout << dim << "d:" << std::endl;
    for(auto const problem :
        {Problem::Poisson, Problem::LinearElasticity, Problem::NonlinearElasticity})
    {
      for(auto const type : types)
      {
        if(dim == 2)
          run<2>(problem, type, MPI_COMM_WORLD);
        else
          run<3>(problem, type, MPI_COMM_WORLD);
      }
    }
  }

  return 0;
}
