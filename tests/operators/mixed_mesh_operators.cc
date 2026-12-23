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

// Operators on meshes with several types of cells sharing faces. For all
// degrees, continuous and discontinuous elements, and affine and non-affine
// cells, we check that
//  - the matrix-free Laplace operator is equal to the assembled matrix and
//    symmetric,
//  - the diagonal is equal to the diagonal of the matrix,
//  - the inverse block diagonal inverts the cell blocks of the matrix (DG),
//  - a linear solution fulfills the discrete equations with inhomogeneous
//    Dirichlet and Neumann boundary conditions, and
//  - the inverse mass operator inverts the mass operator.

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/mpi.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>

// ExaDG
#include <exadg/functions_and_boundary_conditions/interpolate.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/operators/constraints.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/inverse_mass_operator.h>
#include <exadg/operators/mass_operator.h>
#include <exadg/operators/quadrature.h>
#include <exadg/poisson/spatial_discretization/laplace_operator.h>

using namespace ExaDG;

using Number     = double;
using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;

template<int dim>
dealii::Tensor<1, dim>
get_gradient()
{
  dealii::Tensor<1, dim> gradient;
  for(unsigned int d = 0; d < dim; ++d)
    gradient[d] = 1.0 + 0.5 * d;
  return gradient;
}

template<int dim>
class LinearSolution : public dealii::Function<dim>
{
public:
  double
  value(dealii::Point<dim> const & p, unsigned int const) const final
  {
    return 0.3 + get_gradient<dim>() * p;
  }
};

void
fill_random(VectorType & vector)
{
  // independent of the number of processes up to the numbering of the DoFs
  for(auto const i : vector.locally_owned_elements())
    vector(i) = std::sin(1.0 + 1.7 * i);
}

double
relative_difference(VectorType const & a, VectorType const & b)
{
  VectorType difference(a);
  difference -= b;
  return difference.linfty_norm() / b.linfty_norm();
}

template<int dim>
void
create_grid(Grid<dim> & grid, bool const distort, MPI_Comm const & mpi_comm)
{
  auto const lambda_create_triangulation =
    [&](dealii::Triangulation<dim> & tria,
        std::vector<dealii::GridTools::PeriodicFacePair<
          typename dealii::Triangulation<dim>::cell_iterator>> & /* periodic_face_pairs */,
        unsigned int const global_refinements,
        std::vector<unsigned int> const & /* vector_local_refinements */) {
      dealii::Point<dim> p1, p2;
      for(unsigned int d = 0; d < dim; ++d)
        p2[d] = 1.0 + 0.2 * d;

      // four layers contain all types of cells in 3d
      std::vector<unsigned int> repetitions(dim, 2);
      repetitions[dim - 1] = 4;
      create_subdivided_hyper_rectangle(
        tria, repetitions, p1, p2, ElementType::Mixed, true /* colorize */);

      tria.refine_global(global_refinements);

      // The last coordinate is not changed, such that the normal of the
      // boundary with Neumann conditions is constant. Quadrilateral faces
      // remain planar, since a linear mapping of the faces is exact then.
      if(distort)
        dealii::GridTools::transform(
          [](dealii::Point<dim> const & p) {
            dealii::Point<dim> q = p;
            q[0] *= 1.0 + 0.3 * p[1];
            return q;
          },
          tria);
    };

  GridData grid_data;
  grid_data.element_type                 = ElementType::Mixed;
  grid_data.triangulation_type           = TriangulationType::FullyDistributed;
  grid_data.n_refine_global              = dim == 2 ? 1 : 0;
  grid_data.create_coarse_triangulations = false;

  GridUtilities::create_triangulation<dim>(
    grid, mpi_comm, grid_data, lambda_create_triangulation, {} /* no local refinements */);
}

template<int dim>
void
test(Grid<dim> const &  grid,
     bool const         distorted,
     bool const         is_dg,
     unsigned int const degree,
     MPI_Comm const &   mpi_comm)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  auto const check = [&](std::string const & name, double const error, double const tolerance) {
    if(error < tolerance)
      pcout << "    " << name << ": OK" << std::endl;
    else
      pcout << "    " << name << ": FAIL, error = " << error << std::endl;
  };

  std::shared_ptr<dealii::Mapping<dim>> mapping;
  GridUtilities::create_mapping(mapping, ElementType::Mixed, 1 /* mapping_degree */);

  auto const fe = create_finite_element<dim>(ElementType::Mixed, is_dg, 1, degree);

  dealii::DoFHandler<dim> dof_handler(*grid.triangulation);
  distribute_dofs(dof_handler, *fe);

  pcout << "  dim = " << dim << (distorted ? ", distorted" : ", Cartesian")
        << (is_dg ? ", DG" : ", CG") << ", degree = " << degree << ": "
        << grid.triangulation->n_global_active_cells() << " cells, " << dof_handler.n_dofs()
        << " DoFs" << std::endl;

  // Dirichlet boundary conditions apart from the upper boundary in the last
  // direction, whose normal is not changed by the distortion
  dealii::types::boundary_id const neumann_id = 2 * dim - 1;

  auto bc = std::make_shared<Poisson::BoundaryDescriptor<0, dim>>();
  for(dealii::types::boundary_id id = 0; id < 2 * dim - 1; ++id)
    bc->dirichlet_bc[id] = std::make_shared<LinearSolution<dim>>();
  bc->neumann_bc[neumann_id] =
    std::make_shared<dealii::Functions::ConstantFunction<dim>>(get_gradient<dim>()[dim - 1]);

  dealii::AffineConstraints<Number> constraints, constraints_inhomogeneous;
  if(not is_dg)
  {
    std::map<dealii::types::boundary_id, dealii::ComponentMask> dirichlet_ids;
    for(auto const & it : bc->dirichlet_bc)
      dirichlet_ids[it.first] = dealii::ComponentMask();

    add_hanging_node_and_periodicity_constraints(constraints_inhomogeneous, grid, dof_handler);
    constraints.copy_from(constraints_inhomogeneous);
    add_homogeneous_dirichlet_constraints(constraints, dof_handler, dirichlet_ids);
  }
  constraints_inhomogeneous.close();
  constraints.close();

  MatrixFreeData<dim, Number> matrix_free_data;
  matrix_free_data.append_mapping_flags(
    Poisson::Operators::LaplaceKernel<dim, Number, 1>::get_mapping_flags(is_dg, true));
  matrix_free_data.insert_dof_handler(&dof_handler, "dof");
  matrix_free_data.insert_constraint(&constraints, "dof");
  matrix_free_data.insert_dof_handler(&dof_handler, "dof_inhomogeneous");
  matrix_free_data.insert_constraint(&constraints_inhomogeneous, "dof_inhomogeneous");
  matrix_free_data.insert_quadrature(*create_quadrature<dim>(ElementType::Mixed, degree + 1),
                                     "quad");

  dealii::MatrixFree<dim, Number> matrix_free;
  matrix_free.reinit(*mapping,
                     matrix_free_data.get_dof_handler_vector(),
                     matrix_free_data.get_constraint_vector(),
                     matrix_free_data.get_quadrature_vector(),
                     matrix_free_data.data);

  // Laplace operator
  Poisson::LaplaceOperatorData<0, dim> laplace_data;
  laplace_data.dof_index = matrix_free_data.get_dof_index("dof");
  if(not is_dg)
    laplace_data.dof_index_inhomogeneous = matrix_free_data.get_dof_index("dof_inhomogeneous");
  laplace_data.quad_index = matrix_free_data.get_quad_index("quad");
  laplace_data.bc         = bc;

  Poisson::LaplaceOperator<dim, Number, 1> laplace_operator;
  laplace_operator.initialize(matrix_free, constraints, laplace_data, false /* assemble_matrix */);

  VectorType src, src_2, dst, dst_2, reference;
  laplace_operator.initialize_dof_vector(src);
  src_2.reinit(src);
  dst.reinit(src);
  dst_2.reinit(src);
  reference.reinit(src);

  fill_random(src);
  src_2 = src;
  src_2.scale(src);
  constraints.set_zero(src);
  constraints.set_zero(src_2);

  dealii::TrilinosWrappers::SparseMatrix matrix;
  laplace_operator.init_system_matrix(matrix, mpi_comm);
  laplace_operator.calculate_system_matrix(matrix);

  laplace_operator.vmult(dst, src);
  matrix.vmult(reference, src);
  constraints.set_zero(dst);
  constraints.set_zero(reference);
  check("matrix-free operator equal to matrix", relative_difference(dst, reference), 1.e-12);

  laplace_operator.vmult(dst_2, src_2);
  double const a = src_2 * dst, b = src * dst_2;
  check("symmetry                            ",
        std::abs(a - b) / (dst.l2_norm() * src_2.l2_norm()),
        1.e-12);

  laplace_operator.calculate_diagonal(dst);
  for(auto const i : reference.locally_owned_elements())
    reference(i) = matrix.diag_element(i);
  constraints.set_zero(dst);
  constraints.set_zero(reference);
  check("diagonal equal to matrix diagonal   ", relative_difference(dst, reference), 1.e-12);

  if(is_dg)
  {
    // multiply with the cell blocks of the matrix
    std::vector<dealii::types::global_dof_index> dof_indices;
    for(auto const & cell : dof_handler.active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        dof_indices.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(dof_indices);
        for(auto const i : dof_indices)
        {
          dst(i) = 0.0;
          for(auto const j : dof_indices)
            dst(i) += matrix.el(i, j) * src(j);
        }
      }
    }
    laplace_operator.initialize_block_diagonal_preconditioner(true);
    laplace_operator.apply_inverse_block_diagonal(dst_2, dst);
    check("inverse block diagonal              ", relative_difference(dst_2, src), 1.e-9);
  }

  // linear solution
  {
    VectorType solution, rhs;
    solution.reinit(src);
    rhs.reinit(src);
    Utilities::interpolate(*mapping, dof_handler, LinearSolution<dim>(), solution);

    laplace_operator.set_time(0.0);
    laplace_operator.rhs(rhs);

    // evaluate() computes the residual since the right-hand side function is
    // zero
    laplace_operator.evaluate(dst, solution);
    constraints.set_zero(dst);
    constraints.set_zero(rhs);
    check("linear solution                     ", dst.linfty_norm() / rhs.linfty_norm(), 1.e-11);

    VectorType constrained_solution;
    constrained_solution.reinit(src);
    if(not is_dg)
    {
      laplace_operator.set_inhomogeneous_constrained_values(constrained_solution);
      double error = 0.0;
      for(auto const i : solution.locally_owned_elements())
        if(constraints.is_constrained(i))
          error = std::max(error, std::abs(solution(i) - constrained_solution(i)));
      check("Dirichlet values                    ",
            dealii::Utilities::MPI::max(error, mpi_comm),
            1.e-12);
    }
  }

  // inverse mass operator
  if(is_dg)
  {
    MassOperatorData<dim, Number> mass_operator_data;
    mass_operator_data.dof_index  = laplace_data.dof_index;
    mass_operator_data.quad_index = laplace_data.quad_index;
    MassOperator<dim, 1, Number> mass_operator;
    mass_operator.initialize(matrix_free, constraints, mass_operator_data);
    mass_operator.vmult(dst, src);

    bool const affine =
      std::all_of(matrix_free.get_mapping_info().cell_type.begin(),
                  matrix_free.get_mapping_info().cell_type.end(),
                  [](auto const g) {
                    return g <= dealii::internal::MatrixFreeFunctions::GeometryType::affine;
                  });
    bool const all_affine = dealii::Utilities::MPI::min((int)affine, mpi_comm) == 1;

    std::vector<InverseMassType> types = {InverseMassType::ElementwiseKrylovSolver,
                                          InverseMassType::BlockMatrices};
    if(all_affine)
      types.push_back(InverseMassType::MatrixfreeOperator);

    for(auto const type : types)
    {
      InverseMassOperatorData<Number> inverse_mass_operator_data;
      inverse_mass_operator_data.dof_index                      = laplace_data.dof_index;
      inverse_mass_operator_data.quad_index                     = laplace_data.quad_index;
      inverse_mass_operator_data.parameters.implementation_type = type;
      inverse_mass_operator_data.parameters.preconditioner      = PreconditionerMass::PointJacobi;
      inverse_mass_operator_data.parameters.solver_data =
        SolverData(1000, 1.e-20, 1.e-12, LinearSolver::CG);

      InverseMassOperator<dim, 1, Number> inverse_mass_operator;
      inverse_mass_operator.initialize(matrix_free, inverse_mass_operator_data);
      inverse_mass_operator.apply(dst_2, dst);
      check("inverse mass, " + Utilities::enum_to_string(type),
            relative_difference(dst_2, src),
            1.e-9);
    }
  }
}

template<int dim>
void
run(MPI_Comm const & mpi_comm)
{
  for(bool const distort : {false, true})
  {
    Grid<dim> grid;
    create_grid(grid, distort, mpi_comm);

    for(bool const is_dg : {false, true})
      for(unsigned int degree = 1; degree <= 3; ++degree)
        test<dim>(grid, distort, is_dg, degree, mpi_comm);
  }
}

int
main(int argc, char ** argv)
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    run<2>(MPI_COMM_WORLD);
    run<3>(MPI_COMM_WORLD);
  }
  catch(std::exception & exc)
  {
    std::cerr << "Exception on processing: " << std::endl << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
