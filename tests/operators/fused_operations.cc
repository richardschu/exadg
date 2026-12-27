/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

// Compares the matrix-vector product with fused vector operations, i.e. with operations executed on
// ranges of the vectors within the loops over the cells and faces, to the standard matrix-vector
// product, and the conjugate gradient solver based on it to the one of deal.II. The mesh has
// hanging nodes, and the vectors are not zero in the constrained entries. The norms do not depend
// on the number of processes, although the face integrals only exchange a part of the data of
// neighboring cells.

// deal.II
#include <deal.II/distributed/tria.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/projection_operator.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/poisson/spatial_discretization/laplace_operator.h>
#include <exadg/solvers_and_preconditioners/preconditioners/inverse_mass_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_cg.h>

using namespace ExaDG;

typedef double                                             Number;
typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

// active on the first process only, see main()
dealii::ConditionalOStream pcout(std::cout, false);

template<int dim>
class Function : public dealii::Function<dim>
{
public:
  Function(unsigned int const n_components) : dealii::Function<dim>(n_components)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    double value = 1.0 + component;
    for(unsigned int d = 0; d < dim; ++d)
      value *= std::sin(1.0 + (d + 1.0 + component) * p[d]);
    return value;
  }
};

template<typename Operator, typename Preconditioner>
void
check(Operator const & op, Preconditioner const & preconditioner, VectorType const & src)
{
  auto const relative_error = [](VectorType a, VectorType const & b) {
    a -= b;
    double const error = a.l2_norm() / b.l2_norm();
    return error < 1.e-12 ? "ok" : "failed: " + std::to_string(error);
  };

  VectorType dst, dst_fused, dst_after;
  op.initialize_dof_vector(dst);
  op.initialize_dof_vector(dst_fused);
  op.initialize_dof_vector(dst_after);

  auto const compare_vmult = [&](auto const & object, std::string const & name) {
    object.vmult(dst, src);

    // The operation before the loop has to initialize the result, the operation after it needs the
    // final result.
    dst_fused = 1.e10;
    dst_after = 0.0;
    object.vmult(
      dst_fused,
      src,
      [&](unsigned int const begin, unsigned int const end) {
        std::fill(dst_fused.begin() + begin, dst_fused.begin() + end, 0.0);
      },
      [&](unsigned int const begin, unsigned int const end) {
        for(unsigned int i = begin; i < end; ++i)
          dst_after.local_element(i) += dst_fused.local_element(i);
      });

    pcout << "    " << name << ": norm = " << std::scientific << std::setprecision(8)
          << dst.l2_norm() << ", fused " << relative_error(dst_fused, dst) << ", operation after "
          << relative_error(dst_after, dst) << std::endl;
  };
  compare_vmult(op, "Operator      ");
  compare_vmult(preconditioner, "Preconditioner");

  VectorType solution, solution_fused;
  op.initialize_dof_vector(solution);
  op.initialize_dof_vector(solution_fused);

  dealii::ReductionControl     control(1000, 1.e-20, 1.e-10), control_fused(1000, 1.e-20, 1.e-10);
  dealii::SolverCG<VectorType> solver(control);
  solver.solve(op, solution, src, preconditioner);

  Krylov::SolverCGFused<Number> solver_fused(control_fused);
  solver_fused.solve(op, solution_fused, src, preconditioner);

  // the number of iterations depends on round-off errors
  int const difference = int(control.last_step()) - int(control_fused.last_step());
  solution_fused -= solution;
  pcout << "    CG: "
        << (std::abs(difference) < 2 and
                solution_fused.linfty_norm() < 1.e-8 * solution.linfty_norm() ?
              "ok" :
              "failed")
        << std::endl;
}

template<int dim>
void
test(unsigned int const degree, unsigned int const n_refinements)
{
  dealii::parallel::distributed::Triangulation<dim> triangulation(MPI_COMM_WORLD);
  dealii::GridGenerator::hyper_cube(triangulation, 0.0, 1.0);
  triangulation.refine_global(n_refinements);
  for(auto const & cell : triangulation.active_cell_iterators())
    if(cell->is_locally_owned() and cell->center().norm() < 0.5)
      cell->set_refine_flag();
  triangulation.execute_coarsening_and_refinement();

  dealii::MappingQ1<dim> const mapping;

  for(bool const is_dg : {false, true})
    for(unsigned int const n_components : {1, dim})
    {
      bool const is_projection = n_components == dim;
      if(is_projection and not is_dg)
        continue;

      auto const fe =
        create_finite_element<dim>(ElementType::Hypercube, is_dg, n_components, degree);
      dealii::DoFHandler<dim> dof_handler(triangulation);
      dof_handler.distribute_dofs(*fe);

      dealii::AffineConstraints<Number> constraints(dof_handler.locally_owned_dofs(),
                                                    dealii::DoFTools::extract_locally_relevant_dofs(
                                                      dof_handler));
      if(not is_dg)
      {
        dealii::DoFTools::make_hanging_node_constraints(dof_handler, constraints);
        dealii::VectorTools::interpolate_boundary_values(
          mapping, dof_handler, 0, dealii::Functions::ZeroFunction<dim>(), constraints);
      }
      constraints.close();

      MatrixFreeData<dim, Number> data;
      if(is_projection)
      {
        data.append_mapping_flags(MassKernel<dim, Number>::get_mapping_flags());
        data.append_mapping_flags(
          IncNS::Operators::DivergencePenaltyKernel<dim, Number>::get_mapping_flags());
        data.append_mapping_flags(
          IncNS::Operators::ContinuityPenaltyKernel<dim, Number>::get_mapping_flags());
      }
      else
        data.append_mapping_flags(
          Poisson::Operators::LaplaceKernel<dim, Number, 1>::get_mapping_flags(is_dg, is_dg));
      data.insert_dof_handler(&dof_handler, "dof");
      data.insert_constraint(&constraints, "dof");
      data.insert_quadrature(dealii::QGauss<1>(degree + 1), "quad");

      dealii::MatrixFree<dim, Number> matrix_free;
      matrix_free.reinit(mapping,
                         data.get_dof_handler_vector(),
                         data.get_constraint_vector(),
                         data.get_quadrature_vector(),
                         data.data);

      VectorType src;
      matrix_free.initialize_dof_vector(src);
      dealii::VectorTools::interpolate(mapping, dof_handler, Function<dim>(n_components), src);
      src.zero_out_ghost_values();

      pcout << (is_projection ? "Projection operator" : "Laplace operator") << ", dim = " << dim
            << ", degree = " << degree << (is_dg ? ", discontinuous" : ", continuous") << ", "
            << dof_handler.n_dofs() << " degrees of freedom" << std::endl;

      if(is_projection)
      {
        IncNS::ProjectionOperatorData<dim> operator_data;
        operator_data.use_divergence_penalty = true;
        operator_data.use_continuity_penalty = true;

        IncNS::Operators::DivergencePenaltyKernelData divergence_data;
        divergence_data.degree = degree;
        IncNS::Operators::ContinuityPenaltyKernelData continuity_data;
        continuity_data.degree = degree;

        IncNS::ProjectionOperator<dim, Number> projection_operator;
        projection_operator.initialize(
          matrix_free, constraints, operator_data, divergence_data, continuity_data);
        projection_operator.update(src, 0.1);

        InverseMassPreconditioner<dim, dim, Number> const preconditioner(
          matrix_free, InverseMassOperatorData<Number>());

        check(projection_operator, preconditioner, src);
      }
      else
      {
        auto bc = std::make_shared<Poisson::BoundaryDescriptor<0, dim>>();
        bc->dirichlet_bc.insert({0, std::make_shared<dealii::Functions::ZeroFunction<dim>>(1)});

        Poisson::LaplaceOperatorData<0, dim> operator_data;
        operator_data.bc = bc;

        Poisson::LaplaceOperator<dim, Number, 1> laplace_operator;
        laplace_operator.initialize(matrix_free, constraints, operator_data, false);

        PreconditionerBase<Number> const & preconditioner =
          JacobiPreconditioner<Poisson::LaplaceOperator<dim, Number, 1>>(laplace_operator, true);

        check(laplace_operator, preconditioner, src);
      }
    }
}

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  pcout.set_condition(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  test<2>(2, 5);
  test<2>(4, 4);
  test<3>(3, 2);
}
