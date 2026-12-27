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

// Compares the diagonal of the matrices of a cell integral computed by sum factorization to the one
// computed by applying the cell integral to all shape functions. The cell integral couples values,
// gradients, and components, and is not symmetric.

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/matrix_free/cell_diagonal.h>
#include <exadg/operators/finite_element.h>

using namespace ExaDG;

typedef double Number;

template<int dim>
void
test(unsigned int const                             degree,
     unsigned int const                             n_q_points_1d,
     dealii::EvaluationFlags::EvaluationFlags const flags)
{
  typedef CellIntegrator<dim, dim, Number> Integrator;

  dealii::Triangulation<dim> triangulation;
  dealii::GridGenerator::hyper_ball(triangulation);
  dealii::MappingQ<dim> const mapping(2);

  auto const fe = create_finite_element<dim>(ElementType::Hypercube, false, dim, degree);
  dealii::DoFHandler<dim> dof_handler(triangulation);
  dof_handler.distribute_dofs(*fe);

  dealii::AffineConstraints<Number> constraints;
  constraints.close();

  typename dealii::MatrixFree<dim, Number>::AdditionalData data;
  data.mapping_update_flags =
    dealii::update_values | dealii::update_gradients | dealii::update_quadrature_points;

  dealii::MatrixFree<dim, Number> matrix_free;
  matrix_free.reinit(mapping, dof_handler, constraints, dealii::QGauss<1>(n_q_points_1d), data);

  auto const cell_integral = [&](Integrator & integrator) {
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      auto const x = integrator.quadrature_point(q);

      dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> value, value_out;
      dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> gradient, gradient_out;
      if(flags & dealii::EvaluationFlags::values)
        value = integrator.get_value(q);
      if(flags & dealii::EvaluationFlags::gradients)
        gradient = integrator.get_gradient(q);

      value_out    = (2.0 + x[0]) * value + gradient * x;
      gradient_out = (3.0 + x[1] * x[0]) * gradient + x[1] * transpose(gradient) +
                     outer_product(x, gradient * x) + outer_product(value, x) * 0.5;

      if(flags & dealii::EvaluationFlags::values)
        integrator.submit_value(value_out, q);
      if(flags & dealii::EvaluationFlags::gradients)
        integrator.submit_gradient(gradient_out, q);
    }
  };

  Integrator integrator(matrix_free);
  AssertThrow(
    (CellDiagonal<dim, dim, Number>::is_supported(integrator.get_shape_info(), flags, flags)),
    dealii::ExcInternalError());
  CellDiagonal<dim, dim, Number> cell_diagonal(integrator.get_shape_info(), flags);

  double error = 0.0, max = 0.0;
  for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
  {
    integrator.reinit(cell);
    cell_diagonal.compute(integrator, cell_integral);
    std::vector<dealii::VectorizedArray<Number>> const diagonal(integrator.begin_dof_values(),
                                                                integrator.begin_dof_values() +
                                                                  integrator.dofs_per_cell);

    for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
    {
      for(unsigned int j = 0; j < integrator.dofs_per_cell; ++j)
        integrator.begin_dof_values()[j] = i == j ? 1.0 : 0.0;
      integrator.evaluate(flags);
      cell_integral(integrator);
      integrator.integrate(flags);

      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(cell); ++v)
      {
        double const reference = integrator.begin_dof_values()[i][v];
        error                  = std::max(error, std::abs(diagonal[i][v] - reference));
        max                    = std::max(max, std::abs(reference));
      }
    }
  }

  std::cout << "dim = " << dim << ", degree = " << degree
            << ", quadrature points = " << n_q_points_1d
            << (flags & dealii::EvaluationFlags::values ? ", values" : "")
            << (flags & dealii::EvaluationFlags::gradients ? ", gradients" : "") << ": "
            << (error < 1.e-12 * max ? "ok" : "failed: " + std::to_string(error / max))
            << std::endl;
}

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  auto const values    = dealii::EvaluationFlags::values;
  auto const gradients = dealii::EvaluationFlags::gradients;

  for(auto const flags : {values, gradients, values | gradients})
  {
    test<2>(1, 2, flags);
    test<2>(4, 5, flags);
    test<3>(2, 3, flags);
    test<3>(3, 5, flags);
  }
}
