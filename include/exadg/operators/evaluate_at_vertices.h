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

#ifndef EXADG_OPERATORS_EVALUATE_AT_VERTICES_H_
#define EXADG_OPERATORS_EVALUATE_AT_VERTICES_H_

// C/C++
#include <vector>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/tensor.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

namespace ExaDG
{
/*
 * Calls `function(cell, vertex, index)` for the vertices of all locally owned
 * cells (of the active mesh or multigrid level of `matrix_free`) with
 * index = (batch * n_lanes + lane) * n_vertices + vertex.
 */
template<int dim, typename Number, typename Function>
void
for_each_cell_vertex(dealii::MatrixFree<dim, Number> const & matrix_free,
                     unsigned int const                      dof_index,
                     Function const &                        function)
{
  unsigned int const n_lanes = dealii::VectorizedArray<Number>::size();

  for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
  {
    for(unsigned int lane = 0; lane < matrix_free.n_active_entries_per_cell_batch(batch); ++lane)
    {
      auto const cell = matrix_free.get_cell_iterator(batch, lane, dof_index);
      for(unsigned int const v : cell->vertex_indices())
        function(cell, v, (batch * n_lanes + lane) * cell->n_vertices() + v);
    }
  }
}

/*
 * Evaluates a finite element function with dim components at the vertices of
 * all locally owned cells, see for_each_cell_vertex() for the order of the
 * values. The ghost values of `vector` have to be up to date for continuous
 * elements.
 */
template<int dim, typename Number>
std::vector<dealii::Tensor<1, dim>>
evaluate_at_vertices(dealii::MatrixFree<dim, Number> const &                    matrix_free,
                     unsigned int const                                         dof_index,
                     dealii::LinearAlgebra::distributed::Vector<Number> const & vector)
{
  dealii::FiniteElement<dim> const & fe = matrix_free.get_dof_handler(dof_index).get_fe();

  AssertThrow(fe.n_components() == dim and fe.is_primitive(),
              dealii::ExcMessage("The evaluation at vertices is only implemented for primitive "
                                 "elements with dim components."));

  auto const         reference_cell = fe.reference_cell();
  unsigned int const n_vertices     = reference_cell.n_vertices();

  dealii::FullMatrix<double> shape_values(n_vertices, fe.n_dofs_per_cell());
  for(unsigned int v = 0; v < n_vertices; ++v)
    for(unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
      shape_values(v, i) = fe.shape_value(i, reference_cell.vertex(v));

  std::vector<dealii::Tensor<1, dim>> values(matrix_free.n_cell_batches() *
                                             dealii::VectorizedArray<Number>::size() * n_vertices);

  std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());

  bool const on_level = matrix_free.get_mg_level() != dealii::numbers::invalid_unsigned_int;

  for_each_cell_vertex(matrix_free,
                       dof_index,
                       [&](auto const & cell, unsigned int const v, unsigned int const index) {
                         if(v == 0)
                         {
                           if(on_level)
                             cell->get_mg_dof_indices(dof_indices);
                           else
                             cell->get_dof_indices(dof_indices);
                         }

                         for(unsigned int i = 0; i < dof_indices.size(); ++i)
                           values[index][fe.system_to_component_index(i).first] +=
                             shape_values(v, i) * double(vector(dof_indices[i]));
                       });

  return values;
}

/*
 * The same for an analytical function with dim components.
 */
template<int dim, typename Number>
std::vector<dealii::Tensor<1, dim>>
evaluate_at_vertices(dealii::MatrixFree<dim, Number> const & matrix_free,
                     unsigned int const                      dof_index,
                     dealii::Function<dim> const &           analytical_function)
{
  unsigned int const n_vertices =
    matrix_free.get_dof_handler(dof_index).get_fe().reference_cell().n_vertices();

  std::vector<dealii::Tensor<1, dim>> values(matrix_free.n_cell_batches() *
                                             dealii::VectorizedArray<Number>::size() * n_vertices);

  for_each_cell_vertex(matrix_free,
                       dof_index,
                       [&](auto const & cell, unsigned int const v, unsigned int const index) {
                         for(unsigned int d = 0; d < dim; ++d)
                           values[index][d] = analytical_function.value(cell->vertex(v), d);
                       });

  return values;
}

} // namespace ExaDG

#endif /* EXADG_OPERATORS_EVALUATE_AT_VERTICES_H_ */
