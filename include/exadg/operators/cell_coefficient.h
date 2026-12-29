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

#ifndef EXADG_OPERATORS_CELL_COEFFICIENT_H_
#define EXADG_OPERATORS_CELL_COEFFICIENT_H_

// C/C++
#include <vector>

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/tria.h>
#include <deal.II/matrix_free/matrix_free.h>

namespace ExaDG
{
/*
 * Coefficient of an operator that is constant in each cell. It can be evaluated for any
 * triangulation of the domain, e.g., for the levels of a multigrid method.
 */
template<int dim>
class CellCoefficient
{
public:
  virtual ~CellCoefficient() = default;

  /*
   * Compute the coefficients of all cells that are not artificial. `coefficients` has the entries
   * dealii::CellAccessor::active_cell_index() if `level` is dealii::numbers::invalid_unsigned_int,
   * else dealii::CellAccessor::index() for the cells of the multigrid level `level`. This function
   * is called by all processes.
   */
  virtual void
  evaluate(std::vector<double> &              coefficients,
           dealii::Triangulation<dim> const & triangulation,
           dealii::Mapping<dim> const &       mapping,
           unsigned int const                 level) const = 0;
};

/*
 * Compute the coefficients of all cell batches including ghost cells.
 */
template<int dim, typename Number>
void
compute_coefficients_of_cell_batches(
  dealii::AlignedVector<dealii::VectorizedArray<Number>> & coefficients,
  CellCoefficient<dim> const &                             cell_coefficient,
  dealii::MatrixFree<dim, Number> const &                  matrix_free)
{
  unsigned int const level         = matrix_free.get_mg_level();
  auto const &       triangulation = matrix_free.get_dof_handler().get_triangulation();

  std::vector<double> values;
  cell_coefficient.evaluate(values, triangulation, *matrix_free.get_mapping_info().mapping, level);

  unsigned int const n_batches =
    matrix_free.n_cell_batches() + matrix_free.n_ghost_cell_batches();
  coefficients.resize(n_batches);
  for(unsigned int batch = 0; batch < n_batches; ++batch)
  {
    coefficients[batch] = Number(1.0);
    for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v)
    {
      auto const cell = matrix_free.get_cell_iterator(batch, v);
      coefficients[batch][v] =
        values[level == dealii::numbers::invalid_unsigned_int ? cell->active_cell_index() :
                                                                cell->index()];
    }
  }
}

} // namespace ExaDG

#endif /* EXADG_OPERATORS_CELL_COEFFICIENT_H_ */
