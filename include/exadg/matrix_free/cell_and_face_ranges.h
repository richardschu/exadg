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

#ifndef EXADG_MATRIX_FREE_CELL_AND_FACE_RANGES_H_
#define EXADG_MATRIX_FREE_CELL_AND_FACE_RANGES_H_

// C/C++
#include <utility>
#include <vector>

// deal.II
#include <deal.II/matrix_free/matrix_free.h>

namespace ExaDG
{
namespace internal
{
/**
 * Splits [begin, end) into the largest ranges with constant value of the
 * function get_category(). The order of the entries is not changed.
 */
template<typename Function>
std::vector<std::pair<unsigned int, unsigned int>>
split_into_ranges(unsigned int const begin, unsigned int const end, Function const & get_category)
{
  std::vector<std::pair<unsigned int, unsigned int>> ranges;
  for(unsigned int i = begin; i < end; ++i)
  {
    if(ranges.empty() or get_category(i) != get_category(i - 1))
      ranges.emplace_back(i, i + 1);
    else
      ranges.back().second = i + 1;
  }
  return ranges;
}
} // namespace internal

/**
 * Splits all cell batches into ranges with one type of cell each, for which
 * one integrator can be used. This is needed for loops over cell batches that
 * do not use the loop functions of dealii::MatrixFree.
 */
template<int dim, typename Number>
std::vector<std::pair<unsigned int, unsigned int>>
get_cell_ranges(dealii::MatrixFree<dim, Number> const & matrix_free, unsigned int const dof_index)
{
  return internal::split_into_ranges(0, matrix_free.n_cell_batches(), [&](unsigned int const cell) {
    return matrix_free.get_cell_active_fe_index({cell, cell + 1}, dof_index);
  });
}

/**
 * Same as above for the batches of boundary faces. The ranges have one type of
 * cell and one type of face each.
 */
template<int dim, typename Number>
std::vector<std::pair<unsigned int, unsigned int>>
get_boundary_face_ranges(dealii::MatrixFree<dim, Number> const & matrix_free,
                         unsigned int const                      dof_index)
{
  unsigned int const begin = matrix_free.n_inner_face_batches();
  unsigned int const end   = begin + matrix_free.n_boundary_face_batches();

  return internal::split_into_ranges(begin, end, [&](unsigned int const face) {
    return std::make_pair(matrix_free.get_face_active_fe_index({face, face + 1}, true, dof_index),
                          (unsigned int)matrix_free.get_face_info(face).face_type);
  });
}
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_CELL_AND_FACE_RANGES_H_ */
