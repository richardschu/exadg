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

#ifndef EXADG_MATRIX_FREE_N_Q_POINTS_H_
#define EXADG_MATRIX_FREE_N_Q_POINTS_H_

// deal.II
#include <deal.II/matrix_free/matrix_free.h>

namespace ExaDG
{
namespace internal
{
template<typename Descriptors>
unsigned int
get_max_n_q_points(Descriptors const & descriptors)
{
  unsigned int n_q_points = 0;
  for(auto const & descriptor : descriptors)
    if(descriptor.n_q_points != dealii::numbers::invalid_unsigned_int)
      n_q_points = std::max(n_q_points, descriptor.n_q_points);
  return n_q_points;
}
} // namespace internal

/**
 * Largest number of quadrature points per cell for all types of cells. This is
 * the size needed for tables with one entry per quadrature point.
 */
template<int dim, typename Number>
unsigned int
get_max_n_q_points(dealii::MatrixFree<dim, Number> const & matrix_free,
                   unsigned int const                      quad_index)
{
  return internal::get_max_n_q_points(
    matrix_free.get_mapping_info().cell_data[quad_index].descriptor);
}

/**
 * Number of quadrature points for the type of the cells of a batch.
 */
template<int dim, typename Number>
unsigned int
get_n_q_points(dealii::MatrixFree<dim, Number> const & matrix_free,
               unsigned int const                      dof_index,
               unsigned int const                      quad_index,
               unsigned int const                      cell_batch)
{
  return matrix_free
    .get_quadrature(quad_index,
                    matrix_free.get_cell_active_fe_index({cell_batch, cell_batch + 1}, dof_index))
    .size();
}

/**
 * Same as above for faces.
 */
template<int dim, typename Number>
unsigned int
get_max_n_q_points_face(dealii::MatrixFree<dim, Number> const & matrix_free,
                        unsigned int const                      quad_index)
{
  return internal::get_max_n_q_points(
    matrix_free.get_mapping_info().face_data[quad_index].descriptor);
}
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_N_Q_POINTS_H_ */
