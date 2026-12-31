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

#ifndef EXADG_MATRIX_FREE_PORTABLE_LOCAL_MATRICES_H_
#define EXADG_MATRIX_FREE_PORTABLE_LOCAL_MATRICES_H_

// deal.II
#include <deal.II/base/memory_space.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/types.h>

// Kokkos
#include <Kokkos_Core.hpp>

// C/C++
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Cells and faces of the integrals of an operator on the device, see
 * OperatorBase::add_local_matrices().
 */
struct LocalMatrixLayout
{
  typedef dealii::types::global_cell_index CellIndex;

  // Number on the device and global active cell index of the cells of this rank. The numbers are
  // smaller than `n_cells`, the number of cells of all ranks of the group.
  std::vector<std::pair<unsigned int, CellIndex>> cells;
  unsigned int                                    n_cells = 0;

  // Same for the faces with the interior and exterior cell. The latter is an invalid index for
  // boundary faces.
  std::vector<std::pair<unsigned int, std::array<CellIndex, 2>>> faces;
  unsigned int                                                   n_faces = 0;

  // index in the finite element for every shape function on the device
  std::vector<unsigned int> dof_numbering;
};

/**
 * Adds the entries of the matrices of cells and faces to all matrices of patches that contain them.
 *
 * A `record` belongs to one cell of a patch: The matrix of the patch starts at
 * `values[first_entry]`, has `size` columns, and shape function i of the cell belongs to the row
 * and column `positions(record * n_dofs_per_cell + i)`, which is an invalid index if the shape
 * function is not part of the patch.
 */
template<typename Number>
struct PatchMatrixReceiver
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  typedef Kokkos::View<unsigned int *, MemorySpace> Indices;

  DEAL_II_HOST_DEVICE void
  cell(unsigned int const cell,
       unsigned int const i,
       unsigned int const j,
       Number const       value) const
  {
    for(unsigned int k = cell_offsets(cell); k < cell_offsets(cell + 1); ++k)
      add(cell_records(k), i, cell_records(k), j, value);
  }

  DEAL_II_HOST_DEVICE void
  face(unsigned int const face,
       unsigned int const side_i,
       unsigned int const i,
       unsigned int const side_j,
       unsigned int const j,
       Number const       value) const
  {
    for(unsigned int k = face_offsets(face); k < face_offsets(face + 1); ++k)
      add(face_records(2 * k + side_i), i, face_records(2 * k + side_j), j, value);
  }

  DEAL_II_HOST_DEVICE void
  add(unsigned int const record_i,
      unsigned int const i,
      unsigned int const record_j,
      unsigned int const j,
      Number const       value) const
  {
    // one of the cells of a face may not be part of the patch
    if(record_i == dealii::numbers::invalid_unsigned_int or
       record_j == dealii::numbers::invalid_unsigned_int)
      return;

    unsigned int const row    = positions(record_i * n_dofs_per_cell + i);
    unsigned int const column = positions(record_j * n_dofs_per_cell + j);
    if(row != dealii::numbers::invalid_unsigned_int and
       column != dealii::numbers::invalid_unsigned_int)
      Kokkos::atomic_add(
        &values[first_entry(record_i) + std::size_t(row) * size(record_i) + column], value);
  }

  Number * values = nullptr;

  unsigned int n_dofs_per_cell = 0;

  Indices first_entry, size, positions;

  // records of every cell, and pairs of records (interior and exterior cell) of every face
  Indices cell_offsets, cell_records;
  Indices face_offsets, face_records;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_LOCAL_MATRICES_H_ */
