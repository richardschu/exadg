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

#ifndef EXADG_MATRIX_FREE_PORTABLE_SPARSE_MATRIX_H_
#define EXADG_MATRIX_FREE_PORTABLE_SPARSE_MATRIX_H_

// ExaDG
#include <exadg/matrix_free/portable/local_operator.h>
#include <exadg/matrix_free/portable/rank_group.h>

// C/C++
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Sparse matrix on the device with a few nonempty rows, e.g. for boundary face integrals. Rows and
 * columns are local indices of the vectors including ghost entries, i.e. the ghost values of `src`
 * need to be updated before, and `dst` needs to be compressed after the matrix-vector product.
 */
template<typename Number>
class SparseMatrix : public LocalOperator<Number>
{
public:
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;

  // (row, column) and value
  typedef std::vector<std::pair<std::pair<unsigned int, unsigned int>, Number>> Entries;

  /**
   * The entries of this rank have to be sorted and unique. The matrix is the sum over all ranks of
   * the `group`, with indices that refer to the whole group.
   */
  SparseMatrix(RankGroup const & group, Entries const & entries)
  {
    unsigned int const first_entry = group.get_offset_and_sum(entries.size()).first;

    std::vector<unsigned int> rows_rank, offsets_rank, columns_rank;
    std::vector<Number>       values_rank;
    for(auto const & [index, value] : entries)
    {
      if(rows_rank.empty() or index.first != rows_rank.back())
      {
        rows_rank.push_back(index.first);
        offsets_rank.push_back(first_entry + columns_rank.size());
      }
      columns_rank.push_back(index.second);
      values_rank.push_back(value);
    }
    if(group.is_last_rank())
      offsets_rank.push_back(first_entry + entries.size());

    gather_values_on_device(group, rows, "rows", rows_rank);
    gather_values_on_device(group, offsets, "offsets", offsets_rank);
    gather_values_on_device(group, columns, "columns", columns_rank);
    gather_values_on_device(group, values, "values", values_rank);
  }

  void
  vmult_add(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const final
  {
    Number const * src_ptr = src.get_values();
    Number *       dst_ptr = dst.get_values();

    auto const rows = this->rows, offsets = this->offsets, columns = this->columns;
    auto const values = this->values;
    Kokkos::parallel_for(
      "ExaDG::Portable::SparseMatrix::vmult_add",
      Kokkos::RangePolicy<ExecutionSpace>(0, rows.extent(0)),
      KOKKOS_LAMBDA(int const row) {
        Number sum = 0.0;
        for(unsigned int i = offsets(row); i < offsets(row + 1); ++i)
          sum += values(i) * src_ptr[columns(i)];
        // different ranks may contribute to the same row
        Kokkos::atomic_add(&dst_ptr[rows(row)], sum);
      });
    Kokkos::fence();
  }

  void
  add_diagonal(VectorDevice<Number> & diagonal) const final
  {
    Number * dst_ptr = diagonal.get_values();

    auto const rows = this->rows, offsets = this->offsets, columns = this->columns;
    auto const values = this->values;
    Kokkos::parallel_for(
      "ExaDG::Portable::SparseMatrix::add_diagonal",
      Kokkos::RangePolicy<ExecutionSpace>(0, rows.extent(0)),
      KOKKOS_LAMBDA(int const row) {
        for(unsigned int i = offsets(row); i < offsets(row + 1); ++i)
          if(columns(i) == rows(row))
            Kokkos::atomic_add(&dst_ptr[rows(row)], values(i));
      });
    Kokkos::fence();
  }

private:
  Kokkos::View<unsigned int *, MemorySpace> rows, offsets, columns;
  Kokkos::View<Number *, MemorySpace>       values;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_SPARSE_MATRIX_H_ */
