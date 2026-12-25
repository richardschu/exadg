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
   * The entries have to be sorted and unique.
   */
  SparseMatrix(Entries const & entries)
  {
    unsigned int n_rows   = 0;
    unsigned int last_row = dealii::numbers::invalid_unsigned_int;
    for(auto const & [index, value] : entries)
    {
      if(index.first != last_row)
        ++n_rows;
      last_row = index.first;
    }

    rows    = Kokkos::View<unsigned int *, MemorySpace>("rows", n_rows);
    offsets = Kokkos::View<unsigned int *, MemorySpace>("offsets", n_rows + 1);
    columns = Kokkos::View<unsigned int *, MemorySpace>("columns", entries.size());
    values  = Kokkos::View<Number *, MemorySpace>("values", entries.size());

    auto const rows_host    = Kokkos::create_mirror_view(rows);
    auto const offsets_host = Kokkos::create_mirror_view(offsets);
    auto const columns_host = Kokkos::create_mirror_view(columns);
    auto const values_host  = Kokkos::create_mirror_view(values);

    unsigned int row = 0, i = 0;
    for(auto const & [index, value] : entries)
    {
      if(i == 0 or index.first != rows_host(row - 1))
      {
        rows_host(row)    = index.first;
        offsets_host(row) = i;
        ++row;
      }
      columns_host(i) = index.second;
      values_host(i)  = value;
      ++i;
    }
    offsets_host(n_rows) = i;

    Kokkos::deep_copy(rows, rows_host);
    Kokkos::deep_copy(offsets, offsets_host);
    Kokkos::deep_copy(columns, columns_host);
    Kokkos::deep_copy(values, values_host);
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
        dst_ptr[rows(row)] += sum;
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
            dst_ptr[rows(row)] += values(i);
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
