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

#ifndef EXADG_MATRIX_FREE_PORTABLE_CELL_DATA_H_
#define EXADG_MATRIX_FREE_PORTABLE_CELL_DATA_H_

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/vectorization.h>

// ExaDG
#include <exadg/matrix_free/portable/matrix_free.h>
#include <exadg/matrix_free/portable/rank_group.h>

// C/C++
#include <algorithm>
#include <array>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Memory on the device that stores `n_entries` consecutive numbers per cell.
 */
template<typename Number>
struct CellData
{
  Number *     data;
  unsigned int n_entries;
};

/**
 * Copies data computed on the CPU for all cells to the device. `fill(batch, data)` has to compute
 * the entries of all `destinations` for a cell batch, one after the other. The pointers are only
 * used by the owner of the device, the other arguments need to be the same for all ranks of the
 * group.
 *
 * The data may be large, so it is copied in parts. All ranks of the group fill the same number of
 * batches at once.
 */
template<int dim, typename Number, typename Fill>
void
copy_cell_data_to_device(std::vector<CellData<Number>> const &   destinations,
                         dealii::MatrixFree<dim, Number> const & matrix_free_host,
                         MatrixFree<dim, Number> const &         matrix_free,
                         Fill const &                            fill)
{
  typedef Kokkos::View<Number **, Kokkos::LayoutLeft, dealii::MemorySpace::Default::kokkos_space>
    View;

  RankGroup const & group = matrix_free.get_group_partitioner()->get_group();

  unsigned int n_entries = 0;
  for(auto const & destination : destinations)
    n_entries += destination.n_entries;

  if(n_entries == 0)
    return;

  unsigned int constexpr n_lanes    = dealii::VectorizedArray<Number>::size();
  unsigned int const n_cell_batches = matrix_free_host.n_cell_batches();
  unsigned int const n_batches_per_part =
    std::max(1024 / static_cast<unsigned int>(group.size()), 32u);
  unsigned int const n_cells_per_part = n_batches_per_part * n_lanes;
  unsigned int const n_parts =
    dealii::Utilities::MPI::max((n_cell_batches + n_batches_per_part - 1) / n_batches_per_part,
                                group.get_communicator());

  // the entries of one destination are contiguous
  std::vector<SharedView<View>> data_host;
  for(auto const & destination : destinations)
    data_host.emplace_back(group,
                           true /* pinned */,
                           destination.n_entries,
                           n_cells_per_part * group.size());

  // first cell and number of cells of the current part for all ranks
  SharedView<Kokkos::View<unsigned int **, Kokkos::LayoutLeft, Kokkos::HostSpace>> const cells(
    group, false /* pinned */, 2, group.size());

  unsigned int const first_cell_host = group.get_rank() * n_cells_per_part;

  dealii::AlignedVector<dealii::VectorizedArray<Number>> data_batch(n_entries);
  for(unsigned int part = 0; part < n_parts; ++part)
  {
    unsigned int const begin = std::min(part * n_batches_per_part, n_cell_batches);
    unsigned int const end   = std::min(begin + n_batches_per_part, n_cell_batches);

    unsigned int const first_cell = matrix_free.get_cell_index(begin, 0);
    cells(0, group.get_rank())    = first_cell;
    cells(1, group.get_rank())    = matrix_free.get_cell_index(end, 0) - first_cell;

    for(unsigned int batch = begin; batch < end; ++batch)
    {
      fill(batch, data_batch);

      unsigned int const n_filled = matrix_free_host.n_active_entries_per_cell_batch(batch);
      unsigned int const cell = first_cell_host + matrix_free.get_cell_index(batch, 0) - first_cell;

      unsigned int offset = 0;
      for(unsigned int d = 0; d < destinations.size(); ++d)
      {
        unsigned int const size = destinations[d].n_entries;
        if(size == 0)
          continue;

        if(n_filled == n_lanes)
        {
          std::array<Number *, n_lanes> pointers;
          for(unsigned int v = 0; v < n_lanes; ++v)
            pointers[v] = &data_host[d](0, cell + v);
          dealii::vectorized_transpose_and_store(false /* add_into */,
                                                 size,
                                                 data_batch.data() + offset,
                                                 pointers);
        }
        else
        {
          for(unsigned int v = 0; v < n_filled; ++v)
          {
            Number * const pointer = &data_host[d](0, cell + v);
            for(unsigned int i = 0; i < size; ++i)
              pointer[i] = data_batch[offset + i][v];
          }
        }

        offset += size;
      }
    }

    cells.synchronize();
    for(auto const & data : data_host)
      data.synchronize();

    if(group.is_owner())
      for(unsigned int d = 0; d < destinations.size(); ++d)
      {
        View const data_device(destinations[d].data,
                               destinations[d].n_entries,
                               matrix_free.n_cells());

        for(unsigned int rank = 0; rank < group.size(); ++rank)
        {
          if(cells(1, rank) == 0 or destinations[d].n_entries == 0)
            continue;

          Kokkos::deep_copy(
            Kokkos::subview(data_device,
                            Kokkos::ALL,
                            Kokkos::make_pair(cells(0, rank), cells(0, rank) + cells(1, rank))),
            Kokkos::subview(data_host[d].get_view(),
                            Kokkos::ALL,
                            Kokkos::make_pair(rank * n_cells_per_part,
                                              rank * n_cells_per_part + cells(1, rank))));
        }
      }

    // wait until the memory can be filled again
    cells.synchronize();
  }
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_CELL_DATA_H_ */
