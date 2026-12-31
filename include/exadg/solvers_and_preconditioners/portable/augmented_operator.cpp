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

// deal.II
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>

// ExaDG
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/solvers_and_preconditioners/portable/augmented_operator.h>
#include <exadg/utilities/profiler.h>

// C/C++
#include <algorithm>
#include <limits>
#include <set>
#include <string>
#include <tuple>

namespace ExaDG
{
namespace Portable
{
namespace
{
// row by row
template<typename Number>
void
copy_entries(dealii::FullMatrix<double> const & matrix, Number * const values)
{
  for(unsigned int i = 0; i < matrix.m(); ++i)
    for(unsigned int j = 0; j < matrix.n(); ++j)
      values[i * matrix.n() + j] = matrix(i, j);
}
} // namespace

template<int dim, typename Number>
AugmentedOperator<dim, Number>::AugmentedOperator(
  std::shared_ptr<OperatorBase<Number>> base_operator,
  dealii::DoFHandler<dim> const &       dof_handler,
  double const                          gamma,
  BlocksFunction const &                compute_blocks,
  InverseMassFunction const &           get_inverse_mass,
  GeometryVersionFunction const &       get_geometry_version,
  bool const                            inverse_mass_is_variable)
  : base_operator(base_operator),
    gamma(gamma),
    compute_blocks(compute_blocks),
    get_inverse_mass(get_inverse_mass),
    get_geometry_version(get_geometry_version),
    geometry_version(get_geometry_version()),
    inverse_mass_is_variable(inverse_mass_is_variable),
    mpi_comm(dof_handler.get_mpi_communicator())
{
  AssertThrow(gamma > 0.0, dealii::ExcMessage("The coefficient has to be positive."));

  std::vector<Block> blocks = compute_blocks();
  sort_blocks(blocks);

  for(Block const & block : blocks)
    max_n_rows = std::max<unsigned int>(max_n_rows, block.matrix.m());
  max_n_rows = dealii::Utilities::MPI::max(max_n_rows, mpi_comm);

  dof_partitioner = std::make_shared<GroupPartitioner>(dof_handler);
  if(dof_partitioner->has_ghosts_on_any_rank())
  {
    src_extended.reinit(dof_partitioner->get_partitioner());
    dst_extended.reinit(dof_partitioner->get_partitioner());
  }

  setup_blocks_of_columns(dof_handler, blocks);
  allocate_blocks(dof_handler, blocks);
  copy_blocks_to_device(blocks);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::sort_blocks(std::vector<Block> & blocks)
{
  std::sort(blocks.begin(), blocks.end(), [](Block const & a, Block const & b) {
    return std::make_pair(a.row_cell, a.column_cell->global_active_cell_index()) <
           std::make_pair(b.row_cell, b.column_cell->global_active_cell_index());
  });
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::setup_blocks_of_columns(dealii::DoFHandler<dim> const & dof_handler,
                                                        std::vector<Block> const &      blocks)
{
  auto const & tria = dof_handler.get_triangulation();

  first_block_of_rank.assign(1, 0);
  for(std::uint64_t const n :
      dealii::Utilities::MPI::all_gather(mpi_comm, std::uint64_t(blocks.size())))
    first_block_of_rank.push_back(first_block_of_rank.back() + n);

  unsigned int const  this_rank   = dealii::Utilities::MPI::this_mpi_process(mpi_comm);
  std::uint64_t const first_block = first_block_of_rank[this_rank];

  // The owner of the cell c gets the blocks from the owners of the cells Q.
  typedef std::tuple<CellIndex, CellIndex, std::uint64_t, unsigned int> Entry; // c, BlockIndex
  std::map<unsigned int, std::vector<Entry>>                            to_owners;
  for(unsigned int b = 0; b < blocks.size(); ++b)
  {
    auto const & c = blocks[b].column_cell;
    to_owners[c->subdomain_id()].emplace_back(c->global_active_cell_index(),
                                              blocks[b].row_cell,
                                              first_block + b,
                                              blocks[b].matrix.m());
  }

  auto const add_blocks = [&](std::map<unsigned int, std::vector<Entry>> const & entries) {
    for(auto const & [rank, list] : entries)
      for(auto const & [c, Q, index, n_rows] : list)
        blocks_of_columns[c].push_back({Q, index, n_rows});
  };
  add_blocks(dealii::Utilities::MPI::some_to_some(mpi_comm, to_owners));

  // ghost cells c
  {
    std::map<unsigned int, std::vector<CellIndex>> requests;
    for(auto const & cell : tria.active_cell_iterators())
      if(cell->is_ghost())
        requests[cell->subdomain_id()].push_back(cell->global_active_cell_index());

    std::map<unsigned int, std::vector<Entry>> answers;
    for(auto const & [rank, cells] : dealii::Utilities::MPI::some_to_some(mpi_comm, requests))
      for(CellIndex const c : cells)
        for(BlockIndex const & block : blocks_of_columns.at(c))
          answers[rank].emplace_back(c, block.row_cell, block.index, block.n_rows);
    add_blocks(dealii::Utilities::MPI::some_to_some(mpi_comm, answers));
  }

  for(auto & [c, list] : blocks_of_columns)
    std::sort(list.begin(), list.end(), [](BlockIndex const & a, BlockIndex const & b) {
      return a.row_cell < b.row_cell;
    });

  // numbering on the device
  dealii::IndexSet owned_blocks(first_block_of_rank.back());
  owned_blocks.add_range(first_block, first_block + blocks.size());
  dealii::IndexSet const & owned_cells =
    tria.global_active_cell_index_partitioner().lock()->locally_owned_range();

  dealii::IndexSet ghost_blocks(owned_blocks.size()), ghost_rows(owned_cells.size());
  for(auto const & [c, list] : blocks_of_columns)
    for(auto const & [Q, index, n_rows] : list)
      if(not(owned_cells.is_element(Q)))
      {
        ghost_blocks.add_index(index);
        ghost_rows.add_index(Q);
      }
  block_partitioner = std::make_shared<GroupPartitioner>(mpi_comm, owned_blocks, ghost_blocks);
  row_partitioner   = std::make_shared<GroupPartitioner>(mpi_comm, owned_cells, ghost_rows);
  n_owned_rows      = owned_cells.n_elements();

  // cells Q needed by other ranks
  std::map<unsigned int, std::vector<CellIndex>> requests;
  {
    std::set<std::pair<unsigned int, CellIndex>> rows;
    for(auto const & [c, list] : blocks_of_columns)
      for(auto const & [Q, index, n_rows] : list)
        if(not(owned_cells.is_element(Q)))
        {
          auto const it =
            std::upper_bound(first_block_of_rank.begin(), first_block_of_rank.end(), index);
          rows.insert({static_cast<unsigned int>(it - first_block_of_rank.begin() - 1), Q});
        }
    for(auto const & [rank, Q] : rows)
      requests[rank].push_back(Q);
  }
  rows_to_send = dealii::Utilities::MPI::some_to_some(mpi_comm, requests);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::allocate_blocks(dealii::DoFHandler<dim> const & dof_handler,
                                                std::vector<Block> const &      blocks)
{
  RankGroup const & group = block_partitioner->get_group();

  // blocks, and their columns, of the locally owned cells Q
  std::vector<unsigned int>                    n_blocks, columns;
  std::vector<dealii::types::global_dof_index> dof_indices;
  for(unsigned int b = 0; b < blocks.size(); ++b)
  {
    if(b == 0 or blocks[b - 1].row_cell != blocks[b].row_cell)
      n_blocks.push_back(0);
    ++n_blocks.back();

    dof_indices.resize(blocks[b].matrix.n());
    blocks[b].column_cell->get_dof_indices(dof_indices);
    for(unsigned int i = 1; i < dof_indices.size(); ++i)
      AssertThrow(dof_indices[i] == dof_indices[0] + i,
                  dealii::ExcMessage("Degrees of freedom of a cell are not contiguous."));
    columns.push_back(dof_partitioner->get_index(dof_indices[0]));
  }
  AssertThrow(n_blocks.size() == n_owned_rows, dealii::ExcInternalError());
  gather_values_on_device(group, first_dofs, "first_dofs", columns);

  std::vector<unsigned int> offsets;
  unsigned int              offset = group.get_offset_and_sum(blocks.size()).first;
  for(unsigned int const n : n_blocks)
  {
    offsets.push_back(offset);
    offset += n;
  }
  if(group.is_last_rank())
    offsets.push_back(offset);
  gather_values_on_device(group, block_offsets, "block_offsets", offsets);

  // blocks including the ones of other ranks
  std::uint64_t const first_block =
    first_block_of_rank[dealii::Utilities::MPI::this_mpi_process(mpi_comm)];

  std::vector<MatrixSize> sizes;
  for(unsigned int b = 0; b < blocks.size(); ++b)
    sizes.push_back({block_partitioner->get_index(first_block + b),
                     static_cast<unsigned int>(blocks[b].matrix.m()),
                     static_cast<unsigned int>(blocks[b].matrix.n())});
  {
    std::map<CellIndex, unsigned int> n_dofs_of_cell;
    for(auto const & cell : dof_handler.active_cell_iterators())
      if(not(cell->is_artificial()))
        n_dofs_of_cell[cell->global_active_cell_index()] = cell->get_fe().n_dofs_per_cell();

    dealii::IndexSet const & ghosts = block_partitioner->get_ghosts();
    for(auto const & [c, list] : blocks_of_columns)
      for(auto const & [Q, index, n_rows] : list)
        if(ghosts.is_element(index))
        {
          auto const it =
            std::upper_bound(first_block_of_rank.begin(), first_block_of_rank.end(), index);
          blocks_to_receive[it - first_block_of_rank.begin() - 1].push_back(index);
          sizes.push_back({block_partitioner->get_index(index), n_rows, n_dofs_of_cell.at(c)});
        }
  }
  blocks_to_send = dealii::Utilities::MPI::some_to_some(mpi_comm, blocks_to_receive);

  first_entries_blocks =
    allocate_matrices(group, "blocks", block_partitioner->size(), sizes, blocks_device);

  // sizes of the inverse mass matrices
  std::vector<MatrixSize> sizes_mass;
  for(auto const & [c, list] : blocks_of_columns)
    for(auto const & [Q, index, n_rows] : list)
      sizes_mass.push_back({row_partitioner->get_index(Q), n_rows, n_rows});
  first_entries_mass = allocate_matrices(row_partitioner->get_group(),
                                         "inverse_mass_matrices",
                                         row_partitioner->size(),
                                         sizes_mass,
                                         inverse_mass_matrices);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::copy_blocks_to_device(std::vector<Block> const & blocks)
{
  std::uint64_t const first_block =
    first_block_of_rank[dealii::Utilities::MPI::this_mpi_process(mpi_comm)];

  auto const values = create_shared_view(block_partitioner->get_group(),
                                         blocks_device.values,
                                         "blocks",
                                         first_entries_blocks.back());

  for(unsigned int b = 0; b < blocks.size(); ++b)
    copy_entries(blocks[b].matrix,
                 &values(first_entries_blocks[block_partitioner->get_index(first_block + b)]));

  std::map<unsigned int, std::vector<Number>> send;
  for(auto const & [rank, indices] : blocks_to_send)
    for(std::uint64_t const index : indices)
    {
      dealii::FullMatrix<double> const & matrix  = blocks[index - first_block].matrix;
      std::vector<Number> &              entries = send[rank];
      entries.resize(entries.size() + matrix.n_elements());
      copy_entries(matrix, entries.data() + entries.size() - matrix.n_elements());
    }
  for(auto const & [rank, entries] : dealii::Utilities::MPI::some_to_some(mpi_comm, send))
  {
    Number const * ptr = entries.data();
    for(std::uint64_t const index : blocks_to_receive.at(rank))
    {
      unsigned int const block = block_partitioner->get_index(index);
      std::size_t const  n     = first_entries_blocks[block + 1] - first_entries_blocks[block];
      std::copy_n(ptr, n, &values(first_entries_blocks[block]));
      ptr += n;
    }
  }

  values.copy_to_device(blocks_device.values);
}

template<int dim, typename Number>
std::vector<std::size_t>
AugmentedOperator<dim, Number>::allocate_matrices(RankGroup const &               group,
                                                  std::string const &             name,
                                                  unsigned int const              n_matrices,
                                                  std::vector<MatrixSize> const & sizes,
                                                  DenseMatrices<Number> &         matrices)
{
  // Several ranks of the group may write the same numbers.
  auto const rows    = create_shared_view(group, matrices.n_rows, name + "_rows", n_matrices);
  auto const columns = create_shared_view(group, matrices.n_columns, name + "_columns", n_matrices);
  for(MatrixSize const & size : sizes)
  {
    rows(size.index)    = size.n_rows;
    columns(size.index) = size.n_columns;
  }
  rows.copy_to_device(matrices.n_rows);
  columns.copy_to_device(matrices.n_columns);

  std::vector<std::size_t> first_entries(1, 0);
  for(unsigned int m = 0; m < n_matrices; ++m)
    first_entries.push_back(first_entries.back() + std::size_t(rows(m)) * columns(m));

  if(group.is_owner())
    matrices.reinit(name, matrices.n_rows, matrices.n_columns);

  return first_entries;
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::update_inverse_mass(bool const geometry_has_changed)
{
  if(inverse_mass_is_initialized and not(inverse_mass_is_variable or geometry_has_changed))
    return;
  inverse_mass_is_initialized = true;

  ProfilerScope const scope("Update inverse mass");

  auto const inverse_mass = get_inverse_mass();

  auto const values = create_shared_view(row_partitioner->get_group(),
                                         inverse_mass_matrices.values,
                                         "inverse_mass_matrices",
                                         first_entries_mass.back());

  for(auto const & [Q, matrix] : inverse_mass)
    copy_entries(matrix, &values(first_entries_mass[row_partitioner->get_index(Q)]));

  typedef std::vector<std::pair<CellIndex, std::vector<Number>>> Matrices;
  std::map<unsigned int, Matrices>                               send;
  for(auto const & [rank, rows] : rows_to_send)
    for(CellIndex const Q : rows)
    {
      dealii::FullMatrix<double> const & matrix = inverse_mass.at(Q);

      std::vector<Number> entries(matrix.n_elements());
      copy_entries(matrix, entries.data());
      send[rank].emplace_back(Q, entries);
    }
  for(auto const & [rank, matrices] : dealii::Utilities::MPI::some_to_some(mpi_comm, send))
    for(auto const & [Q, entries] : matrices)
      std::copy(entries.begin(),
                entries.end(),
                &values(first_entries_mass[row_partitioner->get_index(Q)]));

  values.copy_to_device(inverse_mass_matrices.values);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::update()
{
  base_operator->update();

  bool const geometry_has_changed = geometry_version != get_geometry_version();
  if(geometry_has_changed)
  {
    ProfilerScope const scope("Update divergence blocks");

    geometry_version = get_geometry_version();

    std::vector<Block> blocks = compute_blocks();
    sort_blocks(blocks);
    copy_blocks_to_device(blocks);
  }
  update_inverse_mass(geometry_has_changed);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::update_coefficients()
{
  base_operator->update_coefficients();
  update_inverse_mass(false /* geometry_has_changed */);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::vmult(VectorType & dst, VectorType const & src) const
{
  base_operator->vmult(dst, src);
  add_augmentation(dst, src);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::add_augmentation(VectorType & dst, VectorType const & src) const
{
  if(not(dof_partitioner->has_ghosts_on_any_rank()))
  {
    apply_augmentation(dst.get_values(), src.get_values());
    return;
  }

  src_extended.zero_out_ghost_values();
  copy_on_device(src_extended, src);
  Kokkos::fence();
  src_extended.update_ghost_values();

  dst_extended = Number(0.0);
  apply_augmentation(dst_extended.get_values(), src_extended.get_values());
  compress_add(dst_extended);
  add(dst, dst_extended);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::add(VectorType & dst, VectorType const & src)
{
  typedef typename MemorySpace::execution_space ExecutionSpace;

  Number *       dst_ptr = dst.get_values();
  Number const * src_ptr = src.get_values();
  Kokkos::parallel_for(
    "ExaDG::Portable::AugmentedOperator::add",
    Kokkos::RangePolicy<ExecutionSpace>(0, dst.locally_owned_size()),
    KOKKOS_LAMBDA(int const i) { dst_ptr[i] += src_ptr[i]; });
  Kokkos::fence();
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::apply_augmentation(Number * const       dst,
                                                   Number const * const src) const
{
  if(first_dofs.extent(0) == 0)
    return;

  AssertThrow(inverse_mass_is_initialized,
              dealii::ExcMessage("The operator has to be updated before it can be used."));

  typedef typename MemorySpace::execution_space::scratch_memory_space ScratchSpace;
  typedef Kokkos::View<Number *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
    ScratchValues;

  auto policy = create_batched_policy(block_offsets.extent(0) - 1);
  policy.set_scratch_size(0, Kokkos::PerTeam(2 * ScratchValues::shmem_size(max_n_rows)));
  typedef typename decltype(policy)::member_type Member;

  auto const offsets = block_offsets;
  auto const columns = first_dofs;
  auto const blocks  = blocks_device;
  auto const inverse = inverse_mass_matrices;

  Number const factor = gamma;

  // The locally owned cells and their blocks are the first ones on the device.
  Kokkos::parallel_for(
    "ExaDG::Portable::AugmentedOperator::apply_augmentation",
    policy,
    KOKKOS_LAMBDA(Member const & member) {
      unsigned int const  Q     = member.league_rank();
      unsigned int const  begin = offsets(Q), end = offsets(Q + 1);
      unsigned int const  n_p = inverse.n_rows(Q);
      ScratchValues const b(member.team_scratch(0), n_p), p(member.team_scratch(0), n_p);

      // The loops over the entries of all blocks use the same number of columns for all blocks.
      unsigned int n_u = 0;
      for(unsigned int block = begin; block < end; ++block)
        n_u = Kokkos::max(n_u, blocks.n_columns(block));

      Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n_p), [&](unsigned int const i) {
        Number sum = 0.0;
        Kokkos::parallel_reduce(
          Kokkos::ThreadVectorRange(member, (end - begin) * n_u),
          [&](unsigned int const k, Number & value) {
            unsigned int const block = begin + k / n_u;
            unsigned int const j     = k % n_u;
            unsigned int const n     = blocks.n_columns(block);
            if(j < n)
              value += blocks.get(block)[i * n + j] * src[columns(block) + j];
          },
          sum);
        Kokkos::single(Kokkos::PerThread(member), [&]() { b(i) = sum; });
      });
      member.team_barrier();

      multiply_matrix_vector<false>(member, inverse.get(Q), n_p, n_p, factor, b.data(), p.data());
      member.team_barrier();

      Kokkos::parallel_for(Kokkos::TeamVectorRange(member, (end - begin) * n_u),
                           [&](unsigned int const k) {
                             unsigned int const block = begin + k / n_u;
                             unsigned int const j     = k % n_u;
                             unsigned int const n     = blocks.n_columns(block);
                             if(j >= n)
                               return;

                             Number const * const values = blocks.get(block);
                             Number               sum    = 0.0;
                             for(unsigned int i = 0; i < n_p; ++i)
                               sum += values[i * n + j] * p(i);
                             Kokkos::atomic_add(&dst[columns(block) + j], sum);
                           });
    });
  Kokkos::fence();
}

template class AugmentedOperator<2, float>;
template class AugmentedOperator<2, double>;
template class AugmentedOperator<3, float>;
template class AugmentedOperator<3, double>;

} // namespace Portable
} // namespace ExaDG
