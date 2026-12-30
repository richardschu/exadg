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
#include <exadg/solvers_and_preconditioners/portable/batched_linear_algebra.h>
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
template<int dim, typename Number>
AugmentedOperator<dim, Number>::AugmentedOperator(
  std::shared_ptr<OperatorBase<Number>> base_operator,
  dealii::DoFHandler<dim> const &       dof_handler,
  double const                          gamma,
  std::vector<Block>                    blocks,
  InverseMassFunction const &           get_inverse_mass,
  bool const                            inverse_mass_is_variable)
  : base_operator(base_operator),
    gamma(gamma),
    get_inverse_mass(get_inverse_mass),
    inverse_mass_is_variable(inverse_mass_is_variable),
    mpi_comm(dof_handler.get_mpi_communicator())
{
  AssertThrow(gamma > 0.0, dealii::ExcMessage("The coefficient has to be positive."));

  for(Block const & block : blocks)
  {
    n_rows    = std::max<unsigned int>(n_rows, block.matrix.m());
    n_columns = std::max<unsigned int>(n_columns, block.matrix.n());
  }
  n_rows    = dealii::Utilities::MPI::max(n_rows, mpi_comm);
  n_columns = dealii::Utilities::MPI::max(n_columns, mpi_comm);
  for(Block const & block : blocks)
    AssertThrow(block.matrix.m() == n_rows and block.matrix.n() == n_columns,
                dealii::ExcMessage("The augmented operator is only implemented on the device for "
                                   "meshes with one type of cells."));

  std::sort(blocks.begin(), blocks.end(), [](Block const & a, Block const & b) {
    return std::make_pair(a.row_cell, a.column_cell->global_active_cell_index()) <
           std::make_pair(b.row_cell, b.column_cell->global_active_cell_index());
  });

  dof_partitioner = std::make_shared<GroupPartitioner>(dof_handler);
  if(dof_partitioner->has_ghosts_on_any_rank())
  {
    src_extended.reinit(dof_partitioner->get_partitioner());
    dst_extended.reinit(dof_partitioner->get_partitioner());
  }

  setup_blocks_of_columns(dof_handler, blocks);
  copy_blocks_to_device(blocks);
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
  typedef std::tuple<CellIndex, CellIndex, std::uint64_t> Entry; // c, Q, index
  std::map<unsigned int, std::vector<Entry>>              to_owners;
  for(unsigned int b = 0; b < blocks.size(); ++b)
  {
    auto const & c = blocks[b].column_cell;
    to_owners[c->subdomain_id()].emplace_back(c->global_active_cell_index(),
                                              blocks[b].row_cell,
                                              first_block + b);
  }

  auto const add_blocks = [&](std::map<unsigned int, std::vector<Entry>> const & entries) {
    for(auto const & [rank, list] : entries)
      for(auto const & [c, Q, index] : list)
        blocks_of_columns[c].push_back({Q, index});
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
          answers[rank].emplace_back(c, block.row_cell, block.index);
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
    for(auto const & [Q, index] : list)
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
      for(auto const & [Q, index] : list)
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
AugmentedOperator<dim, Number>::copy_blocks_to_device(std::vector<Block> const & blocks)
{
  RankGroup const & group = block_partitioner->get_group();

  // blocks, and their columns, of the locally owned cells Q
  std::vector<unsigned int>                    n_blocks, columns;
  std::vector<dealii::types::global_dof_index> dof_indices(n_columns);
  for(unsigned int b = 0; b < blocks.size(); ++b)
  {
    if(b == 0 or blocks[b - 1].row_cell != blocks[b].row_cell)
      n_blocks.push_back(0);
    ++n_blocks.back();

    blocks[b].column_cell->get_dof_indices(dof_indices);
    for(unsigned int i = 1; i < n_columns; ++i)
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

  // values of the blocks including the ones of other ranks
  std::size_t const n_entries = std::size_t(n_rows) * n_columns;
  auto const        values =
    create_shared_view(group, block_values, "block_values", block_partitioner->size() * n_entries);

  std::uint64_t const first_block =
    first_block_of_rank[dealii::Utilities::MPI::this_mpi_process(mpi_comm)];

  for(unsigned int b = 0; b < blocks.size(); ++b)
  {
    std::size_t const first = block_partitioner->get_index(first_block + b) * n_entries;
    for(unsigned int i = 0; i < n_rows; ++i)
      for(unsigned int j = 0; j < n_columns; ++j)
        values(first + i * n_columns + j) = blocks[b].matrix(i, j);
  }

  {
    dealii::IndexSet const &                           ghosts = block_partitioner->get_ghosts();
    std::map<unsigned int, std::vector<std::uint64_t>> requests;
    for(auto const & [c, list] : blocks_of_columns)
      for(auto const & [Q, index] : list)
        if(ghosts.is_element(index))
        {
          auto const it =
            std::upper_bound(first_block_of_rank.begin(), first_block_of_rank.end(), index);
          requests[it - first_block_of_rank.begin() - 1].push_back(index);
        }

    std::map<unsigned int, std::vector<Number>> answers;
    for(auto const & [rank, indices] : dealii::Utilities::MPI::some_to_some(mpi_comm, requests))
      for(std::uint64_t const index : indices)
      {
        dealii::FullMatrix<double> const & matrix = blocks[index - first_block].matrix;
        for(unsigned int i = 0; i < n_rows; ++i)
          for(unsigned int j = 0; j < n_columns; ++j)
            answers[rank].push_back(matrix(i, j));
      }

    for(auto const & [rank, entries] : dealii::Utilities::MPI::some_to_some(mpi_comm, answers))
      for(unsigned int b = 0; b < requests[rank].size(); ++b)
        std::copy_n(entries.begin() + b * n_entries,
                    n_entries,
                    &values(block_partitioner->get_index(requests[rank][b]) * n_entries));
  }
  values.copy_to_device(block_values);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::update_inverse_mass()
{
  if(inverse_mass_is_initialized and not(inverse_mass_is_variable))
    return;
  inverse_mass_is_initialized = true;

  ProfilerScope const scope("Update inverse mass");

  auto const        inverse_mass = get_inverse_mass();
  std::size_t const n_entries    = std::size_t(n_rows) * n_rows;

  auto const values = create_shared_view(row_partitioner->get_group(),
                                         inverse_mass_values,
                                         "inverse_mass_values",
                                         row_partitioner->size() * n_entries);

  for(auto const & [Q, matrix] : inverse_mass)
  {
    std::size_t const first = row_partitioner->get_index(Q) * n_entries;
    for(unsigned int i = 0; i < n_rows; ++i)
      for(unsigned int j = 0; j < n_rows; ++j)
        values(first + i * n_rows + j) = matrix(i, j);
  }

  typedef std::vector<std::pair<CellIndex, std::vector<Number>>> Matrices;
  std::map<unsigned int, Matrices>                               send;
  for(auto const & [rank, rows] : rows_to_send)
    for(CellIndex const Q : rows)
    {
      dealii::FullMatrix<double> const & matrix = inverse_mass.at(Q);

      std::vector<Number> entries;
      for(unsigned int i = 0; i < n_rows; ++i)
        for(unsigned int j = 0; j < n_rows; ++j)
          entries.push_back(matrix(i, j));
      send[rank].emplace_back(Q, entries);
    }
  for(auto const & [rank, matrices] : dealii::Utilities::MPI::some_to_some(mpi_comm, send))
    for(auto const & [Q, entries] : matrices)
      std::copy(entries.begin(), entries.end(), &values(row_partitioner->get_index(Q) * n_entries));

  values.copy_to_device(inverse_mass_values);
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::update()
{
  base_operator->update();
  update_inverse_mass();
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::update_coefficients()
{
  base_operator->update_coefficients();
  update_inverse_mass();
}

template<int dim, typename Number>
void
AugmentedOperator<dim, Number>::vmult(VectorType & dst, VectorType const & src) const
{
  base_operator->vmult(dst, src);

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
  policy.set_scratch_size(0, Kokkos::PerTeam(2 * ScratchValues::shmem_size(n_rows)));
  typedef typename decltype(policy)::member_type Member;

  auto const offsets = block_offsets;
  auto const columns = first_dofs;
  auto const blocks  = block_values;
  auto const inverse = inverse_mass_values;

  unsigned int const n_p    = n_rows;
  unsigned int const n_u    = n_columns;
  Number const       factor = gamma;

  // The locally owned cells and their blocks are the first ones on the device.
  Kokkos::parallel_for(
    "ExaDG::Portable::AugmentedOperator::apply_augmentation",
    policy,
    KOKKOS_LAMBDA(Member const & member) {
      unsigned int const  Q     = member.league_rank();
      unsigned int const  begin = offsets(Q), end = offsets(Q + 1);
      ScratchValues const b(member.team_scratch(0), n_p), p(member.team_scratch(0), n_p);

      Kokkos::parallel_for(Kokkos::TeamThreadRange(member, n_p), [&](unsigned int const i) {
        Number sum = 0.0;
        Kokkos::parallel_reduce(
          Kokkos::ThreadVectorRange(member, (end - begin) * n_u),
          [&](unsigned int const k, Number & value) {
            unsigned int const block = begin + k / n_u;
            unsigned int const j     = k % n_u;
            value += blocks((std::size_t(block) * n_p + i) * n_u + j) * src[columns(block) + j];
          },
          sum);
        Kokkos::single(Kokkos::PerThread(member), [&]() { b(i) = sum; });
      });
      member.team_barrier();

      multiply_matrix_vector<false>(
        member, inverse.data() + std::size_t(Q) * n_p * n_p, n_p, n_p, factor, b.data(), p.data());
      member.team_barrier();

      Kokkos::parallel_for(Kokkos::TeamVectorRange(member, (end - begin) * n_u),
                           [&](unsigned int const k) {
                             unsigned int const block = begin + k / n_u;
                             unsigned int const j     = k % n_u;

                             Number sum = 0.0;
                             for(unsigned int i = 0; i < n_p; ++i)
                               sum += blocks((std::size_t(block) * n_p + i) * n_u + j) * p(i);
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
