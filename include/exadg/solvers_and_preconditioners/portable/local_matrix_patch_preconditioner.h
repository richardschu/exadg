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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_LOCAL_MATRIX_PATCH_PRECONDITIONER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_LOCAL_MATRIX_PATCH_PRECONDITIONER_H_

// ExaDG
#include <exadg/matrix_free/portable/local_matrices.h>
#include <exadg/solvers_and_preconditioners/portable/patch_preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_solvers.h>

// C/C++
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Vertex patches with VertexPatchSolver::Direct for H(div) elements, whose cells share degrees of
 * freedom, see create_patch_preconditioner(). The inverse of the matrix of every patch is stored.
 *
 * The matrices are the sums of the matrices of cells and faces, see
 * OperatorBase::add_local_matrices(). The cells and faces belong to the ranks that also compute
 * their integrals for the matrix-free operator. If the patch belongs to another group of ranks, the
 * entries are added by the exchange of ghost entries of a vector with the entries of all matrices.
 */
template<int dim, typename Number, typename NumberPatch>
class LocalMatrixPatchPreconditioner : public PatchCombination<Number>
{
public:
  typedef PatchCombination<Number>  Base;
  typedef typename Base::VectorType VectorType;

  typedef dealii::MemorySpace::Default::kokkos_space::execution_space ExecutionSpace;

  LocalMatrixPatchPreconditioner(std::shared_ptr<OperatorBase<Number>>   underlying_operator,
                                 dealii::MatrixFree<dim, Number> const & matrix_free,
                                 unsigned int const                      dof_index,
                                 VertexPatchData const &                 data)
    : Base(underlying_operator, data.combination)
  {
    Schwarz::PatchLayout<dim, Number> layout;
    layout.reinit(matrix_free, dof_index, Schwarz::PatchType::Vertex, false /* setup_copies */);
    AssertThrow(not(layout.on_level),
                dealii::ExcMessage("Not implemented for the levels of a triangulation."));

    Schwarz::PatchDoFs<dim, Number> patch_dofs;
    patch_dofs.reinit(layout);

    dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);

    this->initialize_partitioner(
      std::make_shared<GroupPartitioner>(dof_handler.get_mpi_communicator(),
                                         dof_handler.locally_owned_dofs(),
                                         patch_dofs.partitioner->ghost_indices()));

    std::vector<unsigned int> colors(patch_dofs.global_indices.size(), 0);
    if(data.combination == VertexPatchCombination::Additive)
    {
      // same constant weight as in SchwarzPreconditioner::setup_weights()
      VectorHost<Number> multiplicity(patch_dofs.partitioner);
      for(auto const & indices : patch_dofs.local_indices)
        for(unsigned int const i : indices)
          multiplicity.local_element(i) += 1.0;
      multiplicity.compress(dealii::VectorOperation::add);
      this->scaling_factor = Number(1.0) / multiplicity.linfty_norm();
    }
    else
    {
      Schwarz::PatchColoring<dim> coloring;
      coloring.reinit(layout, 1 /* conflict_hops */);
      coloring.compute_colors();
      colors = coloring.get_colors();
      this->initialize_colors(coloring.get_n_colors());
    }

    initialize_patches(patch_dofs, colors);
    initialize_receiver(layout, patch_dofs);
  }

  void
  update() final
  {
    ProfilerScope const scope("Update patches (GPU)");

    {
      ProfilerScope const scope_matrices("Compute matrices");

      bool const use_vector =
        not(std::is_same_v<Number, NumberPatch>) or entry_partitioner->has_ghosts_on_any_rank();

      VectorType entries;
      if(use_vector)
      {
        entries.reinit(entry_partitioner->get_partitioner());
        receiver.values = entries.get_values();
      }
      else if constexpr(std::is_same_v<Number, NumberPatch>)
      {
        Kokkos::deep_copy(matrices.values, Number(0.0));
        receiver.values = matrices.values.data();
      }

      this->underlying_operator->add_local_matrices(receiver);
      receiver.values = nullptr;

      if(use_vector)
      {
        compress_add(entries);
        copy_entries_to_matrices(entries.get_values());
      }
    }

    ProfilerScope const scope_invert("Invert matrices");
    invert_matrices(matrices);
  }

  // public since lambda functions executed on the device can not be part of private functions

  void
  copy_entries_to_matrices(Number const * const entries) const
  {
    auto const values = matrices.values;
    Kokkos::parallel_for(
      "ExaDG::Portable::LocalMatrixPatchPreconditioner::copy_entries",
      Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>(0, values.extent(0)),
      KOKKOS_LAMBDA(std::size_t const i) { values(i) = NumberPatch(entries[i]); });
    Kokkos::fence();
  }

  void
  apply_inverse_matrices(Number * const       dst,
                         Number const * const src,
                         Indices const &      selected) const
  {
    if(selected.extent(0) == 0 or max_size == 0)
      return;

    typedef typename ExecutionSpace::scratch_memory_space ScratchSpace;
    typedef Kokkos::View<NumberPatch *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ScratchValues;

    auto      policy        = create_batched_policy(selected.extent(0));
    int const n_bytes       = 2 * ScratchValues::shmem_size(max_size);
    int const scratch_level = n_bytes <= policy.scratch_size_max(0) ? 0 : 1;
    policy.set_scratch_size(scratch_level, Kokkos::PerTeam(n_bytes));

    typedef typename decltype(policy)::member_type Member;

    auto const inverse = matrices;
    auto const offsets = dof_offsets;
    auto const indices = dofs;
    Kokkos::parallel_for(
      "ExaDG::Portable::LocalMatrixPatchPreconditioner::apply",
      policy,
      KOKKOS_LAMBDA(Member const & member) {
        unsigned int const         patch      = selected(member.league_rank());
        unsigned int const         n          = inverse.n_rows(patch);
        unsigned int const * const patch_dofs = indices.data() + offsets(patch);

        ScratchValues const b(member.team_scratch(scratch_level), n);
        ScratchValues const x(member.team_scratch(scratch_level), n);

        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n),
                             [&](unsigned int const i) { b(i) = NumberPatch(src[patch_dofs[i]]); });
        member.team_barrier();

        multiply_matrix_vector<false>(
          member, inverse.get(patch), n, n, NumberPatch(1.0), b.data(), x.data());
        member.team_barrier();

        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n), [&](unsigned int const i) {
          Kokkos::atomic_add(&dst[patch_dofs[i]], Number(x(i)));
        });
      });
    Kokkos::fence();
  }

private:
  typedef std::vector<unsigned int>    List;
  typedef LocalMatrixLayout::CellIndex CellIndex;

  /**
   * Cell of a patch, see PatchMatrixReceiver. Stored as a list of integers to send it to other
   * ranks: first entry of the matrix in the numbering of all ranks, size of the matrix, cell, and
   * the positions of the degrees of freedom.
   */
  typedef std::vector<std::uint64_t> Record;

  void
  solve_patches(VectorType & dst, VectorType const & src, unsigned int const color) const final
  {
    Number const * const src_ptr = this->get_extended(src);
    Number * const       dst_ptr = this->begin_solution(dst).get_values();
    apply_inverse_matrices(dst_ptr, src_ptr, patches_of_color[color]);
    this->finish_solution(dst);
  }

  void
  initialize_patches(Schwarz::PatchDoFs<dim, Number> const & patch_dofs, List const & colors)
  {
    RankGroup const & group = this->partitioner->get_group();

    List              sizes, indices;
    std::vector<List> patches(this->n_patch_colors);

    unsigned int const first_patch =
      group.get_offset_and_sum(patch_dofs.global_indices.size()).first;
    for(unsigned int p = 0; p < patch_dofs.global_indices.size(); ++p)
    {
      sizes.push_back(patch_dofs.global_indices[p].size());
      for(auto const i : patch_dofs.global_indices[p])
        indices.push_back(this->partitioner->get_index(i));
      patches[colors[p]].push_back(first_patch + p);
      max_size = std::max(max_size, sizes.back());
    }
    max_size = dealii::Utilities::MPI::max(max_size, group.get_communicator());

    dof_offsets = gather_offsets(group, sizes);
    dofs        = gather(group, "dofs", indices);
    for(List const & list : patches)
      patches_of_color.push_back(gather(group, "patches_of_color", list));

    Indices const sizes_device = gather(group, "sizes", sizes);
    matrices.reinit("patch_matrices", sizes_device, sizes_device);
  }

  void
  initialize_receiver(Schwarz::PatchLayout<dim, Number> const & layout,
                      Schwarz::PatchDoFs<dim, Number> const &   patch_dofs)
  {
    RankGroup const & group = this->partitioner->get_group();

    dealii::DoFHandler<dim> const & dof_handler =
      layout.get_matrix_free().get_dof_handler(layout.get_dof_index());
    MPI_Comm const comm = dof_handler.get_mpi_communicator();

    // numbering of the entries of all matrices
    std::uint64_t n_entries = 0;
    for(auto const & indices : patch_dofs.global_indices)
      n_entries += std::uint64_t(indices.size()) * indices.size();
    auto const [first_entry, n_entries_total] =
      dealii::Utilities::MPI::partial_and_total_sum(n_entries, comm);
    AssertThrow(n_entries_total < dealii::numbers::invalid_dof_index,
                dealii::ExcMessage("The matrices of the patches have too many entries. Compile "
                                   "deal.II with 64-bit indices."));

    std::vector<Record> const records = create_records(layout, patch_dofs, first_entry);

    dealii::IndexSet owned(n_entries_total), relevant(n_entries_total);
    owned.add_range(first_entry, first_entry + n_entries);
    for(Record const & record : records)
      relevant.add_range(record[0], record[0] + record[1] * record[1]);
    owned.compress();
    relevant.compress();
    entry_partitioner = std::make_shared<GroupPartitioner>(comm, owned, relevant);

    LocalMatrixLayout const local_layout = this->underlying_operator->get_local_matrix_layout();

    unsigned int const n_dofs_per_cell = dof_handler.get_fe().n_dofs_per_cell();
    AssertDimension(local_layout.dof_numbering.size(), n_dofs_per_cell);

    // records of every cell
    unsigned int const first_record = group.get_offset_and_sum(records.size()).first;

    List                                                                     first_entries;
    List                                                                     sizes, positions;
    std::map<CellIndex, std::vector<std::pair<std::uint64_t, unsigned int>>> records_of_cell;
    for(unsigned int r = 0; r < records.size(); ++r)
    {
      Record const & record = records[r];
      records_of_cell[record[2]].emplace_back(record[0], first_record + r);

      first_entries.push_back(entry_partitioner->get_index(record[0]));
      sizes.push_back(record[1]);
      for(unsigned int const i : local_layout.dof_numbering)
        positions.push_back(record[3 + i]);
    }
    receiver.n_dofs_per_cell = n_dofs_per_cell;
    receiver.first_entry     = gather(group, "first_entry", first_entries);
    receiver.size            = gather(group, "size", sizes);
    receiver.positions       = gather(group, "positions", positions);

    std::vector<std::pair<unsigned int, List>> lists;
    for(auto const & [index, cell] : local_layout.cells)
    {
      lists.emplace_back(index, List());
      for(auto const & [patch, record] : records_of_cell[cell])
        lists.back().second.push_back(record);
    }
    gather_lists(lists, local_layout.n_cells, 1, receiver.cell_offsets, receiver.cell_records);

    lists.clear();
    for(auto const & [index, cells] : local_layout.faces)
    {
      // records of both cells for all patches that contain at least one of them
      std::map<std::uint64_t, std::array<unsigned int, 2>> patches;
      for(unsigned int side = 0; side < 2; ++side)
      {
        auto const it = records_of_cell.find(cells[side]);
        if(it != records_of_cell.end())
          for(auto const & [patch, record] : it->second)
            patches
              .insert(
                {patch,
                 {{dealii::numbers::invalid_unsigned_int, dealii::numbers::invalid_unsigned_int}}})
              .first->second[side] = record;
      }

      lists.emplace_back(index, List());
      for(auto const & [patch, pair] : patches)
        lists.back().second.insert(lists.back().second.end(), pair.begin(), pair.end());
    }
    gather_lists(lists, local_layout.n_faces, 2, receiver.face_offsets, receiver.face_records);
  }

  /**
   * Returns the records of all patches (also of other ranks) for the locally owned cells and their
   * neighbors, i.e. for all cells and faces whose integrals might be computed by this rank.
   */
  std::vector<Record>
  create_records(Schwarz::PatchLayout<dim, Number> const & layout,
                 Schwarz::PatchDoFs<dim, Number> const &   patch_dofs,
                 std::uint64_t                             first_entry) const
  {
    dealii::DoFHandler<dim> const & dof_handler =
      layout.get_matrix_free().get_dof_handler(layout.get_dof_index());
    auto const & constraints =
      layout.get_matrix_free().get_affine_constraints(layout.get_dof_index());
    MPI_Comm const comm = dof_handler.get_mpi_communicator();

    std::vector<Record>                         records;
    std::map<unsigned int, std::vector<Record>> send;

    // cells of the patches of this rank, sent to the owner of the cell
    auto const patch_cells = layout.compute_hdiv_augmented_patch_cells();
    AssertDimension(patch_cells.size(), patch_dofs.global_indices.size());

    std::vector<dealii::types::global_dof_index> dof_indices(
      dof_handler.get_fe().n_dofs_per_cell());
    for(unsigned int p = 0; p < patch_cells.size(); ++p)
    {
      auto const & indices = patch_dofs.global_indices[p];

      auto const get_position = [&](dealii::types::global_dof_index const index) {
        auto const it = std::lower_bound(indices.begin(), indices.end(), index);
        return it != indices.end() and *it == index ?
                 static_cast<unsigned int>(it - indices.begin()) :
                 dealii::numbers::invalid_unsigned_int;
      };

      std::set<std::pair<int, int>> visited;
      for(auto const & patch_cell : patch_cells[p])
      {
        if(not(visited.insert({patch_cell.tria_level, patch_cell.tria_index}).second))
          continue;

        typename dealii::DoFHandler<dim>::active_cell_iterator const cell(
          &dof_handler.get_triangulation(),
          patch_cell.tria_level,
          patch_cell.tria_index,
          &dof_handler);

        Record record   = {first_entry, indices.size(), cell->global_active_cell_index()};
        bool   is_empty = true;
        cell->get_dof_indices(dof_indices);
        for(auto const index : dof_indices)
        {
          record.push_back(get_position(index));
          is_empty = is_empty and record.back() == dealii::numbers::invalid_unsigned_int;

          if(auto const * entries = constraints.get_constraint_entries(index))
            for(auto const & entry : *entries)
              AssertThrow(get_position(entry.first) == dealii::numbers::invalid_unsigned_int,
                          dealii::ExcMessage("Vertex patches for H(div) elements on the device are "
                                             "not implemented for meshes with hanging nodes and "
                                             "periodic boundaries."));
        }

        if(is_empty)
          continue;
        if(cell->is_locally_owned())
          records.push_back(record);
        else
          send[cell->subdomain_id()].push_back(record);
      }

      first_entry += std::uint64_t(indices.size()) * indices.size();
    }
    for(auto const & [rank, received] : dealii::Utilities::MPI::some_to_some(comm, send))
      records.insert(records.end(), received.begin(), received.end());

    // records of the locally owned cells, sent to the owners of the neighbors
    std::map<CellIndex, std::set<unsigned int>> ranks_of_cell;
    for(auto const & cell : dof_handler.active_cell_iterators())
      if(cell->is_locally_owned())
        for_each_neighbor(cell, [&](auto const & neighbor) {
          if(neighbor->is_ghost())
            ranks_of_cell[cell->global_active_cell_index()].insert(neighbor->subdomain_id());
        });

    send.clear();
    for(Record const & record : records)
    {
      auto const it = ranks_of_cell.find(record[2]);
      if(it != ranks_of_cell.end())
        for(unsigned int const rank : it->second)
          send[rank].push_back(record);
    }
    for(auto const & [rank, received] : dealii::Utilities::MPI::some_to_some(comm, send))
      records.insert(records.end(), received.begin(), received.end());

    return records;
  }

  /**
   * Copies lists of different lengths to the device. The first entry of `lists` is the number of
   * the list, where the ranks of the group have different ones of the `n_lists` lists. `offsets`
   * refers to blocks of `block_size` values.
   */
  void
  gather_lists(std::vector<std::pair<unsigned int, List>> const & lists,
               unsigned int const                                 n_lists,
               unsigned int const                                 block_size,
               Indices &                                          offsets,
               Indices &                                          values) const
  {
    RankGroup const & group = this->partitioner->get_group();

    List offsets_host(n_lists + 1, 0);
    {
      Indices    lengths;
      auto const lengths_view = create_shared_view(group, lengths, "lengths", n_lists);
      for(auto const & [index, list] : lists)
        lengths_view(index) = list.size() / block_size;
      lengths_view.synchronize();
      for(unsigned int i = 0; i < n_lists; ++i)
        offsets_host[i + 1] = offsets_host[i] + lengths_view(i);
      lengths_view.synchronize();
    }
    copy_values_to_device(group, offsets, "offsets", offsets_host, offsets_host.size());

    auto const values_view =
      create_shared_view(group, values, "values", std::size_t(offsets_host.back()) * block_size);
    for(auto const & [index, list] : lists)
      for(unsigned int i = 0; i < list.size(); ++i)
        values_view(std::size_t(offsets_host[index]) * block_size + i) = list[i];
    values_view.copy_to_device(values);
  }

  unsigned int max_size = 0;

  // degrees of freedom of every patch
  Indices dof_offsets, dofs;

  std::vector<Indices> patches_of_color;

  // inverse of the matrix of every patch
  DenseMatrices<NumberPatch> matrices;

  // numbering of the entries of all matrices
  std::shared_ptr<GroupPartitioner> entry_partitioner;

  PatchMatrixReceiver<Number> receiver;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_LOCAL_MATRIX_PATCH_PRECONDITIONER_H_ */
