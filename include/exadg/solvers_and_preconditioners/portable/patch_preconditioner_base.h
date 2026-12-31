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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_PATCH_PRECONDITIONER_BASE_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_PATCH_PRECONDITIONER_BASE_H_

// deal.II
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/grid/tria.h>

// ExaDG
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/solvers_and_preconditioners/portable/batched_linear_algebra.h>
#include <exadg/solvers_and_preconditioners/portable/patch_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_coloring.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>
#include <exadg/utilities/profiler.h>

// C/C++
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
typedef Kokkos::View<unsigned int *, dealii::MemorySpace::Default::kokkos_space> Indices;

/**
 * Calls `function(neighbor)` for all cells that share a face with the locally owned or ghost
 * `cell`, except artificial cells.
 */
template<typename CellIterator, typename Function>
void
for_each_neighbor(CellIterator const & cell, Function const & function)
{
  auto const call = [&](auto const & neighbor) {
    if(neighbor->is_active() and not(neighbor->is_artificial()))
      function(neighbor);
  };

  for(unsigned int const f : cell->face_indices())
  {
    bool const is_periodic = cell->has_periodic_neighbor(f);
    if(cell->at_boundary(f) and not(is_periodic))
      continue;

    auto const neighbor = cell->neighbor_or_periodic_neighbor(f);
    if(neighbor->has_children())
    {
      unsigned int const n_children =
        is_periodic ?
          cell->periodic_neighbor(f)->face(cell->periodic_neighbor_face_no(f))->n_children() :
          cell->face(f)->n_children();
      for(unsigned int subface = 0; subface < n_children; ++subface)
        call(is_periodic ? cell->periodic_neighbor_child_on_subface(f, subface) :
                           cell->neighbor_child_on_subface(f, subface));
    }
    else
      call(neighbor);
  }
}

/**
 * Computes a color for all locally owned and ghost cells. Two cells with a common face have
 * different colors, and also two cells that are adjacent to the same cell if `two_hops` is true.
 * Hence, an operator with face integrals that is applied to a vector that is non-zero in all cells
 * of one color gives the columns of the diagonal blocks of these cells, and also the ones of the
 * blocks that couple them to their neighbors if `two_hops` is true.
 */
template<int dim>
class CellColoring
{
public:
  CellColoring(dealii::Triangulation<dim> const & tria, bool const two_hops)
  {
    typedef dealii::types::global_cell_index CellIndex;

    MPI_Comm const           comm = tria.get_mpi_communicator();
    dealii::IndexSet const & owned =
      tria.global_active_cell_index_partitioner().lock()->locally_owned_range();

    std::map<CellIndex, std::set<CellIndex>>                             conflicts;
    std::map<unsigned int, std::vector<std::pair<CellIndex, CellIndex>>> send;

    dealii::IndexSet ghosts(owned.size());

    std::vector<std::pair<CellIndex, unsigned int>> cells;
    for(auto const & cell : tria.active_cell_iterators())
    {
      if(cell->is_ghost())
        ghosts.add_index(cell->global_active_cell_index());
      if(not(cell->is_locally_owned()))
        continue;

      auto const add = [&](auto const & c) {
        cells.emplace_back(c->global_active_cell_index(), c->is_ghost() ? c->subdomain_id() : 0);
      };
      cells.clear();
      add(cell);
      for_each_neighbor(cell, add);

      CellIndex const index = cell->global_active_cell_index();
      for(auto const & [a, rank_a] : cells)
        for(auto const & [b, rank_b] : cells)
          if(a != b and (two_hops or a == index or b == index))
          {
            if(owned.is_element(a))
              conflicts[a].insert(b);
            else
              send[rank_a].emplace_back(a, b);
          }
    }
    for(auto const & [rank, pairs] : dealii::Utilities::MPI::some_to_some(comm, send))
      for(auto const & [a, b] : pairs)
        conflicts[a].insert(b);

    for(auto const & [a, conflicts_a] : conflicts)
      for(CellIndex const b : conflicts_a)
        ghosts.add_index(b);
    ghosts.subtract_set(owned);

    // color -1: no color yet
    color.reinit(owned, ghosts, comm);
    color = -1.0;
    color.update_ghost_values();

    // In every round, the cells with the largest priority of all adjacent cells without a color
    // get the smallest possible color.
    auto const has_priority = [&](CellIndex const a, CellIndex const b) {
      std::uint64_t const hash_a = hash(a), hash_b = hash(b);
      return hash_a > hash_b or (hash_a == hash_b and a > b);
    };

    std::vector<CellIndex> uncolored;
    for(auto const cell : owned)
      uncolored.push_back(cell);

    std::vector<bool> is_used;
    while(dealii::Utilities::MPI::sum(uncolored.size(), comm) > 0)
    {
      std::vector<CellIndex>                    still_uncolored;
      std::vector<std::pair<CellIndex, double>> new_colors;
      for(CellIndex const a : uncolored)
      {
        std::set<CellIndex> const & conflicts_a = conflicts[a];
        if(std::any_of(conflicts_a.begin(), conflicts_a.end(), [&](CellIndex const b) {
             return color(b) < 0.0 and has_priority(b, a);
           }))
        {
          still_uncolored.push_back(a);
          continue;
        }

        is_used.assign(conflicts_a.size() + 1, false);
        for(CellIndex const b : conflicts_a)
          if(color(b) >= 0.0 and color(b) < is_used.size())
            is_used[static_cast<unsigned int>(color(b))] = true;
        new_colors.emplace_back(a,
                                std::find(is_used.begin(), is_used.end(), false) - is_used.begin());
      }

      color.zero_out_ghost_values();
      for(auto const & [cell, c] : new_colors)
        color(cell) = c;
      color.update_ghost_values();
      uncolored.swap(still_uncolored);
    }

    double max_color = -1.0;
    for(auto const cell : owned)
      max_color = std::max(max_color, color(cell));
    n_colors = static_cast<unsigned int>(dealii::Utilities::MPI::max(max_color, comm) + 1.5);
  }

  unsigned int
  size() const
  {
    return n_colors;
  }

  template<typename CellIterator>
  unsigned int
  operator()(CellIterator const & cell) const
  {
    return static_cast<unsigned int>(color(cell->global_active_cell_index()));
  }

private:
  static std::uint64_t
  hash(std::uint64_t x)
  {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  unsigned int n_colors = 0;

  VectorHost<double> color;
};

/**
 * Lists of different lengths: list i consists of the entries `offsets(i)` to `offsets(i + 1) - 1`.
 * The lists of all ranks of the group are stored one after another. Has to be called by all ranks.
 */
inline Indices
gather_offsets(RankGroup const & group, std::vector<unsigned int> const & lengths)
{
  std::vector<unsigned int> offsets;
  std::size_t const         n = std::accumulate(lengths.begin(), lengths.end(), std::size_t(0));
  std::size_t               offset = group.get_offset_and_sum(n).first;
  for(unsigned int const length : lengths)
  {
    offsets.push_back(offset);
    offset += length;
  }
  if(group.is_last_rank())
    offsets.push_back(offset);

  Indices view;
  gather_values_on_device(group, view, "offsets", offsets);
  return view;
}

inline Indices
gather(RankGroup const & group, std::string const & name, std::vector<unsigned int> const & values)
{
  Indices view;
  gather_values_on_device(group, view, name, values);
  return view;
}

/**
 * Combines the solutions of patches, which are computed by the derived class, i.e. the additive and
 * the multiplicative Schwarz methods.
 */
template<typename Number>
class PatchCombination : public SmootherPreconditionerBase<Number>
{
public:
  typedef typename SmootherPreconditionerBase<Number>::VectorType VectorType;

  PatchCombination(std::shared_ptr<OperatorBase<Number>> underlying_operator,
                   VertexPatchCombination const          combination)
    : underlying_operator(underlying_operator), combination(combination)
  {
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    ProfilerScope const scope("Patches (GPU)");

    solve_patches(dst, src, 0);

    if(combination == VertexPatchCombination::Additive)
    {
      if(scaling_factor != Number(1.0))
        dst *= scaling_factor;
      return;
    }

    auto const add_correction = [&](unsigned int const color) {
      underlying_operator->vmult(residual, dst);
      residual.sadd(Number(-1.0), Number(1.0), src);
      solve_patches(correction, residual, color);
      dst.add(Number(1.0), correction);
    };

    for(unsigned int color = 1; color < n_patch_colors; ++color)
      add_correction(color);
    if(combination == VertexPatchCombination::SymmetricMultiplicative)
      for(unsigned int color = n_patch_colors - 1; color-- > 0;)
        add_correction(color);
  }

protected:
  /**
   * dst = sum_P R_P^T A_P^{-1} R_P src for all patches P of a color
   */
  virtual void
  solve_patches(VectorType & dst, VectorType const & src, unsigned int const color) const = 0;

  /**
   * Has to be called for the multiplicative methods.
   */
  void
  initialize_colors(unsigned int const n_colors)
  {
    n_patch_colors = n_colors;
    underlying_operator->initialize_dof_vector(residual);
    underlying_operator->initialize_dof_vector(correction);
  }

  /**
   * `partitioner_in` contains the degrees of freedom of all patches.
   */
  void
  initialize_partitioner(std::shared_ptr<GroupPartitioner> partitioner_in)
  {
    partitioner = partitioner_in;
    if(partitioner->has_ghosts_on_any_rank())
    {
      src_extended.reinit(partitioner->get_partitioner());
      dst_extended.reinit(partitioner->get_partitioner());
    }
  }

  /**
   * Returns the values of a vector including the ones of all patches.
   */
  Number const *
  get_extended(VectorType const & vector) const
  {
    if(not(partitioner->has_ghosts_on_any_rank()))
      return vector.get_values();

    src_extended.zero_out_ghost_values();
    copy_on_device(src_extended, vector);
    Kokkos::fence();
    src_extended.update_ghost_values();
    return src_extended.get_values();
  }

  /**
   * Vector for the sum of the solutions of the patches, including the ghost entries.
   */
  VectorType &
  begin_solution(VectorType & dst) const
  {
    VectorType & solution = partitioner->has_ghosts_on_any_rank() ? dst_extended : dst;
    solution              = Number(0.0);
    return solution;
  }

  /**
   * Has to be called after the solutions of all patches have been added to begin_solution().
   */
  void
  finish_solution(VectorType & dst) const
  {
    if(partitioner->has_ghosts_on_any_rank())
    {
      compress_add(dst_extended);
      copy_on_device(dst, dst_extended);
      Kokkos::fence();
    }
  }

  std::shared_ptr<OperatorBase<Number>> underlying_operator;

  // degrees of freedom of the patches
  std::shared_ptr<GroupPartitioner> partitioner;

  unsigned int n_patch_colors = 1;

  Number scaling_factor = 1.0;

private:
  VertexPatchCombination const combination;

  mutable VectorType src_extended, dst_extended;
  mutable VectorType residual, correction;
};

/**
 * Common parts of the Schwarz preconditioners on the device for discontinuous elements, see
 * create_patch_preconditioner(): creates the patches and computes blocks of the matrix. The dense
 * matrices and the solutions of the patches use NumberPatch.
 */
template<int dim, typename Number, typename NumberPatch>
class PatchPreconditionerBase : public PatchCombination<Number>
{
public:
  typedef PatchCombination<Number>  Base;
  typedef typename Base::VectorType VectorType;

  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;

  typedef Kokkos::View<NumberPatch *, MemorySpace> Values;

protected:
  using Base::partitioner;

  typedef typename dealii::DoFHandler<dim>::active_cell_iterator CellIterator;

  struct Patches
  {
    std::vector<std::vector<CellIterator>> cells;

    // color of every patch, or empty if all patches are solved at once
    std::vector<unsigned int> colors;

    /**
     * Returns the indices of all patches of a color.
     */
    std::vector<unsigned int>
    select(unsigned int const color) const
    {
      std::vector<unsigned int> selected;
      for(unsigned int p = 0; p < cells.size(); ++p)
        if(colors.empty() or colors[p] == color)
          selected.push_back(p);
      return selected;
    }
  };

  /**
   * `conflict_hops`: see Schwarz::PatchColoring::reinit()
   */
  PatchPreconditionerBase(std::shared_ptr<OperatorBase<Number>>   underlying_operator,
                          dealii::MatrixFree<dim, Number> const & matrix_free,
                          unsigned int const                      dof_index,
                          PreconditionerSmoother const            type,
                          VertexPatchData const &                 data,
                          unsigned int const                      conflict_hops)
    : Base(underlying_operator,
           type == PreconditionerSmoother::VertexPatch ? data.combination :
                                                         VertexPatchCombination::Additive)
  {
    dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);
    for(auto const & fe : dof_handler.get_fe_collection())
      AssertThrow(fe.n_dofs_per_vertex() == 0 and fe.n_dofs_per_face(0) == 0,
                  dealii::ExcMessage("Patches on the device are only implemented for "
                                     "discontinuous elements."));

    if(type == PreconditionerSmoother::VertexPatch)
    {
      Schwarz::PatchLayout<dim, Number> layout;
      layout.reinit(matrix_free, dof_index, Schwarz::PatchType::Vertex, false /* setup_copies */);
      AssertThrow(not(layout.on_level),
                  dealii::ExcMessage("Not implemented for the levels of a triangulation."));

      for(auto const & patch : layout.compute_patch_cells())
      {
        patches.cells.emplace_back();
        for(auto const & cell : patch)
          patches.cells.back().emplace_back(&dof_handler.get_triangulation(),
                                            cell.tria_level,
                                            cell.tria_index,
                                            &dof_handler);
      }

      if(data.combination == VertexPatchCombination::Additive)
      {
        // symmetric weighting, see SchwarzPreconditioner
        this->scaling_factor = 1.0 / layout.n_copies;
      }
      else
      {
        Schwarz::PatchColoring<dim> coloring;
        coloring.reinit(layout, conflict_hops);
        coloring.compute_colors();
        patches.colors = coloring.get_colors();
        this->initialize_colors(coloring.get_n_colors());
      }
    }
    else
    {
      for(auto const & cell : dof_handler.active_cell_iterators())
        if(cell->is_locally_owned())
          patches.cells.push_back({cell});
    }

    initialize_cells(dof_handler);
  }

  /**
   * Index of a locally owned or ghost cell on the device.
   */
  unsigned int
  get_cell_index(CellIterator const & cell) const
  {
    return cell_partitioner->get_index(cell->global_active_cell_index());
  }

private:
  /**
   * Numbering of the cells and the degrees of freedom on the device.
   */
  void
  initialize_cells(dealii::DoFHandler<dim> const & dof_handler)
  {
    auto const &   tria = dof_handler.get_triangulation();
    MPI_Comm const comm = dof_handler.get_mpi_communicator();

    has_ghost_cells = dealii::Utilities::MPI::max(int(std::any_of(patches.cells.begin(),
                                                                  patches.cells.end(),
                                                                  [](auto const & patch) {
                                                                    return patch.size() > 1;
                                                                  })),
                                                  comm) > 0;

    dealii::IndexSet const & owned_cells =
      tria.global_active_cell_index_partitioner().lock()->locally_owned_range();
    dealii::IndexSet ghost_cells(owned_cells.size());
    if(has_ghost_cells)
      for(auto const & cell : tria.active_cell_iterators())
        if(cell->is_ghost())
          ghost_cells.add_index(cell->global_active_cell_index());
    cell_partitioner = std::make_shared<GroupPartitioner>(comm, owned_cells, ghost_cells);

    if(has_ghost_cells)
      partitioner = std::make_shared<GroupPartitioner>(dof_handler);
    else
      partitioner = std::make_shared<GroupPartitioner>(comm,
                                                       dof_handler.locally_owned_dofs(),
                                                       dealii::IndexSet(dof_handler.n_dofs()));

    RankGroup const & group = partitioner->get_group();

    auto const sizes =
      create_shared_view(group, cell_sizes, "cell_sizes", cell_partitioner->size());
    auto const first_dofs =
      create_shared_view(group, first_dof_of_cell, "first_dof", cell_partitioner->size());

    std::vector<dealii::types::global_dof_index> indices;
    for(auto const & cell : dof_handler.active_cell_iterators())
      if(cell->is_locally_owned() or (has_ghost_cells and cell->is_ghost()))
      {
        indices.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(indices);
        for(unsigned int i = 1; i < indices.size(); ++i)
          AssertThrow(indices[i] == indices[0] + i,
                      dealii::ExcMessage("Degrees of freedom of a cell are not contiguous."));

        sizes(get_cell_index(cell))      = indices.size();
        first_dofs(get_cell_index(cell)) = partitioner->get_index(indices[0]);

        max_cell_size = std::max<unsigned int>(max_cell_size, indices.size());
      }
    sizes.copy_to_device(cell_sizes);
    first_dofs.copy_to_device(first_dof_of_cell);

    max_cell_size = dealii::Utilities::MPI::max(max_cell_size, comm);
    cell_blocks.reinit("cell_blocks", cell_sizes, cell_sizes);

    this->initialize_partitioner(partitioner);
  }

protected:
  /**
   * Has to be called before set_unit_vectors() is used.
   */
  void
  initialize_colors_of_cells(dealii::DoFHandler<dim> const & dof_handler,
                             CellColoring<dim> const &       coloring)
  {
    std::vector<std::vector<unsigned int>> rows(coloring.size()), columns(coloring.size());
    for(auto const & cell : dof_handler.active_cell_iterators())
      if(cell->is_locally_owned() or (has_ghost_cells and cell->is_ghost()))
      {
        rows[coloring(cell)].push_back(get_cell_index(cell));
        if(cell->is_locally_owned())
          columns[coloring(cell)].push_back(get_cell_index(cell));
      }

    RankGroup const & group = partitioner->get_group();
    for(unsigned int color = 0; color < coloring.size(); ++color)
    {
      cells_of_color.push_back(gather(group, "cells_of_color", columns[color]));
      diagonal_blocks_of_color.push_back(gather(group, "diagonal_blocks", rows[color]));
    }
  }

public:
  // public since lambda functions executed on the device can not be part of protected functions

  /**
   * Computes `cell_blocks` by applying an operator to unit vectors for many cells at once.
   * `copy_additional_columns(color, i, values)` is called with the values of the result if unit
   * vector i is used in all cells of a color.
   */
  template<typename Function>
  void
  compute_blocks(OperatorBase<Number> const & linear_operator,
                 Function const &             copy_additional_columns) const
  {
    ProfilerScope const scope("Compute blocks");

    VectorType unit_vectors, result;
    linear_operator.initialize_dof_vector(unit_vectors);
    linear_operator.initialize_dof_vector(result);

    auto const sizes      = cell_sizes;
    auto const first_dofs = first_dof_of_cell;

    for(unsigned int color = 0; color < cells_of_color.size(); ++color)
      for(unsigned int i = 0; i < max_cell_size; ++i)
      {
        auto const set_entries = [&](Number const value) {
          Number *   ptr   = unit_vectors.get_values();
          auto const cells = cells_of_color[color];
          Kokkos::parallel_for(
            "ExaDG::Portable::PatchPreconditionerBase::set_unit_vectors",
            Kokkos::RangePolicy<ExecutionSpace>(0, cells.extent(0)),
            KOKKOS_LAMBDA(int const c) {
              if(i < sizes(cells(c)))
                ptr[first_dofs(cells(c)) + i] = value;
            });
          Kokkos::fence();
        };

        set_entries(1.0);
        {
          ProfilerScope const scope_operator("Operator");
          linear_operator.vmult(result, unit_vectors);
        }
        set_entries(0.0);

        Number const * const ptr = this->get_extended(result);

        copy_columns(cell_blocks, diagonal_blocks_of_color[color], Indices(), i, ptr);
        copy_additional_columns(color, i, ptr);
      }
  }

  /**
   * Copies the entries of a vector to column `column` of some of the matrices. `cells_of_rows`
   * contains the cells that belong to the rows of the matrices, where the cells are the indices of
   * the matrices if it is empty.
   */
  void
  copy_columns(DenseMatrices<NumberPatch> const & matrices,
               Indices const &                    selected,
               Indices const &                    cells_of_rows,
               unsigned int const                 column,
               Number const * const               ptr) const
  {
    auto const first_dofs       = first_dof_of_cell;
    bool const matrices_of_cell = cells_of_rows.extent(0) == 0;

    if(selected.extent(0) == 0)
      return;

    Kokkos::parallel_for(
      "ExaDG::Portable::PatchPreconditionerBase::copy_columns",
      Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<2>>(
        {0, 0}, {static_cast<int>(selected.extent(0)), static_cast<int>(max_cell_size)}),
      KOKKOS_LAMBDA(int const m, int const i) {
        unsigned int const matrix    = selected(m);
        unsigned int const n_columns = matrices.n_columns(matrix);
        if(column < n_columns and static_cast<unsigned int>(i) < matrices.n_rows(matrix))
        {
          unsigned int const cell = matrices_of_cell ? matrix : cells_of_rows(matrix);

          matrices.get(matrix)[i * n_columns + column] = ptr[first_dofs(cell) + i];
        }
      });
    Kokkos::fence();
  }

protected:
  Patches patches;

  std::shared_ptr<GroupPartitioner> cell_partitioner;
  bool                              has_ghost_cells = false;

  Indices      cell_sizes, first_dof_of_cell;
  unsigned int max_cell_size = 0;

  // block of the matrix, or its inverse, for every cell
  DenseMatrices<NumberPatch> cell_blocks;

private:
  // locally owned cells of every color, and the same cells including ghost cells
  std::vector<Indices> cells_of_color, diagonal_blocks_of_color;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_PATCH_PRECONDITIONER_BASE_H_ */
