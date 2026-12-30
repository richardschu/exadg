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
#include <numeric>
#include <set>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
namespace
{
typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
typedef typename MemorySpace::execution_space      ExecutionSpace;

typedef Kokkos::View<unsigned int *, MemorySpace> Indices;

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
 * Computes a color for all locally owned and ghost cells. Two cells that are equal or adjacent to
 * the same cell have different colors. Hence, an operator with face integrals that is applied to a
 * vector that is non-zero in all cells of one color gives the columns of the blocks of these cells.
 */
template<int dim>
class CellColoring
{
public:
  CellColoring(dealii::Triangulation<dim> const & tria)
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

      // all these cells have different colors
      auto const add = [&](auto const & c) {
        cells.emplace_back(c->global_active_cell_index(), c->is_ghost() ? c->subdomain_id() : 0);
      };
      cells.clear();
      add(cell);
      for_each_neighbor(cell, add);

      for(auto const & [a, rank_a] : cells)
        for(auto const & [b, rank_b] : cells)
          if(a != b)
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
Indices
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

Indices
gather(RankGroup const & group, std::string const & name, std::vector<unsigned int> const & values)
{
  Indices view;
  gather_values_on_device(group, view, name, values);
  return view;
}

/**
 * Returns a set of nodes of a graph without any edges between them, where the sum of the weights is
 * as large as possible (heuristic). `neighbors[i]` are the nodes adjacent to node i.
 */
std::vector<bool>
find_independent_nodes(std::vector<std::vector<unsigned int>> const & neighbors,
                       std::vector<unsigned int> const &              weights)
{
  unsigned int const n = neighbors.size();

  std::vector<bool> best(n, false);
  unsigned int      best_weight = 0;

  for(unsigned int first = 0; first < n; ++first)
  {
    std::vector<bool> is_selected(n, false), is_free(n, true);
    unsigned int      weight = 0;

    for(unsigned int node = first; node < n;)
    {
      is_selected[node] = true;
      is_free[node]     = false;
      weight += weights[node];
      for(unsigned int const i : neighbors[node])
        is_free[i] = false;

      // continue with the node that excludes the fewest other nodes
      node                     = n;
      unsigned int min_removed = std::numeric_limits<unsigned int>::max();
      for(unsigned int i = 0; i < n; ++i)
        if(is_free[i])
        {
          unsigned int n_removed = 0;
          for(unsigned int const j : neighbors[i])
            n_removed += is_free[j];
          if(n_removed < min_removed)
          {
            min_removed = n_removed;
            node        = i;
          }
        }
    }

    if(weight > best_weight)
    {
      best_weight = weight;
      best        = is_selected;
    }
  }

  return best;
}

/**
 * See create_patch_preconditioner(). The dense matrices and the solutions of the patches use
 * NumberPatch.
 */
template<int dim, typename Number, typename NumberPatch>
class PatchPreconditioner : public SmootherPreconditionerBase<Number>
{
public:
  typedef typename SmootherPreconditionerBase<Number>::VectorType VectorType;

  typedef Kokkos::View<NumberPatch *, MemorySpace> Values;

  PatchPreconditioner(std::shared_ptr<OperatorBase<Number>>   underlying_operator,
                      dealii::MatrixFree<dim, Number> const & matrix_free,
                      unsigned int const                      dof_index,
                      PreconditionerSmoother const            type,
                      VertexPatchData const &                 data)
    : underlying_operator(underlying_operator),
      combination(type == PreconditionerSmoother::VertexPatch ? data.combination :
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

      std::vector<std::vector<CellIterator>> patches;
      for(auto const & patch : layout.compute_patch_cells())
      {
        patches.emplace_back();
        for(auto const & cell : patch)
          patches.back().emplace_back(&dof_handler.get_triangulation(),
                                      cell.tria_level,
                                      cell.tria_index,
                                      &dof_handler);
      }

      if(combination == VertexPatchCombination::Additive)
      {
        // symmetric weighting, see SchwarzPreconditioner
        scaling_factor = 1.0 / layout.n_copies;
        initialize(dof_handler, patches, {});
      }
      else
      {
        Schwarz::PatchColoring<dim> coloring;
        coloring.reinit(layout);
        coloring.compute_colors();
        n_patch_colors = coloring.get_n_colors();
        initialize(dof_handler, patches, coloring.get_colors());

        underlying_operator->initialize_dof_vector(residual);
        underlying_operator->initialize_dof_vector(correction);
      }
    }
    else
    {
      std::vector<std::vector<CellIterator>> patches;
      for(auto const & cell : dof_handler.active_cell_iterators())
        if(cell->is_locally_owned())
          patches.push_back({cell});
      initialize(dof_handler, patches, {});
    }
  }

  void
  update() final
  {
    ProfilerScope const scope("Update patches (GPU)");

    compute_blocks();

    for(PatchSet const & set : sets)
      copy_blocks_to_patches(set);

    {
      ProfilerScope const scope_cells("Invert cells");
      invert_matrices(cell_blocks);
    }

    subtract_eliminated_blocks();

    {
      ProfilerScope const scope_patches("Invert Schur complements");
      for(PatchSet const & set : sets)
        invert_matrices(set.schur_complements);
    }
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    ProfilerScope const scope("Patches (GPU)");

    solve_patches(dst, src, sets[0]);

    if(combination == VertexPatchCombination::Additive)
    {
      if(scaling_factor != Number(1.0))
        dst *= scaling_factor;
      return;
    }

    auto const add_correction = [&](unsigned int const color) {
      underlying_operator->vmult(residual, dst);
      residual.sadd(Number(-1.0), Number(1.0), src);
      solve_patches(correction, residual, sets[color]);
      dst.add(Number(1.0), correction);
    };

    for(unsigned int color = 1; color < sets.size(); ++color)
      add_correction(color);
    if(combination == VertexPatchCombination::SymmetricMultiplicative)
      for(unsigned int color = sets.size() - 1; color-- > 0;)
        add_correction(color);
  }

private:
  typedef typename dealii::DoFHandler<dim>::active_cell_iterator CellIterator;

  /**
   * Patches whose problems are solved at the same time. R denotes the remaining cells of a patch
   * and I the eliminated ones, see create_patch_preconditioner(). A `pair` is a block A_ab of two
   * cells a and b with a common face.
   */
  struct PatchSet
  {
    // cells that are eliminated in at least one patch: index of the cell, number of patches in
    // which it is eliminated, and position of its values in the buffers
    Indices eliminated_cells, multiplicities, eliminated_values;

    // products A_RI y_I and A_IR z_R: block, entry of eliminated_cells, and position of the values
    // in the buffers (entries of cell R)
    Indices forward_blocks, forward_cells, forward_values;
    Indices backward_blocks, backward_cells, backward_values;

    // lists for every patch: degrees of freedom of R, and position in the patch and index of
    // the products of the patch
    Indices dof_offsets, dofs;
    Indices forward_offsets, forward_positions, forward_products;
    Indices backward_offsets, backward_positions, backward_products;

    // S^{-1} for every patch
    DenseMatrices<NumberPatch> schur_complements;

    // blocks A_RR that are copied to S (patch, rows, columns, block)
    Indices diagonal_patches, diagonal_positions, diagonal_cells;
    Indices coupling_patches, coupling_rows, coupling_columns, coupling_blocks;

    // products A_RI (A_II^{-1} A_IR) for every patch (rows, columns, blocks)
    Indices product_offsets, product_rows, product_columns, product_blocks_1, product_blocks_2;

    unsigned int n_values_eliminated = 0, n_values_forward = 0, n_values_backward = 0;
    unsigned int max_size = 0;
  };

  /**
   * `colors` contains the color of every patch, or is empty if all patches are solved at once.
   */
  void
  initialize(dealii::DoFHandler<dim> const &                dof_handler,
             std::vector<std::vector<CellIterator>> const & patches,
             std::vector<unsigned int> const &              colors)
  {
    auto const &   tria = dof_handler.get_triangulation();
    MPI_Comm const comm = dof_handler.get_mpi_communicator();

    bool const has_ghost_cells =
      dealii::Utilities::MPI::max(int(std::any_of(patches.begin(),
                                                  patches.end(),
                                                  [](auto const & patch) {
                                                    return patch.size() > 1;
                                                  })),
                                  comm) > 0;

    // numbering of the cells and the degrees of freedom on the device
    dealii::IndexSet const & owned_cells =
      tria.global_active_cell_index_partitioner().lock()->locally_owned_range();
    dealii::IndexSet ghost_cells(owned_cells.size());
    if(has_ghost_cells)
      for(auto const & cell : tria.active_cell_iterators())
        if(cell->is_ghost())
          ghost_cells.add_index(cell->global_active_cell_index());
    GroupPartitioner const cell_partitioner(comm, owned_cells, ghost_cells);

    if(has_ghost_cells)
      partitioner = std::make_shared<GroupPartitioner>(dof_handler);
    else
      partitioner = std::make_shared<GroupPartitioner>(comm,
                                                       dof_handler.locally_owned_dofs(),
                                                       dealii::IndexSet(dof_handler.n_dofs()));

    RankGroup const & group = partitioner->get_group();

    auto const get_index = [&](CellIterator const & cell) {
      return cell_partitioner.get_index(cell->global_active_cell_index());
    };

    CellColoring<dim> const coloring(tria);
    unsigned int const      n_colors = coloring.size();

    // cells: size and first degree of freedom
    {
      auto const sizes =
        create_shared_view(group, cell_sizes, "cell_sizes", cell_partitioner.size());
      auto const first_dofs =
        create_shared_view(group, first_dof_of_cell, "first_dof", cell_partitioner.size());

      std::vector<std::vector<unsigned int>> rows(n_colors), columns(n_colors);

      std::vector<dealii::types::global_dof_index> indices;
      for(auto const & cell : dof_handler.active_cell_iterators())
        if(cell->is_locally_owned() or (has_ghost_cells and cell->is_ghost()))
        {
          indices.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(indices);
          for(unsigned int i = 1; i < indices.size(); ++i)
            AssertThrow(indices[i] == indices[0] + i,
                        dealii::ExcMessage("Degrees of freedom of a cell are not contiguous."));

          sizes(get_index(cell))      = indices.size();
          first_dofs(get_index(cell)) = partitioner->get_index(indices[0]);

          rows[coloring(cell)].push_back(get_index(cell));
          if(cell->is_locally_owned())
            columns[coloring(cell)].push_back(get_index(cell));

          max_cell_size = std::max<unsigned int>(max_cell_size, indices.size());
        }
      sizes.copy_to_device(cell_sizes);
      first_dofs.copy_to_device(first_dof_of_cell);

      for(unsigned int color = 0; color < n_colors; ++color)
      {
        cells_of_color.push_back(gather(group, "cells_of_color", columns[color]));
        diagonal_blocks_of_color.push_back(gather(group, "diagonal_blocks", rows[color]));
      }
      max_cell_size = dealii::Utilities::MPI::max(max_cell_size, comm);
      cell_blocks.reinit("cell_blocks", cell_sizes, cell_sizes);
    }

    // couplings between two cells of a patch
    std::map<std::pair<unsigned int, unsigned int>, unsigned int> pairs;
    std::vector<unsigned int>                                     pair_rows, pair_columns;
    std::vector<std::vector<unsigned int>>                        pairs_of_color(n_colors);
    {
      std::vector<std::vector<CellIterator>> const * const all_patches = &patches;
      for(auto const & patch : *all_patches)
      {
        std::set<CellIterator> const cells(patch.begin(), patch.end());
        for(auto const & cell : cells)
          for_each_neighbor(cell, [&](auto const & neighbor_tria) {
            CellIterator const neighbor = neighbor_tria;
            if(neighbor != cell and cells.count(neighbor) > 0)
              if(pairs
                   .insert({{get_index(cell), get_index(neighbor)},
                            static_cast<unsigned int>(pairs.size())})
                   .second)
              {
                pairs_of_color[coloring(neighbor)].push_back(pair_rows.size());
                pair_rows.push_back(get_index(cell));
                pair_columns.push_back(get_index(neighbor));
              }
          });
      }
    }
    unsigned int const first_pair = group.get_offset_and_sum(pair_rows.size()).first;
    row_cells                     = gather(group, "row_cells", pair_rows);
    column_cells                  = gather(group, "column_cells", pair_columns);
    for(auto & list : pairs_of_color)
    {
      for(unsigned int & pair : list)
        pair += first_pair;
      coupling_blocks_of_color.push_back(gather(group, "coupling_blocks", list));
    }
    {
      Indices const rows("rows", row_cells.extent(0)), columns("columns", row_cells.extent(0));
      copy_entries(rows, cell_sizes, row_cells);
      copy_entries(columns, cell_sizes, column_cells);
      coupling_blocks.reinit("coupling_blocks", rows, columns);
    }

    for(unsigned int color = 0; color < n_patch_colors; ++color)
    {
      std::vector<unsigned int> selected;
      for(unsigned int p = 0; p < patches.size(); ++p)
        if(colors.empty() or colors[p] == color)
          selected.push_back(p);
      sets.push_back(create_set(patches, selected, pairs, first_pair, get_index));
    }

    if(partitioner->has_ghosts_on_any_rank())
    {
      src_extended.reinit(partitioner->get_partitioner());
      dst_extended.reinit(partitioner->get_partitioner());
    }
  }

  template<typename GetIndex>
  PatchSet
  create_set(std::vector<std::vector<CellIterator>> const &                        patches,
             std::vector<unsigned int> const &                                     selected,
             std::map<std::pair<unsigned int, unsigned int>, unsigned int> const & pairs,
             unsigned int const                                                    first_pair,
             GetIndex const &                                                      get_index) const
  {
    RankGroup const & group = partitioner->get_group();

    typedef std::vector<unsigned int> List;

    // Values of this rank are stored after the ones of the previous ranks. The offsets are added at
    // the end.
    List eliminated_cells, multiplicities, eliminated_sizes;
    List forward_blocks, forward_cells, forward_sizes, backward_blocks, backward_cells,
      backward_sizes;
    List n_dofs, dofs;
    List n_forward, forward_positions, forward_products;
    List n_backward, backward_positions, backward_products;
    List diagonal_patches, diagonal_positions, diagonal_cells;
    List coupling_patches, coupling_rows, coupling_columns, coupling_pairs;
    List n_products, product_rows, product_columns, product_blocks_1, product_blocks_2;

    std::map<unsigned int, unsigned int> eliminated, forward, backward;

    std::vector<dealii::types::global_dof_index> indices;
    for(unsigned int const p : selected)
    {
      std::vector<CellIterator> const & cells = patches[p];
      unsigned int const                n     = cells.size();
      unsigned int const                patch = n_dofs.size();

      List cell_index(n), size(n);
      for(unsigned int c = 0; c < n; ++c)
      {
        cell_index[c] = get_index(cells[c]);
        size[c]       = cells[c]->get_fe().n_dofs_per_cell();
      }

      // block of cells a, b, or an invalid index if they are not coupled
      auto const get_pair = [&](unsigned int const a, unsigned int const b) {
        auto const it = pairs.find({cell_index[a], cell_index[b]});
        return it == pairs.end() ? dealii::numbers::invalid_unsigned_int : it->second + first_pair;
      };

      std::vector<List> neighbors(n);
      for(unsigned int a = 0; a < n; ++a)
        for(unsigned int b = 0; b < n; ++b)
          if(a != b and get_pair(a, b) != dealii::numbers::invalid_unsigned_int)
            neighbors[a].push_back(b);

      std::vector<bool> const is_eliminated = find_independent_nodes(neighbors, size);

      // position of the remaining cells
      List         position(n);
      unsigned int n_dofs_patch = 0;
      for(unsigned int c = 0; c < n; ++c)
        if(not(is_eliminated[c]))
        {
          position[c] = n_dofs_patch;
          n_dofs_patch += size[c];

          indices.resize(size[c]);
          cells[c]->get_dof_indices(indices);
          for(auto const i : indices)
            dofs.push_back(partitioner->get_index(i));

          diagonal_patches.push_back(patch);
          diagonal_positions.push_back(position[c]);
          diagonal_cells.push_back(cell_index[c]);
        }
      n_dofs.push_back(n_dofs_patch);

      unsigned int n_forward_patch = 0, n_backward_patch = 0, n_products_patch = 0;
      for(unsigned int a = 0; a < n; ++a)
      {
        if(not(is_eliminated[a]))
        {
          for(unsigned int const b : neighbors[a])
            if(not(is_eliminated[b]))
            {
              coupling_patches.push_back(patch);
              coupling_rows.push_back(position[a]);
              coupling_columns.push_back(position[b]);
              coupling_pairs.push_back(get_pair(a, b));
            }
          continue;
        }

        auto const [it, is_new] = eliminated.insert({cell_index[a], eliminated.size()});
        if(is_new)
        {
          eliminated_cells.push_back(cell_index[a]);
          eliminated_sizes.push_back(size[a]);
          multiplicities.push_back(0);
        }
        ++multiplicities[it->second];

        auto const add_product = [&](unsigned int const                     pair,
                                     unsigned int const                     size_values,
                                     std::map<unsigned int, unsigned int> & products,
                                     List &                                 blocks,
                                     List &                                 cells_of_products,
                                     List &                                 sizes) {
          auto const [product, is_new_product] = products.insert({pair, products.size()});
          if(is_new_product)
          {
            blocks.push_back(pair);
            cells_of_products.push_back(it->second);
            sizes.push_back(size_values);
          }
          return product->second;
        };

        for(unsigned int const b : neighbors[a])
        {
          forward_positions.push_back(position[b]);
          forward_products.push_back(add_product(
            get_pair(b, a), size[b], forward, forward_blocks, forward_cells, forward_sizes));
          ++n_forward_patch;

          backward_positions.push_back(position[b]);
          backward_products.push_back(add_product(
            get_pair(a, b), size[b], backward, backward_blocks, backward_cells, backward_sizes));
          ++n_backward_patch;

          for(unsigned int const c : neighbors[a])
          {
            product_rows.push_back(position[b]);
            product_columns.push_back(position[c]);
            product_blocks_1.push_back(get_pair(b, a));
            product_blocks_2.push_back(get_pair(a, c));
            ++n_products_patch;
          }
        }
      }
      n_forward.push_back(n_forward_patch);
      n_backward.push_back(n_backward_patch);
      n_products.push_back(n_products_patch);
    }

    auto const add_offset = [&](List & list, std::size_t const n_entries) {
      unsigned int const offset = group.get_offset_and_sum(n_entries).first;
      for(unsigned int & i : list)
        i += offset;
    };
    add_offset(forward_cells, eliminated_cells.size());
    add_offset(backward_cells, eliminated_cells.size());
    add_offset(forward_products, forward_blocks.size());
    add_offset(backward_products, backward_blocks.size());
    add_offset(diagonal_patches, n_dofs.size());
    add_offset(coupling_patches, n_dofs.size());

    PatchSet set;

    set.eliminated_cells  = gather(group, "eliminated_cells", eliminated_cells);
    set.multiplicities    = gather(group, "multiplicities", multiplicities);
    set.eliminated_values = gather_offsets(group, eliminated_sizes);
    set.forward_blocks    = gather(group, "forward_blocks", forward_blocks);
    set.forward_cells     = gather(group, "forward_cells", forward_cells);
    set.forward_values    = gather_offsets(group, forward_sizes);
    set.backward_blocks   = gather(group, "backward_blocks", backward_blocks);
    set.backward_cells    = gather(group, "backward_cells", backward_cells);
    set.backward_values   = gather_offsets(group, backward_sizes);

    set.dof_offsets        = gather_offsets(group, n_dofs);
    set.dofs               = gather(group, "dofs", dofs);
    set.forward_offsets    = gather_offsets(group, n_forward);
    set.forward_positions  = gather(group, "forward_positions", forward_positions);
    set.forward_products   = gather(group, "forward_products", forward_products);
    set.backward_offsets   = gather_offsets(group, n_backward);
    set.backward_positions = gather(group, "backward_positions", backward_positions);
    set.backward_products  = gather(group, "backward_products", backward_products);

    set.diagonal_patches   = gather(group, "diagonal_patches", diagonal_patches);
    set.diagonal_positions = gather(group, "diagonal_positions", diagonal_positions);
    set.diagonal_cells     = gather(group, "diagonal_cells", diagonal_cells);
    set.coupling_patches   = gather(group, "coupling_patches", coupling_patches);
    set.coupling_rows      = gather(group, "coupling_rows", coupling_rows);
    set.coupling_columns   = gather(group, "coupling_columns", coupling_columns);
    set.coupling_blocks    = gather(group, "coupling_pairs", coupling_pairs);

    set.product_offsets  = gather_offsets(group, n_products);
    set.product_rows     = gather(group, "product_rows", product_rows);
    set.product_columns  = gather(group, "product_columns", product_columns);
    set.product_blocks_1 = gather(group, "product_blocks_1", product_blocks_1);
    set.product_blocks_2 = gather(group, "product_blocks_2", product_blocks_2);

    Indices const sizes = gather(group, "patch_sizes", n_dofs);
    set.schur_complements.reinit("schur_complements", sizes, sizes);

    auto const get_sum = [&](List const & list) {
      return group.get_offset_and_sum(std::accumulate(list.begin(), list.end(), std::size_t(0)))
        .second;
    };
    set.n_values_eliminated = get_sum(eliminated_sizes);
    set.n_values_forward    = get_sum(forward_sizes);
    set.n_values_backward   = get_sum(backward_sizes);
    set.max_size =
      dealii::Utilities::MPI::max(n_dofs.empty() ? 0u :
                                                   *std::max_element(n_dofs.begin(), n_dofs.end()),
                                  group.get_communicator());

    // buffers of vmult()
    if(group.is_owner())
    {
      resize_buffer(eliminated_solution, set.n_values_eliminated);
      resize_buffer(eliminated_rhs, set.n_values_eliminated);
      resize_buffer(forward_buffer, set.n_values_forward);
      resize_buffer(backward_buffer, set.n_values_backward);
    }

    return set;
  }

  static void
  resize_buffer(Values & buffer, unsigned int const size)
  {
    if(buffer.extent(0) < size)
      buffer = Values("patch_buffer", size);
  }

public:
  // public since lambda functions executed on the device can not be part of private functions

  /**
   * dst(i) = src(indices(i))
   */
  static void
  copy_entries(Indices const & dst, Indices const & src, Indices const & indices)
  {
    Kokkos::parallel_for(
      "ExaDG::Portable::PatchPreconditioner::copy_entries",
      Kokkos::RangePolicy<ExecutionSpace>(0, dst.extent(0)),
      KOKKOS_LAMBDA(int const i) { dst(i) = src(indices(i)); });
    Kokkos::fence();
  }

  /**
   * Computes the blocks of all cells and pairs of cells by applying the operator to unit vectors.
   */
  void
  compute_blocks() const
  {
    ProfilerScope const scope("Compute blocks");

    VectorType unit_vectors, result;
    underlying_operator->initialize_dof_vector(unit_vectors);
    underlying_operator->initialize_dof_vector(result);

    auto const sizes      = cell_sizes;
    auto const first_dofs = first_dof_of_cell;

    for(unsigned int color = 0; color < cells_of_color.size(); ++color)
      for(unsigned int i = 0; i < max_cell_size; ++i)
      {
        auto const set_entries = [&](Number const value) {
          Number *   ptr   = unit_vectors.get_values();
          auto const cells = cells_of_color[color];
          Kokkos::parallel_for(
            "ExaDG::Portable::PatchPreconditioner::set_unit_vectors",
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
          underlying_operator->vmult(result, unit_vectors);
        }
        set_entries(0.0);

        Number const * const ptr = get_extended(result);

        copy_columns(cell_blocks, diagonal_blocks_of_color[color], Indices(), i, ptr);
        copy_columns(coupling_blocks, coupling_blocks_of_color[color], row_cells, i, ptr);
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
      "ExaDG::Portable::PatchPreconditioner::copy_columns",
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

  /**
   * Sets the matrices of the patches to A_RR.
   */
  void
  copy_blocks_to_patches(PatchSet const & set) const
  {
    Kokkos::deep_copy(set.schur_complements.values, NumberPatch(0.0));

    copy_blocks(set.schur_complements,
                set.diagonal_patches,
                set.diagonal_positions,
                set.diagonal_positions,
                cell_blocks,
                set.diagonal_cells);
    copy_blocks(set.schur_complements,
                set.coupling_patches,
                set.coupling_rows,
                set.coupling_columns,
                coupling_blocks,
                set.coupling_blocks);
  }

  static void
  copy_blocks(DenseMatrices<NumberPatch> const & dst,
              Indices const &                    matrices,
              Indices const &                    rows,
              Indices const &                    columns,
              DenseMatrices<NumberPatch> const & src,
              Indices const &                    blocks)
  {
    if(blocks.extent(0) == 0)
      return;

    auto const policy = create_batched_policy(blocks.extent(0));
    typedef typename std::remove_const_t<decltype(policy)>::member_type Member;

    Kokkos::parallel_for(
      "ExaDG::Portable::PatchPreconditioner::copy_blocks",
      policy,
      KOKKOS_LAMBDA(Member const & member) {
        unsigned int const m         = member.league_rank();
        unsigned int const block     = blocks(m);
        unsigned int const n_columns = src.n_columns(block);
        unsigned int const stride    = dst.n_columns(matrices(m));

        NumberPatch const * const values_src = src.get(block);
        NumberPatch * const       values_dst =
          dst.get(matrices(m)) + std::size_t(rows(m)) * stride + columns(m);

        Kokkos::parallel_for(Kokkos::TeamThreadRange(member, src.n_rows(block)),
                             [&](unsigned int const i) {
                               Kokkos::parallel_for(Kokkos::ThreadVectorRange(member, n_columns),
                                                    [&](unsigned int const j) {
                                                      values_dst[std::size_t(i) * stride + j] =
                                                        values_src[i * n_columns + j];
                                                    });
                             });
      });
    Kokkos::fence();
  }

  /**
   * Subtracts A_RI A_II^{-1} A_IR from the matrices of the patches, where `cell_blocks` contains
   * the inverse blocks.
   */
  void
  subtract_eliminated_blocks() const
  {
    if(coupling_blocks.size() == 0)
      return;

    ProfilerScope const scope("Schur complements");

    // A_II^{-1} A_IR for all couplings
    DenseMatrices<NumberPatch> products = coupling_blocks;
    products.values                     = Values("products", coupling_blocks.values.extent(0));
    {
      auto const policy = create_batched_policy(products.size());
      typedef typename std::remove_const_t<decltype(policy)>::member_type Member;

      auto const cells   = row_cells;
      auto const inverse = cell_blocks;
      auto const blocks  = coupling_blocks;
      Kokkos::parallel_for(
        "ExaDG::Portable::PatchPreconditioner::multiply_blocks",
        policy,
        KOKKOS_LAMBDA(Member const & member) {
          unsigned int const m         = member.league_rank();
          unsigned int const n_rows    = blocks.n_rows(m);
          unsigned int const n_columns = blocks.n_columns(m);
          add_matrix_product(member,
                             inverse.get(cells(m)),
                             blocks.get(m),
                             n_rows,
                             n_rows,
                             n_columns,
                             NumberPatch(1.0),
                             products.get(m),
                             n_columns);
        });
      Kokkos::fence();
    }

    for(PatchSet const & set : sets)
    {
      if(set.schur_complements.size() == 0)
        continue;

      auto const policy = create_batched_policy(set.schur_complements.size());
      typedef typename std::remove_const_t<decltype(policy)>::member_type Member;

      auto const blocks = coupling_blocks;
      Kokkos::parallel_for(
        "ExaDG::Portable::PatchPreconditioner::subtract_eliminated_blocks",
        policy,
        KOKKOS_LAMBDA(Member const & member) {
          unsigned int const  patch  = member.league_rank();
          unsigned int const  stride = set.schur_complements.n_columns(patch);
          NumberPatch * const matrix = set.schur_complements.get(patch);

          for(unsigned int k = set.product_offsets(patch); k < set.product_offsets(patch + 1); ++k)
          {
            unsigned int const block_1 = set.product_blocks_1(k);
            unsigned int const block_2 = set.product_blocks_2(k);
            add_matrix_product(member,
                               blocks.get(block_1),
                               products.get(block_2),
                               blocks.n_rows(block_1),
                               blocks.n_columns(block_1),
                               products.n_columns(block_2),
                               NumberPatch(-1.0),
                               matrix + std::size_t(set.product_rows(k)) * stride +
                                 set.product_columns(k),
                               stride);
            member.team_barrier();
          }
        });
      Kokkos::fence();
    }
  }

  /**
   * dst = sum_P R_P^T A_P^{-1} R_P src for all patches P of the set
   */
  void
  solve_patches(VectorType & dst, VectorType const & src, PatchSet const & set) const
  {
    bool const has_ghosts = partitioner->has_ghosts_on_any_rank();

    Number const * const src_ptr = get_extended(src);

    VectorType & solution  = has_ghosts ? dst_extended : dst;
    solution               = Number(0.0);
    Number * const dst_ptr = solution.get_values();

    {
      ProfilerScope const scope("Eliminate cells");
      eliminate_cells(src_ptr, set);
    }
    {
      ProfilerScope const scope("Schur complements");
      solve_remaining_cells(dst_ptr, src_ptr, set);
    }
    solve_eliminated_cells(dst_ptr, set);

    if(has_ghosts)
    {
      compress_add(dst_extended);
      copy_on_device(dst, dst_extended);
      Kokkos::fence();
    }
  }

  /**
   * y_I = A_II^{-1} b_I and A_RI y_I
   */
  void
  eliminate_cells(Number const * const src, PatchSet const & set) const
  {
    auto const y          = eliminated_solution;
    auto const rhs        = eliminated_rhs;
    auto const first_dofs = first_dof_of_cell;
    auto const inverse    = cell_blocks;

    if(set.eliminated_cells.extent(0) == 0)
      return;

    {
      auto const policy = create_batched_policy(set.eliminated_cells.extent(0));
      typedef typename std::remove_const_t<decltype(policy)>::member_type Member;

      Kokkos::parallel_for(
        "ExaDG::Portable::PatchPreconditioner::eliminate_cells",
        policy,
        KOKKOS_LAMBDA(Member const & member) {
          unsigned int const   m     = member.league_rank();
          unsigned int const   cell  = set.eliminated_cells(m);
          unsigned int const   n     = inverse.n_rows(cell);
          Number const * const b     = src + first_dofs(cell);
          unsigned int const   first = set.eliminated_values(m);

          multiply_matrix_vector<false>(
            member, inverse.get(cell), n, n, NumberPatch(1.0), b, y.data() + first);

          NumberPatch const factor = set.multiplicities(m);
          Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n), [&](unsigned int const i) {
            rhs(first + i) = factor * NumberPatch(b[i]);
          });
        });
    }

    if(set.forward_blocks.extent(0) > 0)
    {
      auto const policy = create_batched_policy(set.forward_blocks.extent(0));
      typedef typename std::remove_const_t<decltype(policy)>::member_type Member;

      auto const blocks = coupling_blocks;
      auto const values = forward_buffer;
      Kokkos::parallel_for(
        "ExaDG::Portable::PatchPreconditioner::forward_products",
        policy,
        KOKKOS_LAMBDA(Member const & member) {
          unsigned int const m     = member.league_rank();
          unsigned int const block = set.forward_blocks(m);

          multiply_matrix_vector<false>(member,
                                        blocks.get(block),
                                        blocks.n_rows(block),
                                        blocks.n_columns(block),
                                        NumberPatch(1.0),
                                        y.data() + set.eliminated_values(set.forward_cells(m)),
                                        values.data() + set.forward_values(m));
        });
    }
  }

  /**
   * x_R = S^{-1} (b_R - A_RI y_I), and the sum of x_R over all patches for the products A_IR x_R
   */
  void
  solve_remaining_cells(Number * const dst, Number const * const src, PatchSet const & set) const
  {
    if(set.max_size == 0 or set.schur_complements.size() == 0)
      return;

    auto const products = forward_buffer;
    auto const sums     = backward_buffer;
    Kokkos::parallel_for(
      "ExaDG::Portable::PatchPreconditioner::reset_buffer",
      Kokkos::RangePolicy<ExecutionSpace>(0, set.n_values_backward),
      KOKKOS_LAMBDA(int const i) { sums(i) = NumberPatch(0.0); });

    typedef typename ExecutionSpace::scratch_memory_space ScratchSpace;
    typedef Kokkos::View<NumberPatch *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ScratchValues;

    auto      policy        = create_batched_policy(set.schur_complements.size());
    int const n_bytes       = 2 * ScratchValues::shmem_size(set.max_size);
    int const scratch_level = n_bytes <= policy.scratch_size_max(0) ? 0 : 1;
    policy.set_scratch_size(scratch_level, Kokkos::PerTeam(n_bytes));

    typedef typename decltype(policy)::member_type Member;

    auto const block_sizes = coupling_blocks;
    Kokkos::parallel_for(
      "ExaDG::Portable::PatchPreconditioner::solve_remaining_cells",
      policy,
      KOKKOS_LAMBDA(Member const & member) {
        unsigned int const         patch = member.league_rank();
        unsigned int const         n     = set.schur_complements.n_rows(patch);
        unsigned int const * const dofs  = set.dofs.data() + set.dof_offsets(patch);

        ScratchValues const b(member.team_scratch(scratch_level), n);
        ScratchValues const x(member.team_scratch(scratch_level), n);

        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n),
                             [&](unsigned int const i) { b(i) = src[dofs[i]]; });
        member.team_barrier();

        for(unsigned int k = set.forward_offsets(patch); k < set.forward_offsets(patch + 1); ++k)
        {
          unsigned int const product = set.forward_products(k);
          unsigned int const first   = set.forward_values(product);
          unsigned int const size    = block_sizes.n_rows(set.forward_blocks(product));
          Kokkos::parallel_for(Kokkos::TeamVectorRange(member, size), [&](unsigned int const i) {
            b(set.forward_positions(k) + i) -= products(first + i);
          });
          member.team_barrier();
        }

        multiply_matrix_vector<false>(
          member, set.schur_complements.get(patch), n, n, NumberPatch(1.0), b.data(), x.data());
        member.team_barrier();

        Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n), [&](unsigned int const i) {
          Kokkos::atomic_add(&dst[dofs[i]], Number(x(i)));
        });

        for(unsigned int k = set.backward_offsets(patch); k < set.backward_offsets(patch + 1); ++k)
        {
          unsigned int const product = set.backward_products(k);
          unsigned int const first   = set.backward_values(product);
          unsigned int const size    = block_sizes.n_columns(set.backward_blocks(product));
          Kokkos::parallel_for(Kokkos::TeamVectorRange(member, size), [&](unsigned int const i) {
            Kokkos::atomic_add(&sums(first + i), x(set.backward_positions(k) + i));
          });
        }
      });
  }

  /**
   * x_I = A_II^{-1} (b_I - A_IR x_R), summed over all patches
   */
  void
  solve_eliminated_cells(Number * const dst, PatchSet const & set) const
  {
    auto const rhs        = eliminated_rhs;
    auto const first_dofs = first_dof_of_cell;
    auto const inverse    = cell_blocks;

    typedef typename ExecutionSpace::scratch_memory_space ScratchSpace;
    typedef Kokkos::View<NumberPatch *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ScratchValues;

    if(set.backward_blocks.extent(0) > 0)
    {
      auto policy = create_batched_policy(set.backward_blocks.extent(0));
      policy.set_scratch_size(0, Kokkos::PerTeam(ScratchValues::shmem_size(max_cell_size)));
      typedef typename decltype(policy)::member_type Member;

      auto const blocks = coupling_blocks;
      auto const sums   = backward_buffer;
      Kokkos::parallel_for(
        "ExaDG::Portable::PatchPreconditioner::backward_products",
        policy,
        KOKKOS_LAMBDA(Member const & member) {
          unsigned int const m     = member.league_rank();
          unsigned int const block = set.backward_blocks(m);
          unsigned int const n     = blocks.n_rows(block);

          ScratchValues const result(member.team_scratch(0), n);
          multiply_matrix_vector<false>(member,
                                        blocks.get(block),
                                        n,
                                        blocks.n_columns(block),
                                        NumberPatch(1.0),
                                        sums.data() + set.backward_values(m),
                                        result.data());
          member.team_barrier();

          unsigned int const first = set.eliminated_values(set.backward_cells(m));
          Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n), [&](unsigned int const i) {
            Kokkos::atomic_add(&rhs(first + i), -result(i));
          });
        });
    }

    if(set.eliminated_cells.extent(0) > 0)
    {
      auto policy = create_batched_policy(set.eliminated_cells.extent(0));
      policy.set_scratch_size(0, Kokkos::PerTeam(ScratchValues::shmem_size(max_cell_size)));
      typedef typename decltype(policy)::member_type Member;

      Kokkos::parallel_for(
        "ExaDG::Portable::PatchPreconditioner::solve_eliminated_cells",
        policy,
        KOKKOS_LAMBDA(Member const & member) {
          unsigned int const m    = member.league_rank();
          unsigned int const cell = set.eliminated_cells(m);
          unsigned int const n    = inverse.n_rows(cell);

          ScratchValues const result(member.team_scratch(0), n);
          multiply_matrix_vector<false>(member,
                                        inverse.get(cell),
                                        n,
                                        n,
                                        NumberPatch(1.0),
                                        rhs.data() + set.eliminated_values(m),
                                        result.data());
          member.team_barrier();

          Kokkos::parallel_for(Kokkos::TeamVectorRange(member, n), [&](unsigned int const i) {
            Kokkos::atomic_add(&dst[first_dofs(cell) + i], Number(result(i)));
          });
        });
    }
    Kokkos::fence();
  }

private:
  /**
   * Returns the values of a vector including the ones of all ghost cells.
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

  std::shared_ptr<OperatorBase<Number>> underlying_operator;

  VertexPatchCombination const combination;

  Number scaling_factor = 1.0;

  // degrees of freedom of the locally owned and ghost cells
  std::shared_ptr<GroupPartitioner> partitioner;

  Indices      cell_sizes, first_dof_of_cell;
  unsigned int max_cell_size = 0;

  // inverse block of every cell (after update())
  DenseMatrices<NumberPatch> cell_blocks;

  // blocks of two cells with a common face, and the cells of the rows and columns
  DenseMatrices<NumberPatch> coupling_blocks;
  Indices                    row_cells, column_cells;

  // locally owned cells of every color, and the blocks whose columns belong to cells of this color
  std::vector<Indices> cells_of_color, diagonal_blocks_of_color, coupling_blocks_of_color;

  // one set for the additive method, one set per color for the multiplicative ones
  unsigned int          n_patch_colors = 1;
  std::vector<PatchSet> sets;

  mutable VectorType src_extended, dst_extended;
  mutable VectorType residual, correction;

  mutable Values eliminated_solution, eliminated_rhs, forward_buffer, backward_buffer;
};

} // namespace

template<int dim, typename Number>
std::shared_ptr<SmootherPreconditionerBase<Number>>
create_patch_preconditioner(std::shared_ptr<OperatorBase<Number>>   underlying_operator,
                            dealii::MatrixFree<dim, Number> const & matrix_free,
                            unsigned int const                      dof_index,
                            PreconditionerSmoother const            type,
                            VertexPatchData const &                 data)
{
  AssertThrow(type == PreconditionerSmoother::BlockJacobi or
                type == PreconditionerSmoother::AdditiveSchwarz or
                (type == PreconditionerSmoother::VertexPatch and
                 data.solver == VertexPatchSolver::Direct and
                 (data.combination == VertexPatchCombination::Additive or
                  data.ordering == VertexPatchOrdering::Hash)),
              dealii::ExcMessage("This preconditioner is not implemented on the device. Vertex "
                                 "patches need VertexPatchSolver::Direct and "
                                 "VertexPatchOrdering::Hash."));

  if(data.lu_precision == VertexPatchLUPrecision::Double)
    return std::make_shared<PatchPreconditioner<dim, Number, double>>(
      underlying_operator, matrix_free, dof_index, type, data);
  else if(data.lu_precision == VertexPatchLUPrecision::Float)
    return std::make_shared<PatchPreconditioner<dim, Number, float>>(
      underlying_operator, matrix_free, dof_index, type, data);
  else
    return std::make_shared<PatchPreconditioner<dim, Number, Number>>(
      underlying_operator, matrix_free, dof_index, type, data);
}

#define EXADG_INSTANTIATE_PATCH_PRECONDITIONER(dim, Number)                                 \
  template std::shared_ptr<SmootherPreconditionerBase<Number>> create_patch_preconditioner( \
    std::shared_ptr<OperatorBase<Number>>,                                                  \
    dealii::MatrixFree<dim, Number> const &,                                                \
    unsigned int const,                                                                     \
    PreconditionerSmoother const,                                                           \
    VertexPatchData const &);

EXADG_INSTANTIATE_PATCH_PRECONDITIONER(2, float)
EXADG_INSTANTIATE_PATCH_PRECONDITIONER(2, double)
EXADG_INSTANTIATE_PATCH_PRECONDITIONER(3, float)
EXADG_INSTANTIATE_PATCH_PRECONDITIONER(3, double)

} // namespace Portable
} // namespace ExaDG
