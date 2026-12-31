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

// ExaDG
#include <exadg/solvers_and_preconditioners/portable/batched_linear_algebra.h>
#include <exadg/solvers_and_preconditioners/portable/local_matrix_patch_preconditioner.h>
#include <exadg/solvers_and_preconditioners/portable/patch_preconditioner.h>
#include <exadg/solvers_and_preconditioners/portable/patch_preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/portable/woodbury_patch_preconditioner.h>
#include <exadg/utilities/profiler.h>

// C/C++
#include <algorithm>
#include <limits>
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
 * Patches with VertexPatchSolver::Direct, see create_patch_preconditioner().
 */
template<int dim, typename Number, typename NumberPatch>
class PatchPreconditioner : public PatchPreconditionerBase<dim, Number, NumberPatch>
{
public:
  typedef PatchPreconditionerBase<dim, Number, NumberPatch> Base;
  typedef typename Base::VectorType                         VectorType;
  typedef typename Base::Values                             Values;
  typedef typename Base::ExecutionSpace                     ExecutionSpace;

  PatchPreconditioner(std::shared_ptr<OperatorBase<Number>>   underlying_operator,
                      dealii::MatrixFree<dim, Number> const & matrix_free,
                      unsigned int const                      dof_index,
                      PreconditionerSmoother const            type,
                      VertexPatchData const &                 data)
    : Base(underlying_operator, matrix_free, dof_index, type, data, 1 /* conflict_hops */)
  {
    initialize(matrix_free.get_dof_handler(dof_index));
  }

  void
  update() final
  {
    ProfilerScope const scope("Update patches (GPU)");

    this->compute_blocks(
      *this->underlying_operator,
      [&](unsigned int const color, unsigned int const column, Number const * const values) {
        this->copy_columns(
          coupling_blocks, coupling_blocks_of_color[color], row_cells, column, values);
      });

    for(PatchSet const & set : sets)
      copy_blocks_to_patches(set);

    {
      ProfilerScope const scope_cells("Invert cells");
      invert_matrices(this->cell_blocks);
    }

    subtract_eliminated_blocks();

    {
      ProfilerScope const scope_patches("Invert Schur complements");
      for(PatchSet const & set : sets)
        invert_matrices(set.schur_complements);
    }
  }

private:
  typedef typename Base::CellIterator CellIterator;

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

  void
  initialize(dealii::DoFHandler<dim> const & dof_handler)
  {
    CellColoring<dim> const coloring(dof_handler.get_triangulation(),
                                     this->has_ghost_cells /* two_hops */);
    unsigned int const      n_colors = coloring.size();
    this->initialize_colors_of_cells(dof_handler, coloring);

    RankGroup const & group = this->partitioner->get_group();

    auto const get_index = [&](CellIterator const & cell) { return this->get_cell_index(cell); };

    // couplings between two cells of a patch
    std::map<std::pair<unsigned int, unsigned int>, unsigned int> pairs;
    std::vector<unsigned int>                                     pair_rows, pair_columns;
    std::vector<std::vector<unsigned int>>                        pairs_of_color(n_colors);
    {
      for(auto const & patch : this->patches.cells)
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
      copy_entries(rows, this->cell_sizes, row_cells);
      copy_entries(columns, this->cell_sizes, column_cells);
      coupling_blocks.reinit("coupling_blocks", rows, columns);
    }

    for(unsigned int color = 0; color < this->n_patch_colors; ++color)
      sets.push_back(create_set(this->patches.select(color), pairs, first_pair));
  }

  PatchSet
  create_set(std::vector<unsigned int> const &                                     selected,
             std::map<std::pair<unsigned int, unsigned int>, unsigned int> const & pairs,
             unsigned int const                                                    first_pair) const
  {
    RankGroup const & group = this->partitioner->get_group();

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
      std::vector<CellIterator> const & cells = this->patches.cells[p];
      unsigned int const                n     = cells.size();
      unsigned int const                patch = n_dofs.size();

      List cell_index(n), size(n);
      for(unsigned int c = 0; c < n; ++c)
      {
        cell_index[c] = this->get_cell_index(cells[c]);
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
            dofs.push_back(this->partitioner->get_index(i));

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
                this->cell_blocks,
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
   * Subtracts A_RI A_II^{-1} A_IR from the matrices of the patches, where `cell_blocks`
   * contains the inverse blocks.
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
      auto const inverse = this->cell_blocks;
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
   * y_I = A_II^{-1} b_I and A_RI y_I
   */
  void
  eliminate_cells(Number const * const src, PatchSet const & set) const
  {
    auto const y          = eliminated_solution;
    auto const rhs        = eliminated_rhs;
    auto const first_dofs = this->first_dof_of_cell;
    auto const inverse    = this->cell_blocks;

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
    auto const first_dofs = this->first_dof_of_cell;
    auto const inverse    = this->cell_blocks;

    typedef typename ExecutionSpace::scratch_memory_space ScratchSpace;
    typedef Kokkos::View<NumberPatch *, ScratchSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
      ScratchValues;

    if(set.backward_blocks.extent(0) > 0)
    {
      auto policy = create_batched_policy(set.backward_blocks.extent(0));
      policy.set_scratch_size(0, Kokkos::PerTeam(ScratchValues::shmem_size(this->max_cell_size)));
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
      policy.set_scratch_size(0, Kokkos::PerTeam(ScratchValues::shmem_size(this->max_cell_size)));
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
  void
  solve_patches(VectorType & dst, VectorType const & src, unsigned int const color) const final
  {
    PatchSet const & set = sets[color];

    Number const * const src_ptr = this->get_extended(src);
    Number * const       dst_ptr = this->begin_solution(dst).get_values();

    {
      ProfilerScope const scope("Eliminate cells");
      eliminate_cells(src_ptr, set);
    }
    {
      ProfilerScope const scope("Schur complements");
      solve_remaining_cells(dst_ptr, src_ptr, set);
    }
    solve_eliminated_cells(dst_ptr, set);

    this->finish_solution(dst);
  }

  // blocks of two cells with a common face, and the cells of the rows and columns
  DenseMatrices<NumberPatch> coupling_blocks;
  Indices                    row_cells, column_cells;

  // blocks whose columns belong to cells of this color
  std::vector<Indices> coupling_blocks_of_color;

  // one set for the additive method, one set per color for the multiplicative ones
  std::vector<PatchSet> sets;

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
                 (data.combination == VertexPatchCombination::Additive or
                  data.ordering == VertexPatchOrdering::Hash)),
              dealii::ExcMessage("This preconditioner is not implemented on the device. "
                                 "Multiplicative vertex patches need VertexPatchOrdering::Hash."));

  auto const augmented_operator =
    std::dynamic_pointer_cast<AugmentedOperator<dim, Number>>(underlying_operator);

  if(type == PreconditionerSmoother::VertexPatch and data.solver == VertexPatchSolver::Woodbury)
  {
    AssertThrow(augmented_operator != nullptr and data.woodbury_inner_iterations == 0,
                dealii::ExcMessage("VertexPatchSolver::Woodbury on the device needs an operator "
                                   "with a grad-div augmentation and does not support inner "
                                   "iterations."));

    // see VertexPatchLUPrecision for the default
    if(data.lu_precision == VertexPatchLUPrecision::Float)
      return std::make_shared<WoodburyPatchPreconditioner<dim, Number, float>>(augmented_operator,
                                                                               matrix_free,
                                                                               dof_index,
                                                                               data);
    else
      return std::make_shared<WoodburyPatchPreconditioner<dim, Number, double>>(augmented_operator,
                                                                                matrix_free,
                                                                                dof_index,
                                                                                data);
  }

  AssertThrow(type != PreconditionerSmoother::VertexPatch or
                data.solver == VertexPatchSolver::Direct,
              dealii::ExcMessage("Vertex patches on the device need VertexPatchSolver::Direct or "
                                 "VertexPatchSolver::Woodbury."));
  AssertThrow(augmented_operator == nullptr,
              dealii::ExcMessage("The matrices of the patches are not implemented on the device "
                                 "for the grad-div augmentation, which couples neighbors of "
                                 "neighbors. Use VertexPatchSolver::Woodbury."));

  bool const is_hdiv = matrix_free.get_dof_handler(dof_index).get_fe().conforming_space ==
                       dealii::FiniteElementData<dim>::Hdiv;

  auto const create = [&]<typename NumberPatch>(
                        NumberPatch const) -> std::shared_ptr<SmootherPreconditionerBase<Number>> {
    if(is_hdiv and type == PreconditionerSmoother::VertexPatch)
      return std::make_shared<LocalMatrixPatchPreconditioner<dim, Number, NumberPatch>>(
        underlying_operator, matrix_free, dof_index, data);
    else
      return std::make_shared<PatchPreconditioner<dim, Number, NumberPatch>>(
        underlying_operator, matrix_free, dof_index, type, data);
  };

  if(data.lu_precision == VertexPatchLUPrecision::Double)
    return create(double());
  else if(data.lu_precision == VertexPatchLUPrecision::Float)
    return create(float());
  else
    return create(Number());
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
