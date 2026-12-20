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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_COLORING_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_COLORING_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/base/tensor.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/grid/cell_id.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>

namespace ExaDG
{
namespace Schwarz
{
/*
 * Coloring of the vertex patches of a PatchLayout for multiplicative Schwarz
 * methods. Two patches P and Q conflict if R_P A R_Q^T can be nonzero:
 * - discontinuous elements and elements without degrees of freedom on
 *   vertices (H(div) conforming elements, whose patch degrees of freedom
 *   are supported on the cells of the patch): a cell of P is equal to a
 *   cell of Q or shares a face with it (operators with face integrals),
 * - continuous elements: there is a cell that shares a vertex with a cell of
 *   P and with a cell of Q (operators with cell integrals only).
 * Conflicting patches have different colors, so solving all patches of a
 * color at once is the same as solving them one after the other.
 *
 * The colors are computed in parallel in rounds. In each round, the patches
 * with the largest priority among their uncolored conflicting patches take
 * the smallest possible color. The priorities are hash values of the cell
 * ids, such that the colors do not depend on the partitioning.
 *
 * Optionally, the colors follow a velocity given at the vertices, see
 * compute_downwind_colors().
 *
 * Requires conforming meshes without periodic faces.
 */
template<int dim>
class PatchColoring
{
public:
  /*
   * Sets up the conflicts of the patches. Call one of the functions
   * compute_colors() or compute_downwind_colors() afterwards.
   *
   * For elements without degrees of freedom on vertices, `conflict_hops` is
   * the face-graph distance up to which two cells are coupled by the operator
   * (1: shared face, standard DG operators; 2: two face hops, e.g., operators
   * containing B^T M_p^{-1} B for discontinuous elements).
   */
  template<typename Number>
  void
  reinit(PatchLayout<dim, Number> const & layout, unsigned int const conflict_hops = 1)
  {
    auto const & tria = layout.dof_handler_patches.get_triangulation();

    AssertThrow(layout.type == PatchType::Vertex,
                dealii::ExcMessage("The coloring is only implemented for vertex patches."));
    AssertThrow(tria.get_periodic_face_map().empty(),
                dealii::ExcMessage("The coloring requires meshes without periodic faces."));

    layout_partitioner = layout.patch_partitioner;
    n_owned_patches    = layout_partitioner->locally_owned_size();

    setup_conflicts(layout, conflict_hops);
    setup_vertices_and_priorities(layout);

    colors.clear();
    n_colors = 0;
  }

  /*
   * Computes colors without a preferred direction.
   */
  void
  compute_colors()
  {
    std::fill(upwind_weights.begin(), upwind_weights.end(), 0.0);
    color_patches();
  }

  /*
   * Computes colors that increase in the direction of the flow: if patch Q
   * is upwind of the conflicting patch P, the color of Q is smaller than the
   * color of P. Q is upwind of P if
   *
   *   b * (x_P - x_Q) > tolerance * |b| * |x_P - x_Q|
   *
   * with the vertices x_P, x_Q and the average b of the velocities at both
   * vertices. This is not possible for all pairs of patches if the flow has
   * closed streamlines, see n_violated_conflicts().
   *
   * `velocity` contains the velocity at the vertex of each locally owned
   * patch, see get_vertices() for the order.
   */
  void
  compute_downwind_colors(std::vector<dealii::Tensor<1, dim>> const & velocity,
                          double const                                tolerance = 1.e-10)
  {
    AssertDimension(velocity.size(), n_owned_patches);

    std::vector<dealii::Tensor<1, dim>> const b = exchange(velocity);

    for(unsigned int p = 0; p < n_owned_patches; ++p)
    {
      for(unsigned int c = conflict_start[p]; c < conflict_start[p + 1]; ++c)
      {
        unsigned int const q = conflicts[c];

        dealii::Tensor<1, dim> const b_pq      = 0.5 * (b[p] + b[q]);
        dealii::Tensor<1, dim> const direction = vertices[p] - vertices[q];

        double const weight = b_pq * direction;
        upwind_weights[c]   = (weight > tolerance * b_pq.norm() * direction.norm()) ? weight : 0.0;
      }
    }

    color_patches();
  }

  /*
   * Returns the vertices of the locally owned patches, in the order of the
   * locally owned range of PatchLayout::patch_partitioner.
   */
  std::vector<dealii::Tensor<1, dim>>
  get_vertices() const
  {
    return {vertices.begin(), vertices.begin() + n_owned_patches};
  }

  /*
   * Returns the number of colors (of all processes).
   */
  unsigned int
  get_n_colors() const
  {
    return n_colors;
  }

  /*
   * Returns the color of each local patch (owned and ghost entries of
   * PatchLayout::patch_partitioner), i.e., the indices are the ones of
   * PatchLayout::cell_patch.
   */
  std::vector<unsigned int> const &
  get_colors() const
  {
    return colors;
  }

  /*
   * Returns the number of pairs of conflicting patches for which the color
   * of the upwind patch is larger than the color of the downwind patch.
   */
  dealii::types::global_dof_index
  n_violated_conflicts() const
  {
    dealii::types::global_dof_index n = 0;
    for(unsigned int p = 0; p < n_owned_patches; ++p)
      for(unsigned int c = conflict_start[p]; c < conflict_start[p + 1]; ++c)
        if(upwind_weights[c] > 0.0 and color.local_element(conflicts[c]) > color.local_element(p))
          ++n;

    return dealii::Utilities::MPI::sum(n, partitioner->get_mpi_communicator());
  }

private:
  typedef dealii::types::global_dof_index                    PatchIndex;
  typedef dealii::LinearAlgebra::distributed::Vector<double> VectorType;

  template<typename Number>
  void
  setup_conflicts(PatchLayout<dim, Number> const & layout, unsigned int const conflict_hops)
  {
    // conflicts seen from the locally owned cells
    std::map<PatchIndex, std::set<PatchIndex>> conflicts_of_patch;

    auto const add_conflicts = [&](auto const & patches_1, auto const & patches_2) {
      for(PatchIndex const p : patches_1)
      {
        for(PatchIndex const q : patches_2)
        {
          if(p != q)
          {
            conflicts_of_patch[p].insert(q);
            conflicts_of_patch[q].insert(p);
          }
        }
      }
    };

    bool const without_vertex_dofs = layout.get_matrix_free()
                                       .get_dof_handler(layout.get_dof_index())
                                       .get_fe()
                                       .n_dofs_per_vertex() == 0;

    auto const &                      tria = layout.dof_handler_patches.get_triangulation();
    dealii::AffineConstraints<double> patch_hanging_constraints;
    bool const                        augment_with_hanging_masters =
      (not layout.is_dg) and (not layout.on_level) and tria.has_hanging_nodes();
    if(augment_with_hanging_masters)
    {
      patch_hanging_constraints.reinit(layout.dof_handler_patches.locally_owned_dofs(),
                                       dealii::DoFTools::extract_locally_relevant_dofs(
                                         layout.dof_handler_patches));
      dealii::DoFTools::make_hanging_node_constraints(layout.dof_handler_patches,
                                                      patch_hanging_constraints);
      patch_hanging_constraints.close();
    }

    auto const get_effective_patches = [&](auto const & cell, std::vector<PatchIndex> & out) {
      get_patches(layout, cell, out);
      if(not augment_with_hanging_masters)
        return;

      std::size_t const base_n = out.size();
      for(std::size_t k = 0; k < base_n; ++k)
      {
        PatchIndex const gp = out[k];
        if(not patch_hanging_constraints.is_constrained(gp))
          continue;
        auto const * entries = patch_hanging_constraints.get_constraint_entries(gp);
        if(entries == nullptr)
          continue;
        for(auto const & [master_p, w] : *entries)
          if(std::abs(w) > 1.e-12)
            out.push_back(master_p);
      }
      std::sort(out.begin(), out.end());
      out.erase(std::unique(out.begin(), out.end()), out.end());
    };

    auto const for_each_face_neighbor = [&](auto const & cell, auto const & fn) {
      for(unsigned int const f : cell->face_indices())
      {
        if(cell->at_boundary(f))
          continue;

        if(not layout.on_level and cell->face(f)->has_children())
        {
          for(unsigned int sf = 0; sf < cell->face(f)->n_children(); ++sf)
          {
            auto const sub_nbr = cell->neighbor_child_on_subface(f, sf);
            if(not sub_nbr->is_artificial())
              fn(sub_nbr);
          }
        }
        else
        {
          auto const nbr = cell->neighbor(f);
          if(layout.on_level)
          {
            if(nbr->level() == cell->level() and
               nbr->level_subdomain_id() != dealii::numbers::artificial_subdomain_id)
              fn(nbr);
          }
          else if(not nbr->is_artificial())
          {
            fn(nbr);
          }
        }
      }
    };

    if(layout.is_dg or without_vertex_dofs)
    {
      AssertThrow(conflict_hops == 1 or conflict_hops == 2,
                  dealii::ExcMessage("The coloring requires conflict_hops = 1 or 2."));

      if(conflict_hops == 1)
      {
        std::vector<PatchIndex> patches, patches_neighbor;
        for_each_cell(layout, [&](auto const & cell, bool const is_owned) {
          if(not is_owned)
            return;

          get_effective_patches(cell, patches);
          add_conflicts(patches, patches);

          for_each_face_neighbor(cell, [&](auto const & nbr) {
            get_effective_patches(nbr, patches_neighbor);
            add_conflicts(patches, patches_neighbor);
          });
        });
      }
      else
      {
        std::vector<PatchIndex> patches, clique_patches;
        for_each_cell(layout, [&](auto const & cell, bool const is_owned) {
          if(not is_owned)
            return;

          clique_patches.clear();
          get_effective_patches(cell, patches);
          clique_patches.insert(clique_patches.end(), patches.begin(), patches.end());

          for_each_face_neighbor(cell, [&](auto const & nbr) {
            get_effective_patches(nbr, patches);
            clique_patches.insert(clique_patches.end(), patches.begin(), patches.end());
          });

          std::sort(clique_patches.begin(), clique_patches.end());
          clique_patches.erase(std::unique(clique_patches.begin(), clique_patches.end()),
                               clique_patches.end());
          add_conflicts(clique_patches, clique_patches);
        });
      }
    }
    else
    {
      AssertThrow(conflict_hops == 1,
                  dealii::ExcMessage("conflict_hops > 1 is only implemented for discontinuous "
                                     "elements."));

      // patches of the cells around each vertex
      std::map<PatchIndex, std::set<PatchIndex>> patches_around_vertex;
      std::vector<PatchIndex>                    patches;
      for_each_cell(layout, [&](auto const & cell, bool const) {
        get_effective_patches(cell, patches);
        for(PatchIndex const p : patches)
          patches_around_vertex[p].insert(patches.begin(), patches.end());
      });

      for_each_cell(layout, [&](auto const & cell, bool const is_owned) {
        if(not is_owned)
          return;

        get_effective_patches(cell, patches);
        std::set<PatchIndex> coupled;
        for(PatchIndex const p : patches)
          coupled.insert(patches_around_vertex[p].begin(), patches_around_vertex[p].end());
        add_conflicts(coupled, coupled);
      });
    }

    // send the conflicts of patches of other processes to their owners
    MPI_Comm const           comm  = layout_partitioner->get_mpi_communicator();
    dealii::IndexSet const & owned = layout_partitioner->locally_owned_range();
    {
      dealii::IndexSet not_owned(owned.size());
      for(auto const & [p, q] : conflicts_of_patch)
        if(not owned.is_element(p))
          not_owned.add_index(p);
      not_owned.compress();

      std::vector<unsigned int> const owners =
        dealii::Utilities::MPI::compute_index_owner(owned, not_owned, comm);

      std::map<unsigned int, std::vector<std::pair<PatchIndex, PatchIndex>>> send;
      for(unsigned int i = 0; i < owners.size(); ++i)
      {
        PatchIndex const p = not_owned.nth_index_in_set(i);
        for(PatchIndex const q : conflicts_of_patch[p])
          send[owners[i]].emplace_back(p, q);
        conflicts_of_patch.erase(p);
      }

      for(auto const & [rank, pairs] : dealii::Utilities::MPI::some_to_some(comm, send))
        for(auto const & [p, q] : pairs)
          conflicts_of_patch[p].insert(q);
    }

    dealii::IndexSet ghosts(owned.size());
    for(auto const & [p, conflicts_p] : conflicts_of_patch)
      ghosts.add_indices(conflicts_p.begin(), conflicts_p.end());
    ghosts.subtract_set(owned);

    partitioner = std::make_shared<dealii::Utilities::MPI::Partitioner>(owned, ghosts, comm);

    conflict_start.assign(1, 0);
    conflicts.clear();
    for(unsigned int p = 0; p < n_owned_patches; ++p)
    {
      for(PatchIndex const q : conflicts_of_patch[partitioner->local_to_global(p)])
        conflicts.push_back(partitioner->global_to_local(q));
      conflict_start.push_back(conflicts.size());
    }
    upwind_weights.assign(conflicts.size(), 0.0);

    color.reinit(partitioner);
    candidate.reinit(partitioner);
  }

  template<typename Number>
  void
  setup_vertices_and_priorities(PatchLayout<dim, Number> const & layout)
  {
    auto const & tria = layout.dof_handler_patches.get_triangulation();

    std::vector<std::vector<PatchCell>> const patch_cells = layout.compute_patch_cells();

    std::vector<dealii::Tensor<1, dim>> owned_vertices(n_owned_patches);
    priorities.resize(n_owned_patches);
    for(unsigned int p = 0; p < n_owned_patches; ++p)
    {
      // the sum does not depend on the order of the cells
      std::uint64_t hash_patch = 0;
      for(PatchCell const & patch_cell : patch_cells[p])
      {
        typename dealii::Triangulation<dim>::cell_iterator const cell(&tria,
                                                                      patch_cell.tria_level,
                                                                      patch_cell.tria_index);

        std::uint64_t hash_cell = hash(patch_cell.copy);
        for(unsigned int const i : cell->id().template to_binary<dim>())
          hash_cell = hash(hash_cell + i);
        hash_patch += hash(hash_cell);

        owned_vertices[p] = cell->vertex(patch_cell.copy);
      }

      // integers up to 2^53 are exact in double precision
      priorities[p] = double(hash(hash_patch) >> 11);
    }

    vertices = exchange(owned_vertices);
  }

  /*
   * Calls `function(cell, is_owned)` for the locally owned and ghost cells
   * of the active mesh or multigrid level of the layout.
   */
  template<typename Number, typename Function>
  static void
  for_each_cell(PatchLayout<dim, Number> const & layout, Function const & function)
  {
    if(layout.on_level)
    {
      for(auto const & cell : layout.dof_handler_patches.mg_cell_iterators_on_level(layout.level))
        if(cell->is_locally_owned_on_level() or cell->is_ghost_on_level())
          function(cell, cell->is_locally_owned_on_level());
    }
    else
    {
      for(auto const & cell : layout.dof_handler_patches.active_cell_iterators())
        if(cell->is_locally_owned() or cell->is_ghost())
          function(cell, cell->is_locally_owned());
    }
  }

  template<typename Number, typename CellIterator>
  static void
  get_patches(PatchLayout<dim, Number> const & layout,
              CellIterator const &             cell,
              std::vector<PatchIndex> &        patches)
  {
    get_dof_indices(
      layout.dof_handler_patches, layout.on_level, cell->level(), cell->index(), patches);
  }

  /*
   * Mixes the bits of an integer (splitmix64).
   */
  static std::uint64_t
  hash(std::uint64_t x)
  {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  /*
   * Returns the values of the locally owned patches extended by the values
   * of the ghost patches.
   */
  std::vector<dealii::Tensor<1, dim>>
  exchange(std::vector<dealii::Tensor<1, dim>> const & owned_values) const
  {
    std::vector<dealii::Tensor<1, dim>> values(n_owned_patches + partitioner->n_ghost_indices());

    VectorType vector(partitioner);
    for(unsigned int d = 0; d < dim; ++d)
    {
      for(unsigned int p = 0; p < n_owned_patches; ++p)
        vector.local_element(p) = owned_values[p][d];
      vector.update_ghost_values();
      for(unsigned int p = 0; p < values.size(); ++p)
        values[p][d] = vector.local_element(p);
    }

    return values;
  }

  /*
   * Computes the colors for the given upwind_weights.
   */
  void
  color_patches()
  {
    MPI_Comm const comm = partitioner->get_mpi_communicator();

    // negative color: the patch is not colored yet
    color = -1.0;
    color.update_ghost_values();

    std::vector<unsigned int> uncolored(n_owned_patches);
    std::iota(uncolored.begin(), uncolored.end(), 0);

    std::vector<double> blocking(n_owned_patches);
    std::vector<bool>   color_is_used;

    while(true)
    {
      // a patch has to wait for its uncolored upwind patches
      double min_blocking = std::numeric_limits<double>::max();
      for(unsigned int const p : uncolored)
      {
        blocking[p] = 0.0;
        for(unsigned int c = conflict_start[p]; c < conflict_start[p + 1]; ++c)
          if(color.local_element(conflicts[c]) < 0.0)
            blocking[p] = std::max(blocking[p], upwind_weights[c]);
        min_blocking = std::min(min_blocking, blocking[p]);
      }
      min_blocking = dealii::Utilities::MPI::min(min_blocking, comm);

      if(min_blocking == std::numeric_limits<double>::max())
        break;

      // min_blocking > 0: all uncolored patches wait for each other, continue
      // with the weakest upwind coupling. Couplings that differ by less than
      // one percent count as equal, since the velocity is not exact: the
      // priorities decide, which do not depend on the partition.
      candidate = -1.0;
      for(unsigned int const p : uncolored)
        if(blocking[p] <= min_blocking * 1.01)
          candidate.local_element(p) = priorities[p];
      candidate.update_ghost_values();

      std::vector<unsigned int> still_uncolored;
      for(unsigned int const p : uncolored)
      {
        if(is_first_candidate(p))
          color.local_element(p) = find_color(p, color_is_used);
        else
          still_uncolored.push_back(p);
      }
      uncolored.swap(still_uncolored);

      color.update_ghost_values();
    }

    // colors of the patches of PatchLayout::patch_partitioner
    VectorType layout_color(layout_partitioner);
    layout_color.copy_locally_owned_data_from(color);
    layout_color.update_ghost_values();

    colors.resize(n_owned_patches + layout_partitioner->n_ghost_indices());
    for(unsigned int p = 0; p < colors.size(); ++p)
      colors[p] = static_cast<unsigned int>(layout_color.local_element(p));

    unsigned int const n_local_colors =
      colors.empty() ? 0 : *std::max_element(colors.begin(), colors.end()) + 1;
    n_colors = dealii::Utilities::MPI::max(n_local_colors, comm);
  }

  /*
   * Whether patch p is a candidate with the largest priority among the
   * conflicting candidates.
   */
  bool
  is_first_candidate(unsigned int const p) const
  {
    double const priority = candidate.local_element(p);
    if(priority < 0.0)
      return false;

    for(unsigned int c = conflict_start[p]; c < conflict_start[p + 1]; ++c)
    {
      unsigned int const q          = conflicts[c];
      double const       priority_q = candidate.local_element(q);
      if(priority_q > priority or (priority_q == priority and partitioner->local_to_global(q) >
                                                                partitioner->local_to_global(p)))
        return false;
    }

    return true;
  }

  /*
   * Returns the smallest color that is not used by the conflicting patches
   * and larger than the colors of the upwind patches.
   */
  unsigned int
  find_color(unsigned int const p, std::vector<bool> & color_is_used) const
  {
    unsigned int first_color = 0;
    for(unsigned int c = conflict_start[p]; c < conflict_start[p + 1]; ++c)
      if(upwind_weights[c] > 0.0 and color.local_element(conflicts[c]) >= 0.0)
        first_color =
          std::max(first_color, static_cast<unsigned int>(color.local_element(conflicts[c])) + 1);

    // one of the next n_conflicts + 1 colors is free
    unsigned int const n_conflicts = conflict_start[p + 1] - conflict_start[p];
    color_is_used.assign(n_conflicts + 1, false);
    for(unsigned int c = conflict_start[p]; c < conflict_start[p + 1]; ++c)
    {
      double const color_q = color.local_element(conflicts[c]);
      if(color_q >= first_color and color_q <= first_color + n_conflicts)
        color_is_used[static_cast<unsigned int>(color_q) - first_color] = true;
    }

    return first_color +
           (std::find(color_is_used.begin(), color_is_used.end(), false) - color_is_used.begin());
  }

  // partitioner of the PatchLayout
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> layout_partitioner;

  // locally owned patches and their conflicting patches as ghosts
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;

  unsigned int n_owned_patches = 0;

  // conflicting patches of owned patch p (local indices of `partitioner`):
  // entries conflict_start[p], ..., conflict_start[p + 1] - 1 of conflicts
  std::vector<unsigned int> conflict_start;
  std::vector<unsigned int> conflicts;

  // for each entry of conflicts: positive if the conflicting patch is upwind
  std::vector<double> upwind_weights;

  // vertices of the local patches of `partitioner`
  std::vector<dealii::Tensor<1, dim>> vertices;

  std::vector<double> priorities;

  VectorType color, candidate;

  std::vector<unsigned int> colors;
  unsigned int              n_colors = 0;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_COLORING_H_ */
