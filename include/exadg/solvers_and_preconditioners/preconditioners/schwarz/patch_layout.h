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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_LAYOUT_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_LAYOUT_H_

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/operators/finite_element.h>

namespace ExaDG
{
namespace Schwarz
{
/*
 * Returns the global degree of freedom indices of a cell of `dof_handler`
 * given by its triangulation level and index, using level degrees of freedom
 * if `on_level` is true.
 */
template<int dim>
void
get_dof_indices(dealii::DoFHandler<dim> const &                dof_handler,
                bool const                                     on_level,
                int const                                      tria_level,
                int const                                      tria_index,
                std::vector<dealii::types::global_dof_index> & dof_indices)
{
  if(on_level)
  {
    dof_indices.resize(dof_handler.get_fe().n_dofs_per_cell());
    typename dealii::DoFHandler<dim>::level_cell_iterator cell(&dof_handler.get_triangulation(),
                                                               tria_level,
                                                               tria_index,
                                                               &dof_handler);
    cell->get_mg_dof_indices(dof_indices);
  }
  else
  {
    typename dealii::DoFHandler<dim>::cell_iterator cell(&dof_handler.get_triangulation(),
                                                         tria_level,
                                                         tria_index,
                                                         &dof_handler);
    dof_indices.resize(cell->get_fe().n_dofs_per_cell());
    cell->get_dof_indices(dof_indices);
  }
}

/*
 * Sums values given per patch over all processes, see PatchLayout. The values
 * are stored for the local patches (owned and ghost entries of the patch
 * partitioner), with m values per patch.
 */
class PatchReduction
{
public:
  void
  reinit(std::shared_ptr<dealii::Utilities::MPI::Partitioner const> const & partitioner_in)
  {
    partitioner = partitioner_in;
    vectors.clear();
  }

  unsigned int
  n_local_patches() const
  {
    return partitioner->locally_owned_size() + partitioner->n_ghost_indices();
  }

  /*
   * On input, `values` holds the contributions of this process, on output
   * the sums over all processes, for all local patches.
   */
  void
  sum(std::vector<double> & values, unsigned int const m) const
  {
    AssertDimension(values.size(), n_local_patches() * m);

    dealii::LinearAlgebra::distributed::Vector<double> & vector = get_vector(m);

    for(unsigned int i = 0; i < values.size(); ++i)
      vector.local_element(i) = values[i];

    vector.compress(dealii::VectorOperation::add);
    vector.update_ghost_values();

    for(unsigned int i = 0; i < values.size(); ++i)
      values[i] = vector.local_element(i);

    vector.zero_out_ghost_values();
  }

  /*
   * Returns whether `flag` is true on all processes.
   */
  bool
  all(bool const flag) const
  {
    return dealii::Utilities::MPI::min(flag ? 1 : 0, partitioner->get_mpi_communicator()) == 1;
  }

  MPI_Comm
  get_mpi_communicator() const
  {
    return partitioner->get_mpi_communicator();
  }

private:
  dealii::LinearAlgebra::distributed::Vector<double> &
  get_vector(unsigned int const m) const
  {
    auto it = vectors.find(m);
    if(it == vectors.end())
    {
      // global index g * m + r for value r of patch g keeps the local
      // ordering of the patch partitioner
      auto const expand = [&](dealii::IndexSet const & set) {
        dealii::IndexSet expanded(set.size() * m);
        for(auto const g : set)
          expanded.add_range(g * m, (g + 1) * m);
        expanded.compress();
        return expanded;
      };

      auto const expanded_partitioner =
        std::make_shared<dealii::Utilities::MPI::Partitioner>(expand(
                                                                partitioner->locally_owned_range()),
                                                              expand(partitioner->ghost_indices()),
                                                              partitioner->get_mpi_communicator());

      it = vectors.emplace(m, dealii::LinearAlgebra::distributed::Vector<double>()).first;
      it->second.reinit(expanded_partitioner);
    }

    it->second = 0.0;
    return it->second;
  }

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;

  mutable std::map<unsigned int, dealii::LinearAlgebra::distributed::Vector<double>> vectors;
};

/*
 * Kinds of patches: a patch per cell (block Jacobi, overlapping for
 * continuous elements) or a patch per vertex (all cells sharing the vertex).
 */
enum class PatchType
{
  Cell,
  Vertex
};

/*
 * Copies of the degrees of freedom of a discontinuous element: each cell
 * holds one copy per patch containing the cell, copy i belonging to the patch
 * given by degree of freedom i of the patch element on the cell, see
 * PatchLayout. Across an interior face, copy i of the interior cell is
 * coupled to copy j of the exterior cell if both belong to the same patch.
 * All other copies only see their own side of the face, as the patch
 * operator has zero values outside the patch.
 *
 * This struct describes these couplings for one batch of interior faces.
 */
struct PatchFaceCoupling
{
  // pairs (copy index in interior cell, copy index in exterior cell)
  std::vector<std::array<unsigned int, 2>> coupled;

  // copies of the interior cell without a partner in the exterior cell
  std::vector<unsigned int> uncoupled_interior;

  // copies of the exterior cell without a partner in the interior cell
  std::vector<unsigned int> uncoupled_exterior;
};

/*
 * A cell of a patch, given by its triangulation level and index, and the
 * index of the copy of the cell that belongs to the patch.
 */
struct PatchCell
{
  int          tria_level;
  int          tria_index;
  unsigned int copy;
};

/*
 * Layout of the patches of an operator on a triangulation (or multigrid
 * level). The patches are numbered by the degrees of freedom of a patch
 * element on the same triangulation, which gives a numbering that is
 * consistent between processes:
 * - PatchType::Cell: constant discontinuous element, one patch per cell,
 * - PatchType::Vertex: linear continuous element, one patch per vertex,
 * of the reference cell of the mesh. A cell belongs to the patches of the
 * degrees of freedom of the patch element on the cell, i.e., n_copies = dofs
 * per cell of the patch element (vertex patches: number of vertices). On mixed
 * meshes, n_copies is the maximum over the types of cells, and mixed meshes
 * are only supported on active meshes and without the copies below.
 *
 * The layout provides
 * - the cells of the locally owned patches, see compute_patch_cells(), for
 *   any element,
 * - for discontinuous elements and if requested in reinit(), the copies of
 *   the degrees of freedom of the locally owned cells, one per patch
 *   containing the cell, and their couplings across interior faces, which
 *   define the matrix-free patch operator, see
 *   OperatorBase::apply_patch_operator(). The copies require conforming
 *   meshes without periodic faces (vertex patches).
 */
template<int dim, typename Number>
class PatchLayout
{
public:
  static unsigned int const n_lanes = dealii::VectorizedArray<Number>::size();

  void
  reinit(dealii::MatrixFree<dim, Number> const & matrix_free_in,
         unsigned int const                      dof_index_in,
         PatchType const                         type_in,
         bool const                              setup_copies = true)
  {
    matrix_free = &matrix_free_in;
    dof_index   = dof_index_in;
    type        = type_in;

    dealii::DoFHandler<dim> const & dof_handler = matrix_free->get_dof_handler(dof_index);
    auto const &                    tria        = dof_handler.get_triangulation();

    is_dg =
      dof_handler.get_fe().n_dofs_per_vertex() == 0 and dof_handler.get_fe().n_dofs_per_face() == 0;
    with_copies = is_dg and setup_copies;

    level    = matrix_free->get_mg_level();
    on_level = (level != dealii::numbers::invalid_unsigned_int);

    dofs_per_cell = dof_handler.get_fe().n_dofs_per_cell();

    bool const is_mixed = tria.is_mixed_mesh();
    AssertThrow(not is_mixed or not on_level,
                dealii::ExcMessage("Patches on the levels of a triangulation are not "
                                   "implemented for mixed meshes."));
    AssertThrow(not is_mixed or not with_copies,
                dealii::ExcMessage("The matrix-free vertex patch solvers (VertexPatchSolver::CG, "
                                   "VertexPatchSolver::GMRES, VertexPatchSolver::Multigrid) do "
                                   "not support mixed meshes."));

    ElementType const element_type = is_mixed ? ElementType::Mixed :
                                     tria.all_reference_cells_are_simplex() ?
                                                ElementType::Simplex :
                                                ElementType::Hypercube;

    fe_patch = create_finite_element<dim>(element_type,
                                          type == PatchType::Cell /* is_dg */,
                                          1 /* n_components */,
                                          type == PatchType::Cell ? 0 : 1 /* degree */);

    n_copies = fe_patch->max_dofs_per_cell();

    dof_handler_patches.reinit(tria);
    distribute_dofs(dof_handler_patches, *fe_patch);
    if(on_level)
      dof_handler_patches.distribute_mg_dofs();

    // cells: triangulation level/index, first local DG index, patches
    n_cells = matrix_free->n_cell_batches() * n_lanes;
    cell_level_index.assign(n_cells, {-1, -1});
    cell_dof_start.assign(n_cells, dealii::numbers::invalid_unsigned_int);
    cell_patch_dofs.assign(n_cells * n_copies, dealii::numbers::invalid_dof_index);

    auto const & dg_partitioner = matrix_free->get_vector_partitioner(dof_index);

    std::vector<dealii::types::global_dof_index> dof_indices, patch_indices;
    for(unsigned int batch = 0; batch < matrix_free->n_cell_batches(); ++batch)
    {
      for(unsigned int lane = 0; lane < matrix_free->n_active_entries_per_cell_batch(batch); ++lane)
      {
        auto const         cell_it = matrix_free->get_cell_iterator(batch, lane, dof_index);
        unsigned int const cell    = batch * n_lanes + lane;

        cell_level_index[cell] = {cell_it->level(), cell_it->index()};

        if(with_copies)
        {
          get_dof_indices(dof_handler, on_level, cell_it->level(), cell_it->index(), dof_indices);
          for(unsigned int i = 1; i < dof_indices.size(); ++i)
            AssertThrow(dof_indices[i] == dof_indices[0] + i,
                        dealii::ExcMessage("Degrees of freedom of a cell are not contiguous."));
          cell_dof_start[cell] = dg_partitioner->global_to_local(dof_indices[0]);
        }

        get_dof_indices(
          dof_handler_patches, on_level, cell_it->level(), cell_it->index(), patch_indices);
        for(unsigned int i = 0; i < patch_indices.size(); ++i)
          cell_patch_dofs[cell * n_copies + i] = patch_indices[i];
      }
    }

    // patch partitioner: owned patches and patches of owned cells
    dealii::IndexSet const & owned_patches = get_owned_patches();

    dealii::IndexSet ghost_patches(owned_patches.size());
    {
      std::vector<dealii::types::global_dof_index> ghosts;
      for(auto const p : cell_patch_dofs)
        if(p != dealii::numbers::invalid_dof_index and not owned_patches.is_element(p))
          ghosts.push_back(p);
      std::sort(ghosts.begin(), ghosts.end());
      ghosts.erase(std::unique(ghosts.begin(), ghosts.end()), ghosts.end());
      ghost_patches.add_indices(ghosts.begin(), ghosts.end());
      ghost_patches.compress();
    }

    patch_partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(owned_patches,
                                                            ghost_patches,
                                                            dof_handler.get_mpi_communicator());

    reduction.reinit(patch_partitioner);

    cell_patch.assign(n_cells * n_copies, dealii::numbers::invalid_unsigned_int);
    for(unsigned int i = 0; i < cell_patch_dofs.size(); ++i)
      if(cell_patch_dofs[i] != dealii::numbers::invalid_dof_index)
        cell_patch[i] = patch_partitioner->global_to_local(cell_patch_dofs[i]);

    face_couplings.clear();
    face_coupling_is_uniform.clear();
    face_couplings_lanes.clear();
    if(with_copies)
      setup_face_couplings();
  }

  dealii::MatrixFree<dim, Number> const &
  get_matrix_free() const
  {
    return *matrix_free;
  }

  unsigned int
  get_dof_index() const
  {
    return dof_index;
  }

  /*
   * Whether the layout provides the copies of the degrees of freedom and
   * their face couplings, i.e., whether the element is discontinuous and
   * the copies were requested in reinit().
   */
  bool
  has_copies() const
  {
    return with_copies;
  }

  bool
  is_cell_valid(unsigned int const cell) const
  {
    return cell_level_index[cell].first >= 0;
  }

  /*
   * Returns the cells (locally owned or ghost) of each locally owned patch,
   * in the order of the locally owned range of the patch partitioner. A
   * patch is owned by the process that owns its degree of freedom of the
   * patch element. This requires the ghost layer to contain all cells that
   * share a vertex with a locally owned cell, which is the case for deal.II's
   * distributed triangulations.
   */
  std::vector<std::vector<PatchCell>>
  compute_patch_cells() const
  {
    dealii::IndexSet const & owned_patches = get_owned_patches();

    std::vector<std::vector<PatchCell>> patch_cells(owned_patches.n_elements());

    std::vector<dealii::types::global_dof_index> patch_indices;

    auto const add_cell = [&](auto const & cell) {
      patch_indices.resize(on_level ? n_copies : cell->get_fe().n_dofs_per_cell());
      if(on_level)
        cell->get_mg_dof_indices(patch_indices);
      else
        cell->get_dof_indices(patch_indices);

      for(unsigned int i = 0; i < patch_indices.size(); ++i)
        if(owned_patches.is_element(patch_indices[i]))
          patch_cells[owned_patches.index_within_set(patch_indices[i])].push_back(
            {cell->level(), cell->index(), i});
    };

    if(on_level)
    {
      for(auto const & cell : dof_handler_patches.mg_cell_iterators_on_level(level))
        if(cell->is_locally_owned_on_level() or cell->is_ghost_on_level())
          add_cell(cell);
    }
    else
    {
      for(auto const & cell : dof_handler_patches.active_cell_iterators())
        if(cell->is_locally_owned() or cell->is_ghost())
          add_cell(cell);
    }

    return patch_cells;
  }

  /*
   * For H(div)-conforming vertex patches on locally refined meshes, extends
   * each coarse vertex patch with fine cells whose Q1/P1 patch vertices are
   * hanging-constrained to the coarse patch vertex so coarse parent faces
   * inside the macro-star are completely covered by their subface children.
   */
  std::vector<std::vector<PatchCell>>
  compute_hdiv_augmented_patch_cells() const
  {
    auto         patch_cells = compute_patch_cells();
    auto const & tria        = dof_handler_patches.get_triangulation();
    if(on_level or type != PatchType::Vertex or not tria.has_hanging_nodes())
      return patch_cells;

    dealii::IndexSet const & owned_patches = get_owned_patches();
    dealii::IndexSet const   relevant_patches =
      dealii::DoFTools::extract_locally_relevant_dofs(dof_handler_patches);

    dealii::AffineConstraints<double> patch_constraints;
    patch_constraints.reinit(owned_patches, relevant_patches);
    dealii::DoFTools::make_hanging_node_constraints(dof_handler_patches, patch_constraints);
    patch_constraints.close();

    std::vector<std::set<std::pair<int, int>>> existing(patch_cells.size());
    for(unsigned int p = 0; p < patch_cells.size(); ++p)
      for(auto const & pc : patch_cells[p])
        existing[p].insert({pc.tria_level, pc.tria_index});

    std::vector<dealii::types::global_dof_index> patch_indices(n_copies);
    for(auto const & cell : dof_handler_patches.active_cell_iterators())
    {
      if(not(cell->is_locally_owned() or cell->is_ghost()))
        continue;

      cell->get_dof_indices(patch_indices);
      for(unsigned int i = 0; i < n_copies; ++i)
      {
        auto const gp = patch_indices[i];
        if(not patch_constraints.is_constrained(gp))
          continue;

        auto const * entries = patch_constraints.get_constraint_entries(gp);
        if(entries == nullptr)
          continue;

        for(auto const & [master_patch, weight] : *entries)
        {
          if(std::abs(weight) <= 1.e-12 or not owned_patches.is_element(master_patch))
            continue;

          unsigned int const local_p = owned_patches.index_within_set(master_patch);
          if(existing[local_p].insert({cell->level(), cell->index()}).second)
            patch_cells[local_p].push_back({cell->level(), cell->index(), i});
        }
      }
    }

    return patch_cells;
  }

  // matrix-free object and degrees of freedom of the operator
  dealii::MatrixFree<dim, Number> const * matrix_free   = nullptr;
  unsigned int                            dof_index     = 0;
  unsigned int                            dofs_per_cell = 0;
  bool                                    is_dg         = false;
  bool                                    with_copies   = false;

  PatchType type = PatchType::Vertex;

  // number of patches containing a cell = dofs per cell of the patch element
  unsigned int n_copies = 0;

  // multigrid level of the matrix-free object (or invalid_unsigned_int)
  unsigned int level    = dealii::numbers::invalid_unsigned_int;
  bool         on_level = false;

  // patch element and its global numbering of the patches
  std::shared_ptr<dealii::hp::FECollection<dim>> fe_patch;
  dealii::DoFHandler<dim>                        dof_handler_patches;

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> patch_partitioner;

  PatchReduction reduction;

  // cells are numbered as `batch * n_lanes + lane` (matrix-free numbering)
  unsigned int n_cells = 0;

  // triangulation level and index of each locally owned cell
  std::vector<std::pair<int, int>> cell_level_index;

  // local index of the first DG degree of freedom of each cell (copies only)
  std::vector<unsigned int> cell_dof_start;

  // global patch numbers (dofs of dof_handler_patches), cell * n_copies + i
  std::vector<dealii::types::global_dof_index> cell_patch_dofs;

  // local patch index of copy i of each cell, cell * n_copies + i
  std::vector<unsigned int> cell_patch;

  // couplings of the copies across each batch of interior faces (copies
  // only); face_couplings holds lane 0 for uniform batches while
  // face_couplings_lanes holds per-lane couplings for mixed/hanging batches
  std::vector<PatchFaceCoupling>                      face_couplings;
  std::vector<bool>                                   face_coupling_is_uniform;
  std::vector<std::array<PatchFaceCoupling, n_lanes>> face_couplings_lanes;

private:
  dealii::IndexSet const &
  get_owned_patches() const
  {
    return on_level ? dof_handler_patches.locally_owned_mg_dofs(level) :
                      dof_handler_patches.locally_owned_dofs();
  }

  void
  setup_face_couplings()
  {
    unsigned int const n_inner_faces = matrix_free->n_inner_face_batches();

    face_couplings.resize(n_inner_faces);
    face_coupling_is_uniform.assign(n_inner_faces, true);
    face_couplings_lanes.resize(n_inner_faces);

    std::vector<dealii::types::global_dof_index> patches_m, patches_p;
    for(unsigned int face = 0; face < n_inner_faces; ++face)
    {
      for(unsigned int lane = 0; lane < matrix_free->n_active_entries_per_face_batch(face); ++lane)
      {
        auto const [cell_m, face_m] = matrix_free->get_face_iterator(face, lane, true, dof_index);
        auto const [cell_p, face_p] = matrix_free->get_face_iterator(face, lane, false, dof_index);

        AssertThrow(matrix_free->get_face_info(face).cells_interior[lane] < n_cells,
                    dealii::ExcMessage("The interior cell of a face batch is not locally owned."));

        // cell patches couple no copies, so periodic faces are not a problem
        AssertThrow(type == PatchType::Cell or not cell_m->has_periodic_neighbor(face_m),
                    dealii::ExcMessage(
                      "The matrix-free vertex patch solvers (VertexPatchSolver::CG, "
                      "VertexPatchSolver::GMRES, VertexPatchSolver::Multigrid) do not support "
                      "periodic boundary conditions. Use VertexPatchSolver::Direct."));

        (void)face_p;

        get_dof_indices(dof_handler_patches, on_level, cell_m->level(), cell_m->index(), patches_m);
        get_dof_indices(dof_handler_patches, on_level, cell_p->level(), cell_p->index(), patches_p);

        PatchFaceCoupling coupling;
        std::vector<bool> exterior_coupled(n_copies, false);
        for(unsigned int i = 0; i < n_copies; ++i)
        {
          unsigned int const j =
            std::find(patches_p.begin(), patches_p.end(), patches_m[i]) - patches_p.begin();

          if(j < n_copies)
          {
            coupling.coupled.push_back({{i, j}});
            exterior_coupled[j] = true;
          }
          else
          {
            coupling.uncoupled_interior.push_back(i);
          }
        }

        for(unsigned int j = 0; j < n_copies; ++j)
          if(not exterior_coupled[j])
            coupling.uncoupled_exterior.push_back(j);

        face_couplings_lanes[face][lane] = coupling;
        if(lane == 0)
        {
          face_couplings[face] = std::move(coupling);
        }
        else if(face_couplings_lanes[face][lane].coupled != face_couplings[face].coupled or
                face_couplings_lanes[face][lane].uncoupled_interior !=
                  face_couplings[face].uncoupled_interior or
                face_couplings_lanes[face][lane].uncoupled_exterior !=
                  face_couplings[face].uncoupled_exterior)
        {
          face_coupling_is_uniform[face] = false;
        }
      }
    }
  }
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_LAYOUT_H_ */
