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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_TOPOLOGY_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_TOPOLOGY_H_

// C/C++
#include <map>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/operators/vertex_patch_face_coupling.h>

namespace ExaDG
{
namespace VertexPatch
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
  dof_indices.resize(dof_handler.get_fe().n_dofs_per_cell());

  if(on_level)
  {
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
    cell->get_dof_indices(dof_indices);
  }
}

/*
 * Sums values given per patch over all processes, see Topology. The values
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
 * Topology of the vertex patches of a discontinuous Galerkin operator: each
 * cell holds one copy of its degrees of freedom per vertex, copy i belonging
 * to the patch around vertex i of the cell. The patches are numbered by the
 * degrees of freedom of a linear continuous element on the same
 * triangulation (or multigrid level), which gives a numbering that is
 * consistent between processes.
 */
template<int dim, typename Number>
class Topology
{
public:
  static unsigned int const n_vertices = 1 << dim;

  static unsigned int const n_lanes = dealii::VectorizedArray<Number>::size();

  void
  reinit(dealii::MatrixFree<dim, Number> const & matrix_free_in, unsigned int const dof_index_in)
  {
    matrix_free = &matrix_free_in;
    dof_index   = dof_index_in;

    dealii::DoFHandler<dim> const & dof_handler = matrix_free->get_dof_handler(dof_index);
    auto const &                    tria        = dof_handler.get_triangulation();

    AssertThrow(tria.all_reference_cells_are_hyper_cube(),
                dealii::ExcMessage("Vertex patches are only implemented for hypercube cells."));
    AssertThrow(dof_handler.get_fe().n_dofs_per_vertex() == 0 and
                  dof_handler.get_fe().n_dofs_per_face() == 0,
                dealii::ExcMessage("Matrix-free vertex patch solvers are only implemented for "
                                   "discontinuous elements."));

    level    = matrix_free->get_mg_level();
    on_level = (level != dealii::numbers::invalid_unsigned_int);

    dofs_per_cell = dof_handler.get_fe().n_dofs_per_cell();

    // linear continuous element numbering the vertices (= patches)
    dof_handler_vertices.reinit(tria);
    dof_handler_vertices.distribute_dofs(dealii::FE_Q<dim>(1));
    if(on_level)
      dof_handler_vertices.distribute_mg_dofs();

    // cells: triangulation level/index, first local DG index, patches
    n_cells = matrix_free->n_cell_batches() * n_lanes;
    cell_level_index.assign(n_cells, {-1, -1});
    cell_dof_start.assign(n_cells, dealii::numbers::invalid_unsigned_int);
    cell_vertex_dofs.assign(n_cells * n_vertices, dealii::numbers::invalid_dof_index);

    auto const & dg_partitioner = matrix_free->get_vector_partitioner(dof_index);

    std::vector<dealii::types::global_dof_index> dof_indices, vertex_indices;
    for(unsigned int batch = 0; batch < matrix_free->n_cell_batches(); ++batch)
    {
      for(unsigned int lane = 0; lane < matrix_free->n_active_entries_per_cell_batch(batch); ++lane)
      {
        auto const         cell_it = matrix_free->get_cell_iterator(batch, lane, dof_index);
        unsigned int const cell    = batch * n_lanes + lane;

        cell_level_index[cell] = {cell_it->level(), cell_it->index()};

        get_dof_indices(dof_handler, on_level, cell_it->level(), cell_it->index(), dof_indices);
        for(unsigned int i = 1; i < dof_indices.size(); ++i)
          AssertThrow(dof_indices[i] == dof_indices[0] + i,
                      dealii::ExcMessage("Degrees of freedom of a cell are not contiguous."));
        cell_dof_start[cell] = dg_partitioner->global_to_local(dof_indices[0]);

        get_dof_indices(
          dof_handler_vertices, on_level, cell_it->level(), cell_it->index(), vertex_indices);
        for(unsigned int i = 0; i < n_vertices; ++i)
          cell_vertex_dofs[cell * n_vertices + i] = vertex_indices[i];
      }
    }

    // patch partitioner: owned vertices and vertices of owned cells
    dealii::IndexSet const & owned_vertices = on_level ?
                                                dof_handler_vertices.locally_owned_mg_dofs(level) :
                                                dof_handler_vertices.locally_owned_dofs();

    dealii::IndexSet ghost_vertices(owned_vertices.size());
    {
      std::vector<dealii::types::global_dof_index> ghosts;
      for(auto const v : cell_vertex_dofs)
        if(v != dealii::numbers::invalid_dof_index and not owned_vertices.is_element(v))
          ghosts.push_back(v);
      std::sort(ghosts.begin(), ghosts.end());
      ghosts.erase(std::unique(ghosts.begin(), ghosts.end()), ghosts.end());
      ghost_vertices.add_indices(ghosts.begin(), ghosts.end());
      ghost_vertices.compress();
    }

    patch_partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(owned_vertices,
                                                            ghost_vertices,
                                                            dof_handler.get_mpi_communicator());

    reduction.reinit(patch_partitioner);

    cell_patch.assign(n_cells * n_vertices, dealii::numbers::invalid_unsigned_int);
    for(unsigned int i = 0; i < cell_vertex_dofs.size(); ++i)
      if(cell_vertex_dofs[i] != dealii::numbers::invalid_dof_index)
        cell_patch[i] = patch_partitioner->global_to_local(cell_vertex_dofs[i]);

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

  bool
  is_cell_valid(unsigned int const cell) const
  {
    return cell_dof_start[cell] != dealii::numbers::invalid_unsigned_int;
  }

  // matrix-free object and DG degrees of freedom
  dealii::MatrixFree<dim, Number> const * matrix_free   = nullptr;
  unsigned int                            dof_index     = 0;
  unsigned int                            dofs_per_cell = 0;

  // multigrid level of the matrix-free object (or invalid_unsigned_int)
  unsigned int level    = dealii::numbers::invalid_unsigned_int;
  bool         on_level = false;

  // linear continuous element: global numbering of vertices = patches
  dealii::DoFHandler<dim> dof_handler_vertices;

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> patch_partitioner;

  PatchReduction reduction;

  // cells are numbered as `batch * n_lanes + lane` (matrix-free numbering)
  unsigned int n_cells = 0;

  // triangulation level and index of each locally owned cell
  std::vector<std::pair<int, int>> cell_level_index;

  // local index of the first DG degree of freedom of each cell
  std::vector<unsigned int> cell_dof_start;

  // global vertex numbers (dofs of dof_handler_vertices), cell * n_vertices + i
  std::vector<dealii::types::global_dof_index> cell_vertex_dofs;

  // local patch index of copy i of each cell, cell * n_vertices + i
  std::vector<unsigned int> cell_patch;

  // couplings of the copies across each batch of interior faces
  std::vector<VertexPatchFaceCoupling> face_couplings;

private:
  void
  setup_face_couplings()
  {
    unsigned int const n_inner_faces = matrix_free->n_inner_face_batches();

    face_couplings.resize(n_inner_faces);

    for(unsigned int face = 0; face < n_inner_faces; ++face)
    {
      for(unsigned int lane = 0; lane < matrix_free->n_active_entries_per_face_batch(face); ++lane)
      {
        auto const [cell_m, face_m] = matrix_free->get_face_iterator(face, lane, true, dof_index);
        auto const [cell_p, face_p] = matrix_free->get_face_iterator(face, lane, false, dof_index);

        AssertThrow(matrix_free->get_face_info(face).cells_interior[lane] < n_cells,
                    dealii::ExcMessage("The interior cell of a face batch is not locally owned."));

        AssertThrow(not cell_m->has_periodic_neighbor(face_m),
                    dealii::ExcMessage(
                      "The matrix-free vertex patch solvers (VertexPatchSolver::CG, "
                      "VertexPatchSolver::GMRES, VertexPatchSolver::Multigrid) do not support "
                      "periodic boundary conditions. Use VertexPatchSolver::Direct."));

        VertexPatchFaceCoupling coupling;
        unsigned int            n_matches = 0;
        for(unsigned int i = 0; i < n_vertices; ++i)
        {
          unsigned int const vertex = cell_m->vertex_index(i);

          bool on_face = false;
          for(unsigned int k = 0; k < cell_m->face(face_m)->n_vertices(); ++k)
            if(cell_m->face(face_m)->vertex_index(k) == vertex)
              on_face = true;

          unsigned int j = dealii::numbers::invalid_unsigned_int;
          for(unsigned int jj = 0; jj < n_vertices; ++jj)
            if(cell_p->vertex_index(jj) == vertex)
              j = jj;

          if(on_face and j != dealii::numbers::invalid_unsigned_int)
          {
            coupling.coupled.push_back({{i, j}});
            ++n_matches;
          }
          else
          {
            coupling.uncoupled_interior.push_back(i);
          }
        }

        // exterior copies whose vertex is not shared with the interior cell
        for(unsigned int j = 0; j < n_vertices; ++j)
        {
          bool found = false;
          for(auto const & pair : coupling.coupled)
            if(pair[1] == j)
              found = true;
          if(not found)
            coupling.uncoupled_exterior.push_back(j);
        }

        AssertThrow(n_matches == n_vertices / 2,
                    dealii::ExcMessage("Vertex patches require conforming meshes "
                                       "(no hanging nodes)."));

        (void)face_p;

        if(lane == 0)
        {
          face_couplings[face] = coupling;
        }
        else
        {
          AssertThrow(coupling.coupled == face_couplings[face].coupled and
                        coupling.uncoupled_interior == face_couplings[face].uncoupled_interior and
                        coupling.uncoupled_exterior == face_couplings[face].uncoupled_exterior,
                      dealii::ExcMessage("The vertex couplings differ within a face batch."));
        }
      }
    }
  }
};

} // namespace VertexPatch
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_TOPOLOGY_H_ */
