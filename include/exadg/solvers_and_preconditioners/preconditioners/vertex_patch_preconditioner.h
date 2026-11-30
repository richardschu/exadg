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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PRECONDITIONER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PRECONDITIONER_H_

// C/C++
#include <algorithm>
#include <map>

// deal.II
#include <deal.II/base/partitioner.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/grid/cell_id.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>

namespace ExaDG
{
/*
 * Additive Schwarz preconditioner on vertex patches, i.e., on the patches of
 * all cells that share a vertex (vertex stars):
 *
 *   P^{-1} = sum_patches W R_P^T A_P^{-1} R_P W,
 *
 * where R_P restricts to the degrees of freedom of the cells of patch P,
 * A_P = R_P A R_P^T is the operator restricted to the patch (i.e., with
 * homogeneous Dirichlet conditions on the patch boundary), and
 * W = diag(1 / sqrt(m_i)) with the number m_i of patches containing degree of
 * freedom i (symmetric weighting).
 *
 * In contrast to cell patches (block Jacobi), vertex patches contain a basis
 * of the discretely divergence-free functions supported around a vertex, which
 * is required for smoothers that are robust for grad-div (augmented
 * Lagrangian) terms, see Schöberl (1999) and Arnold, Falk, and Winther (2000),
 * and for high polynomial degrees, see Pavarino (1993).
 *
 * The implementation only uses the generic interface of the operator and its
 * DoFHandler, i.e., it works for any dimension, number of components, and
 * finite element (discontinuous or continuous), on active meshes and on
 * multigrid levels. The patch matrices are cut out of the assembled sparse
 * matrix of the operator, see Operator::compute_patch_matrices(), and
 * inverted by LU factorization, which is only feasible for moderate patch
 * sizes (low dimension or polynomial degree). Matrix-free variants with fast
 * diagonalization or inexact local solvers are not implemented.
 *
 * In parallel, the patch of a vertex is treated by the process that owns the
 * cell with the smallest CellId among the cells of the patch. The values of
 * degrees of freedom of ghost cells are communicated via an extended
 * partitioner. This requires the ghost layer to contain all cells that share
 * a vertex with a locally owned cell, which is the case for deal.II's
 * distributed triangulations.
 */
template<typename Operator>
class VertexPatchPreconditioner : public PreconditionerBase<typename Operator::value_type>
{
public:
  typedef typename Operator::value_type                      Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  static unsigned int const dim = Operator::dimension;

  VertexPatchPreconditioner(Operator const & underlying_operator_in, bool const initialize)
    : underlying_operator(underlying_operator_in)
  {
    setup_patches();

    if(initialize)
      this->update();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    AssertThrow(not this->update_needed,
                dealii::ExcMessage("Vertex patch preconditioner can not be applied because it "
                                   "needs to be updated."));

    src_extended.copy_locally_owned_data_from(src);
    src_extended.update_ghost_values();
    dst_extended = 0.0;

    dealii::Vector<Number> local_vector;
    for(unsigned int p = 0; p < patch_local_indices.size(); ++p)
    {
      std::vector<unsigned int> const & indices = patch_local_indices[p];

      local_vector.reinit(indices.size());
      for(unsigned int i = 0; i < indices.size(); ++i)
        local_vector[i] =
          src_extended.local_element(indices[i]) * weights_extended.local_element(indices[i]);

      patch_matrices[p].solve(local_vector);

      for(unsigned int i = 0; i < indices.size(); ++i)
        dst_extended.local_element(indices[i]) +=
          local_vector[i] * weights_extended.local_element(indices[i]);
    }

    dst_extended.compress(dealii::VectorOperation::add);
    src_extended.zero_out_ghost_values();

    dst.copy_locally_owned_data_from(dst_extended);
  }

  /*
   * Recomputes and factorizes the patch matrices. Call this function after the
   * operator has changed.
   */
  void
  update() final
  {
    std::vector<dealii::FullMatrix<Number>> full_matrices;
    underlying_operator.compute_patch_matrices(patch_dof_indices, full_matrices);

    patch_matrices.resize(full_matrices.size());
    for(unsigned int p = 0; p < full_matrices.size(); ++p)
    {
      patch_matrices[p].reinit(full_matrices[p].m());
      patch_matrices[p] = full_matrices[p];
      patch_matrices[p].compute_lu_factorization();
    }

    this->update_needed = false;
  }

private:
  /*
   * Collects the cells around each vertex, the patches owned by this process,
   * their degrees of freedom, the extended partitioner and the weights.
   */
  void
  setup_patches()
  {
    auto const &       matrix_free = underlying_operator.get_matrix_free();
    unsigned int const dof_index   = underlying_operator.get_dof_index();

    dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);
    auto const &                    tria        = dof_handler.get_triangulation();

    unsigned int const level    = matrix_free.get_mg_level();
    bool const         on_level = (level != dealii::numbers::invalid_unsigned_int);

    typedef typename dealii::DoFHandler<dim>::cell_iterator CellIterator;

    // cells (locally owned or ghost) around each vertex
    std::vector<std::vector<CellIterator>> vertex_to_cells(tria.n_vertices());
    // whether a vertex belongs to a locally owned cell
    std::vector<bool> vertex_of_owned_cell(tria.n_vertices(), false);

    auto const add_cell = [&](CellIterator const & cell, bool const is_owned) {
      for(unsigned int const v : cell->vertex_indices())
      {
        vertex_to_cells[cell->vertex_index(v)].push_back(cell);
        if(is_owned)
          vertex_of_owned_cell[cell->vertex_index(v)] = true;
      }
    };

    if(on_level)
    {
      for(auto const & cell : dof_handler.mg_cell_iterators_on_level(level))
        if(cell->is_locally_owned_on_level() or cell->is_ghost_on_level())
          add_cell(cell, cell->is_locally_owned_on_level());
    }
    else
    {
      for(auto const & cell : dof_handler.active_cell_iterators())
        if(cell->is_locally_owned() or cell->is_ghost())
          add_cell(cell, cell->is_locally_owned());
    }

    // patches owned by this process, i.e., the cell with the smallest CellId
    // is locally owned
    std::vector<dealii::types::global_dof_index> cell_dof_indices(
      dof_handler.get_fe().n_dofs_per_cell());

    patch_dof_indices.clear();
    for(unsigned int v = 0; v < tria.n_vertices(); ++v)
    {
      if(not vertex_of_owned_cell[v])
        continue;

      auto const & cells = vertex_to_cells[v];

      CellIterator const & first_cell =
        *std::min_element(cells.begin(), cells.end(), [](auto const & a, auto const & b) {
          return a->id() < b->id();
        });

      bool const first_cell_is_owned =
        on_level ? first_cell->is_locally_owned_on_level() : first_cell->is_locally_owned();
      if(not first_cell_is_owned)
        continue;

      std::vector<dealii::types::global_dof_index> dof_indices;
      for(auto const & cell : cells)
      {
        if(on_level)
          cell->get_mg_dof_indices(cell_dof_indices);
        else
          cell->get_dof_indices(cell_dof_indices);

        dof_indices.insert(dof_indices.end(), cell_dof_indices.begin(), cell_dof_indices.end());
      }

      // continuous elements share degrees of freedom between cells
      std::sort(dof_indices.begin(), dof_indices.end());
      dof_indices.erase(std::unique(dof_indices.begin(), dof_indices.end()), dof_indices.end());

      patch_dof_indices.push_back(dof_indices);
    }

    // extended partitioner with all degrees of freedom of the patches as ghosts
    dealii::IndexSet const & locally_owned_dofs =
      on_level ? dof_handler.locally_owned_mg_dofs(level) : dof_handler.locally_owned_dofs();

    std::vector<dealii::types::global_dof_index> relevant_dofs;
    for(auto const & dof_indices : patch_dof_indices)
      relevant_dofs.insert(relevant_dofs.end(), dof_indices.begin(), dof_indices.end());
    std::sort(relevant_dofs.begin(), relevant_dofs.end());
    relevant_dofs.erase(std::unique(relevant_dofs.begin(), relevant_dofs.end()),
                        relevant_dofs.end());

    dealii::IndexSet ghost_dofs(locally_owned_dofs.size());
    ghost_dofs.add_indices(relevant_dofs.begin(), relevant_dofs.end());
    ghost_dofs.subtract_set(locally_owned_dofs);

    auto const partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(locally_owned_dofs,
                                                            ghost_dofs,
                                                            dof_handler.get_mpi_communicator());

    src_extended.reinit(partitioner);
    dst_extended.reinit(partitioner);
    weights_extended.reinit(partitioner);

    patch_local_indices.resize(patch_dof_indices.size());
    for(unsigned int p = 0; p < patch_dof_indices.size(); ++p)
    {
      patch_local_indices[p].resize(patch_dof_indices[p].size());
      for(unsigned int i = 0; i < patch_dof_indices[p].size(); ++i)
        patch_local_indices[p][i] = partitioner->global_to_local(patch_dof_indices[p][i]);
    }

    // weights 1 / sqrt(number of patches containing the degree of freedom)
    weights_extended = 0.0;
    for(auto const & indices : patch_local_indices)
      for(unsigned int const i : indices)
        weights_extended.local_element(i) += 1.0;
    weights_extended.compress(dealii::VectorOperation::add);

    for(unsigned int i = 0; i < weights_extended.locally_owned_size(); ++i)
    {
      Number const multiplicity = weights_extended.local_element(i);
      weights_extended.local_element(i) =
        (multiplicity > 0.0) ? Number(1.0 / std::sqrt(multiplicity)) : Number(0.0);
    }
    weights_extended.update_ghost_values();
  }

  Operator const & underlying_operator;

  // global indices of the degrees of freedom of the patches of this process
  std::vector<std::vector<dealii::types::global_dof_index>> patch_dof_indices;

  // the same indices within the extended vectors
  std::vector<std::vector<unsigned int>> patch_local_indices;

  // LU factorizations of the patch matrices
  std::vector<dealii::LAPACKFullMatrix<Number>> patch_matrices;

  VectorType         weights_extended;
  mutable VectorType src_extended;
  mutable VectorType dst_extended;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PRECONDITIONER_H_ */
