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
#include <cmath>
#include <map>
#include <memory>

// deal.II
#include <deal.II/base/partitioner.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/grid/cell_id.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch/patch_multigrid.h>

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
 * The patch problems are solved by one of the solvers of VertexPatchSolver:
 *
 * - VertexPatchSolver::Direct uses only the generic interface of the operator
 *   and its DoFHandler, i.e., it works for any dimension, number of
 *   components, and finite element (discontinuous or continuous), on active
 *   meshes and on multigrid levels. The patch matrices are cut out of the
 *   assembled sparse matrix of the operator, see
 *   Operator::compute_patch_matrices(), and inverted by LU factorization.
 *
 * - The matrix-free solvers (discontinuous elements on conforming meshes of
 *   hypercubes or simplices; VertexPatchSolver::Multigrid and
 *   VertexPatchSolverPreconditioner::Multigrid on hypercubes only) solve the
 *   problems of all patches at once: each cell holds one copy of its degrees
 *   of freedom per vertex, see VertexPatch::PatchLayout and
 *   Operator::apply_patch_operator(). With W = diag(1/sqrt(n_v)) and the
 *   number n_v of vertices of the reference cell, the preconditioner is
 *   P^{-1} r = W sum_i x_i, where the copies x_i solve the patch problems
 *   with right-hand side W r. Krylov methods (VertexPatchSolver::CG,
 *   VertexPatchSolver::GMRES) use separate scalars for each patch, see
 *   BatchedKrylov. They make the preconditioner
 *   nonlinear unless the patch problems are solved accurately, so the outer
 *   solver should be flexible. VertexPatchSolver::Multigrid applies a fixed
 *   number of cycles of the patch multigrid method, see
 *   VertexPatch::PatchMultigrid, which is a linear operation.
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

  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;

  VertexPatchPreconditioner(Operator const &        underlying_operator_in,
                            bool const              initialize,
                            VertexPatchData const & data_in = VertexPatchData())
    : underlying_operator(underlying_operator_in), data(data_in)
  {
    if(data.solver == VertexPatchSolver::Direct)
      setup_patches();
    else
      setup_matrix_free();

    if(initialize)
      this->update();
  }

  ~VertexPatchPreconditioner()
  {
    if(n_applications > 0)
    {
      dealii::ConditionalOStream pcout(std::cout,
                                       dealii::Utilities::MPI::this_mpi_process(
                                         underlying_operator.get_matrix_free()
                                           .get_dof_handler(underlying_operator.get_dof_index())
                                           .get_mpi_communicator()) == 0);
      pcout << "Vertex patch solver (" << underlying_operator.m() << " dofs): " << n_applications
            << " applications";
      if(data.solver != VertexPatchSolver::Direct)
        pcout << ", average of max patch iterations "
              << double(n_inner_iterations) / double(n_applications);
      pcout << std::endl;
    }
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    AssertThrow(not this->update_needed,
                dealii::ExcMessage("Vertex patch preconditioner can not be applied because it "
                                   "needs to be updated."));

    if(data.solver != VertexPatchSolver::Direct)
    {
      vmult_matrix_free(dst, src);
      return;
    }

    src_extended.copy_locally_owned_data_from(src);
    src_extended.update_ghost_values();
    dst_extended = 0.0;

    ++n_applications;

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
    if(data.solver != VertexPatchSolver::Direct)
    {
      update_matrix_free();
      this->update_needed = false;
      return;
    }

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
  typedef VertexPatch::PatchSpace<BlockVectorType> Space;

  void
  initialize_dg_vector(BlockVectorType & vector) const
  {
    vector.reinit(layout->n_copies);
    for(unsigned int i = 0; i < layout->n_copies; ++i)
      underlying_operator.initialize_dof_vector(vector.block(i));
    vector.collect_sizes();
  }

  void
  setup_matrix_free()
  {
    layout = std::make_unique<VertexPatch::PatchLayout<dim, Number>>();
    layout->reinit(underlying_operator.get_matrix_free(),
                   underlying_operator.get_dof_index(),
                   VertexPatch::PatchType::Vertex);
    AssertThrow(layout->has_copies(),
                dealii::ExcMessage("Matrix-free vertex patch solvers are only implemented for "
                                   "discontinuous elements."));

    unsigned int const n_copies = layout->n_copies;

    std::vector<typename Space::Segment> segments;
    for(unsigned int cell = 0; cell < layout->n_cells; ++cell)
      if(layout->is_cell_valid(cell))
        for(unsigned int i = 0; i < n_copies; ++i)
          segments.push_back({i,
                              layout->cell_dof_start[cell],
                              layout->dofs_per_cell,
                              layout->cell_patch[cell * n_copies + i]});

    auto const initialize_vector = [&](BlockVectorType & vector) { initialize_dg_vector(vector); };

    space.reinit(layout->reduction, segments, initialize_vector);

    initialize_dg_vector(rhs);
    initialize_dg_vector(solution);
    initialize_dg_vector(temp);

    if(data.solver == VertexPatchSolver::CG or data.solver == VertexPatchSolver::GMRES)
    {
      krylov_solver = VertexPatch::create_krylov_solver(data.solver == VertexPatchSolver::GMRES,
                                                        space,
                                                        data.solver_data);

      if(data.preconditioner == VertexPatchSolverPreconditioner::BlockJacobi)
        underlying_operator.initialize_block_diagonal_preconditioner(false);
    }

    if(data.solver == VertexPatchSolver::Multigrid or
       (krylov_solver and data.preconditioner == VertexPatchSolverPreconditioner::Multigrid))
    {
      multigrid = std::make_unique<VertexPatch::PatchMultigrid<Operator>>();
      multigrid->reinit(underlying_operator, *layout, data.multigrid, initialize_vector);
    }
  }

  void
  update_matrix_free()
  {
    if(krylov_solver and data.preconditioner == VertexPatchSolverPreconditioner::PointJacobi)
    {
      underlying_operator.initialize_dof_vector(inverse_diagonal);
      underlying_operator.calculate_inverse_diagonal(inverse_diagonal);
    }

    if(krylov_solver and data.preconditioner == VertexPatchSolverPreconditioner::BlockJacobi)
      underlying_operator.update_block_diagonal_preconditioner();

    if(multigrid)
      multigrid->update();
  }

  void
  apply_patch_operator(BlockVectorType & dst, BlockVectorType const & src) const
  {
    underlying_operator.apply_patch_operator(dst, src, *layout);
  }

  void
  apply_patch_preconditioner(BlockVectorType & dst, BlockVectorType const & src) const
  {
    switch(data.preconditioner)
    {
      case VertexPatchSolverPreconditioner::None:
        dst = src;
        break;
      case VertexPatchSolverPreconditioner::PointJacobi:
        for(unsigned int i = 0; i < layout->n_copies; ++i)
        {
          dst.block(i) = src.block(i);
          dst.block(i).scale(inverse_diagonal);
        }
        break;
      case VertexPatchSolverPreconditioner::BlockJacobi:
        for(unsigned int i = 0; i < layout->n_copies; ++i)
          underlying_operator.apply_inverse_block_diagonal(dst.block(i), src.block(i));
        break;
      case VertexPatchSolverPreconditioner::Multigrid:
        multigrid->vmult(dst, src);
        break;
      default:
        AssertThrow(false, dealii::ExcNotImplemented());
    }
  }

  void
  vmult_matrix_free(VectorType & dst, VectorType const & src) const
  {
    unsigned int const n_copies = layout->n_copies;
    Number const       weight   = 1.0 / std::sqrt(double(n_copies));

    for(unsigned int i = 0; i < n_copies; ++i)
    {
      rhs.block(i).copy_locally_owned_data_from(src);
      rhs.block(i) *= weight;
    }

    unsigned int iterations = 0;
    if(krylov_solver)
    {
      iterations = krylov_solver->solve(
        solution,
        rhs,
        [&](BlockVectorType & d, BlockVectorType const & s) { apply_patch_operator(d, s); },
        [&](BlockVectorType & d, BlockVectorType const & s) { apply_patch_preconditioner(d, s); },
        true /* zero initial guess */);
    }
    else
    {
      // fixed number of multigrid cycles
      multigrid->vmult(solution, rhs);
      for(unsigned int cycle = 1; cycle < data.multigrid.n_cycles; ++cycle)
      {
        apply_patch_operator(temp, solution);
        temp.sadd(-1.0, 1.0, rhs);
        multigrid->vmult(temp_correction(), temp);
        solution += temp_correction();
      }
      iterations = data.multigrid.n_cycles;
    }

    ++n_applications;
    n_inner_iterations += iterations;

    dst = 0.0;
    for(unsigned int i = 0; i < n_copies; ++i)
      dst.add(weight, solution.block(i));
  }

  BlockVectorType &
  temp_correction() const
  {
    if(correction.n_blocks() == 0)
      initialize_dg_vector(correction);
    return correction;
  }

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

  VertexPatchData const data;

  // matrix-free solvers
  std::unique_ptr<VertexPatch::PatchLayout<dim, Number>> layout;
  Space                                                  space;
  std::unique_ptr<BatchedKrylov::SolverBase<Space>>      krylov_solver;
  std::unique_ptr<VertexPatch::PatchMultigrid<Operator>> multigrid;
  VectorType                                             inverse_diagonal;
  mutable BlockVectorType                                rhs, solution, temp, correction;
  mutable unsigned int                                   n_applications     = 0;
  mutable unsigned long long                             n_inner_iterations = 0;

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
