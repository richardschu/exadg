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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_CONTINUOUS_LEVEL_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_CONTINUOUS_LEVEL_H_

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/array_view.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_space.h>

namespace ExaDG
{
namespace Schwarz
{
/*
 * Interpolation of the finite element `fe` into the points `points`:
 * matrix(q, a) = phi_a(points[q]).
 */
template<int dim>
dealii::FullMatrix<double>
compute_interpolation_matrix(dealii::FiniteElement<dim> const &      fe,
                             std::vector<dealii::Point<dim>> const & points)
{
  dealii::FullMatrix<double> matrix(points.size(), fe.n_dofs_per_cell());
  for(unsigned int q = 0; q < points.size(); ++q)
    for(unsigned int a = 0; a < fe.n_dofs_per_cell(); ++a)
      matrix(q, a) = fe.shape_value(a, points[q]);
  return matrix;
}

/*
 * Dense matrix applied to the values of the cells of a cell batch, one cell
 * per SIMD lane.
 */
template<typename Number>
class BatchMatrix
{
public:
  typedef dealii::VectorizedArray<Number> VectorizedArrayType;

  void
  reinit(dealii::FullMatrix<double> const & matrix)
  {
    n_rows = matrix.m();
    n_cols = matrix.n();
    values.resize(n_rows * n_cols);
    for(unsigned int i = 0; i < n_rows; ++i)
      for(unsigned int j = 0; j < n_cols; ++j)
        values[i * n_cols + j] = matrix(i, j);
  }

  unsigned int
  m() const
  {
    return n_rows;
  }

  unsigned int
  n() const
  {
    return n_cols;
  }

  // out = M in
  void
  vmult(VectorizedArrayType * out, VectorizedArrayType const * in) const
  {
    for(unsigned int i = 0; i < n_rows; ++i)
    {
      VectorizedArrayType sum = 0.0;
      for(unsigned int j = 0; j < n_cols; ++j)
        sum += values[i * n_cols + j] * in[j];
      out[i] = sum;
    }
  }

  // out = M^T in
  void
  Tvmult(VectorizedArrayType * out, VectorizedArrayType const * in) const
  {
    for(unsigned int j = 0; j < n_cols; ++j)
      out[j] = 0.0;
    for(unsigned int i = 0; i < n_rows; ++i)
      for(unsigned int j = 0; j < n_cols; ++j)
        out[j] += values[i * n_cols + j] * in[i];
  }

private:
  unsigned int        n_rows = 0;
  unsigned int        n_cols = 0;
  std::vector<Number> values;
};

/*
 * Continuous patch space of degree k' for all vertex patches at once: the
 * continuous functions on each patch that vanish on the patch boundary,
 * discretized by FE_Q(k') on hypercubes or FE_SimplexP(k') on simplices
 * (k' <= 3). The degrees of freedom ("slots") are pairs (global degree of
 * freedom g of the continuous element, patch vertex v) where the mesh entity
 * carrying g contains v, i.e., g is not on the boundary of the patch around
 * v. Copy i of a cell, i.e., the copy of the patch around vertex i of the
 * cell, reads the slots (g, vertex i) of its degrees of freedom. Optionally,
 * see reinit_slots(), the functions vanish only on the boundary of the patch
 * in the interior of the domain and are free on the domain boundary.
 *
 * The level operator is the Galerkin operator P^T A P of the discontinuous
 * patch operator A, where P interpolates the continuous patch functions
 * into the discontinuous patch space, see prolongate_to_dg(). Transfers use
 * the interpolation matrices of the elements on the reference cell.
 *
 * Level vectors are block vectors with one block, the vector type of the
 * discontinuous patch space (one block per copy).
 */
template<int dim, typename Number>
class ContinuousLevel
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  typedef dealii::VectorizedArray<Number>                         VectorizedArrayType;
  typedef dealii::AlignedVector<VectorizedArrayType>              LocalVector;

  static unsigned int const n_lanes = VectorizedArrayType::size();

  /*
   * `fe_dg` is the discontinuous element of the patch operator: a nodal
   * element, possibly with several components of the same base element.
   */
  void
  reinit(PatchLayout<dim, Number> const &   layout_in,
         unsigned int const                 degree_in,
         dealii::FiniteElement<dim> const & fe_dg)
  {
    AssertThrow(fe_dg.n_base_elements() == 1,
                dealii::ExcMessage("Continuous patch levels require an element with "
                                   "a single base element."));

    dealii::FiniteElement<dim> const & fe_base = fe_dg.base_element(0);
    AssertThrow(fe_base.has_support_points(),
                dealii::ExcMessage("Continuous patch levels require a nodal element."));

    reinit_slots(layout_in, degree_in, fe_base.reference_cell(), fe_dg.n_components());

    n_dg = fe_base.n_dofs_per_cell();

    // position of component c and base index q within the cell's degrees of
    // freedom
    dg_positions.resize(n_components * n_dg);
    for(unsigned int j = 0; j < fe_dg.n_dofs_per_cell(); ++j)
    {
      auto const [component, base_index]          = fe_dg.system_to_component_index(j);
      dg_positions[component * n_dg + base_index] = j;
    }

    dealii::FullMatrix<double> const embedding =
      compute_interpolation_matrix(*fe, fe_base.get_unit_support_points());
    embedding_to_dg.reinit(embedding);

    setup_face_pairs();
    setup_basis_vectors(fe_dg, embedding);
  }

  /*
   * Only the slots of a continuous patch space of degree `degree_in` with
   * `n_components_in` components on cells of type `reference_cell`: no
   * transfers to the discontinuous patch space and no Galerkin operator, i.e.,
   * prolongate_to_dg(), restrict_from_dg() and compute_diagonal() must not be
   * called. The level vectors, the patch space, gather() and scatter_add()
   * are available, e.g., for other transfers to the discontinuous space.
   *
   * With `free_on_domain_boundary`, the functions of a patch vanish only on
   * the boundary of the patch in the interior of the domain, i.e., the
   * patch around vertex v also has slots of the degrees of freedom on
   * domain-boundary entities that do not contain v, unless these entities
   * lie in a face of a patch cell that does not contain v and is in the
   * interior of the domain. Patches without such a face, i.e., patches
   * covering the whole domain, keep the slots of the entities containing v
   * only, so that the functions do not contain the constants.
   */
  void
  reinit_slots(PatchLayout<dim, Number> const & layout_in,
               unsigned int const               degree_in,
               dealii::ReferenceCell<dim> const reference_cell,
               unsigned int const               n_components_in,
               bool const                       free_on_domain_boundary_in = false)
  {
    AssertThrow(layout_in.type == PatchType::Vertex and layout_in.has_copies(),
                dealii::ExcMessage("Continuous patch levels require vertex patches of a "
                                   "discontinuous element."));

    layout                  = &layout_in;
    degree                  = degree_in;
    n_copies                = layout->n_copies;
    n_components            = n_components_in;
    free_on_domain_boundary = free_on_domain_boundary_in;
    n_dg                    = 0;

    if(reference_cell.is_simplex())
    {
      AssertThrow(degree >= 1 and degree <= 3,
                  dealii::ExcMessage("Continuous patch levels on simplices are "
                                     "implemented for degrees 1 to 3."));
      fe = std::make_unique<dealii::FE_SimplexP<dim>>(degree);
    }
    else
    {
      fe = std::make_unique<dealii::FE_Q<dim>>(degree);
    }
    AssertThrow(fe->reference_cell() == reference_cell, dealii::ExcInternalError());

    n_q = fe->n_dofs_per_cell();

    setup_dof_vertices();
    setup_slots();

    face_pairs.clear();
    face_pairs_is_uniform.clear();
    face_pairs_lanes.clear();
    basis_vectors.clear();
  }

  unsigned int
  get_degree() const
  {
    return degree;
  }

  /*
   * Continuous element of this level, FE_Q or FE_SimplexP.
   */
  dealii::FiniteElement<dim> const &
  get_fe() const
  {
    return *fe;
  }

  void
  initialize_dof_vector(BlockVectorType & vector) const
  {
    vector.reinit(1);
    vector.block(0).reinit(partitioner);
    vector.collect_sizes();
  }

  PatchSpace<BlockVectorType> const &
  get_space() const
  {
    return space;
  }

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> const &
  get_partitioner() const
  {
    return partitioner;
  }

  /*
   * Global indices of the slots of each locally owned patch (sorted, all
   * components, slot s and component c at s * n_components + c), in the
   * order of PatchLayout::compute_patch_cells(). The slots of a patch include
   * those only seen by ghost cells and may belong to other processes.
   */
  std::vector<std::vector<dealii::types::global_dof_index>>
  compute_patch_slots() const
  {
    std::vector<std::vector<PatchCell>> const patch_cells = layout->compute_patch_cells();

    std::vector<dealii::types::global_dof_index> dofs, patch_dofs;
    auto const                                   get_cell_indices = [&](PatchCell const & cell) {
      get_dof_indices(dof_handler, layout->on_level, cell.tria_level, cell.tria_index, dofs);
      get_dof_indices(layout->dof_handler_patches,
                      layout->on_level,
                      cell.tria_level,
                      cell.tria_index,
                      patch_dofs);
    };

    // first slot of the degrees of freedom of all patch cells
    dealii::IndexSet const & owned_dofs = get_owned_dofs();
    dealii::IndexSet         relevant_dofs(owned_dofs.size());
    {
      std::vector<dealii::types::global_dof_index> ghosts;
      for(auto const & cells : patch_cells)
        for(PatchCell const & cell : cells)
        {
          get_cell_indices(cell);
          for(auto const g : dofs)
            if(not owned_dofs.is_element(g))
              ghosts.push_back(g);
        }
      std::sort(ghosts.begin(), ghosts.end());
      ghosts.erase(std::unique(ghosts.begin(), ghosts.end()), ghosts.end());
      relevant_dofs.add_indices(ghosts.begin(), ghosts.end());
      relevant_dofs.compress();
    }
    dealii::LinearAlgebra::distributed::Vector<double> const offsets =
      get_dof_offsets(relevant_dofs);

    std::vector<std::vector<dealii::types::global_dof_index>> patch_slots(patch_cells.size());
    for(unsigned int p = 0; p < patch_cells.size(); ++p)
    {
      std::vector<dealii::types::global_dof_index> & slots = patch_slots[p];
      for(PatchCell const & cell : patch_cells[p])
      {
        get_cell_indices(cell);
        for(unsigned int a = 0; a < n_q; ++a)
        {
          dealii::types::global_dof_index const s =
            compute_slot_index(a,
                               cell.copy,
                               patch_dofs.data(),
                               dofs[a],
                               dealii::types::global_dof_index(offsets[dofs[a]] + 0.5));
          if(s != dealii::numbers::invalid_dof_index)
            for(unsigned int c = 0; c < n_components; ++c)
              slots.push_back(s * n_components + c);
        }
      }
      std::sort(slots.begin(), slots.end());
      slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
    }

    return patch_slots;
  }

  /*
   * dst = P src, writing the copies of all locally owned cells.
   */
  void
  prolongate_to_dg(BlockVectorType & dst, BlockVectorType const & src_level) const
  {
    Assert(n_dg > 0, dealii::ExcMessage("Level without transfer to the discontinuous space."));

    VectorType const & src = src_level.block(0);
    src.update_ghost_values();

    LocalVector in(n_q), out(n_dg);
    for(unsigned int batch = 0; batch < n_cell_batches(); ++batch)
    {
      unsigned int const n_active = n_active_lanes(batch);
      for(unsigned int i = 0; i < n_copies; ++i)
        for(unsigned int c = 0; c < n_components; ++c)
        {
          gather(src, batch, n_active, i, c, *this, in);

          embedding_to_dg.vmult(out.data(), in.data());

          for(unsigned int lane = 0; lane < n_active; ++lane)
          {
            unsigned int const cell    = batch * n_lanes + lane;
            Number *           dst_ptr = dst.block(i).begin() + layout->cell_dof_start[cell];
            for(unsigned int q = 0; q < n_dg; ++q)
              dst_ptr[dg_positions[c * n_dg + q]] = out[q][lane];
          }
        }
    }

    src.zero_out_ghost_values();
  }

  /*
   * dst += P^T src.
   */
  void
  restrict_from_dg(BlockVectorType & dst_level, BlockVectorType const & src) const
  {
    Assert(n_dg > 0, dealii::ExcMessage("Level without transfer to the discontinuous space."));

    VectorType & dst = dst_level.block(0);
    dst.zero_out_ghost_values();

    LocalVector in(n_dg), out(n_q);
    for(unsigned int batch = 0; batch < n_cell_batches(); ++batch)
    {
      unsigned int const n_active = n_active_lanes(batch);
      for(unsigned int i = 0; i < n_copies; ++i)
        for(unsigned int c = 0; c < n_components; ++c)
        {
          for(unsigned int q = 0; q < n_dg; ++q)
            in[q] = 0.0;
          for(unsigned int lane = 0; lane < n_active; ++lane)
          {
            unsigned int const cell    = batch * n_lanes + lane;
            Number const *     src_ptr = src.block(i).begin() + layout->cell_dof_start[cell];
            for(unsigned int q = 0; q < n_dg; ++q)
              in[q][lane] = src_ptr[dg_positions[c * n_dg + q]];
          }

          embedding_to_dg.Tvmult(out.data(), in.data());

          scatter_add(dst, batch, n_active, i, c, out);
        }
    }

    dst.compress(dealii::VectorOperation::add);
  }

  /*
   * Interpolation from the coarser level `coarse` into this level:
   * dst += P_coarse^fine src.
   */
  void
  prolongate_and_add_from(ContinuousLevel const & coarse,
                          BlockVectorType &       dst,
                          BlockVectorType const & src_level) const
  {
    BatchMatrix<Number> const & embedding = get_embedding_from(coarse);

    VectorType const & src = src_level.block(0);
    src.update_ghost_values();
    if(temp.size() == 0)
      temp.reinit(partitioner);

    LocalVector in(coarse.n_q), out(n_q);
    for(unsigned int batch = 0; batch < n_cell_batches(); ++batch)
    {
      unsigned int const n_active = n_active_lanes(batch);
      for(unsigned int i = 0; i < n_copies; ++i)
        for(unsigned int c = 0; c < n_components; ++c)
        {
          gather(src, batch, n_active, i, c, coarse, in);

          embedding.vmult(out.data(), in.data());

          // continuous functions: all cells give the same value
          for(unsigned int lane = 0; lane < n_active; ++lane)
          {
            unsigned int const * slots = get_slots(batch * n_lanes + lane, i, c);
            for(unsigned int a = 0; a < n_q; ++a)
              if(slots[a] != dealii::numbers::invalid_unsigned_int)
                temp.local_element(slots[a]) = out[a][lane];
          }
        }
    }

    src.zero_out_ghost_values();
    temp.zero_out_ghost_values();
    dst.block(0) += temp;
  }

  /*
   * Transpose of prolongate_and_add_from(): dst += P^T src with dst on the
   * coarser level. The weights 1/multiplicity count each fine slot once.
   */
  void
  restrict_and_add_to(ContinuousLevel const & coarse,
                      BlockVectorType &       dst_level,
                      BlockVectorType const & src_level) const
  {
    BatchMatrix<Number> const & embedding = get_embedding_from(coarse);

    VectorType &       dst = dst_level.block(0);
    VectorType const & src = src_level.block(0);
    src.update_ghost_values();
    dst.zero_out_ghost_values();

    LocalVector in(n_q), out(coarse.n_q);
    for(unsigned int batch = 0; batch < n_cell_batches(); ++batch)
    {
      unsigned int const n_active = n_active_lanes(batch);
      for(unsigned int i = 0; i < n_copies; ++i)
        for(unsigned int c = 0; c < n_components; ++c)
        {
          for(unsigned int a = 0; a < n_q; ++a)
            in[a] = 0.0;
          for(unsigned int lane = 0; lane < n_active; ++lane)
          {
            unsigned int const * slots = get_slots(batch * n_lanes + lane, i, c);
            for(unsigned int a = 0; a < n_q; ++a)
              if(slots[a] != dealii::numbers::invalid_unsigned_int)
                in[a][lane] =
                  src.local_element(slots[a]) * inverse_multiplicity.local_element(slots[a]);
          }

          embedding.Tvmult(out.data(), in.data());

          coarse.scatter_add(dst, batch, n_active, i, c, out);
        }
    }

    src.zero_out_ghost_values();
    dst.compress(dealii::VectorOperation::add);
  }

  /*
   * Diagonal of the Galerkin operator P^T A P, computed from local
   * quadratic forms of the discontinuous operator. Integrals over faces on
   * the patch boundary vanish, because the continuous patch functions are
   * zero there.
   */
  template<typename Operator>
  void
  compute_diagonal(Operator const & op, BlockVectorType & diagonal_level) const
  {
    Assert(n_dg > 0, dealii::ExcMessage("Level without transfer to the discontinuous space."));

    initialize_dof_vector(diagonal_level);
    VectorType & diagonal = diagonal_level.block(0);

    auto const &       matrix_free = layout->get_matrix_free();
    LocalVector        forms;
    unsigned int const n_basis = n_components * n_q;

    // cells
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    {
      op.compute_cell_quadratic_forms(batch, basis_vectors, forms);

      for(unsigned int lane = 0; lane < matrix_free.n_active_entries_per_cell_batch(batch); ++lane)
      {
        unsigned int const cell = batch * n_lanes + lane;
        for(unsigned int i = 0; i < n_copies; ++i)
          for(unsigned int b = 0; b < n_basis; ++b)
          {
            unsigned int const slot = cell_slots[(cell * n_copies + i) * n_basis + b];
            if(slot != dealii::numbers::invalid_unsigned_int)
              diagonal.local_element(slot) += forms[b][lane];
          }
      }
    }

    // interior faces: only slots on the face that belong to a patch
    // containing both cells contribute
    std::vector<LocalVector>                 vectors_m, vectors_p;
    std::vector<unsigned int>                basis_m;
    std::vector<std::array<unsigned int, 2>> unique_pairs;
    for(unsigned int face = 0; face < matrix_free.n_inner_face_batches(); ++face)
    {
      if(face_pairs_is_uniform[face] and layout->face_coupling_is_uniform[face])
      {
        vectors_m.clear();
        vectors_p.clear();
        basis_m.clear();
        for(unsigned int c = 0; c < n_components; ++c)
          for(auto const & [a, b] : face_pairs[face])
          {
            vectors_m.push_back(basis_vectors[c * n_q + a]);
            vectors_p.push_back(basis_vectors[c * n_q + b]);
            basis_m.push_back(c * n_q + a);
          }

        if(basis_m.empty())
          continue;

        op.compute_inner_face_quadratic_forms(face, vectors_m, vectors_p, forms);

        auto const & coupling = layout->face_couplings[face];
        auto const & info     = matrix_free.get_face_info(face);
        for(unsigned int lane = 0; lane < matrix_free.n_active_entries_per_face_batch(face); ++lane)
        {
          unsigned int const cell = info.cells_interior[lane];
          for(auto const & pair : coupling.coupled)
            for(unsigned int k = 0; k < basis_m.size(); ++k)
            {
              unsigned int const slot =
                cell_slots[(cell * n_copies + pair[0]) * n_basis + basis_m[k]];
              if(slot != dealii::numbers::invalid_unsigned_int)
                diagonal.local_element(slot) += forms[k][lane];
            }
        }
        continue;
      }

      unsigned int const n_active = matrix_free.n_active_entries_per_face_batch(face);
      unique_pairs.clear();
      for(unsigned int lane = 0; lane < n_active; ++lane)
        for(auto const & pr : face_pairs_lanes[face][lane])
          unique_pairs.push_back(pr);
      std::sort(unique_pairs.begin(), unique_pairs.end());
      unique_pairs.erase(std::unique(unique_pairs.begin(), unique_pairs.end()), unique_pairs.end());
      if(unique_pairs.empty())
        continue;

      unsigned int const n_unique = unique_pairs.size();
      vectors_m.clear();
      vectors_p.clear();
      for(unsigned int c = 0; c < n_components; ++c)
        for(auto const & [a, b] : unique_pairs)
        {
          vectors_m.push_back(basis_vectors[c * n_q + a]);
          vectors_p.push_back(basis_vectors[c * n_q + b]);
        }

      op.compute_inner_face_quadratic_forms(face, vectors_m, vectors_p, forms);

      auto const & info = matrix_free.get_face_info(face);
      for(unsigned int lane = 0; lane < n_active; ++lane)
      {
        unsigned int const cell          = info.cells_interior[lane];
        auto const &       lane_coupling = layout->face_couplings_lanes[face][lane];
        if(lane_coupling.coupled.empty())
          continue;

        for(auto const & pr : face_pairs_lanes[face][lane])
        {
          unsigned int const p_idx = static_cast<unsigned int>(
            std::lower_bound(unique_pairs.begin(), unique_pairs.end(), pr) - unique_pairs.begin());
          for(unsigned int c = 0; c < n_components; ++c)
          {
            unsigned int const k       = c * n_unique + p_idx;
            unsigned int const b_index = c * n_q + pr[0];
            for(auto const & pair : lane_coupling.coupled)
            {
              unsigned int const slot = cell_slots[(cell * n_copies + pair[0]) * n_basis + b_index];
              if(slot != dealii::numbers::invalid_unsigned_int)
                diagonal.local_element(slot) += forms[k][lane];
            }
          }
        }
      }
    }

    // boundary faces
    for(unsigned int face = matrix_free.n_inner_face_batches();
        face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
        ++face)
    {
      auto const &       info   = matrix_free.get_face_info(face);
      unsigned int const face_m = info.interior_face_no;

      vectors_m.clear();
      basis_m.clear();
      for(unsigned int c = 0; c < n_components; ++c)
        for(unsigned int const a : face_dofs[face_m])
        {
          vectors_m.push_back(basis_vectors[c * n_q + a]);
          basis_m.push_back(c * n_q + a);
        }

      op.compute_boundary_face_quadratic_forms(face, vectors_m, forms);

      for(unsigned int lane = 0; lane < matrix_free.n_active_entries_per_face_batch(face); ++lane)
      {
        unsigned int const cell = info.cells_interior[lane];
        for(unsigned int i = 0; i < n_copies; ++i)
          for(unsigned int k = 0; k < basis_m.size(); ++k)
          {
            unsigned int const slot = cell_slots[(cell * n_copies + i) * n_basis + basis_m[k]];
            if(slot != dealii::numbers::invalid_unsigned_int)
              diagonal.local_element(slot) += forms[k][lane];
          }
      }
    }

    diagonal.compress(dealii::VectorOperation::add);
  }

  /*
   * For degree 1 only: local indices of the n_components slots of each
   * locally owned slot vertex (one per patch), i.e., the blocks of the
   * block-diagonal operator.
   */
  unsigned int
  n_owned_blocks() const
  {
    return partitioner->locally_owned_size() / n_components;
  }

  unsigned int
  get_n_components() const
  {
    return n_components;
  }

private:
  unsigned int
  n_cell_batches() const
  {
    return layout->get_matrix_free().n_cell_batches();
  }

  unsigned int
  n_active_lanes(unsigned int const batch) const
  {
    return layout->get_matrix_free().n_active_entries_per_cell_batch(batch);
  }

  // local slot indices of component c of copy i of a cell
  unsigned int const *
  get_slots(unsigned int const cell, unsigned int const i, unsigned int const c) const
  {
    return &cell_slots[((cell * n_copies + i) * n_components + c) * n_q];
  }

public:
  /*
   * Values of the slots of `level` (this level or a coarser one) of copy i
   * and component c of the cells of a cell batch, zero for slots on the
   * patch boundary and inactive lanes.
   */
  static void
  gather(VectorType const &      src,
         unsigned int const      batch,
         unsigned int const      n_active,
         unsigned int const      i,
         unsigned int const      c,
         ContinuousLevel const & level,
         LocalVector &           values)
  {
    for(unsigned int a = 0; a < level.n_q; ++a)
      values[a] = 0.0;
    for(unsigned int lane = 0; lane < n_active; ++lane)
    {
      unsigned int const * slots = level.get_slots(batch * n_lanes + lane, i, c);
      for(unsigned int a = 0; a < level.n_q; ++a)
        if(slots[a] != dealii::numbers::invalid_unsigned_int)
          values[a][lane] = src.local_element(slots[a]);
    }
  }

  /*
   * dst += values on the slots of copy i and component c of the cells of a
   * cell batch.
   */
  void
  scatter_add(VectorType &        dst,
              unsigned int const  batch,
              unsigned int const  n_active,
              unsigned int const  i,
              unsigned int const  c,
              LocalVector const & values) const
  {
    for(unsigned int lane = 0; lane < n_active; ++lane)
    {
      unsigned int const * slots = get_slots(batch * n_lanes + lane, i, c);
      for(unsigned int a = 0; a < n_q; ++a)
        if(slots[a] != dealii::numbers::invalid_unsigned_int)
          dst.local_element(slots[a]) += values[a][lane];
    }
  }

private:
  /*
   * Interpolation matrix from the element of the coarser level `coarse` to
   * the support points of this level.
   */
  BatchMatrix<Number> const &
  get_embedding_from(ContinuousLevel const & coarse) const
  {
    if(embedding_from_coarser_degree != coarse.degree)
    {
      embedding_from_coarser.reinit(
        compute_interpolation_matrix(*coarse.fe, fe->get_unit_support_points()));
      embedding_from_coarser_degree = coarse.degree;
    }
    return embedding_from_coarser;
  }

  /*
   * Vertices of the reference cell contained in the mesh entity of each
   * degree of freedom of the continuous element, from the element's ordering
   * of the degrees of freedom: vertices, lines, faces (3d), interior.
   */
  void
  setup_dof_vertices()
  {
    auto const reference_cell = fe->reference_cell();

    dof_vertices.assign(n_q, {});
    unsigned int a   = 0;
    auto const   add = [&](unsigned int const n_dofs, std::vector<unsigned int> const & vertices) {
      for(unsigned int k = 0; k < n_dofs; ++k)
        dof_vertices[a++] = vertices;
    };

    for(unsigned int const v : reference_cell.vertex_indices())
      add(fe->n_dofs_per_vertex(), {v});

    for(unsigned int const line : reference_cell.line_indices())
      add(fe->n_dofs_per_line(),
          {reference_cell.line_to_cell_vertices(line, 0),
           reference_cell.line_to_cell_vertices(line, 1)});

    std::vector<unsigned int> all_vertices;
    for(unsigned int const v : reference_cell.vertex_indices())
      all_vertices.push_back(v);

    if constexpr(dim == 3)
    {
      for(unsigned int const face : reference_cell.face_indices())
      {
        std::vector<unsigned int> vertices;
        for(unsigned int const v : reference_cell.face_reference_cell(face).vertex_indices())
          vertices.push_back(reference_cell.face_to_cell_vertices(
            face, v, dealii::numbers::default_geometric_orientation));
        add(fe->n_dofs_per_quad(face), vertices);
      }
      add(fe->n_dofs_per_hex(), all_vertices);
    }
    else
    {
      add(fe->n_dofs_per_quad(), all_vertices);
    }

    AssertThrow(a == n_q, dealii::ExcInternalError());

    for(auto & vertices : dof_vertices)
      std::sort(vertices.begin(), vertices.end());

    face_vertices.assign(reference_cell.n_faces(), {});
    for(unsigned int const f : reference_cell.face_indices())
    {
      for(unsigned int const v : reference_cell.face_reference_cell(f).vertex_indices())
        face_vertices[f].push_back(reference_cell.face_to_cell_vertices(
          f, v, dealii::numbers::default_geometric_orientation));
      std::sort(face_vertices[f].begin(), face_vertices[f].end());
    }

    face_dofs.resize(reference_cell.n_faces());
    for(unsigned int const f : reference_cell.face_indices())
    {
      face_dofs[f].clear();
      for(unsigned int k = 0; k < fe->n_dofs_per_face(f); ++k)
        face_dofs[f].push_back(fe->face_to_cell_index(k, f));
    }
  }

  void
  setup_slots()
  {
    auto const &   tria     = layout->dof_handler_patches.get_triangulation();
    bool const     on_level = layout->on_level;
    MPI_Comm const comm     = layout->patch_partitioner->get_mpi_communicator();

    dof_handler.reinit(tria);
    dof_handler.distribute_dofs(*fe);
    if(on_level)
      dof_handler.distribute_mg_dofs();

    setup_hanging_blocked_dofs();

    dealii::IndexSet const & owned_dofs = get_owned_dofs();
    AssertThrow(owned_dofs.n_intervals() <= 1,
                dealii::ExcMessage("Owned degrees of freedom are expected to be contiguous."));
    dealii::types::global_dof_index const first_owned =
      owned_dofs.n_elements() > 0 ? owned_dofs.nth_index_in_set(0) : 0;

    // global dofs of each cell
    unsigned int const                           n_cells = layout->n_cells;
    std::vector<dealii::types::global_dof_index> cell_dofs(n_cells * n_q,
                                                           dealii::numbers::invalid_dof_index);
    std::vector<dealii::types::global_dof_index> dofs;
    for(unsigned int cell = 0; cell < n_cells; ++cell)
    {
      if(not layout->is_cell_valid(cell))
        continue;
      auto const [tria_level, tria_index] = layout->cell_level_index[cell];
      get_dof_indices(dof_handler, on_level, tria_level, tria_index, dofs);
      std::copy(dofs.begin(), dofs.end(), cell_dofs.begin() + cell * n_q);
    }

    // number of slots of each owned dof, global offsets
    std::vector<unsigned int> n_slots_owned(owned_dofs.n_elements(), 0);
    if(free_on_domain_boundary)
    {
      setup_slot_patches();
      for(unsigned int k = 0; k < n_slots_owned.size(); ++k)
        n_slots_owned[k] = get_slot_patches(first_owned + k).size();
    }
    else
    {
      for(unsigned int cell = 0; cell < n_cells; ++cell)
        if(layout->is_cell_valid(cell))
          for(unsigned int a = 0; a < n_q; ++a)
          {
            dealii::types::global_dof_index const g = cell_dofs[cell * n_q + a];
            if(owned_dofs.is_element(g) and not is_dof_hanging_blocked(g))
              n_slots_owned[g - first_owned] = dof_vertices[a].size();
          }
    }

    dealii::types::global_dof_index              local_total = 0;
    std::vector<dealii::types::global_dof_index> offsets_owned(n_slots_owned.size());
    for(unsigned int k = 0; k < n_slots_owned.size(); ++k)
    {
      offsets_owned[k] = local_total;
      local_total += n_slots_owned[k];
    }

    auto const [shift, global_total] =
      dealii::Utilities::MPI::partial_and_total_sum(local_total, comm);

    // offsets of ghost dofs via a vector over the dofs of the continuous
    // element
    dealii::IndexSet relevant_dofs(owned_dofs.size());
    {
      std::vector<dealii::types::global_dof_index> ghosts;
      for(auto const g : cell_dofs)
        if(g != dealii::numbers::invalid_dof_index and not owned_dofs.is_element(g))
          ghosts.push_back(g);
      std::sort(ghosts.begin(), ghosts.end());
      ghosts.erase(std::unique(ghosts.begin(), ghosts.end()), ghosts.end());
      relevant_dofs.add_indices(ghosts.begin(), ghosts.end());
      relevant_dofs.compress();
    }
    owned_dof_offsets.resize(offsets_owned.size());
    for(unsigned int k = 0; k < offsets_owned.size(); ++k)
      owned_dof_offsets[k] = shift + offsets_owned[k];

    dealii::LinearAlgebra::distributed::Vector<double> const offsets =
      get_dof_offsets(relevant_dofs);

    // slots of each cell copy
    auto const slot_index =
      [&](unsigned int const cell, unsigned int const a, unsigned int const i) {
        dealii::types::global_dof_index const g = cell_dofs[cell * n_q + a];
        return compute_slot_index(a,
                                  i,
                                  &layout->cell_patch_dofs[cell * n_copies],
                                  g,
                                  dealii::types::global_dof_index(offsets[g] + 0.5));
      };

    std::vector<dealii::types::global_dof_index> global_slots(n_cells * n_copies * n_q,
                                                              dealii::numbers::invalid_dof_index);
    std::vector<dealii::types::global_dof_index> ghost_slots;
    dealii::IndexSet                             owned_slots(global_total * n_components);
    owned_slots.add_range(shift * n_components, (shift + local_total) * n_components);
    owned_slots.compress();

    for(unsigned int cell = 0; cell < n_cells; ++cell)
      if(layout->is_cell_valid(cell))
        for(unsigned int i = 0; i < n_copies; ++i)
          for(unsigned int a = 0; a < n_q; ++a)
          {
            dealii::types::global_dof_index const s       = slot_index(cell, a, i);
            global_slots[(cell * n_copies + i) * n_q + a] = s;
            if(s != dealii::numbers::invalid_dof_index)
              for(unsigned int c = 0; c < n_components; ++c)
                if(not owned_slots.is_element(s * n_components + c))
                  ghost_slots.push_back(s * n_components + c);
          }

    std::sort(ghost_slots.begin(), ghost_slots.end());
    ghost_slots.erase(std::unique(ghost_slots.begin(), ghost_slots.end()), ghost_slots.end());
    dealii::IndexSet ghost_set(global_total * n_components);
    ghost_set.add_indices(ghost_slots.begin(), ghost_slots.end());
    ghost_set.compress();

    partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(owned_slots, ghost_set, comm);

    cell_slots.assign(n_cells * n_copies * n_components * n_q,
                      dealii::numbers::invalid_unsigned_int);
    std::vector<unsigned int> owned_slot_patch(partitioner->locally_owned_size(),
                                               dealii::numbers::invalid_unsigned_int);
    for(unsigned int cell = 0; cell < n_cells; ++cell)
      if(layout->is_cell_valid(cell))
        for(unsigned int i = 0; i < n_copies; ++i)
          for(unsigned int a = 0; a < n_q; ++a)
          {
            dealii::types::global_dof_index const s = global_slots[(cell * n_copies + i) * n_q + a];
            if(s == dealii::numbers::invalid_dof_index)
              continue;
            for(unsigned int c = 0; c < n_components; ++c)
            {
              unsigned int const local = partitioner->global_to_local(s * n_components + c);
              cell_slots[((cell * n_copies + i) * n_components + c) * n_q + a] = local;
              if(local < owned_slot_patch.size())
                owned_slot_patch[local] = layout->cell_patch[cell * n_copies + i];
            }
          }

    for(auto const patch : owned_slot_patch)
      AssertThrow(patch != dealii::numbers::invalid_unsigned_int,
                  dealii::ExcMessage("Slot without patch."));

    // multiplicity: number of cells sharing a slot
    inverse_multiplicity.reinit(partitioner);
    for(auto const slot : cell_slots)
      if(slot != dealii::numbers::invalid_unsigned_int)
        inverse_multiplicity.local_element(slot) += 1.0;
    inverse_multiplicity.compress(dealii::VectorOperation::add);
    for(unsigned int k = 0; k < inverse_multiplicity.locally_owned_size(); ++k)
      inverse_multiplicity.local_element(k) = 1.0 / inverse_multiplicity.local_element(k);
    inverse_multiplicity.update_ghost_values();

    // patch space: consecutive slots of the same patch form a segment
    std::vector<typename PatchSpace<BlockVectorType>::Segment> segments;
    for(unsigned int k = 0; k < owned_slot_patch.size(); ++k)
    {
      if(not segments.empty() and segments.back().patch == owned_slot_patch[k] and
         segments.back().start + segments.back().length == k)
        ++segments.back().length;
      else
        segments.push_back({0, k, 1, owned_slot_patch[k]});
    }
    space.reinit(layout->reduction, segments, [&](BlockVectorType & v) {
      initialize_dof_vector(v);
    });

    temp.reinit(0);
  }

  /*
   * Locally owned degrees of freedom of the continuous element.
   */
  dealii::IndexSet const &
  get_owned_dofs() const
  {
    return layout->on_level ? dof_handler.locally_owned_mg_dofs(layout->level) :
                              dof_handler.locally_owned_dofs();
  }

  /*
   * Global index of the first slot of each degree of freedom of the
   * continuous element in `relevant_dofs` (ghost entries) and of the locally
   * owned ones. The indices are stored as double, which is exact up to 2^53.
   */
  dealii::LinearAlgebra::distributed::Vector<double>
  get_dof_offsets(dealii::IndexSet const & relevant_dofs) const
  {
    dealii::LinearAlgebra::distributed::Vector<double> offsets(
      get_owned_dofs(), relevant_dofs, layout->patch_partitioner->get_mpi_communicator());
    for(unsigned int k = 0; k < owned_dof_offsets.size(); ++k)
      offsets.local_element(k) = double(owned_dof_offsets[k]);
    offsets.update_ghost_values();
    return offsets;
  }

  /*
   * Global slot index of dof a of the continuous element, with global index
   * g, for copy i of a cell with the global patch numbers `patch_dofs`
   * (n_copies entries) and the global index `offset` of the first slot of the
   * degree of freedom, or invalid_dof_index if the patch of vertex i has no
   * slot of g. The slots of a degree of freedom are ordered by the global
   * patch numbers of their patches.
   */
  dealii::types::global_dof_index
  compute_slot_index(unsigned int const                            a,
                     unsigned int const                            i,
                     dealii::types::global_dof_index const * const patch_dofs,
                     dealii::types::global_dof_index const         g,
                     dealii::types::global_dof_index const         offset) const
  {
    if(is_dof_hanging_blocked(g))
      return dealii::numbers::invalid_dof_index;

    if(free_on_domain_boundary)
    {
      dealii::ArrayView<dealii::types::global_dof_index const> const patches = get_slot_patches(g);
      auto const it = std::lower_bound(patches.begin(), patches.end(), patch_dofs[i]);
      if(it == patches.end() or *it != patch_dofs[i])
        return dealii::numbers::invalid_dof_index;
      return offset + (it - patches.begin());
    }

    auto const & vertices = dof_vertices[a];
    if(not std::binary_search(vertices.begin(), vertices.end(), i))
      return dealii::numbers::invalid_dof_index;

    unsigned int rank = 0;
    for(unsigned int const ii : vertices)
      if(patch_dofs[ii] < patch_dofs[i])
        ++rank;

    return offset + rank;
  }

  /*
   * Sorted global patch numbers of the patches with a slot of the degree of
   * freedom g, a locally owned degree of freedom or one of a ghost cell (only
   * with free_on_domain_boundary).
   */
  dealii::ArrayView<dealii::types::global_dof_index const>
  get_slot_patches(dealii::types::global_dof_index const g) const
  {
    dealii::types::global_dof_index const * const begin =
      slot_patches.data() + std::size_t(slot_patch_partitioner->global_to_local(g)) * max_slots;
    unsigned int n = 0;
    while(n < max_slots and begin[n] != dealii::numbers::invalid_dof_index)
      ++n;
    return dealii::ArrayView<dealii::types::global_dof_index const>(begin, n);
  }

  /*
   * For free_on_domain_boundary: the patches with a slot of each degree of
   * freedom g of the locally owned and ghost cells, see reinit_slots(). With
   * the entity E of g, the patch around vertex v has a slot of g if a cell of
   * the patch contains E and
   * - E contains v, or
   * - no face of a cell containing E and v contains E, does not contain v
   *   and is in the interior of the domain, and the patch has a face that
   *   does not contain v and is in the interior of the domain.
   * The owner of g decides with its locally owned and ghost cells: in the
   * second case, all cells containing E also contain v (the cells around E
   * are connected through faces containing E), so v is a vertex of a locally
   * owned cell, and the ghost layer contains all cells around E and v. The
   * lists of the other degrees of freedom of the ghost cells come from their
   * owners, as max_slots values per degree of freedom in a ghosted vector.
   */
  void
  setup_slot_patches()
  {
    bool const               on_level       = layout->on_level;
    MPI_Comm const           comm           = layout->patch_partitioner->get_mpi_communicator();
    auto const               reference_cell = fe->reference_cell();
    dealii::IndexSet const & owned_dofs     = get_owned_dofs();
    unsigned int const       n_owned        = owned_dofs.n_elements();

    // per locally owned dof: patches of the vertices of its entity, patches
    // of the other vertices of the cells containing the entity, and those of
    // the latter with a face in the interior of the domain containing the
    // entity but not the vertex
    std::vector<std::vector<dealii::types::global_dof_index>> through(n_owned), candidates(n_owned),
      blocked(n_owned);

    // patches with a face in the interior of the domain that does not
    // contain the patch vertex
    std::vector<dealii::types::global_dof_index> bounded_patches;

    std::vector<dealii::types::global_dof_index> ghost_dofs, dofs, patch_dofs;

    auto const add_cell = [&](auto const & cell) {
      get_dof_indices(dof_handler, on_level, cell->level(), cell->index(), dofs);
      get_dof_indices(
        layout->dof_handler_patches, on_level, cell->level(), cell->index(), patch_dofs);

      for(unsigned int const f : reference_cell.face_indices())
        if(not cell->at_boundary(f))
          for(unsigned int const i : reference_cell.vertex_indices())
            if(not std::binary_search(face_vertices[f].begin(), face_vertices[f].end(), i))
              bounded_patches.push_back(patch_dofs[i]);

      for(unsigned int a = 0; a < n_q; ++a)
      {
        if(not owned_dofs.is_element(dofs[a]))
        {
          ghost_dofs.push_back(dofs[a]);
          continue;
        }

        unsigned int const k        = owned_dofs.index_within_set(dofs[a]);
        auto const &       vertices = dof_vertices[a];
        for(unsigned int const i : reference_cell.vertex_indices())
        {
          if(std::binary_search(vertices.begin(), vertices.end(), i))
          {
            through[k].push_back(patch_dofs[i]);
            continue;
          }

          candidates[k].push_back(patch_dofs[i]);
          for(unsigned int const f : reference_cell.face_indices())
            if(not cell->at_boundary(f) and
               std::includes(face_vertices[f].begin(),
                             face_vertices[f].end(),
                             vertices.begin(),
                             vertices.end()) and
               not std::binary_search(face_vertices[f].begin(), face_vertices[f].end(), i))
              blocked[k].push_back(patch_dofs[i]);
        }
      }
    };

    if(on_level)
    {
      for(auto const & cell : dof_handler.mg_cell_iterators_on_level(layout->level))
        if(cell->is_locally_owned_on_level() or cell->is_ghost_on_level())
          add_cell(cell);
    }
    else
    {
      for(auto const & cell : dof_handler.active_cell_iterators())
        if(cell->is_locally_owned() or cell->is_ghost())
          add_cell(cell);
    }

    auto const sort_unique = [](std::vector<dealii::types::global_dof_index> & v) {
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
    };
    sort_unique(bounded_patches);
    sort_unique(ghost_dofs);

    std::vector<std::vector<dealii::types::global_dof_index>> patches(n_owned);
    unsigned int                                              local_max_slots = 0;
    for(unsigned int k = 0; k < n_owned; ++k)
    {
      if(is_dof_hanging_blocked(owned_dofs.nth_index_in_set(k)))
      {
        patches[k].clear();
        continue;
      }

      sort_unique(through[k]);
      sort_unique(candidates[k]);
      sort_unique(blocked[k]);

      patches[k] = through[k];
      for(auto const p : candidates[k])
        if(not std::binary_search(blocked[k].begin(), blocked[k].end(), p) and
           std::binary_search(bounded_patches.begin(), bounded_patches.end(), p))
          patches[k].push_back(p);
      std::sort(patches[k].begin(), patches[k].end());

      local_max_slots = std::max<unsigned int>(local_max_slots, patches[k].size());
    }
    max_slots = dealii::Utilities::MPI::max(local_max_slots, comm);

    dealii::IndexSet ghost_set(owned_dofs.size());
    ghost_set.add_indices(ghost_dofs.begin(), ghost_dofs.end());
    ghost_set.compress();
    slot_patch_partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(owned_dofs, ghost_set, comm);

    // index g * max_slots + r for entry r of dof g keeps the local ordering of
    // slot_patch_partitioner
    AssertThrow(owned_dofs.size() <= dealii::numbers::invalid_dof_index / std::max(max_slots, 1u),
                dealii::ExcMessage("Too many slots per degree of freedom for the index type."));
    auto const expand = [&](dealii::IndexSet const & set) {
      dealii::IndexSet expanded(set.size() * max_slots);
      for(auto const g : set)
        expanded.add_range(g * max_slots, (g + 1) * max_slots);
      expanded.compress();
      return expanded;
    };

    // patch numbers as double, exact up to 2^53, -1 for unused entries
    dealii::LinearAlgebra::distributed::Vector<double> values(expand(owned_dofs),
                                                              expand(ghost_set),
                                                              comm);
    for(unsigned int k = 0; k < n_owned; ++k)
      for(unsigned int r = 0; r < max_slots; ++r)
        values.local_element(k * max_slots + r) =
          (r < patches[k].size()) ? double(patches[k][r]) : -1.0;
    values.update_ghost_values();

    slot_patches.resize(std::size_t(slot_patch_partitioner->locally_owned_size() +
                                    slot_patch_partitioner->n_ghost_indices()) *
                        max_slots);
    for(std::size_t l = 0; l < slot_patches.size(); ++l)
    {
      double const value = values.local_element(l);
      slot_patches[l]    = (value < 0.0) ? dealii::numbers::invalid_dof_index :
                                           dealii::types::global_dof_index(value + 0.5);
    }
  }

  void
  setup_hanging_blocked_dofs()
  {
    has_hanging_blocked_dofs = false;
    hanging_blocked_dofs.clear();
    hanging_blocked_partitioner.reset();

    auto const & tria = dof_handler.get_triangulation();
    if(layout->on_level or not tria.has_hanging_nodes())
      return;

    has_hanging_blocked_dofs = true;

    MPI_Comm const           comm       = layout->patch_partitioner->get_mpi_communicator();
    dealii::IndexSet const & owned_dofs = dof_handler.locally_owned_dofs();
    dealii::IndexSet const   relevant_dofs =
      dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);

    dealii::AffineConstraints<double> hanging_constraints;
    hanging_constraints.reinit(owned_dofs, relevant_dofs);
    dealii::DoFTools::make_hanging_node_constraints(dof_handler, hanging_constraints);
    hanging_constraints.close();

    dealii::IndexSet ghost_dofs = relevant_dofs;
    ghost_dofs.subtract_set(owned_dofs);
    hanging_blocked_partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(owned_dofs, ghost_dofs, comm);

    dealii::LinearAlgebra::distributed::Vector<double> flag_vec(hanging_blocked_partitioner);
    flag_vec = 0.0;

    for(auto const g : relevant_dofs)
    {
      if(not hanging_constraints.is_constrained(g))
        continue;

      flag_vec(g) += 1.0;
      auto const * entries = hanging_constraints.get_constraint_entries(g);
      if(entries != nullptr)
        for(auto const & [master_g, weight] : *entries)
          if(std::abs(weight) > 1.e-12)
            flag_vec(master_g) += 1.0;
    }

    flag_vec.compress(dealii::VectorOperation::add);
    flag_vec.update_ghost_values();

    unsigned int const n_local = hanging_blocked_partitioner->locally_owned_size() +
                                 hanging_blocked_partitioner->n_ghost_indices();
    hanging_blocked_dofs.assign(n_local, false);
    for(unsigned int l = 0; l < n_local; ++l)
      hanging_blocked_dofs[l] = (flag_vec.local_element(l) > 0.5);
  }

  bool
  is_dof_hanging_blocked(dealii::types::global_dof_index const g) const
  {
    if(not has_hanging_blocked_dofs)
      return false;
    return hanging_blocked_dofs[hanging_blocked_partitioner->global_to_local(g)];
  }

  void
  setup_face_pairs()
  {
    auto const & matrix_free   = layout->get_matrix_free();
    bool const   on_level      = layout->on_level;
    unsigned int n_inner_faces = matrix_free.n_inner_face_batches();

    std::vector<dealii::types::global_dof_index> dofs_m, dofs_p;

    face_pairs.assign(n_inner_faces, {});
    face_pairs_is_uniform.assign(n_inner_faces, true);
    face_pairs_lanes.resize(n_inner_faces);
    for(unsigned int face = 0; face < n_inner_faces; ++face)
    {
      unsigned int const n_active = matrix_free.n_active_entries_per_face_batch(face);
      for(unsigned int lane = 0; lane < n_lanes; ++lane)
        face_pairs_lanes[face][lane].clear();

      for(unsigned int lane = 0; lane < n_active; ++lane)
      {
        auto const [cell_m, face_m] =
          matrix_free.get_face_iterator(face, lane, true, layout->get_dof_index());
        auto const [cell_p, face_p] =
          matrix_free.get_face_iterator(face, lane, false, layout->get_dof_index());
        (void)face_p;

        get_dof_indices(dof_handler, on_level, cell_m->level(), cell_m->index(), dofs_m);
        get_dof_indices(dof_handler, on_level, cell_p->level(), cell_p->index(), dofs_p);

        std::vector<std::array<unsigned int, 2>> pairs;
        for(unsigned int const a : face_dofs[face_m])
          for(unsigned int b = 0; b < n_q; ++b)
            if(dofs_p[b] == dofs_m[a])
              pairs.push_back({{a, b}});

        face_pairs_lanes[face][lane] = pairs;
        if(lane == 0)
          face_pairs[face] = std::move(pairs);
        else if(face_pairs_lanes[face][lane] != face_pairs[face])
          face_pairs_is_uniform[face] = false;
      }
    }
  }

  /*
   * Values of the continuous basis functions in the discontinuous element
   * (`embedding` = interpolation into the base element), in the order of the
   * degrees of freedom of the cell integrator.
   */
  void
  setup_basis_vectors(dealii::FiniteElement<dim> const & fe_dg,
                      dealii::FullMatrix<double> const & embedding)
  {
    auto const & matrix_free = layout->get_matrix_free();

    // degree of freedom of the cell read by each integrator entry
    std::vector<unsigned int> const & integrator_to_cell =
      matrix_free.get_shape_info(layout->get_dof_index()).lexicographic_numbering;
    unsigned int const dofs_per_cell = fe_dg.n_dofs_per_cell();
    AssertDimension(integrator_to_cell.size(), dofs_per_cell);

    basis_vectors.resize(n_components * n_q);
    for(unsigned int c = 0; c < n_components; ++c)
      for(unsigned int a = 0; a < n_q; ++a)
      {
        LocalVector & vector = basis_vectors[c * n_q + a];
        vector.resize_fast(dofs_per_cell);
        for(unsigned int k = 0; k < dofs_per_cell; ++k)
        {
          auto const [component, q] = fe_dg.system_to_component_index(integrator_to_cell[k]);
          vector[k]                 = (component == c) ? Number(embedding(q, a)) : Number(0.0);
        }
      }
  }

  PatchLayout<dim, Number> const * layout = nullptr;

  unsigned int degree       = 1;
  unsigned int n_copies     = 0;
  unsigned int n_components = 1;
  unsigned int n_q          = 0;
  unsigned int n_dg         = 0;

  // continuous element of this level
  std::unique_ptr<dealii::FiniteElement<dim>> fe;

  std::vector<unsigned int> dg_positions;

  BatchMatrix<Number> embedding_to_dg;

  mutable BatchMatrix<Number> embedding_from_coarser;
  mutable unsigned int        embedding_from_coarser_degree = 0;

  // sorted vertices of the reference cell in the entity of each dof
  std::vector<std::vector<unsigned int>> dof_vertices;

  // sorted vertices of the reference cell on each face
  std::vector<std::vector<unsigned int>> face_vertices;

  // see reinit_slots()
  bool free_on_domain_boundary = false;

  // only with free_on_domain_boundary, see setup_slot_patches(): sorted
  // global patch numbers of the slots of each locally owned degree of freedom
  // and each degree of freedom of the ghost cells (local index of
  // slot_patch_partitioner), max_slots entries each, unused entries
  // invalid_dof_index
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> slot_patch_partitioner;
  unsigned int                                               max_slots = 0;
  std::vector<dealii::types::global_dof_index>               slot_patches;

  dealii::DoFHandler<dim> dof_handler;

  // global index of the first slot of each locally owned degree of freedom
  std::vector<dealii::types::global_dof_index> owned_dof_offsets;

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;

  // local slot index, ((cell * n_copies + i) * n_components + c) * n_q + a
  std::vector<unsigned int> cell_slots;

  VectorType inverse_multiplicity;

  // dofs of the continuous element on each face of the reference cell
  std::vector<std::vector<unsigned int>> face_dofs;

  // per interior face batch: (interior dof, exterior dof) of the same
  // global degree of freedom on the face
  std::vector<std::vector<std::array<unsigned int, 2>>>                      face_pairs;
  std::vector<bool>                                                          face_pairs_is_uniform;
  std::vector<std::array<std::vector<std::array<unsigned int, 2>>, n_lanes>> face_pairs_lanes;

  bool                                                       has_hanging_blocked_dofs = false;
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> hanging_blocked_partitioner;
  std::vector<bool>                                          hanging_blocked_dofs;

  std::vector<LocalVector> basis_vectors;

  PatchSpace<BlockVectorType> space;

  mutable VectorType temp;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_CONTINUOUS_LEVEL_H_ \
        */
