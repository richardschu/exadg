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
#include <vector>

// deal.II
#include <deal.II/base/polynomial.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/lac/full_matrix.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_space.h>

namespace ExaDG
{
namespace Schwarz
{
/*
 * Values of the Lagrange polynomials on the Gauss-Lobatto points of degree
 * `degree` at the points `points`: matrix[q][a] = L_a(x_q).
 */
inline dealii::FullMatrix<double>
lagrange_values(unsigned int const degree, std::vector<double> const & points)
{
  std::vector<dealii::Polynomials::Polynomial<double>> const basis =
    dealii::Polynomials::generate_complete_Lagrange_basis(
      dealii::QGaussLobatto<1>(degree + 1).get_points());

  dealii::FullMatrix<double> matrix(points.size(), degree + 1);
  for(unsigned int q = 0; q < points.size(); ++q)
    for(unsigned int a = 0; a <= degree; ++a)
      matrix(q, a) = basis[a].value(points[q]);

  return matrix;
}

inline std::vector<double>
gauss_lobatto_points(unsigned int const degree)
{
  dealii::QGaussLobatto<1> const quadrature(degree + 1);
  std::vector<double>            points(degree + 1);
  for(unsigned int q = 0; q <= degree; ++q)
    points[q] = quadrature.point(q)[0];
  return points;
}

/*
 * Applies the tensor product of the 1d matrix `matrix` (n_out x n_in) in
 * all dim directions to lexicographic values: out = (M x ... x M) in, or
 * the transpose if `transpose` is true.
 */
template<int dim, typename Number>
void
apply_tensor_product(dealii::FullMatrix<double> const & matrix,
                     bool const                         transpose,
                     Number const *                     in,
                     Number *                           out)
{
  unsigned int const n_out = transpose ? matrix.n() : matrix.m();
  unsigned int const n_in  = transpose ? matrix.m() : matrix.n();

  auto const entry = [&](unsigned int const o, unsigned int const i) {
    return transpose ? matrix(i, o) : matrix(o, i);
  };

  // extents (n_0, n_1, n_2) change from n_in to n_out direction by direction
  std::array<unsigned int, 3> extents = {{1, 1, 1}};
  for(unsigned int d = 0; d < dim; ++d)
    extents[d] = n_in;

  // scratch memory, reused between calls
  static thread_local std::vector<Number> buffer_in, buffer_out;
  buffer_in.assign(in, in + dealii::Utilities::pow(n_in, dim));

  for(unsigned int d = 0; d < dim; ++d)
  {
    std::array<unsigned int, 3> new_extents = extents;
    new_extents[d]                          = n_out;

    buffer_out.resize(new_extents[0] * new_extents[1] * new_extents[2]);

    unsigned int const stride = (d == 0) ? 1 : (d == 1 ? extents[0] : extents[0] * extents[1]);
    unsigned int const new_stride =
      (d == 0) ? 1 : (d == 1 ? new_extents[0] : new_extents[0] * new_extents[1]);
    unsigned int const n_before = stride;
    unsigned int const n_after  = (d == 0 ? extents[1] * extents[2] : (d == 1 ? extents[2] : 1));

    for(unsigned int a = 0; a < n_after; ++a)
      for(unsigned int b = 0; b < n_before; ++b)
        for(unsigned int o = 0; o < n_out; ++o)
        {
          Number sum = 0.0;
          for(unsigned int i = 0; i < n_in; ++i)
            sum += Number(entry(o, i)) * buffer_in[a * n_in * stride + i * stride + b];
          buffer_out[a * n_out * new_stride + o * new_stride + b] = sum;
        }

    extents = new_extents;
    buffer_in.swap(buffer_out);
  }

  std::copy(buffer_in.begin(), buffer_in.end(), out);
}

/*
 * Continuous patch space of degree k' for all patches at once: the
 * continuous functions on each patch that vanish on the patch boundary.
 * The degrees of freedom ("slots") are pairs (global degree of freedom g of
 * FE_Q(k'), patch vertex v) where the mesh entity carrying g contains v,
 * i.e., g is not on the boundary of the patch around v. Copy i of a cell
 * reads the slots (g, vertex i) of its degrees of freedom.
 *
 * The level operator is the Galerkin operator P^T A P of the discontinuous
 * patch operator A, where P interpolates the continuous patch functions
 * into the discontinuous patch space, see prolongate_to_dg().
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
  typedef dealii::AlignedVector<dealii::VectorizedArray<Number>>  LocalVector;

  static unsigned int const n_vertices = 1 << dim;
  static unsigned int const n_lanes    = dealii::VectorizedArray<Number>::size();

  /*
   * `dg_points` are the 1d support points of the discontinuous element (of
   * degree dg_points.size() - 1), `dg_positions[c * n_dg + q]` the position
   * of component c and lexicographic point q within the cell's degrees of
   * freedom.
   */
  void
  reinit(PatchLayout<dim, Number> const &  layout_in,
         unsigned int const                degree_in,
         unsigned int const                n_components_in,
         std::vector<double> const &       dg_points,
         std::vector<unsigned int> const & dg_positions_in)
  {
    AssertThrow(layout_in.type == PatchType::Vertex and layout_in.n_copies == n_vertices,
                dealii::ExcMessage("Continuous patch levels require vertex patches on "
                                   "hypercube cells."));

    layout       = &layout_in;
    degree       = degree_in;
    n_components = n_components_in;
    n_q          = dealii::Utilities::pow(degree + 1, dim);
    n_dg         = dealii::Utilities::pow(dg_points.size(), dim);
    dg_positions = dg_positions_in;

    embedding_to_dg = lagrange_values(degree, dg_points);

    setup_slots();
    setup_face_pairs();
    setup_basis_vectors();
  }

  unsigned int
  get_degree() const
  {
    return degree;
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

  /*
   * dst = P src, writing the copies of all locally owned cells.
   */
  void
  prolongate_to_dg(BlockVectorType & dst, BlockVectorType const & src_level) const
  {
    VectorType const & src = src_level.block(0);
    src.update_ghost_values();

    std::vector<Number> in(n_q), out(n_dg);
    for(unsigned int cell = 0; cell < layout->n_cells; ++cell)
    {
      if(not layout->is_cell_valid(cell))
        continue;

      unsigned int const start = layout->cell_dof_start[cell];
      for(unsigned int i = 0; i < n_vertices; ++i)
      {
        Number * dst_ptr = dst.block(i).begin() + start;
        for(unsigned int c = 0; c < n_components; ++c)
        {
          unsigned int const * slots =
            &cell_slots[((cell * n_vertices + i) * n_components + c) * n_q];
          for(unsigned int a = 0; a < n_q; ++a)
            in[a] = slots[a] != dealii::numbers::invalid_unsigned_int ?
                      src.local_element(slots[a]) :
                      Number(0.0);

          apply_tensor_product<dim>(embedding_to_dg, false, in.data(), out.data());

          for(unsigned int q = 0; q < n_dg; ++q)
            dst_ptr[dg_positions[c * n_dg + q]] = out[q];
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
    VectorType & dst = dst_level.block(0);
    dst.zero_out_ghost_values();

    std::vector<Number> in(n_dg), out(n_q);
    for(unsigned int cell = 0; cell < layout->n_cells; ++cell)
    {
      if(not layout->is_cell_valid(cell))
        continue;

      unsigned int const start = layout->cell_dof_start[cell];
      for(unsigned int i = 0; i < n_vertices; ++i)
      {
        Number const * src_ptr = src.block(i).begin() + start;
        for(unsigned int c = 0; c < n_components; ++c)
        {
          for(unsigned int q = 0; q < n_dg; ++q)
            in[q] = src_ptr[dg_positions[c * n_dg + q]];

          apply_tensor_product<dim>(embedding_to_dg, true, in.data(), out.data());

          unsigned int const * slots =
            &cell_slots[((cell * n_vertices + i) * n_components + c) * n_q];
          for(unsigned int a = 0; a < n_q; ++a)
            if(slots[a] != dealii::numbers::invalid_unsigned_int)
              dst.local_element(slots[a]) += out[a];
        }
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
    dealii::FullMatrix<double> const & embedding = get_embedding_from(coarse);

    VectorType const & src = src_level.block(0);
    src.update_ghost_values();
    if(temp.size() == 0)
      temp.reinit(partitioner);

    std::vector<Number> in(coarse.n_q), out(n_q);
    for(unsigned int cell = 0; cell < layout->n_cells; ++cell)
    {
      if(not layout->is_cell_valid(cell))
        continue;

      for(unsigned int i = 0; i < n_vertices; ++i)
        for(unsigned int c = 0; c < n_components; ++c)
        {
          unsigned int const * coarse_slots =
            &coarse.cell_slots[((cell * n_vertices + i) * n_components + c) * coarse.n_q];
          for(unsigned int a = 0; a < coarse.n_q; ++a)
            in[a] = coarse_slots[a] != dealii::numbers::invalid_unsigned_int ?
                      src.local_element(coarse_slots[a]) :
                      Number(0.0);

          apply_tensor_product<dim>(embedding, false, in.data(), out.data());

          // continuous functions: all cells give the same value
          unsigned int const * slots =
            &cell_slots[((cell * n_vertices + i) * n_components + c) * n_q];
          for(unsigned int a = 0; a < n_q; ++a)
            if(slots[a] != dealii::numbers::invalid_unsigned_int)
              temp.local_element(slots[a]) = out[a];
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
    dealii::FullMatrix<double> const & embedding = get_embedding_from(coarse);

    VectorType &       dst = dst_level.block(0);
    VectorType const & src = src_level.block(0);
    src.update_ghost_values();
    dst.zero_out_ghost_values();

    std::vector<Number> in(n_q), out(coarse.n_q);
    for(unsigned int cell = 0; cell < layout->n_cells; ++cell)
    {
      if(not layout->is_cell_valid(cell))
        continue;

      for(unsigned int i = 0; i < n_vertices; ++i)
        for(unsigned int c = 0; c < n_components; ++c)
        {
          unsigned int const * slots =
            &cell_slots[((cell * n_vertices + i) * n_components + c) * n_q];
          for(unsigned int a = 0; a < n_q; ++a)
            in[a] = slots[a] != dealii::numbers::invalid_unsigned_int ?
                      src.local_element(slots[a]) * inverse_multiplicity.local_element(slots[a]) :
                      Number(0.0);

          apply_tensor_product<dim>(embedding, true, in.data(), out.data());

          unsigned int const * coarse_slots =
            &coarse.cell_slots[((cell * n_vertices + i) * n_components + c) * coarse.n_q];
          for(unsigned int a = 0; a < coarse.n_q; ++a)
            if(coarse_slots[a] != dealii::numbers::invalid_unsigned_int)
              dst.local_element(coarse_slots[a]) += out[a];
        }
    }

    src.zero_out_ghost_values();
    dst.compress(dealii::VectorOperation::add);
  }

  /*
   * Interpolation matrix from the 1d basis of the coarser level `coarse`
   * to the 1d support points of this level.
   */
  dealii::FullMatrix<double> const &
  get_embedding_from(ContinuousLevel const & coarse) const
  {
    if(embedding_from_coarser.m() == 0 or embedding_from_coarser.n() != coarse.degree + 1)
      embedding_from_coarser = lagrange_values(coarse.degree, gauss_lobatto_points(degree));
    return embedding_from_coarser;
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
        for(unsigned int i = 0; i < n_vertices; ++i)
          for(unsigned int b = 0; b < n_basis; ++b)
          {
            unsigned int const slot = cell_slots[(cell * n_vertices + i) * n_basis + b];
            if(slot != dealii::numbers::invalid_unsigned_int)
              diagonal.local_element(slot) += forms[b][lane];
          }
      }
    }

    // interior faces: only slots on the face that belong to a patch
    // containing both cells contribute
    std::vector<LocalVector>  vectors_m, vectors_p;
    std::vector<unsigned int> basis_m;
    for(unsigned int face = 0; face < matrix_free.n_inner_face_batches(); ++face)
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
              cell_slots[(cell * n_vertices + pair[0]) * n_basis + basis_m[k]];
            if(slot != dealii::numbers::invalid_unsigned_int)
              diagonal.local_element(slot) += forms[k][lane];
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
        for(unsigned int i = 0; i < n_vertices; ++i)
          for(unsigned int k = 0; k < basis_m.size(); ++k)
          {
            unsigned int const slot = cell_slots[(cell * n_vertices + i) * n_basis + basis_m[k]];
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
  void
  setup_slots()
  {
    auto const &       tria     = layout->dof_handler_patches.get_triangulation();
    bool const         on_level = layout->on_level;
    unsigned int const level    = layout->level;
    MPI_Comm const     comm     = layout->patch_partitioner->get_mpi_communicator();

    dof_handler.reinit(tria);
    dof_handler.distribute_dofs(dealii::FE_Q<dim>(degree));
    if(on_level)
      dof_handler.distribute_mg_dofs();

    dealii::IndexSet const & owned_dofs =
      on_level ? dof_handler.locally_owned_mg_dofs(level) : dof_handler.locally_owned_dofs();
    AssertThrow(owned_dofs.n_intervals() <= 1,
                dealii::ExcMessage("Owned degrees of freedom are expected to be contiguous."));
    dealii::types::global_dof_index const first_owned =
      owned_dofs.n_elements() > 0 ? owned_dofs.nth_index_in_set(0) : 0;

    std::vector<unsigned int> const lexicographic_to_hierarchic =
      dealii::FETools::lexicographic_to_hierarchic_numbering<dim>(degree);

    // per cell and lexicographic dof: global dof, vertex mask of the entity
    unsigned int const                           n_cells = layout->n_cells;
    std::vector<dealii::types::global_dof_index> cell_dofs(n_cells * n_q,
                                                           dealii::numbers::invalid_dof_index);
    std::vector<dealii::types::global_dof_index> hierarchic_dofs;
    for(unsigned int cell = 0; cell < n_cells; ++cell)
    {
      if(not layout->is_cell_valid(cell))
        continue;
      auto const [tria_level, tria_index] = layout->cell_level_index[cell];
      get_dof_indices(dof_handler, on_level, tria_level, tria_index, hierarchic_dofs);
      for(unsigned int a = 0; a < n_q; ++a)
        cell_dofs[cell * n_q + a] = hierarchic_dofs[lexicographic_to_hierarchic[a]];
    }

    // compatible vertices of each lexicographic dof (vertices of its entity)
    std::vector<std::vector<unsigned int>> compatible_vertices(n_q);
    for(unsigned int a = 0; a < n_q; ++a)
    {
      for(unsigned int i = 0; i < n_vertices; ++i)
      {
        bool         compatible = true;
        unsigned int index      = a;
        for(unsigned int d = 0; d < dim; ++d)
        {
          unsigned int const position = index % (degree + 1);
          index /= (degree + 1);
          unsigned int const bit = (i >> d) & 1;
          if((position == 0 and bit == 1) or (position == degree and bit == 0))
            compatible = false;
        }
        if(compatible)
          compatible_vertices[a].push_back(i);
      }
    }

    face_dofs.resize(2 * dim);
    for(unsigned int f = 0; f < 2 * dim; ++f)
    {
      face_dofs[f].clear();
      for(unsigned int a = 0; a < n_q; ++a)
      {
        unsigned int position = a;
        for(unsigned int d = 0; d < f / 2; ++d)
          position /= (degree + 1);
        position %= (degree + 1);
        if(position == ((f % 2 == 1) ? degree : 0))
          face_dofs[f].push_back(a);
      }
    }

    // number of slots of each owned dof, global offsets
    std::vector<unsigned int> n_slots_owned(owned_dofs.n_elements(), 0);
    for(unsigned int cell = 0; cell < n_cells; ++cell)
      if(layout->is_cell_valid(cell))
        for(unsigned int a = 0; a < n_q; ++a)
        {
          dealii::types::global_dof_index const g = cell_dofs[cell * n_q + a];
          if(owned_dofs.is_element(g))
            n_slots_owned[g - first_owned] = compatible_vertices[a].size();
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

    // offsets of ghost dofs via a vector over the dofs of FE_Q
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
    dealii::LinearAlgebra::distributed::Vector<double> offsets(owned_dofs, relevant_dofs, comm);
    for(unsigned int k = 0; k < offsets_owned.size(); ++k)
      offsets.local_element(k) = double(shift + offsets_owned[k]);
    offsets.update_ghost_values();

    // slots of each cell copy
    auto const slot_index =
      [&](unsigned int const cell, unsigned int const a, unsigned int const i) {
        // rank of vertex i among the compatible vertices, by global vertex
        // number
        auto const & compatible = compatible_vertices[a];
        if(std::find(compatible.begin(), compatible.end(), i) == compatible.end())
          return dealii::numbers::invalid_dof_index;

        dealii::types::global_dof_index const v    = layout->cell_patch_dofs[cell * n_vertices + i];
        unsigned int                          rank = 0;
        for(unsigned int const ii : compatible)
          if(layout->cell_patch_dofs[cell * n_vertices + ii] < v)
            ++rank;

        dealii::types::global_dof_index const g = cell_dofs[cell * n_q + a];
        auto const offset                       = dealii::types::global_dof_index(offsets[g] + 0.5);
        return offset + rank;
      };

    std::vector<dealii::types::global_dof_index> global_slots(n_cells * n_vertices * n_q,
                                                              dealii::numbers::invalid_dof_index);
    std::vector<dealii::types::global_dof_index> ghost_slots;
    dealii::IndexSet                             owned_slots(global_total * n_components);
    owned_slots.add_range(shift * n_components, (shift + local_total) * n_components);
    owned_slots.compress();

    for(unsigned int cell = 0; cell < n_cells; ++cell)
      if(layout->is_cell_valid(cell))
        for(unsigned int i = 0; i < n_vertices; ++i)
          for(unsigned int a = 0; a < n_q; ++a)
          {
            dealii::types::global_dof_index const s         = slot_index(cell, a, i);
            global_slots[(cell * n_vertices + i) * n_q + a] = s;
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

    cell_slots.assign(n_cells * n_vertices * n_components * n_q,
                      dealii::numbers::invalid_unsigned_int);
    std::vector<unsigned int> owned_slot_patch(partitioner->locally_owned_size(),
                                               dealii::numbers::invalid_unsigned_int);
    for(unsigned int cell = 0; cell < n_cells; ++cell)
      if(layout->is_cell_valid(cell))
        for(unsigned int i = 0; i < n_vertices; ++i)
          for(unsigned int a = 0; a < n_q; ++a)
          {
            dealii::types::global_dof_index const s =
              global_slots[(cell * n_vertices + i) * n_q + a];
            if(s == dealii::numbers::invalid_dof_index)
              continue;
            for(unsigned int c = 0; c < n_components; ++c)
            {
              unsigned int const local = partitioner->global_to_local(s * n_components + c);
              cell_slots[((cell * n_vertices + i) * n_components + c) * n_q + a] = local;
              if(local < owned_slot_patch.size())
                owned_slot_patch[local] = layout->cell_patch[cell * n_vertices + i];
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

  void
  setup_face_pairs()
  {
    auto const & matrix_free = layout->get_matrix_free();
    bool const   on_level    = layout->on_level;

    std::vector<unsigned int> const lexicographic_to_hierarchic =
      dealii::FETools::lexicographic_to_hierarchic_numbering<dim>(degree);

    auto const lexicographic_dofs = [&](auto const & cell_it) {
      std::vector<dealii::types::global_dof_index> hierarchic, lexicographic(n_q);
      get_dof_indices(dof_handler, on_level, cell_it->level(), cell_it->index(), hierarchic);
      for(unsigned int a = 0; a < n_q; ++a)
        lexicographic[a] = hierarchic[lexicographic_to_hierarchic[a]];
      return lexicographic;
    };

    face_pairs.assign(matrix_free.n_inner_face_batches(), {});
    for(unsigned int face = 0; face < matrix_free.n_inner_face_batches(); ++face)
    {
      for(unsigned int lane = 0; lane < matrix_free.n_active_entries_per_face_batch(face); ++lane)
      {
        auto const [cell_m, face_m] =
          matrix_free.get_face_iterator(face, lane, true, layout->get_dof_index());
        auto const [cell_p, face_p] =
          matrix_free.get_face_iterator(face, lane, false, layout->get_dof_index());
        (void)face_p;

        std::vector<dealii::types::global_dof_index> const dofs_m = lexicographic_dofs(cell_m);
        std::vector<dealii::types::global_dof_index> const dofs_p = lexicographic_dofs(cell_p);

        std::vector<std::array<unsigned int, 2>> pairs;
        for(unsigned int const a : face_dofs[face_m])
          for(unsigned int b = 0; b < n_q; ++b)
            if(dofs_p[b] == dofs_m[a])
              pairs.push_back({{a, b}});

        if(lane == 0)
          face_pairs[face] = pairs;
        else
          AssertThrow(pairs == face_pairs[face],
                      dealii::ExcMessage("Face dof pairs differ within a face batch."));
      }
    }
  }

  void
  setup_basis_vectors()
  {
    // DG values of the continuous basis functions: E e_a in component c
    unsigned int const dofs_per_cell = n_components * n_dg;
    basis_vectors.resize(n_components * n_q);

    std::vector<Number> in(n_q, 0.0), out(n_dg);
    for(unsigned int c = 0; c < n_components; ++c)
      for(unsigned int a = 0; a < n_q; ++a)
      {
        std::fill(in.begin(), in.end(), Number(0.0));
        in[a] = 1.0;
        apply_tensor_product<dim>(embedding_to_dg, false, in.data(), out.data());

        // integrator order: component-wise lexicographic
        LocalVector & vector = basis_vectors[c * n_q + a];
        vector.resize_fast(dofs_per_cell);
        for(unsigned int k = 0; k < dofs_per_cell; ++k)
          vector[k] = 0.0;
        for(unsigned int q = 0; q < n_dg; ++q)
          vector[c * n_dg + q] = out[q];
      }
  }

  PatchLayout<dim, Number> const * layout = nullptr;

  unsigned int degree       = 1;
  unsigned int n_components = 1;
  unsigned int n_q          = 0;
  unsigned int n_dg         = 0;

  std::vector<unsigned int> dg_positions;

  dealii::FullMatrix<double> embedding_to_dg;

  mutable dealii::FullMatrix<double> embedding_from_coarser;

  dealii::DoFHandler<dim> dof_handler;

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;

  // local slot index, ((cell * n_vertices + i) * n_components + c) * n_q + a
  std::vector<unsigned int> cell_slots;

  VectorType inverse_multiplicity;

  // lexicographic dofs on each face of the reference cell
  std::vector<std::vector<unsigned int>> face_dofs;

  // per interior face batch: (interior dof, exterior dof) of the same
  // global degree of freedom on the face
  std::vector<std::vector<std::array<unsigned int, 2>>> face_pairs;

  std::vector<LocalVector> basis_vectors;

  PatchSpace<BlockVectorType> space;

  mutable VectorType temp;
};

} // namespace Schwarz
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PATCH_CONTINUOUS_LEVEL_H_ \
        */
