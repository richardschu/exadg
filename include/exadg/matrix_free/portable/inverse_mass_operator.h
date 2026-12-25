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

#ifndef EXADG_MATRIX_FREE_PORTABLE_INVERSE_MASS_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_INVERSE_MASS_OPERATOR_H_

// deal.II
#include <deal.II/lac/full_matrix.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/shape_info.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/matrix_free/portable/matrix_free.h>
#include <exadg/matrix_free/portable/vector.h>

// C/C++
#include <algorithm>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Inverse mass operator on the device for discontinuous tensor-product elements on hypercubes with
 * `degree + 1` quadrature points per direction. The matrix of the shape functions S is square in
 * this case, i.e. the inverse of the mass matrix S^T (J w) S is applied exactly by sum
 * factorization.
 */
template<int dim, int degree, int n_components, typename Number>
class InverseMassOperator
{
public:
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;
  typedef VectorDevice<Number>                       VectorType;

  static constexpr unsigned int n                = degree + 1;
  static constexpr unsigned int n_dofs           = dealii::Utilities::pow(n, dim);
  static constexpr unsigned int n_lines          = dealii::Utilities::pow(n, dim - 1);
  static constexpr unsigned int n_lines_per_cell = n_components * n_lines;

  /**
   * `matrix_free` may use another number type.
   */
  template<typename NumberHost>
  void
  initialize(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
             unsigned int const                          dof_index,
             unsigned int const                          quad_index,
             dealii::Utilities::MPI::Partitioner const & partitioner)
  {
    this->dof_index  = dof_index;
    this->quad_index = quad_index;

    dealii::FiniteElement<dim> const & fe = matrix_free.get_dof_handler(dof_index).get_fe();
    AssertThrow(fe.n_dofs_per_vertex() == 0 and fe.degree == degree and
                  fe.n_components() == n_components,
                dealii::ExcMessage("Finite element does not match."));
    AssertThrow(matrix_free.get_n_q_points(quad_index) == n_dofs,
                dealii::ExcMessage("Number of quadrature points does not match."));

    dealii::Quadrature<1> const quadrature =
      matrix_free.get_quadrature(quad_index).get_tensor_basis()[0];
    dealii::internal::MatrixFreeFunctions::ShapeInfo<Number> const shape_info(quadrature, fe);

    dealii::FullMatrix<double> shape(n, n), inverse(n, n);
    for(unsigned int i = 0; i < n; ++i)
      for(unsigned int q = 0; q < n; ++q)
        shape(q, i) = shape_info.data.front().shape_values[i * n + q];
    inverse.invert(shape);

    data.inverse_shape = Kokkos::View<Number[n][n], MemorySpace>("inverse_shape");
    auto const matrix  = Kokkos::create_mirror_view(data.inverse_shape);
    for(unsigned int i = 0; i < n; ++i)
      for(unsigned int q = 0; q < n; ++q)
        matrix(i, q) = inverse(i, q);
    Kokkos::deep_copy(data.inverse_shape, matrix);

    n_cells = 0;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
      n_cells += matrix_free.n_active_entries_per_cell_batch(batch);

    data.first_dof       = Kokkos::View<unsigned int *, MemorySpace>("first_dof", n_cells);
    auto const first_dof = Kokkos::create_mirror_view(data.first_dof);

    std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());

    unsigned int cell = 0;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v, ++cell)
      {
        matrix_free.get_cell_iterator(batch, v, dof_index)->get_dof_indices(dof_indices);
        first_dof(cell) = partitioner.global_to_local(dof_indices[0]);
        for(unsigned int i = 0; i < dof_indices.size(); ++i)
          AssertThrow(shape_info.lexicographic_numbering[i] == i and
                        partitioner.global_to_local(dof_indices[i]) == first_dof(cell) + i,
                      dealii::ExcMessage("The numbering of this element is not implemented."));
      }
    Kokkos::deep_copy(data.first_dof, first_dof);

    update(matrix_free);
  }

  /**
   * Copies the geometry after the mesh has been moved and `matrix_free` has been updated.
   */
  template<typename NumberHost>
  void
  update(dealii::MatrixFree<dim, NumberHost> const & matrix_free)
  {
    // One factor per cell if the Jacobian is constant (relative to the quadrature weights), all
    // quadrature points otherwise.
    std::vector<unsigned int> offsets_vector(n_cells);
    std::vector<Number>       values;
    values.reserve(n_cells);

    auto const & weights = matrix_free.get_quadrature(quad_index).get_weights();

    CellIntegrator<dim, 1, NumberHost> integrator(matrix_free, dof_index, quad_index);

    data.is_constant       = Kokkos::View<bool *, MemorySpace>("is_constant", n_cells);
    auto const is_constant = Kokkos::create_mirror_view(data.is_constant);

    unsigned int cell = 0;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    {
      integrator.reinit(batch);
      bool const constant =
        integrator.get_cell_type() <= dealii::internal::MatrixFreeFunctions::affine;
      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v, ++cell)
      {
        offsets_vector[cell] = values.size();
        is_constant(cell)    = constant;
        for(unsigned int q = 0; q < (constant ? 1 : n_dofs); ++q)
          values.push_back(NumberHost(weights[q]) / integrator.JxW(q)[v]);
      }
    }
    Kokkos::deep_copy(data.is_constant, is_constant);

    copy(data.offsets, "offsets", offsets_vector);
    copy(data.inverse_J, "inverse_J", values);

    std::vector<Number> inverse_weights(n_dofs);
    for(unsigned int q = 0; q < n_dofs; ++q)
      inverse_weights[q] = Number(1.0) / Number(weights[q]);
    copy(data.inverse_weights, "inverse_weights", inverse_weights);
  }

  /**
   * `dst` and `src` may be the same vector.
   */
  void
  apply(VectorType & dst, VectorType const & src) const
  {
    if(n_cells == 0)
      return;

    typedef Kokkos::TeamPolicy<ExecutionSpace> TeamPolicy;

    // one thread per line of nodes
    unsigned int const max_cells = Batched::default_batch_size(n_lines, n_components == 1 ? 64 : 1);

    Kernel const kernel{data, n_cells, max_cells, src.get_values(), dst.get_values()};

    unsigned int const league_size  = (n_cells + max_cells - 1) / max_cells;
    auto const         scratch_size = Kokkos::PerTeam(Kernel::scratch_size(max_cells));

    TeamPolicy probe(league_size, Kokkos::AUTO);
    probe.set_scratch_size(0, scratch_size);
    int const team_size =
      std::min<int>(probe.team_size_max(kernel, Kokkos::ParallelForTag()), max_cells * n_lines);

    TeamPolicy policy(league_size, team_size);
    policy.set_scratch_size(0, scratch_size);
    Kokkos::parallel_for("ExaDG::Portable::InverseMassOperator", policy, kernel);
    Kokkos::fence();
  }

private:
  struct Data
  {
    Kokkos::View<Number[n][n], MemorySpace>   inverse_shape;
    Kokkos::View<unsigned int *, MemorySpace> first_dof;
    Kokkos::View<unsigned int *, MemorySpace> offsets;
    Kokkos::View<bool *, MemorySpace>         is_constant;
    Kokkos::View<Number *, MemorySpace>       inverse_J;
    Kokkos::View<Number *, MemorySpace>       inverse_weights;
  };

  struct Kernel
  {
    typedef typename Kokkos::TeamPolicy<ExecutionSpace>::member_type TeamMember;

    static std::size_t
    scratch_size(unsigned int const n_cells)
    {
      return n_cells * n_components * n_dofs * sizeof(Number) + 64;
    }

    DEAL_II_HOST_DEVICE void
    operator()(TeamMember const & team_member) const
    {
      unsigned int const first = team_member.league_rank() * max_cells;
      unsigned int const size  = Kokkos::min(max_cells, n_cells - first);

      Number * const values = static_cast<Number *>(team_member.team_scratch(0).get_shmem_aligned(
        max_cells * n_components * n_dofs * sizeof(Number), alignof(Number)));

      // transposed inverse of the shape functions, starting from the vector
      apply_direction<0, true>(team_member,
                               size,
                               values,
                               [&](unsigned int const cell, unsigned int const i) {
                                 return src[data.first_dof(first + cell) + i];
                               });
      apply_all_directions<1, true>(team_member, size, values);

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, size * n_components * n_dofs),
                           [&](int const i) {
                             unsigned int const cell = first + i / (n_components * n_dofs);
                             unsigned int const q    = i % n_dofs;
                             values[i] *= data.inverse_weights(q) *
                                          data.inverse_J(data.offsets(cell) +
                                                         (data.is_constant(cell) ? 0 : q));
                           });
      team_member.team_barrier();

      auto const read = [&](unsigned int const cell, unsigned int const i) {
        return values[cell * n_components * n_dofs + i];
      };
      apply_direction<0, false>(team_member, size, values, read);
      apply_all_directions<1, false>(team_member, size, values);

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, size * n_components * n_dofs),
                           [&](int const i) {
                             unsigned int const cell = i / (n_components * n_dofs);
                             dst[data.first_dof(first + cell) + i % (n_components * n_dofs)] =
                               values[i];
                           });
      team_member.team_barrier();
    }

    template<int direction, bool transpose>
    DEAL_II_HOST_DEVICE void
    apply_all_directions(TeamMember const & team_member,
                         unsigned int const size,
                         Number * const     values) const
    {
      if constexpr(direction < dim)
      {
        apply_direction<direction, transpose>(team_member,
                                              size,
                                              values,
                                              [&](unsigned int const cell, unsigned int const i) {
                                                return values[cell * n_components * n_dofs + i];
                                              });
        apply_all_directions<direction + 1, transpose>(team_member, size, values);
      }
    }

    template<int direction, bool transpose, typename Read>
    DEAL_II_HOST_DEVICE void
    apply_direction(TeamMember const & team_member,
                    unsigned int const size,
                    Number * const     values,
                    Read const &       read) const
    {
      unsigned int constexpr stride = dealii::Utilities::pow(n, direction);

      Kokkos::parallel_for(
        Kokkos::TeamThreadRange(team_member, size * n_lines_per_cell), [&](int const index) {
          unsigned int const cell = index / n_lines_per_cell;
          unsigned int const c    = (index / n_lines) % n_components;
          unsigned int const line = index % n_lines;

          // first node of the line
          unsigned int const begin = c * n_dofs + (line / stride) * stride * n + line % stride;

          Number in[n];
          for(unsigned int i = 0; i < n; ++i)
            in[i] = read(cell, begin + i * stride);
          for(unsigned int i = 0; i < n; ++i)
          {
            Number sum = 0.0;
            for(unsigned int j = 0; j < n; ++j)
              sum += (transpose ? data.inverse_shape(j, i) : data.inverse_shape(i, j)) * in[j];
            values[cell * n_components * n_dofs + begin + i * stride] = sum;
          }
        });
      team_member.team_barrier();
    }

    Data data;

    unsigned int n_cells, max_cells;

    Number const * src;
    Number *       dst;
  };

  template<typename View, typename Vector>
  static void
  copy(View & view, char const * name, Vector const & vector)
  {
    view                 = View(name, vector.size());
    auto const view_host = Kokkos::create_mirror_view(view);
    std::copy(vector.begin(), vector.end(), view_host.data());
    Kokkos::deep_copy(view, view_host);
  }

  unsigned int dof_index  = 0;
  unsigned int quad_index = 0;

  unsigned int n_cells = 0;

  Data data;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_INVERSE_MASS_OPERATOR_H_ */
