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
#include <exadg/matrix_free/portable/general_matrix_free.h>
#include <exadg/matrix_free/portable/matrix_free.h>
#include <exadg/matrix_free/portable/vector.h>

// C/C++
#include <algorithm>
#include <memory>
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
             GroupPartitioner const &                    partitioner)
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

    group = partitioner.get_group_pointer();

    auto const matrix = create_shared_view(*group, data.inverse_shape, "inverse_shape", n, n);
    for(unsigned int i = 0; i < n; ++i)
      for(unsigned int q = 0; q < n; ++q)
        matrix(i, q) = inverse(i, q);
    matrix.copy_to_device(data.inverse_shape);

    std::vector<unsigned int> first_dof;

    std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());

    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v)
      {
        matrix_free.get_cell_iterator(batch, v, dof_index)->get_dof_indices(dof_indices);
        first_dof.push_back(partitioner.get_index(dof_indices[0]));
        for(unsigned int i = 0; i < dof_indices.size(); ++i)
          AssertThrow(shape_info.lexicographic_numbering[i] == i and
                        partitioner.get_index(dof_indices[i]) == first_dof.back() + i,
                      dealii::ExcMessage("The numbering of this element is not implemented."));
      }
    gather_values_on_device(*group, data.first_dof, "first_dof", first_dof);

    update(matrix_free);
  }

  /**
   * Copies the geometry after the mesh has been moved and `matrix_free` has been updated.
   */
  template<typename NumberHost>
  void
  update(dealii::MatrixFree<dim, NumberHost> const & matrix_free)
  {
    CellIntegrator<dim, 1, NumberHost> integrator(matrix_free, dof_index, quad_index);

    // One factor per cell if the Jacobian is constant (relative to the quadrature weights), all
    // quadrature points otherwise.
    std::size_t n_cells_rank = 0, n_values_rank = 0;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    {
      unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
      integrator.reinit(batch);
      n_cells_rank += n_filled;
      n_values_rank += n_filled * (is_affine(integrator) ? 1 : n_dofs);
    }
    auto const [first_cell, n_cells]   = group->get_offset_and_sum(n_cells_rank);
    auto const [first_value, n_values] = group->get_offset_and_sum(n_values_rank);

    auto const is_constant = create_shared_view(*group, data.is_constant, "is_constant", n_cells);
    auto const offsets     = create_shared_view(*group, data.offsets, "offsets", n_cells);
    auto const inverse_J   = create_shared_view(*group, data.inverse_J, "inverse_J", n_values);

    auto const & weights = matrix_free.get_quadrature(quad_index).get_weights();

    std::size_t cell = first_cell, value = first_value;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    {
      integrator.reinit(batch);
      bool const constant = is_affine(integrator);
      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v, ++cell)
      {
        offsets(cell)     = value;
        is_constant(cell) = constant;
        for(unsigned int q = 0; q < (constant ? 1 : n_dofs); ++q, ++value)
          inverse_J(value) = NumberHost(weights[q]) / integrator.JxW(q)[v];
      }
    }
    is_constant.copy_to_device(data.is_constant);
    offsets.copy_to_device(data.offsets);
    inverse_J.copy_to_device(data.inverse_J);

    std::vector<Number> inverse_weights(n_dofs);
    for(unsigned int q = 0; q < n_dofs; ++q)
      inverse_weights[q] = Number(1.0) / Number(weights[q]);
    copy_values_to_device(
      *group, data.inverse_weights, "inverse_weights", inverse_weights, inverse_weights.size());
  }

  /**
   * `dst` and `src` may be the same vector.
   */
  void
  apply(VectorType & dst, VectorType const & src) const
  {
    // cells of all ranks that share the device
    unsigned int const n_cells = data.first_dof.extent(0);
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
    Kokkos::View<Number **, MemorySpace>      inverse_shape;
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

  template<typename Integrator>
  static bool
  is_affine(Integrator const & integrator)
  {
    return integrator.get_cell_type() <= dealii::internal::MatrixFreeFunctions::affine;
  }

  unsigned int dof_index  = 0;
  unsigned int quad_index = 0;

  std::shared_ptr<RankGroup const> group;

  Data data;
};

/**
 * Same as InverseMassOperator for discontinuous elements on all types of cells. This is the exact
 * inverse for affine cells. For curved cells, it is an approximation that is used as
 * preconditioner, see dealii::Portable::GeneralMatrixFree::apply_inverse_mass().
 */
template<int dim, int n_components, typename Number>
class GeneralInverseMassOperator
{
public:
  typedef VectorDevice<Number> VectorType;

  template<typename NumberHost>
  void
  initialize(dealii::MatrixFree<dim, NumberHost> const & matrix_free_host,
             unsigned int const                          dof_index,
             unsigned int const                          quad_index,
             GroupPartitioner const &)
  {
    dealii::AffineConstraints<NumberHost> constraints;
    constraints.close();

    typename MatrixFreeDevice::AdditionalData additional_data;
    additional_data.inverse_mass   = true;
    additional_data.cell_gradients = false;
    additional_data.inner_faces    = false;
    additional_data.boundary_faces = false;

    matrix_free.initialize(matrix_free_host, constraints, dof_index, quad_index, additional_data);
  }

  template<typename NumberHost>
  void
  update(dealii::MatrixFree<dim, NumberHost> const & matrix_free_host)
  {
    matrix_free.update_geometry(matrix_free_host);
  }

  void
  apply(VectorType & dst, VectorType const & src) const
  {
    matrix_free.apply_inverse_mass(dst.get_values(), src.get_values());
  }

private:
  typedef GeneralMatrixFree<dim, n_components, Number> MatrixFreeDevice;

  MatrixFreeDevice matrix_free;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_INVERSE_MASS_OPERATOR_H_ */
