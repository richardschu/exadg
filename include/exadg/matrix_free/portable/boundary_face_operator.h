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

#ifndef EXADG_MATRIX_FREE_PORTABLE_BOUNDARY_FACE_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_BOUNDARY_FACE_OPERATOR_H_

// deal.II
#include <deal.II/matrix_free/portable_general_matrix_free.h>

// ExaDG
#include <exadg/matrix_free/portable/constrained_dof_indices.h>
#include <exadg/matrix_free/portable/general_matrix_free.h>
#include <exadg/matrix_free/portable/local_operator.h>
#include <exadg/operators/operator_base.h>

// C/C++
#include <memory>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Applies the maps stored by BoundaryFaceOperator in the quadrature points on the unit cell. The
 * maps depend on the gradients only if `with_gradients` is set.
 */
template<int dim, int n_components, typename Number, bool with_gradients>
struct BoundaryFaceKernel
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  static constexpr unsigned int n_columns = n_components * (with_gradients ? dim + 1 : 1);

  static constexpr dealii::EvaluationFlags::EvaluationFlags face_evaluate =
    with_gradients ? (dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients) :
                     dealii::EvaluationFlags::values;
  static constexpr dealii::EvaluationFlags::EvaluationFlags face_integrate =
    dealii::EvaluationFlags::values;

  template<typename Evaluation>
  DEAL_II_HOST_DEVICE void
  boundary_face(Evaluation & evaluation) const
  {
    unsigned int const face = evaluation.get_current_cell_index() - first_face;
    unsigned int const q    = evaluation.get_current_q_point();

    Number result[n_components] = {};
    for(unsigned int j = 0; j < n_components; ++j)
    {
      Number const value = evaluation.get_reference_value(j);
      for(unsigned int i = 0; i < n_components; ++i)
        result[i] += maps(face, i * n_columns + j, q) * value;
    }
    if constexpr(with_gradients)
      for(unsigned int j = 0; j < n_components * dim; ++j)
      {
        Number const derivative = evaluation.get_reference_derivative(j / dim, j % dim);
        for(unsigned int i = 0; i < n_components; ++i)
          result[i] += maps(face, i * n_columns + n_components + j, q) * derivative;
      }

    for(unsigned int i = 0; i < n_components; ++i)
      evaluation.submit_reference_value(i, result[i]);
  }

  unsigned int first_face = 0;

  // face, row * n_columns + column, quadrature point
  Kokkos::View<Number ***, Kokkos::LayoutLeft, MemorySpace> maps;
};

/**
 * Homogeneous boundary face integrals of an operator on the CPU for continuous elements (e.g. Robin
 * boundary conditions, or the linearization of follower loads), evaluated on the device for all
 * types of cells and constraints.
 *
 * As for the cell integrals, see create_quadrature_point_operator(), no kernel has to be written
 * for the device: The linear map in the quadrature points is computed by the operator on the CPU
 * and is stored on the device. It includes the geometry. Only the faces with a contribution are
 * part of the loops.
 */
template<int dim, int n_components, typename Number>
class BoundaryFaceOperator : public LocalOperator<Number>
{
public:
  typedef dealii::MemorySpace::Default::kokkos_space     MemorySpace;
  typedef ExaDG::OperatorBase<dim, Number, n_components> OperatorHost;

  /**
   * Computes the maps again. The vectors use the numbering of `partitioner`, which must not change
   * between the calls. This function has to be called by all ranks that share the device.
   */
  void
  update(OperatorHost const & operator_host, GroupPartitioner const & partitioner)
  {
    dealii::MatrixFree<dim, Number> const & matrix_free =
      operator_host.get_matrix_free_homogeneous();

    unsigned int const n_inner = matrix_free.n_inner_face_batches();

    face_is_used.resize(matrix_free.n_boundary_face_batches(), false);
    with_gradients = operator_host.boundary_face_integral_needs_gradients();

    unsigned int const n_rows    = n_components * (dim + 1);
    unsigned int const n_columns = with_gradients ? n_rows : n_components;

    // matrices of the faces with contributions
    struct FaceMaps
    {
      unsigned int                       batch;
      unsigned int                       n_q_points;
      typename OperatorHost::LocalVector values;
    };
    std::vector<FaceMaps> face_maps;

    bool new_faces = false;
    operator_host.loop_over_boundary_face_quadrature_point_matrices(
      [&](unsigned int const                         batch,
          unsigned int const                         n_q_points,
          typename OperatorHost::LocalVector const & matrices) {
        face_maps.push_back({batch, n_q_points, matrices});
        if(not(face_is_used[batch - n_inner]))
        {
          face_is_used[batch - n_inner] = true;
          new_faces                     = true;
        }
      });

    // The faces with contributions usually do not change.
    if(dealii::Utilities::MPI::logical_or(new_faces, partitioner.get_group().get_communicator()))
      initialize(operator_host, partitioner);

    if(empty())
      return;

    unsigned int const n_entries      = n_components * n_columns;
    unsigned int const max_n_q_points = matrix_free_device.get_max_n_q_points_face();

    auto const maps_host = create_shared_view(partitioner.get_group(),
                                              maps,
                                              "boundary_face_maps",
                                              matrix_free_device.n_boundary_faces(),
                                              n_entries,
                                              max_n_q_points);

    // Not all faces have a contribution in every update, and the number of quadrature points may
    // depend on the type of the face.
    for(unsigned int batch = n_inner; batch < n_inner + face_is_used.size(); ++batch)
      if(face_is_used[batch - n_inner])
        for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(batch); ++v)
          for(unsigned int q = 0; q < max_n_q_points; ++q)
            for(unsigned int i = 0; i < n_entries; ++i)
              maps_host(get_face(batch, v), i, q) = Number(0.0);

    for(FaceMaps const & face : face_maps)
      for(unsigned int q = 0; q < face.n_q_points; ++q)
        for(unsigned int i = 0; i < n_components; ++i)
          for(unsigned int j = 0; j < n_columns; ++j)
          {
            auto const & value = face.values[(q * n_rows + i) * n_rows + j];
            for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(face.batch);
                ++v)
              maps_host(get_face(face.batch, v), i * n_columns + j, q) = value[v];
          }

    maps_host.copy_to_device(maps);
  }

  /**
   * Whether no rank that shares the device has a face with a contribution.
   */
  bool
  empty() const
  {
    return not(is_initialized);
  }

  void
  vmult_add(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const final
  {
    call_with_kernel([&](auto const & kernel) {
      matrix_free_device.boundary_face_loop(kernel,
                                            dst.get_values(),
                                            src.get_values(),
                                            constrained_dofs);
    });
  }

  void
  add_diagonal(VectorDevice<Number> & diagonal) const final
  {
    call_with_kernel([&](auto const & kernel) {
      matrix_free_device.add_diagonal_boundary_faces(kernel,
                                                     diagonal.get_values(),
                                                     constrained_dofs);
    });
  }

private:
  typedef dealii::Portable::GeneralMatrixFree<dim, n_components, Number, false, GeneralStorage>
    MatrixFreeDevice;

  void
  initialize(OperatorHost const & operator_host, GroupPartitioner const & partitioner)
  {
    dealii::MatrixFree<dim, Number> const & matrix_free =
      operator_host.get_matrix_free_homogeneous();

    unsigned int const n_inner   = matrix_free.n_inner_face_batches();
    unsigned int const dof_index = operator_host.get_dof_index();

    ConstrainedDoFsBuilder<Number> builder(operator_host.get_affine_constraints(), partitioner);

    std::vector<dealii::types::global_dof_index> indices;
    for(unsigned int batch = n_inner; batch < n_inner + face_is_used.size(); ++batch)
      if(face_is_used[batch - n_inner])
        for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(batch); ++v)
        {
          auto const cell = matrix_free.get_face_iterator(batch, v, true, dof_index).first;
          indices.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(indices);
          for(auto const index : indices)
            builder.add(index);
        }
    constrained_dofs = builder.finalize();

    // The kernel works on the unit cell, i.e. the geometry is not used and is never updated.
    typename MatrixFreeDevice::AdditionalData additional_data;
    additional_data.cells                 = false;
    additional_data.inner_faces           = false;
    additional_data.face_gradients        = MatrixFreeDevice::AdditionalData::FaceGradients::none;
    additional_data.boundary_face_is_used = [&](unsigned int const batch) {
      return face_is_used[batch - n_inner];
    };

    matrix_free_device.reinit(
      matrix_free,
      [&](dealii::types::global_dof_index const index) { return builder.get_index(index); },
      dof_index,
      operator_host.get_quad_index(),
      additional_data,
      GeneralStorage(partitioner.get_group_pointer()));

    is_initialized = true;
  }

  // position in the maps
  unsigned int
  get_face(unsigned int const batch, unsigned int const v) const
  {
    return matrix_free_device.get_face_index(batch, v) - matrix_free_device.n_inner_faces();
  }

  template<typename Function>
  void
  call_with_kernel(Function const & function) const
  {
    if(empty())
      return;

    unsigned int const first_face = matrix_free_device.n_inner_faces();
    if(with_gradients)
      function(BoundaryFaceKernel<dim, n_components, Number, true>{first_face, maps});
    else
      function(BoundaryFaceKernel<dim, n_components, Number, false>{first_face, maps});
  }

  bool is_initialized = false;
  bool with_gradients = false;

  // batches of boundary faces that had a contribution in any update
  std::vector<bool> face_is_used;

  MatrixFreeDevice matrix_free_device;

  ConstrainedDoFs<Number> constrained_dofs;

  // see BoundaryFaceKernel
  Kokkos::View<Number ***, Kokkos::LayoutLeft, MemorySpace> maps;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_BOUNDARY_FACE_OPERATOR_H_ */
