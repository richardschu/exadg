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

#ifndef EXADG_MATRIX_FREE_PORTABLE_MATRIX_FREE_H_
#define EXADG_MATRIX_FREE_PORTABLE_MATRIX_FREE_H_

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/hanging_nodes_internal.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/portable_matrix_free.h>
#include <deal.II/matrix_free/portable_matrix_free.templates.h>
#include <deal.II/matrix_free/shape_info.h>

// portable multigrid
#include <portable_multigrid/matrix_free_dealii/portable_batched_cell_loop.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/matrix_free/portable/vector.h>

// C/C++
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ExaDG
{
namespace Portable
{
namespace Batched = Copy::Portable::internal::batched;

/**
 * Data on the device (GPU, or CPU if deal.II is not compiled for a GPU) for loops over cells with
 * tensor-product elements on hypercubes. In contrast to dealii::Portable::MatrixFree, the geometry
 * is copied from a dealii::MatrixFree object on the CPU, i.e. the mapping is not evaluated again.
 * This is much faster on curved meshes. The number type on the CPU may be different, e.g. to
 * set up a multigrid level in single precision.
 *
 * The cells are numbered as on the CPU, see get_cell_index().
 *
 * Several MPI ranks may share a device, see RankGroup. In this case, the data on the device contain
 * the cells of all ranks of a group. Functions that use the device (loops over cells, operations on
 * vectors) must only be called by the owner of the group, but functions with a dealii::MatrixFree
 * object as argument have to be called by all ranks.
 */
template<int dim, typename Number>
class MatrixFree
{
public:
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;
  typedef VectorDevice<Number>                       VectorType;
  typedef Batched::CellLoopData<dim, Number>         CellLoopData;

  /**
   * `flags` contains the data needed in the quadrature points (values, gradients), which has to be
   * available in `matrix_free`. The geometry is not needed (`copy_geometry = false`) for kernels
   * that work in reference coordinates. Without `group_in`, every rank uses the device directly.
   */
  template<typename NumberHost>
  void
  reinit(dealii::MatrixFree<dim, NumberHost> const &      matrix_free,
         dealii::AffineConstraints<Number> const &        affine_constraints,
         unsigned int const                               dof_index,
         unsigned int const                               quad_index,
         dealii::EvaluationFlags::EvaluationFlags const & flags,
         bool const                                       copy_geometry = true,
         std::shared_ptr<RankGroup const>                 group_in      = nullptr)
  {
    AssertThrow(matrix_free.get_mg_level() == dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("Not implemented for the levels of a triangulation."));

    dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);

    AssertThrow(dof_handler.get_fe_collection().size() == 1 and
                  dof_handler.get_fe().reference_cell().is_hyper_cube(),
                dealii::ExcMessage("Only implemented for hypercube elements."));

    this->dof_index  = dof_index;
    this->quad_index = quad_index;
    this->flags      = flags;

    n_dofs = dof_handler.n_dofs();

    group = group_in;
    if(group == nullptr)
      group = std::make_shared<RankGroup const>(dof_handler.get_mpi_communicator());

    first_cell_of_batch.resize(matrix_free.n_cell_batches() + 1);
    first_cell_of_batch[0] = 0;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
      first_cell_of_batch[batch + 1] =
        first_cell_of_batch[batch] + matrix_free.n_active_entries_per_cell_batch(batch);

    // the cells of the ranks are numbered consecutively
    auto const [cell_offset, n_cells] = group->get_offset_and_sum(first_cell_of_batch.back());
    AssertThrow(n_cells < std::numeric_limits<unsigned int>::max(),
                dealii::ExcMessage("Too many cells for one device."));
    for(unsigned int & cell : first_cell_of_batch)
      cell += cell_offset;

    data              = Batched::PrecomputedData<dim, Number>();
    data.n_cells      = n_cells;
    data.n_components = dof_handler.get_fe().n_components();
    data.first_cell   = 0;
    data.use_coloring = false;

    fill_shape_data(matrix_free, dof_handler.get_fe());
    fill_dof_indices(matrix_free, dof_handler, affine_constraints);

    if(not(copy_geometry) and group->is_owner())
    {
      // The integrators of deal.II read these entries (initialized with zeros) in all cases.
      data.cell_type          = decltype(data.cell_type)("cell_type", data.n_cells);
      data.data_index_offsets = decltype(data.data_index_offsets)("offsets", data.n_cells);
    }

    cell_loop_data.colors      = {data};
    cell_loop_data.partitioner = partitioner->get_partitioner();

    if(copy_geometry)
      update_geometry(matrix_free);
  }

  /**
   * Copies the geometry after the mesh has been moved and `matrix_free` has been updated.
   */
  template<typename NumberHost>
  void
  update_geometry(dealii::MatrixFree<dim, NumberHost> const & matrix_free)
  {
    typedef dealii::internal::MatrixFreeFunctions::GeometryType GeometryType;

    AssertThrow(matrix_free.n_cell_batches() + 1 == first_cell_of_batch.size(),
                dealii::ExcMessage("The mesh has changed, call reinit()."));

    bool const store_jacobians = flags & dealii::EvaluationFlags::gradients;

    unsigned int const n_q_points = matrix_free.get_n_q_points(quad_index);

    auto const cell_type_host =
      create_shared_view(*group, data.cell_type, "cell_type", data.n_cells);
    auto const offsets_host =
      create_shared_view(*group, data.data_index_offsets, "data_index_offsets", data.n_cells);

    auto const & mapping_info = matrix_free.get_mapping_info();
    auto const & weights      = matrix_free.get_quadrature(quad_index).get_weights();

    auto const get_n_entries = [&](GeometryType const type) -> unsigned int {
      return type == dealii::internal::MatrixFreeFunctions::general ? n_q_points : 1;
    };

    std::size_t n_entries_rank = 0;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
      n_entries_rank += (first_cell_of_batch[batch + 1] - first_cell_of_batch[batch]) *
                        get_n_entries(mapping_info.get_cell_type(batch));

    auto const [entry_offset, n_entries] = group->get_offset_and_sum(n_entries_rank);
    AssertThrow(n_entries < std::numeric_limits<unsigned int>::max(),
                dealii::ExcMessage("Too many quadrature points for one device."));

    std::size_t entry = entry_offset;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    {
      GeometryType const type = mapping_info.get_cell_type(batch);
      for(unsigned int c = first_cell_of_batch[batch]; c < first_cell_of_batch[batch + 1]; ++c)
      {
        cell_type_host(c) = type;
        offsets_host(c)   = entry;
        entry += get_n_entries(type);
      }
    }

    auto const JxW_host          = create_shared_view(*group, data.JxW, "JxW", n_entries);
    auto const inv_jacobian_host = create_shared_view(*group,
                                                      data.inv_jacobian,
                                                      "inv_jacobian",
                                                      store_jacobians ? n_entries : std::size_t(0));

    // The number of components does not matter for the geometry.
    CellIntegrator<dim, 1, NumberHost> integrator(matrix_free, dof_index, quad_index);
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    {
      integrator.reinit(batch);

      bool const is_general =
        mapping_info.get_cell_type(batch) == dealii::internal::MatrixFreeFunctions::general;
      unsigned int const n_lanes = first_cell_of_batch[batch + 1] - first_cell_of_batch[batch];

      for(unsigned int q = 0; q < (is_general ? n_q_points : 1); ++q)
      {
        // the determinant without quadrature weight is stored for constant Jacobians
        auto const JxW = integrator.JxW(q);
        for(unsigned int v = 0; v < n_lanes; ++v)
          JxW_host(offsets_host(first_cell_of_batch[batch] + v) + q) =
            is_general ? JxW[v] : JxW[v] / static_cast<NumberHost>(weights[q]);

        if(store_jacobians)
        {
          // transposed inverse of the Jacobian
          auto const inv_jacobian = integrator.inverse_jacobian(q);
          for(unsigned int d = 0; d < dim; ++d)
            for(unsigned int e = 0; e < dim; ++e)
              for(unsigned int v = 0; v < n_lanes; ++v)
                inv_jacobian_host(offsets_host(first_cell_of_batch[batch] + v) + q, e, d) =
                  inv_jacobian[d][e][v];
        }
      }
    }

    cell_type_host.copy_to_device(data.cell_type);
    offsets_host.copy_to_device(data.data_index_offsets);
    JxW_host.copy_to_device(data.JxW);
    inv_jacobian_host.copy_to_device(data.inv_jacobian);

    cell_loop_data.colors = {data};
  }

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> const &
  get_partitioner() const
  {
    return partitioner->get_partitioner();
  }

  /**
   * Numbering of the degrees of freedom of all ranks of the group, which copies vectors between the
   * CPU and the device.
   */
  std::shared_ptr<GroupPartitioner const> const &
  get_group_partitioner() const
  {
    return partitioner;
  }

  /**
   * Returns whether this rank works with the device.
   */
  bool
  is_owner() const
  {
    return group->is_owner();
  }

  /**
   * The vector is empty if this rank does not work with the device.
   */
  void
  initialize_dof_vector(VectorType & vector) const
  {
    vector.reinit(partitioner->get_partitioner());
  }

  /**
   * Data for Batched::cell_loop().
   */
  CellLoopData const &
  get_cell_loop_data() const
  {
    return cell_loop_data;
  }

  /**
   * Data for the integrators of deal.II that work on one cell, e.g. to compute the diagonal.
   */
  typename dealii::Portable::MatrixFree<dim, Number>::PrecomputedData
  get_data() const
  {
    typename dealii::Portable::MatrixFree<dim, Number>::PrecomputedData result = data;

    // dealii::Portable::MatrixFree uses 64 bit integers for the indices
    auto const         dof_indices     = data.dof_indices;
    unsigned int const n_dofs_per_cell = dof_indices.extent(0);
    result.local_to_global =
      decltype(result.local_to_global)("local_to_global", n_dofs_per_cell, data.n_cells);
    auto const local_to_global = result.local_to_global;
    Kokkos::parallel_for(
      "ExaDG::Portable::MatrixFree::get_data",
      Kokkos::RangePolicy<ExecutionSpace>(0, std::size_t(n_dofs_per_cell) * data.n_cells),
      KOKKOS_LAMBDA(std::size_t const i) {
        unsigned int const index = dof_indices(i % n_dofs_per_cell, i / n_dofs_per_cell);
        local_to_global(i % n_dofs_per_cell, i / n_dofs_per_cell) =
          index == dealii::numbers::invalid_unsigned_int ? dealii::numbers::invalid_dof_index :
                                                           index;
      });
    Kokkos::fence();

    return result;
  }

  void
  copy_constrained_values(VectorType const & src, VectorType & dst) const
  {
    Number const * src_ptr = src.get_values();
    Number *       dst_ptr = dst.get_values();
    auto const     indices = constrained_dofs;
    Kokkos::parallel_for(
      "ExaDG::Portable::MatrixFree::copy_constrained_values",
      Kokkos::RangePolicy<ExecutionSpace>(0, indices.extent(0)),
      KOKKOS_LAMBDA(std::size_t const i) { dst_ptr[indices(i)] = src_ptr[indices(i)]; });
    Kokkos::fence();
  }

  void
  set_constrained_values(VectorType & dst, Number const value) const
  {
    Number *   dst_ptr = dst.get_values();
    auto const indices = constrained_dofs;
    Kokkos::parallel_for(
      "ExaDG::Portable::MatrixFree::set_constrained_values",
      Kokkos::RangePolicy<ExecutionSpace>(0, indices.extent(0)),
      KOKKOS_LAMBDA(std::size_t const i) { dst_ptr[indices(i)] = value; });
    Kokkos::fence();
  }

  unsigned int
  n_cells() const
  {
    return data.n_cells;
  }

  /**
   * Index of a cell on the device for entry `v` of a cell batch on the CPU.
   */
  unsigned int
  get_cell_index(unsigned int const cell_batch, unsigned int const v) const
  {
    return first_cell_of_batch[cell_batch] + v;
  }

  dealii::types::global_dof_index
  get_n_dofs() const
  {
    return n_dofs;
  }

private:
  /**
   * Copies values that are the same on all ranks.
   */
  template<typename View, typename Values>
  void
  copy_values(View &              view,
              std::string const & name,
              Values const &      values,
              std::size_t const   n) const
  {
    AssertThrow(values.size() >= n, dealii::ExcInternalError());

    if(group->is_owner())
    {
      view                 = View(name, n);
      auto const view_host = Kokkos::create_mirror_view(view);
      for(std::size_t i = 0; i < n; ++i)
        view_host(i) = values[i];
      Kokkos::deep_copy(view, view_host);
    }
  }

  template<typename NumberHost>
  void
  fill_shape_data(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
                  dealii::FiniteElement<dim> const &          fe)
  {
    dealii::Quadrature<1> const quadrature =
      matrix_free.get_quadrature(quad_index).get_tensor_basis()[0];

    dealii::internal::MatrixFreeFunctions::ShapeInfo<Number> const shape_info(quadrature, fe);
    auto const & shape_data = shape_info.data.front();

    unsigned int const n_dofs_1d     = fe.degree + 1;
    unsigned int const n_q_points_1d = quadrature.size();

    AssertThrow(n_dofs_1d <= n_q_points_1d,
                dealii::ExcMessage("At least degree + 1 quadrature points are required."));

    lexicographic_numbering = shape_info.lexicographic_numbering;

    data.element_type     = shape_info.element_type;
    data.scratch_pad_size = dealii::Portable::internal::compute_scratch_pad_size(
      shape_info.element_type, dim, fe.degree, n_q_points_1d);

    unsigned int const n = n_dofs_1d * n_q_points_1d;
    copy_values(data.shape_values, "shape_values", shape_data.shape_values, n);
    copy_values(data.shape_gradients, "shape_gradients", shape_data.shape_gradients, n);
    copy_values(data.co_shape_gradients,
                "co_shape_gradients",
                shape_data.shape_gradients_collocation,
                n_q_points_1d * n_q_points_1d);
    copy_values(data.constraint_weights,
                "constraint_weights",
                shape_data.subface_interpolation_matrices[0],
                shape_data.subface_interpolation_matrices[0].size());
    copy_values(data.q_weights,
                "q_weights",
                matrix_free.get_quadrature(quad_index).get_weights(),
                matrix_free.get_quadrature(quad_index).size());
  }

  /**
   * Resolves homogeneous Dirichlet constraints, constraints to one other degree of freedom
   * (periodicity), and hanging nodes on faces and edges between neighboring cells.
   */
  template<typename NumberHost>
  void
  fill_dof_indices(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
                   dealii::DoFHandler<dim> const &             dof_handler,
                   dealii::AffineConstraints<Number> const &   affine_constraints)
  {
    typedef dealii::internal::MatrixFreeFunctions::ConstraintKinds ConstraintKinds;

    dealii::IndexSet const relevant_dofs =
      dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);
    partitioner = std::make_shared<GroupPartitioner const>(group,
                                                           dof_handler.locally_owned_dofs(),
                                                           relevant_dofs);

    // numbering of this rank, used to detect hanging nodes
    auto const partitioner_rank =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(dof_handler.locally_owned_dofs(),
                                                            relevant_dofs,
                                                            dof_handler.get_mpi_communicator());

    unsigned int const n_dofs_per_cell = dof_handler.get_fe().n_dofs_per_cell();
    bool const         is_continuous   = dof_handler.get_fe().n_dofs_per_vertex() > 0;

    auto const dof_indices_host =
      create_shared_view(*group, data.dof_indices, "dof_indices", n_dofs_per_cell, data.n_cells);
    auto const constraint_mask_host = create_shared_view(*group,
                                                         data.constraint_mask,
                                                         "constraint_mask",
                                                         data.n_cells * data.n_components);
    for(unsigned int i = first_cell_of_batch.front() * data.n_components;
        i < first_cell_of_batch.back() * data.n_components;
        ++i)
      constraint_mask_host(i) = ConstraintKinds::unconstrained;

    dealii::internal::MatrixFreeFunctions::HangingNodes<dim> const hanging_nodes(
      dof_handler.get_triangulation());

    std::vector<dealii::types::global_dof_index> indices(n_dofs_per_cell);
    std::vector<dealii::types::global_dof_index> indices_lexicographic(n_dofs_per_cell);

    bool has_hanging_nodes        = false;
    bool all_constraints_resolved = true;

    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    {
      for(unsigned int c = first_cell_of_batch[batch]; c < first_cell_of_batch[batch + 1]; ++c)
      {
        auto const cell =
          matrix_free.get_cell_iterator(batch, c - first_cell_of_batch[batch], dof_index);

        cell->get_dof_indices(indices);
        for(unsigned int i = 0; i < n_dofs_per_cell; ++i)
          indices_lexicographic[i] =
            partitioner_rank->global_to_local(indices[lexicographic_numbering[i]]);

        if(is_continuous)
        {
          dealii::ArrayView<ConstraintKinds> const mask(&constraint_mask_host(c *
                                                                              data.n_components),
                                                        data.n_components);
          hanging_nodes.setup_constraints(
            cell, partitioner_rank, {lexicographic_numbering}, indices_lexicographic, mask);

          for(unsigned int d = 0; d < data.n_components; ++d)
            if(mask[d] != ConstraintKinds::unconstrained)
              has_hanging_nodes = true;
        }

        for(unsigned int i = 0; i < n_dofs_per_cell; ++i)
        {
          dealii::types::global_dof_index global_index =
            partitioner_rank->local_to_global(indices_lexicographic[i]);
          bool is_homogeneous_dirichlet = false;

          if(affine_constraints.can_store_line(global_index) and
             affine_constraints.is_constrained(global_index))
          {
            auto const & entries = *affine_constraints.get_constraint_entries(global_index);
            if(entries.empty())
              is_homogeneous_dirichlet = true;
            else if(entries.size() == 1 and
                    std::abs(entries[0].second - Number(1.0)) <
                      Number(100.0) * std::numeric_limits<Number>::epsilon())
              global_index = entries[0].first;
            else
              all_constraints_resolved = false;
          }

          dof_indices_host(i, c) = is_homogeneous_dirichlet ?
                                     dealii::numbers::invalid_unsigned_int :
                                     partitioner->get_index(global_index);
        }
      }
    }

    AssertThrow(
      dealii::Utilities::MPI::min(static_cast<unsigned int>(all_constraints_resolved),
                                  dof_handler.get_mpi_communicator()) == 1,
      dealii::ExcMessage(
        "The operator on the device does not support these constraints. A mesh with periodic "
        "boundaries needs the same refinement on both sides of a periodic boundary."));

    data.has_hanging_nodes =
      dealii::Utilities::MPI::logical_or(has_hanging_nodes, group->get_communicator());

    dof_indices_host.copy_to_device(data.dof_indices);
    constraint_mask_host.copy_to_device(data.constraint_mask);

    // locally owned constrained degrees of freedom
    std::vector<unsigned int> constrained;
    for(auto const & line : affine_constraints.get_lines())
      if(partitioner_rank->in_local_range(line.index))
        constrained.push_back(partitioner->get_index(line.index));

    auto const [offset, n_constrained] = group->get_offset_and_sum(constrained.size());
    auto const constrained_dofs_host =
      create_shared_view(*group, constrained_dofs, "constrained_dofs", n_constrained);
    for(std::size_t i = 0; i < constrained.size(); ++i)
      constrained_dofs_host(offset + i) = constrained[i];
    constrained_dofs_host.copy_to_device(constrained_dofs);
  }

  unsigned int                             dof_index  = 0;
  unsigned int                             quad_index = 0;
  dealii::EvaluationFlags::EvaluationFlags flags      = dealii::EvaluationFlags::nothing;

  dealii::types::global_dof_index n_dofs = 0;

  std::shared_ptr<RankGroup const>        group;
  std::shared_ptr<GroupPartitioner const> partitioner;

  std::vector<unsigned int> lexicographic_numbering;

  // index on the device of the first cell of each batch of cells on the CPU
  std::vector<unsigned int> first_cell_of_batch;

  Batched::PrecomputedData<dim, Number> data;

  Kokkos::View<unsigned int *, MemorySpace> constrained_dofs;

  CellLoopData cell_loop_data;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_MATRIX_FREE_H_ */
