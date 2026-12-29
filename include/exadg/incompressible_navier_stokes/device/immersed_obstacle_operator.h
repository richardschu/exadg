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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_IMMERSED_OBSTACLE_OPERATOR_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_IMMERSED_OBSTACLE_OPERATOR_H_

// C/C++
#include <limits>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/fe/fe.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/matrix_free/portable/constrained_dof_indices.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/matrix_free/portable/rank_group.h>

namespace ExaDG
{
namespace IncNS
{
namespace DeviceImplementation
{
/**
 * Sum of a momentum operator on the device without obstacle and the penalty term of an obstacle,
 * see Operators::ImmersedObstacleKernel.
 *
 * The penalty term is applied by dense matrices of the covered cells, i.e. in the same way for a
 * mask and for seed points, and for all types of cells and elements. The matrices are the same for
 * all components of the velocity, except for vector-valued shape functions (H(div) elements). They
 * only depend on the obstacle and the geometry, and are computed on the CPU whenever one of them
 * has changed.
 */
template<int dim, typename Number, typename NumberHost>
class ImmersedObstacleOperator : public Portable::OperatorBase<Number>
{
public:
  typedef typename Portable::OperatorBase<Number>::VectorType   VectorType;
  typedef typename Portable::OperatorBase<Number>::DiagonalType DiagonalType;

  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;

  typedef MomentumOperator<dim, NumberHost> OperatorHost;

  /**
   * `diagonal_is_complete` has to be set if the inverse diagonal of `momentum_operator_device`
   * already contains the penalty term.
   */
  ImmersedObstacleOperator(std::shared_ptr<Portable::OperatorBase<Number>> momentum_operator_device,
                           OperatorHost const &                            operator_host,
                           std::vector<dealii::types::global_dof_index> const * identity_rows,
                           bool const diagonal_is_complete)
    : momentum_operator_device(momentum_operator_device),
      operator_host(operator_host),
      identity_rows(identity_rows),
      diagonal_is_complete(diagonal_is_complete)
  {
    auto const & fe =
      operator_host.get_matrix_free().get_dof_handler(operator_host.get_dof_index()).get_fe(0);

    is_vector_valued   = fe.base_element(0).n_components() > 1;
    is_l2_conforming   = fe.conforming_space == dealii::FiniteElementData<dim>::L2;
    n_component_blocks = is_vector_valued ? 1 : dim;
  }

  Portable::GroupPartitioner const &
  get_group_partitioner() const final
  {
    return momentum_operator_device->get_group_partitioner();
  }

  dealii::types::global_dof_index
  m() const final
  {
    return momentum_operator_device->m();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    momentum_operator_device->vmult(dst, src);

    ProfilerScope const scope("Obstacle (GPU)");

    if(is_l2_conforming)
    {
      vmult_add_cells(dst, src);
    }
    else
    {
      src.update_ghost_values();
      vmult_add_cells(dst, src);
      Portable::compress_add(dst);
      src.zero_out_ghost_values();
    }
  }

  void
  update() final
  {
    update_momentum_operator(true);
    update_matrices();
  }

  void
  update_coefficients() final
  {
    update_momentum_operator(false);
    update_matrices();
  }

  void
  calculate_inverse_diagonal() final
  {
    momentum_operator_device->calculate_inverse_diagonal();

    // keep the object, since solvers may refer to it
    if(this->inverse_diagonal == nullptr)
      this->inverse_diagonal = std::make_shared<DiagonalType>();
    VectorType & diagonal = this->inverse_diagonal->get_vector();
    diagonal              = momentum_operator_device->get_inverse_diagonal()->get_vector();

    if(not(diagonal_is_complete))
    {
      VectorType diagonal_obstacle;
      this->initialize_dof_vector(diagonal_obstacle);
      add_diagonal(diagonal_obstacle);
      if(not(is_l2_conforming))
        Portable::compress_add(diagonal_obstacle);

      Number *       values          = diagonal.get_values();
      Number const * values_obstacle = diagonal_obstacle.get_values();
      Kokkos::parallel_for(
        "ExaDG::IncNS::ImmersedObstacleOperator::invert",
        Kokkos::RangePolicy<ExecutionSpace>(0, diagonal.locally_owned_size()),
        KOKKOS_LAMBDA(int const i) {
          values[i] = Number(1.0) / (Number(1.0) / values[i] + values_obstacle[i]);
        });
      Kokkos::fence();
    }
  }

  // The following functions are public since lambda functions executed on the device can not be
  // part of private functions.
  void
  vmult_add_cells(VectorType & dst, VectorType const & src) const
  {
    unsigned int const n_cells = matrices.extent(0), n_rows = matrices.extent(1);
    if(n_cells == 0)
      return;

    Number const * src_values = src.get_values();
    Number *       dst_values = dst.get_values();

    auto const                              matrices = this->matrices;
    auto const                              columns  = this->indices;
    auto const                              rows     = this->indices_rows;
    auto const                              n_dofs   = this->n_dofs_of_cell;
    Portable::ConstrainedDoFs<Number> const dofs     = constrained_dofs;

    Kokkos::parallel_for(
      "ExaDG::IncNS::ImmersedObstacleOperator::vmult_add",
      Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>({0, 0, 0},
                                                             {static_cast<int>(n_cells),
                                                              static_cast<int>(n_rows),
                                                              static_cast<int>(
                                                                n_component_blocks)}),
      KOKKOS_LAMBDA(int const cell, int const i, int const block) {
        unsigned int const n = n_dofs(cell);
        if(static_cast<unsigned int>(i) >= n)
          return;

        unsigned int const row = rows(cell, block * n + i);
        if(row == invalid_index)
          return;

        Number sum = 0.0;
        for(unsigned int j = 0; j < n; ++j)
          sum += matrices(cell, i, j) * dofs.read(src_values, columns(cell, block * n + j));
        dofs.add(dst_values, row, sum);
      });
    Kokkos::fence();
  }

  void
  add_diagonal(VectorType & diagonal) const
  {
    unsigned int const n_cells = matrices.extent(0), n_rows = matrices.extent(1);
    if(n_cells == 0)
      return;

    Number * values = diagonal.get_values();

    auto const                              matrices = this->matrices;
    auto const                              columns  = this->indices;
    auto const                              rows     = this->indices_rows;
    auto const                              n_dofs   = this->n_dofs_of_cell;
    Portable::ConstrainedDoFs<Number> const dofs     = constrained_dofs;

    Kokkos::parallel_for(
      "ExaDG::IncNS::ImmersedObstacleOperator::add_diagonal",
      Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>({0, 0, 0},
                                                             {static_cast<int>(n_cells),
                                                              static_cast<int>(n_rows),
                                                              static_cast<int>(
                                                                n_component_blocks)}),
      KOKKOS_LAMBDA(int const cell, int const i, int const block) {
        unsigned int const n = n_dofs(cell);
        if(static_cast<unsigned int>(i) >= n)
          return;

        unsigned int const row = rows(cell, block * n + i);
        if(row == invalid_index)
          return;

        // Several degrees of freedom of a cell may be constrained to the same one.
        for(unsigned int k = 0; k < dofs.n_entries(row); ++k)
        {
          Number sum = 0.0;
          for(unsigned int j = 0; j < n; ++j)
          {
            unsigned int const column = columns(cell, block * n + j);
            for(unsigned int l = 0; l < dofs.n_entries(column); ++l)
              if(dofs.get_entry(column, l) == dofs.get_entry(row, k))
                sum += matrices(cell, i, j) * dofs.get_weight(column, l);
          }
          Kokkos::atomic_add(&values[dofs.get_entry(row, k)], dofs.get_weight(row, k) * sum);
        }
      });
    Kokkos::fence();
  }

private:
  static constexpr unsigned int invalid_index = std::numeric_limits<unsigned int>::max();

  void
  update_momentum_operator(bool const geometry_has_changed)
  {
    momentum_operator_device->set_update_needed(geometry_has_changed);
    momentum_operator_device->update_if_needed();
  }

  void
  update_matrices()
  {
    auto const & kernel = *operator_host.get_immersed_obstacle_kernel();
    if(version == kernel.get_version())
      return;
    version = kernel.get_version();

    dealii::MatrixFree<dim, NumberHost> const & matrix_free = operator_host.get_matrix_free();

    unsigned int const dof_index   = operator_host.get_dof_index();
    auto const &       partitioner = get_group_partitioner();
    auto const &       group       = partitioner.get_group();

    // indices of the degrees of freedom in the order used by the integrators
    std::vector<std::vector<dealii::types::global_dof_index>> dof_indices;

    Portable::ConstrainedDoFsBuilder<Number, NumberHost> builder(
      operator_host.get_affine_constraints(), partitioner);

    std::vector<unsigned int> batches;
    for(unsigned int const batch : kernel.get_covered_batches())
    {
      if(batch >= matrix_free.n_cell_batches())
        continue;
      batches.push_back(batch);

      auto const & numbering =
        matrix_free
          .get_shape_info(dof_index,
                          kernel.get_quad_index(),
                          0,
                          matrix_free.get_cell_active_fe_index({batch, batch + 1}, dof_index))
          .lexicographic_numbering;

      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v)
      {
        auto const cell = matrix_free.get_cell_iterator(batch, v, dof_index);
        std::vector<dealii::types::global_dof_index> cell_indices(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(cell_indices);

        std::vector<dealii::types::global_dof_index> indices_sorted(cell_indices.size());
        for(unsigned int i = 0; i < cell_indices.size(); ++i)
          indices_sorted[i] = cell_indices[numbering[i]];
        for(auto const index : indices_sorted)
          builder.add(index);
        dof_indices.push_back(indices_sorted);
      }
    }
    constrained_dofs = builder.finalize();

    std::vector<bool> is_identity_row;
    auto const &      owned_dofs = matrix_free.get_dof_handler(dof_index).locally_owned_dofs();
    if(identity_rows != nullptr)
    {
      is_identity_row.resize(owned_dofs.n_elements(), false);
      for(auto const index : *identity_rows)
        is_identity_row[owned_dofs.index_within_set(index)] = true;
    }

    unsigned int const n_dofs_max =
      matrix_free.get_dof_handler(dof_index).get_fe_collection().max_dofs_per_cell();
    auto const [offset, n_cells] = group.get_offset_and_sum(dof_indices.size());

    auto const indices_host =
      Portable::create_shared_view(group, indices, "obstacle_indices", n_cells, n_dofs_max);
    auto const indices_rows_host =
      Portable::create_shared_view(group, indices_rows, "obstacle_rows", n_cells, n_dofs_max);
    auto const n_dofs_host =
      Portable::create_shared_view(group, n_dofs_of_cell, "obstacle_n_dofs", n_cells);
    auto const matrices_host = Portable::create_shared_view(group,
                                                            matrices,
                                                            "obstacle_matrices",
                                                            n_cells,
                                                            n_dofs_max / n_component_blocks,
                                                            n_dofs_max / n_component_blocks);

    for(unsigned int c = 0; c < dof_indices.size(); ++c)
    {
      n_dofs_host(offset + c) = dof_indices[c].size() / n_component_blocks;
      for(unsigned int i = 0; i < n_dofs_max; ++i)
      {
        bool const         is_valid = i < dof_indices[c].size();
        unsigned int const index    = is_valid ? builder.get_index(dof_indices[c][i]) : 0;
        indices_host(offset + c, i) = index;

        // Rows of other processes are handled by the process that owns the row.
        bool const is_identity = is_valid and identity_rows != nullptr and
                                 owned_dofs.is_element(dof_indices[c][i]) and
                                 is_identity_row[owned_dofs.index_within_set(dof_indices[c][i])];
        indices_rows_host(offset + c, i) = is_identity ? invalid_index : index;
      }
    }

    CellIntegratorMixed<dim, dim, NumberHost> integrator_mixed(matrix_free,
                                                               dof_index,
                                                               kernel.get_quad_index());
    unsigned int                              c = offset;
    for(unsigned int const batch : batches)
    {
      integrator_mixed.reinit(batch);
      auto & integrator = integrator_mixed.get();

      unsigned int const n_lanes = matrix_free.n_active_entries_per_cell_batch(batch);
      unsigned int const n_dofs  = integrator.dofs_per_cell / n_component_blocks;
      for(unsigned int j = 0; j < n_dofs; ++j)
      {
        for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
          integrator.begin_dof_values()[i] = NumberHost(i == j ? 1.0 : 0.0);
        integrator.evaluate(dealii::EvaluationFlags::values);
        kernel.compute_volume_flux(integrator, batch);
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
          integrator.submit_value(kernel.get_volume_flux(q), q);
        integrator.integrate(dealii::EvaluationFlags::values);

        for(unsigned int v = 0; v < n_lanes; ++v)
          for(unsigned int i = 0; i < n_dofs; ++i)
            matrices_host(c + v, i, j) = integrator.begin_dof_values()[i][v];
      }
      c += n_lanes;
    }

    indices_host.copy_to_device(indices);
    indices_rows_host.copy_to_device(indices_rows);
    n_dofs_host.copy_to_device(n_dofs_of_cell);
    matrices_host.copy_to_device(matrices);
  }

  std::shared_ptr<Portable::OperatorBase<Number>> const momentum_operator_device;

  OperatorHost const & operator_host;

  std::vector<dealii::types::global_dof_index> const * const identity_rows;

  bool const diagonal_is_complete;

  bool         is_vector_valued   = false;
  bool         is_l2_conforming   = true;
  unsigned int n_component_blocks = dim;

  unsigned int version = std::numeric_limits<unsigned int>::max();

  Portable::ConstrainedDoFs<Number> constrained_dofs;

  // covered cell, degree of freedom
  Kokkos::View<unsigned int **, Kokkos::LayoutLeft, MemorySpace> indices;
  Kokkos::View<unsigned int **, Kokkos::LayoutLeft, MemorySpace> indices_rows;

  // number of degrees of freedom per block of the matrix
  Kokkos::View<unsigned int *, Kokkos::LayoutLeft, MemorySpace> n_dofs_of_cell;

  // covered cell, row, column
  Kokkos::View<Number ***, Kokkos::LayoutLeft, MemorySpace> matrices;
};

} // namespace DeviceImplementation
} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_IMMERSED_OBSTACLE_OPERATOR_H_ */
