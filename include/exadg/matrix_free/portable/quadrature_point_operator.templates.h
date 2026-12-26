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

#ifndef EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_TEMPLATES_H_
#define EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_TEMPLATES_H_

// ExaDG
#include <exadg/matrix_free/portable/cell_operator.h>
#include <exadg/matrix_free/portable/diagonal.h>
#include <exadg/matrix_free/portable/quadrature_point_maps.h>
#include <exadg/matrix_free/portable/quadrature_point_operator.h>
#include <exadg/matrix_free/portable/quadrature_point_operator_general.h>

// C/C++
#include <algorithm>
#include <array>

namespace ExaDG
{
namespace Portable
{
/**
 * Applies the stored maps in the quadrature points in reference coordinates.
 */
template<int dim, int n_components, typename Number, bool with_values>
struct QuadraturePointKernel
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  typedef QuadraturePointMap<dim, n_components> Map;

  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    with_values ? (dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients) :
                  dealii::EvaluationFlags::gradients;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate = evaluate;

  // quadrature point, entry of the lower triangle, cell
  Kokkos::View<Number ***, Kokkos::LayoutLeft, MemorySpace> gradient_maps;
  // quadrature point, cell
  Kokkos::View<Number **, Kokkos::LayoutLeft, MemorySpace> value_factors;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    QuadraturePoint const point = get_quadrature_point(integrator, q);

    auto const & shared_data = integrator.get_matrix_free_data()->shared_data[0];

    Number gradient[Map::n_gradient], flux[Map::n_gradient];
    for(unsigned int i = 0; i < Map::n_gradient; ++i)
      gradient[i] = shared_data.gradients(q, i % dim, i / dim);

    Map::apply(flux, gradient, [&](unsigned int const entry) {
      return gradient_maps(point.q, entry, point.cell);
    });

    for(unsigned int i = 0; i < Map::n_gradient; ++i)
      shared_data.gradients(q, i % dim, i / dim) = flux[i];

    if constexpr(with_values)
    {
      Number const factor = value_factors(point.q, point.cell);
      for(unsigned int c = 0; c < n_components; ++c)
        shared_data.values(q, c) *= factor;
    }
  }
};

template<int dim, int degree, int n_components, typename Number, bool with_values>
class QuadraturePointOperator
  : public CellOperator<dim,
                        degree,
                        n_components,
                        Number,
                        QuadraturePointKernel<dim, n_components, Number, with_values>>
{
public:
  typedef QuadraturePointKernel<dim, n_components, Number, with_values> Kernel;
  typedef CellOperator<dim, degree, n_components, Number, Kernel>       Base;
  typedef ExaDG::OperatorBase<dim, Number, n_components>                OperatorHost;
  typedef typename OperatorHost::LocalVector                            LocalVector;

  QuadraturePointOperator(OperatorHost const & operator_host) : operator_host(operator_host)
  {
    Base::initialize(operator_host.get_matrix_free(),
                     operator_host.get_affine_constraints(),
                     operator_host.get_dof_index(),
                     operator_host.get_quad_index(),
                     Kernel(),
                     false /* copy_geometry */);
  }

  void
  update() final
  {
    update_cell_integrals();
    this->set_additional_operator(
      assemble_boundary_face_integrals(operator_host, this->get_group_partitioner()));
  }

protected:
  bool
  add_diagonal_of_cell_integrals(typename Base::VectorType & diagonal) const final
  {
    auto const & data = this->get_matrix_free().get_cell_loop_data().colors[0];
    if(data.has_hanging_nodes)
      return false;

    add_diagonal_sum_factorization<dim, degree, n_components, with_values>(
      data, DiagonalCoefficients{kernel}, diagonal.get_values());
    return true;
  }

private:
  struct DiagonalCoefficients
  {
    DEAL_II_HOST_DEVICE void
    operator()(Number * const     values,
               unsigned int const cell,
               unsigned int const c,
               unsigned int const a,
               unsigned int const b) const
    {
      if(a == dim)
      {
        if constexpr(with_values)
          for(unsigned int q = 0; q < Base::n_q_points; ++q)
            values[q] = kernel.value_factors(q, cell);
      }
      else
      {
        unsigned int const row   = c * dim + a;
        unsigned int const entry = row * (row + 1) / 2 + c * dim + b;
        for(unsigned int q = 0; q < Base::n_q_points; ++q)
          values[q] = kernel.gradient_maps(q, entry, cell);
      }
    }

    Kernel kernel;
  };

  void
  update_cell_integrals()
  {
    dealii::MatrixFree<dim, Number> const & matrix_free =
      operator_host.get_matrix_free_homogeneous();

    unsigned int const n_cells        = this->get_matrix_free().n_cells();
    unsigned int const n_cell_batches = matrix_free.n_cell_batches();
    unsigned int constexpr n_q_points = Base::n_q_points;
    unsigned int constexpr n          = Kernel::Map::n;

    RankGroup const & group = this->get_group_partitioner().get_group();

    if(group.is_owner() and kernel.gradient_maps.extent(2) != n_cells)
    {
      kernel.gradient_maps = decltype(
        kernel.gradient_maps)(Kokkos::view_alloc("gradient_maps", Kokkos::WithoutInitializing),
                              n_q_points,
                              Kernel::Map::n_entries,
                              n_cells);
      if(with_values)
        kernel.value_factors = decltype(kernel.value_factors)(
          Kokkos::view_alloc("value_factors", Kokkos::WithoutInitializing), n_q_points, n_cells);
    }

    // The data is large, so it is copied in parts. All ranks of the group fill the same number of
    // batches at once.
    unsigned int constexpr n_lanes = dealii::VectorizedArray<Number>::size();
    unsigned int const n_batches_per_part =
      std::max(1024 / static_cast<unsigned int>(group.size()), 32u);
    unsigned int const n_cells_per_part = n_batches_per_part * n_lanes;
    unsigned int const n_parts =
      dealii::Utilities::MPI::max((n_cell_batches + n_batches_per_part - 1) / n_batches_per_part,
                                  group.get_communicator());

    SharedView<decltype(kernel.gradient_maps)> const gradient_maps_host(group,
                                                                        true /* pinned */,
                                                                        n_q_points,
                                                                        Kernel::Map::n_entries,
                                                                        n_cells_per_part *
                                                                          group.size());
    SharedView<decltype(kernel.value_factors)> const value_factors_host(
      group, true /* pinned */, n_q_points, with_values ? n_cells_per_part * group.size() : 0);

    // first cell and number of cells of the current part for all ranks
    SharedView<Kokkos::View<unsigned int **, Kokkos::LayoutLeft, Kokkos::HostSpace>> const cells(
      group, false /* pinned */, 2, group.size());

    unsigned int const first_cell_host = group.get_rank() * n_cells_per_part;

    // deviation from the form of the map implemented on the device
    Number deviation = 0.0;

    typename OperatorHost::IntegratorCell integrator(matrix_free,
                                                     operator_host.get_dof_index(),
                                                     operator_host.get_quad_index());

    LocalVector matrices, gradient_maps_batch(n_q_points * Kernel::Map::n_entries);
    for(unsigned int part = 0; part < n_parts; ++part)
    {
      unsigned int const begin = std::min(part * n_batches_per_part, n_cell_batches);
      unsigned int const end   = std::min(begin + n_batches_per_part, n_cell_batches);

      unsigned int const first_cell = this->get_matrix_free().get_cell_index(begin, 0);
      cells(0, group.get_rank())    = first_cell;
      cells(1, group.get_rank())    = this->get_matrix_free().get_cell_index(end, 0) - first_cell;

      for(unsigned int batch = begin; batch < end; ++batch)
      {
        operator_host.compute_quadrature_point_matrices(integrator, batch, matrices);

        unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);
        unsigned int const cell =
          first_cell_host + this->get_matrix_free().get_cell_index(batch, 0) - first_cell;

        unsigned int entry = 0;
        for(unsigned int i = n_components; i < n; ++i)
          for(unsigned int j = n_components; j <= i; ++j)
            for(unsigned int q = 0; q < n_q_points; ++q, ++entry)
              gradient_maps_batch[entry] = matrices[(q * n + i) * n + j];

        if(n_filled == n_lanes)
        {
          std::array<Number *, n_lanes> pointers;
          for(unsigned int v = 0; v < n_lanes; ++v)
            pointers[v] = &gradient_maps_host(0, 0, cell + v);
          dealii::vectorized_transpose_and_store(false /* add_into */,
                                                 gradient_maps_batch.size(),
                                                 gradient_maps_batch.data(),
                                                 pointers);
        }
        else
        {
          for(unsigned int v = 0; v < n_filled; ++v)
          {
            Number * const pointer = &gradient_maps_host(0, 0, cell + v);
            for(unsigned int i = 0; i < gradient_maps_batch.size(); ++i)
              pointer[i] = gradient_maps_batch[i][v];
          }
        }

        if(with_values)
          for(unsigned int q = 0; q < n_q_points; ++q)
            for(unsigned int v = 0; v < n_filled; ++v)
              value_factors_host(q, cell + v) = matrices[q * n * n][v];

        deviation =
          std::max(deviation,
                   Kernel::Map::calculate_deviation(matrices, n_q_points, n_filled, with_values));
      }

      cells.synchronize();
      gradient_maps_host.synchronize();
      if(group.is_owner())
        for(unsigned int rank = 0; rank < group.size(); ++rank)
        {
          if(cells(1, rank) == 0)
            continue;

          auto const range = Kokkos::make_pair(cells(0, rank), cells(0, rank) + cells(1, rank));
          auto const range_host =
            Kokkos::make_pair(rank * n_cells_per_part, rank * n_cells_per_part + cells(1, rank));
          Kokkos::deep_copy(
            Kokkos::subview(kernel.gradient_maps, Kokkos::ALL, Kokkos::ALL, range),
            Kokkos::subview(gradient_maps_host.get_view(), Kokkos::ALL, Kokkos::ALL, range_host));
          if(with_values)
            Kokkos::deep_copy(Kokkos::subview(kernel.value_factors, Kokkos::ALL, range),
                              Kokkos::subview(value_factors_host.get_view(),
                                              Kokkos::ALL,
                                              range_host));
        }
      // wait until the memory can be filled again
      cells.synchronize();
    }

    Kernel::Map::check_deviation(deviation);

    this->set_kernel(kernel);
  }

  OperatorHost const & operator_host;

  Kernel kernel;
};

template<int degree, int dim, int n_components, typename Number>
std::shared_ptr<OperatorBase<Number>>
create_quadrature_point_operator_for_degree(
  ExaDG::OperatorBase<dim, Number, n_components> const & operator_host,
  unsigned int const                                     degree_runtime)
{
  if(degree_runtime == degree)
  {
    if(operator_host.cell_integral_needs_values())
      return std::make_shared<QuadraturePointOperator<dim, degree, n_components, Number, true>>(
        operator_host);
    else
      return std::make_shared<QuadraturePointOperator<dim, degree, n_components, Number, false>>(
        operator_host);
  }

  if constexpr(degree < max_degree_quadrature_point_operator)
    return create_quadrature_point_operator_for_degree<degree + 1>(operator_host, degree_runtime);

  AssertThrow(false, dealii::ExcMessage("Polynomial degree is not implemented on the device."));
  return nullptr;
}

template<int dim, int n_components, typename Number>
std::shared_ptr<OperatorBase<Number>>
create_quadrature_point_operator(
  ExaDG::OperatorBase<dim, Number, n_components> const & operator_host)
{
  dealii::DoFHandler<dim> const & dof_handler =
    operator_host.get_matrix_free().get_dof_handler(operator_host.get_dof_index());

  if(dof_handler.get_fe_collection().size() > 1 or
     not(dof_handler.get_fe().reference_cell().is_hyper_cube()))
    return std::make_shared<QuadraturePointOperatorGeneral<dim, n_components, Number>>(
      operator_host);

  unsigned int const degree = dof_handler.get_fe().degree;

  return create_quadrature_point_operator_for_degree<1>(operator_host, degree);
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_TEMPLATES_H_ */
