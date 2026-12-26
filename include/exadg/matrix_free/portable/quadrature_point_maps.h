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

#ifndef EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_MAPS_H_
#define EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_MAPS_H_

// ExaDG
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/matrix_free/portable/sparse_matrix.h>
#include <exadg/operators/operator_base.h>

// C/C++
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Linear map of a symmetric operator in a quadrature point in reference coordinates, see
 * ExaDG::OperatorBase::compute_quadrature_point_matrices(): a symmetric matrix for the gradients,
 * of which the lower triangle is stored, and one factor for the values of all components.
 */
template<int dim, int n_components>
struct QuadraturePointMap
{
  // number of rows of the matrices on the CPU
  static constexpr unsigned int n = n_components * (dim + 1);

  // number of entries of the gradient and of the lower triangle of the map
  static constexpr unsigned int n_gradient = n_components * dim;
  static constexpr unsigned int n_entries  = n_gradient * (n_gradient + 1) / 2;

  /**
   * Computes `flux = map * gradient`, where `get_entry(i)` returns entry i of the lower triangle.
   */
  template<typename Number, typename GetEntry>
  static DEAL_II_HOST_DEVICE void
  apply(Number (&flux)[n_gradient],
        Number const (&gradient)[n_gradient],
        GetEntry const & get_entry)
  {
    for(unsigned int i = 0; i < n_gradient; ++i)
      flux[i] = 0.0;

    unsigned int entry = 0;
    for(unsigned int i = 0; i < n_gradient; ++i)
    {
      for(unsigned int j = 0; j < i; ++j, ++entry)
      {
        Number const map = get_entry(entry);
        flux[i] += map * gradient[j];
        flux[j] += map * gradient[i];
      }
      flux[i] += get_entry(entry) * gradient[i];
      ++entry;
    }
  }

  /**
   * Returns the relative deviation of the matrices of all quadrature points of a cell batch from
   * this form.
   */
  template<typename Number>
  static Number
  calculate_deviation(dealii::AlignedVector<dealii::VectorizedArray<Number>> const & matrices,
                      unsigned int const                                             n_q_points,
                      unsigned int const                                             n_filled_lanes,
                      bool const                                                     with_values)
  {
    dealii::VectorizedArray<Number> max_gradient = 0.0, difference_gradient = 0.0;
    dealii::VectorizedArray<Number> max_value = 0.0, difference_value = 0.0;

    for(unsigned int q = 0; q < n_q_points; ++q)
    {
      auto const * const matrix = matrices.data() + q * n * n;

      for(unsigned int i = n_components; i < n; ++i)
      {
        max_gradient = std::max(max_gradient, std::abs(matrix[i * n + i]));
        for(unsigned int j = n_components; j < i; ++j)
        {
          max_gradient = std::max(max_gradient, std::abs(matrix[i * n + j]));
          difference_gradient =
            std::max(difference_gradient, std::abs(matrix[i * n + j] - matrix[j * n + i]));
        }
      }

      max_value = std::max(max_value, std::abs(matrix[0]));
      for(unsigned int i = 0; i < n_components; ++i)
      {
        difference_value = std::max(difference_value,
                                    with_values ? std::abs(matrix[i * n + i] - matrix[0]) :
                                                  std::abs(matrix[i * n + i]));
        for(unsigned int j = 0; j < n; ++j)
          if(i != j)
            difference_value =
              std::max(difference_value,
                       std::max(std::abs(matrix[i * n + j]), std::abs(matrix[j * n + i])));
      }
    }

    Number deviation = 0.0;
    for(unsigned int v = 0; v < n_filled_lanes; ++v)
    {
      if(difference_gradient[v] > Number(0.0))
        deviation = std::max(deviation, difference_gradient[v] / max_gradient[v]);
      if(difference_value[v] > Number(0.0))
        deviation =
          std::max(deviation,
                   difference_value[v] / (max_value[v] + std::numeric_limits<Number>::min()));
    }
    return deviation;
  }

  template<typename Number>
  static void
  check_deviation(Number const deviation)
  {
    // Not a number (e.g. invalid Jacobian) is treated by the solver as on the CPU.
    AssertThrow(not(deviation > Number(1.e4) * std::numeric_limits<Number>::epsilon()),
                dealii::ExcMessage("The linear map in the quadrature points does not have the form "
                                   "implemented on the device (symmetric map of the gradients and "
                                   "scalar factor for the values)."));
  }
};

/**
 * Assembles the homogeneous boundary face integrals of `operator_host` as a sparse matrix on the
 * device, with the constraints of the operator resolved. Returns a null pointer if the cells of
 * the ranks that share the device do not have such integrals.
 */
template<int dim, int n_components, typename Number>
std::shared_ptr<SparseMatrix<Number> const>
assemble_boundary_face_integrals(
  ExaDG::OperatorBase<dim, Number, n_components> const & operator_host,
  GroupPartitioner const &                               partitioner)
{
  dealii::MatrixFree<dim, Number> const & matrix_free = operator_host.get_matrix_free_homogeneous();
  dealii::AffineConstraints<Number> const & constraints = operator_host.get_affine_constraints();

  typename SparseMatrix<Number>::Entries entries;

  std::vector<dealii::types::global_dof_index> dof_indices;

  // degrees of freedom (local index and weight) that a degree of freedom of an element depends on
  std::vector<std::vector<std::pair<unsigned int, Number>>> resolved;

  operator_host.loop_over_boundary_face_matrices(
    [&](unsigned int const face, auto const & integrator, auto const & matrix) {
      unsigned int const dofs_per_cell = integrator.dofs_per_cell;
      auto const &       numbering     = integrator.get_internal_dof_numbering();

      dof_indices.resize(dofs_per_cell);
      resolved.resize(dofs_per_cell);

      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(face); ++v)
      {
        auto const cell = matrix_free.get_face_iterator(face, v).first;
        cell->as_dof_handler_iterator(matrix_free.get_dof_handler(operator_host.get_dof_index()))
          ->get_dof_indices(dof_indices);

        for(unsigned int i = 0; i < dofs_per_cell; ++i)
        {
          dealii::types::global_dof_index const index = dof_indices[numbering[i]];

          resolved[i].clear();
          if(constraints.is_constrained(index))
          {
            for(auto const & [column, weight] : *constraints.get_constraint_entries(index))
              resolved[i].emplace_back(partitioner.get_index(column), weight);
          }
          else
            resolved[i].emplace_back(partitioner.get_index(index), Number(1.0));
        }

        for(unsigned int i = 0; i < dofs_per_cell; ++i)
          for(unsigned int j = 0; j < dofs_per_cell; ++j)
          {
            Number const value = matrix[i * dofs_per_cell + j][v];
            if(value != Number(0.0))
              for(auto const & [row, weight_row] : resolved[i])
                for(auto const & [column, weight_column] : resolved[j])
                  entries.push_back({{row, column}, weight_row * value * weight_column});
          }
      }
    });

  RankGroup const & group = partitioner.get_group();
  if(group.get_offset_and_sum(entries.size()).second == 0)
    return nullptr;

  // sum up the contributions of the cells
  std::sort(entries.begin(), entries.end(), [](auto const & a, auto const & b) {
    return a.first < b.first;
  });
  std::size_t last = 0;
  for(std::size_t i = 1; i < entries.size(); ++i)
  {
    if(entries[i].first == entries[last].first)
      entries[last].second += entries[i].second;
    else
      entries[++last] = entries[i];
  }
  if(not(entries.empty()))
    entries.resize(last + 1);

  return std::make_shared<SparseMatrix<Number> const>(group, entries);
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_MAPS_H_ */
