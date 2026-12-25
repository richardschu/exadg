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
#include <map>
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
   * Returns the relative deviation of the matrix of quadrature point `q` from this form.
   */
  template<typename Number>
  static Number
  calculate_deviation(dealii::AlignedVector<dealii::VectorizedArray<Number>> const & matrices,
                      unsigned int const                                             q,
                      unsigned int const                                             n_filled_lanes,
                      bool const                                                     with_values)
  {
    auto const matrix = [&](unsigned int const i, unsigned int const j) {
      return matrices[(q * n + i) * n + j];
    };

    Number deviation = 0.0;

    dealii::VectorizedArray<Number> max_entry = 0.0, max_difference = 0.0;
    for(unsigned int i = n_components; i < n; ++i)
      for(unsigned int j = n_components; j <= i; ++j)
      {
        max_entry      = std::max(max_entry, std::abs(matrix(i, j)));
        max_difference = std::max(max_difference, std::abs(matrix(i, j) - matrix(j, i)));
      }
    for(unsigned int v = 0; v < n_filled_lanes; ++v)
      if(max_difference[v] > Number(0.0))
        deviation = std::max(deviation, max_difference[v] / max_entry[v]);

    for(unsigned int i = 0; i < n_components; ++i)
      for(unsigned int j = 0; j < n; ++j)
      {
        dealii::VectorizedArray<Number> difference = std::abs(matrix(i, j));
        if(i == j)
          difference = with_values ? std::abs(matrix(i, i) - matrix(0, 0)) : matrix(i, i);
        else if(j >= n_components)
          difference = std::max(difference, std::abs(matrix(j, i)));
        for(unsigned int v = 0; v < n_filled_lanes; ++v)
          if(difference[v] != Number(0.0))
            deviation = std::max(deviation,
                                 std::abs(difference[v]) / (std::abs(matrix(0, 0)[v]) +
                                                            std::numeric_limits<Number>::min()));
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
 * this process do not have such integrals.
 */
template<int dim, int n_components, typename Number>
std::shared_ptr<SparseMatrix<Number> const>
assemble_boundary_face_integrals(
  ExaDG::OperatorBase<dim, Number, n_components> const & operator_host,
  dealii::Utilities::MPI::Partitioner const &            partitioner)
{
  dealii::MatrixFree<dim, Number> const & matrix_free = operator_host.get_matrix_free_homogeneous();
  dealii::AffineConstraints<Number> const & constraints = operator_host.get_affine_constraints();

  std::map<std::pair<unsigned int, unsigned int>, Number> entries;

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
              resolved[i].emplace_back(partitioner.global_to_local(column), weight);
          }
          else
            resolved[i].emplace_back(partitioner.global_to_local(index), Number(1.0));
        }

        for(unsigned int i = 0; i < dofs_per_cell; ++i)
          for(unsigned int j = 0; j < dofs_per_cell; ++j)
          {
            Number const value = matrix[i * dofs_per_cell + j][v];
            if(value != Number(0.0))
              for(auto const & [row, weight_row] : resolved[i])
                for(auto const & [column, weight_column] : resolved[j])
                  entries[{row, column}] += weight_row * value * weight_column;
          }
      }
    });

  if(entries.empty())
    return nullptr;

  return std::make_shared<SparseMatrix<Number> const>(entries);
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_MAPS_H_ */
