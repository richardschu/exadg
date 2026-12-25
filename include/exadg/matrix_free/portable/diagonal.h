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

#ifndef EXADG_MATRIX_FREE_PORTABLE_DIAGONAL_H_
#define EXADG_MATRIX_FREE_PORTABLE_DIAGONAL_H_

// deal.II
#include <deal.II/base/memory_space.h>
#include <deal.II/base/utilities.h>

// portable multigrid
#include <portable_multigrid/matrix_free_dealii/portable_batched_cell_loop.h>

namespace ExaDG
{
namespace Portable
{
/**
 * Adds the diagonal of a cell operator with tensor-product elements on hypercubes. The diagonal
 * entry of the shape function i is the sum over all quadrature points of
 *
 *   D_ab d_a(phi_i) d_b(phi_i) + c phi_i phi_i,
 *
 * where the derivatives refer to the reference coordinates. Every term is a tensor product, i.e.
 * sum factorization is possible, which is much faster than applying the operator to unit vectors.
 *
 * `Coefficients` is copied to the device and provides
 *
 *   // Writes the coefficients in all quadrature points of a cell, including the quadrature weight:
 *   // D_ab for a, b < dim, and c for a = b = dim.
 *   DEAL_II_HOST_DEVICE void
 *   operator()(Number * values,
 *              unsigned int const cell,
 *              unsigned int const component,
 *              unsigned int const a,
 *              unsigned int const b) const;
 *
 * Hanging nodes are not implemented.
 */
template<int  dim,
         int  degree,
         int  n_components,
         bool with_values,
         typename Number,
         typename Coefficients>
void
add_diagonal_sum_factorization(
  Copy::Portable::internal::batched::PrecomputedData<dim, Number> const & data,
  Coefficients const &                                                    coefficients,
  Number * const                                                          dst)
{
  auto const dof_indices     = data.dof_indices;
  auto const shape_values    = data.shape_values;
  auto const shape_gradients = data.shape_gradients;

  unsigned int constexpr n_1d   = degree + 1;
  unsigned int constexpr n_dofs = dealii::Utilities::pow(n_1d, dim);

  Kokkos::parallel_for(
    "ExaDG::Portable::add_diagonal_sum_factorization",
    Kokkos::RangePolicy<dealii::MemorySpace::Default::kokkos_space::execution_space>(
      0, data.n_cells * n_components),
    KOKKOS_LAMBDA(int const index) {
      unsigned int const cell = index / n_components;
      unsigned int const c    = index % n_components;

      Number result[n_dofs] = {};

      // a = b = dim: values
      for(unsigned int a = 0; a < (with_values ? dim + 1 : dim); ++a)
        for(unsigned int b = (a == dim ? dim : 0); b <= a; ++b)
        {
          Number values[n_dofs];
          coefficients(values, cell, c, a, b);

          unsigned int stride = 1;
          for(unsigned int d = 0; d < dim; ++d, stride *= n_1d)
          {
            auto const & shape_a = a == d ? shape_gradients : shape_values;
            auto const & shape_b = b == d ? shape_gradients : shape_values;

            for(unsigned int line = 0; line < n_dofs / n_1d; ++line)
            {
              unsigned int const begin = (line / stride) * stride * n_1d + line % stride;

              Number in[n_1d];
              for(unsigned int q = 0; q < n_1d; ++q)
                in[q] = values[begin + q * stride];
              for(unsigned int i = 0; i < n_1d; ++i)
              {
                Number sum = 0.0;
                for(unsigned int q = 0; q < n_1d; ++q)
                  sum += shape_a(i * n_1d + q) * shape_b(i * n_1d + q) * in[q];
                values[begin + i * stride] = sum;
              }
            }
          }

          // D is symmetric
          Number const factor = a == b ? 1.0 : 2.0;
          for(unsigned int i = 0; i < n_dofs; ++i)
            result[i] += factor * values[i];
        }

      for(unsigned int i = 0; i < n_dofs; ++i)
      {
        unsigned int const dof = dof_indices(c * n_dofs + i, cell);
        if(dof != dealii::numbers::invalid_unsigned_int)
          Kokkos::atomic_add(&dst[dof], result[i]);
      }
    });
  Kokkos::fence();
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_DIAGONAL_H_ */
