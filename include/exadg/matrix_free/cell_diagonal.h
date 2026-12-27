/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#ifndef EXADG_MATRIX_FREE_CELL_DIAGONAL_H_
#define EXADG_MATRIX_FREE_CELL_DIAGONAL_H_

// C/C++
#include <algorithm>
#include <array>
#include <vector>

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/shape_info.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>

namespace ExaDG
{
/**
 * Computes the diagonal of the matrix of a cell integral by sum factorization.
 *
 * The standard way, dealii::MatrixFreeTools::compute_diagonal(), applies the cell integral to every
 * shape function of a cell. This class makes use of the fact that a cell integral couples values
 * and gradients in the same quadrature point only. The coupling coefficients K_{ab}(q) are obtained
 * by applying the cell integral to unit values and unit gradients on the reference cell, i.e., only
 * dim (+1) times per component. The diagonal
 *
 *   A_{ii} = sum_q sum_{a,b} D_a N_i(q) K_{ab}(q) D_b N_i(q) ,
 *
 * where D_a denotes the derivatives on the reference cell or the value, is a sum of tensor products
 * for shape functions N_i with tensor product structure.
 *
 * Constraints other than homogeneous Dirichlet boundary conditions couple the degrees of freedom of
 * a cell and are not covered.
 */
template<int dim, int n_components, typename Number>
class CellDiagonal
{
private:
  using VectorizedArray = dealii::VectorizedArray<Number>;
  using ShapeInfo       = dealii::internal::MatrixFreeFunctions::ShapeInfo<Number>;

public:
  static bool
  is_supported(ShapeInfo const &                              shape_info,
               dealii::EvaluationFlags::EvaluationFlags const evaluate,
               dealii::EvaluationFlags::EvaluationFlags const integrate)
  {
    return shape_info.element_type <=
             dealii::internal::MatrixFreeFunctions::ElementType::tensor_general and
           shape_info.data.size() == 1 and evaluate == integrate and
           not(evaluate & dealii::EvaluationFlags::hessians);
  }

  CellDiagonal(ShapeInfo const & shape_info, dealii::EvaluationFlags::EvaluationFlags const flags)
    : flags(flags),
      n_dofs_1d(shape_info.data[0].fe_degree + 1),
      n_q_points_1d(shape_info.data[0].n_q_points_1d),
      n_q_points(dealii::Utilities::pow(n_q_points_1d, dim))
  {
    if(flags & dealii::EvaluationFlags::gradients)
      for(unsigned int d = 0; d < dim; ++d)
        derivatives.push_back(d);
    if(flags & dealii::EvaluationFlags::values)
      derivatives.push_back(value);

    // products of two 1D shape functions, of which 0, 1, or 2 are differentiated
    auto const & N  = shape_info.data[0].shape_values;
    auto const & dN = shape_info.data[0].shape_gradients;
    for(auto & product : products_1d)
      product.resize(N.size());
    for(unsigned int i = 0; i < N.size(); ++i)
    {
      products_1d[0][i] = N[i] * N[i];
      products_1d[1][i] = N[i] * dN[i];
      products_1d[2][i] = dN[i] * dN[i];
    }

    coefficients.resize(derivatives.size() * derivatives.size() * n_q_points);
    unsigned int const n_max = std::max(n_dofs_1d, n_q_points_1d);
    for(auto & t : temp)
      t.resize(dealii::Utilities::pow(n_max, dim));
  }

  /**
   * Writes the diagonal into the degrees of freedom of the integrator, which has to be
   * reinitialized for the current cell. The function do_cell_integral() is the operation in the
   * quadrature points.
   */
  template<typename Operation>
  void
  compute(CellIntegrator<dim, n_components, Number> & integrator,
          Operation const &                           do_cell_integral)
  {
    unsigned int const n_derivatives = derivatives.size();

    // The data in the quadrature points is overwritten below. This call sets the state of the
    // integrator checked by dealii::FEEvaluation in debug mode.
    unsigned int const n_dofs = integrator.dofs_per_cell;
    std::fill_n(integrator.begin_dof_values(), n_dofs, VectorizedArray());
    integrator.evaluate(flags);

    diagonal.resize(n_dofs);
    diagonal.fill(VectorizedArray());

    for(unsigned int c = 0; c < n_components; ++c)
    {
      for(unsigned int b = 0; b < n_derivatives; ++b)
      {
        set_unit_data(integrator, c, derivatives[b]);

        do_cell_integral(integrator);

        for(unsigned int a = 0; a < n_derivatives; ++a)
        {
          VectorizedArray * coefficient = get_coefficient(a, b);
          for(unsigned int q = 0; q < n_q_points; ++q)
            coefficient[q] = get_data(integrator, c, derivatives[a], q);
        }
      }

      for(unsigned int a = 0; a < n_derivatives; ++a)
      {
        for(unsigned int b = a; b < n_derivatives; ++b)
        {
          VectorizedArray * coefficient = get_coefficient(a, b);
          if(a != b)
          {
            VectorizedArray const * coefficient_transposed = get_coefficient(b, a);
            for(unsigned int q = 0; q < n_q_points; ++q)
              coefficient[q] += coefficient_transposed[q];
          }

          add_tensor_product(diagonal.data() + c * (n_dofs / n_components),
                             coefficient,
                             derivatives[a],
                             derivatives[b]);
        }
      }
    }

    std::copy_n(diagonal.data(), n_dofs, integrator.begin_dof_values());
  }

private:
  // index of the value, the indices 0, ..., dim-1 are the derivatives
  static constexpr unsigned int value = dim;

  static VectorizedArray &
  get_data(CellIntegrator<dim, n_components, Number> & integrator,
           unsigned int const                          component,
           unsigned int const                          derivative,
           unsigned int const                          q)
  {
    unsigned int const index = component * integrator.n_q_points + q;
    return derivative == value ? integrator.begin_values()[index] :
                                 integrator.begin_gradients()[index * dim + derivative];
  }

  void
  set_unit_data(CellIntegrator<dim, n_components, Number> & integrator,
                unsigned int const                          component,
                unsigned int const                          derivative) const
  {
    if(flags & dealii::EvaluationFlags::values)
      std::fill_n(integrator.begin_values(), n_components * n_q_points, VectorizedArray());
    if(flags & dealii::EvaluationFlags::gradients)
      std::fill_n(integrator.begin_gradients(), n_components * n_q_points * dim, VectorizedArray());

    for(unsigned int q = 0; q < n_q_points; ++q)
      get_data(integrator, component, derivative, q) = Number(1.0);
  }

  VectorizedArray *
  get_coefficient(unsigned int const a, unsigned int const b)
  {
    return coefficients.data() + (a * derivatives.size() + b) * n_q_points;
  }

  /**
   * Adds sum_q D_a N_i(q) coefficient(q) D_b N_i(q) for all shape functions i.
   */
  void
  add_tensor_product(VectorizedArray *       dst,
                     VectorizedArray const * coefficient,
                     unsigned int const      a,
                     unsigned int const      b)
  {
    VectorizedArray const * in = coefficient;

    unsigned int stride   = 1;
    unsigned int n_blocks = n_q_points / n_q_points_1d;
    for(unsigned int d = 0; d < dim; ++d)
    {
      VectorizedArray * out     = temp[d % 2].data();
      Number const *    product = products_1d[(a == d) + (b == d)].data();

      for(unsigned int block = 0; block < n_blocks; ++block)
      {
        for(unsigned int s = 0; s < stride; ++s)
        {
          for(unsigned int i = 0; i < n_dofs_1d; ++i)
          {
            VectorizedArray sum = VectorizedArray();
            for(unsigned int q = 0; q < n_q_points_1d; ++q)
              sum += product[i * n_q_points_1d + q] * in[(block * n_q_points_1d + q) * stride + s];
            out[(block * n_dofs_1d + i) * stride + s] = sum;
          }
        }
      }

      in = out;
      stride *= n_dofs_1d;
      n_blocks /= n_q_points_1d;
    }

    for(unsigned int i = 0; i < stride; ++i)
      dst[i] += in[i];
  }

  dealii::EvaluationFlags::EvaluationFlags const flags;

  unsigned int const n_dofs_1d;
  unsigned int const n_q_points_1d;
  unsigned int const n_q_points;

  // derivatives (and value) that are used by the cell integral
  std::vector<unsigned int> derivatives;

  std::array<dealii::AlignedVector<Number>, 3> products_1d;

  dealii::AlignedVector<VectorizedArray>                coefficients;
  dealii::AlignedVector<VectorizedArray>                diagonal;
  std::array<dealii::AlignedVector<VectorizedArray>, 2> temp;
};

} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_CELL_DIAGONAL_H_ */
