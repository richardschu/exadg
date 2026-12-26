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
 * Forms in which the maps of the gradients are stored, see QuadraturePointMap (Full) and
 * FactorizedQuadraturePointMap (FactorizedIdentity, FactorizedMetric).
 */
enum class QuadraturePointMapType
{
  Full,
  FactorizedIdentity,
  FactorizedMetric
};

struct QuadraturePointMapForm
{
  QuadraturePointMapType type = QuadraturePointMapType::Full;

  // number of symmetric matrices in the factorized forms
  unsigned int n_tensors = 0;
};

/**
 * Factorized form of a QuadraturePointMap with dim components, which has less entries and is
 * therefore faster to apply, since the operator is limited by the memory bandwidth. With the matrix
 * P, symmetric matrices K, B, and T_i, and scalars alpha and gamma, the flux of the gradient G in
 * reference coordinates (rows: components) is
 *
 *   flux = sigma * P + G * K ,   L = G * P^T ,
 *
 * with
 *
 *   sigma = alpha * tr(L) * I + gamma * L^T + tr(L) * B + (B : L) * I + sum_i (T_i : L) * T_i
 *
 * for FactorizedIdentity and
 *
 *   sigma = alpha * (B : L) * B + gamma * B * (L + L^T) * B
 *
 * for FactorizedMetric. For elasticity, P contains the gradients of the reference coordinates in
 * the current configuration and K the stress. The first form includes neo-Hookean materials,
 * optionally with an isochoric part (B) and fibers (T_i), the second one the St. Venant-Kirchhoff
 * material with B = F * F^T.
 *
 * `n_tensors` is the number of the matrices B, T_1, T_2, ..., i.e. one for FactorizedMetric, and
 * zero for FactorizedIdentity if there are none of them. The entries are stored in the order P, K,
 * alpha, gamma, B, T_1, T_2, ..., with the lower triangles of the symmetric matrices.
 */
template<int dim>
struct FactorizedQuadraturePointMap
{
  static constexpr unsigned int n_symmetric = dim * (dim + 1) / 2;

  static constexpr unsigned int first_K     = dim * dim;
  static constexpr unsigned int first_alpha = first_K + n_symmetric;
  static constexpr unsigned int first_gamma = first_alpha + 1;
  static constexpr unsigned int first_B     = first_gamma + 1;

  static DEAL_II_HOST_DEVICE unsigned int
  get_n_entries(unsigned int const n_tensors)
  {
    return first_B + n_tensors * n_symmetric;
  }

  /**
   * Position of the entry (i,j) in the lower triangle of a symmetric matrix.
   */
  static DEAL_II_HOST_DEVICE unsigned int
  get_index_symmetric(unsigned int const i, unsigned int const j)
  {
    return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i;
  }

  /**
   * Computes the flux, where `get_entry(i)` returns entry i of the map.
   */
  template<QuadraturePointMapType type, typename Number, typename GetEntry>
  static DEAL_II_HOST_DEVICE void
  apply(Number (&flux)[dim * dim],
        Number const (&gradient)[dim * dim],
        unsigned int const n_tensors,
        GetEntry const &   get_entry)
  {
    Number P[dim * dim], K[n_symmetric];
    for(unsigned int i = 0; i < dim * dim; ++i)
      P[i] = get_entry(i);
    for(unsigned int i = 0; i < n_symmetric; ++i)
      K[i] = get_entry(first_K + i);

    Number L[dim][dim];
    for(unsigned int c = 0; c < dim; ++c)
      for(unsigned int k = 0; k < dim; ++k)
      {
        L[c][k] = gradient[c * dim] * P[k * dim];
        for(unsigned int a = 1; a < dim; ++a)
          L[c][k] += gradient[c * dim + a] * P[k * dim + a];
      }

    Number const alpha = get_entry(first_alpha);
    Number const gamma = get_entry(first_gamma);

    Number sigma[dim][dim];
    if constexpr(type == QuadraturePointMapType::FactorizedMetric)
      compute_sigma_metric(sigma, L, alpha, gamma, get_entry);
    else
      compute_sigma_identity(sigma, L, alpha, gamma, n_tensors, get_entry);

    for(unsigned int c = 0; c < dim; ++c)
      for(unsigned int a = 0; a < dim; ++a)
      {
        flux[c * dim + a] = 0.0;
        for(unsigned int k = 0; k < dim; ++k)
          flux[c * dim + a] +=
            sigma[c][k] * P[k * dim + a] + gradient[c * dim + k] * K[get_index_symmetric(a, k)];
      }
  }

  /**
   * Returns the entry of the map that couples the derivatives a and b of component c.
   */
  template<typename Number, typename GetEntry>
  static DEAL_II_HOST_DEVICE Number
  get_entry_of_component(unsigned int const             c,
                         unsigned int const             a,
                         unsigned int const             b,
                         QuadraturePointMapForm const & form,
                         GetEntry const &               get_entry)
  {
    Number const alpha = get_entry(first_alpha);
    Number const gamma = get_entry(first_gamma);
    Number const P_a   = get_entry(c * dim + a);
    Number const P_b   = get_entry(c * dim + b);

    Number result = get_entry(first_K + get_index_symmetric(a, b));
    if(form.type == QuadraturePointMapType::FactorizedIdentity)
      result += (alpha + gamma) * P_a * P_b;

    for(unsigned int t = 0; t < form.n_tensors; ++t)
    {
      // row c of the matrix multiplied by P
      Number T_a = 0.0, T_b = 0.0;
      for(unsigned int k = 0; k < dim; ++k)
      {
        Number const T = get_entry(first_B + t * n_symmetric + get_index_symmetric(c, k));
        T_a += T * get_entry(k * dim + a);
        T_b += T * get_entry(k * dim + b);
      }

      if(form.type == QuadraturePointMapType::FactorizedMetric)
      {
        // entry (a,b) of P^T * B * P
        Number product = 0.0;
        for(unsigned int i = 0; i < dim; ++i)
          for(unsigned int j = 0; j < dim; ++j)
            product += get_entry(i * dim + a) * get_entry(first_B + get_index_symmetric(i, j)) *
                       get_entry(j * dim + b);

        result += (alpha + gamma) * T_a * T_b +
                  gamma * get_entry(first_B + get_index_symmetric(c, c)) * product;
      }
      else
        result += t == 0 ? T_a * P_b + P_a * T_b : T_a * T_b;
    }

    return result;
  }

private:
  template<typename Number, typename GetEntry>
  static DEAL_II_HOST_DEVICE void
  compute_sigma_metric(Number (&sigma)[dim][dim],
                       Number const (&L)[dim][dim],
                       Number const     alpha,
                       Number const     gamma,
                       GetEntry const & get_entry)
  {
    Number B[dim][dim];
    for(unsigned int c = 0, entry = first_B; c < dim; ++c)
      for(unsigned int k = 0; k <= c; ++k, ++entry)
        B[c][k] = B[k][c] = get_entry(entry);

    // (L + L^T) * B
    Number product = 0.0, L_B[dim][dim];
    for(unsigned int c = 0; c < dim; ++c)
      for(unsigned int k = 0; k < dim; ++k)
      {
        product += B[c][k] * L[c][k];

        L_B[c][k] = 0.0;
        for(unsigned int i = 0; i < dim; ++i)
          L_B[c][k] += (L[c][i] + L[i][c]) * B[i][k];
      }

    // The result is symmetric.
    for(unsigned int c = 0; c < dim; ++c)
      for(unsigned int k = 0; k <= c; ++k)
      {
        Number sum = 0.0;
        for(unsigned int i = 0; i < dim; ++i)
          sum += B[c][i] * L_B[i][k];
        sigma[c][k] = sigma[k][c] = alpha * product * B[c][k] + gamma * sum;
      }
  }

  template<typename Number, typename GetEntry>
  static DEAL_II_HOST_DEVICE void
  compute_sigma_identity(Number (&sigma)[dim][dim],
                         Number const (&L)[dim][dim],
                         Number const       alpha,
                         Number const       gamma,
                         unsigned int const n_tensors,
                         GetEntry const &   get_entry)
  {
    Number trace = L[0][0];
    for(unsigned int c = 1; c < dim; ++c)
      trace += L[c][c];

    for(unsigned int c = 0; c < dim; ++c)
      for(unsigned int k = 0; k < dim; ++k)
        sigma[c][k] = gamma * L[k][c];

    Number pressure = alpha * trace;

    for(unsigned int t = 0; t < n_tensors; ++t)
    {
      Number T[n_symmetric];
      for(unsigned int i = 0; i < n_symmetric; ++i)
        T[i] = get_entry(first_B + t * n_symmetric + i);

      Number product = 0.0;
      for(unsigned int c = 0; c < dim; ++c)
        for(unsigned int k = 0; k < dim; ++k)
          product += T[get_index_symmetric(c, k)] * L[c][k];

      if(t == 0)
        pressure += product;

      Number const factor = t == 0 ? trace : product;
      for(unsigned int c = 0; c < dim; ++c)
        for(unsigned int k = 0; k < dim; ++k)
          sigma[c][k] += factor * T[get_index_symmetric(c, k)];
    }

    for(unsigned int c = 0; c < dim; ++c)
      sigma[c][c] += pressure;
  }
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_MAPS_H_ */
