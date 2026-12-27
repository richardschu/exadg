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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_UTILITIES_LINEAR_ALGEBRA_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_UTILITIES_LINEAR_ALGEBRA_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/exceptions.h>

namespace ExaDG
{
namespace LinearAlgebra
{
/*
 * Small dense linear algebra for problems whose size is the number of stored vectors (e.g.,
 * previous iterates or time steps), not the number of unknowns.
 */

/*
 * Own implementation of a dense square matrix of size M x M, stored row-wise and initialized with
 * zeros. The accessors `get()` and `set()` check the indices.
 */
template<typename Number>
class Matrix
{
public:
  // Constructor.
  Matrix(unsigned int const size) : M(size)
  {
    data.resize(M * M);

    init();
  }

  void
  init()
  {
    for(unsigned int i = 0; i < M; ++i)
      for(unsigned int j = 0; j < M; ++j)
        data[i * M + j] = Number(0.0);
  }

  Number
  get(unsigned int const i, unsigned int const j) const
  {
    AssertThrow(i < M and j < M, dealii::ExcMessage("Index exceeds matrix dimensions."));

    return data[i * M + j];
  }

  void
  set(Number const value, unsigned int const i, unsigned int const j)
  {
    AssertThrow(i < M and j < M, dealii::ExcMessage("Index exceeds matrix dimensions."));

    data[i * M + j] = value;
  }

private:
  // number of rows and columns of matrix
  unsigned int const  M;
  std::vector<Number> data;
};

/*
 * QR decomposition of the matrix whose columns are the vectors `Q` via modified Gram-Schmidt. On
 * output, `Q` contains the orthonormal columns and `R` the upper triangular factor, such that
 * `Q_in = Q R`. A column is dropped if its norm after orthogonalization is smaller than `eps` times
 * its initial norm, i.e., if it is (numerically) linearly dependent on the previous columns, or
 * smaller than `eps_max` times the largest initial norm of all columns, i.e., if it is negligible
 * compared to the other columns, e.g., round-off noise. The latter corresponds to the filter QR1
 * in Haelterman et al. (2016), doi:10.1016/j.compstruc.2016.04.001, with the largest column norm
 * instead of the norm of `R`, and is disabled for `eps_max = 0`. A dropped column is set to zero
 * and the respective column of `R` to the unit vector, which keeps `R` invertible. Returns which
 * columns are dropped.
 */
template<typename VectorType, typename Number>
std::vector<bool>
compute_QR_decomposition(std::vector<VectorType> & Q,
                         Matrix<Number> &          R,
                         Number const              eps     = 1.e-2,
                         Number const              eps_max = 0.0)
{
  std::vector<Number> norms_initial(Q.size());
  for(unsigned int i = 0; i < Q.size(); ++i)
    norms_initial[i] = Number(Q[i].l2_norm());

  Number const max_norm =
    Q.empty() ? Number(0.0) : *std::max_element(norms_initial.begin(), norms_initial.end());

  std::vector<bool>         dropped(Q.size(), false);
  std::vector<unsigned int> kept;

  for(unsigned int i = 0; i < Q.size(); ++i)
  {
    // Orthogonalize against the columns kept. Each update of the vector also computes the inner
    // product needed next, i.e., the memory is only traversed once per column. The last update
    // computes the norm.
    Number r_ii = norms_initial[i];
    if(not(kept.empty()))
    {
      Number r_ji = Q[kept[0]] * Q[i];
      for(unsigned int k = 0; k < kept.size(); ++k)
      {
        bool const         is_last = k + 1 == kept.size();
        VectorType const & next    = is_last ? Q[i] : Q[kept[k + 1]];

        R.set(r_ji, kept[k], i);
        r_ji = Q[i].add_and_dot(-r_ji, Q[kept[k]], next);
      }
      r_ii = std::sqrt(r_ji);
    }

    // normalize or drop if linear dependent or negligible, `<=` also drops zero columns
    if(r_ii <= eps * norms_initial[i] or r_ii <= eps_max * max_norm)
    {
      Q[i] = 0.0;
      for(unsigned int j = 0; j < i; ++j)
        R.set(0.0, j, i);
      R.set(1.0, i, i);
      dropped[i] = true;
    }
    else
    {
      R.set(r_ii, i, i);
      Q[i] *= 1. / r_ii;
      kept.push_back(i);
    }
  }

  return dropped;
}

/*
 * Solves `matrix * dst = rhs` by backward substitution, with the number of unknowns given by the
 * size of `dst`. Only the upper triangle of `matrix` is accessed, it has to have nonzero diagonal
 * entries.
 */
template<typename Number>
void
backward_substitution(Matrix<Number> const &      matrix,
                      std::vector<Number> &       dst,
                      std::vector<Number> const & rhs)
{
  int const n = dst.size();

  for(int i = n - 1; i >= 0; --i)
  {
    Number value = rhs[i];
    for(int j = i + 1; j < n; ++j)
    {
      value -= matrix.get(i, j) * dst[j];
    }

    dst[i] = value / matrix.get(i, i);
  }
}

/*
 * Same as `backward_substitution()`, but the entries of `dst` and `rhs` are vectors, i.e., solves
 * `sum_j matrix(i,j) dst[j] = rhs[i]` for all `i`. Given the QR decomposition `R = Q U`, this
 * computes the columns of `Z = Q U^{-T}` from `rhs = Q`.
 */
template<typename Number, typename VectorType>
void
backward_substitution_multiple_rhs(Matrix<Number> const &          matrix,
                                   std::vector<VectorType> &       dst,
                                   std::vector<VectorType> const & rhs)
{
  int const n = dst.size();

  for(int i = n - 1; i >= 0; --i)
  {
    VectorType value = rhs[i];
    for(int j = i + 1; j < n; ++j)
    {
      value.add(-matrix.get(i, j), dst[j]);
    }

    dst[i].equ(1.0 / matrix.get(i, i), value);
  }
}

/*
 * Applies the inverse Jacobian approximation of previous time steps in the IQN-IMVLS method to the
 * `residual`. Starting with `a = residual`, each stored time step `k`, from the newest to the
 * oldest, contributes `b += D_k Z_k^T a` and updates `a -= R_k Z_k^T a`, where `D_k` and `R_k`
 * contain the differences of iterates and residuals, and `Z_k = Q_k U_k^{-T}` stems from the QR
 * decomposition `R_k = Q_k U_k`.
 */
template<typename VectorType>
void
inv_jacobian_times_residual(VectorType &                                                  b,
                            std::vector<std::shared_ptr<std::vector<VectorType>>> const & D_history,
                            std::vector<std::shared_ptr<std::vector<VectorType>>> const & R_history,
                            std::vector<std::shared_ptr<std::vector<VectorType>>> const & Z_history,
                            VectorType const &                                            residual)
{
  VectorType a = residual;

  // reset
  b = 0.0;

  for(int idx = Z_history.size() - 1; idx >= 0; --idx)
  {
    std::shared_ptr<std::vector<VectorType>> D = D_history[idx];
    std::shared_ptr<std::vector<VectorType>> R = R_history[idx];
    std::shared_ptr<std::vector<VectorType>> Z = Z_history[idx];

    int const                                    k = Z->size();
    std::vector<typename VectorType::value_type> Z_times_a(k, 0.0);
    for(int i = 0; i < k; ++i)
      Z_times_a[i] = (*Z)[i] * a;

    // add to b
    for(int i = 0; i < k; ++i)
      b.add(Z_times_a[i], (*D)[i]);

    // add to a
    for(int i = 0; i < k; ++i)
      a.add(-Z_times_a[i], (*R)[i]);
  }
}

} // namespace LinearAlgebra
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_UTILITIES_LINEAR_ALGEBRA_H_ */
