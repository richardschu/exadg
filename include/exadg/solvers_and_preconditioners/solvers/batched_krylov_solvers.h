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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_BATCHED_KRYLOV_SOLVERS_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_BATCHED_KRYLOV_SOLVERS_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <functional>
#include <type_traits>
#include <vector>

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/vectorization.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>

namespace ExaDG
{
namespace BatchedKrylov
{
/*
 * Krylov methods for a batch of independent linear systems A_k x_k = b_k,
 * k = 0, ..., n_problems - 1, that are solved at once: the vectors hold all
 * problems, and scalar products, step lengths and convergence checks are
 * evaluated for each problem separately, so each problem is solved by its
 * own Krylov method. A problem stops changing once it has converged; the
 * iteration ends when all problems have converged or after max_iter
 * iterations. The tolerances are relative to the initial residual of each
 * problem.
 *
 * The batch describes how the problems are stored. It provides
 *
 *   typedef ... VectorType;
 *
 *   // whether a scalar product costs no communication, see SolverGMRES
 *   static constexpr bool reductions_are_cheap;
 *
 *   unsigned int n_problems() const;
 *
 *   void initialize_vector(VectorType & v) const;
 *
 *   void set_zero(VectorType & v) const;
 *
 *   // result[k * m + i] = (x_i, y_i) on problem k, i < m
 *   void dots(VectorType const * const * x, VectorType const * const * y,
 *             unsigned int m, std::vector<double> & result) const;
 *
 *   // y = a_k y + b_k x on problem k
 *   void sadd(VectorType & y, double const * a, double const * b,
 *             VectorType const & x) const;
 *
 *   // y += sum_i c[k * m + i] x_i on problem k, i < m
 *   void add_combination(VectorType & y, double const * c,
 *                        VectorType const * const * x, unsigned int m) const;
 *
 *   // whether `flag` is true on all processes, maximum over all processes
 *   bool all(bool flag) const;
 *   unsigned int max(unsigned int value) const;
 *
 * The operator A and the preconditioner P are callables
 * (VectorType & dst, VectorType const & src) acting on all problems.
 */
template<typename Batch>
class SolverBase
{
public:
  typedef typename Batch::VectorType VectorType;

  typedef std::function<void(VectorType &, VectorType const &)> Operation;

  virtual ~SolverBase() = default;

  void
  reinit(Batch const & batch_in, SolverData const & solver_data_in)
  {
    batch       = &batch_in;
    solver_data = solver_data_in;
  }

  /*
   * Solves A x = b with preconditioner P (CG) or right preconditioner P
   * (GMRES), starting from the given x, or from zero if
   * `zero_initial_guess` is true (x is set to zero, A is not applied to
   * it). Returns the maximum number of iterations over all problems.
   */
  virtual unsigned int
  solve(VectorType &       x,
        VectorType const & b,
        Operation const &  apply_A,
        Operation const &  apply_P,
        bool const         zero_initial_guess) const = 0;

  /*
   * Returns the number of problems of the batch that did not reach the
   * tolerance in the last call of solve(), i.e., that stopped at max_iter.
   */
  unsigned int
  n_unconverged() const
  {
    return n_unconverged_problems;
  }

protected:
  /*
   * r = b - A x, or x = 0 and r = b if `zero_initial_guess` is true.
   */
  template<typename OperationA>
  void
  compute_residual(VectorType &       r,
                   VectorType &       x,
                   VectorType const & b,
                   OperationA const & apply_A,
                   bool const         zero_initial_guess) const
  {
    if(zero_initial_guess)
    {
      batch->set_zero(x);
      r = b;
    }
    else
    {
      apply_A(r, x);
      batch->sadd(r, minus_one.data(), one.data(), b);
    }
  }

  static unsigned int
  max_of(std::vector<unsigned int> const & values)
  {
    unsigned int result = 0;
    for(unsigned int const v : values)
      result = std::max(result, v);
    return result;
  }

  void
  resize_scalars() const
  {
    unsigned int const n = batch->n_problems();
    if(one.size() != n)
    {
      one.assign(n, 1.0);
      minus_one.assign(n, -1.0);
    }
  }

  Batch const * batch = nullptr;

  SolverData solver_data;

  mutable std::vector<double> one, minus_one;

  mutable unsigned int n_unconverged_problems = 0;
};

/*
 * Preconditioned conjugate gradient method.
 */
template<typename Batch>
class SolverCG : public SolverBase<Batch>
{
public:
  typedef typename Batch::VectorType            VectorType;
  typedef typename SolverBase<Batch>::Operation Operation;

  unsigned int
  solve(VectorType &       x,
        VectorType const & b,
        Operation const &  apply_A,
        Operation const &  apply_P,
        bool const         zero_initial_guess) const final
  {
    return solve_impl(x, b, apply_A, apply_P, zero_initial_guess);
  }

  /*
   * The same as solve() for any callables A and P.
   */
  template<typename OperationA, typename OperationP>
  unsigned int
  solve_impl(VectorType &       x,
             VectorType const & b,
             OperationA const & apply_A,
             OperationP const & apply_P,
             bool const         zero_initial_guess) const
  {
    Batch const &      batch = *this->batch;
    unsigned int const n     = batch.n_problems();

    if(r.size() != b.size())
    {
      batch.initialize_vector(r);
      batch.initialize_vector(z);
      batch.initialize_vector(p);
      batch.initialize_vector(q);
    }

    this->resize_scalars();
    alpha.resize(n);
    minus_alpha.resize(n);
    beta.resize(n);
    rz.resize(n);
    tolerance.resize(n);
    active.resize(n);
    iterations.assign(n, 0);

    VectorType const * const rr[2] = {&r, &r};
    VectorType const * const zr[2] = {&z, &r};
    VectorType const * const pp[1] = {&p};
    VectorType const * const qq[1] = {&q};

    this->compute_residual(r, x, b, apply_A, zero_initial_guess);
    apply_P(z, r);
    p = z;

    batch.dots(rr, zr, 2, values);
    bool any_active = false;
    for(unsigned int k = 0; k < n; ++k)
    {
      rz[k]               = values[2 * k];
      double const norm_r = std::sqrt(values[2 * k + 1]);
      tolerance[k]        = std::max(this->solver_data.abs_tol, this->solver_data.rel_tol * norm_r);
      active[k]           = norm_r > this->solver_data.abs_tol;
      any_active          = any_active or active[k];
    }

    for(unsigned int it = 0; it < this->solver_data.max_iter; ++it)
    {
      if(batch.all(not any_active))
        break;

      apply_A(q, p);

      batch.dots(pp, qq, 1, values);
      for(unsigned int k = 0; k < n; ++k)
      {
        alpha[k]       = (active[k] and values[k] != 0.0) ? rz[k] / values[k] : 0.0;
        minus_alpha[k] = -alpha[k];
      }

      batch.sadd(x, this->one.data(), alpha.data(), p);
      batch.sadd(r, this->one.data(), minus_alpha.data(), q);

      // convergence check with the squared residual norms of entry
      // `offset` + k * `stride` of `values`
      auto const check_convergence = [&](unsigned int const offset, unsigned int const stride) {
        any_active = false;
        for(unsigned int k = 0; k < n; ++k)
        {
          if(active[k])
          {
            iterations[k] = it + 1;
            if(std::sqrt(values[offset + k * stride]) <= tolerance[k])
              active[k] = false;
          }
          any_active = any_active or active[k];
        }
      };

      // rz_new[k] = (r, z) on problem k
      if constexpr(Batch::reductions_are_cheap)
      {
        // check before applying the preconditioner
        batch.dots(rr, rr + 1, 1, values);
        check_convergence(0, 1);
        if(not any_active)
          break;

        apply_P(z, r);
        batch.dots(rr, zr, 1, rz_new);
      }
      else
      {
        // one reduction for both scalar products
        apply_P(z, r);
        batch.dots(rr, zr, 2, values);
        check_convergence(1, 2);
        rz_new.resize(n);
        for(unsigned int k = 0; k < n; ++k)
          rz_new[k] = values[2 * k];
      }

      for(unsigned int k = 0; k < n; ++k)
      {
        beta[k] = (active[k] and rz[k] != 0.0) ? rz_new[k] / rz[k] : 0.0;
        rz[k]   = rz_new[k];
      }

      batch.sadd(p, beta.data(), this->one.data(), z);
    }

    this->n_unconverged_problems = std::count(active.begin(), active.end(), true);

    return batch.max(this->max_of(iterations));
  }

private:
  mutable VectorType r, z, p, q;

  mutable std::vector<double>       alpha, minus_alpha, beta, rz, rz_new, tolerance, values;
  mutable std::vector<bool>         active;
  mutable std::vector<unsigned int> iterations;
};

/*
 * GMRES with right preconditioning, restarted after max_krylov_size
 * iterations. The new basis vector is orthogonalized by modified
 * Gram-Schmidt if scalar products are cheap, and otherwise by classical
 * Gram-Schmidt applied twice, which needs two reductions per iteration
 * instead of one per basis vector.
 */
template<typename Batch>
class SolverGMRES : public SolverBase<Batch>
{
public:
  typedef typename Batch::VectorType            VectorType;
  typedef typename SolverBase<Batch>::Operation Operation;

  unsigned int
  solve(VectorType &       x,
        VectorType const & b,
        Operation const &  apply_A,
        Operation const &  apply_P,
        bool const         zero_initial_guess) const final
  {
    return solve_impl(x, b, apply_A, apply_P, zero_initial_guess);
  }

  /*
   * The same as solve() for any callables A and P.
   */
  template<typename OperationA, typename OperationP>
  unsigned int
  solve_impl(VectorType &       x,
             VectorType const & b,
             OperationA const & apply_A,
             OperationP const & apply_P,
             bool const         zero_initial_guess) const
  {
    Batch const &      batch    = *this->batch;
    unsigned int const n        = batch.n_problems();
    unsigned int const max_iter = this->solver_data.max_iter;
    unsigned int const m = std::max(1u, std::min(this->solver_data.max_krylov_size, max_iter));

    if(basis.size() != m + 1 or basis[0].size() != b.size())
    {
      basis.resize(m + 1);
      for(auto & v : basis)
        batch.initialize_vector(v);
      batch.initialize_vector(w);
      batch.initialize_vector(z);
      basis_pointers.resize(m + 1);
      for(unsigned int i = 0; i <= m; ++i)
        basis_pointers[i] = &basis[i];
      w_pointers.assign(m + 1, &w);
    }

    this->resize_scalars();
    H.resize(n * (m + 1) * m);
    cs.resize(n * m);
    sn.resize(n * m);
    g.resize(n * (m + 1));
    y.resize(n * m);
    h_column.resize(n * (m + 1));
    coefficients.resize(n * (m + 1));
    tolerance.resize(n);
    scaling.resize(n);
    zero.assign(n, 0.0);
    converged.resize(n);
    active.resize(n);
    k_used.resize(n);
    iterations.assign(n, 0);

    auto const h = [&](unsigned int const k,
                       unsigned int const i,
                       unsigned int const j) -> double & { return H[(k * m + j) * (m + 1) + i]; };

    // initial residual in basis[0]
    this->compute_residual(basis[0], x, b, apply_A, zero_initial_guess);
    batch.dots(&basis_pointers[0], &basis_pointers[0], 1, values);
    for(unsigned int k = 0; k < n; ++k)
    {
      double const norm_r = std::sqrt(values[k]);
      tolerance[k]        = std::max(this->solver_data.abs_tol, this->solver_data.rel_tol * norm_r);
      converged[k]        = not(norm_r > this->solver_data.abs_tol);
    }

    unsigned int n_iterations = 0;
    while(true)
    {
      // start of a cycle: basis[0] holds the residual, values its squared
      // norms
      bool any_active = false;
      for(unsigned int k = 0; k < n; ++k)
      {
        double const norm_r = std::sqrt(values[k]);
        if(not converged[k] and norm_r <= tolerance[k])
          converged[k] = true;
        active[k]      = not converged[k];
        k_used[k]      = 0;
        g[k * (m + 1)] = active[k] ? norm_r : 0.0;
        scaling[k]     = active[k] ? 1.0 / norm_r : 0.0;
        any_active     = any_active or active[k];
      }

      if(batch.all(not any_active) or n_iterations >= max_iter)
        break;

      batch.sadd(basis[0], zero.data(), scaling.data(), basis[0]);

      unsigned int j = 0;
      for(; j < m and n_iterations < max_iter; ++j, ++n_iterations)
      {
        if(batch.all(not any_active))
          break;

        apply_P(z, basis[j]);
        apply_A(w, z);

        orthogonalize(j, n);

        batch.dots(&w_pointers[0], &w_pointers[0], 1, values);

        any_active = false;
        for(unsigned int k = 0; k < n; ++k)
        {
          double const h_next = std::sqrt(values[k]);
          scaling[k]          = 0.0;

          if(not active[k])
            continue;

          for(unsigned int i = 0; i <= j; ++i)
            h(k, i, j) = h_column[k * (j + 1) + i];
          h(k, j + 1, j) = h_next;

          // apply the previous rotations to the new column
          for(unsigned int i = 0; i < j; ++i)
          {
            double const temp = cs[k * m + i] * h(k, i, j) + sn[k * m + i] * h(k, i + 1, j);
            h(k, i + 1, j)    = -sn[k * m + i] * h(k, i, j) + cs[k * m + i] * h(k, i + 1, j);
            h(k, i, j)        = temp;
          }

          // new rotation eliminating h(j+1, j)
          double const denominator = std::sqrt(h(k, j, j) * h(k, j, j) + h_next * h_next);
          cs[k * m + j]            = denominator > 0.0 ? h(k, j, j) / denominator : 1.0;
          sn[k * m + j]            = denominator > 0.0 ? h_next / denominator : 0.0;
          h(k, j, j)               = denominator;
          h(k, j + 1, j)           = 0.0;

          g[k * (m + 1) + j + 1] = -sn[k * m + j] * g[k * (m + 1) + j];
          g[k * (m + 1) + j]     = cs[k * m + j] * g[k * (m + 1) + j];

          k_used[k] = j + 1;
          ++iterations[k];

          if(std::abs(g[k * (m + 1) + j + 1]) <= tolerance[k] or h_next == 0.0)
          {
            active[k]    = false;
            converged[k] = true;
          }
          else
          {
            scaling[k] = 1.0 / h_next;
          }

          any_active = any_active or active[k];
        }

        batch.sadd(basis[j + 1], zero.data(), scaling.data(), w);
      }

      // back substitution per problem, then x += P (sum_i y_i v_i)
      unsigned int const n_basis = j;
      for(unsigned int k = 0; k < n; ++k)
      {
        for(unsigned int i = 0; i < n_basis; ++i)
          y[k * n_basis + i] = 0.0;
        for(int i = int(k_used[k]) - 1; i >= 0; --i)
        {
          double sum = g[k * (m + 1) + i];
          for(unsigned int l = i + 1; l < k_used[k]; ++l)
            sum -= h(k, i, l) * y[k * n_basis + l];
          y[k * n_basis + i] = h(k, i, i) != 0.0 ? sum / h(k, i, i) : 0.0;
        }
      }

      if(n_basis > 0)
      {
        batch.set_zero(w);
        batch.add_combination(w, y.data(), &basis_pointers[0], n_basis);
        apply_P(z, w);
        batch.sadd(x, this->one.data(), this->one.data(), z);
      }

      // restart with the residual of the problems that have not converged
      bool not_converged = false;
      for(unsigned int k = 0; k < n; ++k)
        not_converged = not_converged or not converged[k];
      if(batch.all(not not_converged) or n_iterations >= max_iter)
        break;

      this->compute_residual(basis[0], x, b, apply_A, false);
      batch.dots(&basis_pointers[0], &basis_pointers[0], 1, values);
    }

    this->n_unconverged_problems = std::count(converged.begin(), converged.end(), false);

    return batch.max(this->max_of(iterations));
  }

private:
  /*
   * Orthogonalizes w against basis[0], ..., basis[j], h_column[k * (j+1) + i]
   * = coefficient of basis[i] on problem k.
   */
  void
  orthogonalize(unsigned int const j, unsigned int const n) const
  {
    Batch const & batch = *this->batch;

    std::fill(h_column.begin(), h_column.begin() + n * (j + 1), 0.0);

    if constexpr(Batch::reductions_are_cheap)
    {
      // modified Gram-Schmidt
      for(unsigned int i = 0; i <= j; ++i)
      {
        batch.dots(&basis_pointers[i], &w_pointers[0], 1, values);
        for(unsigned int k = 0; k < n; ++k)
        {
          h_column[k * (j + 1) + i] = values[k];
          coefficients[k]           = -values[k];
        }
        batch.add_combination(w, coefficients.data(), &basis_pointers[i], 1);
      }
    }
    else
    {
      // classical Gram-Schmidt, applied twice
      for(unsigned int pass = 0; pass < 2; ++pass)
      {
        batch.dots(&basis_pointers[0], &w_pointers[0], j + 1, values);
        for(unsigned int i = 0; i < n * (j + 1); ++i)
        {
          coefficients[i] = -values[i];
          h_column[i] += values[i];
        }
        batch.add_combination(w, coefficients.data(), &basis_pointers[0], j + 1);
      }
    }
  }

  mutable std::vector<VectorType>         basis;
  mutable VectorType                      w, z;
  mutable std::vector<VectorType const *> basis_pointers, w_pointers;

  mutable std::vector<double> H, cs, sn, g, y, h_column, coefficients, tolerance, scaling, zero,
    values;
  mutable std::vector<bool>         converged, active;
  mutable std::vector<unsigned int> k_used, iterations;
};

/*
 * Batch of the problems in the SIMD lanes of `value_type` (a
 * dealii::VectorizedArray or a scalar type): the vectors are arrays of
 * `size` entries of `value_type`, lane k of all entries is problem k.
 */
template<typename value_type>
class LaneBatch
{
public:
  typedef dealii::AlignedVector<value_type> VectorType;

  static constexpr bool reductions_are_cheap = true;

  static unsigned int
  n_lanes()
  {
    if constexpr(std::is_arithmetic_v<value_type>)
      return 1;
    else
      return value_type::size();
  }

  explicit LaneBatch(unsigned int const size_in) : size(size_in)
  {
  }

  unsigned int
  n_problems() const
  {
    return n_lanes();
  }

  void
  initialize_vector(VectorType & v) const
  {
    v.resize(size);
  }

  void
  set_zero(VectorType & v) const
  {
    v.fill(value_type());
  }

  void
  dots(VectorType const * const * x,
       VectorType const * const * y,
       unsigned int const         m,
       std::vector<double> &      result) const
  {
    result.resize(n_lanes() * m);
    for(unsigned int i = 0; i < m; ++i)
    {
      value_type         sum   = value_type();
      value_type const * x_ptr = x[i]->begin();
      value_type const * y_ptr = y[i]->begin();
      for(unsigned int e = 0; e < size; ++e)
        sum += x_ptr[e] * y_ptr[e];

      for(unsigned int k = 0; k < n_lanes(); ++k)
        result[k * m + i] = get_lane(sum, k);
    }
  }

  void
  sadd(VectorType & y, double const * a, double const * b, VectorType const & x) const
  {
    value_type const a_lanes = to_lanes(a, 1);
    value_type const b_lanes = to_lanes(b, 1);

    value_type *       y_ptr = y.begin();
    value_type const * x_ptr = x.begin();
    for(unsigned int e = 0; e < size; ++e)
      y_ptr[e] = a_lanes * y_ptr[e] + b_lanes * x_ptr[e];
  }

  void
  add_combination(VectorType &               y,
                  double const *             c,
                  VectorType const * const * x,
                  unsigned int const         m) const
  {
    value_type * y_ptr = y.begin();
    for(unsigned int i = 0; i < m; ++i)
    {
      value_type const   c_lanes = to_lanes(c + i, m);
      value_type const * x_ptr   = x[i]->begin();
      for(unsigned int e = 0; e < size; ++e)
        y_ptr[e] += c_lanes * x_ptr[e];
    }
  }

  bool
  all(bool const flag) const
  {
    return flag;
  }

  unsigned int
  max(unsigned int const value) const
  {
    return value;
  }

private:
  static double
  get_lane(value_type const & a, unsigned int const k)
  {
    if constexpr(std::is_arithmetic_v<value_type>)
    {
      (void)k;
      return a;
    }
    else
      return a[k];
  }

  // lane k = values[k * stride]
  static value_type
  to_lanes(double const * values, unsigned int const stride)
  {
    if constexpr(std::is_arithmetic_v<value_type>)
    {
      (void)stride;
      return values[0];
    }
    else
    {
      value_type result;
      for(unsigned int k = 0; k < n_lanes(); ++k)
        result[k] = values[k * stride];
      return result;
    }
  }

  unsigned int const size;
};

} // namespace BatchedKrylov
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_BATCHED_KRYLOV_SOLVERS_H_ */
