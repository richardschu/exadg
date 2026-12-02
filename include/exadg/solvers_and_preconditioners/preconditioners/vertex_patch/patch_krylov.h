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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_KRYLOV_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_KRYLOV_H_

// C/C++
#include <cmath>
#include <functional>
#include <vector>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch/patch_space.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>

namespace ExaDG
{
namespace VertexPatch
{
/*
 * Krylov methods for the problems of all patches of a PatchSpace at once.
 * Scalar products, step lengths and convergence checks are evaluated for
 * each patch separately, so each patch problem is solved by its own Krylov
 * method. A patch stops changing once it has converged; the iteration ends
 * when all patches have converged or after max_iter iterations. Initial
 * guess zero.
 */
template<typename Space>
class PatchKrylovBase
{
public:
  typedef typename Space::VectorType VectorType;

  typedef std::function<void(VectorType &, VectorType const &)> Operation;

  virtual ~PatchKrylovBase() = default;

  void
  reinit(Space const & space_in, SolverData const & solver_data_in)
  {
    space       = &space_in;
    solver_data = solver_data_in;
  }

  /*
   * Solves A x = b with right preconditioner P (GMRES) or preconditioner P
   * (CG), returns the maximum number of iterations over all patches.
   */
  virtual unsigned int
  solve(VectorType &       x,
        VectorType const & b,
        Operation const &  apply_A,
        Operation const &  apply_P) const = 0;

protected:
  unsigned int
  max_over_processes(unsigned int const value) const
  {
    return dealii::Utilities::MPI::max(value, space->get_reduction().get_mpi_communicator());
  }

  Space const * space = nullptr;

  SolverData solver_data;
};

template<typename Space>
class PatchCG : public PatchKrylovBase<Space>
{
public:
  typedef typename Space::VectorType                 VectorType;
  typedef typename PatchKrylovBase<Space>::Operation Operation;

  unsigned int
  solve(VectorType &       x,
        VectorType const & b,
        Operation const &  apply_A,
        Operation const &  apply_P) const final
  {
    Space const & space = *this->space;

    if(r.size() != b.size())
    {
      space.initialize_dof_vector(r);
      space.initialize_dof_vector(z);
      space.initialize_dof_vector(p);
      space.initialize_dof_vector(q);
    }

    unsigned int const        n = space.n_patches();
    std::vector<double> const one(n, 1.0);
    std::vector<double>       alpha(n), minus_alpha(n), beta(n), rz(n), tolerance(n);
    std::vector<bool>         active(n);
    std::vector<unsigned int> iterations(n, 0);
    std::vector<double>       values;

    x = 0.0;
    r = b;
    apply_P(z, r);
    p = z;

    space.dots({&r, &r}, {&z, &r}, values);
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
      if(space.get_reduction().all(not any_active))
        break;

      apply_A(q, p);

      space.dots({&p}, {&q}, values);
      for(unsigned int k = 0; k < n; ++k)
      {
        alpha[k]       = (active[k] and values[k] != 0.0) ? rz[k] / values[k] : 0.0;
        minus_alpha[k] = -alpha[k];
      }

      space.sadd(x, one, alpha, p);
      space.sadd(r, one, minus_alpha, q);

      apply_P(z, r);

      space.dots({&r, &r}, {&z, &r}, values);
      any_active = false;
      for(unsigned int k = 0; k < n; ++k)
      {
        if(active[k])
        {
          iterations[k] = it + 1;
          if(std::sqrt(values[2 * k + 1]) <= tolerance[k])
            active[k] = false;
        }
        beta[k]    = (active[k] and rz[k] != 0.0) ? values[2 * k] / rz[k] : 0.0;
        rz[k]      = values[2 * k];
        any_active = any_active or active[k];
      }

      space.sadd(p, beta, one, z);
    }

    unsigned int max_iterations = 0;
    for(auto const i : iterations)
      max_iterations = std::max(max_iterations, i);

    return this->max_over_processes(max_iterations);
  }

private:
  mutable VectorType r, z, p, q;
};

template<typename Space>
class PatchGMRES : public PatchKrylovBase<Space>
{
public:
  typedef typename Space::VectorType                 VectorType;
  typedef typename PatchKrylovBase<Space>::Operation Operation;

  unsigned int
  solve(VectorType &       x,
        VectorType const & b,
        Operation const &  apply_A,
        Operation const &  apply_P) const final
  {
    Space const &      space = *this->space;
    unsigned int const m     = this->solver_data.max_iter;
    unsigned int const n     = space.n_patches();

    if(basis.size() != m + 1 or basis[0].size() != b.size())
    {
      basis.resize(m + 1);
      for(auto & v : basis)
        space.initialize_dof_vector(v);
      space.initialize_dof_vector(w);
      space.initialize_dof_vector(z);
    }

    // Hessenberg matrices (m+1 x m, column-major), Givens rotations and
    // right-hand sides of the least-squares problems, per patch
    std::vector<double> H(n * (m + 1) * m, 0.0), cs(n * m, 0.0), sn(n * m, 0.0),
      g(n * (m + 1), 0.0), tolerance(n);
    std::vector<unsigned int> k_used(n, 0);
    std::vector<bool>         active(n);
    std::vector<double>       values, scaling(n), zero(n, 0.0);

    auto const h = [&](unsigned int const k,
                       unsigned int const i,
                       unsigned int const j) -> double & { return H[(k * m + j) * (m + 1) + i]; };

    space.dots({&b}, {&b}, values);
    bool any_active = false;
    for(unsigned int k = 0; k < n; ++k)
    {
      double const norm_b = std::sqrt(values[k]);
      tolerance[k]        = std::max(this->solver_data.abs_tol, this->solver_data.rel_tol * norm_b);
      active[k]           = norm_b > this->solver_data.abs_tol;
      g[k * (m + 1)]      = norm_b;
      scaling[k]          = active[k] ? 1.0 / norm_b : 0.0;
      any_active          = any_active or active[k];
    }
    space.sadd(basis[0], zero, scaling, b);

    std::vector<VectorType const *> previous;
    std::vector<double>             coefficients;

    for(unsigned int j = 0; j < m; ++j)
    {
      if(space.get_reduction().all(not any_active))
        break;

      apply_P(z, basis[j]);
      apply_A(w, z);

      // classical Gram-Schmidt, applied twice
      previous.push_back(&basis[j]);
      std::vector<VectorType const *> const w_copies(j + 1, &w);
      std::vector<double>                   h_column(n * (j + 1), 0.0);
      for(unsigned int pass = 0; pass < 2; ++pass)
      {
        space.dots(previous, w_copies, values);
        coefficients.resize(values.size());
        for(unsigned int i = 0; i < values.size(); ++i)
        {
          coefficients[i] = -values[i];
          h_column[i] += values[i];
        }
        space.add_combination(w, coefficients, previous);
      }

      space.dots({&w}, {&w}, values);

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

        // apply previous rotations to the new column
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

        if(std::abs(g[k * (m + 1) + j + 1]) <= tolerance[k] or h_next == 0.0)
          active[k] = false;
        else
          scaling[k] = 1.0 / h_next;

        any_active = any_active or active[k];
      }

      space.sadd(basis[j + 1], zero, scaling, w);
    }

    // back substitution per patch, then x = P (sum_i y_i v_i)
    unsigned int const  n_basis = previous.size();
    std::vector<double> y(n * n_basis, 0.0);
    for(unsigned int k = 0; k < n; ++k)
    {
      for(int i = int(k_used[k]) - 1; i >= 0; --i)
      {
        double sum = g[k * (m + 1) + i];
        for(unsigned int l = i + 1; l < k_used[k]; ++l)
          sum -= h(k, i, l) * y[k * n_basis + l];
        y[k * n_basis + i] = h(k, i, i) != 0.0 ? sum / h(k, i, i) : 0.0;
      }
    }

    w = 0.0;
    if(n_basis > 0)
      space.add_combination(w, y, previous);
    apply_P(x, w);

    unsigned int max_iterations = 0;
    for(auto const i : k_used)
      max_iterations = std::max(max_iterations, i);

    return this->max_over_processes(max_iterations);
  }

private:
  mutable std::vector<VectorType> basis;
  mutable VectorType              w, z;
};

} // namespace VertexPatch
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PATCH_KRYLOV_H_ */
