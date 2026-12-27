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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SOLVER_CG_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SOLVER_CG_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <functional>
#include <type_traits>

// deal.II
#include <deal.II/base/array_view.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/vector_memory.h>

namespace ExaDG
{
namespace Krylov
{
/**
 * Conjugate gradient solver with the same iterates as dealii::SolverCG, where the vector operations
 * are fused into the loops over the cells of the operator and the preconditioner. For large
 * problems, the solver is limited by the memory bandwidth. An iteration of the standard algorithm
 * reads or writes 19 vectors, this one 13, or 10 for preconditioners that are loops over the cells,
 * since the data is still in the cache when it is used again.
 *
 * The operator and the preconditioner have to provide `vmult(dst, src, before, after)`, see
 * ExaDG::OperatorBase and ExaDG::PreconditionerBase. deal.II also has such a solver, but only for
 * preconditioners that act on each vector entry separately.
 */
template<typename Number>
class SolverCGFused
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number, dealii::MemorySpace::Host> VectorType;

  typedef std::function<void(unsigned int const, unsigned int const)> RangeOperation;

  /**
   * Whether the solver can be used.
   */
  template<typename Operator, typename Vector, typename Preconditioner>
  static constexpr bool
  is_applicable()
  {
    return std::is_same_v<Vector, VectorType> and has_fused_vmult<Operator> and
           (has_fused_vmult<Preconditioner> or
            std::is_same_v<Preconditioner, dealii::PreconditionIdentity>);
  }

  SolverCGFused(dealii::SolverControl & solver_control) : solver_control(solver_control)
  {
  }

  template<typename Operator, typename Preconditioner>
  void
  solve(Operator const &       op,
        VectorType &           x,
        VectorType const &     b,
        Preconditioner const & preconditioner)
  {
    constexpr bool preconditioned =
      not std::is_same_v<Preconditioner, dealii::PreconditionIdentity>;

    typename dealii::VectorMemory<VectorType>::Pointer r_pointer(memory), p_pointer(memory),
      v_pointer(memory);
    VectorType & r = *r_pointer; // residual
    VectorType & p = *p_pointer; // search direction
    VectorType & v = *v_pointer; // preconditioned residual, then operator applied to p
    r.reinit(x, true);
    p.reinit(x, true);
    v.reinit(x, true);

    if(x.all_zero())
      r.equ(1.0, b);
    else
    {
      op.vmult(r, x);
      r.sadd(-1.0, 1.0, b);
    }
    p = 0.0;

    MPI_Comm const     comm   = x.get_mpi_communicator();
    unsigned int const n_dofs = x.locally_owned_size();

    // The updates of the solution and the residual by the previous iteration are fused into the
    // following applications of the operator and the preconditioner, respectively. This applies the
    // preconditioner once more than needed, i.e. it has to be cheap.
    bool const fuse_all_updates = is_loop_over_cells(preconditioner);

    double       residual_norm = r.l2_norm();
    double       r_dot_z       = 0.0;
    double       r_dot_z_old   = 0.0;
    double       alpha         = 0.0;
    unsigned int iteration     = 0;

    dealii::SolverControl::State state = solver_control.check(iteration, residual_norm);

    // v = P^{-1} r, where the residual is updated before if requested
    auto const apply_preconditioner = [&](bool const update_residual) {
      r_dot_z_old = r_dot_z;

      double sums[2] = {0.0, 0.0};
      if constexpr(preconditioned)
        preconditioner.vmult(
          v,
          r,
          [&](unsigned int const begin, unsigned int const end) {
            if(update_residual)
              sums[0] += update_residual_range(r, v, alpha, begin, end);
          },
          [&](unsigned int const begin, unsigned int const end) {
            sums[1] += dot(r, v, begin, end);
          });
      dealii::Utilities::MPI::sum(dealii::ArrayView<double const>(sums, 2),
                                  comm,
                                  dealii::ArrayView<double>(sums, 2));

      if(update_residual)
        residual_norm = std::sqrt(sums[0]);
      r_dot_z = preconditioned ? sums[1] : residual_norm * residual_norm;
    };

    if(state == dealii::SolverControl::iterate)
      apply_preconditioner(false);

    while(state == dealii::SolverControl::iterate)
    {
      ++iteration;

      // x += alpha * p (previous iteration), p = z + beta * p, v = A p
      double const beta      = iteration == 1 ? 0.0 : r_dot_z / r_dot_z_old;
      double const alpha_old = fuse_all_updates ? alpha : 0.0;

      double p_dot_v = 0.0;
      op.vmult(
        v,
        p,
        [&](unsigned int const begin, unsigned int const end) {
          update_direction(x, p, preconditioned ? v : r, v, alpha_old, beta, begin, end);
        },
        [&](unsigned int const begin, unsigned int const end) {
          p_dot_v += dot(p, v, begin, end);
        });
      p_dot_v = dealii::Utilities::MPI::sum(p_dot_v, comm);
      Assert(std::abs(p_dot_v) != 0.0, dealii::ExcDivideByZero());
      alpha = r_dot_z / p_dot_v;

      if(fuse_all_updates)
        apply_preconditioner(true);
      else
      {
        double const sum = update_solution_and_residual(x, r, p, v, alpha, n_dofs);
        residual_norm    = std::sqrt(dealii::Utilities::MPI::sum(sum, comm));
      }

      state = solver_control.check(iteration, residual_norm);

      if(not(fuse_all_updates) and state == dealii::SolverControl::iterate)
        apply_preconditioner(false);
    }

    // the last update of the solution
    if(fuse_all_updates)
      x.add(alpha, p);

    AssertThrow(state == dealii::SolverControl::success,
                dealii::SolverControl::NoConvergence(iteration, residual_norm));
  }

private:
  template<typename T>
  static constexpr bool has_fused_vmult = requires(T const &              object,
                                                   VectorType &           dst,
                                                   VectorType const &     src,
                                                   RangeOperation const & operation)
  {
    object.vmult(dst, src, operation, operation);
  };

  /**
   * Whether the preconditioner is a loop over the cells into which operations are fused.
   */
  template<typename Preconditioner>
  static bool
  is_loop_over_cells(Preconditioner const & preconditioner)
  {
    if constexpr(requires { preconditioner.supports_fused_operations(); })
      return preconditioner.supports_fused_operations();
    else
      return false;
  }

  typedef dealii::VectorizedArray<Number> scalar;

  /**
   * Returns the sum of `function(i, a scalar)` for the entries i in the range, where `function` is
   * called for the entries [i, i + size) at once if possible.
   */
  template<typename Function>
  static double
  sum_over_range(unsigned int const begin, unsigned int const end, Function const & function)
  {
    unsigned int constexpr size = scalar::size();

    double       sum = 0.0;
    unsigned int i   = begin;
    while(i + size <= end)
    {
      // short sums in case of single precision
      unsigned int const end_block = std::min(end, i + 256 * size);

      scalar sum_block = Number(0.0);
      for(; i + size <= end_block; i += size)
        sum_block += function(i, scalar());
      sum += sum_block.sum();
    }
    for(; i < end; ++i)
      sum += function(i, dealii::VectorizedArray<Number, 1>())[0];

    return sum;
  }

  static double
  dot(VectorType const & a, VectorType const & b, unsigned int const begin, unsigned int const end)
  {
    Number const * const a_ptr = a.begin();
    Number const * const b_ptr = b.begin();

    return sum_over_range(begin, end, [&](unsigned int const i, auto a_i) {
      auto b_i = a_i;
      a_i.load(a_ptr + i);
      b_i.load(b_ptr + i);
      return a_i * b_i;
    });
  }

  /**
   * x += alpha * p, p = z + beta * p, and v = 0 since the operator adds into v. z and v may be the
   * same vector.
   */
  static void
  update_direction(VectorType &       x,
                   VectorType &       p,
                   VectorType const & z,
                   VectorType &       v,
                   Number const       alpha,
                   Number const       beta,
                   unsigned int const begin,
                   unsigned int const end)
  {
    Number * const       x_ptr = x.begin();
    Number * const       p_ptr = p.begin();
    Number const * const z_ptr = z.begin();

    if(alpha != Number(0.0))
    {
      DEAL_II_OPENMP_SIMD_PRAGMA
      for(unsigned int i = begin; i < end; ++i)
      {
        x_ptr[i] += alpha * p_ptr[i];
        p_ptr[i] = z_ptr[i] + beta * p_ptr[i];
      }
    }
    else
    {
      DEAL_II_OPENMP_SIMD_PRAGMA
      for(unsigned int i = begin; i < end; ++i)
        p_ptr[i] = z_ptr[i] + beta * p_ptr[i];
    }

    std::fill(v.begin() + begin, v.begin() + end, Number(0.0));
  }

  /**
   * r -= alpha * v. Returns the square of the norm of r in the range.
   */
  static double
  update_residual_range(VectorType &       r,
                        VectorType const & v,
                        Number const       alpha,
                        unsigned int const begin,
                        unsigned int const end)
  {
    Number * const       r_ptr = r.begin();
    Number const * const v_ptr = v.begin();

    return sum_over_range(begin, end, [&](unsigned int const i, auto r_i) {
      auto v_i = r_i;
      r_i.load(r_ptr + i);
      v_i.load(v_ptr + i);
      r_i -= alpha * v_i;
      r_i.store(r_ptr + i);
      return r_i * r_i;
    });
  }

  /**
   * x += alpha * p, r -= alpha * v. Returns the square of the norm of r (on this process).
   */
  static double
  update_solution_and_residual(VectorType &       x,
                               VectorType &       r,
                               VectorType const & p,
                               VectorType const & v,
                               Number const       alpha,
                               unsigned int const n_dofs)
  {
    Number * const       x_ptr = x.begin();
    Number * const       r_ptr = r.begin();
    Number const * const p_ptr = p.begin();
    Number const * const v_ptr = v.begin();

    return sum_over_range(0, n_dofs, [&](unsigned int const i, auto x_i) {
      auto r_i = x_i, p_i = x_i, v_i = x_i;
      x_i.load(x_ptr + i);
      r_i.load(r_ptr + i);
      p_i.load(p_ptr + i);
      v_i.load(v_ptr + i);
      x_i += alpha * p_i;
      r_i -= alpha * v_i;
      x_i.store(x_ptr + i);
      r_i.store(r_ptr + i);
      return r_i * r_i;
    });
  }

  dealii::SolverControl & solver_control;

  dealii::GrowingVectorMemory<VectorType> memory;
};

} // namespace Krylov
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SOLVER_CG_H_ */
