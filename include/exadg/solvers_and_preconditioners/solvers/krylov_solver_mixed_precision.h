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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_KRYLOV_SOLVER_MIXED_PRECISION_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_KRYLOV_SOLVER_MIXED_PRECISION_H_

// C/C++
#include <functional>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/solvers/iterative_refinement.h>
#include <exadg/solvers_and_preconditioners/solvers/iterative_solvers_dealii_wrapper.h>

namespace ExaDG
{
namespace Krylov
{
/**
 * Applies a preconditioner in double precision to vectors in single precision.
 */
class PreconditionerSinglePrecisionAdapter : public PreconditionerBase<float>
{
public:
  typedef typename PreconditionerBase<float>::VectorType  VectorType;
  typedef typename PreconditionerBase<double>::VectorType VectorTypeDouble;

  PreconditionerSinglePrecisionAdapter(PreconditionerBase<double> const & preconditioner)
    : preconditioner(preconditioner)
  {
  }

  void
  reinit(VectorTypeDouble const & vector)
  {
    src_double.reinit(vector, true /* omit_zeroing_entries */);
    dst_double.reinit(vector, false /* omit_zeroing_entries */);
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    src_double.copy_locally_owned_data_from(src);
    preconditioner.vmult(dst_double, src_double);
    dst.copy_locally_owned_data_from(dst_double);
  }

  void
  update() final
  {
    // `preconditioner` is updated by its owner
  }

private:
  PreconditionerBase<double> const & preconditioner;

  mutable VectorTypeDouble src_double, dst_double;
};

/**
 * Krylov solver with mixed precision on the CPU, see solve_iterative_refinement().
 *
 * `operator_single` has to be equivalent to `underlying_operator`. The function
 * `update_operator_single` is called before each solve, e.g., to copy the coefficients of the
 * operator. The locally owned degrees of freedom need to have the same numbering, whereas the ghost
 * entries may be different. If `preconditioner_single` is a nullptr, the vectors are converted and
 * `preconditioner` is used.
 */
template<typename Operator, typename OperatorSingle>
class KrylovSolverMixedPrecision
  : public KrylovSolver<Operator,
                        PreconditionerBase<double>,
                        dealii::LinearAlgebra::distributed::Vector<double>>
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<double>             VectorType;
  typedef dealii::LinearAlgebra::distributed::Vector<float>              VectorTypeSingle;
  typedef KrylovSolver<Operator, PreconditionerBase<double>, VectorType> Base;

  KrylovSolverMixedPrecision(Operator const &                  underlying_operator,
                             OperatorSingle const &            operator_single,
                             PreconditionerBase<double> *      preconditioner,
                             PreconditionerBase<float> const * preconditioner_single,
                             SolverData const &                solver_data,
                             bool const                        use_preconditioner,
                             std::function<void()> const &     update_operator_single = {})
    : Base(underlying_operator, preconditioner, solver_data, use_preconditioner),
      operator_single(operator_single),
      preconditioner_single(preconditioner_single),
      update_operator_single(update_operator_single)
  {
    operator_single.initialize_dof_vector(residual_single);
    operator_single.initialize_dof_vector(correction_single);

    if(use_preconditioner and preconditioner_single == nullptr)
      adapter = std::make_shared<PreconditionerSinglePrecisionAdapter>(*preconditioner);
  }

private:
  void
  do_solve(PrintingReductionControl & solver_control,
           VectorType &               dst,
           VectorType const &         rhs) const final
  {
    if(update_operator_single)
      update_operator_single();

    // `dst` and `rhs` may be the same vector, see the base class
    bool const start_from_zero = dealii::PointerComparison::equal(&dst, &rhs);
    VectorType tmp_dst;
    if(start_from_zero)
      tmp_dst.reinit(dst, false /* omit_zeroing_entries */);
    VectorType & solution = start_from_zero ? tmp_dst : dst;

    if(residual.size() == 0)
    {
      residual.reinit(solution, true /* omit_zeroing_entries */);
      if(adapter != nullptr)
        adapter->reinit(solution);
    }

    if(this->use_preconditioner)
      solve(solver_control,
            solution,
            rhs,
            *this->preconditioner,
            adapter != nullptr ? static_cast<PreconditionerBase<float> const &>(*adapter) :
                                 *preconditioner_single);
    else
      solve(solver_control,
            solution,
            rhs,
            dealii::PreconditionIdentity(),
            dealii::PreconditionIdentity());

    if(start_from_zero)
      dst.copy_locally_owned_data_from(tmp_dst);
  }

  template<typename Preconditioner, typename PreconditionerSingle>
  void
  solve(PrintingReductionControl &   solver_control,
        VectorType &                 solution,
        VectorType const &           rhs,
        Preconditioner const &       preconditioner,
        PreconditionerSingle const & preconditioner_single) const
  {
    solve_iterative_refinement(
      solver_control,
      [&]() { return calculate_residual(solution, rhs); },
      [&](PrintingReductionControl & control_single, double const norm) {
        float * const        dst = residual_single.begin();
        double const * const src = residual.begin();
        DEAL_II_OPENMP_SIMD_PRAGMA
        for(unsigned int i = 0; i < residual.locally_owned_size(); ++i)
          dst[i] = static_cast<float>(src[i] / norm);

        correction_single = 0.0f;
        this->run_solver(control_single,
                         operator_single,
                         correction_single,
                         residual_single,
                         preconditioner_single);
      },
      [&](double const norm) {
        double * const      dst = solution.begin();
        float const * const src = correction_single.begin();
        DEAL_II_OPENMP_SIMD_PRAGMA
        for(unsigned int i = 0; i < solution.locally_owned_size(); ++i)
          dst[i] += norm * static_cast<double>(src[i]);
      },
      [&](PrintingReductionControl & control_double) {
        this->run_solver(control_double, this->underlying_operator, solution, rhs, preconditioner);
      });
  }

  /**
   * residual = rhs - A * solution, returns the norm.
   */
  double
  calculate_residual(VectorType const & solution, VectorType const & rhs) const
  {
    double sum = 0.0;

    auto const set_zero = [&](unsigned int const begin, unsigned int const end) {
      std::fill(residual.begin() + begin, residual.begin() + end, 0.0);
    };
    auto const subtract = [&](unsigned int const begin, unsigned int const end) {
      double * const       r = residual.begin();
      double const * const b = rhs.begin();

      double sum_range = 0.0;
      DEAL_II_OPENMP_SIMD_PRAGMA
      for(unsigned int i = begin; i < end; ++i)
        r[i] = b[i] - r[i];
      for(unsigned int i = begin; i < end; ++i)
        sum_range += r[i] * r[i];
      sum += sum_range;
    };

    if constexpr(requires {
                   this->underlying_operator.vmult(residual, solution, set_zero, subtract);
                 })
      this->underlying_operator.vmult(residual, solution, set_zero, subtract);
    else
    {
      this->underlying_operator.vmult(residual, solution);
      subtract(0, residual.locally_owned_size());
    }

    return std::sqrt(dealii::Utilities::MPI::sum(sum, solution.get_mpi_communicator()));
  }

  OperatorSingle const & operator_single;

  PreconditionerBase<float> const *                     preconditioner_single;
  std::shared_ptr<PreconditionerSinglePrecisionAdapter> adapter;

  std::function<void()> const update_operator_single;

  mutable VectorType       residual;
  mutable VectorTypeSingle residual_single, correction_single;
};

} // namespace Krylov
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_KRYLOV_SOLVER_MIXED_PRECISION_H_ */
