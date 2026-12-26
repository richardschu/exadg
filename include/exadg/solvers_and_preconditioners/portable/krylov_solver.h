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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_KRYLOV_SOLVER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_KRYLOV_SOLVER_H_

// ExaDG
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/solvers/iterative_solvers_dealii_wrapper.h>

namespace ExaDG
{
namespace Portable
{
/**
 * Point Jacobi preconditioner on the device.
 */
template<typename Number>
class JacobiPreconditioner : public PreconditionerBase<Number>
{
public:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

  JacobiPreconditioner(std::shared_ptr<OperatorBase<Number>> underlying_operator)
    : underlying_operator(underlying_operator)
  {
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    VectorDevice<Number> src_device, dst_device;
    underlying_operator->initialize_dof_vector(src_device);
    underlying_operator->initialize_dof_vector(dst_device);
    underlying_operator->get_group_partitioner().copy_to_device(src_device, src);
    vmult_device(dst_device, src_device);
    underlying_operator->get_group_partitioner().copy_to_host(dst, dst_device);
  }

  bool
  is_implemented_on_device() const final
  {
    return true;
  }

  void
  vmult_device(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const final
  {
    underlying_operator->get_inverse_diagonal()->vmult(dst, src);
  }

  void
  update() final
  {
    underlying_operator->update_if_needed();
    underlying_operator->calculate_inverse_diagonal();

    this->update_needed = false;
  }

private:
  std::shared_ptr<OperatorBase<Number>> underlying_operator;
};

/**
 * Krylov solver that runs on the device (GPU). The vectors passed to `solve()` are stored on the
 * CPU and copied internally. Preconditioners that are only implemented for the CPU can be used as
 * well, the vectors are copied in this case.
 *
 * `operator_device` has to be equivalent to `operator_host`, and
 * `operator_device->set_update_needed()` has to be called whenever `operator_host` has changed.
 *
 * If `operator_device` provides an operator in single precision, the solver uses mixed precision:
 * The Krylov solver computes corrections in single precision, while the residual, the solution, and
 * the check of the tolerances use the precision of `Number`. The accuracy of the solution is the
 * same as without mixed precision, but the number of iterations may be slightly different. This is
 * faster if the solver is limited by the memory bandwidth, and in particular on GPUs with a low
 * performance in double precision.
 */
template<typename OperatorHost, typename Number>
class KrylovSolver
  : public Krylov::KrylovSolver<OperatorHost, PreconditionerBase<Number>, VectorHost<Number>>
{
public:
  typedef Krylov::KrylovSolver<OperatorHost, PreconditionerBase<Number>, VectorHost<Number>> Base;

  typedef dealii::MemorySpace::Default::kokkos_space::execution_space ExecutionSpace;

  KrylovSolver(OperatorHost const &                  operator_host,
               std::shared_ptr<OperatorBase<Number>> operator_device,
               PreconditionerBase<Number> *          preconditioner,
               SolverData const &                    solver_data,
               bool const                            use_preconditioner,
               bool const                            compute_performance_metrics = false)
    : Base(operator_host,
           preconditioner,
           solver_data,
           use_preconditioner,
           compute_performance_metrics),
      operator_device(operator_device)
  {
    operator_device->initialize_dof_vector(solution);
    operator_device->initialize_dof_vector(right_hand_side);

    // The ghost entries on the CPU and on the device may be different.
    if(use_preconditioner and not(preconditioner->is_implemented_on_device()))
    {
      operator_host.initialize_dof_vector(src_host);
      operator_host.initialize_dof_vector(dst_host);
    }

    if(operator_device->get_single_precision_operator() != nullptr)
    {
      operator_device->initialize_dof_vector(residual);
      operator_device->get_single_precision_operator()->initialize_dof_vector(residual_single);
      operator_device->get_single_precision_operator()->initialize_dof_vector(correction_single);
    }
  }

private:
  struct PreconditionerDevice
  {
    void
    vmult(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const
    {
      if(preconditioner.is_implemented_on_device())
        preconditioner.vmult_device(dst, src);
      else
      {
        partitioner.copy_to_host(src_host, src);
        preconditioner.vmult(dst_host, src_host);
        partitioner.copy_to_device(dst, dst_host);
      }
    }

    PreconditionerBase<Number> const & preconditioner;

    GroupPartitioner const & partitioner;

    VectorHost<Number> & src_host;
    VectorHost<Number> & dst_host;
  };

  /**
   * Applies the preconditioner to vectors in single precision.
   */
  struct PreconditionerSinglePrecision
  {
    void
    vmult(VectorDevice<float> & dst, VectorDevice<float> const & src) const
    {
      if(single_precision != nullptr)
        single_precision->vmult_device(dst, src);
      else
      {
        copy_on_device(src_double, src);
        preconditioner.vmult(dst_double, src_double);
        copy_on_device(dst, dst_double);
      }
    }

    PreconditionerBase<float> const * single_precision;

    PreconditionerDevice const & preconditioner;

    VectorDevice<Number> & src_double;
    VectorDevice<Number> & dst_double;
  };

  void
  do_solve(Krylov::PrintingReductionControl & solver_control,
           VectorHost<Number> &               dst,
           VectorHost<Number> const &         rhs) const final
  {
    operator_device->update_if_needed();

    GroupPartitioner const & partitioner = operator_device->get_group_partitioner();

    partitioner.copy_to_device(right_hand_side, rhs);
    if(dealii::PointerComparison::equal(&dst, &rhs))
      solution = Number(0.0);
    else
      partitioner.copy_to_device(solution, dst);

    if(this->use_preconditioner)
      solve_on_device(solver_control,
                      PreconditionerDevice{*this->preconditioner, partitioner, src_host, dst_host});
    else
      solve_on_device(solver_control, dealii::PreconditionIdentity());

    partitioner.copy_to_host(dst, solution);
  }

  template<typename PreconditionerType>
  void
  solve_on_device(Krylov::PrintingReductionControl & solver_control,
                  PreconditionerType const &         preconditioner_) const
  {
    auto const operator_single = operator_device->get_single_precision_operator();
    if(operator_single == nullptr)
    {
      this->run_solver(
        solver_control, *operator_device, solution, right_hand_side, preconditioner_);
      return;
    }

    operator_single->update_if_needed();

    if constexpr(std::is_same_v<PreconditionerType, dealii::PreconditionIdentity>)
      solve_mixed_precision(solver_control, *operator_single, preconditioner_, preconditioner_);
    else
    {
      PreconditionerBase<float> const * preconditioner_single =
        this->preconditioner->get_single_precision_preconditioner();

      if(preconditioner_single == nullptr and src_converted.size() == 0)
      {
        operator_device->initialize_dof_vector(src_converted);
        operator_device->initialize_dof_vector(dst_converted);
      }

      solve_mixed_precision(solver_control,
                            *operator_single,
                            preconditioner_,
                            PreconditionerSinglePrecision{preconditioner_single,
                                                          preconditioner_,
                                                          src_converted,
                                                          dst_converted});
    }
  }

  /**
   * Iterative refinement, where the corrections are computed in single precision.
   */
  template<typename PreconditionerType, typename PreconditionerTypeSingle>
  void
  solve_mixed_precision(Krylov::PrintingReductionControl & solver_control,
                        OperatorBase<float> const &        operator_single,
                        PreconditionerType const &         preconditioner_,
                        PreconditionerTypeSingle const &   preconditioner_single) const
  {
    // accuracy that is certainly reached by one solve in single precision
    double constexpr min_reduction = 1.e-5;

    auto const calculate_residual = [&]() -> double {
      operator_device->vmult(residual, solution);
      residual.sadd(Number(-1.0), Number(1.0), right_hand_side);
      return residual.l2_norm();
    };

    double       norm       = calculate_residual();
    unsigned int iterations = 0;

    dealii::SolverControl::State state = solver_control.check(iterations, norm);
    double const                 tolerance =
      std::max(solver_control.tolerance(), solver_control.reduction() * norm);

    while(state == dealii::SolverControl::iterate)
    {
      // The norm of the right-hand side is one, i.e. the range of the numbers is not critical.
      scale_and_convert(residual_single, residual, 1.0 / norm);
      correction_single = 0.0f;

      Krylov::PrintingReductionControl control_single(
        dealii::ReductionControl(solver_control.max_steps() - iterations,
                                 std::max(0.9 * tolerance / norm, min_reduction),
                                 0.0),
        0 /* print_every_n_iterations */,
        "");
      try
      {
        this->run_solver(control_single,
                         operator_single,
                         correction_single,
                         residual_single,
                         preconditioner_single);
      }
      catch(dealii::SolverControl::NoConvergence const &)
      {
        // The residual is computed below.
      }
      iterations += control_single.last_step();

      double const norm_old = norm;
      if(std::isfinite(control_single.last_value()))
      {
        add_scaled(solution, correction_single, norm);
        norm = calculate_residual();
      }
      state = solver_control.check(iterations, norm);

      // Continue in double precision if single precision is not sufficient, e.g. for
      // ill-conditioned operators.
      if(state == dealii::SolverControl::iterate and not(norm < 0.1 * norm_old))
      {
        Krylov::PrintingReductionControl control_double(
          dealii::ReductionControl(solver_control.max_steps() - iterations, tolerance, 0.0),
          0 /* print_every_n_iterations */,
          "");
        this->run_solver(
          control_double, *operator_device, solution, right_hand_side, preconditioner_);
        state = solver_control.check(iterations + control_double.last_step(),
                                     control_double.last_value());
        break;
      }
    }

    AssertThrow(state == dealii::SolverControl::success,
                dealii::SolverControl::NoConvergence(solver_control.last_step(),
                                                     solver_control.last_value()));
  }

  static void
  scale_and_convert(VectorDevice<float> &        dst,
                    VectorDevice<Number> const & src,
                    Number const                 factor)
  {
    float *        dst_ptr = dst.get_values();
    Number const * src_ptr = src.get_values();

    Kokkos::parallel_for(
      "ExaDG::Portable::KrylovSolver::scale_and_convert",
      Kokkos::RangePolicy<ExecutionSpace>(0, dst.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { dst_ptr[i] = static_cast<float>(factor * src_ptr[i]); });
    Kokkos::fence();
  }

  static void
  add_scaled(VectorDevice<Number> & dst, VectorDevice<float> const & src, Number const factor)
  {
    Number *      dst_ptr = dst.get_values();
    float const * src_ptr = src.get_values();

    Kokkos::parallel_for(
      "ExaDG::Portable::KrylovSolver::add_scaled",
      Kokkos::RangePolicy<ExecutionSpace>(0, dst.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { dst_ptr[i] += factor * static_cast<Number>(src_ptr[i]); });
    Kokkos::fence();
  }

  std::shared_ptr<OperatorBase<Number>> operator_device;

  // avoid memory allocations in every solve
  mutable VectorDevice<Number> solution, right_hand_side;

  // vectors for mixed precision
  mutable VectorDevice<Number> residual, src_converted, dst_converted;
  mutable VectorDevice<float>  residual_single, correction_single;

  // vectors for preconditioners on the CPU
  mutable VectorHost<Number> src_host, dst_host;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_KRYLOV_SOLVER_H_ */
