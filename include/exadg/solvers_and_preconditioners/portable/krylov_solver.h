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
    copy_to_device(src_device, src);
    vmult_device(dst_device, src_device);
    copy_to_host(dst, dst_device);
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
 */
template<typename OperatorHost, typename Number>
class KrylovSolver
  : public Krylov::KrylovSolver<OperatorHost, PreconditionerBase<Number>, VectorHost<Number>>
{
public:
  typedef Krylov::KrylovSolver<OperatorHost, PreconditionerBase<Number>, VectorHost<Number>> Base;

  KrylovSolver(OperatorHost const &                  operator_host,
               std::shared_ptr<OperatorBase<Number>> operator_device,
               PreconditionerBase<Number> &          preconditioner,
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
    if(use_preconditioner and not(preconditioner.is_implemented_on_device()))
    {
      operator_host.initialize_dof_vector(src_host);
      operator_host.initialize_dof_vector(dst_host);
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
        copy_to_host(src_host, src);
        preconditioner.vmult(dst_host, src_host);
        copy_to_device(dst, dst_host);
      }
    }

    PreconditionerBase<Number> const & preconditioner;

    VectorHost<Number> & src_host;
    VectorHost<Number> & dst_host;
  };

  void
  do_solve(Krylov::PrintingReductionControl & solver_control,
           VectorHost<Number> &               dst,
           VectorHost<Number> const &         rhs) const final
  {
    operator_device->update_if_needed();

    copy_to_device(right_hand_side, rhs);
    if(dealii::PointerComparison::equal(&dst, &rhs))
      solution = Number(0.0);
    else
      copy_to_device(solution, dst);

    if(this->use_preconditioner)
      this->run_solver(solver_control,
                       *operator_device,
                       solution,
                       right_hand_side,
                       PreconditionerDevice{this->preconditioner, src_host, dst_host});
    else
      this->run_solver(solver_control,
                       *operator_device,
                       solution,
                       right_hand_side,
                       dealii::PreconditionIdentity());

    copy_to_host(dst, solution);
  }

  std::shared_ptr<OperatorBase<Number>> operator_device;

  // avoid memory allocations in every solve
  mutable VectorDevice<Number> solution, right_hand_side;

  // vectors for preconditioners on the CPU
  mutable VectorHost<Number> src_host, dst_host;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_KRYLOV_SOLVER_H_ */
