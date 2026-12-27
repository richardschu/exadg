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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ITERATIVE_SOLVERS_DEALII_WRAPPER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ITERATIVE_SOLVERS_DEALII_WRAPPER_H_

// C/C++
#include <iostream>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/solver_selector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/preconditioner_update_controller.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_cg.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>
#include <exadg/solvers_and_preconditioners/utilities/compute_eigenvalues.h>
#include <exadg/utilities/profiler.h>
#include <exadg/utilities/timer_tree.h>

namespace ExaDG
{
namespace Krylov
{
/**
 * dealii::ReductionControl that prints the residual every n iterations and at
 * the last iteration on the root process of MPI_COMM_WORLD, never for n = 0
 * (diagnostics).
 */
class PrintingReductionControl : public dealii::ReductionControl
{
public:
  PrintingReductionControl(dealii::ReductionControl const & control,
                           unsigned int const               print_every_n_iterations,
                           std::string const &              solver_name)
    : dealii::ReductionControl(control),
      print_every_n_iterations(print_every_n_iterations),
      solver_name(solver_name),
      print(print_every_n_iterations > 0 and
            dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
  {
  }

  dealii::SolverControl::State
  check(unsigned int const step, double const check_value) override
  {
    dealii::SolverControl::State const state = dealii::ReductionControl::check(step, check_value);

    if(print and (step % print_every_n_iterations == 0 or state != dealii::SolverControl::iterate))
      std::cout << "    " << solver_name << " iteration " << step << ": residual " << check_value
                << ", relative " << check_value / this->initial_value() << std::endl;

    return state;
  }

private:
  unsigned int const print_every_n_iterations;
  std::string const  solver_name;
  bool const         print;
};

/*
 * Vector in single precision with the same layout.
 */
template<typename VectorType>
struct SinglePrecisionVector
{
  typedef VectorType type;
};

template<typename MemorySpace>
struct SinglePrecisionVector<dealii::LinearAlgebra::distributed::Vector<double, MemorySpace>>
{
  typedef dealii::LinearAlgebra::distributed::Vector<float, MemorySpace> type;
};

template<typename MemorySpace>
struct SinglePrecisionVector<dealii::LinearAlgebra::distributed::BlockVector<double, MemorySpace>>
{
  typedef dealii::LinearAlgebra::distributed::BlockVector<float, MemorySpace> type;
};

/*
 * Krylov solver base class agnostic of the operator used.
 */
template<typename VectorType>
class SolverBase
{
public:
  SolverBase() : l2_0(1.0), l2_n(1.0), n(0), rho(0.0), n_10(0)
  {
    timer_tree = std::make_shared<TimerTree>();
  }

  virtual unsigned int
  solve(VectorType & dst, VectorType const & rhs) const = 0;

  virtual ~SolverBase()
  {
  }

  virtual void
  update_preconditioner(bool const update_preconditioner) const = 0;

  virtual void
  set_relative_tolerance(double const /*rel_tol_in*/) const
  {
  }

  virtual SolverData
  get_solver_data() const
  {
    return SolverData();
  }

  virtual void
  set_solver_data(SolverData const & /*solver_data_in*/) const
  {
  }

  template<typename Control>
  void
  do_compute_performance_metrics(Control const & solver_control) const
  {
    // get some statistics related to convergence
    this->l2_0 = solver_control.initial_value();
    this->l2_n = solver_control.last_value();
    this->n    = solver_control.last_step();

    // compute some derived performance metrics
    if(n > 0)
    {
      this->rho  = std::pow(l2_n / l2_0, 1.0 / n);
      this->n_10 = -10.0 * std::log(10.0) / std::log(rho);
    }
  }

  virtual std::shared_ptr<TimerTree>
  get_timings() const
  {
    return timer_tree;
  }

  // performance metrics
  mutable double       l2_0; // norm of initial residual
  mutable double       l2_n; // norm of final residual
  mutable unsigned int n;    // number of iterations
  mutable double       rho;  // average convergence rate
  mutable double       n_10; // number of iterations needed to reduce the residual by 1e10

protected:
  std::shared_ptr<TimerTree> timer_tree;
};

/*
 * Wrapper around `dealii::SolverSelector` with extended functionality.
 */
template<typename Operator, typename Preconditioner, typename VectorType>
class KrylovSolver : public SolverBase<VectorType>
{
public:
  KrylovSolver(Operator const &   underlying_operator_in,
               Preconditioner &   preconditioner_in,
               SolverData const & solver_data_in,
               bool const         use_preconditioner_in,
               bool const         compute_performance_metrics_in = false,
               bool const         compute_eigenvalues_in         = false)
    : KrylovSolver(underlying_operator_in,
                   &preconditioner_in,
                   solver_data_in,
                   use_preconditioner_in,
                   compute_performance_metrics_in,
                   compute_eigenvalues_in)
  {
  }

  /*
   * `preconditioner_in` may be a nullptr if no preconditioner is used.
   */
  KrylovSolver(Operator const &   underlying_operator_in,
               Preconditioner *   preconditioner_in,
               SolverData const & solver_data_in,
               bool const         use_preconditioner_in,
               bool const         compute_performance_metrics_in = false,
               bool const         compute_eigenvalues_in         = false)
    : underlying_operator(underlying_operator_in),
      preconditioner(preconditioner_in),
      solver_data(solver_data_in),
      use_preconditioner(use_preconditioner_in),
      solver_name(linear_solver_to_string(solver_data.linear_solver)),
      compute_performance_metrics(compute_performance_metrics_in),
      compute_eigenvalues(compute_eigenvalues_in)
  {
    AssertThrow(preconditioner != nullptr or not(use_preconditioner),
                dealii::ExcMessage("The preconditioner is not initialized."));

    update_controller.reinit(solver_data.preconditioner_update);
  }

  virtual ~KrylovSolver()
  {
  }

  void
  update_preconditioner(bool const update_preconditioner) const override
  {
    if(use_preconditioner)
    {
      PreconditionerUpdateController::Trigger const trigger = update_controller.get_trigger();
      if(preconditioner->needs_update() or update_preconditioner or
         trigger != PreconditionerUpdateController::Trigger::None)
      {
        dealii::Timer timer;
        preconditioner->update();
        // the time is reduced over the processes in the next solve
        rebuild_time_local = timer.wall_time();
        rebuild_trigger =
          update_preconditioner ? PreconditionerUpdateController::Trigger::None : trigger;
      }
    }
  }

  void
  set_relative_tolerance(double const rel_tol_in) const override
  {
    solver_data.rel_tol = rel_tol_in;
  }

  SolverData
  get_solver_data() const override
  {
    return solver_data;
  }

  void
  set_solver_data(SolverData const & solver_data_in) const override
  {
    solver_data = solver_data_in;
  }

  unsigned int
  solve(VectorType & dst, VectorType const & rhs) const override
  {
    ProfilerScope const scope("Krylov solver");

    dealii::Timer timer;

    // The iterative solvers only update the owned entries of `dst`. If the initial guess was marked
    // as ghosted, operators would not update its ghost values, e.g., when the residual is
    // recomputed at a restart of (F)GMRES.
    dst.zero_out_ghost_values();

    double const min_safe_abs_tol =
      10.0 *
      std::sqrt(static_cast<double>(std::numeric_limits<typename VectorType::value_type>::min()));
    double const effective_abs_tol = std::max(solver_data.abs_tol, min_safe_abs_tol);

    PrintingReductionControl solver_control(create_solver_control(solver_data.max_iter,
                                                                  effective_abs_tol,
                                                                  solver_data.rel_tol,
                                                                  solver_data.rel_tol_reference,
                                                                  rhs),
                                            solver_data.print_every_n_iterations,
                                            solver_name);

    // Store the initial guess for a *second* system solve during which eigenvalues are estimated.
    VectorType initial_guess;
    if(compute_eigenvalues == true)
    {
      initial_guess.reinit(dst, true /* omit_zeroing_entries */);
      initial_guess.copy_locally_owned_data_from(dst);
    }

    // Rebuild the preconditioner and solve again if a solve with a
    // preconditioner not rebuilt directly before it does not converge within
    // the iteration limit of the controller. The rebuilds are identical on all
    // processes, see update_preconditioner().
    bool const retry_after_rebuild =
      use_preconditioner and update_controller.is_active() and rebuild_time_local < 0.0;
    VectorType dst_initial;
    if(retry_after_rebuild)
    {
      dst_initial.reinit(dst, true /* omit_zeroing_entries */);
      dst_initial.copy_locally_owned_data_from(dst);
      solver_control.set_max_steps(update_controller.get_iteration_limit(solver_data.max_iter));
    }

    dealii::Timer timer_solve;
    try
    {
      do_solve(solver_control, dst, rhs);
    }
    catch(dealii::SolverControl::NoConvergence const &)
    {
      if(not retry_after_rebuild)
        throw;

      update_controller.record_stopped_solve(solver_control.last_step());

      dealii::Timer timer_rebuild;
      preconditioner->update();
      rebuild_time_local = timer_rebuild.wall_time();
      rebuild_trigger    = PreconditionerUpdateController::Trigger::ConvergenceFailure;

      dst.copy_locally_owned_data_from(dst_initial);
      solver_control.set_max_steps(solver_data.max_iter);
      timer_solve.restart();
      do_solve(solver_control, dst, rhs);
    }
    double const solve_time_local = timer_solve.wall_time();

    // Estimate eigenvalues using a *second* system solve using GMRES. This approach should *only*
    // be used to compute eigenvalues for debugging.
    if(compute_eigenvalues == true)
    {
      if(use_preconditioner)
        estimate_eigenvalues_gmres(
          underlying_operator, *preconditioner, initial_guess, rhs, solver_data, true /* print */);
      else
        estimate_eigenvalues_gmres(underlying_operator,
                                   dealii::PreconditionIdentity(),
                                   initial_guess,
                                   rhs,
                                   solver_data,
                                   true /* print */);
    }

    AssertThrow(std::isfinite(solver_control.last_value()),
                dealii::ExcMessage("Last iteration step contained NaN or Inf values."));

    if(compute_performance_metrics)
    {
      this->do_compute_performance_metrics(solver_control);
    }

    this->timer_tree->insert({"Solver (" + solver_name + ")"}, timer.wall_time());

    if(use_preconditioner and
       (update_controller.is_active() or solver_data.preconditioner_update.print))
    {
      record_for_preconditioner_update(dst, solver_control.last_step(), solve_time_local);
    }

    return solver_control.last_step();
  }

  std::shared_ptr<TimerTree>
  get_timings() const override
  {
    if(use_preconditioner)
    {
      this->timer_tree->insert({"Solver (" + solver_name + ")"}, preconditioner->get_timings());
    }

    return this->timer_tree;
  }

protected:
  /*
   * May be overridden to solve the system of equations on the device (GPU).
   */
  virtual void
  do_solve(PrintingReductionControl & solver_control,
           VectorType &               dst,
           VectorType const &         rhs) const
  {
    AssertThrow(solver_data.mixed_precision != MixedPrecision::IterativeRefinement or
                  (std::is_same_v<typename VectorType::value_type, float>),
                dealii::ExcMessage("MixedPrecision::IterativeRefinement is not available for this "
                                   "system of equations since it needs an operator in single "
                                   "precision."));

    // Iterative solvers might be brittle for matching `src` and `dst` depending on the FE space
    // chosen.
    bool const start_from_zero = dealii::PointerComparison::equal(&dst, &rhs);
    VectorType tmp_dst;
    if(start_from_zero)
      tmp_dst.reinit(dst, false /* omit_zeroing_entries */);
    VectorType & solution = start_from_zero ? tmp_dst : dst;

    if(use_preconditioner == false)
    {
      run_solver(
        solver_control, underlying_operator, solution, rhs, dealii::PreconditionIdentity());
    }
    else
    {
      run_solver(solver_control, underlying_operator, solution, rhs, *preconditioner);
    }

    if(start_from_zero)
      dst.copy_locally_owned_data_from(tmp_dst);
  }

  template<typename OperatorType, typename VectorTypeSolver, typename PreconditionerType>
  void
  run_solver(PrintingReductionControl & solver_control,
             OperatorType const &       operator_,
             VectorTypeSolver &         dst,
             VectorTypeSolver const &   rhs,
             PreconditionerType const & preconditioner_) const
  {
    typedef SolverCGFused<typename VectorTypeSolver::value_type> SolverCG;
    if constexpr(SolverCG::
                   template is_applicable<OperatorType, VectorTypeSolver, PreconditionerType>())
    {
      if(solver_name == "cg")
      {
        SolverCG solver(solver_control);
        solver.solve(operator_, dst, rhs, preconditioner_);
        return;
      }
    }

    typedef typename SinglePrecisionVector<VectorTypeSolver>::type VectorTypeSingle;
    if(solver_data.mixed_precision == MixedPrecision::KrylovBasis)
    {
      AssertThrow(solver_name == "gmres" or solver_name == "fgmres",
                  dealii::ExcMessage("MixedPrecision::KrylovBasis requires GMRES or FGMRES."));

      run_gmres<VectorTypeSingle>(solver_control, operator_, dst, rhs, preconditioner_);
    }
    else if(solver_name == "gmres" or solver_name == "fgmres")
    {
      run_gmres<VectorTypeSolver>(solver_control, operator_, dst, rhs, preconditioner_);
    }
    else
    {
      dealii::SolverSelector<VectorTypeSolver> solver(solver_name, solver_control);
      solver.solve(operator_, dst, rhs, preconditioner_);
    }
  }

private:
  /*
   * GMRES or FGMRES that store the orthonormal basis in vectors of type `VectorTypeBasis`.
   */
  template<typename VectorTypeBasis,
           typename OperatorType,
           typename VectorTypeSolver,
           typename PreconditionerType>
  void
  run_gmres(PrintingReductionControl & solver_control,
            OperatorType const &       operator_,
            VectorTypeSolver &         dst,
            VectorTypeSolver const &   rhs,
            PreconditionerType const & preconditioner_) const
  {
    if(solver_name == "gmres")
    {
      typedef dealii::SolverGMRES<VectorTypeSolver, VectorTypeBasis> SolverType;

      typename SolverType::AdditionalData additional_data;
      additional_data.max_n_tmp_vectors     = solver_data.max_krylov_size;
      additional_data.right_preconditioning = true;

      SolverType(solver_control, additional_data).solve(operator_, dst, rhs, preconditioner_);
    }
    else
    {
      typedef dealii::SolverFGMRES<VectorTypeSolver, VectorTypeBasis> SolverType;

      typename SolverType::AdditionalData additional_data;
      additional_data.max_basis_size = solver_data.max_krylov_size;
      // FGMRES always uses right preconditioning

      SolverType(solver_control, additional_data).solve(operator_, dst, rhs, preconditioner_);
    }
  }

  void
  record_for_preconditioner_update(VectorType const & vector,
                                   unsigned int const n_iterations,
                                   double const       solve_time_local) const
  {
    MPI_Comm const comm = get_vector_mpi_communicator(vector);

    // the decisions have to be identical on all processes
    double times[2] = {rebuild_time_local, solve_time_local};
    dealii::Utilities::MPI::max(dealii::ArrayView<double const>(times, 2),
                                comm,
                                dealii::ArrayView<double>(times, 2));

    if(times[0] >= 0.0)
    {
      if(solver_data.preconditioner_update.print and
         dealii::Utilities::MPI::this_mpi_process(comm) == 0)
      {
        std::cout << "  Preconditioner rebuild " << solver_data.preconditioner_update.label << " ("
                  << trigger_to_string(rebuild_trigger) << "): " << update_controller.get_status()
                  << ", this rebuild " << times[0] << " s" << std::endl;
      }
      update_controller.record_rebuild(times[0]);
      rebuild_time_local = -1.0;
    }

    update_controller.record_solve(n_iterations, times[1]);
  }

protected:
  Operator const &   underlying_operator;
  Preconditioner *   preconditioner;
  mutable SolverData solver_data;

  bool use_preconditioner;

private:
  // rebuilds of the preconditioner triggered by the solves
  mutable PreconditionerUpdateController          update_controller;
  mutable double                                  rebuild_time_local = -1.0;
  mutable PreconditionerUpdateController::Trigger rebuild_trigger =
    PreconditionerUpdateController::Trigger::None;

  // `LinearSolver` enum converted to `std::string` identifying the linear solver type
  // `dealii::SolverSelector::solver_name`.
  std::string const solver_name;

  bool compute_performance_metrics;
  bool compute_eigenvalues;
};

} // namespace Krylov
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_ITERATIVE_SOLVERS_DEALII_WRAPPER_H_ */
