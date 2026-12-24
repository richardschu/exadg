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

#ifndef EXADG_POISSON_DEVICE_SOLVER_TEMPLATES_H_
#define EXADG_POISSON_DEVICE_SOLVER_TEMPLATES_H_

// deal.II
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>

// ExaDG
#include <exadg/poisson/device/laplace_operator.h>
#include <exadg/poisson/device/multigrid.h>
#include <exadg/poisson/device/solver.h>

namespace ExaDG
{
namespace Poisson
{
namespace DeviceImplementation
{
template<int dim, int degree, typename Number>
class ConjugateGradientSolver : public Krylov::SolverBase<VectorHost<Number>>
{
private:
  typedef LaplaceOperator<dim, degree, Number> Operator;

  /**
   * Applies a preconditioner that is implemented on the CPU.
   */
  class PreconditionerOnHost
  {
  public:
    PreconditionerOnHost(PreconditionerBase<Number> const & preconditioner,
                         VectorHost<Number> &               src_host,
                         VectorHost<Number> &               dst_host)
      : preconditioner(preconditioner), src_host(src_host), dst_host(dst_host)
    {
    }

    void
    vmult(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const
    {
      dealii::Timer timer;
      copy_to_host(src_host, src);
      time_copy += timer.wall_time();

      timer.restart();
      dst_host.zero_out_ghost_values();
      preconditioner.vmult(dst_host, src_host);
      time_preconditioner += timer.wall_time();

      timer.restart();
      copy_to_device(dst, dst_host);
      time_copy += timer.wall_time();
    }

    mutable double time_copy           = 0.0;
    mutable double time_preconditioner = 0.0;

  private:
    PreconditionerBase<Number> const & preconditioner;
    VectorHost<Number> &               src_host;
    VectorHost<Number> &               dst_host;
  };

public:
  ConjugateGradientSolver(dealii::Mapping<dim> const &                 mapping,
                          dealii::DoFHandler<dim> const &              dof_handler,
                          dealii::AffineConstraints<Number> const &    affine_constraints,
                          std::set<dealii::types::boundary_id> const & dirichlet_boundary_ids,
                          Parameters const &                           param,
                          std::shared_ptr<PreconditionerBase<Number>>  preconditioner_host)
    : solver_data(param.solver_data),
      preconditioner_type(param.preconditioner),
      preconditioner_host(preconditioner_host)
  {
    laplace_operator.initialize(mapping, dof_handler, affine_constraints);

    laplace_operator.initialize_dof_vector(solution);
    laplace_operator.initialize_dof_vector(right_hand_side);

    if(preconditioner_host == nullptr and preconditioner_type == Preconditioner::Multigrid)
    {
      dealii::AffineConstraints<float> constraints_float;
      constraints_float.copy_from(affine_constraints);

      multigrid =
        std::make_shared<MultigridPreconditioner<dim, degree>>(mapping,
                                                               param.mapping_degree_coarse_grids,
                                                               dof_handler,
                                                               constraints_float,
                                                               dirichlet_boundary_ids,
                                                               param.multigrid_data);
    }
  }

  void
  update_preconditioner(bool const update_preconditioner) const final
  {
    AssertThrow(not(update_preconditioner), dealii::ExcMessage("Not implemented."));
  }

  SolverData
  get_solver_data() const final
  {
    return solver_data;
  }

  void
  set_solver_data(SolverData const & solver_data_in) const final
  {
    solver_data = solver_data_in;
  }

  void
  set_relative_tolerance(double const rel_tol) const final
  {
    solver_data.rel_tol = rel_tol;
  }

  unsigned int
  solve(VectorHost<Number> & dst, VectorHost<Number> const & rhs) const final
  {
    dealii::Timer timer;

    dst.zero_out_ghost_values();

    // see KrylovSolver::solve()
    double const abs_tol =
      std::max(solver_data.abs_tol,
               10.0 * std::sqrt(static_cast<double>(std::numeric_limits<Number>::min())));
    Krylov::PrintingReductionControl solver_control(
      create_solver_control(
        solver_data.max_iter, abs_tol, solver_data.rel_tol, solver_data.rel_tol_reference, rhs),
      solver_data.print_every_n_iterations,
      "cg");

    dealii::Timer timer_copy;
    copy_to_device(right_hand_side, rhs);
    copy_to_device(solution, dst);
    timer_copy.stop();

    dealii::SolverCG<VectorDevice<Number>> solver(solver_control);

    double time_copy = 0.0;
    if(preconditioner_host != nullptr)
    {
      if(src_host.size() == 0)
      {
        src_host.reinit(rhs);
        dst_host.reinit(rhs);
      }
      PreconditionerOnHost const preconditioner(*preconditioner_host, src_host, dst_host);
      solver.solve(laplace_operator, solution, right_hand_side, preconditioner);
      this->timer_tree->insert({"Solver (cg)", "Preconditioner on CPU"},
                               preconditioner.time_preconditioner);
      time_copy = preconditioner.time_copy;
    }
    else if(preconditioner_type == Preconditioner::None)
      solver.solve(laplace_operator, solution, right_hand_side, dealii::PreconditionIdentity());
    else if(preconditioner_type == Preconditioner::PointJacobi)
      solver.solve(laplace_operator,
                   solution,
                   right_hand_side,
                   *laplace_operator.get_inverse_diagonal());
    else if(preconditioner_type == Preconditioner::Multigrid)
      solver.solve(laplace_operator, solution, right_hand_side, *multigrid);
    else
      AssertThrow(false, dealii::ExcMessage("Not implemented."));

    timer_copy.start();
    copy_to_host(dst, solution);
    time_copy += timer_copy.wall_time();

    AssertThrow(std::isfinite(solver_control.last_value()),
                dealii::ExcMessage("Last iteration step contained NaN or Inf values."));

    this->do_compute_performance_metrics(solver_control);

    this->timer_tree->insert({"Solver (cg)", "Copy between CPU and GPU"}, time_copy);
    this->timer_tree->insert({"Solver (cg)"}, timer.wall_time());

    return solver_control.last_step();
  }

private:
  mutable SolverData solver_data;

  Preconditioner const preconditioner_type;

  Operator laplace_operator;

  std::shared_ptr<PreconditionerBase<Number>> preconditioner_host;

  std::shared_ptr<MultigridPreconditioner<dim, degree>> multigrid;

  // avoid memory allocations in every solve
  mutable VectorDevice<Number> solution, right_hand_side;
  mutable VectorHost<Number>   src_host, dst_host;
};

template<int degree, int dim, typename Number, typename... Args>
std::shared_ptr<Krylov::SolverBase<VectorHost<Number>>>
create_solver_for_degree(unsigned int const degree_runtime, Args const &... args)
{
  if(degree_runtime == degree)
    return std::make_shared<ConjugateGradientSolver<dim, degree, Number>>(args...);

  if constexpr(degree < Parameters::max_degree_device)
    return create_solver_for_degree<degree + 1, dim, Number>(degree_runtime, args...);

  AssertThrow(false, dealii::ExcMessage("Polynomial degree is not implemented on the device."));
  return nullptr;
}
} // namespace DeviceImplementation

template<int dim, typename Number>
std::shared_ptr<Krylov::SolverBase<dealii::LinearAlgebra::distributed::Vector<Number>>>
create_device_solver(dealii::Mapping<dim> const &                 mapping,
                     dealii::DoFHandler<dim> const &              dof_handler,
                     dealii::AffineConstraints<Number> const &    affine_constraints,
                     std::set<dealii::types::boundary_id> const & dirichlet_boundary_ids,
                     Parameters const &                           param,
                     std::shared_ptr<PreconditionerBase<Number>>  preconditioner_host)
{
  return DeviceImplementation::create_solver_for_degree<1, dim, Number>(param.degree,
                                                                        mapping,
                                                                        dof_handler,
                                                                        affine_constraints,
                                                                        dirichlet_boundary_ids,
                                                                        param,
                                                                        preconditioner_host);
}

#define EXADG_INSTANTIATE_CREATE_DEVICE_SOLVER(dim, Number)                                        \
  template std::shared_ptr<Krylov::SolverBase<dealii::LinearAlgebra::distributed::Vector<Number>>> \
  create_device_solver<dim, Number>(dealii::Mapping<dim> const &,                                  \
                                    dealii::DoFHandler<dim> const &,                               \
                                    dealii::AffineConstraints<Number> const &,                     \
                                    std::set<dealii::types::boundary_id> const &,                  \
                                    Parameters const &,                                            \
                                    std::shared_ptr<PreconditionerBase<Number>>);

} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_DEVICE_SOLVER_TEMPLATES_H_ */
