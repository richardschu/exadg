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

#include <deal.II/numerics/vector_tools_mean_value.h>

#include <exadg/incompressible_navier_stokes/preconditioners/bfbt_preconditioner.h>
#include <exadg/incompressible_navier_stokes/preconditioners/multigrid_preconditioner_momentum.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_coupled.h>
#include <exadg/poisson/device/laplace_operator_device.h>
#include <exadg/poisson/preconditioners/multigrid_preconditioner.h>
#include <exadg/poisson/spatial_discretization/laplace_operator.h>
#include <exadg/solvers_and_preconditioners/portable/krylov_solver.h>
#include <exadg/solvers_and_preconditioners/preconditioners/block_jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/inverse_mass_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/utilities/check_multigrid.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
OperatorCoupled<dim, Number>::OperatorCoupled(
  std::shared_ptr<Grid<dim> const>                      grid_in,
  std::shared_ptr<dealii::Mapping<dim> const>           mapping_in,
  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings_in,
  std::shared_ptr<BoundaryDescriptor<dim> const>        boundary_descriptor_in,
  std::shared_ptr<FieldFunctions<dim> const>            field_functions_in,
  Parameters const &                                    parameters_in,
  std::string const &                                   field_in,
  MPI_Comm const &                                      mpi_comm_in)
  : Base(grid_in,
         mapping_in,
         multigrid_mappings_in,
         boundary_descriptor_in,
         field_functions_in,
         parameters_in,
         field_in,
         mpi_comm_in),
    scaling_factor_continuity(1.0),
    print_coupled_timings(
      parameters_in.multigrid_data_velocity_block.smoother_data.vertex_patch.print_timings)
{
}

template<int dim, typename Number>
OperatorCoupled<dim, Number>::~OperatorCoupled()
{
  if(print_coupled_timings and (n_outer_matvec > 0 or n_vel_prec > 0 or n_prec_updates > 0))
  {
    dealii::ConditionalOStream pcout(std::cout,
                                     dealii::Utilities::MPI::this_mpi_process(this->mpi_comm) == 0);
    unsigned int const         n_procs =
      std::max<unsigned int>(1, dealii::Utilities::MPI::n_mpi_processes(this->mpi_comm));
    auto const stats = [&](double const v) {
      double const vmin = dealii::Utilities::MPI::min(v, this->mpi_comm);
      double const vavg = dealii::Utilities::MPI::sum(v, this->mpi_comm) / double(n_procs);
      double const vmax = dealii::Utilities::MPI::max(v, this->mpi_comm);
      return std::make_tuple(vmin, vavg, vmax);
    };

    auto const [mv_min, mv_avg, mv_max] = stats(time_outer_matvec);
    auto const [vp_min, vp_avg, vp_max] = stats(time_vel_prec);
    auto const [pp_min, pp_avg, pp_max] = stats(time_pres_prec);
    auto const [uv_min, uv_avg, uv_max] = stats(time_upd_vel_mg);
    auto const [up_min, up_avg, up_max] = stats(time_upd_pres);

    unsigned long long const n_dofs =
      this->get_dof_handler_u().n_dofs() + this->get_dof_handler_p().n_dofs();
    double const t_iter_sum      = mv_max + vp_max + pp_max;
    double const us_per_dof_iter = (n_dofs > 0 and n_vel_prec > 0) ?
                                     (1.0e6 * t_iter_sum / (double(n_dofs) * double(n_vel_prec))) :
                                     0.0;
    double const dofs_per_s_core =
      (t_iter_sum > 0.0) ? (double(n_dofs) / (t_iter_sum * double(n_procs))) : 0.0;

    pcout << std::endl
          << "Coupled solver HPC breakdown (ranks=" << n_procs << ", dofs=" << n_dofs
          << ", calls: matvec=" << n_outer_matvec << ", vel_prec=" << n_vel_prec
          << ", pres_prec=" << n_pres_prec << ", prec_upd=" << n_prec_updates << "):" << std::endl
          << "  outer_matvec    (min/avg/max): " << mv_min << "/" << mv_avg << "/" << mv_max << " s"
          << std::endl
          << "  vel_prec (phMG) (min/avg/max): " << vp_min << "/" << vp_avg << "/" << vp_max << " s"
          << std::endl
          << "  pres_schur      (min/avg/max): " << pp_min << "/" << pp_avg << "/" << pp_max << " s"
          << std::endl
          << "  prec_upd_vel_mg (min/avg/max): " << uv_min << "/" << uv_avg << "/" << uv_max << " s"
          << std::endl
          << "  prec_upd_pres   (min/avg/max): " << up_min << "/" << up_avg << "/" << up_max << " s"
          << std::endl
          << "  linear throughput: " << dofs_per_s_core << " DoFs/s/core, " << us_per_dof_iter
          << " us/DoF/iter" << std::endl;

    if(auto const mg_prec =
         std::dynamic_pointer_cast<MultigridPreconditioner<dim, Number>>(preconditioner_momentum))
      mg_prec->print_level_timings(pcout);
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::reset_for_amr()
{
  probe_mode_active = false;
  newton_solver.reset();
  linear_solver.reset();
  solver_velocity_block.reset();
  preconditioner_momentum_rows.reset();
  woodbury_preconditioner_momentum.reset();
  preconditioner_momentum.reset();
  solver_pressure_block.reset();
  laplace_operator_device.reset();
  laplace_operator.reset();
  pressure_conv_diff_operator.reset();
  mass_operator_grad_div.reset();
  inverse_mass_preconditioner_grad_div.reset();
  bfbt_preconditioner_schur_complement.reset();
  inverse_mass_preconditioner_schur_complement.reset();
  multigrid_preconditioner_schur_complement.reset();
  block_preconditioner = Preconditioner();
  schur_port_psi_cache.clear();
  schur_port_basis_dirty = true;
  schur_port_core_dirty  = true;
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::setup_derived()
{
  this->initialize_vector_velocity(temp_vector);

  if(this->param.grad_div_augmentation())
  {
    InverseMassOperatorData<Number> inverse_mass_data;
    inverse_mass_data.dof_index  = this->get_dof_index_pressure();
    inverse_mass_data.quad_index = this->get_quad_index_pressure();
    inverse_mass_data.parameters = this->param.inverse_mass_operator;
    if(this->param.grad_div_weighting == GradDivWeighting::Viscosity and
       this->param.viscosity_is_variable())
    {
      inverse_mass_data.quad_index                     = this->get_quad_index_velocity_standard();
      inverse_mass_data.parameters.implementation_type = InverseMassType::BlockMatrices;
      inverse_mass_data.coefficient_is_variable        = true;
      inverse_mass_data.consider_inverse_coefficient   = true;
      inverse_mass_data.variable_coefficients = this->viscous_kernel->get_viscosity_coefficients();
    }
    inverse_mass_augmentation.initialize(this->get_matrix_free(), inverse_mass_data);

    this->initialize_vector_pressure(augmentation_pressure);
    this->initialize_vector_pressure(augmentation_pressure_2);
    this->initialize_vector_velocity(augmentation_velocity);
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::setup_preconditioners_and_solvers()
{
  Base::setup_preconditioners_and_solvers();

  Base::setup_projection_solver();

  setup_block_preconditioner();
  setup_solver_coupled();
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::update_after_grid_motion(bool const update_matrix_free)
{
  Base::update_after_grid_motion(update_matrix_free);

  if(this->param.grad_div_augmentation())
    inverse_mass_augmentation.update();
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::setup_solver_coupled()
{
  linear_operator.initialize(*this);

  // initialize solver data
  bool constexpr compute_performance_metrics = false;
  bool constexpr compute_eigenvalues         = false;
  bool const use_preconditioner = this->param.preconditioner_coupled != PreconditionerCoupled::None;

  typedef Krylov::KrylovSolver<LinearOperatorCoupled<dim, Number>, Preconditioner, BlockVectorType>
    SolverType;

  // initialize solver
  linear_solver = std::make_shared<SolverType>(linear_operator,
                                               block_preconditioner,
                                               this->param.solver_data_coupled,
                                               use_preconditioner,
                                               compute_performance_metrics,
                                               compute_eigenvalues);

  // setup Newton solver
  if(this->param.nonlinear_problem_has_to_be_solved())
  {
    nonlinear_operator.initialize(*this);

    newton_solver = std::make_shared<Newton::Solver<BlockVectorType,
                                                    NonlinearOperatorCoupled<dim, Number>,
                                                    LinearOperatorCoupled<dim, Number>,
                                                    Krylov::SolverBase<BlockVectorType>>>(
      this->param.newton_solver_data_coupled, nonlinear_operator, linear_operator, *linear_solver);
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::update_divergence_penalty_operator(VectorType const & velocity)
{
  this->div_penalty_operator.update(velocity);

  if(this->param.include_penalty_terms_in_velocity_preconditioner and
     not this->param.apply_penalty_terms_in_postprocessing_step and preconditioner_momentum)
  {
    if(auto mg_preconditioner =
         std::dynamic_pointer_cast<MultigridPreconditioner<dim, Number>>(preconditioner_momentum))
      mg_preconditioner->set_penalty_velocity(velocity);
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::update_continuity_penalty_operator(VectorType const & velocity)
{
  this->conti_penalty_operator.update(velocity);

  if(this->param.include_penalty_terms_in_velocity_preconditioner and
     not this->param.apply_penalty_terms_in_postprocessing_step and preconditioner_momentum)
  {
    if(auto mg_preconditioner =
         std::dynamic_pointer_cast<MultigridPreconditioner<dim, Number>>(preconditioner_momentum))
      mg_preconditioner->set_penalty_velocity(velocity);
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::update_viscosity(VectorType const & velocity) const
{
  Base::update_viscosity(velocity);

  if(this->param.viscosity_is_variable())
  {
    if(inverse_mass_preconditioner_schur_complement != nullptr)
    {
      inverse_mass_preconditioner_schur_complement->update();
    }

    if(this->param.grad_div_augmentation() and
       this->param.grad_div_weighting == GradDivWeighting::Viscosity)
    {
      inverse_mass_augmentation.update();
    }
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::set_scaling_factor_continuity(double const scaling_factor)
{
  scaling_factor_continuity = scaling_factor;
  this->gradient_operator.set_scaling_factor_pressure(scaling_factor);
}

template<int dim, typename Number>
unsigned int
OperatorCoupled<dim, Number>::solve_linear_problem(BlockVectorType &       dst,
                                                   BlockVectorType const & src,
                                                   VectorType const &      transport_velocity,
                                                   bool const &            update_preconditioner,
                                                   double const &          scaling_factor_mass)
{
  // Update momentum operator
  // We do not need to set the time here, because time affects the operator only in the form of
  // boundary conditions. The result of such boundary condition evaluations is handed over to this
  // function via the vector src.
  this->momentum_operator.set_scaling_factor_mass_operator(scaling_factor_mass);

  // linearly implicit convective term
  if(this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
  {
    this->momentum_operator.set_solution_linearization(transport_velocity);
  }

  linear_solver->update_preconditioner(update_preconditioner);

  // HDIV: The rows of the normal velocity DoFs on Dirichlet boundaries are
  // identity rows, and src holds the Dirichlet data in these rows. Using these
  // values as initial guess, the Krylov solver does not change them.
  this->copy_velocity_dirichlet_normal_values(dst.block(0), src.block(0));

  if(this->probe_mode_active and newton_solver.get() == nullptr)
  {
    SolverData   probe_data = linear_solver->get_solver_data();
    double const rhs_floor  = 200.0 * static_cast<double>(std::numeric_limits<Number>::epsilon()) *
                             static_cast<double>(src.l2_norm());
    if(rhs_floor > probe_data.abs_tol)
    {
      SolverData adjusted = probe_data;
      adjusted.abs_tol    = rhs_floor;
      linear_solver->set_solver_data(adjusted);
      unsigned int const n_iter = linear_solver->solve(dst, src);
      linear_solver->set_solver_data(probe_data);
      return n_iter;
    }
  }

  return linear_solver->solve(dst, src);
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::rhs_linear_problem(BlockVectorType &  dst,
                                                 VectorType const & transport_velocity,
                                                 double const &     time) const
{
  // velocity-block
  this->gradient_operator.rhs(dst.block(0), time);
  dst.block(0) *= scaling_factor_continuity;

  if(this->param.viscous_problem())
  {
    this->viscous_operator.set_time(time);
    this->viscous_operator.rhs_add(dst.block(0));
  }

  if(this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
  {
    // The operator only stores a pointer to the transport velocity and reads
    // it in face integrals, hence its ghost values need to be up to date.
    // This matters for HDIV with nonzero normal Dirichlet data, which is set
    // in the locally owned DoFs only.
    transport_velocity.update_ghost_values();
    this->convective_operator.set_velocity_ptr(transport_velocity);
    this->convective_operator.set_time(time);
    this->convective_operator.rhs_add(dst.block(0));

    // The boundary values of the transport velocity in the momentum operator
    // depend on the time, see ConvectiveKernelData.
    this->momentum_operator.set_time(time);
  }

  if(this->param.apply_penalty_terms_in_postprocessing_step == false)
  {
    if(this->param.use_continuity_penalty == true)
      this->conti_penalty_operator.rhs_add(dst.block(0), time);
  }

  if(this->param.grad_div_penalty())
  {
    this->grad_div_operator.set_time(time);
    this->grad_div_operator.rhs_add(dst.block(0));
  }

  if(this->param.right_hand_side == true)
    this->rhs_operator.evaluate_add(dst.block(0), time);

  this->rhs_immersed_obstacle_add(dst.block(0));

  // pressure-block
  this->divergence_operator.rhs(dst.block(1), time);
  // multiply by -1.0 since we use a formulation with symmetric saddle point matrix
  // with respect to pressure gradient term and velocity divergence term
  // scale by scaling_factor_continuity
  dst.block(1) *= -scaling_factor_continuity;

  // The continuity equation can only be fulfilled for zero net flux over the
  // boundary if the pressure level is undefined. The net flux of the Dirichlet
  // data is zero up to the quadrature error only.
  if(this->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(dst.block(1));

  if(this->param.grad_div_augmentation())
    add_grad_div_augmentation(dst.block(0), dst.block(1));
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::apply_linearized_problem(BlockVectorType &       dst,
                                                       BlockVectorType const & src) const
{
  dealii::Timer timer;
  if(print_coupled_timings)
    timer.restart();

  // (1,1) block of saddle point matrix
  this->momentum_operator.vmult(dst.block(0), src.block(0));

  // Divergence and continuity penalty operators
  if(this->param.apply_penalty_terms_in_postprocessing_step == false)
  {
    if(this->param.use_divergence_penalty == true)
      this->div_penalty_operator.apply_add(dst.block(0), src.block(0));
    if(this->param.use_continuity_penalty == true)
      this->conti_penalty_operator.apply_add(dst.block(0), src.block(0));
  }

  // (1,2) block of saddle point matrix
  // gradient operator: dst = velocity, src = pressure
  this->gradient_operator.apply(temp_vector, src.block(1));
  dst.block(0).add(scaling_factor_continuity, temp_vector);

  // (2,1) block of saddle point matrix
  // divergence operator: dst = pressure, src = velocity
  this->divergence_operator.apply(dst.block(1), src.block(0));
  // multiply by -1.0 since we use a formulation with symmetric saddle point matrix
  // with respect to pressure gradient term and velocity divergence term
  // scale by scaling_factor_continuity
  dst.block(1) *= -scaling_factor_continuity;

  if(this->param.grad_div_augmentation())
    add_grad_div_augmentation(dst.block(0), dst.block(1));

  // HDIV: identity rows for the normal velocity DoFs on Dirichlet boundaries
  this->copy_velocity_dirichlet_normal_values(dst.block(0), src.block(0));

  if(print_coupled_timings)
  {
    time_outer_matvec += timer.wall_time();
    ++n_outer_matvec;
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::apply_velocity_block(VectorType & dst, VectorType const & src) const
{
  this->momentum_operator.vmult(dst, src);

  if(this->param.apply_penalty_terms_in_postprocessing_step == false)
  {
    if(this->param.use_divergence_penalty == true)
      this->div_penalty_operator.apply_add(dst, src);
    if(this->param.use_continuity_penalty == true)
      this->conti_penalty_operator.apply_add(dst, src);
  }

  if(this->param.grad_div_augmentation())
  {
    this->divergence_operator.apply(augmentation_pressure, src);
    augmentation_pressure *= -scaling_factor_continuity;
    add_grad_div_augmentation(dst, augmentation_pressure);
  }

  this->copy_velocity_dirichlet_normal_values(dst, src);
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::refresh_viscosity_and_preconditioner(VectorType const & velocity,
                                                                   double const /*time*/)
{
  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
    this->update_viscosity(velocity);
  this->update_block_preconditioner();
}

template<int dim, typename Number>
std::tuple<unsigned int, double, double, double>
OperatorCoupled<dim, Number>::solve_frozen_newton_step(BlockVectorType const & state,
                                                       VectorType const &      rhs_vector,
                                                       double const            time,
                                                       double const            scaling_factor_mass)
{
  nonlinear_operator.update(rhs_vector, time, scaling_factor_mass);
  this->momentum_operator.set_time(time);
  this->momentum_operator.set_scaling_factor_mass_operator(scaling_factor_mass);

  BlockVectorType residual, increment;
  residual.reinit(state, true /* omit_zeroing_entries */);
  increment.reinit(state, true /* omit_zeroing_entries */);
  increment = 0.0;

  nonlinear_operator.evaluate_residual(residual, state);
  residual *= -1.0;

  linear_operator.set_solution_linearization(state);

  dealii::Timer timer;
  linear_solver->update_preconditioner(true);
  double const t_update = timer.wall_time();

  timer.restart();
  unsigned int const n_iter  = linear_solver->solve(increment, residual);
  double const       t_solve = timer.wall_time();

  return std::make_tuple(n_iter, t_update, t_solve, double(increment.l2_norm()));
}

template<int dim, typename Number>
std::tuple<unsigned int, unsigned int>
OperatorCoupled<dim, Number>::solve_nonlinear_problem(BlockVectorType &  dst,
                                                      VectorType const & rhs_vector,
                                                      bool const &       update_preconditioner,
                                                      double const &     time,
                                                      double const &     scaling_factor_mass)
{
  // Update nonlinear operator
  nonlinear_operator.update(rhs_vector, time, scaling_factor_mass);

  // Update linearized momentum operator
  this->momentum_operator.set_time(time);
  this->momentum_operator.set_scaling_factor_mass_operator(scaling_factor_mass);

  // HDIV: rhs_vector holds the Dirichlet data in the rows of the normal
  // velocity DoFs on Dirichlet boundaries, which are identity rows.
  this->copy_velocity_dirichlet_normal_values(dst.block(0), rhs_vector);

  // Solve nonlinear problem
  Newton::UpdateData update;
  update.do_update                = update_preconditioner;
  update.update_every_newton_iter = this->param.update_preconditioner_coupled_every_newton_iter;
  update.update_krylov_growth_factor =
    this->param.update_preconditioner_coupled_krylov_growth_factor;

  auto const iter = newton_solver->solve(dst, update);

  return iter;
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::evaluate_nonlinear_residual(BlockVectorType &       dst,
                                                          BlockVectorType const & src,
                                                          VectorType const *      rhs_vector,
                                                          double const &          time,
                                                          double const & scaling_factor_mass) const
{
  // update implicitly coupled variable viscosity
  if(this->param.nonlinear_viscous_problem())
  {
    this->update_viscosity(src.block(0));
  }

  // velocity-block

  if(this->unsteady_problem_has_to_be_solved())
    this->mass_operator_momentum.apply_scale(dst.block(0), scaling_factor_mass, src.block(0));
  else
    dst.block(0) = 0.0;

  if(this->param.implicit_nonlinear_convective_problem())
  {
    this->convective_operator.evaluate_nonlinear_operator_add(dst.block(0), src.block(0), time);
  }

  if(this->param.viscous_problem())
  {
    this->viscous_operator.set_time(time);
    this->viscous_operator.evaluate_add(dst.block(0), src.block(0));
  }

  // Divergence and continuity penalty operators
  if(this->param.apply_penalty_terms_in_postprocessing_step == false)
  {
    if(this->param.use_divergence_penalty == true)
      this->div_penalty_operator.apply_add(dst.block(0), src.block(0));
    if(this->param.use_continuity_penalty == true)
      this->conti_penalty_operator.evaluate_add(dst.block(0), src.block(0), time);
  }

  if(this->param.grad_div_penalty())
  {
    this->grad_div_operator.set_time(time);
    this->grad_div_operator.evaluate_add(dst.block(0), src.block(0));
  }

  this->apply_immersed_obstacle_add(dst.block(0), src.block(0));
  this->rhs_immersed_obstacle_add(dst.block(0), -1.0);

  // gradient operator scaled by scaling_factor_continuity
  this->gradient_operator.evaluate(temp_vector, src.block(1), time);
  dst.block(0).add(scaling_factor_continuity, temp_vector);

  if(this->reduced_order_port_operators.is_momentum_coupling_active())
    this->reduced_order_port_operators.apply_momentum_add(dst.block(0), src.block(0));

  // HDIV: identity rows for the normal velocity DoFs on Dirichlet boundaries
  this->copy_velocity_dirichlet_normal_values(dst.block(0), src.block(0));

  // constant right-hand side vector (body force, sum_alphai_ui and explicit convective terms)
  dst.block(0).add(-1.0, *rhs_vector);

  // pressure-block

  this->divergence_operator.evaluate(dst.block(1), src.block(0), time);
  // multiply by -1.0 since we use a formulation with symmetric saddle point matrix
  // with respect to pressure gradient term and velocity divergence term
  // scale by scaling_factor_continuity
  dst.block(1) *= -scaling_factor_continuity;

  // The continuity equation can only be fulfilled for zero net flux over the
  // boundary if the pressure level is undefined. The net flux of the Dirichlet
  // data is zero up to the quadrature error only.
  if(this->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(dst.block(1));

  if(this->param.grad_div_augmentation())
    add_grad_div_augmentation(dst.block(0), dst.block(1));
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::evaluate_linearized_residual(BlockVectorType &       dst,
                                                           BlockVectorType const & src,
                                                           VectorType const & transport_velocity,
                                                           BlockVectorType const & rhs_vector,
                                                           double const &          time,
                                                           double const & scaling_factor_mass)
{
  // viscosity has to be updated before calling this function.

  // velocity-block

  if(this->unsteady_problem_has_to_be_solved())
    this->mass_operator_momentum.apply_scale(dst.block(0), scaling_factor_mass, src.block(0));
  else
    dst.block(0) = 0.0;

  if(this->param.convective_problem())
  {
    if(this->param.solver_type == SolverType::Steady or
       (this->param.solver_type == SolverType::Unsteady and
        (this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Implicit)))
    {
      AssertThrow(false, dealii::ExcMessage("This should never be called."));
      this->convective_operator.evaluate_nonlinear_operator_add(dst.block(0), src.block(0), time);
    }
    else if(this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
    {
      this->convective_operator.set_velocity_ptr(transport_velocity);
      this->convective_operator.apply_add(dst.block(0), src.block(0));
      // rhs_add() adds the inhomogeneous boundary terms with a negative sign
      // (right-hand side), the residual needs them with a positive sign
      temp_vector = 0.0;
      this->convective_operator.rhs_add(temp_vector);
      dst.block(0).add(-1.0, temp_vector);
    }
    // The explicit convective term is contained in rhs_vector.
  }

  if(this->param.viscous_problem())
  {
    this->viscous_operator.set_time(time);
    this->viscous_operator.evaluate_add(dst.block(0), src.block(0));
  }

  // Divergence and continuity penalty operators
  if(this->param.apply_penalty_terms_in_postprocessing_step == false)
  {
    if(this->param.use_divergence_penalty == true)
      this->div_penalty_operator.apply_add(dst.block(0), src.block(0));
    if(this->param.use_continuity_penalty == true)
      this->conti_penalty_operator.evaluate_add(dst.block(0), src.block(0), time);
  }

  if(this->param.grad_div_penalty())
  {
    this->grad_div_operator.set_time(time);
    this->grad_div_operator.evaluate_add(dst.block(0), src.block(0));
  }

  this->apply_immersed_obstacle_add(dst.block(0), src.block(0));
  this->rhs_immersed_obstacle_add(dst.block(0), -1.0);

  // gradient operator scaled by scaling_factor_continuity
  this->gradient_operator.evaluate(temp_vector, src.block(1), time);
  dst.block(0).add(scaling_factor_continuity, temp_vector);

  if(this->reduced_order_port_operators.is_momentum_coupling_active())
    this->reduced_order_port_operators.apply_momentum_add(dst.block(0), src.block(0));

  // HDIV: identity rows for the normal velocity DoFs on Dirichlet boundaries
  this->copy_velocity_dirichlet_normal_values(dst.block(0), src.block(0));

  // constant right-hand side vector (body force, sum_alphai_ui and explicit convective terms)
  dst.block(0).add(-1.0, rhs_vector.block(0));

  // pressure-block

  this->divergence_operator.evaluate(dst.block(1), src.block(0), time);
  // multiply by -1.0 since we use a formulation with symmetric saddle point matrix
  // with respect to pressure gradient term and velocity divergence term
  // scale by scaling_factor_continuity
  dst.block(1) *= -scaling_factor_continuity;

  dst.block(1).add(-1.0, rhs_vector.block(1));

  if(this->param.grad_div_augmentation())
    add_grad_div_augmentation(dst.block(0), dst.block(1));
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::rhs_residual_linearized_problem(BlockVectorType & dst,
                                                              double const &    time) const
{
  dst = 0.0;

  if(this->param.right_hand_side == true)
  {
    this->rhs_operator.evaluate(dst.block(0), time);
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::evaluate_nonlinear_residual_steady(BlockVectorType &       dst,
                                                                 BlockVectorType const & src,
                                                                 double const &          time) const
{
  // update implicitly coupled variable viscosity
  if(this->param.nonlinear_viscous_problem())
  {
    this->update_viscosity(src.block(0));
  }

  // velocity-block

  // set dst.block(0) to zero. This is necessary since subsequent operators
  // call functions of type ..._add
  dst.block(0) = 0.0;

  if(this->param.right_hand_side == true)
  {
    this->rhs_operator.evaluate(dst.block(0), time);
    // Shift body force term to the left-hand side of the equation.
    // This works since body_force_operator is the first operator
    // that is evaluated.
    dst.block(0) *= -1.0;
  }

  // The residual of the steady Navier-Stokes equations contains the convective
  // term for any treatment of it, e.g., for the fixed-point iteration of the
  // steady solver or pseudo-time stepping with a linearly implicit convective
  // term.
  if(this->param.convective_problem())
  {
    this->convective_operator.evaluate_nonlinear_operator_add(dst.block(0), src.block(0), time);
  }

  if(this->param.viscous_problem())
  {
    this->viscous_operator.set_time(time);
    this->viscous_operator.evaluate_add(dst.block(0), src.block(0));
  }

  // Divergence and continuity penalty operators
  if(this->param.apply_penalty_terms_in_postprocessing_step == false)
  {
    if(this->param.use_divergence_penalty == true)
      this->div_penalty_operator.apply_add(dst.block(0), src.block(0));
    if(this->param.use_continuity_penalty == true)
      this->conti_penalty_operator.evaluate_add(dst.block(0), src.block(0), time);
  }

  if(this->param.grad_div_penalty())
  {
    this->grad_div_operator.set_time(time);
    this->grad_div_operator.evaluate_add(dst.block(0), src.block(0));
  }

  this->apply_immersed_obstacle_add(dst.block(0), src.block(0));
  this->rhs_immersed_obstacle_add(dst.block(0), -1.0);

  // gradient operator scaled by scaling_factor_continuity
  this->gradient_operator.evaluate(temp_vector, src.block(1), time);
  dst.block(0).add(scaling_factor_continuity, temp_vector);

  if(this->reduced_order_port_operators.is_momentum_coupling_active())
    this->reduced_order_port_operators.apply_momentum_add(dst.block(0), src.block(0));

  // HDIV: The rows of the normal velocity DoFs on Dirichlet boundaries are
  // replaced by the Dirichlet data, which the solution satisfies exactly.
  temp_vector = 0.0;
  this->copy_velocity_dirichlet_normal_values(dst.block(0), temp_vector);


  // pressure-block

  this->divergence_operator.evaluate(dst.block(1), src.block(0), time);
  // multiply by -1.0 since we use a formulation with symmetric saddle point matrix
  // with respect to pressure gradient term and velocity divergence term
  // scale by scaling_factor_continuity
  dst.block(1) *= -scaling_factor_continuity;

  if(this->param.grad_div_augmentation())
    add_grad_div_augmentation(dst.block(0), dst.block(1));
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::setup_block_preconditioner()
{
  block_preconditioner.initialize(this);

  initialize_vectors();

  initialize_preconditioner_velocity_block();

  initialize_preconditioner_pressure_block();
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::initialize_vectors()
{
  auto type = this->param.preconditioner_coupled;

  if(type == PreconditionerCoupled::BlockTriangular)
  {
    this->initialize_vector_velocity(vec_tmp_velocity);
  }
  else if(type == PreconditionerCoupled::BlockTriangularFactorization)
  {
    this->initialize_vector_pressure(vec_tmp_pressure);
    this->initialize_vector_velocity(vec_tmp_velocity);
    this->initialize_vector_velocity(vec_tmp_velocity_2);
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::initialize_preconditioner_velocity_block()
{
  auto type = this->param.preconditioner_velocity_block;

  if(type == MomentumPreconditioner::PointJacobi)
  {
    preconditioner_momentum =
      std::make_shared<JacobiPreconditioner<MomentumOperator<dim, Number>>>(this->momentum_operator,
                                                                            false);
  }
  else if(type == MomentumPreconditioner::BlockJacobi)
  {
    preconditioner_momentum =
      std::make_shared<BlockJacobiPreconditioner<MomentumOperator<dim, Number>>>(
        this->momentum_operator, false);
  }
  else if(type == MomentumPreconditioner::InverseMassMatrix and
          this->inverse_mass_immersed_obstacle != nullptr)
  {
    preconditioner_momentum = this->inverse_mass_immersed_obstacle;
  }
  else if(type == MomentumPreconditioner::InverseMassMatrix)
  {
    InverseMassOperatorData<Number> inverse_mass_operator_data;
    inverse_mass_operator_data.dof_index  = this->get_dof_index_velocity();
    inverse_mass_operator_data.quad_index = this->get_quad_index_velocity_standard();
    inverse_mass_operator_data.parameters = this->param.inverse_mass_preconditioner;
    if(this->param.spatial_discretization == SpatialDiscretization::HDIV)
      inverse_mass_operator_data.parameters.implementation_type =
        InverseMassType::GlobalKrylovSolver;

    preconditioner_momentum = std::make_shared<InverseMassPreconditioner<dim, dim, Number>>(
      this->get_matrix_free(),
      inverse_mass_operator_data,
      this->param.spatial_discretization == SpatialDiscretization::L2 ? nullptr :
                                                                        &this->get_constraint_u());
  }
  else if(type == MomentumPreconditioner::Multigrid)
  {
    setup_multigrid_preconditioner_momentum();

    if(this->param.iterative_solve_of_velocity_block == true)
    {
      setup_iterative_solver_momentum();
    }
  }
  else
  {
    AssertThrow(type == MomentumPreconditioner::None, dealii::ExcNotImplemented());
  }

  if(this->reduced_order_port_operators.has_implicit_coupling() and
     preconditioner_momentum != nullptr)
  {
    std::function<double()> scale_getter = nullptr;
    if(type == MomentumPreconditioner::InverseMassMatrix)
    {
      scale_getter = [this]() {
        return 1.0 /
               static_cast<double>(this->momentum_operator.get_scaling_factor_mass_operator());
      };
    }

    woodbury_preconditioner_momentum =
      std::make_shared<WoodburyMomentumPreconditioner<dim, Number>>(
        preconditioner_momentum, this->reduced_order_port_operators, scale_getter);

    if(type == MomentumPreconditioner::Multigrid and
       this->param.iterative_solve_of_velocity_block == true)
    {
      setup_iterative_solver_momentum();
    }
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::setup_multigrid_preconditioner_momentum()
{
  typedef MultigridPreconditioner<dim, Number> Multigrid;

  preconditioner_momentum = std::make_shared<Multigrid>(this->mpi_comm);

  std::shared_ptr<Multigrid> mg_preconditioner =
    std::dynamic_pointer_cast<Multigrid>(preconditioner_momentum);

  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
    dirichlet_boundary_conditions = this->momentum_operator.get_data().bc->dirichlet_bc;

  // We also need to add DirichletCached boundary conditions. From the
  // perspective of multigrid, there is no difference between standard
  // and cached Dirichlet BCs. Since multigrid does not need information
  // about inhomogeneous boundary data, we simply fill the map with
  // dealii::Functions::ZeroFunction for DirichletCached BCs.
  for(auto iter : this->momentum_operator.get_data().bc->dirichlet_cached_bc)
  {
    typedef std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>> pair;

    dirichlet_boundary_conditions.insert(pair(iter, new dealii::Functions::ZeroFunction<dim>(dim)));
  }

  // HDIV: the normal component is zero on symmetry boundaries, which the
  // multigrid levels treat like Dirichlet boundaries.
  if(this->param.spatial_discretization == SpatialDiscretization::HDIV)
  {
    for(auto const & iter : this->boundary_descriptor->velocity->symmetry_bc)
      dirichlet_boundary_conditions.insert(
        std::make_pair(iter.first, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
  }

  typedef std::map<dealii::types::boundary_id, dealii::ComponentMask> Map_DBC_ComponentMask;
  Map_DBC_ComponentMask                                               dirichlet_bc_component_mask;

  MomentumMultigridAugmentationData<dim> augmentation_data;
  if(this->param.grad_div_augmentation_in_velocity_preconditioner())
  {
    bool const viscosity_weighted = this->param.grad_div_weighting == GradDivWeighting::Viscosity;
    bool const variable_weighted  = viscosity_weighted and this->param.viscosity_is_variable();

    augmentation_data.is_active              = true;
    augmentation_data.dof_handler_p          = &this->get_dof_handler_p();
    augmentation_data.n_q_points_1d_velocity = this->param.degree_u + 1;
    augmentation_data.n_q_points_1d_pressure = this->param.get_degree_p(this->param.degree_u) + 1;
    augmentation_data.gamma                  = (viscosity_weighted and not variable_weighted) ?
                                                 this->param.grad_div_coefficient * this->param.viscosity :
                                                 this->param.grad_div_coefficient;
    augmentation_data.use_variable_viscosity_weighting = variable_weighted;
    augmentation_data.transfer_correction              = this->param.grad_div_transfer_correction;
    augmentation_data.transfer_correction_iterations =
      this->param.grad_div_transfer_correction_iterations;
    augmentation_data.inverse_mass_parameters = this->param.inverse_mass_operator;
    augmentation_data.divergence_data         = this->divergence_operator.get_operator_data();
    augmentation_data.gradient_data           = this->gradient_operator.get_operator_data();
  }

  MomentumMultigridPenaltyData<dim> penalty_data;
  if(this->param.include_penalty_terms_in_velocity_preconditioner and
     not this->param.apply_penalty_terms_in_postprocessing_step)
  {
    penalty_data.use_divergence_penalty = this->param.use_divergence_penalty;
    penalty_data.use_continuity_penalty = this->param.use_continuity_penalty;
    penalty_data.continuity_penalty_use_boundary_data =
      this->param.continuity_penalty_use_boundary_data;
    if(this->param.use_divergence_penalty)
      penalty_data.divergence_penalty_kernel_data = this->div_penalty_kernel->get_data();
    if(this->param.use_continuity_penalty)
      penalty_data.continuity_penalty_kernel_data = this->conti_penalty_kernel->get_data();
  }

  if(this->param.device == Device::GPU)
    mg_preconditioner->set_device(this->param.preconditioner_device_momentum);

  mg_preconditioner->initialize(this->param.multigrid_data_velocity_block,
                                this->grid,
                                this->multigrid_mappings,
                                this->get_dof_handler_u().get_fe(),
                                this->momentum_operator,
                                this->param.multigrid_operator_type_velocity_block,
                                this->param.grad_div_in_velocity_preconditioner(),
                                this->param.ale_formulation,
                                dirichlet_boundary_conditions,
                                dirichlet_bc_component_mask,
                                augmentation_data,
                                penalty_data);
}

template<int dim, typename Number>
bool
OperatorCoupled<dim, Number>::prolongate_velocity_from_2h_to_fine(VectorType &       dst_fine,
                                                                  VectorType const & src_2h) const
{
  auto const * mg_prec =
    dynamic_cast<MultigridPreconditioner<dim, Number> const *>(preconditioner_momentum.get());
  if(mg_prec == nullptr)
    return false;

  return mg_prec->prolongate_from_2h_to_fine(dst_fine, src_2h);
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::setup_iterative_solver_momentum()
{
  AssertThrow(preconditioner_momentum.get() != 0,
              dealii::ExcMessage("preconditioner_momentum is uninitialized"));

  // use FGMRES for "exact" solution of velocity block system
  // initialize solver data
  bool constexpr compute_performance_metrics = false;
  bool constexpr compute_eigenvalues         = false;
  bool const use_preconditioner              = true;

  velocity_block_operator.initialize(*this);

  typedef Krylov::
    KrylovSolver<VelocityBlockOperatorCoupled<dim, Number>, PreconditionerBase<Number>, VectorType>
      SolverType;

  // initialize solver
  PreconditionerBase<Number> * prec_ptr =
    woodbury_preconditioner_momentum != nullptr ?
      static_cast<PreconditionerBase<Number> *>(woodbury_preconditioner_momentum.get()) :
      preconditioner_momentum.get();
  if(this->has_velocity_dirichlet_normal_rows())
  {
    preconditioner_momentum_rows = std::make_shared<PreconditionerWithIdentityRows<Number>>(
      *preconditioner_momentum, this->get_velocity_dirichlet_normal_dofs());
    prec_ptr = preconditioner_momentum_rows.get();
  }

  solver_velocity_block = std::make_shared<SolverType>(velocity_block_operator,
                                                       *prec_ptr,
                                                       this->param.solver_data_velocity_block,
                                                       use_preconditioner,
                                                       compute_performance_metrics,
                                                       compute_eigenvalues);
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::initialize_preconditioner_pressure_block()
{
  auto type = this->param.preconditioner_pressure_block;

  InverseMassOperatorData<Number> inverse_mass_operator_data;
  inverse_mass_operator_data.dof_index               = this->get_dof_index_pressure();
  inverse_mass_operator_data.quad_index              = this->get_quad_index_pressure();
  inverse_mass_operator_data.parameters              = this->param.inverse_mass_preconditioner;
  inverse_mass_operator_data.coefficient_is_variable = this->param.viscosity_is_variable();
  if(inverse_mass_operator_data.coefficient_is_variable)
  {
    // The mass operator in the pressure space uses the inverse coefficient
    // (q_h, p_h / nu) evaluated at the viscous-kernel quadrature points.
    inverse_mass_operator_data.consider_inverse_coefficient = true;
    inverse_mass_operator_data.variable_coefficients =
      this->viscous_kernel->get_viscosity_coefficients();
    inverse_mass_operator_data.quad_index = this->get_quad_index_velocity_standard();
    inverse_mass_operator_data.parameters.implementation_type = InverseMassType::BlockMatrices;
  }

  if(type == SchurComplementPreconditioner::InverseMassMatrix)
  {
    inverse_mass_preconditioner_schur_complement =
      std::make_shared<InverseMassPreconditioner<dim, 1, Number>>(this->get_matrix_free(),
                                                                  inverse_mass_operator_data);
  }
  else if(type == SchurComplementPreconditioner::LaplaceOperator)
  {
    setup_multigrid_preconditioner_schur_complement();

    if(this->param.iterative_solve_of_pressure_block == true)
    {
      setup_iterative_solver_schur_complement();
    }
  }
  else if(type == SchurComplementPreconditioner::CahouetChabard)
  {
    AssertThrow(this->unsteady_problem_has_to_be_solved() == true,
                dealii::ExcMessage(
                  "Cahouet-Chabard preconditioner only makes sense for unsteady problems."));

    setup_multigrid_preconditioner_schur_complement();

    if(this->param.iterative_solve_of_pressure_block == true)
    {
      setup_iterative_solver_schur_complement();
    }

    // inverse mass operator to also include the part of the preconditioner that is beneficial when
    // using large time steps and large viscosities.
    inverse_mass_preconditioner_schur_complement =
      std::make_shared<InverseMassPreconditioner<dim, 1, Number>>(this->get_matrix_free(),
                                                                  inverse_mass_operator_data);

    // initialize tmp vector
    this->initialize_vector_pressure(tmp_scp_pressure);
  }
  else if(type == SchurComplementPreconditioner::PressureConvectionDiffusion)
  {
    // -S^{-1} = M_p^{-1} A_p (-L)^{-1}

    // I. multigrid for negative Laplace operator (classical or compatible discretization)
    setup_multigrid_preconditioner_schur_complement();

    if(this->param.iterative_solve_of_pressure_block == true)
    {
      setup_iterative_solver_schur_complement();
    }

    // II. pressure convection-diffusion operator
    setup_pressure_convection_diffusion_operator();

    // III. inverse pressure mass operator
    inverse_mass_preconditioner_schur_complement =
      std::make_shared<InverseMassPreconditioner<dim, 1, Number>>(this->get_matrix_free(),
                                                                  inverse_mass_operator_data);

    // initialize tmp vector
    this->initialize_vector_pressure(tmp_scp_pressure);
  }
  else if(type == SchurComplementPreconditioner::BFBT)
  {
    AssertThrow(not this->param.ale_formulation,
                dealii::ExcMessage("BFBT is not implemented for moving meshes."));

#ifdef DEAL_II_WITH_TRILINOS
    if constexpr(std::is_same_v<Number, double>)
    {
      BFBTPreconditionerData<dim> data;
      data.divergence_data      = this->divergence_operator.get_operator_data();
      data.operator_is_singular = this->is_pressure_level_undefined();
      data.solver_data          = this->param.solver_data_pressure_block;

      auto bfbt = std::make_shared<BFBTPreconditioner<dim, Number>>();
      bfbt->initialize(this->get_matrix_free(),
                       *this->get_mapping(),
                       this->get_constraint_u(),
                       data,
                       this->momentum_operator,
                       this->divergence_operator,
                       this->gradient_operator,
                       this->get_velocity_dirichlet_normal_dofs());
      bfbt_preconditioner_schur_complement = bfbt;
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("BFBT is implemented for double only."));
    }
#else
    AssertThrow(false, dealii::ExcMessage("BFBT requires deal.II with Trilinos."));
#endif
  }
  else
  {
    AssertThrow(type == SchurComplementPreconditioner::None, dealii::ExcNotImplemented());
  }

  bool const penalty_viscosity_weighting =
    this->param.grad_div_formulation == GradDivFormulation::Penalty and
    this->param.grad_div_weighting == GradDivWeighting::Viscosity;

  bool const need_unweighted_mass =
    this->param.viscosity_is_variable() and
    ((this->param.grad_div_coefficient > 0.0 and
      (this->param.grad_div_weighting == GradDivWeighting::Constant or
       penalty_viscosity_weighting) and
      (type == SchurComplementPreconditioner::InverseMassMatrix or
       type == SchurComplementPreconditioner::CahouetChabard)) or
     type == SchurComplementPreconditioner::PressureConvectionDiffusion);

  if(need_unweighted_mass)
  {
    InverseMassOperatorData<Number> inverse_mass_grad_div_data;
    inverse_mass_grad_div_data.dof_index  = this->get_dof_index_pressure();
    inverse_mass_grad_div_data.quad_index = this->get_quad_index_pressure();
    inverse_mass_grad_div_data.parameters = this->param.inverse_mass_preconditioner;
    inverse_mass_preconditioner_grad_div =
      std::make_shared<InverseMassPreconditioner<dim, 1, Number>>(this->get_matrix_free(),
                                                                  inverse_mass_grad_div_data);
    this->initialize_vector_pressure(tmp_scp_grad_div);

    if(penalty_viscosity_weighting)
    {
      // same quadrature as the viscosity coefficients of the viscous kernel
      MassOperatorData<dim, Number> mass_data;
      mass_data.dof_index               = this->get_dof_index_pressure();
      mass_data.quad_index              = this->get_quad_index_velocity_standard();
      mass_data.coefficient_is_variable = true;
      mass_data.variable_coefficients   = this->viscous_kernel->get_viscosity_coefficients();
      mass_operator_grad_div            = std::make_shared<MassOperator<dim, 1, Number>>();
      mass_operator_grad_div->initialize(this->get_matrix_free(),
                                         this->get_constraint_p(),
                                         mass_data);
      this->initialize_vector_pressure(tmp_scp_grad_div_2);
    }
  }
}

template<int dim, typename Number>
std::shared_ptr<CellCoefficient<dim> const>
OperatorCoupled<dim, Number>::get_coefficient_pressure_block() const
{
  // The other preconditioners do not contain the inverse of the operator grad(1/alpha div()).
  if(this->param.consider_immersed_obstacle_in_pressure_block and
     (this->param.preconditioner_pressure_block == SchurComplementPreconditioner::LaplaceOperator or
      this->param.preconditioner_pressure_block == SchurComplementPreconditioner::CahouetChabard))
    return this->immersed_obstacle_coefficient;
  else
    return nullptr;
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::update_immersed_obstacle(double const time,
                                                       double const scaling_factor_mass)
{
  Base::update_immersed_obstacle(time, scaling_factor_mass);

  if(this->immersed_obstacle_coefficient_has_changed and
     get_coefficient_pressure_block() != nullptr)
  {
    if(laplace_operator != nullptr)
      laplace_operator->update_coefficient();
    if(laplace_operator_device != nullptr)
      laplace_operator_device->set_update_needed(false /* geometry_has_changed */);

    // In case of a moving mesh, the update includes the geometry of the multigrid levels.
    if(this->param.ale_formulation)
      multigrid_preconditioner_schur_complement->update();
    else
      std::dynamic_pointer_cast<MultigridPoisson>(multigrid_preconditioner_schur_complement)
        ->update_coefficient();
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::setup_multigrid_preconditioner_schur_complement()
{
  // multigrid V-cycle for negative Laplace operator
  Poisson::LaplaceOperatorData<0, dim> laplace_operator_data;
  laplace_operator_data.dof_index                 = this->get_dof_index_pressure();
  laplace_operator_data.quad_index                = this->get_quad_index_pressure();
  laplace_operator_data.operator_is_singular      = this->is_pressure_level_undefined();
  laplace_operator_data.kernel_data.IP_factor     = 1.0;
  laplace_operator_data.cell_coefficient          = get_coefficient_pressure_block();
  laplace_operator_data.bc                        = this->boundary_descriptor_laplace;
  laplace_operator_data.use_cell_based_face_loops = this->param.use_cell_based_face_loops;
  laplace_operator_data.implement_block_diagonal_preconditioner_matrix_free =
    this->param.implement_block_diagonal_preconditioner_matrix_free;

  MultigridData mg_data = this->param.multigrid_data_pressure_block;

  multigrid_preconditioner_schur_complement = std::make_shared<MultigridPoisson>(this->mpi_comm);

  std::shared_ptr<MultigridPoisson> mg_preconditioner =
    std::dynamic_pointer_cast<MultigridPoisson>(multigrid_preconditioner_schur_complement);

  std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
    dirichlet_boundary_conditions = laplace_operator_data.bc->dirichlet_bc;

  typedef std::map<dealii::types::boundary_id, dealii::ComponentMask> Map_DBC_ComponentMask;
  Map_DBC_ComponentMask                                               dirichlet_bc_component_mask;

  if(this->param.device == Device::GPU)
    mg_preconditioner->set_device(this->param.preconditioner_device_pressure_poisson);

  auto & dof_handler = this->get_dof_handler_p();
  mg_preconditioner->initialize(mg_data,
                                this->grid,
                                this->multigrid_mappings,
                                dof_handler.get_fe(),
                                laplace_operator_data,
                                this->param.ale_formulation,
                                dirichlet_boundary_conditions,
                                dirichlet_bc_component_mask);

  if(this->reduced_order_port_operators.has_implicit_coupling() and
     not this->param.iterative_solve_of_pressure_block)
  {
    laplace_operator = std::make_shared<Poisson::LaplaceOperator<dim, Number, 1>>();
    laplace_operator->initialize(this->get_matrix_free(),
                                 this->get_constraint_p(),
                                 laplace_operator_data,
                                 false /* assemble_matrix */);
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::setup_iterative_solver_schur_complement()
{
  AssertThrow(
    multigrid_preconditioner_schur_complement.get() != 0,
    dealii::ExcMessage(
      "Setup of iterative solver for Schur complement preconditioner: Multigrid preconditioner is uninitialized"));

  Poisson::LaplaceOperatorData<0, dim> laplace_operator_data;
  laplace_operator_data.dof_index             = this->get_dof_index_pressure();
  laplace_operator_data.quad_index            = this->get_quad_index_pressure();
  laplace_operator_data.bc                    = this->boundary_descriptor_laplace;
  laplace_operator_data.kernel_data.IP_factor = 1.0;
  laplace_operator_data.cell_coefficient      = get_coefficient_pressure_block();

  laplace_operator = std::make_shared<Poisson::LaplaceOperator<dim, Number, 1>>();
  laplace_operator->initialize(this->get_matrix_free(),
                               this->get_constraint_p(),
                               laplace_operator_data,
                               true /* assemble_matrix */);

  if(get_coefficient_pressure_block() != nullptr and
     this->param.spatial_discretization == SpatialDiscretization::L2)
  {
    this->add_immersed_obstacle_to_laplace_operator(*laplace_operator);
  }

  // initialize solver data
  bool constexpr compute_performance_metrics = false;
  bool constexpr compute_eigenvalues         = false;
  bool const use_preconditioner              = true;

  if(this->param.device == Device::GPU)
  {
    laplace_operator_device = Poisson::create_laplace_operator_device(*laplace_operator);
    solver_pressure_block =
      std::make_shared<Portable::KrylovSolver<Poisson::LaplaceOperator<dim, Number, 1>, Number>>(
        *laplace_operator,
        laplace_operator_device,
        multigrid_preconditioner_schur_complement.get(),
        this->param.solver_data_pressure_block,
        use_preconditioner,
        compute_performance_metrics);
    return;
  }

  typedef Krylov::
    KrylovSolver<Poisson::LaplaceOperator<dim, Number, 1>, PreconditionerBase<Number>, VectorType>
      SolverType;

  // initialize solver
  solver_pressure_block = std::make_shared<SolverType>(*laplace_operator,
                                                       *multigrid_preconditioner_schur_complement,
                                                       this->param.solver_data_pressure_block,
                                                       use_preconditioner,
                                                       compute_performance_metrics,
                                                       compute_eigenvalues);
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::setup_pressure_convection_diffusion_operator()
{
  // pressure convection-diffusion operator

  // fill boundary descriptor
  std::shared_ptr<ConvDiff::BoundaryDescriptor<dim>> boundary_descriptor;
  boundary_descriptor = std::make_shared<ConvDiff::BoundaryDescriptor<dim>>();

  // For the pressure convection-diffusion operator the homogeneous operators are applied, so there
  // is no need to specify functions for boundary conditions since they will never be used.
  std::shared_ptr<dealii::Function<dim>> dummy;

  // set boundary ID's for pressure convection-diffusion operator

  // Dirichlet BC for pressure
  for(typename std::map<dealii::types::boundary_id,
                        std::shared_ptr<dealii::Function<dim>>>::const_iterator it =
        this->boundary_descriptor->pressure->dirichlet_bc.begin();
      it != this->boundary_descriptor->pressure->dirichlet_bc.end();
      ++it)
  {
    boundary_descriptor->dirichlet_bc.insert(
      std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>(it->first,
                                                                                    dummy));
  }
  // Neumann BC for pressure
  for(typename std::set<dealii::types::boundary_id>::const_iterator it =
        this->boundary_descriptor->pressure->neumann_bc.begin();
      it != this->boundary_descriptor->pressure->neumann_bc.end();
      ++it)
  {
    boundary_descriptor->neumann_bc.insert(
      std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>(*it, dummy));
  }

  // convective operator:
  // use numerical velocity field with dof index of velocity field and local Lax-Friedrichs flux to
  // mimic the upwind-like discretization of the linearized convective term in the Navier-Stokes
  // equations.
  ConvDiff::Operators::ConvectiveKernelData<dim> convective_kernel_data;
  convective_kernel_data.velocity_type      = ConvDiff::TypeVelocityField::DoFVector;
  convective_kernel_data.dof_index_velocity = this->get_dof_index_velocity();
  convective_kernel_data.numerical_flux_formulation =
    ConvDiff::NumericalFluxConvectiveOperator::LaxFriedrichsFlux;

  // diffusive operator:
  // take interior penalty factor of diffusivity of viscous operator, but use polynomial degree of
  // pressure shape functions.
  ConvDiff::Operators::DiffusiveKernelData diffusive_kernel_data;
  diffusive_kernel_data.IP_factor = this->param.IP_factor_viscous;
  // Note: the diffusive operator is initialized with constant viscosity. In case of spatially (and
  // temporally) varying viscosities the diffusive operator has to be extended so that it can deal
  // with variable coefficients (and should be updated in case of time dependent problems before
  // applying the preconditioner).
  diffusive_kernel_data.diffusivity = this->param.viscosity;

  // combined convection-diffusion operator
  ConvDiff::CombinedOperatorData<dim> operator_data;
  operator_data.dof_index  = this->get_dof_index_pressure();
  operator_data.quad_index = this->get_quad_index_pressure();

  operator_data.bc                        = boundary_descriptor;
  operator_data.use_cell_based_face_loops = this->param.use_cell_based_face_loops;

  operator_data.unsteady_problem   = this->unsteady_problem_has_to_be_solved();
  operator_data.convective_problem = this->param.non_explicit_convective_problem();
  // For variable viscosity, the viscous part M_p(1/nu)^{-1} is applied
  // directly rather than through a constant-diffusivity pressure Laplacian.
  operator_data.diffusive_problem =
    this->param.viscous_problem() and not this->param.viscosity_is_variable();

  operator_data.convective_kernel_data = convective_kernel_data;
  operator_data.diffusive_kernel_data  = diffusive_kernel_data;

  pressure_conv_diff_operator = std::make_shared<ConvDiff::CombinedOperator<dim, Number>>();
  pressure_conv_diff_operator->initialize(this->get_matrix_free(),
                                          this->get_constraint_p(),
                                          operator_data);
}

// clang-format off
/*
 * Consider the following saddle point matrix :
 *
 *       / A  B^{T} \
 *   M = |          |
 *       \ B    0   /
 *
 *  with block factorization
 *
 *       / I         0 \  / A   0 \ / I   A^{-1} B^{T} \
 *   M = |             |  |       | |                  |
 *       \ B A^{-1}  I /  \ 0   S / \ 0        I       /
 *
 *       / I         0 \  / A   B^{T} \
 *     = |             |  |           |
 *       \ B A^{-1}  I /  \ 0     S   /
 *
 *        / A  0 \  / I   A^{-1} B^{T} \
 *     =  |      |  |                  |
 *        \ B  S /  \ 0        I       /
 *
 *   with Schur complement S = -B A^{-1} B^{T}
 *
 *
 * - Block-diagonal preconditioner:
 *
 *                   / A   0 \                       / A^{-1}   0    \   / A^{-1}  0 \   / I      0    \
 *   -> P_diagonal = |       |  -> P_diagonal^{-1} = |               | = |           | * |             |
 *                   \ 0  -S /                       \   0   -S^{-1} /   \   0     I /   \ 0   -S^{-1} /
 *
 * - Block-triangular preconditioner:
 *
 *                     / A   B^{T} \                         / A^{-1}  0 \   / I  B^{T} \   / I      0    \
 *   -> P_triangular = |           |  -> P_triangular^{-1} = |           | * |          | * |             |
 *                     \ 0     S   /                         \   0     I /   \ 0   -I   /   \ 0   -S^{-1} /
 *
 * - Block-triangular factorization:
 *
 *                      / A  0 \  / I   A^{-1} B^{T} \
 *   -> P_tria-factor = |      |  |                  |
 *                      \ B  S /  \ 0        I       /
 *
 *                            / I  - A^{-1} B^{T} \   / I      0    \   / I   0 \   / A^{-1}  0 \
 *    -> P_tria-factor^{-1} = |                   | * |             | * |       | * |           |
 *                            \ 0          I      /   \ 0   -S^{-1} /   \ B  -I /   \   0     I /
 *
 *
 *  Main challenge: Development of efficient preconditioners for A and S that approximate
 *  the velocity block A and the Schur-complement block S in a spectrally equivalent way.
 *
 *
 *  Approximations of velocity block A = 1/dt M_u + C_lin(u) + nu (-L):
 *
 *   1. inverse mass preconditioner (dt small):
 *
 *     A = 1/dt M_u
 *
 *     -> A^{-1} = dt M_u^{-1}
 *
 *   2. Helmholtz operator H =  1/dt M_u + nu (-L) (neglecting the convective term):
 *
 *     -> A^{-1} = H^{-1} where H^{-1} is approximated by performing one multigrid V-cycle for the Helmholtz operator
 *
 *   3. Velocity convection-diffusion operator A = 1/dt M_u + C_lin(u) + nu (-L) including the convective term:
 *
 *      -> to approximately invert A consider one multigrid V-cycle
 *
 *  Approximations of pressure Schur-complement block S:
 *
 *   - S = - B A^{-1} B^T
 *       |
 *       |  apply method of pseudo-differential operators and neglect convective term
 *      \|/
 *       = - (- div ) * ( 1/dt * I - nu * laplace )^{-1} * grad
 *
 *   1. dt small, nu small:

 *      S = div * (1/dt I)^{-1} * grad = dt * laplace
 *
 *      -> - S^{-1} = 1/dt (-L)^{-1} (-L: negative Laplace operator)
 *
 *   2. dt large, nu large:
 *
 *      S = div * (- nu * laplace)^{-1} * grad = - 1/nu * I
 *
 *      -> - S^{-1} = nu M_p^{-1} (M_p: pressure mass operator)
 *
 *   3. Cahouet & Chabard (combines 1. and 2., robust preconditioner for whole range of time step sizes and visosities)
 *
 *      -> - S^{-1} = nu M_p^{-1} + 1/dt (-L)^{-1}
 *
 *   4. Pressure convection-diffusion preconditioner
 *
 *      -> -S^{-1} = M_p^{-1} A_p (-L)^{-1} where A_p is a convection-diffusion operator for the pressure
 */
// clang-format on

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::update_block_preconditioner()
{
  dealii::Timer timer;
  if(print_coupled_timings)
    timer.restart();

  // momentum block
  if(woodbury_preconditioner_momentum != nullptr)
    woodbury_preconditioner_momentum->update();
  else
    preconditioner_momentum->update();

  if(print_coupled_timings)
  {
    time_upd_vel_mg += timer.wall_time();
    timer.restart();
  }

  // C = diag(A) changes with the momentum operator
  if(bfbt_preconditioner_schur_complement)
    bfbt_preconditioner_schur_complement->update();

  // Update pressure block preconditioner if mesh is moving or a variable coefficient is present
  if(this->param.ale_formulation or
     (this->param.viscous_problem() and this->param.viscosity_is_variable()))
  {
    auto const type = this->param.preconditioner_pressure_block;

    // inverse mass operator
    if(type == SchurComplementPreconditioner::InverseMassMatrix or
       type == SchurComplementPreconditioner::CahouetChabard or
       type == SchurComplementPreconditioner::PressureConvectionDiffusion)
    {
      inverse_mass_preconditioner_schur_complement->update();
    }

    if(inverse_mass_preconditioner_grad_div)
      inverse_mass_preconditioner_grad_div->update();

    if(this->param.ale_formulation)
    {
      // Laplace operator
      if(type == SchurComplementPreconditioner::LaplaceOperator or
         type == SchurComplementPreconditioner::CahouetChabard or
         type == SchurComplementPreconditioner::PressureConvectionDiffusion)
      {
        if(laplace_operator != nullptr)
        {
          laplace_operator->update_penalty_parameter();
        }

        if(laplace_operator_device != nullptr)
          laplace_operator_device->set_update_needed();

        multigrid_preconditioner_schur_complement->update();
        schur_port_basis_dirty = true;
        schur_port_core_dirty  = true;
      }
    }
  }

  if(print_coupled_timings)
  {
    time_upd_pres += timer.wall_time();
    ++n_prec_updates;
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::apply_block_preconditioner(BlockVectorType &       dst,
                                                         BlockVectorType const & src) const
{
  auto type = this->param.preconditioner_coupled;

  if(type == PreconditionerCoupled::BlockDiagonal)
  {
    /*                        / A^{-1}   0    \   / A^{-1}  0 \   / I      0    \
     *   -> P_diagonal^{-1} = |               | = |           | * |             |
     *                        \   0   -S^{-1} /   \   0     I /   \ 0   -S^{-1} /
     */

    /*
     *         / I      0    \
     *  temp = |             | * src
     *         \ 0   -S^{-1} /
     */

    // apply preconditioner for pressure/Schur-complement block
    apply_preconditioner_pressure_block(dst.block(1), src.block(1));

    /*
     *        / A^{-1}  0 \
     *  dst = |           | * temp
     *        \   0     I /
     */

    // apply preconditioner for velocity/momentum block
    apply_preconditioner_velocity_block(dst.block(0), src.block(0));
  }
  else if(type == PreconditionerCoupled::BlockTriangular)
  {
    /*
     *                         / A^{-1}  0 \   / I  B^{T} \   / I      0    \
     *  -> P_triangular^{-1} = |           | * |          | * |             |
     *                         \   0     I /   \ 0   -I   /   \ 0   -S^{-1} /
     */

    /*
     *        / I      0    \
     *  dst = |             | * src
     *        \ 0   -S^{-1} /
     */

    // For the velocity block simply copy data from src to dst.
    dst.block(0) = src.block(0);
    // Apply preconditioner for pressure/Schur-complement block.
    apply_preconditioner_pressure_block(dst.block(1), src.block(1));

    /*
     *        / I  B^{T} \
     *  dst = |          | * dst
     *        \ 0   -I   /
     */

    // Apply gradient operator and add to dst vector.
    this->gradient_operator.apply(vec_tmp_velocity, dst.block(1));
    this->zero_velocity_dirichlet_normal_values(vec_tmp_velocity);
    dst.block(0).add(this->scaling_factor_continuity, vec_tmp_velocity);
    dst.block(1) *= -1.0;

    /*
     *        / A^{-1}  0 \
     *  dst = |           | * dst
     *        \   0     I /
     */

    // Copy data from dst.block(0) to vec_tmp_velocity before
    // applying the preconditioner for the velocity block.
    vec_tmp_velocity = dst.block(0);
    // Apply preconditioner for velocity/momentum block.
    apply_preconditioner_velocity_block(dst.block(0), vec_tmp_velocity);
  }
  else if(type == PreconditionerCoupled::BlockTriangularFactorization)
  {
    /*
     *                          / I  - A^{-1} B^{T} \   / I      0    \   / I   0 \   / A^{-1} 0 \
     *  -> P_tria-factor^{-1} = |                   | * |             | * |       | * |          |
     *                          \ 0          I      /   \ 0   -S^{-1} /   \ B  -I /   \   0    I /
     */

    /*
     *        / A^{-1}  0 \
     *  dst = |           | * src
     *        \   0     I /
     */

    // for the pressure block simply copy data from src to dst
    dst.block(1) = src.block(1);
    // apply preconditioner for velocity/momentum block
    apply_preconditioner_velocity_block(dst.block(0), src.block(0));

    /*
     *        / I   0 \
     *  dst = |       | * dst
     *        \ B  -I /
     */

    // dst.block(1) = B*dst.block(0) - dst.block(1)
    //              = -1.0 * (dst.block(1) + (-B) * dst.block(0));
    // I. dst.block(1) += (-B) * dst.block(0);
    // Note that B represents NEGATIVE divergence operator, i.e.,
    // applying -B is equal to applying the divergence operator
    this->divergence_operator.apply(vec_tmp_pressure, dst.block(0));
    dst.block(1).add(this->scaling_factor_continuity, vec_tmp_pressure);
    // II. dst.block(1) = -dst.block(1);
    dst.block(1) *= -1.0;

    /*
     *        / I      0    \
     *  dst = |             | * dst
     *        \ 0   -S^{-1} /
     */

    // Copy data from dst.block(1) to vec_tmp_pressure before
    // applying the preconditioner for the pressure block.
    vec_tmp_pressure = dst.block(1);
    // Apply preconditioner for pressure/Schur-complement block
    apply_preconditioner_pressure_block(dst.block(1), vec_tmp_pressure);

    /*
     *        / I  - A^{-1} B^{T} \
     *  dst = |                   | * dst
     *        \ 0          I      /
     */

    // vec_tmp_velocity = B^{T} * dst(1)
    this->gradient_operator.apply(vec_tmp_velocity, dst.block(1));

    // scaling factor continuity
    vec_tmp_velocity *= this->scaling_factor_continuity;
    this->zero_velocity_dirichlet_normal_values(vec_tmp_velocity);

    // vec_tmp_velocity_2 = A^{-1} * vec_tmp_velocity
    apply_preconditioner_velocity_block(vec_tmp_velocity_2, vec_tmp_velocity);

    // dst(0) = dst(0) - vec_tmp_velocity_2
    dst.block(0).add(-1.0, vec_tmp_velocity_2);
  }
  else
  {
    AssertThrow(false, dealii::ExcNotImplemented());
  }

  // HDIV: The rows of the normal velocity DoFs on Dirichlet boundaries are
  // identity rows, which the preconditioner inverts exactly.
  this->copy_velocity_dirichlet_normal_values(dst.block(0), src.block(0));
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::apply_preconditioner_velocity_block(VectorType &       dst,
                                                                  VectorType const & src) const
{
  dealii::Timer timer;
  if(print_coupled_timings)
    timer.restart();

  auto type = this->param.preconditioner_velocity_block;

  if(type == MomentumPreconditioner::None)
  {
    dst = src;
  }
  else if(type == MomentumPreconditioner::PointJacobi or
          type == MomentumPreconditioner::BlockJacobi)
  {
    if(woodbury_preconditioner_momentum != nullptr)
      woodbury_preconditioner_momentum->vmult(dst, src);
    else
      preconditioner_momentum->vmult(dst, src);
  }
  else if(type == MomentumPreconditioner::InverseMassMatrix)
  {
    if(woodbury_preconditioner_momentum != nullptr)
    {
      woodbury_preconditioner_momentum->vmult(dst, src);
    }
    else
    {
      // use the inverse mass operator as an approximation to the momentum block
      preconditioner_momentum->vmult(dst, src);
      dst *= 1. / this->momentum_operator.get_scaling_factor_mass_operator();
    }
  }
  else if(type == MomentumPreconditioner::Multigrid)
  {
    if(this->param.iterative_solve_of_velocity_block == false)
    {
      // perform one multigrid V-cylce
      if(woodbury_preconditioner_momentum != nullptr)
        woodbury_preconditioner_momentum->vmult(dst, src);
      else
        preconditioner_momentum->vmult(dst, src);
    }
    else // iterative_solve_of_velocity_block == true
    {
      // check correctness of multigrid V-cycle

      // clang-format off
      /*
      typedef MultigridPreconditioner<dim, degree_u, Number, MultigridNumber> MULTIGRID;

      std::shared_ptr<MULTIGRID> preconditioner =
      std::dynamic_pointer_cast<MULTIGRID>(preconditioner_momentum);

      CheckMultigrid<dim, Number, MomentumOperator<dim, degree_u, Number>, MULTIGRID>
        check_multigrid(this->momentum_operator,preconditioner);

      check_multigrid.check();
      */
      // clang-format on

      // iteratively solve momentum equation up to given tolerance
      dst = 0.0;
      this->copy_velocity_dirichlet_normal_values(dst, src);
      // Note that the preconditioner is not updated here since it has
      // already been updated in the function update_block_preconditioner().
      unsigned int const iterations = solver_velocity_block->solve(dst, src);

      // output
      bool const print_iterations = false;
      if(print_iterations)
      {
        dealii::ConditionalOStream pcout(std::cout,
                                         dealii::Utilities::MPI::this_mpi_process(this->mpi_comm) ==
                                           0);
        pcout << "Number of iterations for inner solver = " << iterations << std::endl;
      }
    }
  }
  else
  {
    AssertThrow(false, dealii::ExcNotImplemented());
  }

  if(print_coupled_timings)
  {
    time_vel_prec += timer.wall_time();
    ++n_vel_prec;
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::apply_preconditioner_pressure_block(VectorType &       dst,
                                                                  VectorType const & src) const
{
  dealii::Timer timer;
  if(print_coupled_timings)
    timer.restart();

  auto type = this->param.preconditioner_pressure_block;

  if(type == SchurComplementPreconditioner::None)
  {
    // No preconditioner for Schur-complement block
    dst = src;
  }
  else if(type == SchurComplementPreconditioner::InverseMassMatrix)
  {
    // - S^{-1} = (nu + gamma) M_p^{-1} (constant weighting)
    //          or (1 + gamma) M_p(1/nu)^{-1} (viscosity weighting)
    inverse_mass_preconditioner_schur_complement->vmult(dst, src);
    if(this->param.viscosity_is_variable())
    {
      // Variable viscosity is accounted for in mass operator.
      if(this->param.grad_div_weighting == GradDivWeighting::Viscosity and
         not mass_operator_grad_div)
        dst *= 1.0 + this->param.grad_div_coefficient;
      else
        add_grad_div_part_schur_complement(dst, src);
    }
    else
    {
      double const scale = (this->param.grad_div_weighting == GradDivWeighting::Viscosity) ?
                             this->param.viscosity * (1.0 + this->param.grad_div_coefficient) :
                             (this->param.viscosity + this->param.grad_div_coefficient);
      dst *= scale;
    }
  }
  else if(type == SchurComplementPreconditioner::BFBT)
  {
    // -S^{-1} = (B C^{-1} B^T)^{-1} (B C^{-1} A C^{-1} B^T) (B C^{-1} B^T)^{-1}
    bfbt_preconditioner_schur_complement->vmult(dst, src);
  }
  else if(type == SchurComplementPreconditioner::LaplaceOperator)
  {
    // -S^{-1} = 1/dt  (-L)^{-1}
    apply_inverse_negative_laplace_operator(dst, src);
    dst *= this->momentum_operator.get_scaling_factor_mass_operator();
  }
  else if(type == SchurComplementPreconditioner::CahouetChabard)
  {
    // - S^{-1} = nu M_p^{-1} + 1/dt (-L)^{-1}

    // I. 1/dt (-L)^{-1}
    apply_inverse_negative_laplace_operator(dst, src);
    dst *= this->momentum_operator.get_scaling_factor_mass_operator();

    // II. M_p^{-1}, apply inverse pressure mass operator to src-vector and store the result in a
    // temporary vector
    inverse_mass_preconditioner_schur_complement->vmult(tmp_scp_pressure, src);

    // III. add temporary vector scaled by viscosity (+ grad-div coefficient)
    if(this->param.viscosity_is_variable())
    {
      // Variable viscosity is accounted for in mass operator.
      if(this->param.grad_div_weighting == GradDivWeighting::Viscosity and
         not mass_operator_grad_div)
      {
        dst.add(1.0 + this->param.grad_div_coefficient, tmp_scp_pressure);
      }
      else
      {
        dst += tmp_scp_pressure;
        add_grad_div_part_schur_complement(dst, src);
      }
    }
    else
    {
      double const scale = (this->param.grad_div_weighting == GradDivWeighting::Viscosity) ?
                             this->param.viscosity * (1.0 + this->param.grad_div_coefficient) :
                             (this->param.viscosity + this->param.grad_div_coefficient);
      dst.add(scale, tmp_scp_pressure);
    }
  }
  else if(type == SchurComplementPreconditioner::PressureConvectionDiffusion)
  {
    if(not this->param.viscosity_is_variable())
    {
      // Constant viscosity (KLW ordering): -S^{-1} = M_p^{-1} A_p (-L)^{-1}

      // I. inverse, negative Laplace operator (-L)^{-1}
      apply_inverse_negative_laplace_operator(tmp_scp_pressure, src);

      // II. pressure convection-diffusion operator A_p
      if(this->unsteady_problem_has_to_be_solved())
      {
        pressure_conv_diff_operator->set_scaling_factor_mass_operator(
          this->momentum_operator.get_scaling_factor_mass_operator());
      }

      if(this->param.non_explicit_convective_problem())
      {
        pressure_conv_diff_operator->set_velocity_ptr(this->convective_kernel->get_velocity());
      }

      pressure_conv_diff_operator->apply(dst, tmp_scp_pressure);

      // III. inverse pressure mass operator M_p^{-1}
      inverse_mass_preconditioner_schur_complement->vmult(dst, dst);
    }
    else
    {
      // Variable viscosity PCD:
      //   KLW ordering (default):
      //     -S^{-1} = M_p(1/nu)^{-1} + M_p^{-1} (g0/dt M_p + C_p) (-L)^{-1}
      //   Reverse ordering (Bootland et al. 2019):
      //     -S^{-1} = M_p(1/nu)^{-1} + (-L)^{-1} (g0/dt M_p + C_p) M_p^{-1}
      inverse_mass_preconditioner_schur_complement->vmult(dst, src);

      if(this->unsteady_problem_has_to_be_solved() or this->param.non_explicit_convective_problem())
      {
        if(this->unsteady_problem_has_to_be_solved())
        {
          pressure_conv_diff_operator->set_scaling_factor_mass_operator(
            this->momentum_operator.get_scaling_factor_mass_operator());
        }

        if(this->param.non_explicit_convective_problem())
        {
          pressure_conv_diff_operator->set_velocity_ptr(this->convective_kernel->get_velocity());
        }

        if(not this->param.pcd_reverse_ordering)
        {
          apply_inverse_negative_laplace_operator(tmp_scp_pressure, src);
          pressure_conv_diff_operator->apply(tmp_scp_grad_div, tmp_scp_pressure);
          inverse_mass_preconditioner_grad_div->vmult(tmp_scp_grad_div, tmp_scp_grad_div);
          dst += tmp_scp_grad_div;
        }
        else
        {
          inverse_mass_preconditioner_grad_div->vmult(tmp_scp_grad_div, src);
          pressure_conv_diff_operator->apply(tmp_scp_pressure, tmp_scp_grad_div);
          apply_inverse_negative_laplace_operator(tmp_scp_grad_div, tmp_scp_pressure);
          dst += tmp_scp_grad_div;
        }
      }
    }
  }
  else
  {
    AssertThrow(false, dealii::ExcNotImplemented());
  }

  // scaling_factor_continuity: Since the Schur complement includes both the velocity divergence
  // and the pressure gradient operators as factors, we have to scale by
  // 1/(scaling_factor*scaling_factor) when applying (an approximation of) the inverse Schur
  // complement.
  double inverse_scaling_factor = 1.0 / scaling_factor_continuity;
  dst *= inverse_scaling_factor * inverse_scaling_factor;

  if(print_coupled_timings)
  {
    time_pres_prec += timer.wall_time();
    ++n_pres_prec;
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::add_grad_div_part_schur_complement(VectorType &       dst,
                                                                 VectorType const & src) const
{
  if(this->param.grad_div_coefficient > 0.0)
  {
    // gamma M_p^{-1} with constant coefficient, since the inverse mass operator
    // of the Schur complement contains the variable viscosity
    inverse_mass_preconditioner_grad_div->vmult(tmp_scp_grad_div, src);
    if(mass_operator_grad_div)
    {
      // gamma (nu div u, div v) = gamma B^T M_p^{-1} M_p(nu) M_p^{-1} B for
      // H(div) velocities: gamma M_p^{-1} M_p(nu) M_p^{-1}
      mass_operator_grad_div->apply(tmp_scp_grad_div_2, tmp_scp_grad_div);
      inverse_mass_preconditioner_grad_div->vmult(tmp_scp_grad_div, tmp_scp_grad_div_2);
    }
    dst.add(this->param.grad_div_coefficient, tmp_scp_grad_div);
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::add_grad_div_augmentation(VectorType &       dst,
                                                        VectorType const & continuity_row) const
{
  // continuity_row = s (B u - b) with B = -D (D: divergence operator). The
  // homogeneous part of the gradient operator is B^T.
  inverse_mass_augmentation.apply(augmentation_pressure_2, continuity_row);
  this->gradient_operator.apply(augmentation_velocity, augmentation_pressure_2);
  // HDIV: keep the identity rows of the normal velocity DoFs on Dirichlet
  // boundaries
  this->zero_velocity_dirichlet_normal_values(augmentation_velocity);
  double const gamma_eff = (this->param.grad_div_weighting == GradDivWeighting::Viscosity and
                            not this->param.viscosity_is_variable()) ?
                             this->param.grad_div_coefficient * this->param.viscosity :
                             this->param.grad_div_coefficient;
  dst.add(gamma_eff / scaling_factor_continuity, augmentation_velocity);
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::apply_inverse_negative_laplace_operator(VectorType &       dst,
                                                                      VectorType const & src) const
{
  if(this->param.iterative_solve_of_pressure_block == false)
  {
    // perform one multigrid V-cycle in order to approximately invert the negative Laplace
    // operator (classical or compatible)
    multigrid_preconditioner_schur_complement->vmult(dst, src);
  }
  else // iterative_solve_of_pressure_block == true
  {
    // solve a linear system of equations related to the negative Laplace operator to given
    // (relative) tolerance using an iterative method
    VectorType const * pointer_to_src = &src;

    // manipulate src-vector if operator is singular
    VectorType vector_zero_mean;
    if(laplace_operator->operator_is_singular())
    {
      vector_zero_mean = src;
      dealii::VectorTools::subtract_mean_value(vector_zero_mean);
      pointer_to_src = &vector_zero_mean;
    }

    dst = 0.0;

    // Note that the preconditioner is not updated here since it has
    // already been updated in the function update_block_preconditioner().
    solver_pressure_block->solve(dst, *pointer_to_src);
  }

  if(this->reduced_order_port_operators.is_momentum_coupling_active() and
     laplace_operator != nullptr and this->unsteady_problem_has_to_be_solved())
  {
    double const mass_scale =
      static_cast<double>(this->momentum_operator.get_scaling_factor_mass_operator());
    if(mass_scale > 0.0)
    {
      double const             dt_over_g0 = 1.0 / mass_scale;
      unsigned long long const g_gen = this->reduced_order_port_operators.get_geometry_generation();
      unsigned long long const i_gen =
        this->reduced_order_port_operators.get_impedance_generation();
      bool const geom_changed = (g_gen != schur_port_geom_gen);
      if(geom_changed)
      {
        laplace_operator->update_penalty_parameter();
        schur_port_basis_dirty = true;
        schur_port_core_dirty  = true;
        schur_port_geom_gen    = g_gen;
      }
      if(geom_changed or i_gen != schur_port_imp_gen or
         std::abs(dt_over_g0 - schur_port_dt_over_g0) > 1.e-15)
      {
        this->reduced_order_port_operators.prepare_homogeneous_ppe_impedance(*laplace_operator,
                                                                             dt_over_g0,
                                                                             schur_port_m_wk_cache);
        schur_port_core_dirty = true;
        schur_port_imp_gen    = i_gen;
        schur_port_dt_over_g0 = dt_over_g0;
      }

      auto apply_base_inv = [this](VectorType & out, VectorType const & rhs_in) {
        if(not this->param.iterative_solve_of_pressure_block)
        {
          multigrid_preconditioner_schur_complement->vmult(out, rhs_in);
        }
        else
        {
          VectorType const * ptr = &rhs_in;
          VectorType         zmean;
          if(laplace_operator->operator_is_singular())
          {
            zmean = rhs_in;
            dealii::VectorTools::subtract_mean_value(zmean);
            ptr = &zmean;
          }
          out = 0.0;
          solver_pressure_block->solve(out, *ptr);
        }
      };

      this->reduced_order_port_operators.apply_approximate_ppe_woodbury_correction(
        dst,
        *laplace_operator,
        apply_base_inv,
        schur_port_m_wk_cache,
        schur_port_psi_cache,
        schur_port_woodbury_core,
        schur_port_basis_dirty,
        schur_port_core_dirty);
    }
  }
}

template<int dim, typename Number>
void
OperatorCoupled<dim, Number>::set_jfnk_probe_mode(bool const            active,
                                                  double const          probe_rel_tol,
                                                  double const          probe_abs_tol,
                                                  RelTolReference const probe_rel_tol_ref,
                                                  bool const            allow_relaxation) const
{
  bool const was_active = this->probe_mode_active;
  bool const has_newton = (newton_solver.get() != nullptr);

  bool const has_implicit_ports = this->reduced_order_port_operators.has_implicit_coupling();
  bool const effective_relax    = allow_relaxation and not has_implicit_ports;

  double const effective_newton_rel_tol =
    effective_relax ? (this->param.nonlinear_viscous_problem() ? std::max(probe_rel_tol, 1.e-4) :
                                                                 std::max(probe_rel_tol, 1.e-8)) :
                      probe_rel_tol;

  auto const combine_rel_tol = [effective_relax, has_implicit_ports](double const saved_tol,
                                                                     double const target_tol) {
    if(effective_relax)
      return std::max(saved_tol, target_tol);
    double const tight_target = has_implicit_ports ? std::min(target_tol, 1.e-7) : target_tol;
    return std::min(saved_tol, tight_target);
  };

  auto const combine_abs_tol = [effective_relax, probe_rel_tol_ref](double const saved_tol,
                                                                    double const target_tol) {
    if(target_tol <= 0.0)
      return saved_tol;
    if(effective_relax and probe_rel_tol_ref != RelTolReference::InitialResidual)
      return std::max(saved_tol, target_tol);
    double const combined = std::min(saved_tol, target_tol);
    return probe_rel_tol_ref == RelTolReference::InitialResidual ? std::max(combined, 1.e-15) :
                                                                   combined;
  };

  if(linear_solver.get() != nullptr)
  {
    if(active)
    {
      if(not was_active)
        saved_coupled_linear_solver_data = linear_solver->get_solver_data();
      SolverData probe = saved_coupled_linear_solver_data;
      probe.abs_tol    = combine_abs_tol(saved_coupled_linear_solver_data.abs_tol, probe_abs_tol);
      if(has_newton)
      {
        double const target_lin_rel = allow_relaxation ?
                                        std::max(1.e-4, 0.1 * effective_newton_rel_tol) :
                                        0.1 * effective_newton_rel_tol;
        probe.rel_tol = combine_rel_tol(saved_coupled_linear_solver_data.rel_tol, target_lin_rel);
      }
      else
      {
        probe.rel_tol = combine_rel_tol(saved_coupled_linear_solver_data.rel_tol, probe_rel_tol);
        probe.rel_tol_reference = probe_rel_tol_ref;
      }
      linear_solver->set_solver_data(probe);
    }
    else if(was_active)
    {
      linear_solver->set_solver_data(saved_coupled_linear_solver_data);
    }
  }

  if(has_newton)
  {
    if(active)
    {
      if(not was_active)
        saved_coupled_newton_solver_data = newton_solver->get_solver_data();
      Newton::SolverData probe = saved_coupled_newton_solver_data;
      if(this->param.nonlinear_viscous_problem() or allow_relaxation)
      {
        probe.abs_tol = combine_abs_tol(saved_coupled_newton_solver_data.abs_tol, probe_abs_tol);
      }
      probe.rel_tol =
        combine_rel_tol(saved_coupled_newton_solver_data.rel_tol, effective_newton_rel_tol);
      newton_solver->set_solver_data(probe);
    }
    else if(was_active)
    {
      newton_solver->set_solver_data(saved_coupled_newton_solver_data);
    }
  }

  this->probe_mode_active = active;
  Base::set_jfnk_probe_mode(
    active, probe_rel_tol, probe_abs_tol, probe_rel_tol_ref, allow_relaxation);
}


template class OperatorCoupled<2, float>;
template class OperatorCoupled<2, double>;

template class OperatorCoupled<3, float>;
template class OperatorCoupled<3, double>;

} // namespace IncNS
} // namespace ExaDG
