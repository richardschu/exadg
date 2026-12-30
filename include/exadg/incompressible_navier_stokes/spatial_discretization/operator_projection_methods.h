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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATOR_PROJECTION_METHODS_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATOR_PROJECTION_METHODS_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/preconditioners/multigrid_preconditioner_momentum.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/spatial_operator_base.h>
#include <exadg/operators/inverse_mass_operator.h>
#include <exadg/operators/mass_operator.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/newton_solver.h>
#include <exadg/solvers_and_preconditioners/preconditioners/block_jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/inverse_mass_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>

namespace ExaDG
{
namespace IncNS
{
// forward declaration
template<int dim, typename Number>
class OperatorProjectionMethods;

template<int dim, typename Number>
class NonlinearMomentumOperator
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef OperatorProjectionMethods<dim, Number> PDEOperator;

public:
  NonlinearMomentumOperator()
    : pde_operator(nullptr), rhs_vector(nullptr), time(0.0), scaling_factor_mass(1.0)
  {
  }

  void
  initialize(PDEOperator const & pde_operator)
  {
    this->pde_operator = &pde_operator;
  }

  void
  update(VectorType const & rhs_vector, double const & time, double const & scaling_factor)
  {
    this->rhs_vector          = &rhs_vector;
    this->time                = time;
    this->scaling_factor_mass = scaling_factor;
  }

  /*
   * The implementation of the Newton solver requires a function called
   * 'evaluate_residual'.
   */
  void
  evaluate_residual(VectorType & dst, VectorType const & src)
  {
    pde_operator->evaluate_nonlinear_residual(dst, src, rhs_vector, time, scaling_factor_mass);
  }

private:
  PDEOperator const * pde_operator;

  VectorType const * rhs_vector;
  double             time;
  double             scaling_factor_mass;
};

/*
 * Base class for projection-type incompressible Navier-Stokes solvers such as the high-order dual
 * splitting (velocity-correction) scheme or pressure correction schemes.
 */
template<int dim, typename Number>
class OperatorProjectionMethods : public SpatialOperatorBase<dim, Number>
{
protected:
  typedef SpatialOperatorBase<dim, Number> Base;

  typedef typename Base::VectorType       VectorType;
  typedef typename Base::MultigridPoisson MultigridPoisson;

  typedef OperatorProjectionMethods<dim, Number> This;

  typedef typename Base::scalar scalar;
  typedef typename Base::vector vector;
  typedef typename Base::tensor tensor;

  typedef typename Base::Range Range;

  typedef typename Base::FaceIntegratorU FaceIntegratorU;
  typedef typename Base::FaceIntegratorP FaceIntegratorP;

public:
  /*
   * Constructor.
   */
  OperatorProjectionMethods(
    std::shared_ptr<Grid<dim> const>                      grid,
    std::shared_ptr<dealii::Mapping<dim> const>           mapping,
    std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
    std::shared_ptr<BoundaryDescriptor<dim> const>        boundary_descriptor,
    std::shared_ptr<FieldFunctions<dim> const>            field_functions,
    Parameters const &                                    parameters,
    std::string const &                                   field,
    MPI_Comm const &                                      mpi_comm);

  /*
   * Destructor.
   */
  virtual ~OperatorProjectionMethods();

protected:
  void
  reset_for_amr() override;

  /*
   * Calls setup() function of base class and additionally initializes the pressure Poisson operator
   * needed for projection-type methods.
   */
  void
  setup_derived() override;

  void
  setup_preconditioners_and_solvers() override;

public:
  void
  update_after_grid_motion(bool const update_matrix_free) override;

  void
  update_immersed_obstacle(double const time, double const scaling_factor_mass) override;

  /*
   * Multiply a boundary term of the pressure Poisson equation, which depends on the extrapolated
   * velocity, by the coefficient of the Laplace operator due to the penalty term of an obstacle.
   * The term is set to zero in cells with seed points, since derivatives of the velocity between
   * the points are not meaningful.
   */
  void
  scale_ppe_boundary_term_by_immersed_obstacle_coefficient(VectorType & vector) const;

  /*
   * Pressure Poisson equation: This function evaluates the inhomogeneous parts of boundary face
   * integrals of the negative Laplace operator and adds the result to the dst-vector.
   */
  void
  do_rhs_ppe_laplace_add(VectorType & dst, double const & time) const;

  /*
   * Pressure Poisson equation: This function adds the inhomogeneous parts of
   * the boundary face integrals of the negative Laplace operator for the normal
   * viscous stress n . (2 nu eps(u)) n (divergence formulation) or
   * nu n . grad(u) n (Laplace formulation) as additional Dirichlet data on
   * pressure Dirichlet boundaries, see
   * Parameters::pressure_dirichlet_bc_with_viscous_stress. The viscosity is
   * given in the velocity scalar field.
   */
  void
  rhs_ppe_laplace_add_viscous_stress(VectorType &       dst,
                                     VectorType const & velocity,
                                     VectorType const & viscosity) const;

  /*
   * This function solves the pressure Poisson equation and returns the number of iterations.
   */
  unsigned int
  do_solve_pressure(VectorType &       dst,
                    VectorType const & src,
                    bool const         update_preconditioner) const;

  /*
   * This function applies the projection operator (used for throughput measurements).
   */
  void
  apply_projection_operator(VectorType & dst, VectorType const & src) const;

  /*
   * This function applies the Laplace operator (used for throughput measurements).
   */
  void
  apply_laplace_operator(VectorType & dst, VectorType const & src) const;

  void
  update_pressure_poisson_preconditioner(bool const update_preconditioner) const;

  void
  apply_pressure_poisson_preconditioner(VectorType & dst, VectorType const & src) const;

  void
  prepare_implicit_port_ppe_step(VectorType const & r_proj_base,
                                 double const       dt_over_gamma0,
                                 bool const         use_penalized_projection = false) const;

  unsigned int
  do_solve_pressure_with_implicit_ports(VectorType &       dst,
                                        VectorType const & src,
                                        bool const         update_preconditioner) const;

  void
  apply_monolithic_ppe_operator_with_ports(VectorType & dst, VectorType const & src) const;

  void
  apply_monolithic_ppe_preconditioner_with_ports(VectorType &       dst,
                                                 VectorType const & src,
                                                 bool const         include_ports = true) const;

  void
  update_implicit_ports_from_ppe_solution(VectorType const & phi) const;

  void
  apply_harmonic_port_pressure_shift(VectorType &                pressure,
                                     std::vector<double> const & delta_gp) const;

  /*
   * Correction of the divergence error of the splitting schemes. The steps after the
   * pressure step and the discrete Laplace operator, which is not identical to the
   * divergence of the discrete gradient, cause a divergence of the final velocity
   * proportional to the time step size. This function is called at the end of a time
   * step and adds a part of the divergence of the final velocity to the correction. With
   * the correction on the right-hand side of the next pressure Poisson equation, the
   * divergence is of second order in time for smooth solutions. The correction is a
   * function in the pressure space,
   *
   *   c += factor * (gamma0/dt - nu * laplace) div(u) ,
   *
   * and does not depend on the current time step size, which may change. The second term
   * is needed where the viscous term dominates, e.g. in small cells at re-entrant corners.
   * For a variable viscosity, nu is the constant Parameters::viscosity. The flow rates
   * used for the reduced-order models are updated as well, see
   * ReducedOrderPortOperators::update_flow_rate_divergence().
   */
  void
  update_divergence_correction(VectorType &       divergence_correction,
                               VectorType const & velocity,
                               double const       time,
                               double const       gamma0_over_dt) const;

  /*
   * Computes the correction for a factor of one, and this function tested with the shape functions
   * of the pressure, i.e., the change of the right-hand side of the pressure Poisson equation
   * except for the sign.
   */
  void
  compute_divergence_correction(VectorType &       correction,
                                VectorType &       rhs,
                                VectorType const & velocity,
                                double const       time,
                                double const       gamma0_over_dt) const;

  void
  rhs_ppe_divergence_correction_add(VectorType &       dst,
                                    VectorType const & divergence_correction) const;

  void
  set_jfnk_probe_mode(bool const            active,
                      double const          probe_rel_tol,
                      double const          probe_abs_tol     = 1.e-13,
                      RelTolReference const probe_rel_tol_ref = RelTolReference::InitialResidual,
                      bool const            allow_relaxation  = false) const override;

  MultigridDiagnosticInfo
  get_pressure_multigrid_diagnostic_info() const override
  {
    return (preconditioner_pressure_poisson.get() != nullptr) ?
             preconditioner_pressure_poisson->get_multigrid_diagnostic_info() :
             MultigridDiagnosticInfo{};
  }

  /*
   * Momentum step:
   */

  /*
   * Momentum step is a linear system of equations
   */
  unsigned int
  solve_linear_momentum_equation(VectorType &       solution,
                                 VectorType const & rhs,
                                 VectorType const & transport_velocity,
                                 bool const &       update_preconditioner,
                                 double const &     scaling_factor_mass);

  /*
   * This function applies the operator of the linear momentum equation solved in
   * `solve_linear_momentum_equation()`, e.g., to compute an initial guess for that solver.
   */
  void
  apply_linear_momentum_operator(VectorType &       dst,
                                 VectorType const & src,
                                 VectorType const & transport_velocity,
                                 double const &     scaling_factor_mass);

  /*
   * This function evaluates the rhs-contribution of the viscous term and adds the result to the
   * dst-vector.
   */
  void
  rhs_add_viscous_term(VectorType & dst, double const time) const;

  /*
   * Penalty parameters of the momentum operator, see
   * Parameters::apply_penalty_terms_in_postprocessing_step.
   */
  void
  update_penalty_terms_momentum_step(VectorType const & velocity);

  /*
   * This function evaluates the rhs-contribution of the convective term and adds the result to the
   * dst-vector. This functions is only used for a "linearly implicit formulation" of the convective
   * term.
   */
  void
  rhs_add_convective_term(VectorType &       dst,
                          VectorType const & transport_velocity,
                          double const       time) const;

  /*
   * Momentum step is a non-linear system of equations
   */
  std::tuple<unsigned int, unsigned int>
  solve_nonlinear_momentum_equation(VectorType &       dst,
                                    VectorType const & rhs_vector,
                                    double const &     time,
                                    bool const &       update_preconditioner,
                                    double const &     scaling_factor_mass);

  /*
   * This function evaluates the linearized residual.
   */
  void
  evaluate_linearized_residual(VectorType &       dst,
                               VectorType const & src,
                               VectorType const & transport_velocity,
                               VectorType const * rhs_vector,
                               double const &     time,
                               double const &     scaling_factor_mass);

  /*
   * This function evaluates the nonlinear residual.
   */
  void
  evaluate_nonlinear_residual(VectorType &       dst,
                              VectorType const & src,
                              VectorType const * rhs_vector,
                              double const &     time,
                              double const &     scaling_factor_mass) const;

  /*
   * Fill a DoF vector with velocity Dirichlet values on Dirichlet boundaries.
   *
   * Note that this function only works for nodal elements whose nodes match
   * the quadrature formula used in this function: a dealii::FE_DGQ element
   * with Gauss-Lobatto points on hypercubes, and a dealii::FE_SimplexDGP
   * element with its support points on simplices. Otherwise, the values
   * injected by this function into the DoF vector are not the degrees of
   * freedom of the underlying finite element space.
   */
  void
  interpolate_velocity_dirichlet_bc(VectorType & dst, double const & time) const;

  // rhs pressure Poisson equation: Neumann BC numerical time derivative term
  void
  rhs_ppe_nbc_numerical_time_derivative_add(VectorType & dst, VectorType const & src) const;

protected:
  // Pressure Poisson equation (operator, preconditioner, solver).
  Poisson::LaplaceOperator<dim, Number, 1> laplace_operator;

  std::shared_ptr<PreconditionerBase<Number>> preconditioner_pressure_poisson;

  std::shared_ptr<Krylov::SolverBase<VectorType>> pressure_poisson_solver;

  // operators on the device (GPU), only used for Device::GPU
  std::shared_ptr<Portable::OperatorBase<Number>> laplace_operator_device;
  std::shared_ptr<Portable::OperatorBase<Number>> momentum_operator_device;

  // scaling factor of the mass operator currently used by momentum_operator_device
  double scaling_factor_mass_device = 0.0;

  /*
   * Momentum equation.
   */

  // Nonlinear operator and solver
  NonlinearMomentumOperator<dim, Number> nonlinear_operator;

  std::shared_ptr<Newton::Solver<VectorType,
                                 NonlinearMomentumOperator<dim, Number>,
                                 MomentumOperator<dim, Number>,
                                 Krylov::SolverBase<VectorType>>>
    momentum_newton_solver;

  // linear solver (momentum_operator serves as linear operator)
  std::shared_ptr<PreconditionerBase<Number>>     momentum_preconditioner;
  std::shared_ptr<Krylov::SolverBase<VectorType>> momentum_linear_solver;

  // identity rows, see
  // SpatialOperatorBase::has_velocity_dirichlet_normal_rows()
  std::shared_ptr<OperatorWithIdentityRows<MomentumOperator<dim, Number>, VectorType>>
                                              momentum_operator_rows;
  std::shared_ptr<PreconditionerBase<Number>> momentum_preconditioner_rows;

  void
  setup_momentum_preconditioner();

  void
  setup_momentum_solver();

private:
  void
  initialize_laplace_operator();

  void
  cell_loop_empty(dealii::MatrixFree<dim, Number> const &,
                  VectorType &,
                  VectorType const &,
                  Range const &) const
  {
  }

  void
  face_loop_empty(dealii::MatrixFree<dim, Number> const &,
                  VectorType &,
                  VectorType const &,
                  Range const &) const
  {
  }

  void
  local_interpolate_velocity_dirichlet_bc_boundary_face(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           face_range) const;

  // dg_u/dt with numerical time derivative
  void
  local_rhs_ppe_nbc_numerical_time_derivative_add_boundary_face(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           face_range) const;

  /*
   * Setup functions called during setup of pressure Poisson solver.
   */
  void
  setup_preconditioner_pressure_poisson();

  void
  setup_solver_pressure_poisson();

  // see update_divergence_correction()
  InverseMassOperator<dim, 1, Number> inverse_mass_divergence_correction;
  MassOperator<dim, 1, Number>        mass_operator_divergence_correction;

  mutable bool               probe_mode_active = false;
  mutable SolverData         saved_ppe_solver_data;
  mutable SolverData         saved_momentum_linear_solver_data;
  mutable Newton::SolverData saved_momentum_newton_solver_data;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATOR_PROJECTION_METHODS_H_ \
        */
