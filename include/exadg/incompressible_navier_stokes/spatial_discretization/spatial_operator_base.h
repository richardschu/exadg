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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_SPATIAL_OPERATOR_BASE_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_SPATIAL_OPERATOR_BASE_H_

// deal.II
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>


// ExaDG
#include <exadg/grid/grid.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/calculators/streamfunction_calculator_rhs_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/generalized_newtonian_model.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/convective_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/divergence_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/grad_div_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/gradient_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_coefficient.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_inverse_mass.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/projection_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/reduced_order_port_operators.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/rhs_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/velocity_operators_single_precision.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/viscous_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/turbulence_model.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/viscosity_model_base.h>
#include <exadg/incompressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/incompressible_navier_stokes/user_interface/field_functions.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/operators/inverse_mass_operator.h>
#include <exadg/operators/mass_operator.h>
#include <exadg/operators/navier_stokes_calculators.h>
#include <exadg/operators/solution_transfer.h>
#include <exadg/poisson/preconditioners/multigrid_preconditioner.h>
#include <exadg/poisson/spatial_discretization/laplace_operator.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/utilities/identity_rows.h>
#include <exadg/time_integration/interpolate.h>

namespace ExaDG
{
namespace IncNS
{
namespace DeviceImplementation
{
template<int dim, typename Number>
class ImmersedObstaclePressureOperator;
}

template<int dim, typename Number>
class SpatialOperatorBase;

template<int dim, typename Number>
class SpatialOperatorBase : public dealii::EnableObserverPointer
{
protected:
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;

  typedef SpatialOperatorBase<dim, Number> This;

  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> tensor;

  typedef std::pair<unsigned int, unsigned int> Range;

  typedef FaceIntegrator<dim, dim, Number> FaceIntegratorU;
  typedef FaceIntegrator<dim, 1, Number>   FaceIntegratorP;

  typedef typename Poisson::MultigridPreconditioner<dim, Number, 1> MultigridPoisson;

public:
  /*
   * Constructor.
   */
  SpatialOperatorBase(std::shared_ptr<Grid<dim> const>                      grid,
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
  virtual ~SpatialOperatorBase(){};

  void
  fill_matrix_free_data(MatrixFreeData<dim, Number> & matrix_free_data) const;

  /**
   * Call this setup() function if the dealii::MatrixFree object can be set up by the present class.
   */
  void
  setup();

  /**
   * Call this setup() function if the dealii::MatrixFree object needs to be created outside this
   * class. The typical use case would be multiphysics-coupling with one MatrixFree object handed
   * over to several single-field solvers. Another typical use case is the use of an ALE
   * formulation.
   */
  void
  setup(std::shared_ptr<dealii::MatrixFree<dim, Number> const> matrix_free,
        std::shared_ptr<MatrixFreeData<dim, Number> const>     matrix_free_data,
        std::string const &                                    dof_index_temperature = "");

  void
  setup_after_coarsening_and_refinement();

  void
  prepare_coarsening_and_refinement(std::vector<VectorType *> & vectors_u,
                                    std::vector<VectorType *> & vectors_p) const;

  void
  interpolate_after_coarsening_and_refinement(std::vector<VectorType *> & vectors_u,
                                              std::vector<VectorType *> & vectors_p) const;

protected:
  virtual void
  reset_for_amr()
  {
  }
  /*
   * This function initializes operators, preconditioners, and solvers related to the solution of
   * (non-)linear systems of equation required for implicit formulations. It has to be extended
   * by derived classes if necessary.
   */
  virtual void
  setup_preconditioners_and_solvers()
  {
  }

private:
  /**
   * Additional setup to be done by derived classes.
   */
  virtual void
  setup_derived() = 0;

public:
  /*
   * Getters and setters.
   */
  dealii::MatrixFree<dim, Number> const &
  get_matrix_free() const;

  std::string
  get_dof_name_velocity() const;

  unsigned int
  get_dof_index_velocity() const;

  unsigned int
  get_dof_index_pressure() const;

  unsigned int
  get_quad_index_velocity_standard() const;

  unsigned int
  get_quad_index_pressure() const;

protected:
  unsigned int
  get_dof_index_velocity_scalar() const;

  unsigned int
  get_quad_index_velocity_overintegration() const;

  unsigned int
  get_quad_index_velocity_nodal_points() const;

  unsigned int
  get_quad_index_pressure_nodal_points() const;

  unsigned int
  get_quad_index_velocity_linearized() const;

public:
  std::shared_ptr<dealii::Mapping<dim> const>
  get_mapping() const;

  std::shared_ptr<Grid<dim> const>
  get_grid() const
  {
    return grid;
  }

  std::shared_ptr<MultigridMappings<dim, Number>> const &
  get_multigrid_mappings() const
  {
    return multigrid_mappings;
  }

  Parameters const &
  get_parameters() const
  {
    return param;
  }

  std::shared_ptr<BoundaryDescriptor<dim> const>
  get_boundary_descriptor() const
  {
    return boundary_descriptor;
  }

  std::shared_ptr<Poisson::BoundaryDescriptor<0, dim> const>
  get_boundary_descriptor_laplace() const
  {
    return boundary_descriptor_laplace;
  }

  /*
   * Returns whether implicitly coupled reduced-order models at the outlets are part of the
   * momentum equation. Otherwise, only the pressure step contains the models, and the momentum
   * equation uses the resulting pressures.
   */
  bool
  momentum_equation_contains_outlet_models() const
  {
    return reduced_order_port_operators.has_implicit_coupling() and
           (param.is_coupled_solver() or
            (param.temporal_discretization == TemporalDiscretization::BDFConsistentSplitting and
             not param.use_divergence_correction()));
  }

  ReducedOrderPortOperators<dim, Number> &
  get_reduced_order_port_operators()
  {
    return reduced_order_port_operators;
  }

  ReducedOrderPortOperators<dim, Number> const &
  get_reduced_order_port_operators() const
  {
    return reduced_order_port_operators;
  }

  virtual void
  set_jfnk_probe_mode(bool const            active,
                      double const          probe_rel_tol,
                      double const          probe_abs_tol     = 1.e-13,
                      RelTolReference const probe_rel_tol_ref = RelTolReference::InitialResidual,
                      bool const            allow_relaxation  = false) const;

  virtual MultigridDiagnosticInfo
  get_pressure_multigrid_diagnostic_info() const
  {
    return MultigridDiagnosticInfo{};
  }

  dealii::FiniteElement<dim> const &
  get_fe_u() const;

  dealii::FiniteElement<dim> const &
  get_fe_p() const;

  dealii::DoFHandler<dim> const &
  get_dof_handler_u() const;

  dealii::DoFHandler<dim> const &
  get_dof_handler_u_scalar() const;

  dealii::DoFHandler<dim> const &
  get_dof_handler_p() const;

  dealii::AffineConstraints<Number> const &
  get_constraint_p() const;

  dealii::AffineConstraints<Number> const &
  get_constraint_u() const;

  dealii::types::global_dof_index
  get_number_of_dofs() const;

  dealii::VectorizedArray<Number>
  get_viscosity_boundary_face(unsigned int const face, unsigned int const q) const;

  // Multiphysics coupling via "Cached" boundary conditions
  std::shared_ptr<ContainerInterfaceData<1, dim, double>>
  get_container_interface_data();

  void
  refresh_container_interface_data();

  void
  set_velocity_ptr(VectorType const & velocity) const;

  /*
   * Initialization of vectors.
   */
  void
  initialize_vector_velocity(VectorType & src) const;

  void
  initialize_vector_velocity_scalar(VectorType & src) const;

  void
  initialize_vector_pressure(VectorType & src) const;

  void
  initialize_block_vector_velocity_pressure(BlockVectorType & src) const;

  /*
   * Prescribe initial conditions using a specified analytical/initial solution function.
   */
  void
  prescribe_initial_conditions(VectorType & velocity,
                               VectorType & pressure,
                               double const time) const;

  /*
   * De-/serialization of the solution components.
   */
  void
  serialize_vectors(std::vector<VectorType const *> & vectors_velocity,
                    std::vector<VectorType const *> & vectors_pressure) const;

  void
  deserialize_vectors(std::vector<VectorType *> & vectors_velocity,
                      std::vector<VectorType *> & vectors_pressure);

  /*
   * Interpolate given functions to the corresponding vectors.
   */
  void
  interpolate_functions(VectorType &                                   velocity,
                        std::shared_ptr<dealii::Function<dim>> const & f_velocity,
                        VectorType &                                   pressure,
                        std::shared_ptr<dealii::Function<dim>> const & f_pressure,
                        double const                                   time) const;

  /*
   * Interpolate analytical solution functions.
   */
  void
  interpolate_analytical_solution(VectorType & velocity,
                                  VectorType & pressure,
                                  double const time) const;

  // FSI: coupling fluid -> structure
  // fills a DoF-vector (velocity) with values of traction on fluid-structure interface
  void
  interpolate_stress_bc(VectorType &       stress,
                        VectorType const & velocity,
                        VectorType const & pressure) const;

  // FSI: coupling fluid -> structure
  // Computes the force acting on the structure in the quadrature points of the
  // fluid--structure interface (`BoundaryTypeU::DirichletCached`) for the
  // quadrature index get_quad_index_velocity_standard(). The force in a point
  // is the traction given by the numerical fluxes of the momentum equation on
  // the boundary (viscous term, pressure, convective term and, if
  // `include_continuity_penalty` is true, the continuity penalty term), times
  // the integration weight JxW in the current (deformed) configuration of the
  // fluid mesh. The ordering of the points is that of the
  // ContainerInterfaceData of the DirichletCached boundary conditions. Only the
  // velocity part (all terms but the pressure) or the pressure part of the
  // force is computed if `velocity_part` or `pressure_part` is true.
  void
  compute_interface_force(std::vector<dealii::Tensor<1, dim, double>> & force,
                          VectorType const &                            velocity,
                          VectorType const &                            pressure,
                          bool const                                    velocity_part,
                          bool const                                    pressure_part,
                          bool const include_continuity_penalty = true) const;

  /*
   * Time step calculation.
   */

  /*
   * Calculate time step size according to maximum efficiency criterion
   */
  double
  calculate_time_step_max_efficiency(unsigned int const order_time_integrator) const;

  // global CFL criterion
  double
  calculate_time_step_cfl_global() const;

  // Calculate time step size according to local CFL criterion
  double
  calculate_time_step_cfl(VectorType const & velocity) const;

  // Calculate CFL numbers of cells
  void
  calculate_cfl_from_time_step(VectorType &       cfl,
                               VectorType const & velocity,
                               double const       time_step_size) const;

  /*
   * Returns characteristic element length for high-order elements / shape functions
   */
  double
  get_characteristic_element_length() const;

  /*
   * For certain setups and types of boundary conditions, the pressure field is only defined up to
   * an additive constant which originates from the fact that only the derivative of the pressure
   * appears in the incompressible Navier-Stokes equations. Examples of such a scenario are problems
   * where the velocity is prescribed on the whole boundary or periodic boundaries.
   */

  // This function can be used to query whether the pressure level is undefined.
  bool
  is_pressure_level_undefined() const;

  // This function adjust the pressure level, where different options are available to fix the
  // pressure level. The method selected by this function depends on the specified parameter.
  void
  adjust_pressure_level_if_undefined(VectorType & pressure, double const & time) const;

  /*
   *  Boussinesq approximation
   */
  void
  set_temperature(VectorType const & temperature);

  /*
   * Computation of derived quantities needed for postprocessing but some of them are also needed,
   * e.g., for special splitting-type time integration schemes.
   */

  // vorticity
  void
  compute_vorticity(VectorType & dst, VectorType const & src) const;

  // divergence
  void
  compute_divergence(VectorType & dst, VectorType const & src) const;

  // shear rate
  void
  compute_shear_rate(VectorType & dst, VectorType const & src) const;

  // velocity_magnitude
  void
  compute_velocity_magnitude(VectorType & dst, VectorType const & src) const;

  // vorticity_magnitude
  void
  compute_vorticity_magnitude(VectorType & dst, VectorType const & src) const;

  // streamfunction
  void
  compute_streamfunction(VectorType & dst, VectorType const & src) const;

  // Q criterion
  void
  compute_q_criterion(VectorType & dst, VectorType const & src) const;

  // get the current visosity field as vector
  void
  access_viscosity(VectorType & dst) const;

  /*
   * Operators.
   */

  // mass operator
  void
  apply_mass_operator(VectorType & dst, VectorType const & src) const;

  void
  apply_mass_operator_add(VectorType & dst, VectorType const & src) const;

  // Mass operator of the discrete time derivative in the momentum equation, integrated with the
  // quadrature rule of the operator on the left-hand side. On curved cells, different rules lead to
  // errors that increase for small time step sizes.
  void
  apply_mass_operator_momentum(VectorType & dst, VectorType const & src) const;

  void
  apply_mass_operator_momentum_add(VectorType & dst, VectorType const & src) const;

  // body force term
  void
  evaluate_add_body_force_term(VectorType & dst, double const time) const;

  /*
   * Penalty term r(u - u_s, v) of an obstacle that is not resolved by the mesh, see
   * Operators::ImmersedObstacleKernel. The functions do nothing if there is no obstacle. The state
   * of the obstacle is updated by update_immersed_obstacle(), which has to be called by all
   * processes. The factor of the mass term, gamma_0/dt, is needed for the pressure equation.
   */
  virtual void
  update_immersed_obstacle(double const time, double const scaling_factor_mass);

  bool
  has_immersed_obstacle() const;

  // dst += factor * r(src, v)
  void
  apply_immersed_obstacle_add(VectorType &       dst,
                              VectorType const & src,
                              double const       factor = 1.0) const;

  // dst += factor * r(u_s, v)
  void
  rhs_immersed_obstacle_add(VectorType & dst, double const factor = 1.0) const;

  /*
   * Splitting schemes: add the effect of the obstacle to an intermediate velocity u_hat, i.e.,
   * solve gamma_0/dt (u - u_hat, v) + r(u - u_s, v) = 0 for u.
   */
  void
  apply_immersed_obstacle_to_intermediate_velocity(VectorType & velocity) const;

  /*
   * dst += D (beta M^{-1} - (M + 1/alpha R)^{-1}) G src with the gradient operator G, the
   * divergence operator D, and the coefficient beta of the Laplace operator of the pressure. The
   * sum of both operators bounds -D (M + 1/alpha R)^{-1} G from above, which is needed for the
   * stability of projection methods. The Laplace operator alone, whose coefficient is constant in
   * each cell, does not fulfill this condition in cells that are partly covered by the obstacle.
   */
  void
  apply_immersed_obstacle_pressure_operator_add(VectorType & dst, VectorType const & src) const;

  /*
   * Adds this operator to the Laplace operator of the pressure, on the CPU and on the device.
   */
  void
  add_immersed_obstacle_to_laplace_operator(
    Poisson::LaplaceOperator<dim, Number, 1> & laplace_operator);

  // force of the fluid on the obstacle divided by the density of the fluid
  dealii::Tensor<1, dim>
  calculate_force_on_immersed_obstacle(VectorType const & velocity) const;

  // convective term
  void
  evaluate_convective_term(VectorType & dst, VectorType const & src, Number const time) const;

  // pressure gradient term
  void
  evaluate_pressure_gradient_term(VectorType &       dst,
                                  VectorType const & src,
                                  double const       time) const;

  // velocity divergence
  void
  evaluate_velocity_divergence_term(VectorType &       dst,
                                    VectorType const & src,
                                    double const       time) const;

  // inverse velocity mass operator
  unsigned int
  apply_inverse_mass_operator(VectorType & dst, VectorType const & src) const;

  /*
   * Update variable viscosity.
   */
  virtual void
  update_viscosity(VectorType const & velocity) const;

  /*
   * Update the parameters that depend on the velocity, i.e., the variable
   * viscosity and the penalty parameters of the divergence and continuity
   * penalty terms, for the given velocity. The time integrators update them
   * within the time step, e.g., with an extrapolated velocity. This function
   * is used where the state at a time t_n is evaluated outside of a time
   * step, e.g., the interface force after a restart.
   */
  void
  update_velocity_dependent_parameters(VectorType const & velocity) const;

  /*
   * Projection step.
   */
  void
  update_projection_operator(VectorType const & velocity, double const time_step_size) const;

  void
  rhs_add_projection_operator(VectorType & dst, double const time) const;

  /*
   * Homogeneous part of the divergence and continuity penalty terms for the current penalty
   * parameters, see update_projection_operator().
   * apply_penalty_terms() uses the device if the separate penalty step is solved on the device.
   */
  void
  apply_penalty_terms(VectorType & dst, VectorType const & src) const;

  void
  apply_penalty_terms_add(VectorType & dst, VectorType const & src) const;

  /*
   * Boundary data of the continuity penalty term on the right-hand side of the momentum
   * equation, see Parameters::continuity_penalty_use_boundary_data.
   */
  void
  rhs_add_penalty_terms(VectorType & dst, double const time) const;

  unsigned int
  solve_projection(VectorType &       dst,
                   VectorType const & src,
                   bool const &       update_preconditioner) const;

  /*
   * Postprocessing.
   */
  double
  calculate_dissipation_convective_term(VectorType const & velocity, double const time) const;

  double
  calculate_dissipation_viscous_term(VectorType const & velocity) const;

  double
  calculate_dissipation_divergence_term(VectorType const & velocity) const;

  double
  calculate_dissipation_continuity_term(VectorType const & velocity) const;

  /*
   * Updates operators after grid has been moved.
   */
  virtual void
  update_after_grid_motion(bool const update_matrix_free);

  /*
   * Sets the grid velocity.
   */
  void
  set_grid_velocity(VectorType const & velocity);

  /*
   *  Calls constraint_u.distribute(u) and updates the constrained DoFs of the velocity field
   */
  void
  distribute_constraint_u(VectorType & velocity) const;

  /*
   * HDIV: The normal velocity components on Dirichlet boundaries are imposed strongly. These
   * DoFs are not constrained in the matrix-free framework. Instead, the coupled solver replaces
   * their rows by identity rows with the projected Dirichlet data on the right-hand side. For
   * other discretizations or without Dirichlet boundaries, the following functions do nothing.
   *
   * Sets the normal velocity DoFs on Dirichlet boundaries to the Dirichlet data at the given time.
   */
  void
  set_velocity_dirichlet_normal_values(VectorType & velocity, double const time) const;

  /*
   * Copies the normal velocity DoFs on Dirichlet boundaries from src to dst.
   */
  void
  copy_velocity_dirichlet_normal_values(VectorType & dst, VectorType const & src) const;

  /*
   * Sets the normal velocity DoFs on Dirichlet boundaries to zero.
   */
  void
  zero_velocity_dirichlet_normal_values(VectorType & velocity) const;

  /*
   * True for HDIV with velocity Dirichlet boundaries, on all processes. The
   * velocity solves of the projection methods (mass and projection solves
   * here, momentum solves in OperatorProjectionMethods) then replace the rows
   * of the normal velocity DoFs on Dirichlet boundaries by identity rows and
   * take the values of these DoFs from the right-hand side, see
   * identity_rows.h. The time integrators set these values in the right-hand
   * side with set_velocity_dirichlet_normal_values().
   */
  bool
  has_velocity_dirichlet_normal_rows() const;

  std::vector<dealii::types::global_dof_index> const &
  get_velocity_dirichlet_normal_dofs() const;

  /*
   * Inverse mass operator with identity rows if
   * has_velocity_dirichlet_normal_rows(), apply_inverse_mass_operator()
   * otherwise. With an obstacle, the mass matrix M is replaced by
   * M + dt/gamma_0 R with the matrix R of apply_immersed_obstacle_add().
   * Returns the number of iterations.
   */
  unsigned int
  apply_inverse_mass_operator_dirichlet_normal(VectorType & dst, VectorType const & src) const;

protected:
  /*
   * Projection step.
   */
  void
  setup_projection_solver();

  /*
   * Same as setup_projection_solver(), but the linear system of equations is solved on the device
   * (GPU).
   */
  void
  setup_projection_solver_device();

  bool
  unsteady_problem_has_to_be_solved() const;

  /*
   * Grid
   */
  std::shared_ptr<Grid<dim> const> grid;

  /*
   * dealii::Mapping (In case of moving meshes (ALE), this is the dynamic mapping describing the
   * deformed configuration.)
   */
  std::shared_ptr<dealii::Mapping<dim> const> mapping;

  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings;

  /*
   * User interface: Boundary conditions and field functions.
   */
  std::shared_ptr<BoundaryDescriptor<dim> const> boundary_descriptor;
  std::shared_ptr<FieldFunctions<dim> const>     field_functions;

  /*
   * List of parameters.
   */
  Parameters const & param;

  /*
   * A name describing the field being solved.
   */
  std::string const field;

  /*
   * In case of projection type incompressible Navier-Stokes solvers this variable is needed to
   * solve the pressure Poisson equation. However, this variable is also needed in case of a
   * coupled solution approach. In that case, it is used for the block preconditioner (or more
   * precisely for the Schur-complement preconditioner and the preconditioner used to approximately
   * invert the Laplace operator).
   *
   * While the functions specified in BoundaryDescriptorLaplace are relevant for projection-type
   * solvers (pressure Poisson equation has to be solved), the function specified in
   * BoundaryDescriptorLaplace are irrelevant for a coupled solution approach (since the pressure
   * Poisson operator is only needed for preconditioning, and hence, only the homogeneous part of
   * the operator has to be evaluated so that the boundary conditions are never applied).
   *
   */
  std::shared_ptr<Poisson::BoundaryDescriptor<0, dim>> boundary_descriptor_laplace;

  /*
   * Special case: pure Dirichlet boundary conditions.
   */
  dealii::Point<dim>              first_point;
  dealii::types::global_dof_index dof_index_first_point;

  /*
   * Element variable used to store the current physical time. This variable is needed for the
   * evaluation of certain integrals or weak forms.
   */
  mutable double evaluation_time;

private:
  /*
   * Basic finite element ingredients.
   */
  std::shared_ptr<dealii::hp::FECollection<dim>> fe_u;
  std::shared_ptr<dealii::hp::FECollection<dim>> fe_p;
  std::shared_ptr<dealii::hp::FECollection<dim>> fe_u_scalar;
  std::shared_ptr<dealii::hp::FECollection<dim>> fe_mapping;

  dealii::DoFHandler<dim>                  dof_handler_u;
  dealii::DoFHandler<dim>                  dof_handler_p;
  dealii::DoFHandler<dim>                  dof_handler_u_scalar;
  std::shared_ptr<dealii::DoFHandler<dim>> dof_handler_mapping;

  dealii::AffineConstraints<Number> constraint_u, constraint_p, constraint_u_scalar;

  /*
   * HDIV: Locally owned normal velocity DoFs on Dirichlet boundaries, together with the projected
   * Dirichlet data, which is cached for the time dirichlet_normal_values_time.
   */
  std::vector<dealii::types::global_dof_index> dirichlet_normal_dofs_u;
  mutable std::vector<double>                  dirichlet_normal_values_u;
  mutable double dirichlet_normal_values_time = std::numeric_limits<double>::quiet_NaN();

  void
  project_velocity_dirichlet_normal_values(double const time) const;

  std::string const dof_index_u        = "velocity";
  std::string const dof_index_p        = "pressure";
  std::string const dof_index_u_scalar = "velocity_scalar";

  std::string const quad_index_u                 = "velocity";
  std::string const quad_index_p                 = "pressure";
  std::string const quad_index_u_overintegration = "velocity_overintegration";
  std::string const quad_index_u_nodal_points    = "velocity_nodal_points";
  std::string const quad_index_p_nodal_points    = "pressure_nodal_points";

  std::shared_ptr<MatrixFreeData<dim, Number> const>     matrix_free_data;
  std::shared_ptr<dealii::MatrixFree<dim, Number> const> matrix_free;

  // If we want to be able to update the mapping, we need a pointer to a non-const MatrixFree
  // object. In case this object is created, we let the above object called matrix_free point to
  // matrix_free_own_storage. This variable is needed for ALE formulations.
  std::shared_ptr<dealii::MatrixFree<dim, Number>> matrix_free_own_storage;
  bool                                             owns_matrix_free = false;

  mutable std::shared_ptr<SolutionTransfer<dim, VectorType>> solution_transfer_u;
  mutable std::shared_ptr<SolutionTransfer<dim, VectorType>> solution_transfer_p;

  bool pressure_level_is_undefined;

  /*
   * Interface coupling
   */
  std::shared_ptr<ContainerInterfaceData<1, dim, double>> interface_data_dirichlet_cached;

protected:
  /*
   * Operator kernels.
   */
  Operators::ConvectiveKernelData convective_kernel_data;
  Operators::ViscousKernelData    viscous_kernel_data;

  std::shared_ptr<Operators::ConvectiveKernel<dim, Number>> convective_kernel;
  std::shared_ptr<Operators::ViscousKernel<dim, Number>>    viscous_kernel;

  std::shared_ptr<Operators::DivergencePenaltyKernel<dim, Number>> div_penalty_kernel;
  std::shared_ptr<Operators::ContinuityPenaltyKernel<dim, Number>> conti_penalty_kernel;

  /*
   * Basic operators.
   */
  MassOperator<dim, dim, Number>  mass_operator;
  MassOperator<dim, dim, Number>  mass_operator_momentum;
  ConvectiveOperator<dim, Number> convective_operator;
  ViscousOperator<dim, Number>    viscous_operator;
  RHSOperator<dim, Number>        rhs_operator;
  GradientOperator<dim, Number>   gradient_operator;
  DivergenceOperator<dim, Number> divergence_operator;

  DivergencePenaltyOperator<dim, Number> div_penalty_operator;
  ContinuityPenaltyOperator<dim, Number> conti_penalty_operator;

  // inhomogeneous boundary terms of the grad-div term, see MomentumOperator
  GradDivOperator<dim, Number> grad_div_operator;

  /*
   * Linear(ized) momentum operator.
   */
  mutable MomentumOperator<dim, Number> momentum_operator;

  /*
   * Coefficient of the pressure Poisson operator due to the penalty term of an obstacle, nullptr if
   * there is no obstacle or the problem is steady.
   */
  std::shared_ptr<ImmersedObstacleCoefficient<dim>> immersed_obstacle_coefficient;

  // Inverse of the mass matrix including the penalty term, nullptr in the same cases.
  std::shared_ptr<ImmersedObstacleInverseMass<dim, Number>> inverse_mass_immersed_obstacle;

  // Pressure operator of partly covered cells on the device (GPU), only used for Device::GPU
  std::shared_ptr<DeviceImplementation::ImmersedObstaclePressureOperator<dim, Number>>
    immersed_obstacle_pressure_operator_device;

  // The coefficient has changed in the last call of update_immersed_obstacle().
  bool immersed_obstacle_coefficient_has_changed = false;

  /*
   * Inverse mass operator.
   */
  InverseMassOperator<dim, dim, Number> inverse_mass_velocity;
  InverseMassOperator<dim, 1, Number>   inverse_mass_velocity_scalar;

  /*
   * Projection operator.
   */
  typedef ProjectionOperator<dim, Number> ProjOperator;
  std::shared_ptr<ProjOperator>           projection_operator;

  /*
   * Projection solver.
   */

  // Elementwise solver/preconditioner used in case that only the divergence penalty term is used
  // and the system of equations is block-diagonal.
  typedef Elementwise::OperatorBase<dim, Number, ProjOperator> ElementwiseProjOperator;
  std::shared_ptr<ElementwiseProjOperator>                     elementwise_projection_operator;

  typedef Elementwise::PreconditionerBase<dealii::VectorizedArray<Number>>
                                                 ElementwisePreconditionerBase;
  std::shared_ptr<ElementwisePreconditionerBase> elementwise_preconditioner_projection;

  // global solver/preconditioner to be used if the continuity penalty term is applied.
  std::shared_ptr<Krylov::SolverBase<VectorType>> projection_solver;
  std::shared_ptr<PreconditionerBase<Number>>     preconditioner_projection;

  // projection operator on the device (GPU), only used for Device::GPU
  std::shared_ptr<Portable::OperatorBase<Number>> projection_operator_device;

  // operators in single precision, only used for MixedPrecision::IterativeRefinement
  std::shared_ptr<VelocityOperatorsSinglePrecision<dim>> velocity_operators_single;

  // identity rows, see has_velocity_dirichlet_normal_rows()
  std::shared_ptr<OperatorWithIdentityRows<ProjOperator, VectorType>> projection_operator_rows;
  std::shared_ptr<PreconditionerBase<Number>> preconditioner_projection_rows;

  std::shared_ptr<OperatorWithIdentityRows<MassOperator<dim, dim, Number>, VectorType>>
                                                  mass_operator_rows;
  std::shared_ptr<PreconditionerBase<Number>>     preconditioner_mass;
  std::shared_ptr<PreconditionerBase<Number>>     preconditioner_mass_rows;
  std::shared_ptr<Krylov::SolverBase<VectorType>> mass_solver_rows;

  // mass operator with identity rows on the device (GPU), only used for Device::GPU
  std::shared_ptr<Portable::OperatorBase<Number>> mass_operator_device_rows;

  /*
   * Calculators used to obtain derived quantities.
   */
  VorticityCalculator<dim, Number>  vorticity_calculator;
  DivergenceCalculator<dim, Number> divergence_calculator;
  ShearRateCalculator<dim, Number>  shear_rate_calculator;
  ViscosityCalculator<dim, Number>  viscosity_calculator;
  MagnitudeCalculator<dim, Number>  magnitude_calculator;
  QCriterionCalculator<dim, Number> q_criterion_calculator;

  ReducedOrderPortOperators<dim, Number> reduced_order_port_operators;

  MPI_Comm const mpi_comm;

  dealii::ConditionalOStream pcout;

private:
  std::shared_ptr<dealii::hp::FECollection<dim>>
  setup_fe_u(SpatialDiscretization const spatial_discretization,
             ElementType const           element_type,
             unsigned int const          degree) const;

  // Minimum element length h_min required for global CFL condition.
  double
  calculate_minimum_element_length() const;

  /*
   * Initializes the operators in single precision needed by the solvers of the momentum equation
   * and the projection step.
   */
  void
  initialize_velocity_operators_single();

  Operators::DivergencePenaltyKernelData
  get_divergence_penalty_kernel_data() const;

  Operators::ContinuityPenaltyKernelData
  get_continuity_penalty_kernel_data() const;

  /*
   * Initialization functions called during setup phase.
   */
  void
  initialize_boundary_descriptor_laplace();

  void
  initialize_dof_handler_and_constraints();

  void
  initialize_dirichlet_cached_bc();

  void
  initialize_operators(std::string const & dof_index_temperature);

  void
  initialize_calculators_for_derived_quantities();

  void
  initialization_pure_dirichlet_bc();

  void
  do_setup();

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
  local_interpolate_stress_bc_boundary_face(dealii::MatrixFree<dim, Number> const & matrix_free,
                                            VectorType &                            dst,
                                            VectorType const &                      src,
                                            Range const & face_range) const;

  // Interpolation of stress requires velocity and pressure, but the MatrixFree interface
  // only provides one argument, so we store pointers to have access to both velocity and
  // pressure.
  mutable VectorType const * velocity_ptr;
  mutable VectorType const * pressure_ptr;

  /*
   * Variable viscosity models.
   */
  mutable TurbulenceModel<dim, Number>           turbulence_model;
  mutable GeneralizedNewtonianModel<dim, Number> generalized_newtonian_model;

  mutable bool       jfnk_probe_mode_active = false;
  mutable SolverData saved_projection_solver_data;
  mutable SolverData saved_mass_rows_solver_data;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_SPATIAL_OPERATOR_BASE_H_ \
        */
