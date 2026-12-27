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

#ifndef EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATOR_H_
#define EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATOR_H_

// deal.II
#include <deal.II/fe/fe_system.h>

// ExaDG
#include <exadg/grid/grid.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/operators/boundary_mass_operator.h>
#include <exadg/operators/inverse_mass_operator.h>
#include <exadg/operators/mass_operator.h>
#include <exadg/operators/navier_stokes_calculators.h>
#include <exadg/operators/solution_transfer.h>
#include <exadg/operators/structure_calculators.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/newton_solver.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/structure/postprocessor/output_generator.h>
#include <exadg/structure/spatial_discretization/interface.h>
#include <exadg/structure/spatial_discretization/operators/body_force_operator.h>
#include <exadg/structure/spatial_discretization/operators/linear_operator.h>
#include <exadg/structure/spatial_discretization/operators/mass_operator.h>
#include <exadg/structure/spatial_discretization/operators/nonlinear_operator.h>
#include <exadg/structure/user_interface/boundary_descriptor.h>
#include <exadg/structure/user_interface/field_functions.h>
#include <exadg/structure/user_interface/parameters.h>

namespace ExaDG
{
namespace Portable
{
template<typename Number>
class OperatorBase;
}

namespace Structure
{
// forward declarations
template<int dim, typename Number>
class Operator;

namespace Interface
{
template<typename Number>
class Operator;
}

/*
 * This operator provides the interface required by the non-linear Newton solver.
 * Requests to evaluate the residual for example are simply handed over to the
 * operators that implement the physics.
 */
template<int dim, typename Number>
class ResidualOperator
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef Operator<dim, Number> PDEOperator;

public:
  ResidualOperator()
    : pde_operator(nullptr),
      const_vector(nullptr),
      scaling_factor_mass(0.0),
      scaling_factor_mass_boundary(0.0),
      time(0.0)
  {
  }

  void
  initialize(PDEOperator const & pde_operator)
  {
    this->pde_operator = &pde_operator;
  }

  void
  update(VectorType const & const_vector,
         double const       scaling_factor_mass,
         double const       scaling_factor_mass_boundary,
         double const       time)
  {
    this->const_vector                 = &const_vector;
    this->scaling_factor_mass          = scaling_factor_mass;
    this->scaling_factor_mass_boundary = scaling_factor_mass_boundary;
    this->time                         = time;
  }

  /*
   * The implementation of the Newton solver requires a function called
   * `evaluate_residual()`.
   */
  void
  evaluate_residual(VectorType & dst, VectorType const & src) const
  {
    pde_operator->evaluate_nonlinear_residual(
      dst, src, *const_vector, scaling_factor_mass, scaling_factor_mass_boundary, time);
  }

private:
  PDEOperator const * pde_operator;

  VectorType const * const_vector;

  double scaling_factor_mass;
  double scaling_factor_mass_boundary;
  double time;
};

/*
 * This operator implements the interface required by the non-linear Newton solver.
 * Requests to apply the linearized operator are simply handed over to the
 * operators that implement the physics.
 */
template<int dim, typename Number>
class LinearizedOperator : public dealii::EnableObserverPointer
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef Operator<dim, Number> PDEOperator;

public:
  LinearizedOperator()
    : dealii::EnableObserverPointer(),
      pde_operator(nullptr),
      scaling_factor_mass(0.0),
      scaling_factor_mass_boundary(0.0),
      time(0.0)
  {
  }

  void
  initialize(PDEOperator const & pde_operator)
  {
    this->pde_operator = &pde_operator;
  }

  /*
   * The implementation of the Newton solver requires a function called
   * `set_solution_linearization()`.
   */
  void
  set_solution_linearization(VectorType const & solution_linearization) const
  {
    // note that this function will re-assemble the matrix in case of a matrix-based implementation.
    pde_operator->set_solution_linearization(solution_linearization);
  }

  void
  update(double const scaling_factor_mass,
         double const scaling_factor_mass_boundary,
         double const time)
  {
    this->scaling_factor_mass          = scaling_factor_mass;
    this->scaling_factor_mass_boundary = scaling_factor_mass_boundary;
    this->time                         = time;

    pde_operator->update_elasticity_operator(scaling_factor_mass,
                                             scaling_factor_mass_boundary,
                                             time);
  }

private:
  PDEOperator const * pde_operator;

  double scaling_factor_mass;
  double scaling_factor_mass_boundary;
  double time;
};

template<int dim, typename Number>
class Operator : public dealii::EnableObserverPointer, public Interface::Operator<Number>
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

public:
  /*
   * Constructor.
   */
  Operator(std::shared_ptr<Grid<dim> const>                      grid_in,
           std::shared_ptr<dealii::Mapping<dim> const>           mapping_in,
           std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings_in,
           std::shared_ptr<BoundaryDescriptor<dim> const>        boundary_descriptor_in,
           std::shared_ptr<FieldFunctions<dim> const>            field_functions_in,
           std::shared_ptr<MaterialDescriptor const>             material_descriptor_in,
           Parameters const &                                    param_in,
           std::string const &                                   field_in,
           bool const       setup_scalar_postprocessing_field_in,
           bool const       setup_vector_postprocessing_field_in,
           MPI_Comm const & mpi_comm_in);

  void
  fill_matrix_free_data(MatrixFreeData<dim, Number> & matrix_free_data) const;

  /**
   * Do not set up the preconditioner and the linear solver, since the operator
   * only postprocesses the solution of another operator. Call before setup().
   */
  void
  set_postprocessing_only();

  /**
   * Call this setup() function if the dealii::MatrixFree object can be set up by the present class.
   */
  void
  setup();

  /**
   * Call this setup() function if the dealii::MatrixFree object needs to be created outside this
   * class. The typical use case would be multiphysics-coupling with one MatrixFree object handed
   * over to several single-field solvers.
   */
  void
  setup(std::shared_ptr<dealii::MatrixFree<dim, Number> const> matrix_free,
        std::shared_ptr<MatrixFreeData<dim, Number> const>     matrix_free_data);

  /*
   * Initialization of DoF vector for vector field.
   */
  void
  initialize_dof_vector(VectorType & src) const final;

  /*
   * Initialization of DoF vector for scalar postpocessing field.
   */
  void
  initialize_dof_vector_scalar_postprocessing(VectorType & src) const;

  /*
   * Initialization of DoF vector for vector postprocessing field.
   */
  void
  initialize_dof_vector_vector_postprocessing(VectorType & src) const;

  /*
   * Prescribe initial conditions using a specified initial solution function.
   */
  void
  prescribe_initial_displacement(VectorType & displacement, double const time) const final;

  void
  prescribe_initial_velocity(VectorType & velocity, double const time) const final;

  /*
   * This computes the initial acceleration field by evaluating all PDE terms for the given
   * initial condition, shifting all terms to the right-hand side of the equations, and solving a
   * mass matrix system to obtain the initial acceleration.
   */
  void
  compute_initial_acceleration(VectorType &       initial_acceleration,
                               VectorType const & initial_displacement,
                               VectorType const & initial_velocity,
                               double const       time) const final;

  void
  evaluate_mass_operator(VectorType & dst, VectorType const & src) const final;

  void
  apply_add_damping_operator(VectorType & dst, VectorType const & src) const final;

  void
  evaluate_add_boundary_mass_operator(VectorType & dst, VectorType const & src) const final;

  /*
   * Adds the Robin parameter times the boundary mass operator on the
   * fluid--structure interface applied to `src`.
   */
  void
  evaluate_add_boundary_mass_operator_fsi_robin(VectorType &       dst,
                                                VectorType const & src) const final;

  void
  update_boundary_mass_operator(Number const factor) const;

  /*
   * Set the Robin parameter for fluid--structure interaction, which only affects the velocity
   * parameter (without normal projection), while all other parameters are zero.
   */
  void
  set_fsi_robin_parameters(std::set<dealii::types::boundary_id> const & boundary_IDs,
                           double const & robin_parameter) const final;

  /*
   * This function evaluates the nonlinear residual which is required by the Newton solver. In order
   * to evaluate inhomogeneous Dirichlet boundary conditions correctly, inhomogeneous Dirichlet
   * degrees of freedom need to be set correctly in the src-vector prior to calling this function.
   */
  void
  evaluate_nonlinear_residual(VectorType &       dst,
                              VectorType const & src,
                              VectorType const & const_vector,
                              double const       factor,
                              double const       factor_boundary,
                              double const       time) const;

  void
  set_solution_linearization(VectorType const & vector) const;

  /*
   * Evaluate the internal volume stress residual and tangent diagonal without
   * zeroing Dirichlet / DirichletCached boundary DoFs (retaining periodicity,
   * hanging-node, and DirichletNormal constraints).
   */
  void
  evaluate_unconstrained_internal_residual(VectorType & dst, VectorType const & displacement) const;

  /*
   * For large deformations, linearizes the elasticity operator at
   * `displacement` (see set_solution_linearization()), i.e., the linearization
   * point of a subsequent Newton solve or matrix-free tangent evaluation has to
   * be set again.
   */
  void
  compute_unconstrained_tangent_diagonal(VectorType &       diagonal,
                                         VectorType const & displacement) const;

  /*
   * Set the current reference configuration to be the initial reference configuration shifted by
   * the vector in the argument.
   */
  void
  shift_reference_configuration(VectorType const & vector) final;

  /*
   * Update optional quadrature-point material stiffness scaling on the fine
   * operator and all multigrid levels using `displacement`.
   */
  void
  update_material_stiffness_scaling(VectorType const & displacement) const;

  /*
   * Pull back the fiber directions of the material to the reference
   * configuration, which `displacement` maps to the current configuration.
   * In the inverse analysis, the reference configuration is the shifted one,
   * see shift_reference_configuration(). The operators on the multigrid
   * levels are updated with `displacement` interpolated to the levels.
   */
  void
  update_material_fiber_directions(VectorType const & displacement) const final;

  void
  set_newton_solver_data(Newton::SolverData const & solver_data) const;

  void
  set_linear_solver_relative_tolerance(double const rel_tol) const;

  bool
  valid_deformation(VectorType const & displacement) const;

  unsigned int
  get_quad_index() const;

  /*
   * Export the configuration the operator is evaluated in. For the spatial integration approach,
   * this is the spatial configuration, and for the inverse analysis it is the current (iteratively
   * updated) reference configuration. For the standard Lagrangian approach, this duplicates
   * standard postprocessing functionality and is hence not supported. The non-empty vector provided
   * is exported as well (in the same configuration).
   */
  void
  export_configuration(OutputData const & output_data, VectorType const & vector) const final;

  void
  get_reference_coordinates(VectorType & vector) const final;

  void
  assemble_matrix_if_matrix_based() const;

  void
  evaluate_elasticity_operator(VectorType &       dst,
                               VectorType const & src,
                               double const       factor,
                               double const       factor_boundary,
                               double const       time) const;

  void
  update_elasticity_operator(double const factor,
                             double const factor_boundary,
                             double const time) const;

  void
  apply_elasticity_operator(VectorType & dst, VectorType const & src) const;

  /*
   * This function solves the system of equations for nonlinear problems. This function needs to
   * make sure that Dirichlet degrees of freedom are filled correctly with their inhomogeneous
   * boundary data before calling the nonlinear solver.
   */
  std::tuple<unsigned int, unsigned int>
  solve_nonlinear(VectorType &       sol,
                  VectorType const & const_vector,
                  double const       scaling_factor_acceleration,
                  double const       scaling_factor_velocity,
                  double const       time,
                  bool const         update_preconditioner) const final;

  /*
   * This function calculates the right-hand side of the linear system of equations for linear
   * elasticity problems.
   */
  void
  rhs(VectorType & dst, double const time) const final;

  /*
   * This function solves the system of equations for linear problems.
   *
   * Before calling this function, make sure that the function rhs() has been called.
   */
  unsigned int
  solve_linear(VectorType &       sol,
               VectorType const & rhs,
               double const       scaling_factor_acceleration,
               double const       scaling_factor_velocity,
               double const       time,
               bool const         update_preconditioner) const final;

  void
  serialize_vectors(std::vector<VectorType const *> const & vectors) const final;

  /*
   * Serialize `vectors` with the triangulation as in a restart, to the files
   * given by `restart_data`.
   */
  void
  serialize_vectors(std::vector<VectorType const *> const & vectors,
                    RestartData const &                     restart_data) const;

  void
  deserialize_vectors(std::vector<VectorType *> & vectors) final;

  void
  deserialize_vectors(std::vector<VectorType *> & vectors, RestartData const & restart_data);

  void
  setup_after_coarsening_and_refinement() final;

  void
  prepare_coarsening_and_refinement(std::vector<VectorType *> & vectors) final;

  void
  interpolate_after_coarsening_and_refinement(std::vector<VectorType *> & vectors) final;

  /*
   * Deserialize `vectors` written by serialize_vectors() with the parameters
   * `param` of the structure onto `dof_handler`. Requires an identical
   * discretization, i.e., `dof_handler` uses the same triangulation and finite
   * element and `vectors` are initialized with its locally owned DoFs. Usable
   * before the `Operator` is set up.
   */
  static void
  read_vectors(Parameters const &              param,
               RestartData const &             restart_data,
               dealii::DoFHandler<dim> const & dof_handler,
               std::vector<VectorType *> &     vectors,
               MPI_Comm const &                mpi_comm);

  /*
   * Use `displacement` instead of the initial displacement function in
   * prescribe_initial_displacement(), e.g., the displacement of a
   * prestressed state.
   */
  void
  set_initial_displacement(VectorType const & displacement);

  bool
  is_nonlinear() const final;

  void
  resolve_step_constraints(VectorType & sol_mid, double const time) const final;

  bool
  is_valid_deformation(VectorType const & sol_mid) const final;

  void
  evaluate_step_residual(VectorType &       dst,
                         VectorType const & sol_mid,
                         VectorType const & const_vector,
                         double const       scaling_factor_acceleration,
                         double const       scaling_factor_velocity,
                         double const       time) const final;

  void
  linearize_for_step(VectorType const & sol_mid,
                     double const       scaling_factor_acceleration,
                     double const       scaling_factor_velocity,
                     double const       time,
                     bool const         update_preconditioner) const final;

  void
  apply_step_tangent(VectorType & dst, VectorType const & src) const final;

  void
  apply_preconditioner(VectorType & dst, VectorType const & src) const final;

  void
  set_inexact_solver_mode(bool const   active,
                          double const rel_tol_override,
                          bool const   allow_tightening = false) const final;

  typename Interface::Operator<Number>::OperatorEvalStats
  get_operator_eval_stats() const final
  {
    typename Interface::Operator<Number>::OperatorEvalStats s;
    s.residual_evaluations   = n_residual_evaluations;
    s.tangent_linearizations = n_tangent_linearizations;
    s.preconditioner_updates =
      n_preconditioner_updates +
      ((newton_solver.get() != nullptr) ? newton_solver->get_total_preconditioner_updates() : 0ull);
    s.fiber_switch_changes                    = n_total_fiber_switch_changes;
    s.last_linearization_fiber_switch_changes = n_last_linearization_fiber_switch_changes;
    s.last_trial_fiber_switch_changes         = n_last_trial_fiber_switch_changes;
    return s;
  }

  void
  reset_fiber_switch_tracking() const final;

  void
  set_print_extended_diagnostics(bool const enable) const final
  {
    print_extended_diagnostics = enable;
  }

  MultigridDiagnosticInfo
  get_multigrid_diagnostic_info() const
  {
    return (preconditioner.get() != nullptr) ? preconditioner->get_multigrid_diagnostic_info() :
                                               MultigridDiagnosticInfo{};
  }

  typename Interface::Operator<Number>::StepMechanicalDiagnostics
  compute_step_mechanical_diagnostics(VectorType const & displacement,
                                      VectorType const & velocity) const final;

  /*
   * L2 norms over the undeformed domain of the displacement u, its gradient,
   * and the stress, and the strain energy. The stress is the first
   * Piola-Kirchhoff stress for finite strains, evaluated as in the residual,
   * and the Cauchy stress for linear elasticity.
   */
  struct SolutionNorms
  {
    double displacement          = 0.0;
    double displacement_gradient = 0.0;
    double stress                = 0.0;
    double strain_energy         = 0.0;
  };

  SolutionNorms
  compute_solution_norms(VectorType const & displacement) const;

  /*
   * Setters and getters.
   */
  std::shared_ptr<dealii::MatrixFree<dim, Number> const>
  get_matrix_free() const;

  dealii::Mapping<dim> const &
  get_mapping() const;

  dealii::DoFHandler<dim> const &
  get_dof_handler() const;

  dealii::DoFHandler<dim> const &
  get_dof_handler_scalar_postprocessing() const;

  dealii::DoFHandler<dim> const &
  get_dof_handler_vector_postprocessing() const;

  dealii::types::global_dof_index
  get_number_of_dofs() const;

  // Multiphysics coupling via "Cached" boundary conditions
  std::shared_ptr<ContainerInterfaceData<1, dim, double>>
  get_container_interface_data_neumann() const;

  std::shared_ptr<ContainerInterfaceData<1, dim, double>>
  get_container_interface_data_dirichlet() const;

  // AffineConstraints object of the displacement field with homogeneous
  // Dirichlet constraints, e.g., to assemble force vectors.
  dealii::AffineConstraints<Number> const &
  get_affine_constraints() const;

  dealii::AffineConstraints<Number> const &
  get_affine_constraints_periodicity_and_hanging_nodes() const;

  /*
   * Fluid--structure interaction: set the force vector acting on the structure
   * at the fluid--structure interface, which is added as an external load
   * (dead load) to the residual, the right-hand side of linear problems and the
   * computation of the initial acceleration.
   */
  void
  set_fsi_interface_force(VectorType const & force) const final;

  /*
   * Set the displacement in which the springs of the Robin boundaries are at
   * rest: the spring terms act on the displacement minus `displacement`. The
   * spring terms applied to `displacement` are subtracted from the residual
   * and added to the right-hand side of the computation of the initial
   * acceleration. Used for a prestressed start, where the springs are at rest
   * in the imaged geometry. Only implemented for large deformations.
   */
  void
  set_robin_spring_rest_displacement(VectorType const & displacement);

  // TODO: we currently need this function public for precice-based FSI
  unsigned int
  get_dof_index() const;

  /*
   * Computation of derived quantities needed for postprocessing.
   */

  // displacement magnitude
  void
  compute_displacement_magnitude(VectorType &       dst_scalar_valued,
                                 VectorType const & src_vector_valued) const;

  // compute Jacobian of the displacement field
  void
  compute_displacement_jacobian(VectorType &       dst_scalar_valued,
                                VectorType const & src_vector_valued) const;

  // compute maximum principal stress
  void
  compute_max_principal_stress(VectorType &       dst_scalar_valued,
                               VectorType const & src_vector_valued) const;

  // compute maximum fiber stretch
  void
  compute_max_fiber_stretch(VectorType &       dst_scalar_valued,
                            VectorType const & src_vector_valued) const;

  // compute the local material orientation E1
  void
  compute_E1_orientation(VectorType &       dst_vector_postprocessing_valued,
                         VectorType const & src_vector_valued) const;

  // compute the local material orientation E2
  void
  compute_E2_orientation(VectorType &       dst_vector_postprocessing_valued,
                         VectorType const & src_vector_valued) const;

  // compute local traction component: full
  void
  compute_traction_local_full(VectorType &       dst_vector_postprocessing_valued,
                              VectorType const & src_vector_valued) const;

  // compute local traction component: normal
  void
  compute_traction_local_normal(VectorType &       dst_vector_postprocessing_valued,
                                VectorType const & src_vector_valued) const;

  // compute local traction component: in-plane
  void
  compute_traction_local_inplane(VectorType &       dst_vector_postprocessing_valued,
                                 VectorType const & src_vector_valued) const;

private:
  /*
   * Initializes dealii::DoFHandler.
   */
  void
  initialize_dof_handler_and_constraints();

  /*
   * Initializes the constraints of the displacement field. The zero normal
   * constraints use the normal vectors of `mapping_normal`.
   */
  void
  initialize_affine_constraints(dealii::Mapping<dim> const & mapping_normal);

  std::string
  get_dof_name() const;

  std::string
  get_dof_name_periodicity_and_hanging_node_constraints() const;

  std::string
  get_dof_name_scalar_postprocessing() const;

  std::string
  get_dof_name_vector_postprocessing() const;

  std::string
  get_quad_name() const;

  std::string
  get_quad_support_points_name() const;

  unsigned int
  get_dof_index_periodicity_and_hanging_node_constraints() const;

  unsigned int
  get_dof_index_scalar_postprocessing() const;

  unsigned int
  get_dof_index_vector_postprocessing() const;

  unsigned int
  get_quad_index_support_points() const;

  /**
   * Scaling factor for mass matrix assuming a weak damping operator leading to a scaled mass
   * matrix.
   */
  double
  compute_scaling_factor_mass(double const scaling_factor_acceleration,
                              double const scaling_factor_velocity) const;

  /**
   * Setup of "cached" boundary conditions for coupling with other domains.
   */
  void
  setup_coupling_boundary_conditions();

  /**
   * Initializes operators.
   */
  void
  setup_operators();

  /**
   * Setup of calculators for derived quantities.
   */
  void
  setup_calculators_for_derived_quantities();

  /**
   * Initializes preconditioner.
   */
  void
  setup_preconditioner();

  /**
   * Initializes solver.
   */
  void
  setup_solver();

  /*
   * Grid
   */
  std::shared_ptr<Grid<dim> const> grid;

  /*
   * Mapping
   */
  std::shared_ptr<dealii::Mapping<dim> const> mapping;

  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings;

  /*
   * User interface.
   */
  std::shared_ptr<BoundaryDescriptor<dim> const> boundary_descriptor;
  std::shared_ptr<FieldFunctions<dim> const>     field_functions;
  std::shared_ptr<MaterialDescriptor const>      material_descriptor;

  /*
   * List of parameters.
   */
  Parameters const & param;

  std::string const field;

  /*
   * Basic finite element ingredients.
   */
  std::shared_ptr<dealii::hp::FECollection<dim>> fe;
  dealii::DoFHandler<dim>                        dof_handler;

  bool                                           setup_scalar_field_postprocessing;
  std::shared_ptr<dealii::hp::FECollection<dim>> fe_scalar_postprocessing;
  std::shared_ptr<dealii::DoFHandler<dim>>       dof_handler_scalar_postprocessing;

  bool                                           setup_vector_field_postprocessing;
  std::shared_ptr<dealii::hp::FECollection<dim>> fe_vector_postprocessing;
  std::shared_ptr<dealii::DoFHandler<dim>>       dof_handler_vector_postprocessing;


  // AffineConstraints object as needed by iterative solvers and preconditioners for linear systems
  // of equations. This constraint object contains additional constraints from Dirichlet boundary
  // conditions as compared to the constraint object below. Note that the present constraint object
  // can treat Dirichlet boundaries only in a homogeneous manner.
  dealii::AffineConstraints<Number> affine_constraints;

  // To treat inhomogeneous Dirichlet BCs correctly in the context of matrix-free operator
  // evaluation using dealii::MatrixFree/FEEvaluation, we need a separate AffineConstraints
  // object containing only periodicity and hanging node constraints.
  // When using the standard AffineConstraints object including Dirichlet boundary conditions,
  // inhomogeneous boundary data would be ignored by dealii::FEEvaluation::read_dof_values().
  // While dealii::FEEvaluation::read_dof_values_plain() would take into account inhomogeneous
  // Dirichlet data using the standard AffineConstraints object, hanging-node constraints would
  // not be resolved correctly.
  // The solution/workaround is to use dealii::FEEvaluation::read_dof_values() for a correct
  // handling of hanging nodes, but to exclude Dirichlet degrees of freedom from the
  // AffineConstraints object so that it is possible to read inhomogeneous boundary data when
  // calling dealii::FEEvaluation::read_dof_values(). This inhomogeneous boundary data needs to be
  // set beforehand in separate routines.
  dealii::AffineConstraints<Number> affine_constraints_periodicity_and_hanging_nodes;

  // Constraints object for the postprocessing fields containing only periodicity and hanging node
  // constraints as we do not enforce further Dirichlet boundary conditions on the these fields.
  // Note that these constraints will remain empty for the default discontinuous space.
  dealii::AffineConstraints<Number>
    affine_constraints_periodicity_and_hanging_nodes_scalar_postprocessing;
  dealii::AffineConstraints<Number>
    affine_constraints_periodicity_and_hanging_nodes_vector_postprocessing;

  std::string const dof_index = "dof";
  std::string const dof_index_periodicity_and_hanging_node_constraints =
    "dof_periodicity_hanging_nodes";

  std::string const dof_index_scalar_postprocessing = "dof_scalar_postprocessing";
  std::string const dof_index_vector_postprocessing = "dof_vector_postprocessing";

  std::string const quad_index                = "quad";
  std::string const quad_index_support_points = "quad_support_points";

  /*
   * Matrix-free operator evaluation.
   */
  std::shared_ptr<dealii::MatrixFree<dim, Number> const> matrix_free;
  std::shared_ptr<MatrixFreeData<dim, Number> const>     matrix_free_data;

  /*
   * Interface coupling
   */
  // TODO: The PDE operator should only have read access to interface data
  mutable std::shared_ptr<ContainerInterfaceData<1, dim, double>> interface_data_dirichlet_cached;
  mutable std::shared_ptr<ContainerInterfaceData<1, dim, double>> interface_data_neumann_cached;

  // force vector acting on the fluid--structure interface, empty if unused
  mutable VectorType force_fsi_interface;

  // Spring terms of the Robin boundaries applied to the displacement in which
  // the springs are at rest, empty if unused, see
  // set_robin_spring_rest_displacement().
  VectorType robin_spring_force;
  VectorType robin_spring_rest_displacement;

  // Initial displacement given as a vector, see set_initial_displacement().
  VectorType initial_displacement_vector;

  std::shared_ptr<SolutionTransfer<dim, VectorType>> solution_transfer;
  bool                                               amr_has_initial_displacement_vector    = false;
  bool                                               amr_has_robin_spring_rest_displacement = false;

  /*
   * Basic operators.
   */
  BodyForceOperator<dim, Number> body_force_operator;

  LinearOperator<dim, Number>    elasticity_operator_linear;
  NonLinearOperator<dim, Number> elasticity_operator_nonlinear;
  OperatorData<dim>              operator_data;

  // The mass operator is only relevant for unsteady problems:
  // it is used to compute the initial acceleration and to evaluate
  // the mass operator term applied to a constant vector (independent
  // of new displacements) appearing on the right-hand side for linear
  // problems and in the residual for nonlinear problems.
  Structure::MassOperator<dim, Number> mass_operator;

  // The boundary mass operator to evaluate the mass operator term stemming from a Robin boundary
  // condition, which is applied to a constant vector (when a time derivative term is present in the
  // BC) appearing on the right-hand side for linear problems and in the residual for nonlinear
  // problems.
  BoundaryMassOperator<dim, Number, dim> boundary_mass_operator;

  // The boundary mass operator restricted to the fluid--structure interface
  // with the Robin parameter as coefficient, used for the velocity term in the
  // Robin coupling condition stemming from the fluid.
  BoundaryMassOperator<dim, Number, dim> boundary_mass_operator_fsi_robin;

  /*
   * Solution of nonlinear systems of equations
   */

  // operators required for Newton solver
  mutable ResidualOperator<dim, Number>   residual_operator;
  mutable LinearizedOperator<dim, Number> linearized_operator;

  typedef Newton::Solver<VectorType,
                         ResidualOperator<dim, Number>,
                         LinearizedOperator<dim, Number>,
                         Krylov::SolverBase<VectorType>>
    NewtonSolver;

  std::shared_ptr<NewtonSolver> newton_solver;

  /*
   * Solution of linear systems of equations
   */
  std::shared_ptr<PreconditionerBase<Number>> preconditioner;

  bool postprocessing_only = false;

  std::shared_ptr<Krylov::SolverBase<VectorType>> linear_solver;

  // operator on the GPU, only for `Parameters::device == Device::GPU`
  std::shared_ptr<Portable::OperatorBase<Number>> operator_device;

  /*
   * Has to be called whenever the (linearized) elasticity operator has changed.
   */
  void
  set_operator_device_update_needed() const;

  /*
   * Inverse mass operators for initial acceleration problem and postprocessing.
   */
  InverseMassOperator<dim, dim /* n_components */, Number> inverse_mass;
  InverseMassOperator<dim, 1 /* n_components */, Number>   inverse_mass_scalar_postprocessing;
  InverseMassOperator<dim, dim /* n_components */, Number> inverse_mass_vector_postprocessing;

  /*
   * Calculators to obtain derived quantities.
   */
  MagnitudeCalculator<dim, Number> vector_magnitude_calculator;

  DisplacementJacobianCalculator<dim, Number> displacement_jacobian_calculator;

  MaxFiberStretchCalculator<dim, Number>    max_fiber_stretch_calculator;
  MaxPrincipalStressCalculator<dim, Number> max_principal_stress_calculator;

  LocalStressCalculator<dim, Number> E1_orientation_calculator;
  LocalStressCalculator<dim, Number> E2_orientation_calculator;

  LocalStressCalculator<dim, Number> traction_local_full_calculator;
  LocalStressCalculator<dim, Number> traction_local_normal_calculator;
  LocalStressCalculator<dim, Number> traction_local_inplane_calculator;

  /*
   * MPI communicator
   */
  MPI_Comm const mpi_comm;

  /*
   * Output to screen.
   */
  dealii::ConditionalOStream pcout;

  mutable bool               inexact_solver_mode_active = false;
  mutable SolverData         saved_linear_solver_data;
  mutable Newton::SolverData saved_newton_solver_data;
  mutable unsigned long long n_residual_evaluations                    = 0;
  mutable unsigned long long n_tangent_linearizations                  = 0;
  mutable unsigned long long n_preconditioner_updates                  = 0;
  mutable unsigned long long n_total_fiber_switch_changes              = 0;
  mutable unsigned long long n_last_linearization_fiber_switch_changes = 0;
  mutable unsigned long long n_last_trial_fiber_switch_changes         = 0;
  mutable bool               print_extended_diagnostics                = false;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATOR_H_ */
