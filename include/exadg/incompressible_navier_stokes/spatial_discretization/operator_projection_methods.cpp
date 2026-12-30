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

#include <exadg/incompressible_navier_stokes/device/velocity_operators.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_projection_methods.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/poisson/device/laplace_operator_device.h>
#include <exadg/poisson/preconditioners/multigrid_preconditioner.h>
#include <exadg/solvers_and_preconditioners/portable/krylov_solver.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/solvers/krylov_solver_mixed_precision.h>
#include <exadg/solvers_and_preconditioners/utilities/check_multigrid.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
OperatorProjectionMethods<dim, Number>::OperatorProjectionMethods(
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
         mpi_comm_in)
{
}

template<int dim, typename Number>
OperatorProjectionMethods<dim, Number>::~OperatorProjectionMethods()
{
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::reset_for_amr()
{
  probe_mode_active = false;
  momentum_newton_solver.reset();
  momentum_linear_solver.reset();
  momentum_preconditioner_rows.reset();
  momentum_operator_rows.reset();
  momentum_preconditioner.reset();
  this->momentum_operator.set_operator_device(nullptr);
  momentum_operator_device.reset();
  scaling_factor_mass_device = 0.0;
  pressure_poisson_solver.reset();
  preconditioner_pressure_poisson.reset();
  laplace_operator_device.reset();
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::setup_derived()
{
  initialize_laplace_operator();

  if(this->param.use_divergence_correction())
  {
    InverseMassOperatorData<Number> inverse_mass_data;
    inverse_mass_data.dof_index  = this->get_dof_index_pressure();
    inverse_mass_data.quad_index = this->get_quad_index_pressure();
    inverse_mass_data.parameters = this->param.inverse_mass_operator;
    inverse_mass_divergence_correction.initialize(this->get_matrix_free(), inverse_mass_data);

    MassOperatorData<dim, Number> mass_data;
    mass_data.dof_index  = this->get_dof_index_pressure();
    mass_data.quad_index = this->get_quad_index_pressure();
    mass_operator_divergence_correction.initialize(this->get_matrix_free(),
                                                   this->get_constraint_p(),
                                                   mass_data);
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::update_after_grid_motion(bool const update_matrix_free)
{
  Base::update_after_grid_motion(update_matrix_free);

  // update SIPG penalty parameter of Laplace operator which depends on the deformation
  // of elements
  laplace_operator.update_penalty_parameter();

  if(this->param.use_divergence_correction())
    inverse_mass_divergence_correction.update();

  if(laplace_operator_device != nullptr)
    laplace_operator_device->set_update_needed();

  if(momentum_operator_device != nullptr)
  {
    momentum_operator_device->set_update_needed();

    if(this->param.preconditioner_device_momentum == Device::GPU and
       this->param.spatial_discretization == SpatialDiscretization::L2 and
       this->param.preconditioner_momentum == MomentumPreconditioner::InverseMassMatrix)
      momentum_preconditioner->update();
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::update_immersed_obstacle(double const time,
                                                                 double const scaling_factor_mass)
{
  Base::update_immersed_obstacle(time, scaling_factor_mass);

  if(this->immersed_obstacle_coefficient_has_changed)
  {
    laplace_operator.update_coefficient();
    if(laplace_operator_device != nullptr)
      laplace_operator_device->set_update_needed(false /* geometry_has_changed */);

    if(this->param.preconditioner_pressure_poisson == PreconditionerPressurePoisson::Multigrid and
       not this->param.ale_formulation)
    {
      std::dynamic_pointer_cast<MultigridPoisson>(preconditioner_pressure_poisson)
        ->update_coefficient();
    }
    else if(preconditioner_pressure_poisson != nullptr)
    {
      // In case of a moving mesh, this includes the geometry of the multigrid levels.
      preconditioner_pressure_poisson->update();
    }
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::scale_ppe_boundary_term_by_immersed_obstacle_coefficient(
  VectorType & vector) const
{
  if(this->immersed_obstacle_coefficient == nullptr)
    return;

  dealii::MatrixFree<dim, Number> const & matrix_free = this->get_matrix_free();

  dealii::AlignedVector<dealii::VectorizedArray<Number>> coefficients;
  compute_coefficients_of_cell_batches(coefficients,
                                       *this->immersed_obstacle_coefficient,
                                       matrix_free);

  if(this->field_functions->immersed_obstacle->get_type() == ImmersedObstacleType::SeedPoints)
    for(auto & coefficient : coefficients)
      coefficient = dealii::compare_and_apply_mask<dealii::SIMDComparison::less_than>(
        coefficient,
        dealii::make_vectorized_array<Number>(1.0 - 1.e-6),
        dealii::make_vectorized_array<Number>(0.0),
        coefficient);

  CellIntegratorMixed<dim, 1, Number> integrator_mixed(matrix_free,
                                                       this->get_dof_index_pressure(),
                                                       this->get_quad_index_pressure());
  for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
  {
    integrator_mixed.reinit(cell);
    auto & integrator = integrator_mixed.get();
    integrator.read_dof_values(vector);
    for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
      integrator.begin_dof_values()[i] *= coefficients[cell];
    integrator.set_dof_values(vector);
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::setup_preconditioners_and_solvers()
{
  if(this->param.device == Device::GPU)
  {
    laplace_operator_device = Poisson::create_laplace_operator_device(laplace_operator);

    // The coupling terms of implicit reduced-order models are only implemented on the CPU.
    if(not(this->momentum_equation_contains_outlet_models()))
    {
      momentum_operator_device =
        create_momentum_operator_device(this->momentum_operator,
                                        this->param.iterative_refinement_momentum(),
                                        this->has_velocity_dirichlet_normal_rows() ?
                                          &this->get_velocity_dirichlet_normal_dofs() :
                                          nullptr);
      this->momentum_operator.set_operator_device(momentum_operator_device);
    }
  }

  setup_preconditioner_pressure_poisson();
  setup_solver_pressure_poisson();

  Base::setup_projection_solver();

  setup_momentum_preconditioner();
  setup_momentum_solver();
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::initialize_laplace_operator()
{
  // setup Laplace operator
  Poisson::LaplaceOperatorData<0, dim> laplace_operator_data;
  laplace_operator_data.dof_index  = this->get_dof_index_pressure();
  laplace_operator_data.quad_index = this->get_quad_index_pressure();

  /*
   * In case no Dirichlet boundary conditions are prescribed for the pressure, the pressure Poisson
   * equation is singular (i.e. vectors describing a constant pressure state form the nullspace
   * of the discrete pressure Poisson operator). To solve the pressure Poisson equation in that
   * case, a Krylov subspace projection is applied during the solution of the linear system of
   * equations.
   *
   * Strictly speaking, this projection is only needed if the linear system of equations
   *
   *  A * p = rhs (with nullspace spanned by vector p0)
   *
   * is not consistent, meaning that
   *
   *  p0^T * rhs != 0 ,
   *
   *  so that
   *
   *  p0^T * A * p = (A^T * p0)^T * p = 0 != p0 * rhs (since A is symmetric).
   */
  if(this->param.temporal_discretization == TemporalDiscretization::BDFDualSplitting or
     this->param.temporal_discretization == TemporalDiscretization::BDFConsistentSplitting or
     this->param.temporal_discretization == TemporalDiscretization::BDFPressureCorrection)
  {
    /*
     * For the dual splitting and the consistent splitting scheme, a Krylov subspace projection is
     * needed since the linear system of equations is not consistent for these methods due to the
     * boundary conditions.
     *
     * One can show that the linear system of equations of the pressure Poisson equation is
     * consistent in case of the pressure-correction scheme if the velocity Dirichlet BC is
     * consistent. So there should be no need to solve a transformed linear system of equations. In
     * theory, the Krylov subspace projection should not be necessary as the linear system of
     * equations is consistent. However, we observed convergence issues for some test cases using
     * specific parameters. Hence, to increase robustness, we also solve a transformed linear system
     * of equations in case of the pressure-correction scheme.
     */
    laplace_operator_data.operator_is_singular = this->is_pressure_level_undefined();
  }
  else
  {
    AssertThrow(false,
                dealii::ExcMessage(
                  "Unknown time integration scheme. "
                  "Consider Krylov subspace projection for the Laplace operator."));
  }

  laplace_operator_data.bc                        = this->boundary_descriptor_laplace;
  laplace_operator_data.use_cell_based_face_loops = this->param.use_cell_based_face_loops;
  laplace_operator_data.implement_block_diagonal_preconditioner_matrix_free =
    this->param.implement_block_diagonal_preconditioner_matrix_free;

  laplace_operator_data.kernel_data.IP_factor = this->param.IP_factor_pressure;

  // In cells partly covered by an immersed obstacle, the Laplace operator is the product of the
  // divergence, the inverse mass, and the gradient operator plus the difference between the penalty
  // term and the pressure jumps lifted to the velocity space. The latter has to be positive, which
  // requires a larger penalty factor than coercivity in case of low polynomial degrees.
  if(this->has_immersed_obstacle())
  {
    double const degree_u = this->param.degree_u;
    double const degree_p = this->param.get_degree_p(this->param.degree_u);
    double       factor   = 1.0;
    if(this->param.grid.element_type != ElementType::Simplex)
      factor =
        std::max(factor,
                 (degree_u + 1.0) * (degree_u + 2.0) / (2.0 * (degree_p + 1.0) * (degree_p + 1.0)));
    if(this->param.grid.element_type != ElementType::Hypercube)
      factor =
        std::max(factor,
                 (degree_u + 1.0) * (degree_u + dim) / ((degree_p + 1.0) * (degree_p + dim)));
    laplace_operator_data.kernel_data.IP_factor *= factor;
  }

  laplace_operator_data.cell_coefficient = this->immersed_obstacle_coefficient;

  laplace_operator.initialize(this->get_matrix_free(),
                              this->get_constraint_p(),
                              laplace_operator_data,
                              true /* assemble_matrix */);

  if(this->has_immersed_obstacle() and
     this->param.spatial_discretization == SpatialDiscretization::L2)
  {
    this->add_immersed_obstacle_to_laplace_operator(laplace_operator);
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::setup_preconditioner_pressure_poisson()
{
  // setup preconditioner
  if(this->param.preconditioner_pressure_poisson == PreconditionerPressurePoisson::None)
  {
    // do nothing, preconditioner will not be used
  }
  else if(this->param.preconditioner_pressure_poisson == PreconditionerPressurePoisson::PointJacobi)
  {
    if(laplace_operator_device != nullptr and
       this->param.preconditioner_device_pressure_poisson == Device::GPU)
    {
      preconditioner_pressure_poisson =
        std::make_shared<Portable::JacobiPreconditioner<Number>>(laplace_operator_device);
      preconditioner_pressure_poisson->update();
    }
    else
    {
      preconditioner_pressure_poisson =
        std::make_shared<JacobiPreconditioner<Poisson::LaplaceOperator<dim, Number, 1>>>(
          laplace_operator, true);
    }
  }
  else if(this->param.preconditioner_pressure_poisson == PreconditionerPressurePoisson::BlockJacobi)
  {
    preconditioner_pressure_poisson =
      std::make_shared<BlockJacobiPreconditioner<Poisson::LaplaceOperator<dim, Number, 1>>>(
        laplace_operator, true);
  }
  else if(this->param.preconditioner_pressure_poisson == PreconditionerPressurePoisson::Multigrid)
  {
    MultigridData mg_data;
    mg_data = this->param.multigrid_data_pressure_poisson;

    typedef Poisson::MultigridPreconditioner<dim, Number, 1> Multigrid;

    preconditioner_pressure_poisson = std::make_shared<Multigrid>(this->mpi_comm);

    std::shared_ptr<Multigrid> mg_preconditioner =
      std::dynamic_pointer_cast<Multigrid>(preconditioner_pressure_poisson);

    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      dirichlet_boundary_conditions = laplace_operator.get_data().bc->dirichlet_bc;

    typedef std::map<dealii::types::boundary_id, dealii::ComponentMask> Map_DBC_ComponentMask;
    Map_DBC_ComponentMask                                               dirichlet_bc_component_mask;

    if(laplace_operator_device != nullptr)
      mg_preconditioner->set_device(this->param.preconditioner_device_pressure_poisson);

    auto & dof_handler = this->get_dof_handler_p();
    mg_preconditioner->initialize(mg_data,
                                  this->grid,
                                  this->multigrid_mappings,
                                  dof_handler.get_fe(),
                                  laplace_operator.get_data(),
                                  this->param.ale_formulation,
                                  dirichlet_boundary_conditions,
                                  dirichlet_bc_component_mask);
  }
  else
  {
    AssertThrow(false,
                dealii::ExcMessage(
                  "Specified preconditioner for pressure Poisson equation not implemented"));
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::setup_solver_pressure_poisson()
{
  // initialize solver data
  bool constexpr compute_performance_metrics = false;
  bool constexpr compute_eigenvalues         = false;
  bool const use_preconditioner =
    this->param.preconditioner_pressure_poisson != PreconditionerPressurePoisson::None;

  typedef Krylov::
    KrylovSolver<Poisson::LaplaceOperator<dim, Number, 1>, PreconditionerBase<Number>, VectorType>
      SolverType;

  if(laplace_operator_device != nullptr)
  {
    pressure_poisson_solver =
      std::make_shared<Portable::KrylovSolver<Poisson::LaplaceOperator<dim, Number, 1>, Number>>(
        laplace_operator,
        laplace_operator_device,
        preconditioner_pressure_poisson.get(),
        this->param.solver_data_pressure_poisson,
        use_preconditioner,
        compute_performance_metrics);
    return;
  }

  // initialize solver
  pressure_poisson_solver = std::make_shared<SolverType>(laplace_operator,
                                                         preconditioner_pressure_poisson.get(),
                                                         this->param.solver_data_pressure_poisson,
                                                         use_preconditioner,
                                                         compute_performance_metrics,
                                                         compute_eigenvalues);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::setup_momentum_preconditioner()
{
  bool const preconditioner_on_device = momentum_operator_device != nullptr and
                                        this->param.preconditioner_device_momentum == Device::GPU;

  if(this->inverse_mass_immersed_obstacle != nullptr and
     this->param.preconditioner_momentum == MomentumPreconditioner::InverseMassMatrix)
  {
    momentum_preconditioner = this->inverse_mass_immersed_obstacle;
  }
  else if(preconditioner_on_device and
          this->param.spatial_discretization == SpatialDiscretization::L2 and
          this->param.preconditioner_momentum == MomentumPreconditioner::InverseMassMatrix)
  {
    momentum_preconditioner =
      create_inverse_mass_preconditioner_device(this->get_matrix_free(),
                                                this->get_dof_index_velocity(),
                                                this->get_quad_index_velocity_standard(),
                                                this->param.iterative_refinement_momentum());
  }
  else if(preconditioner_on_device and
          this->param.preconditioner_momentum == MomentumPreconditioner::PointJacobi)
  {
    momentum_preconditioner =
      std::make_shared<Portable::JacobiPreconditioner<Number>>(momentum_operator_device);
  }
  else if(this->param.preconditioner_momentum == MomentumPreconditioner::InverseMassMatrix)
  {
    InverseMassOperatorData<Number> inverse_mass_operator_data;
    inverse_mass_operator_data.dof_index  = this->get_dof_index_velocity();
    inverse_mass_operator_data.quad_index = this->get_quad_index_velocity_standard();
    inverse_mass_operator_data.parameters = this->param.inverse_mass_preconditioner;
    // overwrite invalid combination for HDIV, keep remaining parameters
    if(this->param.spatial_discretization == SpatialDiscretization::HDIV)
      inverse_mass_operator_data.parameters.implementation_type =
        InverseMassType::GlobalKrylovSolver;
    if(preconditioner_on_device)
      inverse_mass_operator_data.parameters.device = Device::GPU;

    momentum_preconditioner = std::make_shared<InverseMassPreconditioner<dim, dim, Number>>(
      this->get_matrix_free(),
      inverse_mass_operator_data,
      this->param.spatial_discretization == SpatialDiscretization::L2 ? nullptr :
                                                                        &this->get_constraint_u());
  }
  else if(this->param.preconditioner_momentum == MomentumPreconditioner::PointJacobi)
  {
    momentum_preconditioner =
      std::make_shared<JacobiPreconditioner<MomentumOperator<dim, Number>>>(this->momentum_operator,
                                                                            false);
  }
  else if(this->param.preconditioner_momentum == MomentumPreconditioner::BlockJacobi)
  {
    momentum_preconditioner =
      std::make_shared<BlockJacobiPreconditioner<MomentumOperator<dim, Number>>>(
        this->momentum_operator, false);
  }
  else if(this->param.preconditioner_momentum == MomentumPreconditioner::Multigrid)
  {
    typedef MultigridPreconditioner<dim, Number> Multigrid;

    momentum_preconditioner = std::make_shared<Multigrid>(this->mpi_comm);

    std::shared_ptr<Multigrid> mg_preconditioner =
      std::dynamic_pointer_cast<Multigrid>(momentum_preconditioner);

    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      dirichlet_boundary_conditions = this->momentum_operator.get_data().bc->dirichlet_bc;

    // We also need to add DirichletCached boundary conditions. From the
    // perspective of multigrid, there is no difference between standard
    // and cached Dirichlet BCs. Since multigrid does not need information
    // about inhomogeneous boundary data, we simply fill the map with
    // dealii::Functions::ZeroFunction for DirichletCached BCs.
    for(auto iter : this->momentum_operator.get_data().bc->dirichlet_cached_bc)
    {
      typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
        pair;

      dirichlet_boundary_conditions.insert(
        pair(iter, new dealii::Functions::ZeroFunction<dim>(dim)));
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

    if(momentum_operator_device != nullptr)
      mg_preconditioner->set_device(this->param.preconditioner_device_momentum);

    mg_preconditioner->initialize(this->param.multigrid_data_momentum,
                                  this->grid,
                                  this->multigrid_mappings,
                                  this->get_dof_handler_u().get_fe(),
                                  this->momentum_operator,
                                  this->param.multigrid_operator_type_momentum,
                                  this->momentum_operator.get_data().grad_div_problem,
                                  this->param.ale_formulation,
                                  dirichlet_boundary_conditions,
                                  dirichlet_bc_component_mask);
  }
  else
  {
    AssertThrow(this->param.preconditioner_momentum == MomentumPreconditioner::None,
                dealii::ExcNotImplemented());
  }

  if(this->momentum_equation_contains_outlet_models() and momentum_preconditioner != nullptr)
  {
    std::function<double()> scale_getter = nullptr;
    if(this->param.preconditioner_momentum == MomentumPreconditioner::InverseMassMatrix)
    {
      scale_getter = [this]() {
        return 1.0 /
               static_cast<double>(this->momentum_operator.get_scaling_factor_mass_operator());
      };
    }

    momentum_preconditioner = std::make_shared<WoodburyMomentumPreconditioner<dim, Number>>(
      momentum_preconditioner, this->reduced_order_port_operators, scale_getter);
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::setup_momentum_solver()
{
  // initialize solver data
  bool constexpr compute_performance_metrics = false;
  bool constexpr compute_eigenvalues         = false;
  bool const use_preconditioner =
    this->param.preconditioner_momentum != MomentumPreconditioner::None;

  typedef Krylov::
    KrylovSolver<MomentumOperator<dim, Number>, PreconditionerBase<Number>, VectorType>
      SolverType;

  // initialize solver
  if(momentum_operator_device != nullptr)
  {
    // The operator on the device already contains the identity rows.
    bool const rows_needed = use_preconditioner and this->has_velocity_dirichlet_normal_rows() and
                             not(momentum_preconditioner->is_implemented_on_device());
    if(rows_needed)
      momentum_preconditioner_rows = std::make_shared<PreconditionerWithIdentityRows<Number>>(
        *momentum_preconditioner, this->get_velocity_dirichlet_normal_dofs());

    momentum_linear_solver =
      std::make_shared<Portable::KrylovSolver<MomentumOperator<dim, Number>, Number>>(
        this->momentum_operator,
        momentum_operator_device,
        rows_needed ? momentum_preconditioner_rows.get() : momentum_preconditioner.get(),
        this->param.solver_data_momentum,
        use_preconditioner,
        compute_performance_metrics);
  }
  else if(this->has_velocity_dirichlet_normal_rows())
  {
    auto const & rows = this->get_velocity_dirichlet_normal_dofs();
    momentum_operator_rows =
      std::make_shared<OperatorWithIdentityRows<MomentumOperator<dim, Number>, VectorType>>(
        this->momentum_operator, rows);
    if(use_preconditioner)
      momentum_preconditioner_rows =
        std::make_shared<PreconditionerWithIdentityRows<Number>>(*momentum_preconditioner, rows);

    momentum_linear_solver = std::make_shared<
      Krylov::KrylovSolver<OperatorWithIdentityRows<MomentumOperator<dim, Number>, VectorType>,
                           PreconditionerBase<Number>,
                           VectorType>>(*momentum_operator_rows,
                                        momentum_preconditioner_rows.get(),
                                        this->param.solver_data_momentum,
                                        use_preconditioner,
                                        compute_performance_metrics,
                                        compute_eigenvalues);
  }
  else if(this->velocity_operators_single != nullptr and
          this->velocity_operators_single->get_momentum_operator() != nullptr)
  {
    if constexpr(std::is_same_v<Number, double>)
      momentum_linear_solver =
        std::make_shared<Krylov::KrylovSolverMixedPrecision<MomentumOperator<dim, Number>,
                                                            MomentumOperator<dim, float>>>(
          this->momentum_operator,
          *this->velocity_operators_single->get_momentum_operator(),
          momentum_preconditioner.get(),
          this->param.preconditioner_momentum == MomentumPreconditioner::InverseMassMatrix and
              this->inverse_mass_immersed_obstacle == nullptr ?
            this->velocity_operators_single->get_inverse_mass_preconditioner() :
            nullptr,
          this->param.solver_data_momentum,
          use_preconditioner,
          [this]() {
            this->velocity_operators_single->update_momentum_operator(this->momentum_operator);
          });
  }
  else
  {
    momentum_linear_solver = std::make_shared<SolverType>(this->momentum_operator,
                                                          momentum_preconditioner.get(),
                                                          this->param.solver_data_momentum,
                                                          use_preconditioner,
                                                          compute_performance_metrics,
                                                          compute_eigenvalues);
  }

  // Navier-Stokes equations with an implicit treatment of the convective term
  if(this->param.nonlinear_problem_has_to_be_solved())
  {
    // nonlinear_operator
    nonlinear_operator.initialize(*this);

    // setup Newton solver
    momentum_newton_solver = std::make_shared<Newton::Solver<VectorType,
                                                             NonlinearMomentumOperator<dim, Number>,
                                                             MomentumOperator<dim, Number>,
                                                             Krylov::SolverBase<VectorType>>>(
      this->param.newton_solver_data_momentum,
      nonlinear_operator,
      this->momentum_operator,
      *momentum_linear_solver);
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::rhs_add_viscous_term(VectorType & dst,
                                                             double const time) const
{
  this->viscous_operator.set_time(time);
  this->viscous_operator.rhs_add(dst);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::update_penalty_terms_momentum_step(
  VectorType const & velocity)
{
  if(this->param.use_divergence_penalty)
    this->div_penalty_operator.update(velocity);
  if(this->param.use_continuity_penalty)
    this->conti_penalty_operator.update(velocity);

  this->momentum_operator.update_penalty_parameters(velocity);

  if constexpr(std::is_same_v<Number, double>)
    if(this->velocity_operators_single != nullptr)
      this->velocity_operators_single->update_penalty_parameters(velocity);

  std::shared_ptr<PreconditionerBase<Number>> preconditioner = momentum_preconditioner;
  if(auto const woodbury =
       std::dynamic_pointer_cast<WoodburyMomentumPreconditioner<dim, Number>>(preconditioner))
    preconditioner = woodbury->get_inner_preconditioner();
  if(auto const multigrid =
       std::dynamic_pointer_cast<MultigridPreconditioner<dim, Number>>(preconditioner))
    multigrid->set_penalty_velocity(velocity);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::rhs_add_convective_term(
  VectorType &       dst,
  VectorType const & transport_velocity,
  double const       time) const
{
  transport_velocity.update_ghost_values();
  this->convective_operator.set_velocity_ptr(transport_velocity);
  this->convective_operator.set_time(time);
  this->convective_operator.rhs_add(dst);

  // Boundary values of the transport velocity in the momentum operator depend
  // on the time, see ConvectiveKernelData.
  this->momentum_operator.set_time(time);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::do_rhs_ppe_laplace_add(VectorType &   dst,
                                                               double const & time) const
{
  this->laplace_operator.set_time(time);
  this->laplace_operator.rhs_add(dst);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::rhs_ppe_laplace_add_viscous_stress(
  VectorType &       dst,
  VectorType const & velocity,
  VectorType const & viscosity) const
{
  // the values are needed at the quadrature points of the pressure Laplace
  // operator
  unsigned int const quad_index = this->get_quad_index_pressure();

  FaceIntegratorMixed<dim, dim, Number> integrator_velocity_mixed(this->get_matrix_free(),
                                                                  true,
                                                                  this->get_dof_index_velocity(),
                                                                  quad_index);
  FaceIntegratorMixed<dim, 1, Number>   integrator_viscosity(this->get_matrix_free(),
                                                           true,
                                                           this->get_dof_index_velocity_scalar(),
                                                           quad_index);

  bool const divergence_formulation =
    this->param.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation;

  // the shared DoFs of H(div) elements need ghost values
  bool const velocity_has_ghosts = velocity.has_ghost_elements();
  if(not velocity_has_ghosts)
    velocity.update_ghost_values();

  auto const face_values = [&](unsigned int const                                      face,
                               dealii::AlignedVector<dealii::Tensor<0, dim, scalar>> & values) {
    BoundaryTypeP const boundary_type = this->boundary_descriptor->pressure->get_boundary_type(
      this->get_matrix_free().get_boundary_id(face));

    if(boundary_type != BoundaryTypeP::Dirichlet)
      return;

    integrator_velocity_mixed.reinit(face);
    FaceIntegratorU & integrator_velocity = integrator_velocity_mixed.get();
    integrator_velocity.gather_evaluate(velocity, dealii::EvaluationFlags::gradients);

    integrator_viscosity.reinit(face);
    integrator_viscosity.gather_evaluate(viscosity, dealii::EvaluationFlags::values);

    for(unsigned int q = 0; q < integrator_velocity.n_q_points; ++q)
    {
      tensor const grad_u = integrator_velocity.get_gradient(q);
      vector const normal = integrator_velocity.normal_vector(q);

      vector const grad_u_normal = divergence_formulation ?
                                     vector((grad_u + transpose(grad_u)) * normal) :
                                     vector(grad_u * normal);

      values[q] = integrator_viscosity.get_value(q) * (normal * grad_u_normal);
    }
  };

  this->laplace_operator.rhs_add_dirichlet_bc_from_face_values(dst, face_values);

  if(not velocity_has_ghosts)
    velocity.zero_out_ghost_values();
}

template<int dim, typename Number>
unsigned int
OperatorProjectionMethods<dim, Number>::do_solve_pressure(VectorType &       dst,
                                                          VectorType const & src,
                                                          bool const update_preconditioner) const
{
  // Check multigrid algorithm
  //  std::shared_ptr<MultigridPoisson> mg_preconditioner
  //    = std::dynamic_pointer_cast<MultigridPoisson>(preconditioner_pressure_poisson);
  //
  //  CheckMultigrid<dim, Number, Poisson::LaplaceOperator<dim, Number>, MultigridPoisson,
  //  MultigridNumber>
  //    check_multigrid(this->laplace_operator, mg_preconditioner, this->mpi_comm);
  //  check_multigrid.check();

  // Use multigrid as a solver (use double precision here)
  //  std::shared_ptr<MultigridPoisson> mg_preconditioner
  //    = std::dynamic_pointer_cast<MultigridPoisson>(preconditioner_pressure_poisson);
  //  unsigned int n_iter = mg_preconditioner->solve(dst,src);

  // update preconditioner
  this->pressure_poisson_solver->update_preconditioner(update_preconditioner);

  // call pressure Poisson solver
  unsigned int n_iter = this->pressure_poisson_solver->solve(dst, src);

  return n_iter;
}


template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::apply_laplace_operator(VectorType &       dst,
                                                               VectorType const & src) const
{
  this->laplace_operator.vmult(dst, src);
}

template<int dim, typename Number>
unsigned int
OperatorProjectionMethods<dim, Number>::solve_linear_momentum_equation(
  VectorType &       solution,
  VectorType const & rhs,
  VectorType const & transport_velocity,
  bool const &       update_preconditioner,
  double const &     scaling_factor_mass)
{
  // We do not need to set the time here, because time affects the operator only in the form of
  // boundary conditions. The result of such boundary condition evaluations is handed over to this
  // function via the vector rhs.
  this->momentum_operator.set_scaling_factor_mass_operator(scaling_factor_mass);

  if(momentum_operator_device != nullptr and
     (this->param.viscosity_is_variable() or scaling_factor_mass != scaling_factor_mass_device))
  {
    momentum_operator_device->set_update_needed(false /* geometry_has_changed */);
    scaling_factor_mass_device = scaling_factor_mass;
  }

  // linearly implicit convective term
  if(this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
  {
    this->momentum_operator.set_solution_linearization(transport_velocity);
  }

  this->momentum_linear_solver->update_preconditioner(update_preconditioner);

  // initial guess for the identity rows, see
  // has_velocity_dirichlet_normal_rows()
  if(this->has_velocity_dirichlet_normal_rows())
    copy_identity_rows(solution, rhs, this->get_velocity_dirichlet_normal_dofs());

  auto linear_iterations = this->momentum_linear_solver->solve(solution, rhs);

  return linear_iterations;
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::apply_linear_momentum_operator(
  VectorType &       dst,
  VectorType const & src,
  VectorType const & transport_velocity,
  double const &     scaling_factor_mass)
{
  // same operator setup as in `solve_linear_momentum_equation()`
  this->momentum_operator.set_scaling_factor_mass_operator(scaling_factor_mass);

  if(this->param.convective_problem() and
     this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
  {
    this->momentum_operator.set_solution_linearization(transport_velocity);
  }

  this->momentum_operator.vmult(dst, src);
}

template<int dim, typename Number>
std::tuple<unsigned int, unsigned int>
OperatorProjectionMethods<dim, Number>::solve_nonlinear_momentum_equation(
  VectorType &       dst,
  VectorType const & rhs_vector,
  double const &     time,
  bool const &       update_preconditioner,
  double const &     scaling_factor_mass)
{
  // update nonlinear operator
  this->nonlinear_operator.update(rhs_vector, time, scaling_factor_mass);

  // Set time and scaling_factor_mass for linear operator
  this->momentum_operator.set_time(time);
  this->momentum_operator.set_scaling_factor_mass_operator(scaling_factor_mass);

  // initial guess for the identity rows, see
  // has_velocity_dirichlet_normal_rows()
  if(this->has_velocity_dirichlet_normal_rows())
    copy_identity_rows(dst, rhs_vector, this->get_velocity_dirichlet_normal_dofs());

  // Solve nonlinear problem
  Newton::UpdateData update;
  update.do_update                = update_preconditioner;
  update.update_every_newton_iter = this->param.update_preconditioner_momentum_every_newton_iter;

  std::tuple<unsigned int, unsigned int> iter = this->momentum_newton_solver->solve(dst, update);

  // The Newton solver uses dst as linearization point with ghost values.
  dst.zero_out_ghost_values();

  return iter;
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::evaluate_nonlinear_residual(
  VectorType &       dst,
  VectorType const & src,
  VectorType const * rhs_vector,
  double const &     time,
  double const &     scaling_factor_mass) const
{
  // update implicitly coupled viscosity
  if(this->param.nonlinear_viscous_problem())
  {
    this->update_viscosity(src);
  }

  this->mass_operator_momentum.apply_scale(dst, scaling_factor_mass, src);

  // implicitly treated convective term
  if(this->param.implicit_nonlinear_convective_problem())
  {
    this->convective_operator.evaluate_nonlinear_operator_add(dst, src, time);
  }

  // viscous term
  this->viscous_operator.set_time(time);
  this->viscous_operator.evaluate_add(dst, src);

  // the velocity of the obstacle is part of rhs_vector
  this->apply_immersed_obstacle_add(dst, src);

  // penalty terms, the boundary data are part of rhs_vector
  if(this->param.penalty_terms_in_momentum_equation())
    this->apply_penalty_terms_add(dst, src);

  if(this->reduced_order_port_operators.is_momentum_coupling_active())
    this->reduced_order_port_operators.apply_momentum_add(dst, src);

  // rhs vector
  dst.add(-1.0, *rhs_vector);

  // identity rows, see has_velocity_dirichlet_normal_rows()
  if(this->has_velocity_dirichlet_normal_rows())
    for(auto const row : this->get_velocity_dirichlet_normal_dofs())
      dst(row) = src(row) - (*rhs_vector)(row);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::evaluate_linearized_residual(
  VectorType &       dst,
  VectorType const & src,
  VectorType const & transport_velocity,
  VectorType const * rhs_vector,
  double const &     time,
  double const &     scaling_factor_mass)
{
  // update implicitly coupled viscosity
  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
  {
    this->update_viscosity(src);
  }

  this->mass_operator_momentum.apply_scale(dst, scaling_factor_mass, src);

  // convective term
  if(this->param.convective_problem())
  {
    if(this->param.solver_type == SolverType::Steady or
       (this->param.solver_type == SolverType::Unsteady and
        (this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::Implicit)))
    {
      AssertThrow(false, dealii::ExcMessage("This should never be called."));
      this->convective_operator.evaluate_nonlinear_operator_add(dst, src, time);
    }
    else if(this->param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
    {
      transport_velocity.update_ghost_values();
      this->convective_operator.set_velocity_ptr(transport_velocity);
      this->convective_operator.set_time(time);
      this->convective_operator.apply_add(dst, src);
      // rhs_add() adds the inhomogeneous boundary terms with a negative sign
      // (right-hand side), the residual needs them with a positive sign
      VectorType inhomogeneous_terms;
      inhomogeneous_terms.reinit(dst);
      this->convective_operator.rhs_add(inhomogeneous_terms);
      dst.add(-1.0, inhomogeneous_terms);
    }
    // The explicit convective term is contained in rhs_vector.
  }

  // viscous term
  this->viscous_operator.set_time(time);
  this->viscous_operator.evaluate_add(dst, src);

  // the velocity of the obstacle is part of rhs_vector
  this->apply_immersed_obstacle_add(dst, src);

  // penalty terms, the boundary data are part of rhs_vector
  if(this->param.penalty_terms_in_momentum_equation())
    this->apply_penalty_terms_add(dst, src);

  if(this->reduced_order_port_operators.is_momentum_coupling_active())
    this->reduced_order_port_operators.apply_momentum_add(dst, src);

  // rhs vector
  dst.add(-1.0, *rhs_vector);

  // identity rows, see has_velocity_dirichlet_normal_rows()
  if(this->has_velocity_dirichlet_normal_rows())
    for(auto const row : this->get_velocity_dirichlet_normal_dofs())
      dst(row) = src(row) - (*rhs_vector)(row);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::apply_projection_operator(VectorType &       dst,
                                                                  VectorType const & src) const
{
  AssertThrow(this->projection_operator.get() != 0,
              dealii::ExcMessage("Projection operator is not initialized correctly."));

  this->projection_operator->vmult(dst, src);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::rhs_ppe_nbc_numerical_time_derivative_add(
  VectorType &       dst,
  VectorType const & acceleration) const
{
  this->get_matrix_free().loop(&This::cell_loop_empty,
                               &This::face_loop_empty,
                               &This::local_rhs_ppe_nbc_numerical_time_derivative_add_boundary_face,
                               this,
                               dst,
                               acceleration,
                               false /* zero_dst_vector */,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::
  local_rhs_ppe_nbc_numerical_time_derivative_add_boundary_face(
    dealii::MatrixFree<dim, Number> const & data,
    VectorType &                            dst,
    VectorType const &                      acceleration,
    Range const &                           face_range) const
{
  unsigned int dof_index_velocity  = this->get_dof_index_velocity();
  unsigned int dof_index_pressure  = this->get_dof_index_pressure();
  unsigned int quad_index_velocity = this->get_quad_index_velocity_standard();

  FaceIntegratorU integrator_velocity(
    data, face_range, true, dof_index_velocity, quad_index_velocity);
  FaceIntegratorP integrator_pressure(
    data, face_range, true, dof_index_pressure, quad_index_velocity);

  for(unsigned int face = face_range.first; face < face_range.second; face++)
  {
    dealii::types::boundary_id boundary_id = data.get_boundary_id(face);
    BoundaryTypeP              boundary_type =
      this->boundary_descriptor->pressure->get_boundary_type(boundary_id);

    if(boundary_type == BoundaryTypeP::Neumann)
    {
      integrator_velocity.reinit(face);
      integrator_velocity.gather_evaluate(acceleration, dealii::EvaluationFlags::values);

      integrator_pressure.reinit(face);

      for(unsigned int q = 0; q < integrator_pressure.n_q_points; ++q)
      {
        vector normal = integrator_velocity.normal_vector(q);
        vector dudt   = integrator_velocity.get_value(q);
        scalar h      = -normal * dudt;

        integrator_pressure.submit_value(h, q);
      }

      integrator_pressure.integrate_scatter(dealii::EvaluationFlags::values, dst);
    }
    else if(boundary_type == BoundaryTypeP::Dirichlet)
    {
      // Nothing to do.
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage("Boundary type of face is invalid or not implemented."));
    }
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::interpolate_velocity_dirichlet_bc(VectorType &   dst,
                                                                          double const & time) const
{
  this->evaluation_time = time;

  dst = 0.0;

  // HDIV: the Dirichlet data enters the projection methods via its normal
  // component only, which is given by the normal DoFs on Dirichlet boundaries
  if(this->param.spatial_discretization == SpatialDiscretization::HDIV)
  {
    this->set_velocity_dirichlet_normal_values(dst, time);
    return;
  }

  VectorType src_dummy;
  this->get_matrix_free().loop(&This::cell_loop_empty,
                               &This::face_loop_empty,
                               &This::local_interpolate_velocity_dirichlet_bc_boundary_face,
                               this,
                               dst,
                               src_dummy,
                               false /* zero_dst_vector */,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::local_interpolate_velocity_dirichlet_bc_boundary_face(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &,
  Range const & face_range) const
{
  unsigned int const dof_index  = this->get_dof_index_velocity();
  unsigned int const quad_index = this->get_quad_index_velocity_nodal_points();

  FaceIntegratorU integrator(matrix_free, face_range, true, dof_index, quad_index);

  for(unsigned int face = face_range.first; face < face_range.second; face++)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);

    BoundaryTypeU const boundary_type =
      this->boundary_descriptor->velocity->get_boundary_type(boundary_id);

    if(boundary_type == BoundaryTypeU::Dirichlet or boundary_type == BoundaryTypeU::DirichletCached)
    {
      integrator.reinit(face);
      integrator.read_dof_values(dst);

      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        unsigned int const local_face_number = matrix_free.get_face_info(face).interior_face_no;

        unsigned int const index =
          integrator.get_shape_info().face_to_cell_index_nodal[local_face_number][q];

        vector g = vector();

        if(boundary_type == BoundaryTypeU::Dirichlet)
        {
          auto bc = this->boundary_descriptor->velocity->dirichlet_bc.find(boundary_id)->second;
          auto q_points = integrator.quadrature_point(q);

          g = FunctionEvaluator<1, dim, Number>::value(*bc, q_points, this->evaluation_time);
        }
        else if(boundary_type == BoundaryTypeU::DirichletCached)
        {
          auto bc = this->boundary_descriptor->velocity->get_dirichlet_cached_data();

          g = FunctionEvaluator<1, dim, Number>::value(*bc, face, q, quad_index);
        }
        else
        {
          AssertThrow(false, dealii::ExcMessage("Not implemented."));
        }

        integrator.submit_dof_value(g, index);
      }

      integrator.set_dof_values(dst);
    }
    else
    {
      AssertThrow(boundary_type == BoundaryTypeU::Neumann or
                    boundary_type == BoundaryTypeU::Symmetry,
                  dealii::ExcMessage("BoundaryTypeU not implemented."));
    }
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::update_pressure_poisson_preconditioner(
  bool const update_preconditioner) const
{
  if(pressure_poisson_solver.get() != nullptr)
    pressure_poisson_solver->update_preconditioner(update_preconditioner);
  if(update_preconditioner)
    this->reduced_order_port_operators.invalidate_ppe_preconditioner_cache();
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::apply_pressure_poisson_preconditioner(
  VectorType &       dst,
  VectorType const & src) const
{
  if(preconditioner_pressure_poisson.get() != nullptr)
  {
    if(preconditioner_pressure_poisson->needs_update())
    {
      preconditioner_pressure_poisson->update();
      this->reduced_order_port_operators.invalidate_ppe_preconditioner_cache();
    }
    preconditioner_pressure_poisson->vmult(dst, src);
    if(laplace_operator.operator_is_singular())
      dealii::VectorTools::subtract_mean_value(dst);
  }
  else
  {
    dst.copy_locally_owned_data_from(src);
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::prepare_implicit_port_ppe_step(
  VectorType const & r_proj_base,
  double const       dt_over_gamma0,
  bool const         use_penalized_projection) const
{
  if(use_penalized_projection and
     (this->param.use_divergence_penalty or this->param.use_continuity_penalty))
  {
    auto const apply_penalized_proj = [this](VectorType & dst, VectorType const & src) {
      this->apply_inverse_mass_operator_dirichlet_normal(dst, src);
      this->solve_projection(dst, src, this->param.update_preconditioner_projection);
    };
    this->reduced_order_port_operators.prepare_ppe_step(this->laplace_operator,
                                                        r_proj_base,
                                                        dt_over_gamma0,
                                                        apply_penalized_proj);
  }
  else if(this->has_immersed_obstacle())
  {
    this->reduced_order_port_operators.prepare_ppe_step(
      this->laplace_operator,
      r_proj_base,
      dt_over_gamma0,
      [this](VectorType & dst, VectorType const & src) {
        this->apply_inverse_mass_operator_dirichlet_normal(dst, src);
      });
  }
  else
  {
    this->reduced_order_port_operators.prepare_ppe_step(this->laplace_operator,
                                                        r_proj_base,
                                                        dt_over_gamma0);
  }
}

template<int dim, typename Number>
unsigned int
OperatorProjectionMethods<dim, Number>::do_solve_pressure_with_implicit_ports(
  VectorType &       dst,
  VectorType const & src,
  bool const         update_preconditioner) const
{
  unsigned int n_iter = this->do_solve_pressure(dst, src, update_preconditioner);
  if(this->reduced_order_port_operators.has_implicit_coupling())
  {
    SolverData const & solver_data = this->param.solver_data_pressure_poisson;
    double const       tolerance =
      std::max(solver_data.abs_tol, 0.1 * solver_data.rel_tol * src.l2_norm());
    n_iter += this->reduced_order_port_operators.apply_exact_ppe_woodbury_correction(
      dst, this->laplace_operator, preconditioner_pressure_poisson.get(), tolerance);
    this->reduced_order_port_operators.update_network_trial_from_ppe_solution(dst);
  }
  return n_iter;
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::apply_monolithic_ppe_operator_with_ports(
  VectorType &       dst,
  VectorType const & src) const
{
  this->laplace_operator.vmult(dst, src);
  if(this->reduced_order_port_operators.has_implicit_coupling())
    this->reduced_order_port_operators.apply_monolithic_ppe_operator_add(dst, src);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::apply_monolithic_ppe_preconditioner_with_ports(
  VectorType &       dst,
  VectorType const & src,
  bool const         include_ports) const
{
  this->apply_pressure_poisson_preconditioner(dst, src);
  if(include_ports and this->reduced_order_port_operators.has_implicit_coupling())
  {
    this->reduced_order_port_operators.apply_monolithic_ppe_preconditioner_correction(
      dst, this->laplace_operator, preconditioner_pressure_poisson.get());
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::update_implicit_ports_from_ppe_solution(
  VectorType const & phi) const
{
  if(this->reduced_order_port_operators.has_implicit_coupling())
    this->reduced_order_port_operators.update_network_trial_from_ppe_solution(phi);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::apply_harmonic_port_pressure_shift(
  VectorType &                pressure,
  std::vector<double> const & delta_gp) const
{
  if(this->reduced_order_port_operators.has_implicit_coupling())
  {
    SolverData const & solver_data = this->param.solver_data_pressure_poisson;
    this->reduced_order_port_operators.apply_harmonic_port_pressure_shift(
      pressure,
      delta_gp,
      this->laplace_operator,
      preconditioner_pressure_poisson.get(),
      solver_data.abs_tol,
      0.1 * solver_data.rel_tol);
  }
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::compute_divergence_correction(
  VectorType &       correction,
  VectorType &       rhs,
  VectorType const & velocity,
  double const       time,
  double const       gamma0_over_dt) const
{
  VectorType divergence;
  this->initialize_vector_pressure(divergence);
  divergence = 0.0;
  this->evaluate_velocity_divergence_term(divergence, velocity, time);

  this->reduced_order_port_operators.update_flow_rate_divergence(
    divergence, this->laplace_operator, preconditioner_pressure_poisson.get());

  // Remove the constant from the integrated divergence and not from its nodal values, whose
  // mean value is not the one of the function. The latter is unstable for high degrees.
  if(this->is_pressure_level_undefined())
    dealii::VectorTools::subtract_mean_value(divergence);

  this->initialize_vector_pressure(correction);

  // The viscous part is the one of the rotational pressure-correction scheme.
  this->initialize_vector_pressure(rhs);
  if(this->param.viscous_problem())
  {
    inverse_mass_divergence_correction.apply(correction, divergence);
    laplace_operator.vmult(rhs, correction);
    rhs.sadd(static_cast<Number>(this->param.viscosity),
             static_cast<Number>(gamma0_over_dt),
             divergence);
  }
  else
  {
    rhs.equ(static_cast<Number>(gamma0_over_dt), divergence);
  }
  inverse_mass_divergence_correction.apply(correction, rhs);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::update_divergence_correction(
  VectorType &       divergence_correction,
  VectorType const & velocity,
  double const       time,
  double const       gamma0_over_dt) const
{
  VectorType correction, rhs;
  compute_divergence_correction(correction, rhs, velocity, time, gamma0_over_dt);

  // The factor is between 0 and 1. The order of accuracy does not depend on it. Small
  // factors need more time steps to become effective, large factors reduce the critical time
  // step size, for consistent splitting more than for dual splitting.
  double const factor =
    this->param.temporal_discretization == TemporalDiscretization::BDFConsistentSplitting ? 0.25 :
                                                                                            0.5;
  divergence_correction.add(static_cast<Number>(factor), correction);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::rhs_ppe_divergence_correction_add(
  VectorType &       dst,
  VectorType const & divergence_correction) const
{
  VectorType temp;
  this->initialize_vector_pressure(temp);
  mass_operator_divergence_correction.vmult(temp, divergence_correction);
  dst.add(static_cast<Number>(-1.0), temp);
}

template<int dim, typename Number>
void
OperatorProjectionMethods<dim, Number>::set_jfnk_probe_mode(bool const            active,
                                                            double const          probe_rel_tol,
                                                            double const          probe_abs_tol,
                                                            RelTolReference const probe_rel_tol_ref,
                                                            bool const allow_relaxation) const
{
  bool const was_active          = this->probe_mode_active;
  bool const has_momentum_newton = (momentum_newton_solver.get() != nullptr);

  double const effective_newton_rel_tol =
    allow_relaxation ? (this->param.nonlinear_viscous_problem() ? std::max(probe_rel_tol, 1.e-4) :
                                                                  std::max(probe_rel_tol, 1.e-8)) :
                       probe_rel_tol;

  auto const combine_rel_tol = [allow_relaxation](double const saved_tol, double const target_tol) {
    return allow_relaxation ? std::max(saved_tol, target_tol) : std::min(saved_tol, target_tol);
  };

  auto const combine_abs_tol = [allow_relaxation, probe_rel_tol_ref](double const saved_tol,
                                                                     double const target_tol) {
    if(target_tol <= 0.0)
      return saved_tol;
    if(allow_relaxation)
      return std::max(saved_tol, target_tol);
    double const combined = std::min(saved_tol, target_tol);
    return probe_rel_tol_ref == RelTolReference::InitialResidual ? std::max(combined, 1.e-14) :
                                                                   combined;
  };

  auto const configure_probe_solver =
    [&](std::shared_ptr<Krylov::SolverBase<VectorType>> const & solver,
        SolverData &                                            saved_data,
        bool const                                              is_inner_newton_linear,
        bool const                                              forbid_rel_relaxation = false) {
      if(solver.get() == nullptr)
        return;

      if(active)
      {
        if(not was_active)
          saved_data = solver->get_solver_data();
        SolverData probe = saved_data;
        probe.abs_tol =
          forbid_rel_relaxation ?
            std::min(saved_data.abs_tol, probe_abs_tol > 0.0 ? probe_abs_tol : 1.e-20) :
            combine_abs_tol(saved_data.abs_tol, probe_abs_tol);
        if(is_inner_newton_linear)
        {
          double const target_lin_rel = (allow_relaxation and not forbid_rel_relaxation) ?
                                          std::max(1.e-4, 0.1 * effective_newton_rel_tol) :
                                          0.1 * effective_newton_rel_tol;
          probe.rel_tol               = (allow_relaxation and not forbid_rel_relaxation) ?
                                          std::max(saved_data.rel_tol, target_lin_rel) :
                                          std::min(saved_data.rel_tol, target_lin_rel);
        }
        else
        {
          probe.rel_tol           = (allow_relaxation and not forbid_rel_relaxation) ?
                                      std::max(saved_data.rel_tol, probe_rel_tol) :
                                      std::min(saved_data.rel_tol, probe_rel_tol);
          probe.rel_tol_reference = probe_rel_tol_ref;
        }
        solver->set_solver_data(probe);
      }
      else if(was_active)
      {
        solver->set_solver_data(saved_data);
      }
    };

  // When implicit reduced-order ports are active, `apply_exact_ppe_woodbury_correction`
  // subtracts the rank-M harmonic lift from `L_p^{-1} r_base` (which scales with
  // `R_eff * Q_base`); keep full PPE CG accuracy during JFNK probes so Woodbury
  // cancellation never amplifies coarse-tolerance CG noise.
  bool const keep_tight_ppe = this->reduced_order_port_operators.has_implicit_coupling();
  configure_probe_solver(pressure_poisson_solver, saved_ppe_solver_data, false, keep_tight_ppe);
  configure_probe_solver(momentum_linear_solver,
                         saved_momentum_linear_solver_data,
                         has_momentum_newton);

  if(has_momentum_newton)
  {
    if(active)
    {
      if(not was_active)
        saved_momentum_newton_solver_data = momentum_newton_solver->get_solver_data();
      Newton::SolverData probe = saved_momentum_newton_solver_data;
      probe.abs_tol = combine_abs_tol(saved_momentum_newton_solver_data.abs_tol, probe_abs_tol);
      probe.rel_tol =
        combine_rel_tol(saved_momentum_newton_solver_data.rel_tol, effective_newton_rel_tol);
      momentum_newton_solver->set_solver_data(probe);
    }
    else if(was_active)
    {
      momentum_newton_solver->set_solver_data(saved_momentum_newton_solver_data);
    }
  }

  this->probe_mode_active = active;
  Base::set_jfnk_probe_mode(
    active, probe_rel_tol, probe_abs_tol, probe_rel_tol_ref, allow_relaxation);
}

template class OperatorProjectionMethods<2, float>;
template class OperatorProjectionMethods<2, double>;

template class OperatorProjectionMethods<3, float>;
template class OperatorProjectionMethods<3, double>;

} // namespace IncNS
} // namespace ExaDG
