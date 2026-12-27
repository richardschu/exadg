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

// deal.II
#include <deal.II/numerics/vector_tools_constraints.h>

// ExaDG
#include <exadg/functions_and_boundary_conditions/interpolate.h>
#include <exadg/grid/grid_data.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/matrix_free/portable/quadrature_point_operator.h>
#include <exadg/operators/constraints.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/quadrature.h>
#include <exadg/solvers_and_preconditioners/portable/krylov_solver.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_amg.h>
#include <exadg/solvers_and_preconditioners/solvers/iterative_solvers_dealii_wrapper.h>
#include <exadg/structure/device/material_tangent.h>
#include <exadg/structure/preconditioners/multigrid_preconditioner.h>
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/structure/time_integration/time_int_gen_alpha.h>
#include <exadg/time_integration/restart.h>
#include <exadg/utilities/exceptions.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
Operator<dim, Number>::Operator(
  std::shared_ptr<Grid<dim> const>                      grid_in,
  std::shared_ptr<dealii::Mapping<dim> const>           mapping_in,
  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings_in,
  std::shared_ptr<BoundaryDescriptor<dim> const>        boundary_descriptor_in,
  std::shared_ptr<FieldFunctions<dim> const>            field_functions_in,
  std::shared_ptr<MaterialDescriptor const>             material_descriptor_in,
  Parameters const &                                    param_in,
  std::string const &                                   field_in,
  bool const                                            setup_scalar_field_postprocessing_in,
  bool const                                            setup_vector_field_postprocessing_in,
  MPI_Comm const &                                      mpi_comm_in)
  : dealii::EnableObserverPointer(),
    grid(grid_in),
    mapping(mapping_in),
    multigrid_mappings(multigrid_mappings_in),
    boundary_descriptor(boundary_descriptor_in),
    field_functions(field_functions_in),
    material_descriptor(material_descriptor_in),
    param(param_in),
    field(field_in),
    dof_handler(*grid_in->triangulation),
    setup_scalar_field_postprocessing(setup_scalar_field_postprocessing_in),
    setup_vector_field_postprocessing(setup_vector_field_postprocessing_in),
    mpi_comm(mpi_comm_in),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm_in) == 0)
{
  pcout << std::endl << "Construct elasticity operator ..." << std::endl;

  initialize_dof_handler_and_constraints();

  pcout << std::endl << "... done!" << std::endl;
}

template<int dim, typename Number>
void
Operator<dim, Number>::initialize_dof_handler_and_constraints()
{
  // create finite element
  fe = create_finite_element<dim>(param.grid.element_type, false /* is_dg */, dim, param.degree);

  // enumerate degrees of freedom
  distribute_dofs(dof_handler, *fe);

  initialize_affine_constraints(*mapping);

  pcout << std::endl
        << "Continuous Galerkin finite element discretization:" << std::endl
        << std::endl;

  print_parameter(pcout, "degree of 1D polynomials", param.degree);
  print_parameter(pcout, "number of dofs per cell", fe->max_dofs_per_cell());
  print_parameter(pcout, "number of dofs (total)", dof_handler.n_dofs());

  // Set up finite element, DoF handler and constraints of scalar postprocessing field.
  if(setup_scalar_field_postprocessing)
  {
    bool constexpr scalar_field_is_dg = true;
    fe_scalar_postprocessing          = create_finite_element<dim>(param.grid.element_type,
                                                          scalar_field_is_dg /* is_dg */,
                                                          1 /* n_components */,
                                                          param.degree);

    if(dof_handler_scalar_postprocessing == nullptr)
    {
      dof_handler_scalar_postprocessing =
        std::make_shared<dealii::DoFHandler<dim>>(*grid->triangulation);
    }
    distribute_dofs(*dof_handler_scalar_postprocessing, *fe_scalar_postprocessing);

    // Set up hanging node and periodicity constraints for scalar field.
    affine_constraints_periodicity_and_hanging_nodes_scalar_postprocessing.clear();
    if(not scalar_field_is_dg)
    {
      add_hanging_node_and_periodicity_constraints(
        affine_constraints_periodicity_and_hanging_nodes_scalar_postprocessing,
        *this->grid,
        *dof_handler_scalar_postprocessing);
    }
    affine_constraints_periodicity_and_hanging_nodes_scalar_postprocessing.close();

    pcout << std::endl
          << "Discontinuous Galerkin finite element discretization of scalar field:" << std::endl
          << std::endl;

    print_parameter(pcout, "degree of 1D polynomials", param.degree);
    print_parameter(pcout,
                    "number of dofs per cell",
                    fe_scalar_postprocessing->max_dofs_per_cell());
    print_parameter(pcout, "number of dofs (total)", dof_handler_scalar_postprocessing->n_dofs());
  }

  // Set up finite element, DoF handler and constraints of vector postprocessing field.
  if(setup_vector_field_postprocessing)
  {
    bool constexpr vector_field_is_dg = true;
    fe_vector_postprocessing          = create_finite_element<dim>(param.grid.element_type,
                                                          vector_field_is_dg /* is_dg */,
                                                          dim /* n_components */,
                                                          param.degree);

    if(dof_handler_vector_postprocessing == nullptr)
    {
      dof_handler_vector_postprocessing =
        std::make_shared<dealii::DoFHandler<dim>>(*grid->triangulation);
    }
    distribute_dofs(*dof_handler_vector_postprocessing, *fe_vector_postprocessing);

    // Set up hanging node and periodicity constraints for vector field.
    affine_constraints_periodicity_and_hanging_nodes_scalar_postprocessing.clear();
    if(not vector_field_is_dg)
    {
      add_hanging_node_and_periodicity_constraints(
        affine_constraints_periodicity_and_hanging_nodes_vector_postprocessing,
        *this->grid,
        *dof_handler_vector_postprocessing);
    }
    affine_constraints_periodicity_and_hanging_nodes_vector_postprocessing.close();

    pcout << std::endl
          << "Discontinuous Galerkin finite element discretization of vector field:" << std::endl
          << std::endl;

    print_parameter(pcout, "degree of 1D polynomials", param.degree);
    print_parameter(pcout,
                    "number of dofs per cell",
                    fe_vector_postprocessing->max_dofs_per_cell());
    print_parameter(pcout, "number of dofs (total)", dof_handler_vector_postprocessing->n_dofs());
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::initialize_affine_constraints(dealii::Mapping<dim> const & mapping_normal)
{
  // affine constraints
  affine_constraints_periodicity_and_hanging_nodes.clear();

  add_hanging_node_and_periodicity_constraints(affine_constraints_periodicity_and_hanging_nodes,
                                               *this->grid,
                                               dof_handler);

  // copy periodicity and hanging node constraints, and add further constraints stemming from
  // Dirichlet boundary conditions
  affine_constraints.copy_from(affine_constraints_periodicity_and_hanging_nodes);

  // use all the component masks defined by the user
  std::map<dealii::types::boundary_id, dealii::ComponentMask> map_bid_to_mask =
    boundary_descriptor->dirichlet_bc_component_mask;

  // Dirichlet constraints
  std::map<dealii::types::boundary_id, dealii::ComponentMask> map_boundary_id_to_component_mask;

  // collect all Dirichlet boundary IDs in a set:
  // DirichletCached boundary IDs are already provided as a set
  std::set<dealii::types::boundary_id> all_dirichlet_bids =
    boundary_descriptor->dirichlet_cached_bc;

  // standard Dirichlet boundaries: extract keys from map
  fill_keys_of_map_into_set(all_dirichlet_bids, boundary_descriptor->dirichlet_bc);

  // fill with default mask if no mask has been defined
  fill_map_bid_to_mask_with_default_mask(map_bid_to_mask, all_dirichlet_bids);

  // call deal.II utility function to add Dirichlet constraints
  add_homogeneous_dirichlet_constraints(affine_constraints, dof_handler, map_bid_to_mask);

  // Zero normal displacement: deal.II skips degrees of freedom constrained
  // already, i.e., Dirichlet values win where both boundaries meet. The
  // constraints are homogeneous and couple the components of a support point
  // like hanging nodes, so we also add them to the constraints without
  // Dirichlet degrees of freedom used for the inhomogeneous evaluation.
  if(not(boundary_descriptor->dirichlet_normal_bc.empty()))
  {
    dealii::AffineConstraints<Number> affine_constraints_normal;
    affine_constraints_normal.copy_from(affine_constraints);
    dealii::VectorTools::compute_no_normal_flux_constraints(
      dof_handler,
      0 /* first_vector_component */,
      boundary_descriptor->dirichlet_normal_bc,
      affine_constraints_normal,
      mapping_normal);

    for(auto const & line : affine_constraints_normal.get_lines())
    {
      if(not(affine_constraints.is_constrained(line.index)))
      {
        affine_constraints.add_constraint(line.index, line.entries, line.inhomogeneity);
        affine_constraints_periodicity_and_hanging_nodes.add_constraint(line.index,
                                                                        line.entries,
                                                                        line.inhomogeneity);
      }
    }
  }

  // compress constraints *once after* complete setup, since affine constraints to copy from need to
  // be non-closed to add further constraints
  affine_constraints_periodicity_and_hanging_nodes.close();
  affine_constraints.close();
}

template<int dim, typename Number>
void
Operator<dim, Number>::fill_matrix_free_data(MatrixFreeData<dim, Number> & matrix_free_data) const
{
  if(param.large_deformation)
    matrix_free_data.append_mapping_flags(NonLinearOperator<dim, Number>::get_mapping_flags());
  else
    matrix_free_data.append_mapping_flags(LinearOperator<dim, Number>::get_mapping_flags());

  if(param.body_force)
    matrix_free_data.append_mapping_flags(BodyForceOperator<dim, Number>::get_mapping_flags());

  if(param.problem_type == ProblemType::Unsteady)
  {
    // The boundary mass operator is only required, if we have damping terms from the Robin
    // condition, i.e., in the unsteady case.
    matrix_free_data.append_mapping_flags(
      BoundaryMassOperator<dim, Number, dim /* n_components */>::get_mapping_flags());
  }

  // Insert `dealii::DoFHandler` and `dealii::AffineConstraints`, where the constraints include
  // periodicity and hanging node constraints *as well as* inhomogeneous Dirichlet boundary
  // conditions.
  matrix_free_data.insert_dof_handler(&dof_handler, get_dof_name());
  matrix_free_data.insert_constraint(&affine_constraints, get_dof_name());

  // Insert `dealii::DoFHandler` and `dealii::AffineConstraints`, where the constraints include
  // periodicity and hanging node constraints *only*. Note that the `dealii::DoFHandler` is
  // identical to the one used above, but the constraints differ.
  matrix_free_data.insert_dof_handler(&dof_handler,
                                      get_dof_name_periodicity_and_hanging_node_constraints());
  matrix_free_data.insert_constraint(&affine_constraints_periodicity_and_hanging_nodes,
                                     get_dof_name_periodicity_and_hanging_node_constraints());

  // Insert `dealii::DoFHandler` and `dealii::AffineConstraints` for postprocessing fields.
  if(setup_scalar_field_postprocessing)
  {
    matrix_free_data.insert_dof_handler(dof_handler_scalar_postprocessing.get(),
                                        get_dof_name_scalar_postprocessing());
    matrix_free_data.insert_constraint(
      &affine_constraints_periodicity_and_hanging_nodes_scalar_postprocessing,
      get_dof_name_scalar_postprocessing());
  }

  if(setup_vector_field_postprocessing)
  {
    matrix_free_data.insert_dof_handler(dof_handler_vector_postprocessing.get(),
                                        get_dof_name_vector_postprocessing());
    matrix_free_data.insert_constraint(
      &affine_constraints_periodicity_and_hanging_nodes_vector_postprocessing,
      get_dof_name_vector_postprocessing());
  }

  // Set up and insert `dealii::Quadrature` objects.
  // dealii::MatrixFree supports dealii::QGaussSimplex with at most 5 points, see
  // dealii::internal::MatrixFreeFunctions::get_unique_face_quadratures()
  AssertThrow(param.grid.element_type == ElementType::Hypercube or param.degree + 1 <= 5,
              dealii::ExcMessage("The quadrature for non-hypercube elements requires " +
                                 std::to_string(param.degree + 1) +
                                 " points, but dealii::MatrixFree supports dealii::QGaussSimplex "
                                 "with at most 5 points. Use a degree of at most 4."));
  std::shared_ptr<dealii::hp::QCollection<dim>> quadrature =
    create_quadrature<dim>(param.grid.element_type, param.degree + 1);
  matrix_free_data.insert_quadrature(*quadrature, get_quad_name());

  // Create a quadrature rule at the support points (Gauss-Lobatto points for
  // hypercubes) for `DirichletCached` boundary conditions.
  // These quadrature points coincide with the nodes of the discretization, so that
  // the values stored in the DirichletCached boundary condition can be directly
  // injected into the DoF vector. This allows to set constrained degrees of freedom
  // in case of continuous Galerkin discretizations with `DirichletCached` boundary
  // conditions.
  if(not(boundary_descriptor->dirichlet_cached_bc.empty()))
  {
    std::shared_ptr<dealii::hp::QCollection<dim>> quadrature_at_support_points =
      create_quadrature_at_support_points<dim>(param.grid.element_type, param.degree);
    matrix_free_data.insert_quadrature(*quadrature_at_support_points,
                                       get_quad_support_points_name());
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup_coupling_boundary_conditions()
{
  if(not(boundary_descriptor->dirichlet_cached_bc.empty()))
  {
    if(interface_data_dirichlet_cached == nullptr)
      interface_data_dirichlet_cached = std::make_shared<ContainerInterfaceData<1, dim, double>>();
    std::vector<unsigned int> quad_indices;
    // Quadrature rule at the support points for DirichletCached boundary conditions!
    quad_indices.emplace_back(get_quad_index_support_points());

    interface_data_dirichlet_cached->setup(*matrix_free,
                                           get_dof_index(),
                                           quad_indices,
                                           boundary_descriptor->dirichlet_cached_bc);

    boundary_descriptor->set_dirichlet_cached_data(interface_data_dirichlet_cached);
  }

  if(not(boundary_descriptor->neumann_cached_bc.empty()))
  {
    if(interface_data_neumann_cached == nullptr)
      interface_data_neumann_cached = std::make_shared<ContainerInterfaceData<1, dim, double>>();
    std::vector<unsigned int> quad_indices;
    quad_indices.emplace_back(get_quad_index());

    interface_data_neumann_cached->setup(*matrix_free,
                                         get_dof_index(),
                                         quad_indices,
                                         boundary_descriptor->neumann_cached_bc);

    boundary_descriptor->set_neumann_cached_data(interface_data_neumann_cached);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup_operators()
{
  // elasticity operator
  operator_data.dof_index               = get_dof_index();
  operator_data.quad_index              = get_quad_index();
  operator_data.dof_index_inhomogeneous = get_dof_index_periodicity_and_hanging_node_constraints();
  operator_data.use_matrix_based_operator_level = param.use_matrix_based_operator;
  operator_data.sparse_matrix_type              = param.sparse_matrix_type;

  if(not(boundary_descriptor->dirichlet_cached_bc.empty()))
  {
    operator_data.quad_index_support_points = get_quad_index_support_points();
  }
  operator_data.bc                  = boundary_descriptor;
  operator_data.material_descriptor = material_descriptor;
  operator_data.unsteady            = (param.problem_type == ProblemType::Unsteady);
  operator_data.density             = param.density;
  operator_data.large_deformation   = param.large_deformation;
  operator_data.mapping_degree      = param.mapping_degree;
  operator_data.stable_formulation  = param.stable_formulation;
  operator_data.problem_type        = param.problem_type;
  if(param.large_deformation)
  {
    operator_data.pull_back_traction         = param.pull_back_traction;
    operator_data.spatial_integration        = param.spatial_integration;
    operator_data.force_material_residual    = param.force_material_residual;
    operator_data.cache_level                = param.cache_level;
    operator_data.invalid_jacobian_treatment = param.invalid_jacobian_treatment;
    operator_data.jacobian_tolerance         = param.jacobian_tolerance;
  }
  else
  {
    operator_data.pull_back_traction  = false;
    operator_data.spatial_integration = false;
  }

  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.initialize(*matrix_free,
                                             affine_constraints,
                                             operator_data,
                                             false /* assemble_matrix */);

    // Set undeformed mapping to construct map for spatial integration or inverse analysis.
    if(param.spatial_integration or param.problem_type == ProblemType::InverseAnalysis)
    {
      elasticity_operator_nonlinear.set_mapping_undeformed(mapping);
    }
  }
  else
  {
    elasticity_operator_linear.initialize(*matrix_free,
                                          affine_constraints,
                                          operator_data,
                                          true /* assemble_matrix */);
  }

  // (boundary) mass operator and related solver for inversion
  if(param.problem_type == ProblemType::Unsteady)
  {
    Structure::MassOperatorData<dim, Number> mass_data;
    mass_data.dof_index               = get_dof_index();
    mass_data.dof_index_inhomogeneous = get_dof_index_periodicity_and_hanging_node_constraints();
    mass_data.quad_index              = get_quad_index();
    mass_data.bc                      = boundary_descriptor;

    mass_operator.initialize(*matrix_free, affine_constraints, mass_data);

    mass_operator.set_scaling_factor(param.density);

    // setup boundary mass operator
    BoundaryMassOperatorData<dim, Number> boundary_mass_data;
    boundary_mass_data.dof_index = get_dof_index();
    boundary_mass_data.dof_index_inhomogeneous =
      get_dof_index_periodicity_and_hanging_node_constraints();
    boundary_mass_data.quad_index = get_quad_index();

    boundary_mass_operator.initialize(*matrix_free, affine_constraints, boundary_mass_data);
    boundary_mass_operator_fsi_robin.initialize(*matrix_free,
                                                affine_constraints,
                                                boundary_mass_data);
    if(param.problem_type == ProblemType::Unsteady)
    {
      update_boundary_mass_operator(1.0);
    }

    // vector-valued inverse mass operator for initial acceleration
    InverseMassOperatorData<Number> inverse_mass_operator_data;
    // Copy the relevant settings from the (non-)linear solvers for to reach the same tolerance as
    // the outermost solver.
    SolverData & solver_data = inverse_mass_operator_data.parameters.solver_data;
    if(param.large_deformation)
    {
      solver_data.abs_tol  = param.newton_solver_data.abs_tol;
      solver_data.rel_tol  = param.newton_solver_data.rel_tol;
      solver_data.max_iter = param.newton_solver_data.max_iter;
    }
    else
    {
      solver_data.abs_tol           = param.solver_data.abs_tol;
      solver_data.rel_tol           = param.solver_data.rel_tol;
      solver_data.rel_tol_reference = param.solver_data.rel_tol_reference;
      solver_data.max_iter          = param.solver_data.max_iter;
    }
    inverse_mass_operator_data.dof_index  = get_dof_index();
    inverse_mass_operator_data.quad_index = get_quad_index();

    // For a continuous Galerkin discretization a global Krylov solver is needed. The default
    // `PointJacobi` preconditioner is usually sufficient.
    const bool cartesian_or_affine_mapping =
      std::all_of(matrix_free->get_mapping_info().cell_type.begin(),
                  matrix_free->get_mapping_info().cell_type.end(),
                  [](auto g) {
                    return g <= dealii::internal::MatrixFreeFunctions::GeometryType::affine;
                  });

    inverse_mass_operator_data.parameters.implementation_type =
      inverse_mass_operator_data.get_optimal_inverse_mass_type(*fe, cartesian_or_affine_mapping);
    inverse_mass_operator_data.parameters.preconditioner = PreconditionerMass::PointJacobi;

    inverse_mass.initialize(*matrix_free, inverse_mass_operator_data, &affine_constraints);
  }

  // vector inverse mass operator
  if(setup_vector_field_postprocessing)
  {
    InverseMassOperatorData<Number> inverse_mass_operator_data_vector_postprocessing;
    inverse_mass_operator_data_vector_postprocessing.parameters.solver_data = param.solver_data;
    inverse_mass_operator_data_vector_postprocessing.dof_index =
      get_dof_index_vector_postprocessing();
    inverse_mass_operator_data_vector_postprocessing.quad_index = get_quad_index();
    const bool cartesian_or_affine_mapping =
      std::all_of(matrix_free->get_mapping_info().cell_type.begin(),
                  matrix_free->get_mapping_info().cell_type.end(),
                  [](auto g) {
                    return g <= dealii::internal::MatrixFreeFunctions::GeometryType::affine;
                  });

    inverse_mass_operator_data_vector_postprocessing.parameters.implementation_type =
      inverse_mass_operator_data_vector_postprocessing.get_optimal_inverse_mass_type(
        *fe_vector_postprocessing, cartesian_or_affine_mapping);

    inverse_mass_vector_postprocessing.initialize(
      *matrix_free,
      inverse_mass_operator_data_vector_postprocessing,
      &affine_constraints_periodicity_and_hanging_nodes_vector_postprocessing);
  }

  // scalar inverse mass operator
  if(setup_scalar_field_postprocessing)
  {
    InverseMassOperatorData<Number> inverse_mass_operator_data_scalar;
    inverse_mass_operator_data_scalar.parameters.solver_data = param.solver_data;
    inverse_mass_operator_data_scalar.dof_index  = get_dof_index_scalar_postprocessing();
    inverse_mass_operator_data_scalar.quad_index = get_quad_index();
    const bool cartesian_or_affine_mapping =
      std::all_of(matrix_free->get_mapping_info().cell_type.begin(),
                  matrix_free->get_mapping_info().cell_type.end(),
                  [](auto g) {
                    return g <= dealii::internal::MatrixFreeFunctions::GeometryType::affine;
                  });

    inverse_mass_operator_data_scalar.parameters.implementation_type =
      inverse_mass_operator_data_scalar.get_optimal_inverse_mass_type(*fe_scalar_postprocessing,
                                                                      cartesian_or_affine_mapping);

    inverse_mass_scalar_postprocessing.initialize(
      *matrix_free,
      inverse_mass_operator_data_scalar,
      &affine_constraints_periodicity_and_hanging_nodes_scalar_postprocessing);
  }

  // setup rhs operator
  BodyForceData<dim> body_force_data;
  body_force_data.dof_index  = get_dof_index();
  body_force_data.quad_index = get_quad_index();
  body_force_data.function   = field_functions->right_hand_side;
  if(param.large_deformation)
    body_force_data.pull_back_body_force = param.pull_back_body_force;
  else
    body_force_data.pull_back_body_force = false;
  body_force_operator.initialize(*matrix_free, body_force_data);
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup_calculators_for_derived_quantities()
{
  ElasticityOperatorBase<dim, Number> const & elasticity_operator_base =
    param.large_deformation ?
      static_cast<ElasticityOperatorBase<dim, Number> const &>(elasticity_operator_nonlinear) :
      static_cast<ElasticityOperatorBase<dim, Number> const &>(elasticity_operator_linear);

  if(setup_scalar_field_postprocessing)
  {
    vector_magnitude_calculator.initialize(*matrix_free,
                                           get_dof_index(),
                                           get_dof_index_scalar_postprocessing(),
                                           get_quad_index());

    displacement_jacobian_calculator.initialize(*matrix_free,
                                                get_dof_index(),
                                                get_dof_index_scalar_postprocessing(),
                                                get_quad_index());

    max_principal_stress_calculator.initialize(*matrix_free,
                                               get_dof_index(),
                                               get_dof_index_scalar_postprocessing(),
                                               get_quad_index(),
                                               elasticity_operator_base);

    max_fiber_stretch_calculator.initialize(*matrix_free,
                                            get_dof_index(),
                                            get_dof_index_scalar_postprocessing(),
                                            get_quad_index(),
                                            elasticity_operator_base);
  }

  if(setup_vector_field_postprocessing)
  {
    E1_orientation_calculator.initialize(*matrix_free,
                                         get_dof_index(),
                                         get_dof_index_vector_postprocessing(),
                                         get_quad_index(),
                                         LocalStressDirection::E1_orientation_only,
                                         elasticity_operator_base);

    E2_orientation_calculator.initialize(*matrix_free,
                                         get_dof_index(),
                                         get_dof_index_vector_postprocessing(),
                                         get_quad_index(),
                                         LocalStressDirection::E2_orientation_only,
                                         elasticity_operator_base);

    traction_local_full_calculator.initialize(*matrix_free,
                                              get_dof_index(),
                                              get_dof_index_vector_postprocessing(),
                                              get_quad_index(),
                                              LocalStressDirection::Full,
                                              elasticity_operator_base);

    traction_local_normal_calculator.initialize(*matrix_free,
                                                get_dof_index(),
                                                get_dof_index_vector_postprocessing(),
                                                get_quad_index(),
                                                LocalStressDirection::Normal,
                                                elasticity_operator_base);

    traction_local_inplane_calculator.initialize(*matrix_free,
                                                 get_dof_index(),
                                                 get_dof_index_vector_postprocessing(),
                                                 get_quad_index(),
                                                 LocalStressDirection::InPlane,
                                                 elasticity_operator_base);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup()
{
  // initialize MatrixFree and MatrixFreeData
  std::shared_ptr<dealii::MatrixFree<dim, Number>> mf =
    std::make_shared<dealii::MatrixFree<dim, Number>>();
  std::shared_ptr<MatrixFreeData<dim, Number>> mf_data =
    std::make_shared<MatrixFreeData<dim, Number>>();

  fill_matrix_free_data(*mf_data);

  mf->reinit(get_mapping(),
             mf_data->get_dof_handler_vector(),
             mf_data->get_constraint_vector(),
             mf_data->get_quadrature_vector(),
             mf_data->data);

  // Subsequently, call the other setup function with MatrixFree/MatrixFreeData objects as
  // arguments.
  this->setup(mf, mf_data);
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup(std::shared_ptr<dealii::MatrixFree<dim, Number> const> matrix_free_in,
                             std::shared_ptr<MatrixFreeData<dim, Number> const> matrix_free_data_in)
{
  pcout << std::endl << "Setup elasticity operator ..." << std::endl;

  matrix_free      = matrix_free_in;
  matrix_free_data = matrix_free_data_in;

  setup_coupling_boundary_conditions();

  setup_operators();

  setup_calculators_for_derived_quantities();

  if(not postprocessing_only)
  {
    setup_preconditioner();

    setup_solver();
  }

  pcout << std::endl << "... done!" << std::endl;
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_postprocessing_only()
{
  postprocessing_only = true;
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup_preconditioner()
{
  if(param.device == Device::GPU)
  {
    if(param.large_deformation)
      operator_device = Portable::create_quadrature_point_operator<dim, dim, Number>(
        elasticity_operator_nonlinear,
        create_material_tangent_evaluator<dim, Number>(elasticity_operator_nonlinear));
    else
      operator_device =
        Portable::create_quadrature_point_operator<dim, dim, Number>(elasticity_operator_linear);
  }

  if(param.preconditioner == Preconditioner::None)
  {
    // do nothing
  }
  else if(param.preconditioner == Preconditioner::PointJacobi and param.device == Device::GPU and
          param.preconditioner_device == Device::GPU)
  {
    preconditioner = std::make_shared<Portable::JacobiPreconditioner<Number>>(operator_device);
  }
  else if(param.preconditioner == Preconditioner::PointJacobi)
  {
    if(param.large_deformation)
    {
      preconditioner = std::make_shared<JacobiPreconditioner<NonLinearOperator<dim, Number>>>(
        elasticity_operator_nonlinear, false);
    }
    else
    {
      preconditioner = std::make_shared<JacobiPreconditioner<LinearOperator<dim, Number>>>(
        elasticity_operator_linear, false);
    }
  }
  else if(param.preconditioner == Preconditioner::AdditiveSchwarz)
  {
    if(param.large_deformation)
    {
      preconditioner =
        std::make_shared<AdditiveSchwarzPreconditioner<NonLinearOperator<dim, Number>>>(
          elasticity_operator_nonlinear, false);
    }
    else
    {
      preconditioner = std::make_shared<AdditiveSchwarzPreconditioner<LinearOperator<dim, Number>>>(
        elasticity_operator_linear, false);
    }
  }
  else if(param.preconditioner == Preconditioner::Multigrid)
  {
    if(param.large_deformation)
    {
      typedef MultigridPreconditioner<dim, Number> Multigrid;

      preconditioner = std::make_shared<Multigrid>(mpi_comm);
      std::shared_ptr<Multigrid> mg_preconditioner =
        std::dynamic_pointer_cast<Multigrid>(preconditioner);

      std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
        dirichlet_boundary_conditions = elasticity_operator_nonlinear.get_data().bc->dirichlet_bc;

      typedef std::map<dealii::types::boundary_id, dealii::ComponentMask> Map_DBC_ComponentMask;
      Map_DBC_ComponentMask dirichlet_bc_component_mask =
        elasticity_operator_nonlinear.get_data().bc->dirichlet_bc_component_mask;

      // We also need to add DirichletCached boundary conditions. From the
      // perspective of multigrid, there is no difference between standard
      // and cached Dirichlet BCs. Since multigrid does not need information
      // about inhomogeneous boundary data, we simply fill the map with
      // dealii::Functions::ZeroFunction for DirichletCached BCs.
      for(auto iter : elasticity_operator_nonlinear.get_data().bc->dirichlet_cached_bc)
      {
        typedef
          typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
            pair;

        dirichlet_boundary_conditions.insert(
          pair(iter, new dealii::Functions::ZeroFunction<dim>(dim)));

        typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

        std::vector<bool> default_mask = std::vector<bool>(dim, true);
        dirichlet_bc_component_mask.insert(pair_mask(iter, default_mask));
      }

      if(param.device == Device::GPU)
        mg_preconditioner->set_device(param.preconditioner_device);

      mg_preconditioner->initialize(param.multigrid_data,
                                    grid,
                                    multigrid_mappings,
                                    dof_handler.get_fe(),
                                    elasticity_operator_nonlinear,
                                    param.large_deformation,
                                    dirichlet_boundary_conditions,
                                    dirichlet_bc_component_mask,
                                    param.multigrid_coarse_level_min_jacobian,
                                    param.multigrid_level_invalid_jacobian_treatment,
                                    param.newton_solver_data.print_iterations);
    }
    else
    {
      typedef MultigridPreconditioner<dim, Number> Multigrid;

      preconditioner = std::make_shared<Multigrid>(mpi_comm);
      std::shared_ptr<Multigrid> mg_preconditioner =
        std::dynamic_pointer_cast<Multigrid>(preconditioner);

      std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
        dirichlet_boundary_conditions = elasticity_operator_linear.get_data().bc->dirichlet_bc;

      typedef std::map<dealii::types::boundary_id, dealii::ComponentMask> Map_DBC_ComponentMask;
      Map_DBC_ComponentMask dirichlet_bc_component_mask =
        elasticity_operator_linear.get_data().bc->dirichlet_bc_component_mask;

      // We also need to add DirichletCached boundary conditions. From the
      // perspective of multigrid, there is no difference between standard
      // and cached Dirichlet BCs. Since multigrid does not need information
      // about inhomogeneous boundary data, we simply fill the map with
      // dealii::Functions::ZeroFunction for DirichletCached BCs.
      for(auto iter : elasticity_operator_linear.get_data().bc->dirichlet_cached_bc)
      {
        typedef
          typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
            pair;

        dirichlet_boundary_conditions.insert(
          pair(iter, new dealii::Functions::ZeroFunction<dim>(dim)));

        typedef typename std::pair<dealii::types::boundary_id, dealii::ComponentMask> pair_mask;

        std::vector<bool> default_mask = std::vector<bool>(dim, true);
        dirichlet_bc_component_mask.insert(pair_mask(iter, default_mask));
      }

      if(param.device == Device::GPU)
        mg_preconditioner->set_device(param.preconditioner_device);

      mg_preconditioner->initialize(param.multigrid_data,
                                    grid,
                                    multigrid_mappings,
                                    dof_handler.get_fe(),
                                    elasticity_operator_linear,
                                    param.large_deformation,
                                    dirichlet_boundary_conditions,
                                    dirichlet_bc_component_mask);
    }
  }
  else if(param.preconditioner == Preconditioner::AMG)
  {
    Device const device = param.device == Device::GPU ? param.preconditioner_device : Device::CPU;

    if(param.large_deformation)
    {
      typedef PreconditionerAMG<NonLinearOperator<dim, Number>, Number> AMG;
      preconditioner = std::make_shared<AMG>(elasticity_operator_nonlinear,
                                             false /* initialize */,
                                             param.multigrid_data.coarse_problem.amg_data,
                                             device);
    }
    else
    {
      typedef PreconditionerAMG<LinearOperator<dim, Number>, Number> AMG;
      preconditioner = std::make_shared<AMG>(elasticity_operator_linear,
                                             false /* initialize */,
                                             param.multigrid_data.coarse_problem.amg_data,
                                             device);
    }
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Specified preconditioner is not implemented!"));
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup_solver()
{
  // initialize linear solver
  bool const use_preconditioner              = param.preconditioner != Preconditioner::None;
  bool constexpr compute_performance_metrics = false;
  bool constexpr compute_eigenvalues         = false;

  if(param.device == Device::GPU)
  {
    if(param.large_deformation)
      linear_solver =
        std::make_shared<Portable::KrylovSolver<NonLinearOperator<dim, Number>, Number>>(
          elasticity_operator_nonlinear,
          operator_device,
          preconditioner.get(),
          param.solver_data,
          use_preconditioner,
          compute_performance_metrics);
    else
      linear_solver = std::make_shared<Portable::KrylovSolver<LinearOperator<dim, Number>, Number>>(
        elasticity_operator_linear,
        operator_device,
        preconditioner.get(),
        param.solver_data,
        use_preconditioner,
        compute_performance_metrics);
  }
  else if(param.large_deformation)
  {
    typedef Krylov::
      KrylovSolver<NonLinearOperator<dim, Number>, PreconditionerBase<Number>, VectorType>
        SolverType;
    linear_solver = std::make_shared<SolverType>(elasticity_operator_nonlinear,
                                                 preconditioner.get(),
                                                 param.solver_data,
                                                 use_preconditioner,
                                                 compute_performance_metrics,
                                                 compute_eigenvalues);
  }
  else
  {
    typedef Krylov::
      KrylovSolver<LinearOperator<dim, Number>, PreconditionerBase<Number>, VectorType>
        SolverType;
    linear_solver = std::make_shared<SolverType>(elasticity_operator_linear,
                                                 preconditioner.get(),
                                                 param.solver_data,
                                                 use_preconditioner,
                                                 compute_performance_metrics,
                                                 compute_eigenvalues);
  }

  // initialize Newton solver
  if(param.large_deformation)
  {
    residual_operator.initialize(*this);
    linearized_operator.initialize(*this);

    newton_solver = std::make_shared<NewtonSolver>(param.newton_solver_data,
                                                   residual_operator,
                                                   linearized_operator,
                                                   *linear_solver);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_operator_device_update_needed() const
{
  // The operator on the device does not store the geometry, but computes its coefficients from the
  // operator on the CPU in every update.
  if(operator_device != nullptr)
    operator_device->set_update_needed(false /* geometry_has_changed */);
}

template<int dim, typename Number>
std::string
Operator<dim, Number>::get_dof_name() const
{
  return field + "_" + dof_index;
}

template<int dim, typename Number>
std::string
Operator<dim, Number>::get_dof_name_periodicity_and_hanging_node_constraints() const
{
  return field + "_" + dof_index_periodicity_and_hanging_node_constraints;
}

template<int dim, typename Number>
std::string
Operator<dim, Number>::get_dof_name_scalar_postprocessing() const
{
  AssertThrow(setup_scalar_field_postprocessing,
              dealii::ExcMessage("Scalar postprocessing field was not set up."));

  return field + "_" + dof_index_scalar_postprocessing;
}

template<int dim, typename Number>
std::string
Operator<dim, Number>::get_dof_name_vector_postprocessing() const
{
  AssertThrow(setup_vector_field_postprocessing,
              dealii::ExcMessage("Vector postprocessing field was not set up."));

  return field + "_" + dof_index_vector_postprocessing;
}

template<int dim, typename Number>
std::string
Operator<dim, Number>::get_quad_name() const
{
  return field + "_" + quad_index;
}

template<int dim, typename Number>
std::string
Operator<dim, Number>::get_quad_support_points_name() const
{
  return field + "_" + quad_index_support_points;
}

template<int dim, typename Number>
unsigned int
Operator<dim, Number>::get_dof_index() const
{
  return matrix_free_data->get_dof_index(get_dof_name());
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_displacement_magnitude(VectorType &       dst_scalar_valued,
                                                      VectorType const & src_vector_valued) const
{
  AssertThrow(setup_scalar_field_postprocessing,
              dealii::ExcMessage("Scalar field not set up. "
                                 "Cannot compute displacement magnitude."));

  vector_magnitude_calculator.compute_projection_rhs(dst_scalar_valued, src_vector_valued);

  inverse_mass_scalar_postprocessing.apply(dst_scalar_valued, dst_scalar_valued);
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_displacement_jacobian(VectorType &       dst_scalar_valued,
                                                     VectorType const & src_vector_valued) const
{
  AssertThrow(setup_scalar_field_postprocessing,
              dealii::ExcMessage("Scalar field not set up. "
                                 "Cannot compute Jacobian of the displacement field."));

  displacement_jacobian_calculator.compute_projection_rhs(dst_scalar_valued, src_vector_valued);

  inverse_mass_scalar_postprocessing.apply(dst_scalar_valued, dst_scalar_valued);
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_max_principal_stress(VectorType &       dst_scalar_valued,
                                                    VectorType const & src_vector_valued) const
{
  AssertThrow(setup_scalar_field_postprocessing,
              dealii::ExcMessage("Scalar field not set up. "
                                 "Cannot compute maximum principal stress."));

  max_principal_stress_calculator.compute_projection_rhs(dst_scalar_valued, src_vector_valued);

  inverse_mass_scalar_postprocessing.apply(dst_scalar_valued, dst_scalar_valued);
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_max_fiber_stretch(VectorType &       dst_scalar_valued,
                                                 VectorType const & src_vector_valued) const
{
  AssertThrow(setup_scalar_field_postprocessing,
              dealii::ExcMessage("Scalar field not set up. "
                                 "Cannot compute maximum fiber stretch."));

  max_fiber_stretch_calculator.compute_projection_rhs(dst_scalar_valued, src_vector_valued);

  inverse_mass_scalar_postprocessing.apply(dst_scalar_valued, dst_scalar_valued);
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_E1_orientation(VectorType &       dst_vector_postprocessing_valued,
                                              VectorType const & src_vector_valued) const
{
  AssertThrow(setup_vector_field_postprocessing,
              dealii::ExcMessage("Vector field not set up. "
                                 "Cannot compute E1 orientation."));

  E1_orientation_calculator.compute_projection_rhs(dst_vector_postprocessing_valued,
                                                   src_vector_valued);

  inverse_mass_vector_postprocessing.apply(dst_vector_postprocessing_valued,
                                           dst_vector_postprocessing_valued);
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_E2_orientation(VectorType &       dst_vector_postprocessing_valued,
                                              VectorType const & src_vector_valued) const
{
  AssertThrow(setup_vector_field_postprocessing,
              dealii::ExcMessage("Vector field not set up. "
                                 "Cannot compute E2 orientation."));

  E2_orientation_calculator.compute_projection_rhs(dst_vector_postprocessing_valued,
                                                   src_vector_valued);

  inverse_mass_vector_postprocessing.apply(dst_vector_postprocessing_valued,
                                           dst_vector_postprocessing_valued);
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_traction_local_full(VectorType & dst_vector_postprocessing_valued,
                                                   VectorType const & src_vector_valued) const
{
  AssertThrow(setup_vector_field_postprocessing,
              dealii::ExcMessage("Vector field not set up. "
                                 "Cannot compute traction vector: full."));

  traction_local_full_calculator.compute_projection_rhs(dst_vector_postprocessing_valued,
                                                        src_vector_valued);

  inverse_mass_vector_postprocessing.apply(dst_vector_postprocessing_valued,
                                           dst_vector_postprocessing_valued);
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_traction_local_normal(VectorType & dst_vector_postprocessing_valued,
                                                     VectorType const & src_vector_valued) const
{
  AssertThrow(setup_vector_field_postprocessing,
              dealii::ExcMessage("Vector field not set up. "
                                 "Cannot compute traction vector: normal."));

  traction_local_normal_calculator.compute_projection_rhs(dst_vector_postprocessing_valued,
                                                          src_vector_valued);

  inverse_mass_vector_postprocessing.apply(dst_vector_postprocessing_valued,
                                           dst_vector_postprocessing_valued);
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_traction_local_inplane(VectorType & dst_vector_postprocessing_valued,
                                                      VectorType const & src_vector_valued) const
{
  AssertThrow(setup_vector_field_postprocessing,
              dealii::ExcMessage("Vector field not set up. "
                                 "Cannot compute traction vector: in-plane."));

  traction_local_inplane_calculator.compute_projection_rhs(dst_vector_postprocessing_valued,
                                                           src_vector_valued);

  inverse_mass_vector_postprocessing.apply(dst_vector_postprocessing_valued,
                                           dst_vector_postprocessing_valued);
}

template<int dim, typename Number>
unsigned int
Operator<dim, Number>::get_dof_index_periodicity_and_hanging_node_constraints() const
{
  return matrix_free_data->get_dof_index(get_dof_name_periodicity_and_hanging_node_constraints());
}

template<int dim, typename Number>
unsigned int
Operator<dim, Number>::get_dof_index_scalar_postprocessing() const
{
  AssertThrow(setup_scalar_field_postprocessing,
              dealii::ExcMessage("Scalar postprocessing field was not set up."));

  return matrix_free_data->get_dof_index(get_dof_name_scalar_postprocessing());
}

template<int dim, typename Number>
unsigned int
Operator<dim, Number>::get_dof_index_vector_postprocessing() const
{
  AssertThrow(setup_vector_field_postprocessing,
              dealii::ExcMessage("Vector postprocessing field was not set up."));

  return matrix_free_data->get_dof_index(get_dof_name_vector_postprocessing());
}

template<int dim, typename Number>
unsigned int
Operator<dim, Number>::get_quad_index() const
{
  return matrix_free_data->get_quad_index(get_quad_name());
}

template<int dim, typename Number>
unsigned int
Operator<dim, Number>::get_quad_index_support_points() const
{
  return matrix_free_data->get_quad_index(get_quad_support_points_name());
}

template<int dim, typename Number>
double
Operator<dim, Number>::compute_scaling_factor_mass(double const scaling_factor_acceleration,
                                                   double const scaling_factor_velocity) const
{
  double scaling_factor_mass = scaling_factor_acceleration;
  if(param.weak_damping_active)
  {
    scaling_factor_mass += param.weak_damping_coefficient * scaling_factor_velocity;
  }
  return scaling_factor_mass;
}

template<int dim, typename Number>
std::shared_ptr<ContainerInterfaceData<1, dim, double>>
Operator<dim, Number>::get_container_interface_data_neumann() const
{
  return interface_data_neumann_cached;
}

template<int dim, typename Number>
dealii::AffineConstraints<Number> const &
Operator<dim, Number>::get_affine_constraints() const
{
  return affine_constraints;
}

template<int dim, typename Number>
dealii::AffineConstraints<Number> const &
Operator<dim, Number>::get_affine_constraints_periodicity_and_hanging_nodes() const
{
  return affine_constraints_periodicity_and_hanging_nodes;
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_fsi_interface_force(VectorType const & force) const
{
  force_fsi_interface = force;
}

template<int dim, typename Number>
std::shared_ptr<ContainerInterfaceData<1, dim, double>>
Operator<dim, Number>::get_container_interface_data_dirichlet() const
{
  return interface_data_dirichlet_cached;
}

template<int dim, typename Number>
void
Operator<dim, Number>::initialize_dof_vector(VectorType & src) const
{
  matrix_free->initialize_dof_vector(src, get_dof_index());
}

template<int dim, typename Number>
void
Operator<dim, Number>::initialize_dof_vector_scalar_postprocessing(VectorType & src) const
{
  AssertThrow(setup_scalar_field_postprocessing,
              dealii::ExcMessage("Scalar postprocessing field not set up. "
                                 "Cannot initialize scalar dof vector."));

  matrix_free->initialize_dof_vector(src, get_dof_index_scalar_postprocessing());
}

template<int dim, typename Number>
void
Operator<dim, Number>::initialize_dof_vector_vector_postprocessing(VectorType & src) const
{
  AssertThrow(setup_vector_field_postprocessing,
              dealii::ExcMessage("Vector postprocessing field not set up. "
                                 "Cannot initialize vector dof vector."));

  matrix_free->initialize_dof_vector(src, get_dof_index_vector_postprocessing());
}

template<int dim, typename Number>
void
Operator<dim, Number>::prescribe_initial_displacement(VectorType & displacement,
                                                      double const time) const
{
  if(initial_displacement_vector.size() > 0)
  {
    displacement.copy_locally_owned_data_from(initial_displacement_vector);
  }
  else
  {
    Utilities::interpolate(
      get_mapping(), dof_handler, *field_functions->initial_displacement, displacement, time);
  }
  affine_constraints_periodicity_and_hanging_nodes.distribute(displacement);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_initial_displacement(VectorType const & displacement)
{
  initialize_dof_vector(initial_displacement_vector);
  initial_displacement_vector.copy_locally_owned_data_from(displacement);
}

template<int dim, typename Number>
void
Operator<dim, Number>::prescribe_initial_velocity(VectorType & velocity, double const time) const
{
  Utilities::interpolate(
    get_mapping(), dof_handler, *field_functions->initial_velocity, velocity, time);
  affine_constraints_periodicity_and_hanging_nodes.distribute(velocity);
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_initial_acceleration(VectorType &       initial_acceleration,
                                                    VectorType const & initial_displacement,
                                                    VectorType const & initial_velocity,
                                                    double const       time) const
{
  if(field_functions->initial_acceleration.get())
  {
    Utilities::interpolate(get_mapping(),
                           dof_handler,
                           *field_functions->initial_acceleration,
                           initial_acceleration,
                           time);
    affine_constraints_periodicity_and_hanging_nodes.distribute(initial_acceleration);
  }
  else
  {
    VectorType rhs(initial_acceleration);
    rhs = 0.0;

    if(param.large_deformation) // nonlinear case
    {
      // elasticity operator

      // NB: we have to deactivate the mass and boundary mass operator terms
      double const scaling_factor_mass =
        elasticity_operator_nonlinear.get_scaling_factor_mass_operator();
      elasticity_operator_nonlinear.set_scaling_factor_mass_operator(0.0);

      double const scaling_factor_mass_boundary =
        elasticity_operator_nonlinear.get_scaling_factor_mass_boundary_operator();
      elasticity_operator_nonlinear.set_scaling_factor_mass_boundary_operator(0.0);

      // evaluate elasticity operator including inhomogeneous Dirichlet/Neumann boundary conditions:
      // Note that we do not have to set inhomogeneous Dirichlet degrees of freedom explicitly since
      // the function prescribe_initial_displacement() sets the initial displacement for all dofs
      // (including Dirichlet dofs) and since the initial condition for the displacements needs to
      // be consistent with the Dirichlet boundary data g(t=t0) at initial time, i.e. the vector
      // initial_displacement already contains the correct Dirichlet data.
      elasticity_operator_nonlinear.set_time(time);
      elasticity_operator_nonlinear.evaluate_nonlinear(rhs, initial_displacement);
      // shift to right-hand side
      rhs *= -1.0;

      // revert scaling factors to initialized value
      elasticity_operator_nonlinear.set_scaling_factor_mass_operator(scaling_factor_mass);
      elasticity_operator_nonlinear.set_scaling_factor_mass_boundary_operator(
        scaling_factor_mass_boundary);

      // body forces
      if(param.body_force)
      {
        body_force_operator.evaluate_add(rhs, initial_displacement, time);
      }
    }
    else // linear case
    {
      // elasticity operator
      // NB: we have to deactivate the mass and boundary mass operator terms
      double const scaling_factor_mass =
        elasticity_operator_linear.get_scaling_factor_mass_operator();
      elasticity_operator_linear.set_scaling_factor_mass_operator(0.0);

      double const scaling_factor_mass_boundary =
        elasticity_operator_linear.get_scaling_factor_mass_boundary_operator();
      elasticity_operator_linear.set_scaling_factor_mass_boundary_operator(0.0);

      // evaluate elasticity operator including inhomogeneous Dirichlet/Neumann boundary conditions:
      // Note that we do not have to set inhomogeneous Dirichlet degrees of freedom explicitly since
      // the function prescribe_initial_displacement() sets the initial displacement for all dofs
      // (including Dirichlet dofs) and since the initial condition for the displacements needs to
      // be consistent with the Dirichlet boundary data g(t=t0) at initial time, i.e. the vector
      // initial_displacement already contains the correct Dirichlet data.
      elasticity_operator_linear.set_time(time);
      elasticity_operator_linear.evaluate(rhs, initial_displacement);
      // shift to right-hand side
      rhs *= -1.0;

      // revert scaling factors to initialized value
      elasticity_operator_linear.set_scaling_factor_mass_operator(scaling_factor_mass);
      elasticity_operator_linear.set_scaling_factor_mass_boundary_operator(
        scaling_factor_mass_boundary);

      // body force
      if(param.body_force)
      {
        // displacement is irrelevant for linear problem, since
        // pull_back_body_force = false in this case.
        body_force_operator.evaluate_add(rhs, initial_displacement, time);
      }
    }

    // The velocity terms are deactivated in the elasticity operator above
    // together with the (boundary) mass operator terms, so add the weak damping
    // and Robin dashpot terms for the initial velocity on the right-hand side.
    // On the fluid--structure interface, the Robin term on the structure side
    // cancels with the one stemming from the fluid, assuming the fluid velocity
    // equals the structure velocity at the interface initially.
    {
      VectorType velocity_rhs(initial_velocity);
      velocity_rhs *= -1.0;
      apply_add_damping_operator(rhs, velocity_rhs);
      evaluate_add_boundary_mass_operator(rhs, velocity_rhs);
      evaluate_add_boundary_mass_operator_fsi_robin(rhs, initial_velocity);
    }

    // force acting on the fluid--structure interface
    if(force_fsi_interface.size() > 0)
    {
      rhs.add(1.0, force_fsi_interface);
    }

    // Robin springs at rest in a displaced configuration
    if(robin_spring_force.size() > 0)
    {
      rhs.add(1.0, robin_spring_force);
    }

    // Shift inhomogeneous part of mass matrix operator (i.e. mass matrix applied to a dof vector
    // with the initial acceleration in Dirichlet degrees of freedom) to the right-hand side
    mass_operator.rhs_add(rhs);

    // Apply inverse mass operator to compute the initial acceleration. Note that the mass operator
    // is scaled with `density`, hence scale the right-hand side, as the `InverseMassOperator` has
    // its own `MassOperator`.
    rhs /= param.density;
    inverse_mass.apply(initial_acceleration, rhs);

    // Set initial acceleration for the Dirichlet degrees of freedom so that the initial
    // acceleration is also correct on the Dirichlet boundary
    mass_operator.set_inhomogeneous_constrained_values(initial_acceleration);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_mass_operator(VectorType & dst, VectorType const & src) const
{
  mass_operator.evaluate(dst, src);
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_add_damping_operator(VectorType & dst, VectorType const & src) const
{
  if(param.weak_damping_active)
  {
    VectorType tmp;
    tmp.reinit(src);
    tmp.equ(param.weak_damping_coefficient, src);

    // mass_operator includes density as scaling_factor. Evaluate including the
    // values in Dirichlet degrees of freedom, consistent with the residual.
    mass_operator.evaluate_add(dst, tmp);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_add_boundary_mass_operator(VectorType &       dst,
                                                           VectorType const & src) const
{
  // boundary mass operator is used to add velocity-dependent Robin boundary integral on the rhs for
  // the instationary case
  if(boundary_mass_operator.non_empty() and param.problem_type == ProblemType::Unsteady)
  {
    boundary_mass_operator.evaluate_add(dst, src);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_add_boundary_mass_operator_fsi_robin(VectorType &       dst,
                                                                     VectorType const & src) const
{
  if(boundary_mass_operator_fsi_robin.non_empty() and param.problem_type == ProblemType::Unsteady)
  {
    boundary_mass_operator_fsi_robin.evaluate_add(dst, src);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::update_boundary_mass_operator(Number const factor) const
{
  boundary_mass_operator.set_scaling_factor(factor);

  std::map<dealii::types::boundary_id, std::pair<bool, Number>> robin_c_param;

  // update operator data from boundary_descriptor's velocity part from Robin boundaries
  if(param.problem_type == ProblemType::Unsteady)
  {
    for(auto const & entry : this->boundary_descriptor->robin_bc)
    {
      dealii::types::boundary_id boundary_id      = entry.first;
      RobinParameters const &    robin_parameters = entry.second;

      if(std::abs(robin_parameters.velocity_coefficient_c) > 1e-20)
      {
        robin_c_param.insert(
          std::make_pair(boundary_id,
                         std::make_pair(robin_parameters.velocity_normal_projection,
                                        robin_parameters.velocity_coefficient_c)));
      }
    }
  }

  boundary_mass_operator.set_ids_normal_coefficients(robin_c_param);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_fsi_robin_parameters(
  std::set<dealii::types::boundary_id> const & boundary_IDs,
  double const &                               robin_parameter) const
{
  // We assume that this function is called with only the fluid--structure interface boundary ID
  // given in `boundary_IDs`. All but the velocity scaling parameter are zero. Normal projection of
  // the velocity is not considered, corresponding to standard Robin fluid--structure coupling.

  // With spatial integration, the Robin terms in the residual are integrated
  // over the deformed surface, while the velocity terms on the right-hand side
  // stemming from the time integrator and the fluid are integrated over the
  // reference surface, such that these do not cancel.
  AssertThrow(not(param.large_deformation and param.spatial_integration) or
                std::abs(robin_parameter) < 1e-20,
              dealii::ExcMessage("Robin coupling not implemented for spatial integration."));

  std::map<dealii::types::boundary_id, RobinParameters> robin_bc =
    this->boundary_descriptor->get_robin_bc();

  for(auto it = boundary_IDs.begin(); it != boundary_IDs.end(); ++it)
  {
    RobinParameters & robin_parameters = robin_bc[*it];

    // Assert Robin parameters are not expected/updated.
    AssertThrow(robin_parameters.velocity_normal_projection == false,
                dealii::ExcMessage("Parameter not supported in dynamic Robin coupling."));
    AssertThrow(robin_parameters.displacement_normal_projection == false,
                dealii::ExcMessage("Parameter not supported in dynamic Robin coupling."));
    AssertThrow(robin_parameters.displacement_coefficient_k == 0.0,
                dealii::ExcMessage("Parameter not supported in dynamic Robin coupling."));
    AssertThrow(robin_parameters.pressure_value == 0.0,
                dealii::ExcMessage("Parameter not supported in dynamic Robin coupling."));
    AssertThrow(robin_parameters.pressure_ramp_time == 0.0,
                dealii::ExcMessage("Parameter not supported in dynamic Robin coupling."));

    robin_parameters.velocity_coefficient_c = robin_parameter;
  }

  this->boundary_descriptor->set_robin_bc(robin_bc);

  // The velocity terms of the Robin boundaries on the right-hand side have to
  // use the same coefficients as the operator.
  if(param.problem_type == ProblemType::Unsteady)
  {
    update_boundary_mass_operator(1.0);

    // The velocity term stemming from the fluid in the Robin coupling
    // condition acts on the fluid--structure interface only.
    std::map<dealii::types::boundary_id, std::pair<bool, Number>> robin_c_param_fsi;
    if(std::abs(robin_parameter) > 1e-20)
    {
      for(auto it = boundary_IDs.begin(); it != boundary_IDs.end(); ++it)
      {
        robin_c_param_fsi.insert(
          std::make_pair(*it, std::make_pair(false, static_cast<Number>(robin_parameter))));
      }
    }
    boundary_mass_operator_fsi_robin.set_ids_normal_coefficients(robin_c_param_fsi);
  }

  set_operator_device_update_needed();
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_nonlinear_residual(VectorType &       dst,
                                                   VectorType const & src,
                                                   VectorType const & const_vector,
                                                   double const       factor,
                                                   double const       factor_boundary,
                                                   double const       time) const
{
  ProfilerScope const scope("Residual");

  // elasticity operator: make sure that constrained degrees of freedom have been set correctly
  // before evaluating the elasticity operator.
  ++n_residual_evaluations;
  update_elasticity_operator(factor, factor_boundary, time);

  elasticity_operator_nonlinear.evaluate_nonlinear(dst, src);

  // dynamic problems
  if(param.problem_type == ProblemType::Unsteady)
  {
    dst.add(1.0, const_vector);
  }

  // body forces
  if(param.body_force)
  {
    VectorType body_forces;
    body_forces.reinit(dst);
    body_force_operator.evaluate_add(body_forces, src, time);
    dst -= body_forces;
  }

  // force acting on the fluid--structure interface
  if(force_fsi_interface.size() > 0)
  {
    dst.add(-1.0, force_fsi_interface);
  }

  // Robin springs at rest in a displaced configuration
  if(robin_spring_force.size() > 0)
  {
    dst.add(-1.0, robin_spring_force);
  }

  // To ensure convergence of the Newton solver, the residual has to be zero
  // for constrained degrees of freedom as well, which might not be the case
  // in general, e.g. due to `const_vector`. Hence, we set the constrained
  // degrees of freedom explicitly to zero.
  elasticity_operator_nonlinear.set_constrained_dofs_to_zero(dst);

  if(print_extended_diagnostics)
  {
    n_last_trial_fiber_switch_changes =
      elasticity_operator_nonlinear.count_fiber_switch_differences(src);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_solution_linearization(VectorType const & vector) const
{
  ++n_tangent_linearizations;
  set_operator_device_update_needed();
  elasticity_operator_nonlinear.set_solution_linearization(vector,
                                                           true /* update_cell_data */,
                                                           true /* update_mapping */,
                                                           true /* update_matrix_if_necessary */);

  if(print_extended_diagnostics)
  {
    n_last_linearization_fiber_switch_changes =
      elasticity_operator_nonlinear.update_fiber_switch_state(vector);
    n_total_fiber_switch_changes += n_last_linearization_fiber_switch_changes;
    n_last_trial_fiber_switch_changes = 0ull;

    pcout << "[SOLID_NEWTON_LIN] lin=" << n_tangent_linearizations
          << " fib_switch_qpts=" << n_last_linearization_fiber_switch_changes << std::endl;
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::reset_fiber_switch_tracking() const
{
  if(param.large_deformation)
    elasticity_operator_nonlinear.reset_fiber_switch_state();
  n_total_fiber_switch_changes              = 0ull;
  n_last_linearization_fiber_switch_changes = 0ull;
  n_last_trial_fiber_switch_changes         = 0ull;
}

template<int dim, typename Number>
void
Operator<dim, Number>::export_configuration(OutputData const & output_data,
                                            VectorType const & vector) const
{
  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.export_configuration(output_data, vector);
  }
  else
  {
    AssertThrow(param.large_deformation == true,
                dealii::ExcMessage("Exporting the configuration in the "
                                   "small train case is not implemented. "
                                   "Use standard output instead."));
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::shift_reference_configuration(VectorType const & vector)
{
  AssertThrow(param.device == Device::CPU or boundary_descriptor->dirichlet_normal_bc.empty(),
              dealii::ExcMessage("Not implemented for Device = GPU."));

  set_operator_device_update_needed();

  // Update the mapping of the matrix-free object in the fine level operator.
  elasticity_operator_nonlinear.shift_reference_configuration(vector);

  // The zero normal constraints depend on the normal vectors of the reference
  // configuration, so we rebuild the constraints with the shifted mapping and
  // re-initialize the matrix-free object of the reference configuration.
  if(not(boundary_descriptor->dirichlet_normal_bc.empty()))
  {
    initialize_affine_constraints(
      elasticity_operator_nonlinear.get_mapping_reference_configuration());
    elasticity_operator_nonlinear.reinit_matrix_free_reference_configuration(*matrix_free_data);
  }

  // Update the matrix-free objects' mappings on coarse multigrid levels.
  if(param.preconditioner == Preconditioner::Multigrid and not postprocessing_only)
  {
    std::shared_ptr<MultigridPreconditioner<dim, Number>> mg_preconditioner =
      std::dynamic_pointer_cast<MultigridPreconditioner<dim, Number>>(preconditioner);
    mg_preconditioner->shift_reference_configuration(vector);
  }

  // `vector` maps the configuration the inverse analysis is solved for to the
  // current reference configuration.
  if(param.problem_type == ProblemType::InverseAnalysis and
     param.inverse_analysis_robin_springs_at_target)
  {
    VectorType rest_displacement(vector);
    rest_displacement *= -1.0;
    set_robin_spring_rest_displacement(rest_displacement);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_robin_spring_rest_displacement(VectorType const & displacement)
{
  AssertThrow(param.large_deformation,
              dealii::ExcMessage("Robin springs at rest in a displaced configuration are only "
                                 "implemented for large deformations."));

  // Copy into a vector with the layout of the operator, `displacement` might
  // have a different ghost layout.
  VectorType rest_displacement;
  initialize_dof_vector(rest_displacement);
  rest_displacement.copy_locally_owned_data_from(displacement);
  robin_spring_rest_displacement = rest_displacement;

  initialize_dof_vector(robin_spring_force);
  elasticity_operator_nonlinear.evaluate_robin_spring(robin_spring_force, rest_displacement);
}

template<int dim, typename Number>
void
Operator<dim, Number>::update_material_fiber_directions(VectorType const & displacement) const
{
  AssertThrow(param.large_deformation,
              dealii::ExcMessage("The pull-back of the fiber directions is only implemented "
                                 "for large deformations."));

  VectorType displacement_ghosted;
  initialize_dof_vector(displacement_ghosted);
  displacement_ghosted.copy_locally_owned_data_from(displacement);
  displacement_ghosted.update_ghost_values();

  set_operator_device_update_needed();
  elasticity_operator_nonlinear.update_material_fiber_directions(displacement_ghosted);

  if(param.preconditioner == Preconditioner::Multigrid and not postprocessing_only)
  {
    std::shared_ptr<MultigridPreconditioner<dim, Number>> mg_preconditioner =
      std::dynamic_pointer_cast<MultigridPreconditioner<dim, Number>>(preconditioner);
    AssertThrow(mg_preconditioner.get() != nullptr,
                dealii::ExcMessage("MultigridPreconditioner pointer is null."));
    mg_preconditioner->update_material_fiber_directions(displacement_ghosted);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::update_material_stiffness_scaling(VectorType const & displacement) const
{
  VectorType displacement_resolved;
  initialize_dof_vector(displacement_resolved);
  displacement_resolved.copy_locally_owned_data_from(displacement);
  set_operator_device_update_needed();
  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.set_inhomogeneous_constrained_values(displacement_resolved);
    elasticity_operator_nonlinear.update_material_stiffness_scaling(&displacement_resolved);
  }
  else
  {
    elasticity_operator_linear.set_inhomogeneous_constrained_values(displacement_resolved);
    elasticity_operator_linear.update_material_stiffness_scaling(&displacement_resolved);
  }

  assemble_matrix_if_matrix_based();

  if(param.preconditioner == Preconditioner::Multigrid and not postprocessing_only)
  {
    std::shared_ptr<MultigridPreconditioner<dim, Number>> mg_preconditioner =
      std::dynamic_pointer_cast<MultigridPreconditioner<dim, Number>>(preconditioner);
    AssertThrow(mg_preconditioner.get() != nullptr,
                dealii::ExcMessage("MultigridPreconditioner pointer is null."));
    mg_preconditioner->update_material_stiffness_scaling(displacement_resolved);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_newton_solver_data(Newton::SolverData const & solver_data) const
{
  AssertThrow(newton_solver.get() != nullptr,
              dealii::ExcMessage("Newton solver is only initialized for nonlinear problems."));
  newton_solver->set_solver_data(solver_data);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_linear_solver_relative_tolerance(double const rel_tol) const
{
  AssertThrow(linear_solver.get() != nullptr,
              dealii::ExcMessage("Linear solver has not been initialized."));
  linear_solver->set_relative_tolerance(rel_tol);
}

template<int dim, typename Number>
bool
Operator<dim, Number>::valid_deformation(VectorType const & displacement) const
{
  AssertThrow(param.large_deformation,
              dealii::ExcMessage("valid_deformation() requires large_deformation == true."));
  VectorType displacement_resolved;
  initialize_dof_vector(displacement_resolved);
  displacement_resolved.copy_locally_owned_data_from(displacement);
  elasticity_operator_nonlinear.set_inhomogeneous_constrained_values(displacement_resolved);
  return elasticity_operator_nonlinear.valid_deformation(displacement_resolved);
}

template<int dim, typename Number>
void
Operator<dim, Number>::get_reference_coordinates(VectorType & grid_coordinates) const
{
  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.get_reference_coordinates(grid_coordinates);
  }
  else
  {
    elasticity_operator_linear.get_reference_coordinates(grid_coordinates);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::assemble_matrix_if_matrix_based() const
{
  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.assemble_matrix_if_matrix_based();
  }
  else
  {
    elasticity_operator_linear.assemble_matrix_if_matrix_based();
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_elasticity_operator(VectorType &       dst,
                                                    VectorType const & src,
                                                    double const       factor,
                                                    double const       factor_boundary,
                                                    double const       time) const
{
  update_elasticity_operator(factor, factor_boundary, time);

  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.evaluate_nonlinear(dst, src);
  }
  else
  {
    elasticity_operator_linear.evaluate(dst, src);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_unconstrained_internal_residual(
  VectorType &       dst,
  VectorType const & displacement) const
{
  if(dst.size() == 0)
    initialize_dof_vector(dst);
  dst = 0.0;

  VectorType disp_full;
  initialize_dof_vector(disp_full);
  disp_full.copy_locally_owned_data_from(displacement);

  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.set_inhomogeneous_constrained_values(disp_full);
    elasticity_operator_nonlinear.evaluate_unconstrained_internal_residual(dst, disp_full);
  }
  else
  {
    elasticity_operator_linear.set_inhomogeneous_constrained_values(disp_full);
    elasticity_operator_linear.evaluate_unconstrained_linear_residual(dst, disp_full);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::compute_unconstrained_tangent_diagonal(VectorType &       diagonal,
                                                              VectorType const & displacement) const
{
  if(diagonal.size() == 0)
    initialize_dof_vector(diagonal);
  diagonal = 0.0;

  if(param.large_deformation)
  {
    VectorType disp_full;
    initialize_dof_vector(disp_full);
    disp_full.copy_locally_owned_data_from(displacement);
    elasticity_operator_nonlinear.set_inhomogeneous_constrained_values(disp_full);
    elasticity_operator_nonlinear.compute_unconstrained_tangent_diagonal_at(diagonal, disp_full);
  }
  else
  {
    elasticity_operator_linear.compute_unconstrained_tangent_diagonal(diagonal);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::update_elasticity_operator(double const factor,
                                                  double const factor_boundary,
                                                  double const time) const
{
  if(operator_device != nullptr)
  {
    ElasticityOperatorBase<dim, Number> const & elasticity_operator =
      param.large_deformation ?
        static_cast<ElasticityOperatorBase<dim, Number> const &>(elasticity_operator_nonlinear) :
        elasticity_operator_linear;
    if(elasticity_operator.get_scaling_factor_mass_operator() != factor or
       elasticity_operator.get_scaling_factor_mass_boundary_operator() != factor_boundary)
      set_operator_device_update_needed();
  }

  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.set_scaling_factor_mass_operator(factor);
    elasticity_operator_nonlinear.set_scaling_factor_mass_boundary_operator(factor_boundary);
    elasticity_operator_nonlinear.set_time(time);
  }
  else
  {
    elasticity_operator_linear.set_scaling_factor_mass_operator(factor);
    elasticity_operator_linear.set_scaling_factor_mass_boundary_operator(factor_boundary);
    elasticity_operator_linear.set_time(time);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_elasticity_operator(VectorType & dst, VectorType const & src) const
{
  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.vmult(dst, src);
  }
  else
  {
    elasticity_operator_linear.vmult(dst, src);
  }
}

template<int dim, typename Number>
std::tuple<unsigned int, unsigned int>
Operator<dim, Number>::solve_nonlinear(VectorType &       sol,
                                       VectorType const & const_vector,
                                       double const       scaling_factor_acceleration,
                                       double const       scaling_factor_velocity,
                                       double const       time,
                                       bool const         update_preconditioner) const
{
  ProfilerScope const scope("Newton solver");

  // update operators
  double const scaling_factor_mass =
    compute_scaling_factor_mass(scaling_factor_acceleration, scaling_factor_velocity);
  residual_operator.update(const_vector, scaling_factor_mass, scaling_factor_velocity, time);

  linearized_operator.update(scaling_factor_mass, scaling_factor_velocity, time);

  // Matrix-based implementation: note that the re-assembly of the matrix is done in the function
  // `set_solution_linearization()` called by the Newton solver.

  // Matrix-based implementation: note that the re-assembly of the matrix is done in the function
  // set_solution_linearization() called by the Newton solver.

  // set inhomogeneous Dirichlet values, hanging node and periodicity constraints in order to
  // evaluate the nonlinear residual correctly
  elasticity_operator_nonlinear.set_time(time);
  elasticity_operator_nonlinear.set_inhomogeneous_constrained_values(sol);

  // call Newton solver
  Newton::UpdateData update;
  update.do_update                = update_preconditioner;
  update.update_every_newton_iter = param.update_preconditioner_every_newton_iterations;
  // This update would be useless if the next solve updates the preconditioner before using it.
  update.update_once_converged = param.update_preconditioner_once_newton_converged and
                                 param.update_preconditioner_every_time_steps > 1;

  // solve nonlinear problem
  auto const iter = newton_solver->solve(sol, update);

  // The Newton solver does not update constrained degrees of freedom with
  // entries, e.g., hanging nodes or zero normal displacement on curved
  // boundaries, since `dealii::MatrixFree` resolves them when reading. Users of
  // the solution outside `dealii::MatrixFree`, e.g., mappings, output or point
  // evaluation, read all values, so we resolve the constraints here.
  elasticity_operator_nonlinear.set_inhomogeneous_constrained_values(sol);

  return iter;
}

template<int dim, typename Number>
void
Operator<dim, Number>::rhs(VectorType & dst, double const time) const
{
  ++n_residual_evaluations;
  dst = 0.0;

  // body force
  if(param.body_force)
  {
    // src is irrelevant for linear problem, since
    // pull_back_body_force = false in this case.
    VectorType src;
    body_force_operator.evaluate_add(dst, src, time);
  }

  // Neumann BCs and inhomogeneous Dirichlet BCs
  elasticity_operator_linear.set_time(time);
  elasticity_operator_linear.rhs_add(dst);

  // force acting on the fluid--structure interface
  if(force_fsi_interface.size() > 0)
  {
    dst.add(1.0, force_fsi_interface);
  }
}

template<int dim, typename Number>
unsigned int
Operator<dim, Number>::solve_linear(VectorType &       sol,
                                    VectorType const & rhs,
                                    double const       scaling_factor_acceleration,
                                    double const       scaling_factor_velocity,
                                    double const       time,
                                    bool const         update_preconditioner) const
{
  // unsteady problems
  double const scaling_factor_mass =
    compute_scaling_factor_mass(scaling_factor_acceleration, scaling_factor_velocity);

  update_elasticity_operator(scaling_factor_mass, scaling_factor_velocity, time);

  // The scaling factors (time step size, Robin parameters) may have changed since the last solve,
  // so a matrix-based operator is re-assembled. This does nothing for a matrix-free implementation.
  ++n_tangent_linearizations;
  elasticity_operator_linear.assemble_matrix_if_matrix_based();

  if(preconditioner.get() != nullptr and (preconditioner->needs_update() or update_preconditioner))
    ++n_preconditioner_updates;
  linear_solver->update_preconditioner(update_preconditioner);

  // solve linear system of equations
  unsigned int const iterations = linear_solver->solve(sol, rhs);

  // Set Dirichlet degrees of freedom according to Dirichlet boundary condition.
  elasticity_operator_linear.set_time(time);
  elasticity_operator_linear.set_inhomogeneous_constrained_values(sol);

  return iterations;
}

template<int dim, typename Number>
std::shared_ptr<dealii::MatrixFree<dim, Number> const>
Operator<dim, Number>::get_matrix_free() const
{
  return matrix_free;
}

template<int dim, typename Number>
dealii::Mapping<dim> const &
Operator<dim, Number>::get_mapping() const
{
  return *mapping;
}

template<int dim, typename Number>
dealii::DoFHandler<dim> const &
Operator<dim, Number>::get_dof_handler() const
{
  return dof_handler;
}

template<int dim, typename Number>
dealii::DoFHandler<dim> const &
Operator<dim, Number>::get_dof_handler_scalar_postprocessing() const
{
  AssertThrow(setup_scalar_field_postprocessing,
              dealii::ExcMessage("Scalar postprocessing dof handler has not been set up."));

  return *dof_handler_scalar_postprocessing;
}

template<int dim, typename Number>
dealii::DoFHandler<dim> const &
Operator<dim, Number>::get_dof_handler_vector_postprocessing() const
{
  AssertThrow(setup_vector_field_postprocessing,
              dealii::ExcMessage("Vector postprocessing dof handler has not been set up."));

  return *dof_handler_vector_postprocessing;
}

template<int dim, typename Number>
dealii::types::global_dof_index
Operator<dim, Number>::get_number_of_dofs() const
{
  return dof_handler.n_dofs();
}

template<int dim, typename Number>
void
Operator<dim, Number>::serialize_vectors(std::vector<VectorType const *> const & vectors) const
{
  serialize_vectors(vectors, param.restart_data);
}

template<int dim, typename Number>
void
Operator<dim, Number>::serialize_vectors(std::vector<VectorType const *> const & vectors,
                                         RestartData const &                     restart_data) const
{
  DeserializationParameters deserialization_parameters;
  deserialization_parameters.degree                 = param.degree;
  deserialization_parameters.mapping_degree         = param.mapping_degree;
  deserialization_parameters.consider_mapping_write = restart_data.consider_mapping_write;
  deserialization_parameters.triangulation_type     = param.grid.triangulation_type;
  deserialization_parameters.n_vectors_u            = vectors.size();
  deserialization_parameters.n_vectors_p            = 0;
  write_deserialization_parameters(mpi_comm, restart_data, deserialization_parameters);

  std::vector<dealii::DoFHandler<dim> const *> dof_handlers{&dof_handler};
  std::vector<std::vector<VectorType const *>> vectors_per_dof_handler{vectors};
  if(restart_data.consider_mapping_write)
  {
    dealii::DoFHandler<dim>                        dof_handler_mapping(*grid->triangulation);
    std::shared_ptr<dealii::hp::FECollection<dim>> fe_mapping = create_finite_element<dim>(
      param.grid.element_type, true /* is_dg */, dim /* n_components */, param.mapping_degree);
    distribute_dofs(dof_handler_mapping, *fe_mapping);

    store_vectors_in_triangulation_and_serialize(restart_data,
                                                 dof_handlers,
                                                 vectors_per_dof_handler,
                                                 this->get_mapping(),
                                                 &dof_handler_mapping,
                                                 param.mapping_degree);
  }
  else
  {
    store_vectors_in_triangulation_and_serialize(restart_data,
                                                 dof_handlers,
                                                 vectors_per_dof_handler);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::deserialize_vectors(std::vector<VectorType *> & vectors)
{
  deserialize_vectors(vectors, param.restart_data);
}

template<int dim, typename Number>
void
Operator<dim, Number>::deserialize_vectors(std::vector<VectorType *> & vectors,
                                           RestartData const &         restart_data)
{
  read_vectors(param, restart_data, dof_handler, vectors, mpi_comm);
  for(VectorType * vec : vectors)
    affine_constraints_periodicity_and_hanging_nodes.distribute(*vec);
}

template<int dim, typename Number>
void
Operator<dim, Number>::setup_after_coarsening_and_refinement()
{
  auto const old_matrix_free = this->matrix_free;

  if(param.large_deformation)
    elasticity_operator_nonlinear.release_integrators();

  force_fsi_interface = VectorType();

  initialize_dof_handler_and_constraints();

  print_parameter(pcout,
                  "number of dofs (total) after adaptive mesh refinement",
                  dof_handler.n_dofs());

  setup();
}

template<int dim, typename Number>
void
Operator<dim, Number>::prepare_coarsening_and_refinement(std::vector<VectorType *> & vectors)
{
  amr_has_initial_displacement_vector    = (initial_displacement_vector.size() > 0);
  amr_has_robin_spring_rest_displacement = (robin_spring_rest_displacement.size() > 0);

  std::vector<VectorType *> all_vectors = vectors;
  if(amr_has_initial_displacement_vector)
    all_vectors.push_back(&initial_displacement_vector);
  if(amr_has_robin_spring_rest_displacement)
    all_vectors.push_back(&robin_spring_rest_displacement);

  solution_transfer = std::make_shared<SolutionTransfer<dim, VectorType>>(dof_handler);
  solution_transfer->prepare_coarsening_and_refinement(
    all_vectors, &affine_constraints_periodicity_and_hanging_nodes);
}

template<int dim, typename Number>
void
Operator<dim, Number>::interpolate_after_coarsening_and_refinement(
  std::vector<VectorType *> & vectors)
{
  for(VectorType * vec : vectors)
    initialize_dof_vector(*vec);

  std::vector<VectorType *> all_vectors = vectors;
  if(amr_has_initial_displacement_vector)
  {
    initialize_dof_vector(initial_displacement_vector);
    all_vectors.push_back(&initial_displacement_vector);
  }
  if(amr_has_robin_spring_rest_displacement)
  {
    initialize_dof_vector(robin_spring_rest_displacement);
    all_vectors.push_back(&robin_spring_rest_displacement);
  }

  AssertThrow(solution_transfer != nullptr,
              dealii::ExcMessage("prepare_coarsening_and_refinement() must be called before "
                                 "interpolate_after_coarsening_and_refinement()."));
  solution_transfer->interpolate_after_coarsening_and_refinement(
    all_vectors, &affine_constraints_periodicity_and_hanging_nodes);
  solution_transfer.reset();

  if(amr_has_robin_spring_rest_displacement)
  {
    VectorType const rest_copy(robin_spring_rest_displacement);
    set_robin_spring_rest_displacement(rest_copy);
  }

  amr_has_initial_displacement_vector    = false;
  amr_has_robin_spring_rest_displacement = false;
}

template<int dim, typename Number>
void
Operator<dim, Number>::read_vectors(Parameters const &              param,
                                    RestartData const &             restart_data,
                                    dealii::DoFHandler<dim> const & dof_handler,
                                    std::vector<VectorType *> &     vectors,
                                    MPI_Comm const &                mpi_comm)
{
  AssertThrow(restart_data.discretization_identical,
              dealii::ExcMessage("Restart with changing discretization is not "
                                 "implemented for Structure."));

  std::vector<bool> const has_ghost_elements = get_ghost_state(vectors);

  DeserializationParameters const deserialization_parameters =
    read_deserialization_parameters(mpi_comm, restart_data);

  if(deserialization_parameters.n_vectors_u != dealii::numbers::invalid_unsigned_int)
  {
    AssertThrow(deserialization_parameters.n_vectors_u == vectors.size(),
                dealii::ExcMessage("Number of serialized structure vectors (" +
                                   std::to_string(deserialization_parameters.n_vectors_u) +
                                   ") does not match the number of vectors to deserialize (" +
                                   std::to_string(vectors.size()) + ")."));
  }

  AssertThrow(deserialization_parameters.degree == param.degree,
              dealii::ExcMessage("Serialized structure polynomial degree (" +
                                 std::to_string(deserialization_parameters.degree) +
                                 ") does not match current degree (" +
                                 std::to_string(param.degree) + ")."));

  std::shared_ptr<dealii::Triangulation<dim>> checkpoint_triangulation =
    deserialize_triangulation<dim>(restart_data,
                                   deserialization_parameters.triangulation_type,
                                   mpi_comm);

  dealii::DoFHandler<dim> checkpoint_dof_handler(*checkpoint_triangulation);
  ElementType const       checkpoint_element_type = get_element_type(*checkpoint_triangulation);

  std::shared_ptr<dealii::hp::FECollection<dim>> checkpoint_fe =
    create_finite_element<dim>(checkpoint_element_type,
                               false /* is_dg */,
                               dim /* n_components */,
                               deserialization_parameters.degree);
  distribute_dofs(checkpoint_dof_handler, *checkpoint_fe);

  std::vector<dealii::DoFHandler<dim> const *> checkpoint_dof_handlers{&checkpoint_dof_handler};

  std::vector<VectorType>                checkpoint_vectors(vectors.size());
  std::vector<std::vector<VectorType *>> checkpoint_vectors_ptr(1);
  checkpoint_vectors_ptr[0].resize(vectors.size());
  for(unsigned int i = 0; i < vectors.size(); ++i)
  {
    checkpoint_vectors[i].reinit(checkpoint_dof_handler.locally_owned_dofs(), mpi_comm);
    checkpoint_vectors_ptr[0][i] = &checkpoint_vectors[i];
  }

  if(deserialization_parameters.consider_mapping_write)
  {
    dealii::DoFHandler<dim> checkpoint_dof_handler_mapping(*checkpoint_triangulation);
    std::shared_ptr<dealii::hp::FECollection<dim>> checkpoint_fe_mapping =
      create_finite_element<dim>(checkpoint_element_type,
                                 true /* is_dg */,
                                 dim /* n_components */,
                                 deserialization_parameters.mapping_degree);
    distribute_dofs(checkpoint_dof_handler_mapping, *checkpoint_fe_mapping);

    load_vectors(checkpoint_vectors_ptr,
                 checkpoint_dof_handlers,
                 &checkpoint_dof_handler_mapping,
                 deserialization_parameters.mapping_degree);
  }
  else
  {
    load_vectors(checkpoint_vectors_ptr, checkpoint_dof_handlers);
  }

  copy_vectors_by_cell_id(checkpoint_dof_handler, checkpoint_vectors_ptr[0], dof_handler, vectors);

  set_ghost_state(vectors, has_ghost_elements);
}

template<int dim, typename Number>
bool
Operator<dim, Number>::is_nonlinear() const
{
  return param.large_deformation;
}

template<int dim, typename Number>
void
Operator<dim, Number>::resolve_step_constraints(VectorType & sol_mid, double const time) const
{
  if(param.large_deformation)
  {
    elasticity_operator_nonlinear.set_time(time);
    elasticity_operator_nonlinear.set_inhomogeneous_constrained_values(sol_mid);
  }
  else
  {
    elasticity_operator_linear.set_time(time);
    elasticity_operator_linear.set_inhomogeneous_constrained_values(sol_mid);
  }
}

template<int dim, typename Number>
bool
Operator<dim, Number>::is_valid_deformation(VectorType const & sol_mid) const
{
  if(param.large_deformation)
    return valid_deformation(sol_mid);
  else
    return true;
}

template<int dim, typename Number>
void
Operator<dim, Number>::evaluate_step_residual(VectorType &       dst,
                                              VectorType const & sol_mid,
                                              VectorType const & const_vector,
                                              double const       scaling_factor_acceleration,
                                              double const       scaling_factor_velocity,
                                              double const       time) const
{
  double const scaling_factor_mass =
    compute_scaling_factor_mass(scaling_factor_acceleration, scaling_factor_velocity);

  VectorType sol_resolved;
  initialize_dof_vector(sol_resolved);
  sol_resolved.copy_locally_owned_data_from(sol_mid);
  resolve_step_constraints(sol_resolved, time);

  if(param.large_deformation)
  {
    evaluate_nonlinear_residual(
      dst, sol_resolved, const_vector, scaling_factor_mass, scaling_factor_velocity, time);
  }
  else
  {
    ++n_residual_evaluations;
    update_elasticity_operator(scaling_factor_mass, scaling_factor_velocity, time);
    elasticity_operator_linear.evaluate(dst, sol_resolved);

    if(param.problem_type == ProblemType::Unsteady)
    {
      dst.add(1.0, const_vector);
    }

    if(param.body_force)
    {
      VectorType body_forces;
      body_forces.reinit(dst);
      body_force_operator.evaluate_add(body_forces, sol_resolved, time);
      dst -= body_forces;
    }

    if(force_fsi_interface.size() > 0)
    {
      dst.add(-1.0, force_fsi_interface);
    }

    elasticity_operator_linear.set_constrained_dofs_to_zero(dst);
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::linearize_for_step(VectorType const & sol_mid,
                                          double const       scaling_factor_acceleration,
                                          double const       scaling_factor_velocity,
                                          double const       time,
                                          bool const         update_preconditioner) const
{
  double const scaling_factor_mass =
    compute_scaling_factor_mass(scaling_factor_acceleration, scaling_factor_velocity);

  update_elasticity_operator(scaling_factor_mass, scaling_factor_velocity, time);

  if(param.large_deformation)
  {
    VectorType sol_resolved;
    initialize_dof_vector(sol_resolved);
    sol_resolved.copy_locally_owned_data_from(sol_mid);
    elasticity_operator_nonlinear.set_inhomogeneous_constrained_values(sol_resolved);
    set_solution_linearization(sol_resolved);
  }
  else
  {
    ++n_tangent_linearizations;
    elasticity_operator_linear.assemble_matrix_if_matrix_based();
  }

  if(preconditioner.get() != nullptr and (preconditioner->needs_update() or update_preconditioner))
  {
    ++n_preconditioner_updates;
    preconditioner->update();
  }
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_step_tangent(VectorType & dst, VectorType const & src) const
{
  apply_elasticity_operator(dst, src);
}

template<int dim, typename Number>
void
Operator<dim, Number>::apply_preconditioner(VectorType & dst, VectorType const & src) const
{
  if(preconditioner.get() != nullptr)
    preconditioner->vmult(dst, src);
  else
    dst.copy_locally_owned_data_from(src);
}

template<int dim, typename Number>
void
Operator<dim, Number>::set_inexact_solver_mode(bool const   active,
                                               double const rel_tol_override,
                                               bool const   allow_tightening) const
{
  bool const was_active = inexact_solver_mode_active;
  bool const has_newton = (newton_solver.get() != nullptr) and param.large_deformation;

  if(linear_solver.get() != nullptr)
  {
    if(active)
    {
      if(not was_active)
        saved_linear_solver_data = linear_solver->get_solver_data();
      SolverData relaxed = saved_linear_solver_data;
      if(allow_tightening)
      {
        relaxed.rel_tol = rel_tol_override;
        relaxed.abs_tol = std::min(saved_linear_solver_data.abs_tol, 1.e-15);
      }
      else if(has_newton)
      {
        relaxed.rel_tol =
          std::max(saved_linear_solver_data.rel_tol, std::min(0.2, 0.2 * rel_tol_override));
      }
      else
      {
        relaxed.rel_tol = std::max(saved_linear_solver_data.rel_tol, rel_tol_override);
      }
      linear_solver->set_solver_data(relaxed);
    }
    else if(was_active)
    {
      linear_solver->set_solver_data(saved_linear_solver_data);
    }
  }

  if(has_newton)
  {
    if(active)
    {
      if(not was_active)
        saved_newton_solver_data = newton_solver->get_solver_data();
      Newton::SolverData relaxed = saved_newton_solver_data;
      if(allow_tightening)
      {
        relaxed.rel_tol = rel_tol_override;
        relaxed.abs_tol = std::min(saved_newton_solver_data.abs_tol, 1.e-14);
      }
      else
      {
        relaxed.rel_tol = std::max(saved_newton_solver_data.rel_tol, rel_tol_override);
      }
      newton_solver->set_solver_data(relaxed);
    }
    else if(was_active)
    {
      newton_solver->set_solver_data(saved_newton_solver_data);
    }
  }

  inexact_solver_mode_active = active;
}

template<int dim, typename Number>
typename Interface::Operator<Number>::StepMechanicalDiagnostics
Operator<dim, Number>::compute_step_mechanical_diagnostics(VectorType const & displacement,
                                                           VectorType const & velocity) const
{
  typename Interface::Operator<Number>::StepMechanicalDiagnostics diag;

  VectorType m_v;
  initialize_dof_vector(m_v);
  evaluate_mass_operator(m_v, velocity);
  diag.kinetic_energy = 0.5 * static_cast<double>(velocity * m_v);

  bool has_fibers = false;
  if(material_descriptor.get() != nullptr)
  {
    for(auto const & kv : *material_descriptor)
      if(kv.second.get() != nullptr and
         kv.second->type == MaterialType::IncompressibleFibrousTissue)
        has_fibers = true;
  }

  bool const was_ghosted = displacement.has_ghost_elements();
  displacement.update_ghost_values();

  CellIntegratorMixed<dim, dim, Number> integrator_mixed(*matrix_free,
                                                         get_dof_index(),
                                                         get_quad_index());
  double                                local_el_energy = 0.0;
  double                                local_min_J     = std::numeric_limits<double>::max();
  double                                local_max_fib   = 0.0;

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    integrator_mixed.reinit(cell);
    CellIntegrator<dim, dim, Number> & integrator = integrator_mixed.get();
    integrator.read_dof_values_plain(displacement);
    integrator.evaluate(dealii::EvaluationFlags::gradients);
    unsigned int const n_lanes = matrix_free->n_active_entries_per_cell_batch(cell);

    bool cell_has_fibers = false;
    if(param.large_deformation and has_fibers and n_lanes > 0)
    {
      auto const mat_id = matrix_free->get_cell_iterator(cell, 0)->material_id();
      auto const it     = material_descriptor->find(mat_id);
      if(it != material_descriptor->end() and it->second.get() != nullptr and
         it->second->type == MaterialType::IncompressibleFibrousTissue)
      {
        cell_has_fibers = true;
      }
    }

    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      auto const grad_d = integrator.get_gradient(q);
      auto const F      = compute_F(grad_d);
      auto const J      = determinant(F);
      auto const jxw    = integrator.JxW(q);

      for(unsigned int v = 0; v < n_lanes; ++v)
        local_min_J = std::min(local_min_J, static_cast<double>(J[v]));

      if(param.large_deformation)
      {
        Material<dim, Number> const & mat =
          elasticity_operator_nonlinear.get_material_in_cell(*matrix_free, cell);
        auto const psi = mat.strain_energy_density_eval(grad_d, cell, q);
        for(unsigned int v = 0; v < n_lanes; ++v)
          local_el_energy += static_cast<double>(psi[v] * jxw[v]);

        if(cell_has_fibers)
        {
          auto const E   = compute_E_scaled<dim, Number, Number, true>(grad_d, 1.0);
          auto const M_1 = mat.get_mean_fiber_directions_M1(cell, q);
          for(unsigned int i = 0; i < M_1.size(); ++i)
          {
            auto const stretch =
              std::sqrt(compute_squared_fiber_stretch<dim, Number, true>(M_1[i], E));
            for(unsigned int v = 0; v < n_lanes; ++v)
              local_max_fib = std::max(local_max_fib, static_cast<double>(stretch[v]));
          }
        }
      }
    }
  }

  if(not was_ghosted)
    displacement.zero_out_ghost_values();

  MPI_Comm const comm = dof_handler.get_mpi_communicator();
  diag.min_jacobian   = dealii::Utilities::MPI::min(local_min_J, comm);
  if(param.large_deformation)
  {
    diag.elastic_energy    = dealii::Utilities::MPI::sum(local_el_energy, comm);
    diag.max_fiber_stretch = has_fibers ? dealii::Utilities::MPI::max(local_max_fib, comm) : 1.0;
  }
  else
  {
    VectorType k_d;
    initialize_dof_vector(k_d);
    evaluate_unconstrained_internal_residual(k_d, displacement);
    diag.elastic_energy    = 0.5 * static_cast<double>(displacement * k_d);
    diag.max_fiber_stretch = 1.0;
  }

  return diag;
}

template<int dim, typename Number>
typename Operator<dim, Number>::SolutionNorms
Operator<dim, Number>::compute_solution_norms(VectorType const & displacement) const
{
  bool const was_ghosted = displacement.has_ghost_elements();
  if(not was_ghosted)
    displacement.update_ghost_values();

  ElasticityOperatorBase<dim, Number> const * elasticity_operator = &elasticity_operator_linear;
  if(param.large_deformation)
    elasticity_operator = &elasticity_operator_nonlinear;

  CellIntegratorMixed<dim, dim, Number> integrator_mixed(*matrix_free,
                                                         get_dof_index(),
                                                         get_quad_index());

  // integrals of |u|^2, |Grad(u)|^2, |P|^2, and the strain energy density
  std::array<double, 4> integrals{};

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    integrator_mixed.reinit(cell);
    CellIntegrator<dim, dim, Number> & integrator = integrator_mixed.get();
    integrator.read_dof_values_plain(displacement);
    integrator.evaluate(dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients);

    Material<dim, Number> const & material =
      elasticity_operator->get_material_in_cell(*matrix_free, cell);

    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      auto const grad_d = integrator.get_gradient(q);

      dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> stress;
      dealii::VectorizedArray<Number>                         strain_energy;
      if(not param.large_deformation)
      {
        stress        = material.second_piola_kirchhoff_stress_eval(grad_d, cell, q);
        strain_energy = 0.5 * scalar_product(stress, grad_d);
      }
      else
      {
        auto const F = compute_F(grad_d);
        if(param.spatial_integration and not param.force_material_residual)
          stress = material.kirchhoff_stress_eval(grad_d, cell, q) * transpose(invert(F));
        else
          stress = F * material.second_piola_kirchhoff_stress_eval(grad_d, cell, q);
        strain_energy = material.strain_energy_density_eval(grad_d, cell, q);
      }

      std::array<dealii::VectorizedArray<Number>, 4> const integrands{
        {integrator.get_value(q).norm_square(),
         grad_d.norm_square(),
         stress.norm_square(),
         strain_energy}};

      for(unsigned int i = 0; i < integrands.size(); ++i)
      {
        auto const contribution = integrands[i] * integrator.JxW(q);
        for(unsigned int v = 0; v < matrix_free->n_active_entries_per_cell_batch(cell); ++v)
          integrals[i] += contribution[v];
      }
    }
  }

  if(not was_ghosted)
    displacement.zero_out_ghost_values();

  for(double & integral : integrals)
    integral = dealii::Utilities::MPI::sum(integral, dof_handler.get_mpi_communicator());

  SolutionNorms norms;
  norms.displacement          = std::sqrt(integrals[0]);
  norms.displacement_gradient = std::sqrt(integrals[1]);
  norms.stress                = std::sqrt(integrals[2]);
  norms.strain_energy         = integrals[3];

  return norms;
}

template class Operator<2, float>;
template class Operator<2, double>;

template class Operator<3, float>;
template class Operator<3, double>;

} // namespace Structure
} // namespace ExaDG
