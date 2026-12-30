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

// ExaDG
#include <exadg/functions_and_boundary_conditions/interpolate.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/incompressible_navier_stokes/device/immersed_obstacle_pressure_operator.h>
#include <exadg/incompressible_navier_stokes/device/velocity_operators.h>
#include <exadg/incompressible_navier_stokes/preconditioners/multigrid_preconditioner_projection.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/spatial_operator_base.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/matrix_free/portable/mass_operator.h>
#include <exadg/operators/constraints.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/grid_related_time_step_restrictions.h>
#include <exadg/operators/quadrature.h>
#include <exadg/operators/solution_projection_between_triangulations.h>
#include <exadg/solvers_and_preconditioners/portable/krylov_solver.h>
#include <exadg/solvers_and_preconditioners/preconditioners/additive_schwarz_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/block_jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/inverse_mass_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/solvers/krylov_solver_mixed_precision.h>
#include <exadg/time_integration/restart.h>
#include <exadg/utilities/exceptions.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
SpatialOperatorBase<dim, Number>::SpatialOperatorBase(
  std::shared_ptr<Grid<dim> const>                      grid_in,
  std::shared_ptr<dealii::Mapping<dim> const>           mapping_in,
  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings_in,
  std::shared_ptr<BoundaryDescriptor<dim> const>        boundary_descriptor_in,
  std::shared_ptr<FieldFunctions<dim> const>            field_functions_in,
  Parameters const &                                    parameters_in,
  std::string const &                                   field_in,
  MPI_Comm const &                                      mpi_comm_in)
  : dealii::EnableObserverPointer(),
    grid(grid_in),
    mapping(mapping_in),
    multigrid_mappings(multigrid_mappings_in),
    boundary_descriptor(boundary_descriptor_in),
    field_functions(field_functions_in),
    param(parameters_in),
    field(field_in),
    dof_index_first_point(0),
    evaluation_time(0.0),
    dof_handler_u(*grid_in->triangulation),
    dof_handler_p(*grid_in->triangulation),
    dof_handler_u_scalar(*grid_in->triangulation),
    pressure_level_is_undefined(false),
    mpi_comm(mpi_comm_in),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0),
    velocity_ptr(nullptr),
    pressure_ptr(nullptr)
{
  pcout << std::endl
        << "Construct incompressible Navier-Stokes operator ..." << std::endl
        << std::flush;
  initialize_dof_handler_and_constraints();

  initialize_boundary_descriptor_laplace();

  initialization_pure_dirichlet_bc();

  pcout << std::endl << "... done!" << std::endl << std::flush;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_dof_handler_and_constraints()
{
  dirichlet_normal_dofs_u.clear();
  dirichlet_normal_values_u.clear();
  dirichlet_normal_values_time = std::numeric_limits<double>::quiet_NaN();
  constraint_u.clear();
  constraint_p.clear();
  constraint_u_scalar.clear();

  fe_p = create_finite_element<dim>(param.grid.element_type,
                                    true /* is_dg */,
                                    1 /* n_components */,
                                    param.get_degree_p(param.degree_u));

  fe_u_scalar = create_finite_element<dim>(param.grid.element_type,
                                           true /* is_dg */,
                                           1 /* n_components */,
                                           param.degree_u);

  fe_u = setup_fe_u(param.spatial_discretization, param.grid.element_type, param.degree_u);

  if((param.restart_data.consider_mapping_write and param.restart_data.write_restart) or
     (param.restart_data.consider_mapping_read_source and param.restarted_simulation))
  {
    fe_mapping          = create_finite_element<dim>(param.grid.element_type,
                                            true /* is_dg */,
                                            dim /* n_components */,
                                            param.mapping_degree);
    dof_handler_mapping = std::make_shared<dealii::DoFHandler<dim>>(*grid->triangulation);
    distribute_dofs(*dof_handler_mapping, *fe_mapping);
  }

  // enumerate degrees of freedom
  distribute_dofs(dof_handler_u, *fe_u);
  distribute_dofs(dof_handler_p, *fe_p);
  distribute_dofs(dof_handler_u_scalar, *fe_u_scalar);

  // Strong imposition of boundary conditions in the case of HDIV
  if(param.spatial_discretization == SpatialDiscretization::HDIV)
  {
    add_hanging_node_and_periodicity_constraints(constraint_u, *grid, dof_handler_u);

    // Symmetry boundaries
    // Constraints the normal components of the velocity, where "0" as second argument indicates the
    // first component in the dof_handler.
    if(not(boundary_descriptor->velocity->symmetry_bc.empty()))
    {
      if(param.grid.element_type == ElementType::Hypercube and
         not grid->triangulation->has_hanging_nodes())
      {
        for(auto bc : boundary_descriptor->velocity->symmetry_bc)
          dealii::VectorTools::project_boundary_values_div_conforming(
            dof_handler_u, 0, *(bc.second), bc.first, constraint_u, *get_mapping());
      }
      else
      {
        // All DoFs on a boundary face describe the normal component, which is
        // set to zero. Ghost cells are included since face integrals read
        // their DoFs.
        std::vector<dealii::types::global_dof_index> face_dof_indices(
          dof_handler_u.get_fe().n_dofs_per_face());
        for(auto const & cell : dof_handler_u.active_cell_iterators())
          if(not(cell->is_artificial()) and cell->at_boundary())
            for(unsigned int const face : cell->face_indices())
              if(cell->face(face)->at_boundary() and
                 boundary_descriptor->velocity->symmetry_bc.count(cell->face(face)->boundary_id()))
              {
                cell->face(face)->get_dof_indices(face_dof_indices);
                for(auto const dof : face_dof_indices)
                  if(not constraint_u.is_constrained(dof))
                    constraint_u.add_line(dof);
              }
      }
    }

    // Dirichlet boundaries
    // The normal component is imposed strongly. The corresponding DoFs are not
    // added to constraint_u, so that all operators read the actual boundary
    // values. Instead, the solvers replace their rows by identity rows, see
    // set_velocity_dirichlet_normal_values() and
    // has_velocity_dirichlet_normal_rows(). The tangential component is
    // imposed weakly via the boundary face integrals of the operators, as for
    // L2.
    if(not(boundary_descriptor->velocity->dirichlet_bc.empty()))
    {
      // Collect the DoFs on Dirichlet boundary faces, which are the normal
      // DoFs for Raviart-Thomas elements. These DoFs belong to the adjacent
      // cell only, hence they are locally owned.
      std::vector<dealii::types::global_dof_index> face_dof_indices(
        dof_handler_u.get_fe().n_dofs_per_face());
      for(auto const & cell : dof_handler_u.active_cell_iterators())
        if(cell->is_locally_owned() and cell->at_boundary())
          for(unsigned int const face : cell->face_indices())
            if(cell->face(face)->at_boundary() and
               boundary_descriptor->velocity->dirichlet_bc.count(cell->face(face)->boundary_id()))
            {
              cell->face(face)->get_dof_indices(face_dof_indices);
              for(auto const dof : face_dof_indices)
                if(dof_handler_u.locally_owned_dofs().is_element(dof))
                  dirichlet_normal_dofs_u.push_back(dof);
            }

      std::sort(dirichlet_normal_dofs_u.begin(), dirichlet_normal_dofs_u.end());
      dirichlet_normal_dofs_u.erase(std::unique(dirichlet_normal_dofs_u.begin(),
                                                dirichlet_normal_dofs_u.end()),
                                    dirichlet_normal_dofs_u.end());
    }

    // DirichletCached boundaries (e.g. FSI interface)
    AssertThrow(boundary_descriptor->velocity->dirichlet_cached_bc.empty(),
                dealii::ExcMessage("DirichletCached BCs are not implemented for HDIV."));

    // The operators and time integrators treat constraint_u as homogeneous,
    // i.e., they assume a zero normal velocity on symmetry boundaries. A
    // nonzero function in symmetry_bc would result in inhomogeneous
    // constraints, which are not taken into account.
    AssertThrow(not dealii::Utilities::MPI::logical_or(constraint_u.has_inhomogeneities(),
                                                       mpi_comm),
                dealii::ExcMessage("Inhomogeneous velocity constraints, i.e., a nonzero "
                                   "normal velocity on symmetry boundaries, are not "
                                   "implemented for HDIV. Use a ZeroFunction in "
                                   "symmetry_bc."));
  }

  constraint_u.close();
  constraint_p.close();
  constraint_u_scalar.close();

  // Output to pcout
  pcout << "Velocity:" << std::endl;
  if(param.spatial_discretization == SpatialDiscretization::L2)
  {
    print_parameter(pcout, "degree of 1D polynomials", param.degree_u);
  }
  else if(param.spatial_discretization == SpatialDiscretization::HDIV)
  {
    print_parameter(pcout, "degree of 1D polynomials (normal)", param.degree_u);
    print_parameter(pcout, "degree of 1D polynomials (tangential)", (param.degree_u - 1));
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("FE not implemented."));
  }
  print_parameter(pcout, "number of dofs per cell", fe_u->max_dofs_per_cell());
  print_parameter(pcout, "number of dofs (total)", dof_handler_u.n_dofs());

  pcout << "Pressure:" << std::endl;
  print_parameter(pcout, "degree of 1D polynomials", param.get_degree_p(param.degree_u));
  print_parameter(pcout, "number of dofs per cell", fe_p->max_dofs_per_cell());
  print_parameter(pcout, "number of dofs (total)", dof_handler_p.n_dofs());

  pcout << "Velocity and pressure:" << std::endl;
  print_parameter(pcout,
                  "number of dofs per cell",
                  fe_u->max_dofs_per_cell() + fe_p->max_dofs_per_cell());
  print_parameter(pcout, "number of dofs (total)", get_number_of_dofs());

  pcout << std::flush;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_boundary_descriptor_laplace()
{
  boundary_descriptor_laplace = std::make_shared<Poisson::BoundaryDescriptor<0, dim>>();

  // Dirichlet BCs for pressure
  boundary_descriptor_laplace->dirichlet_bc = boundary_descriptor->pressure->dirichlet_bc;

  // Neumann BCs for pressure: These boundary conditions are empty.
  // However, when using projection methods with the solution of a pressure Poisson
  // equation, the interface of the Laplace operator requires to set functions on
  // Neumann boundaries, which we simply fill by ZeroFunction. In case that a
  // projection method prescribes inhomogeneous Neumann boundary conditions for the
  // pressure (e.g. dual splitting projection scheme), this is done by separate
  // routines.
  for(typename std::set<dealii::types::boundary_id>::const_iterator it =
        boundary_descriptor->pressure->neumann_bc.begin();
      it != boundary_descriptor->pressure->neumann_bc.end();
      ++it)
  {
    std::shared_ptr<dealii::Function<dim>> zero_function;
    zero_function = std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
    boundary_descriptor_laplace->neumann_bc.insert(
      std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>(*it,
                                                                                    zero_function));
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialization_pure_dirichlet_bc()
{ // Erroneously, the boundary descriptor might contain too many boundary IDs which
  // do not even exist in the triangulation. Here, we make sure that each entry of
  // the boundary descriptor has indeed a counterpart in the triangulation.
  std::vector<dealii::types::boundary_id> boundary_ids = grid->triangulation->get_boundary_ids();
  for(auto it = boundary_descriptor->pressure->dirichlet_bc.begin();
      it != boundary_descriptor->pressure->dirichlet_bc.end();
      ++it)
  {
    bool const triangulation_has_boundary_id =
      std::find(boundary_ids.begin(), boundary_ids.end(), it->first) != boundary_ids.end();

    AssertThrow(triangulation_has_boundary_id,
                dealii::ExcMessage("The boundary descriptor for the pressure contains boundary IDs "
                                   "that are not part of the triangulation."));
  }

  pressure_level_is_undefined = boundary_descriptor->pressure->dirichlet_bc.empty();

  if(is_pressure_level_undefined())
  {
    if(param.adjust_pressure_level == AdjustPressureLevel::ApplyAnalyticalSolutionInPoint)
    {
      dof_index_first_point = 0;
      for(unsigned int d = 0; d < dim; ++d)
        first_point[d] = 0.0;

      if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
      {
        typename dealii::DoFHandler<dim>::active_cell_iterator first_cell;

        bool processor_has_active_cells = false;
        for(auto const & cell : dof_handler_p.active_cell_iterators())
        {
          if(cell->is_locally_owned())
          {
            first_cell = cell;

            processor_has_active_cells = true;
            break;
          }
        }

        AssertThrow(processor_has_active_cells == true,
                    dealii::ExcMessage("No active cells on Processor with ID=0"));

        dealii::FiniteElement<dim> const & fe = first_cell->get_fe();

        dealii::FEValues<dim> fe_values(*get_mapping(),
                                        fe,
                                        dealii::Quadrature<dim>(fe.get_unit_support_points()),
                                        dealii::update_quadrature_points);

        fe_values.reinit(typename dealii::Triangulation<dim>::cell_iterator(first_cell));

        first_point = fe_values.quadrature_point(0);
        std::vector<dealii::types::global_dof_index> dof_indices(fe.dofs_per_cell);
        first_cell->get_dof_indices(dof_indices);
        dof_index_first_point = dof_indices[0];
      }
      dof_index_first_point = dealii::Utilities::MPI::sum(dof_index_first_point, mpi_comm);
      for(unsigned int d = 0; d < dim; ++d)
      {
        first_point[d] = dealii::Utilities::MPI::sum(first_point[d], mpi_comm);
      }
    }
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::fill_matrix_free_data(
  MatrixFreeData<dim, Number> & matrix_free_data) const
{
  // append mapping flags
  matrix_free_data.append_mapping_flags(MassKernel<dim, Number>::get_mapping_flags());
  matrix_free_data.append_mapping_flags(
    Operators::DivergenceKernel<dim, Number>::get_mapping_flags());
  matrix_free_data.append_mapping_flags(
    Operators::GradientKernel<dim, Number>::get_mapping_flags());

  if(param.convective_problem())
    matrix_free_data.append_mapping_flags(
      Operators::ConvectiveKernel<dim, Number>::get_mapping_flags(true, true));

  if(param.viscous_problem())
  {
    matrix_free_data.append_mapping_flags(
      Operators::ViscousKernel<dim, Number>::get_mapping_flags(true, true));
    if(param.prescribed_viscosity)
    {
      MappingFlags flags_visc;
      flags_visc.cells       = dealii::update_quadrature_points;
      flags_visc.inner_faces = dealii::update_quadrature_points;
      matrix_free_data.append_mapping_flags(flags_visc);
    }
  }

  if(param.right_hand_side)
    matrix_free_data.append_mapping_flags(Operators::RHSKernel<dim, Number>::get_mapping_flags());

  if(param.use_divergence_penalty)
    matrix_free_data.append_mapping_flags(
      Operators::DivergencePenaltyKernel<dim, Number>::get_mapping_flags());

  if(param.use_continuity_penalty)
    matrix_free_data.append_mapping_flags(
      Operators::ContinuityPenaltyKernel<dim, Number>::get_mapping_flags());

  if(param.grad_div_penalty())
    matrix_free_data.append_mapping_flags(
      Operators::GradDivKernel<dim, Number>::get_mapping_flags());

  if(field_functions->immersed_obstacle != nullptr)
    matrix_free_data.append_mapping_flags(
      Operators::ImmersedObstacleKernel<dim, Number>::get_mapping_flags());

  // mapping flags required for CFL condition
  MappingFlags flags_cfl;
  flags_cfl.cells = dealii::update_quadrature_points;
  matrix_free_data.append_mapping_flags(flags_cfl);

  // dof handler
  matrix_free_data.insert_dof_handler(&dof_handler_u, field + dof_index_u);
  matrix_free_data.insert_dof_handler(&dof_handler_p, field + dof_index_p);
  matrix_free_data.insert_dof_handler(&dof_handler_u_scalar, field + dof_index_u_scalar);

  // constraint
  matrix_free_data.insert_constraint(&constraint_u, field + dof_index_u);
  matrix_free_data.insert_constraint(&constraint_p, field + dof_index_p);
  matrix_free_data.insert_constraint(&constraint_u_scalar, field + dof_index_u_scalar);

  // quadrature
  std::shared_ptr<dealii::hp::QCollection<dim>> quadrature_u =
    create_quadrature<dim>(param.grid.element_type, param.degree_u + 1);
  matrix_free_data.insert_quadrature(*quadrature_u, field + quad_index_u);
  std::shared_ptr<dealii::hp::QCollection<dim>> quadrature_p =
    create_quadrature<dim>(param.grid.element_type, param.get_degree_p(param.degree_u) + 1);
  matrix_free_data.insert_quadrature(*quadrature_p, field + quad_index_p);
  unsigned int const n_q_points_1d_overintegration = param.degree_u + (param.degree_u + 2) / 2;
  // dealii::MatrixFree supports dealii::QGaussSimplex up to 4 points and
  // dealii::QWitherdenVincentSimplex up to 5 points, see
  // dealii::internal::MatrixFreeFunctions::get_unique_face_quadratures()
  AssertThrow(param.grid.element_type == ElementType::Hypercube or
                n_q_points_1d_overintegration <= 5,
              dealii::ExcMessage(
                "The over-integration quadrature for non-hypercube elements requires " +
                std::to_string(n_q_points_1d_overintegration) +
                " points, but dealii::MatrixFree supports face "
                "quadratures of simplices with at most 5 points. Use a velocity degree of at "
                "most 3."));
  std::shared_ptr<dealii::hp::QCollection<dim>> quadrature_u_overintegration;
  if(param.grid.element_type == ElementType::Simplex and n_q_points_1d_overintegration == 5)
    quadrature_u_overintegration = std::make_shared<dealii::hp::QCollection<dim>>(
      dealii::QWitherdenVincentSimplex<dim>(n_q_points_1d_overintegration));
  else
    quadrature_u_overintegration =
      create_quadrature<dim>(param.grid.element_type, n_q_points_1d_overintegration);
  matrix_free_data.insert_quadrature(*quadrature_u_overintegration,
                                     field + quad_index_u_overintegration);

  // TODO create these quadrature rules only when needed
  if(param.grid.element_type == ElementType::Hypercube)
  {
    matrix_free_data.insert_quadrature(dealii::QGaussLobatto<1>(param.degree_u + 1),
                                       field + quad_index_u_nodal_points);
    matrix_free_data.insert_quadrature(dealii::QGaussLobatto<1>(param.get_degree_p(param.degree_u) +
                                                                1),
                                       field + quad_index_p_nodal_points);
  }
  else if(param.grid.element_type == ElementType::Simplex)
  {
    matrix_free_data.insert_quadrature(dealii::Quadrature<dim>(
                                         dof_handler_u_scalar.get_fe().get_unit_support_points()),
                                       field + quad_index_u_nodal_points);
    matrix_free_data.insert_quadrature(dealii::Quadrature<dim>(
                                         dof_handler_p.get_fe().get_unit_support_points()),
                                       field + quad_index_p_nodal_points);
  }
  else
  {
    matrix_free_data.insert_quadrature(*create_quadrature_at_support_points<dim>(
                                         param.grid.element_type, param.degree_u, true /* is_dg */),
                                       field + quad_index_u_nodal_points);
    matrix_free_data.insert_quadrature(
      *create_quadrature_at_support_points<dim>(param.grid.element_type,
                                                param.get_degree_p(param.degree_u),
                                                true /* is_dg */),
      field + quad_index_p_nodal_points);
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::refresh_container_interface_data()
{
  initialize_dirichlet_cached_bc();
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_dirichlet_cached_bc()
{
  // initialize data container for DirichletCached boundary conditions
  if(not(boundary_descriptor->velocity->dirichlet_cached_bc.empty()))
  {
    std::vector<unsigned int> quad_indices;
    quad_indices.emplace_back(get_quad_index_velocity_standard());
    quad_indices.emplace_back(get_quad_index_velocity_overintegration());
    quad_indices.emplace_back(get_quad_index_velocity_nodal_points());

    if(interface_data_dirichlet_cached == nullptr)
      interface_data_dirichlet_cached = std::make_shared<ContainerInterfaceData<1, dim, double>>();
    interface_data_dirichlet_cached->setup(*matrix_free,
                                           get_dof_index_velocity(),
                                           quad_indices,
                                           boundary_descriptor->velocity->dirichlet_cached_bc);

    boundary_descriptor->velocity->set_dirichlet_cached_data(interface_data_dirichlet_cached);
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_operators(std::string const & dof_index_temperature)
{
  // mass operator
  MassOperatorData<dim, Number> mass_operator_data;
  mass_operator_data.dof_index  = get_dof_index_velocity();
  mass_operator_data.quad_index = get_quad_index_velocity_standard();
  mass_operator.initialize(*matrix_free, constraint_u, mass_operator_data);

  // The nonlinear residual contains the mass operator with the standard quadrature rule.
  if(param.treatment_of_convective_term == TreatmentOfConvectiveTerm::LinearlyImplicit)
    mass_operator_data.quad_index = get_quad_index_velocity_linearized();
  mass_operator_momentum.initialize(*matrix_free, constraint_u, mass_operator_data);

  // inverse mass operator velocity
  InverseMassOperatorData<Number> inverse_mass_operator_data_velocity;
  inverse_mass_operator_data_velocity.dof_index  = get_dof_index_velocity();
  inverse_mass_operator_data_velocity.quad_index = get_quad_index_velocity_standard();
  inverse_mass_operator_data_velocity.parameters = param.inverse_mass_operator;
  // avoid invalid settings for HDIV, preserving settings if admissible
  if(param.spatial_discretization == SpatialDiscretization::HDIV)
    inverse_mass_operator_data_velocity.parameters.implementation_type =
      InverseMassType::GlobalKrylovSolver;
  inverse_mass_operator_data_velocity.parameters.device = param.device;
  inverse_mass_velocity.initialize(*matrix_free,
                                   inverse_mass_operator_data_velocity,
                                   param.spatial_discretization == SpatialDiscretization::L2 ?
                                     nullptr :
                                     &constraint_u);

  // inverse mass operator velocity scalar
  InverseMassOperatorData<Number> inverse_mass_operator_data_velocity_scalar;
  inverse_mass_operator_data_velocity_scalar.dof_index  = get_dof_index_velocity_scalar();
  inverse_mass_operator_data_velocity_scalar.quad_index = get_quad_index_velocity_standard();
  inverse_mass_operator_data_velocity_scalar.parameters = param.inverse_mass_operator;
  // always use optimal inverse mass type for velocity scalar
  const bool cartesian_or_affine_mapping =
    std::all_of(matrix_free->get_mapping_info().cell_type.begin(),
                matrix_free->get_mapping_info().cell_type.end(),
                [](auto g) {
                  return g <= dealii::internal::MatrixFreeFunctions::GeometryType::affine;
                });
  // the mapping does not remain affine in case of a moving mesh; the cell-wise
  // inverse follows the choice for the velocity
  InverseMassType const cellwise_type =
    param.inverse_mass_operator.implementation_type == InverseMassType::ElementwiseKrylovSolver ?
      InverseMassType::ElementwiseKrylovSolver :
      InverseMassType::BlockMatrices;
  inverse_mass_operator_data_velocity_scalar.parameters.implementation_type =
    inverse_mass_operator_data_velocity_scalar.get_optimal_inverse_mass_type(
      matrix_free->get_dof_handler(get_dof_index_velocity_scalar()).get_fe_collection(),
      cartesian_or_affine_mapping and not(param.ale_formulation),
      cellwise_type);
  inverse_mass_velocity_scalar.initialize(*matrix_free, inverse_mass_operator_data_velocity_scalar);

  // body force operator
  RHSOperatorData<dim> rhs_data;
  rhs_data.dof_index = get_dof_index_velocity();
  if(param.boussinesq_term)
    rhs_data.dof_index_scalar = matrix_free_data->get_dof_index(dof_index_temperature);
  rhs_data.quad_index                                = get_quad_index_velocity_standard();
  rhs_data.kernel_data.f                             = field_functions->right_hand_side;
  rhs_data.kernel_data.boussinesq_term               = param.boussinesq_term;
  rhs_data.kernel_data.boussinesq_dynamic_part_only  = param.boussinesq_dynamic_part_only;
  rhs_data.kernel_data.thermal_expansion_coefficient = param.thermal_expansion_coefficient;
  rhs_data.kernel_data.reference_temperature         = param.reference_temperature;
  rhs_data.kernel_data.gravitational_force           = field_functions->gravitational_force;

  rhs_operator.initialize(*matrix_free, rhs_data);

  // gradient operator
  GradientOperatorData<dim> gradient_operator_data;
  gradient_operator_data.dof_index_velocity   = get_dof_index_velocity();
  gradient_operator_data.dof_index_pressure   = get_dof_index_pressure();
  gradient_operator_data.quad_index           = get_quad_index_velocity_standard();
  gradient_operator_data.integration_by_parts = param.gradp_integrated_by_parts;
  gradient_operator_data.formulation          = param.gradp_formulation;
  gradient_operator_data.use_boundary_data    = param.gradp_use_boundary_data;
  gradient_operator_data.bc                   = boundary_descriptor->pressure;
  gradient_operator.initialize(*matrix_free, gradient_operator_data);

  // divergence operator
  DivergenceOperatorData<dim> divergence_operator_data;
  divergence_operator_data.dof_index_velocity   = get_dof_index_velocity();
  divergence_operator_data.dof_index_pressure   = get_dof_index_pressure();
  divergence_operator_data.quad_index           = get_quad_index_velocity_standard();
  divergence_operator_data.integration_by_parts = param.divu_integrated_by_parts;
  divergence_operator_data.formulation          = param.divu_formulation;
  divergence_operator_data.use_boundary_data    = param.divu_use_boundary_data;
  divergence_operator_data.bc                   = boundary_descriptor->velocity;
  divergence_operator.initialize(*matrix_free, divergence_operator_data);

  // convective operator
  convective_kernel_data.formulation        = param.formulation_convective_term;
  convective_kernel_data.temporal_treatment = param.treatment_of_convective_term;
  convective_kernel_data.upwind_factor      = param.upwind_factor;
  convective_kernel_data.use_outflow_bc     = param.use_outflow_bc_convective_term;
  convective_kernel_data.type_dirichlet_bc  = param.type_dirichlet_bc_convective;
  convective_kernel_data.ale                = param.ale_formulation;

  convective_kernel_data.exact_linearization_upwind = param.exact_linearization_upwind;

  // fixed-point iteration of the steady solver and pseudo-time stepping
  convective_kernel_data.consistent_with_nonlinear_operator =
    param.solver_type == SolverType::Steady or param.problem_type == ProblemType::Steady;

  convective_kernel = std::make_shared<Operators::ConvectiveKernel<dim, Number>>();
  convective_kernel->reinit(*matrix_free,
                            convective_kernel_data,
                            get_dof_index_velocity(),
                            get_quad_index_velocity_linearized(),
                            false /* is_mg =  use_velocity_own_storage */);

  ConvectiveOperatorData<dim> convective_operator_data;
  convective_operator_data.kernel_data               = convective_kernel_data;
  convective_operator_data.dof_index                 = get_dof_index_velocity();
  convective_operator_data.quad_index                = this->get_quad_index_velocity_linearized();
  convective_operator_data.use_cell_based_face_loops = param.use_cell_based_face_loops;
  convective_operator_data.quad_index_nonlinear      = get_quad_index_velocity_overintegration();
  convective_operator_data.bc                        = boundary_descriptor->velocity;
  convective_operator.initialize(*matrix_free,
                                 constraint_u,
                                 convective_operator_data,
                                 convective_kernel);

  // viscous operator
  viscous_kernel_data.IP_factor                    = param.IP_factor_viscous;
  viscous_kernel_data.viscosity                    = param.viscosity;
  viscous_kernel_data.formulation_viscous_term     = param.formulation_viscous_term;
  viscous_kernel_data.penalty_term_div_formulation = param.penalty_term_div_formulation;
  viscous_kernel_data.IP_formulation               = param.IP_formulation_viscous;
  viscous_kernel_data.viscosity_is_variable        = param.viscosity_is_variable();
  viscous_kernel_data.variable_normal_vector       = param.neumann_with_variable_normal_vector;

  bool const use_velocity_own_storage_viscous_kernel =
    param.viscous_problem() and param.viscosity_is_variable() and
    (not param.non_explicit_convective_problem() or param.device == Device::GPU);

  viscous_kernel = std::make_shared<Operators::ViscousKernel<dim, Number>>();
  viscous_kernel->reinit(*matrix_free,
                         viscous_kernel_data,
                         get_dof_index_velocity(),
                         get_quad_index_velocity_standard(),
                         use_velocity_own_storage_viscous_kernel);

  // initialize and check turbulence model data
  if(param.turbulence_model_data.is_active)
  {
    turbulence_model.initialize(*matrix_free,
                                *get_mapping(),
                                viscous_kernel,
                                param.turbulence_model_data,
                                get_dof_index_velocity());
  }

  // initialize and check generalized Newtonian model data
  if(param.generalized_newtonian_model_data.is_active)
  {
    generalized_newtonian_model.initialize(*matrix_free,
                                           viscous_kernel,
                                           param.generalized_newtonian_model_data,
                                           get_dof_index_velocity());
  }

  // The viscous operator uses the same quadrature as the momentum operator,
  // such that the linearized operators are consistent with the residual and
  // the right-hand side evaluated with the viscous operator on non-affine
  // cells. Variable viscosity requires the standard rule, see
  // Parameters::check().
  ViscousOperatorData<dim> viscous_operator_data;
  viscous_operator_data.kernel_data               = viscous_kernel_data;
  viscous_operator_data.bc                        = boundary_descriptor->velocity;
  viscous_operator_data.dof_index                 = get_dof_index_velocity();
  viscous_operator_data.quad_index                = get_quad_index_velocity_linearized();
  viscous_operator_data.use_cell_based_face_loops = param.use_cell_based_face_loops;
  viscous_operator.initialize(*matrix_free, constraint_u, viscous_operator_data, viscous_kernel);

  // Momentum operator
  MomentumOperatorData<dim> data;

  data.unsteady_problem   = unsteady_problem_has_to_be_solved();
  data.convective_problem = param.non_explicit_convective_problem();
  data.viscous_problem    = param.viscous_problem();

  data.convective_kernel_data = convective_kernel_data;
  data.viscous_kernel_data    = viscous_kernel_data;

  data.grad_div_problem                    = param.grad_div_penalty();
  data.grad_div_kernel_data.gamma          = param.grad_div_coefficient;
  data.grad_div_kernel_data.penalty_factor = param.grad_div_penalty_factor;
  data.grad_div_kernel_data.viscosity_weighting =
    param.grad_div_weighting == GradDivWeighting::Viscosity;

  data.turbulence_model_data            = param.turbulence_model_data;
  data.generalized_newtonian_model_data = param.generalized_newtonian_model_data;
  if(param.prescribed_viscosity)
  {
    AssertThrow(field_functions->viscosity != nullptr or
                  not field_functions->material_viscosities.empty(),
                dealii::ExcMessage(
                  "Parameters::prescribed_viscosity is true, but neither "
                  "FieldFunctions::viscosity nor FieldFunctions::material_viscosities is set."));
    data.prescribed_viscosity_function = field_functions->viscosity;
    data.material_viscosities          = field_functions->material_viscosities;
  }

  data.immersed_obstacle = field_functions->immersed_obstacle;

  data.bc = boundary_descriptor->velocity;

  data.dof_index  = get_dof_index_velocity();
  data.quad_index = get_quad_index_velocity_linearized();

  data.use_cell_based_face_loops = param.use_cell_based_face_loops;
  data.implement_block_diagonal_preconditioner_matrix_free =
    param.implement_block_diagonal_preconditioner_matrix_free;
  if(data.convective_problem)
    data.solver_block_diagonal = Elementwise::Solver::GMRES;
  else
    data.solver_block_diagonal = Elementwise::Solver::CG;
  data.preconditioner_block_diagonal = Elementwise::Preconditioner::InverseMassMatrix;
  data.solver_data_block_diagonal    = param.solver_data_block_diagonal;

  if(param.penalty_terms_in_momentum_equation() and not param.is_coupled_solver())
  {
    data.divergence_penalty_problem           = param.use_divergence_penalty;
    data.continuity_penalty_problem           = param.use_continuity_penalty;
    data.continuity_penalty_use_boundary_data = param.continuity_penalty_use_boundary_data;
    data.divergence_penalty_kernel_data       = get_divergence_penalty_kernel_data();
    data.continuity_penalty_kernel_data       = get_continuity_penalty_kernel_data();
  }

  momentum_operator.initialize(*matrix_free, constraint_u, data, viscous_kernel, convective_kernel);

  if(field_functions->immersed_obstacle != nullptr and unsteady_problem_has_to_be_solved())
  {
    immersed_obstacle_coefficient =
      std::make_shared<ImmersedObstacleCoefficient<dim>>(field_functions->immersed_obstacle,
                                                         get_dof_handler_u().get_fe_collection());

    typename ImmersedObstacleInverseMass<dim, Number>::Data inverse_mass_data;
    inverse_mass_data.dof_index  = get_dof_index_velocity();
    inverse_mass_data.quad_index = get_quad_index_velocity_standard();
    inverse_mass_data.space_is_l2_conforming =
      param.spatial_discretization == SpatialDiscretization::L2;
    inverse_mass_data.solver_data = param.inverse_mass_operator.solver_data;
    if(has_velocity_dirichlet_normal_rows())
      inverse_mass_data.identity_rows = &dirichlet_normal_dofs_u;
    inverse_mass_immersed_obstacle = std::make_shared<ImmersedObstacleInverseMass<dim, Number>>(
      *matrix_free,
      mass_operator,
      inverse_mass_velocity,
      momentum_operator.get_immersed_obstacle_kernel(),
      inverse_mass_data);
  }

  reduced_order_port_operators.initialize(*matrix_free,
                                          constraint_u,
                                          constraint_p,
                                          get_dof_index_velocity(),
                                          get_dof_index_pressure(),
                                          get_quad_index_velocity_standard(),
                                          gradient_operator.get_operator_data(),
                                          inverse_mass_velocity,
                                          boundary_descriptor->get_reduced_order_network(),
                                          mpi_comm);
  reduced_order_port_operators.set_extrapolate_flow_rate_change(
    param.temporal_discretization == TemporalDiscretization::BDFDualSplitting and
    param.extrapolate_flow_rate_change_of_viscous_step);
  momentum_operator.set_reduced_order_port_operators(&reduced_order_port_operators);

  // The momentum operator contains the homogeneous part of the grad-div term.
  // This operator provides the inhomogeneous boundary terms for the right-hand
  // side and the residual.
  if(param.grad_div_penalty())
  {
    GradDivOperatorData<dim> grad_div_operator_data;
    grad_div_operator_data.kernel_data               = data.grad_div_kernel_data;
    grad_div_operator_data.bc                        = boundary_descriptor->velocity;
    grad_div_operator_data.dof_index                 = get_dof_index_velocity();
    grad_div_operator_data.quad_index                = get_quad_index_velocity_linearized();
    grad_div_operator_data.use_cell_based_face_loops = param.use_cell_based_face_loops;
    grad_div_operator.initialize(*matrix_free, constraint_u, grad_div_operator_data);
  }

  if(param.use_divergence_penalty)
  {
    // Kernel
    div_penalty_kernel = std::make_shared<Operators::DivergencePenaltyKernel<dim, Number>>();
    div_penalty_kernel->reinit(*matrix_free,
                               get_dof_index_velocity(),
                               get_quad_index_velocity_standard(),
                               get_divergence_penalty_kernel_data());

    // Operator
    DivergencePenaltyData operator_data;
    operator_data.dof_index  = get_dof_index_velocity();
    operator_data.quad_index = get_quad_index_velocity_standard();

    div_penalty_operator.initialize(*matrix_free, operator_data, div_penalty_kernel);
  }

  if(param.use_continuity_penalty)
  {
    // Kernel
    conti_penalty_kernel = std::make_shared<Operators::ContinuityPenaltyKernel<dim, Number>>();
    conti_penalty_kernel->reinit(*matrix_free,
                                 get_dof_index_velocity(),
                                 get_quad_index_velocity_standard(),
                                 get_continuity_penalty_kernel_data());

    // Operator
    ContinuityPenaltyData<dim> operator_data;
    operator_data.dof_index         = get_dof_index_velocity();
    operator_data.quad_index        = get_quad_index_velocity_standard();
    operator_data.use_boundary_data = param.continuity_penalty_use_boundary_data;
    operator_data.bc                = this->boundary_descriptor->velocity;

    conti_penalty_operator.initialize(*matrix_free, operator_data, conti_penalty_kernel);
  }

  if(param.penalty_terms_in_separate_step())
  {
    if(param.temporal_discretization == TemporalDiscretization::BDFDualSplitting or
       param.temporal_discretization == TemporalDiscretization::BDFConsistentSplitting or
       param.temporal_discretization == TemporalDiscretization::BDFPressureCorrection or
       (param.temporal_discretization == TemporalDiscretization::BDFCoupledSolution and
        param.apply_penalty_terms_in_postprocessing_step == true))
    {
      // setup projection operator
      ProjectionOperatorData<dim> data;
      data.use_divergence_penalty    = param.use_divergence_penalty;
      data.use_continuity_penalty    = param.use_continuity_penalty;
      data.use_boundary_data         = param.continuity_penalty_use_boundary_data;
      data.bc                        = this->boundary_descriptor->velocity;
      data.dof_index                 = get_dof_index_velocity();
      data.quad_index                = get_quad_index_velocity_standard();
      data.use_cell_based_face_loops = param.use_cell_based_face_loops;
      data.implement_block_diagonal_preconditioner_matrix_free =
        param.implement_block_diagonal_preconditioner_matrix_free;
      data.solver_block_diagonal         = Elementwise::Solver::CG;
      data.preconditioner_block_diagonal = param.preconditioner_block_diagonal_projection;
      data.solver_data_block_diagonal    = param.solver_data_block_diagonal_projection;

      projection_operator = std::make_shared<ProjOperator>();

      projection_operator->initialize(
        *matrix_free, constraint_u, data, div_penalty_kernel, conti_penalty_kernel);
    }
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_calculators_for_derived_quantities()
{
  vorticity_calculator.initialize(*matrix_free,
                                  get_dof_index_velocity(),
                                  get_quad_index_velocity_standard());
  divergence_calculator.initialize(*matrix_free,
                                   get_dof_index_velocity(),
                                   get_dof_index_velocity_scalar(),
                                   get_quad_index_velocity_standard());
  shear_rate_calculator.initialize(*matrix_free,
                                   get_dof_index_velocity(),
                                   get_dof_index_velocity_scalar(),
                                   get_quad_index_velocity_standard());
  viscosity_calculator.initialize(*matrix_free,
                                  get_dof_index_velocity_scalar(),
                                  get_quad_index_velocity_standard(),
                                  *viscous_kernel);
  magnitude_calculator.initialize(*matrix_free,
                                  get_dof_index_velocity(),
                                  get_dof_index_velocity_scalar(),
                                  get_quad_index_velocity_standard());
  q_criterion_calculator.initialize(*matrix_free,
                                    get_dof_index_velocity(),
                                    get_dof_index_velocity_scalar(),
                                    get_quad_index_velocity_standard(),
                                    false /*compressible_flow*/);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::setup()
{
  do_setup();
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::do_setup()
{
  // initialize MatrixFree and MatrixFreeData
  std::shared_ptr<dealii::MatrixFree<dim, Number>> mf =
    std::make_shared<dealii::MatrixFree<dim, Number>>();
  std::shared_ptr<MatrixFreeData<dim, Number>> mf_data =
    std::make_shared<MatrixFreeData<dim, Number>>();

  fill_matrix_free_data(*mf_data);

  if(param.use_cell_based_face_loops)
    Categorization::do_cell_based_loops(*grid->triangulation, mf_data->data);
  mf->reinit(*get_mapping(),
             mf_data->get_dof_handler_vector(),
             mf_data->get_constraint_vector(),
             mf_data->get_quadrature_vector(),
             mf_data->data);

  if(param.ale_formulation)
    matrix_free_own_storage = mf;

  // Subsequently, call the other setup function with MatrixFree/MatrixFreeData objects as
  // arguments.
  this->setup(mf, mf_data);
  owns_matrix_free = true;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::setup(
  std::shared_ptr<dealii::MatrixFree<dim, Number> const> matrix_free_in,
  std::shared_ptr<MatrixFreeData<dim, Number> const>     matrix_free_data_in,
  std::string const &                                    dof_index_temperature)
{
  owns_matrix_free = false;

  pcout << std::endl
        << "Setup incompressible Navier-Stokes operator ..." << std::endl
        << std::flush;

  // MatrixFree
  matrix_free      = matrix_free_in;
  matrix_free_data = matrix_free_data_in;

  // Next, initialize data structures depending on MatrixFree:

  initialize_dirichlet_cached_bc();

  initialize_operators(dof_index_temperature);

  initialize_calculators_for_derived_quantities();

  // Finally, do set up of derived classes
  setup_derived();

  initialize_velocity_operators_single();

  setup_preconditioners_and_solvers();

  pcout << std::endl << "... done!" << std::endl << std::flush;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::setup_after_coarsening_and_refinement()
{
  AssertThrow(owns_matrix_free,
              dealii::ExcMessage(
                "SpatialOperatorBase::setup_after_coarsening_and_refinement() requires the "
                "operator to own its MatrixFree object."));

  auto const old_matrix_free     = this->matrix_free;
  auto const old_matrix_free_own = this->matrix_free_own_storage;

  jfnk_probe_mode_active = false;
  projection_solver.reset();
  preconditioner_projection_rows.reset();
  projection_operator_rows.reset();
  preconditioner_projection.reset();
  projection_operator_device.reset();
  velocity_operators_single.reset();
  elementwise_preconditioner_projection.reset();
  elementwise_projection_operator.reset();
  projection_operator.reset();
  mass_solver_rows.reset();
  preconditioner_mass_rows.reset();
  preconditioner_mass.reset();
  mass_operator_rows.reset();
  mass_operator_device_rows.reset();

  reset_for_amr();

  initialize_dof_handler_and_constraints();
  initialization_pure_dirichlet_bc();

  print_parameter(pcout,
                  "number of dofs (total) after adaptive mesh refinement",
                  get_number_of_dofs());

  do_setup();
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::prepare_coarsening_and_refinement(
  std::vector<VectorType *> & vectors_u,
  std::vector<VectorType *> & vectors_p) const
{
  solution_transfer_u.reset();
  solution_transfer_p.reset();

  if(not vectors_u.empty())
  {
    dealii::AffineConstraints<Number> const * constraints_ptr =
      param.spatial_discretization == SpatialDiscretization::HDIV ? &constraint_u : nullptr;
    solution_transfer_u = std::make_shared<SolutionTransfer<dim, VectorType>>(dof_handler_u);
    solution_transfer_u->prepare_coarsening_and_refinement(vectors_u, constraints_ptr);
  }

  if(not vectors_p.empty())
  {
    solution_transfer_p = std::make_shared<SolutionTransfer<dim, VectorType>>(dof_handler_p);
    solution_transfer_p->prepare_coarsening_and_refinement(vectors_p);
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::interpolate_after_coarsening_and_refinement(
  std::vector<VectorType *> & vectors_u,
  std::vector<VectorType *> & vectors_p) const
{
  for(VectorType * vec : vectors_u)
    initialize_vector_velocity(*vec);

  for(VectorType * vec : vectors_p)
    initialize_vector_pressure(*vec);

  if(solution_transfer_u != nullptr)
  {
    dealii::AffineConstraints<Number> const * constraints_ptr =
      param.spatial_discretization == SpatialDiscretization::HDIV ? &constraint_u : nullptr;
    solution_transfer_u->interpolate_after_coarsening_and_refinement(vectors_u, constraints_ptr);
    solution_transfer_u.reset();
  }

  if(solution_transfer_p != nullptr)
  {
    solution_transfer_p->interpolate_after_coarsening_and_refinement(vectors_p);
    solution_transfer_p.reset();
  }
}

template<int dim, typename Number>
dealii::types::global_dof_index
SpatialOperatorBase<dim, Number>::get_number_of_dofs() const
{
  return dof_handler_u.n_dofs() + dof_handler_p.n_dofs();
}

template<int dim, typename Number>
dealii::MatrixFree<dim, Number> const &
SpatialOperatorBase<dim, Number>::get_matrix_free() const
{
  return *matrix_free;
}

template<int dim, typename Number>
std::string
SpatialOperatorBase<dim, Number>::get_dof_name_velocity() const
{
  return field + dof_index_u;
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::get_dof_index_velocity() const
{
  return matrix_free_data->get_dof_index(get_dof_name_velocity());
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::get_dof_index_pressure() const
{
  return matrix_free_data->get_dof_index(field + dof_index_p);
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::get_dof_index_velocity_scalar() const
{
  return matrix_free_data->get_dof_index(field + dof_index_u_scalar);
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::get_quad_index_velocity_standard() const
{
  return matrix_free_data->get_quad_index(field + quad_index_u);
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::get_quad_index_pressure() const
{
  return matrix_free_data->get_quad_index(field + quad_index_p);
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::get_quad_index_velocity_overintegration() const
{
  return matrix_free_data->get_quad_index(field + quad_index_u_overintegration);
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::get_quad_index_velocity_nodal_points() const
{
  return matrix_free_data->get_quad_index(field + quad_index_u_nodal_points);
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::get_quad_index_pressure_nodal_points() const
{
  return matrix_free_data->get_quad_index(field + quad_index_p_nodal_points);
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::get_quad_index_velocity_linearized() const
{
  if(param.quad_rule_linearization == QuadratureRuleLinearization::Standard)
  {
    return get_quad_index_velocity_standard();
  }
  else if(param.quad_rule_linearization == QuadratureRuleLinearization::Overintegration32k)
  {
    if(param.non_explicit_convective_problem())
      return get_quad_index_velocity_overintegration();
    else
      return get_quad_index_velocity_standard();
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented"));
    return get_quad_index_velocity_overintegration();
  }
}

template<int dim, typename Number>
std::shared_ptr<dealii::Mapping<dim> const>
SpatialOperatorBase<dim, Number>::get_mapping() const
{
  return mapping;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::set_jfnk_probe_mode(bool const            active,
                                                      double const          probe_rel_tol,
                                                      double const          probe_abs_tol,
                                                      RelTolReference const probe_rel_tol_ref,
                                                      bool const            allow_relaxation) const
{
  // Keep tight projection CG accuracy when implicit reduced-order ports are active
  // so port fluxes Q = B_u^T P_proj^{-1} r inside JFNK probes never amplify coarse
  // CG noise by large port impedances R_eff.
  bool const relax_proj =
    allow_relaxation and not this->reduced_order_port_operators.has_implicit_coupling();

  auto const configure_probe_solver =
    [&](std::shared_ptr<Krylov::SolverBase<VectorType>> const & solver,
        SolverData &                                            saved_data,
        bool const                                              allow_solver_relaxation) {
      if(solver.get() == nullptr)
        return;

      if(active)
      {
        if(not jfnk_probe_mode_active)
          saved_data = solver->get_solver_data();
        SolverData probe = saved_data;
        if(probe_abs_tol > 0.0)
        {
          probe.abs_tol = allow_solver_relaxation ? std::max(saved_data.abs_tol, probe_abs_tol) :
                                                    std::min(saved_data.abs_tol, probe_abs_tol);
        }
        probe.rel_tol = allow_solver_relaxation ? std::max(saved_data.rel_tol, probe_rel_tol) :
                                                  std::min(saved_data.rel_tol, probe_rel_tol);
        probe.rel_tol_reference = probe_rel_tol_ref;
        solver->set_solver_data(probe);
      }
      else if(jfnk_probe_mode_active)
      {
        solver->set_solver_data(saved_data);
      }
    };

  configure_probe_solver(projection_solver, saved_projection_solver_data, relax_proj);
  configure_probe_solver(mass_solver_rows, saved_mass_rows_solver_data, relax_proj);
  jfnk_probe_mode_active = active;
}

template<int dim, typename Number>
dealii::FiniteElement<dim> const &
SpatialOperatorBase<dim, Number>::get_fe_u() const
{
  return (*fe_u)[0];
}

template<int dim, typename Number>
dealii::FiniteElement<dim> const &
SpatialOperatorBase<dim, Number>::get_fe_p() const
{
  return (*fe_p)[0];
}

template<int dim, typename Number>
dealii::DoFHandler<dim> const &
SpatialOperatorBase<dim, Number>::get_dof_handler_u() const
{
  return dof_handler_u;
}

template<int dim, typename Number>
dealii::DoFHandler<dim> const &
SpatialOperatorBase<dim, Number>::get_dof_handler_u_scalar() const
{
  return dof_handler_u_scalar;
}

template<int dim, typename Number>
dealii::DoFHandler<dim> const &
SpatialOperatorBase<dim, Number>::get_dof_handler_p() const
{
  return dof_handler_p;
}

template<int dim, typename Number>
dealii::AffineConstraints<Number> const &
SpatialOperatorBase<dim, Number>::get_constraint_p() const
{
  return constraint_p;
}

template<int dim, typename Number>
dealii::AffineConstraints<Number> const &
SpatialOperatorBase<dim, Number>::get_constraint_u() const
{
  return constraint_u;
}

template<int dim, typename Number>
dealii::VectorizedArray<Number>
SpatialOperatorBase<dim, Number>::get_viscosity_boundary_face(unsigned int const face,
                                                              unsigned int const q) const
{
  if(param.viscosity_is_variable())
  {
    return viscous_kernel->get_coefficient_face(face, q);
  }
  else
  {
    return dealii::make_vectorized_array<Number>(param.viscosity);
  }
}

template<int dim, typename Number>
std::shared_ptr<ContainerInterfaceData<1, dim, double>>
SpatialOperatorBase<dim, Number>::get_container_interface_data()
{
  return interface_data_dirichlet_cached;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::set_velocity_ptr(VectorType const & velocity) const
{
  convective_kernel->set_velocity_ptr(velocity);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_vector_velocity(VectorType & src) const
{
  matrix_free->initialize_dof_vector(src, get_dof_index_velocity());
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_vector_velocity_scalar(VectorType & src) const
{
  matrix_free->initialize_dof_vector(src, get_dof_index_velocity_scalar());
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_vector_pressure(VectorType & src) const
{
  matrix_free->initialize_dof_vector(src, get_dof_index_pressure());
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_block_vector_velocity_pressure(
  BlockVectorType & src) const
{
  // velocity (1st block) + pressure (2nd block)
  src.reinit(2);

  matrix_free->initialize_dof_vector(src.block(0), get_dof_index_velocity());
  matrix_free->initialize_dof_vector(src.block(1), get_dof_index_pressure());

  src.collect_sizes();
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::interpolate_functions(
  VectorType &                                   velocity,
  std::shared_ptr<dealii::Function<dim>> const & f_velocity,
  VectorType &                                   pressure,
  std::shared_ptr<dealii::Function<dim>> const & f_pressure,
  double const                                   time) const
{
  AssertThrow(f_velocity, dealii::ExcMessage("Function not set"));
  AssertThrow(f_pressure, dealii::ExcMessage("Function not set"));

  Utilities::interpolate(*get_mapping(), dof_handler_u, *f_velocity, velocity, time);
  Utilities::interpolate(*get_mapping(), dof_handler_p, *f_pressure, pressure, time);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::prescribe_initial_conditions(VectorType & velocity,
                                                               VectorType & pressure,
                                                               double const time) const
{
  interpolate_functions(velocity,
                        field_functions->initial_solution_velocity,
                        pressure,
                        field_functions->initial_solution_pressure,
                        time);

  // HDIV: use the same normal velocity on Dirichlet boundaries as the solver.
  set_velocity_dirichlet_normal_values(velocity, time);

  // Compute initial variable viscosity using the initial velocity field.
  if(this->param.viscous_problem() and this->param.viscosity_is_variable())
  {
    this->update_viscosity(velocity);
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::serialize_vectors(
  std::vector<VectorType const *> & vectors_velocity,
  std::vector<VectorType const *> & vectors_pressure) const
{
  // Write deserialization parameters. These do not change during the simulation, but the data are
  // small and we want to make sure to overwrite them.
  DeserializationParameters deserialization_parameters;
  deserialization_parameters.degree_u               = param.degree_u;
  deserialization_parameters.degree_p               = param.get_degree_p(param.degree_u);
  deserialization_parameters.mapping_degree         = param.mapping_degree;
  deserialization_parameters.consider_mapping_write = param.restart_data.consider_mapping_write;
  deserialization_parameters.triangulation_type     = param.grid.triangulation_type;
  deserialization_parameters.spatial_discretization = param.spatial_discretization;
  deserialization_parameters.n_vectors_u            = vectors_velocity.size();
  deserialization_parameters.n_vectors_p            = vectors_pressure.size();
  write_deserialization_parameters(mpi_comm, param.restart_data, deserialization_parameters);

  // Attach vectors to triangulation and serialize.
  std::vector<dealii::DoFHandler<dim> const *> dof_handlers{&dof_handler_u, &dof_handler_p};
  std::vector<std::vector<VectorType const *>> vectors_per_dof_handler{vectors_velocity,
                                                                       vectors_pressure};
  if(param.restart_data.consider_mapping_write)
  {
    store_vectors_in_triangulation_and_serialize(param.restart_data,
                                                 dof_handlers,
                                                 vectors_per_dof_handler,
                                                 *this->get_mapping(),
                                                 dof_handler_mapping.get(),
                                                 param.mapping_degree);
  }
  else
  {
    store_vectors_in_triangulation_and_serialize(param.restart_data,
                                                 dof_handlers,
                                                 vectors_per_dof_handler);
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::deserialize_vectors(std::vector<VectorType *> & vectors_velocity,
                                                      std::vector<VectorType *> & vectors_pressure)
{
  // Store ghost state to recover after deserialization.
  std::vector<bool> const has_ghost_elements_velocity = get_ghost_state(vectors_velocity);
  std::vector<bool> const has_ghost_elements_pressure = get_ghost_state(vectors_pressure);

  // Load the deserialization parameters.
  DeserializationParameters const deserialization_parameters =
    read_deserialization_parameters(mpi_comm, param.restart_data);

  // The vectors are attached to the triangulation and deal.II checks their
  // number in debug mode only. Not available for older restart files.
  if(deserialization_parameters.n_vectors_u != dealii::numbers::invalid_unsigned_int)
  {
    AssertThrow(deserialization_parameters.n_vectors_u == vectors_velocity.size() and
                  deserialization_parameters.n_vectors_p == vectors_pressure.size(),
                dealii::ExcMessage(
                  "Number of serialized velocity/pressure vectors (" +
                  std::to_string(deserialization_parameters.n_vectors_u) + "/" +
                  std::to_string(deserialization_parameters.n_vectors_p) +
                  ") does not match the number of vectors to deserialize (" +
                  std::to_string(vectors_velocity.size()) + "/" +
                  std::to_string(vectors_pressure.size()) +
                  "). Parameters defining the serialized vectors, e.g., the order of the time "
                  "integrator, the number of vectors for the projection of the initial guess "
                  "or the postprocessor, may not change at restart."));
  }

  // Load potentially unfitting checkpoint triangulation of TriangulationType.
  std::shared_ptr<dealii::Triangulation<dim>> checkpoint_triangulation =
    deserialize_triangulation<dim>(param.restart_data,
                                   deserialization_parameters.triangulation_type,
                                   mpi_comm);

  // Set up DoFHandlers *as checkpointed*, sequence matches `this->serialize_vectors()`.
  dealii::DoFHandler<dim> checkpoint_dof_handler_u(*checkpoint_triangulation);
  dealii::DoFHandler<dim> checkpoint_dof_handler_p(*checkpoint_triangulation);

  ElementType const checkpoint_element_type = get_element_type(*checkpoint_triangulation);

  std::shared_ptr<dealii::hp::FECollection<dim>> checkpoint_fe_u =
    setup_fe_u(deserialization_parameters.spatial_discretization,
               checkpoint_element_type,
               deserialization_parameters.degree_u);

  std::shared_ptr<dealii::hp::FECollection<dim>> checkpoint_fe_p =
    create_finite_element<dim>(checkpoint_element_type,
                               true /* is_dg */,
                               1 /* n_components */,
                               deserialization_parameters.degree_p);

  distribute_dofs(checkpoint_dof_handler_u, *checkpoint_fe_u);
  distribute_dofs(checkpoint_dof_handler_p, *checkpoint_fe_p);

  std::vector<dealii::DoFHandler<dim> const *> checkpoint_dof_handlers{&checkpoint_dof_handler_u,
                                                                       &checkpoint_dof_handler_p};

  // Deserialize vectors stored in triangulation, sequence matches `this->serialize_vectors()`.
  std::vector<VectorType>                checkpoint_vectors_velocity(vectors_velocity.size());
  std::vector<VectorType>                checkpoint_vectors_pressure(vectors_pressure.size());
  std::vector<std::vector<VectorType *>> checkpoint_vectors(2);

  for(unsigned int i = 0; i < vectors_velocity.size(); ++i)
  {
    checkpoint_vectors_velocity[i].reinit(checkpoint_dof_handler_u.locally_owned_dofs(), mpi_comm);
    checkpoint_vectors[0 /* velocity */].push_back(&checkpoint_vectors_velocity[i]);
  }
  for(unsigned int i = 0; i < vectors_pressure.size(); ++i)
  {
    checkpoint_vectors_pressure[i].reinit(checkpoint_dof_handler_p.locally_owned_dofs(), mpi_comm);
    checkpoint_vectors[1 /* pressure */].push_back(&checkpoint_vectors_pressure[i]);
  }

  if(param.restart_data.discretization_identical)
  {
    if(deserialization_parameters.consider_mapping_write)
    {
      dealii::DoFHandler<dim> checkpoint_dof_handler_mapping(*checkpoint_triangulation);
      std::shared_ptr<dealii::hp::FECollection<dim>> checkpoint_fe_mapping =
        create_finite_element<dim>(checkpoint_element_type,
                                   true /* is_dg */,
                                   dim /* n_components */,
                                   deserialization_parameters.mapping_degree);
      distribute_dofs(checkpoint_dof_handler_mapping, *checkpoint_fe_mapping);
      load_vectors(checkpoint_vectors,
                   checkpoint_dof_handlers,
                   &checkpoint_dof_handler_mapping,
                   deserialization_parameters.mapping_degree);
    }
    else
    {
      load_vectors(checkpoint_vectors, checkpoint_dof_handlers);
    }
    copy_vectors_by_cell_id(checkpoint_dof_handler_u,
                            checkpoint_vectors[0 /* velocity */],
                            this->get_dof_handler_u(),
                            vectors_velocity);
    copy_vectors_by_cell_id(checkpoint_dof_handler_p,
                            checkpoint_vectors[1 /* pressure */],
                            this->get_dof_handler_p(),
                            vectors_pressure);
  }
  else
  {
    // Perform global projection in case of a non-matching discretization.
    std::vector<dealii::DoFHandler<dim> const *> dof_handlers{&this->get_dof_handler_u(),
                                                              &this->get_dof_handler_p()};

    std::vector<std::vector<VectorType *>> vectors_per_dof_handler(2);
    for(unsigned int i = 0; i < vectors_velocity.size(); ++i)
    {
      vectors_per_dof_handler[0 /* velocity */].push_back(vectors_velocity[i]);
    }
    for(unsigned int i = 0; i < vectors_pressure.size(); ++i)
    {
      vectors_per_dof_handler[1 /* pressure */].push_back(vectors_pressure[i]);
    }

    // Deserialize mapping from vector or project on reference triangulations.
    check_mapping_deserialization(param.restart_data.consider_mapping_read_source,
                                  deserialization_parameters.consider_mapping_write);
    std::shared_ptr<dealii::Mapping<dim> const> checkpoint_mapping;
    std::shared_ptr<MappingDoFVector<dim, typename VectorType::value_type>>
      checkpoint_mapping_dof_vector;
    if(param.restart_data.consider_mapping_read_source)
    {
      dealii::DoFHandler<dim> checkpoint_dof_handler_mapping(*checkpoint_triangulation);
      std::shared_ptr<dealii::hp::FECollection<dim>> checkpoint_fe_mapping =
        create_finite_element<dim>(checkpoint_element_type,
                                   true /* is_dg */,
                                   dim /* n_components */,
                                   deserialization_parameters.mapping_degree);
      distribute_dofs(checkpoint_dof_handler_mapping, *checkpoint_fe_mapping);

      checkpoint_mapping_dof_vector = load_vectors(checkpoint_vectors,
                                                   checkpoint_dof_handlers,
                                                   &checkpoint_dof_handler_mapping,
                                                   deserialization_parameters.mapping_degree);

      checkpoint_mapping = checkpoint_mapping_dof_vector->get_mapping();
    }
    else
    {
      load_vectors(checkpoint_vectors, checkpoint_dof_handlers);

      // Create dummy linear mapping since we have no mapping serialized to restore.
      std::shared_ptr<dealii::Mapping<dim>> tmp;
      GridUtilities::create_mapping(tmp,
                                    get_element_type(*checkpoint_triangulation),
                                    1 /* mapping_degree */);
      checkpoint_mapping = std::const_pointer_cast<dealii::Mapping<dim> const>(tmp);
    }

    ExaDG::GridToGridProjection::GridToGridProjectionData<dim> data;
    data.rpe_data.rtree_level            = param.restart_data.rpe_rtree_level;
    data.rpe_data.tolerance              = param.restart_data.rpe_tolerance_unit_cell;
    data.rpe_data.enforce_unique_mapping = param.restart_data.rpe_enforce_unique_mapping;

    ExaDG::GridToGridProjection::do_grid_to_grid_projection<dim, Number, VectorType>(
      checkpoint_mapping,
      checkpoint_dof_handlers,
      checkpoint_vectors,
      dof_handlers,
      *matrix_free,
      vectors_per_dof_handler,
      data);
  }

  // Recover ghost vector state.
  set_ghost_state(vectors_velocity, has_ghost_elements_velocity);
  set_ghost_state(vectors_pressure, has_ghost_elements_pressure);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::interpolate_analytical_solution(VectorType & velocity,
                                                                  VectorType & pressure,
                                                                  double const time) const
{
  interpolate_functions(velocity,
                        field_functions->analytical_solution_velocity,
                        pressure,
                        field_functions->analytical_solution_pressure,
                        time);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::interpolate_stress_bc(VectorType &       stress,
                                                        VectorType const & velocity,
                                                        VectorType const & pressure) const
{
  velocity_ptr = &velocity;
  pressure_ptr = &pressure;

  stress = 0.0;

  VectorType src_dummy;
  matrix_free->loop(&This::cell_loop_empty,
                    &This::face_loop_empty,
                    &This::local_interpolate_stress_bc_boundary_face,
                    this,
                    stress,
                    src_dummy,
                    false /* zero_dst_vector */,
                    dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                    dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);

  velocity_ptr = nullptr;
  pressure_ptr = nullptr;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::compute_interface_force(
  std::vector<dealii::Tensor<1, dim, double>> & force,
  VectorType const &                            velocity,
  VectorType const &                            pressure,
  bool const                                    velocity_part,
  bool const                                    pressure_part,
  bool const                                    include_continuity_penalty) const
{
  AssertThrow(interface_data_dirichlet_cached.get(),
              dealii::ExcMessage("DirichletCached boundary conditions are not initialized."));
  AssertThrow(viscous_kernel.get(), dealii::ExcMessage("Viscous kernel is not initialized."));

  unsigned int const dof_index_u = this->get_dof_index_velocity();
  unsigned int const dof_index_p = this->get_dof_index_pressure();
  unsigned int const quad_index  = this->get_quad_index_velocity_standard();

  force.assign(interface_data_dirichlet_cached->get_array_q_points(quad_index).size(),
               dealii::Tensor<1, dim, double>());

  velocity.update_ghost_values();
  pressure.update_ghost_values();

  FaceIntegratorMixed<dim, dim, Number> integrator_u_mixed(*matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           quad_index);
  FaceIntegratorMixed<dim, 1, Number>   integrator_p(*matrix_free, true, dof_index_p, quad_index);

  // terms of the velocity part in addition to the viscous term
  bool const add_convective_flux         = param.convective_problem();
  bool const add_continuity_penalty_flux = include_continuity_penalty and
                                           param.use_continuity_penalty and
                                           param.continuity_penalty_use_boundary_data;
  bool const evaluate_grid_velocity = add_convective_flux and param.ale_formulation;

  FaceIntegratorMixed<dim, dim, Number> integrator_grid_velocity(*matrix_free,
                                                                 true,
                                                                 dof_index_u,
                                                                 quad_index);
  if(evaluate_grid_velocity)
    convective_kernel->update_ghost_values_grid_velocity();

  for(unsigned int face = matrix_free->n_inner_face_batches();
      face < matrix_free->n_inner_face_batches() + matrix_free->n_boundary_face_batches();
      ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free->get_boundary_id(face);

    BoundaryTypeU const boundary_type =
      this->boundary_descriptor->velocity->get_boundary_type(boundary_id);

    if(boundary_type != BoundaryTypeU::DirichletCached)
      continue;

    integrator_u_mixed.reinit(face);
    FaceIntegratorU & integrator_u = integrator_u_mixed.get();
    integrator_u.gather_evaluate(velocity,
                                 dealii::EvaluationFlags::values |
                                   dealii::EvaluationFlags::gradients);

    integrator_p.reinit(face);
    integrator_p.gather_evaluate(pressure, dealii::EvaluationFlags::values);

    // penalty parameter of the interior penalty method
    viscous_kernel->reinit_boundary_face(integrator_u, dof_index_u);

    if(evaluate_grid_velocity)
    {
      integrator_grid_velocity.reinit(face);
      integrator_grid_velocity.gather_evaluate(convective_kernel->get_grid_velocity(),
                                               dealii::EvaluationFlags::values);
    }

    // penalty parameter of the continuity penalty term, computed in the last
    // update of the penalty operators
    if(add_continuity_penalty_flux)
      conti_penalty_kernel->reinit_boundary_face(integrator_u);

    unsigned int const n_filled_lanes = matrix_free->n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_u.n_q_points; ++q)
    {
      // Traction based on the unit *outward* normal of the fluid domain,
      // evaluated with the numerical fluxes of the momentum equation on the
      // boundary, where the exterior value is given by the Dirichlet data g,
      // i.e., the velocity of the structure: the viscous flux (nu * F(u) * n
      // for u = g), the pressure with the interior value, the convective flux,
      // and the boundary term of the continuity penalty. The convective flux
      // and the continuity penalty term vanish for u = g. The divergence
      // penalty term has no boundary term. The traction is the negative of the
      // boundary terms of the operators on the left-hand side of the momentum
      // equation.
      vector const normal  = integrator_u.normal_vector(q);
      vector const value_m = integrator_u.get_value(q);
      vector const value_p =
        calculate_exterior_value<dim, Number>(value_m,
                                              q,
                                              integrator_u,
                                              OperatorType::full,
                                              boundary_type,
                                              boundary_id,
                                              this->boundary_descriptor->velocity,
                                              0.0 /* time, unused for DirichletCached */);

      vector const normal_gradient_m = viscous_kernel->calculate_normal_gradient(q, integrator_u);
      vector const normal_gradient_p = calculate_exterior_normal_gradient<dim, Number>(
        normal_gradient_m,
        q,
        integrator_u,
        OperatorType::full,
        boundary_type,
        boundary_id,
        this->boundary_descriptor->velocity,
        0.0 /* time, unused for DirichletCached */,
        viscous_kernel->get_data().variable_normal_vector);

      scalar const viscosity = get_viscosity_boundary_face(face, q);

      vector const viscous_flux = viscous_kernel->calculate_value_flux(
        normal_gradient_m, normal_gradient_p, value_m, value_p, normal, viscosity);

      // Incompressible flow solver is formulated in terms of kinematic viscosity and kinematic
      // pressure, hence multiply by density to get true traction in N/m^2.
      vector traction;
      if(velocity_part)
      {
        traction += param.density * viscous_flux;

        if(add_convective_flux)
        {
          vector const value_p_convective = calculate_exterior_value_convective<dim, Number>(
            value_m,
            q,
            integrator_u,
            OperatorType::full,
            boundary_type,
            convective_kernel_data.type_dirichlet_bc,
            boundary_id,
            std::shared_ptr<BoundaryDescriptorU<dim> const>(this->boundary_descriptor->velocity),
            0.0 /* time, unused for DirichletCached */);

          vector grid_velocity;
          if(evaluate_grid_velocity)
            grid_velocity = integrator_grid_velocity.get_value(q);

          traction -=
            param.density * convective_kernel->calculate_flux_nonlinear_boundary(
                              value_m, value_p_convective, normal, grid_velocity, boundary_type);
        }

        // same exterior value as in the continuity penalty operator
        if(add_continuity_penalty_flux)
          traction -=
            param.density * conti_penalty_kernel->calculate_flux(value_m, value_p, normal);
      }
      if(pressure_part)
        traction -= param.density * integrator_p.get_value(q) * normal;

      // The force acting on the structure has the opposite sign.
      scalar const JxW = integrator_u.JxW(q);
      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        dealii::types::global_dof_index const index =
          interface_data_dirichlet_cached->get_vector_index(quad_index, face, q, v);

        for(unsigned int d = 0; d < dim; ++d)
          force[index][d] = -traction[d][v] * JxW[v];
      }
    }
  }

  if(evaluate_grid_velocity)
    convective_kernel->zero_out_ghost_values_grid_velocity();
}

template<int dim, typename Number>
std::shared_ptr<dealii::hp::FECollection<dim>>
SpatialOperatorBase<dim, Number>::setup_fe_u(SpatialDiscretization const spatial_discretization,
                                             ElementType const           element_type,
                                             unsigned int const          degree) const
{
  std::shared_ptr<dealii::hp::FECollection<dim>> fe;
  if(spatial_discretization == SpatialDiscretization::L2)
  {
    fe = create_finite_element<dim>(element_type, true /* is_dg */, dim /* n_components */, degree);
  }
  else if(spatial_discretization == SpatialDiscretization::HDIV)
  {
    fe = create_finite_element_hdiv<dim>(element_type, degree);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("FE not implemented."));
  }

  return fe;
}

template<int dim, typename Number>
double
SpatialOperatorBase<dim, Number>::calculate_minimum_element_length() const
{
  return calculate_minimum_vertex_distance(dof_handler_u.get_triangulation(),
                                           *get_mapping(),
                                           mpi_comm);
}

template<int dim, typename Number>
double
SpatialOperatorBase<dim, Number>::calculate_time_step_max_efficiency(
  unsigned int const order_time_integrator) const
{
  double const h_min = calculate_minimum_element_length();

  return ExaDG::calculate_time_step_max_efficiency(h_min, param.degree_u, order_time_integrator);
}

template<int dim, typename Number>
double
SpatialOperatorBase<dim, Number>::calculate_time_step_cfl_global() const
{
  std::shared_ptr<dealii::Function<dim>> const velocity_field =
    std::make_shared<dealii::Functions::ConstantFunction<dim>>(param.max_velocity, dim);

  return calculate_time_step_cfl_local<dim, Number>(
    *matrix_free,
    get_dof_index_velocity(),
    get_quad_index_velocity_standard(),
    velocity_field,
    param.start_time /* will not be used (ConstantFunction) */,
    param.degree_u,
    param.cfl_exponent_fe_degree_velocity,
    CFLConditionType::VelocityComponents,
    mpi_comm);
}

template<int dim, typename Number>
double
SpatialOperatorBase<dim, Number>::calculate_time_step_cfl(VectorType const & velocity) const
{
  // Need to update ghost values in the case of continuity constraints.
  if(param.spatial_discretization == SpatialDiscretization::HDIV)
    velocity.update_ghost_values();

  double const time_step_size =
    calculate_time_step_cfl_local<dim, Number>(*matrix_free,
                                               get_dof_index_velocity(),
                                               get_quad_index_velocity_standard(),
                                               velocity,
                                               param.degree_u,
                                               param.cfl_exponent_fe_degree_velocity,
                                               param.adaptive_time_stepping_cfl_type,
                                               mpi_comm);

  if(param.spatial_discretization == SpatialDiscretization::HDIV)
    velocity.zero_out_ghost_values();

  return time_step_size;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::calculate_cfl_from_time_step(VectorType &       cfl,
                                                               VectorType const & velocity,
                                                               double const time_step_size) const
{
  // Need to update ghost values in the case of continuity constraints.
  if(param.spatial_discretization == SpatialDiscretization::HDIV)
    velocity.update_ghost_values();

  calculate_cfl<dim, Number>(cfl,
                             *grid->triangulation,
                             *matrix_free,
                             get_dof_index_velocity(),
                             get_quad_index_velocity_standard(),
                             velocity,
                             time_step_size,
                             param.degree_u,
                             param.cfl_exponent_fe_degree_velocity);

  if(param.spatial_discretization == SpatialDiscretization::HDIV)
    velocity.zero_out_ghost_values();
}

template<int dim, typename Number>
double
SpatialOperatorBase<dim, Number>::get_characteristic_element_length() const
{
  double const h_min = calculate_minimum_element_length();

  return calculate_high_order_element_length(h_min, param.degree_u, true /* is_dg */);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::apply_mass_operator(VectorType &       dst,
                                                      VectorType const & src) const
{
  mass_operator.apply(dst, src);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::apply_mass_operator_add(VectorType &       dst,
                                                          VectorType const & src) const
{
  mass_operator.apply_add(dst, src);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::apply_mass_operator_momentum(VectorType &       dst,
                                                               VectorType const & src) const
{
  mass_operator_momentum.apply(dst, src);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::apply_mass_operator_momentum_add(VectorType &       dst,
                                                                   VectorType const & src) const
{
  mass_operator_momentum.apply_add(dst, src);
}

template<int dim, typename Number>
bool
SpatialOperatorBase<dim, Number>::is_pressure_level_undefined() const
{
  return pressure_level_is_undefined;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::adjust_pressure_level_if_undefined(VectorType &   pressure,
                                                                     double const & time) const
{
  if(is_pressure_level_undefined())
  {
    // If an analytical solution is available: shift pressure so that the numerical pressure
    // solution coincides with the analytical pressure solution in an arbitrary point. Note that the
    // parameter 'time' is only needed for unsteady problems.
    if(this->param.adjust_pressure_level == AdjustPressureLevel::ApplyAnalyticalSolutionInPoint)
    {
      field_functions->analytical_solution_pressure->set_time(time);
      double const exact = field_functions->analytical_solution_pressure->value(first_point);

      double current = -std::numeric_limits<double>::max();
      if(pressure.locally_owned_elements().is_element(dof_index_first_point))
        current = pressure(dof_index_first_point);
      current = dealii::Utilities::MPI::max(current, mpi_comm);

      pressure.add(exact - current);
    }
    else if(this->param.adjust_pressure_level == AdjustPressureLevel::ApplyZeroMeanValue)
    {
      dealii::VectorTools::subtract_mean_value(pressure);
    }
    // If an analytical solution is available: shift pressure so that the numerical pressure
    // solution has a mean value identical to the "exact pressure solution" obtained by
    // interpolation of analytical solution. Note that the parameter 'time' is only needed for
    // unsteady problems.
    else if(this->param.adjust_pressure_level == AdjustPressureLevel::ApplyAnalyticalMeanValue)
    {
      // one cannot use Number as template here since Number might be float
      // while analytical_solution_pressure is of type dealii::Function<dim,double>
      typedef dealii::LinearAlgebra::distributed::Vector<double> VectorTypeDouble;

      VectorTypeDouble vec_double;
      vec_double = pressure; // initialize

      field_functions->analytical_solution_pressure->set_time(time);
      dealii::VectorTools::interpolate(*get_mapping(),
                                       dof_handler_p,
                                       *(field_functions->analytical_solution_pressure),
                                       vec_double);

      double const exact   = vec_double.mean_value();
      double const current = pressure.mean_value();

      pressure.add(exact - current);
    }
    else
    {
      AssertThrow(
        false, dealii::ExcMessage("Specified method to adjust pressure level is not implemented."));
    }
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::set_temperature(VectorType const & temperature)
{
  AssertThrow(param.boussinesq_term, dealii::ExcMessage("Invalid parameters detected."));

  rhs_operator.set_temperature(temperature);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::compute_vorticity(VectorType & dst, VectorType const & src) const
{
  vorticity_calculator.compute_projection_rhs(dst, src);
  this->apply_inverse_mass_operator(dst, dst);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::compute_divergence(VectorType & dst, VectorType const & src) const
{
  divergence_calculator.compute_projection_rhs(dst, src);
  inverse_mass_velocity_scalar.apply(dst, dst);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::compute_shear_rate(VectorType & dst, VectorType const & src) const
{
  shear_rate_calculator.compute_projection_rhs(dst, src);
  inverse_mass_velocity_scalar.apply(dst, dst);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::access_viscosity(VectorType & dst) const
{
  if(param.viscosity_is_variable())
  {
    viscosity_calculator.compute_projection_rhs(dst);
    inverse_mass_velocity_scalar.apply(dst, dst);
  }
  else
  {
    dst = param.viscosity;
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::compute_velocity_magnitude(VectorType &       dst,
                                                             VectorType const & src) const
{
  magnitude_calculator.compute_projection_rhs(dst, src);
  inverse_mass_velocity_scalar.apply(dst, dst);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::compute_vorticity_magnitude(VectorType &       dst,
                                                              VectorType const & src) const
{
  magnitude_calculator.compute_projection_rhs(dst, src);
  inverse_mass_velocity_scalar.apply(dst, dst);
}

/*
 *  Streamfunction psi (2D only): defined as u1 = d(psi)/dx2, u2 = - d(psi)/dx1
 *
 *  Vorticity: omega = du2/dx1 - du1/dx2
 *
 *  --> laplace(psi) = (d²/dx1²+d²/dx2²)(psi)
 *                   = d(d(psi)/dx1)/dx1 + d(d(psi)/dx2)/dx2
 *                   = d(-u2)/dx1 + d(u1)/dx2 = - omega
 *
 *  or
 *      - laplace(psi) = omega
 *
 *  with homogeneous Dirichlet BC's (assumption: whole boundary == streamline)
 */
template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::compute_streamfunction(VectorType &       dst,
                                                         VectorType const & src) const
{
  AssertThrow(dim == 2,
              dealii::ExcMessage("Calculation of streamfunction can only be used for dim==2."));

  // compute rhs vector
  StreamfunctionCalculatorRHSOperator<dim, Number> rhs_operator;
  rhs_operator.initialize(*matrix_free,
                          get_dof_index_velocity(),
                          get_dof_index_velocity_scalar(),
                          get_quad_index_velocity_standard());
  VectorType rhs;
  initialize_vector_velocity_scalar(rhs);
  rhs_operator.apply(rhs, src);

  // setup Laplace operator for scalar velocity vector
  Poisson::LaplaceOperatorData<0, dim> laplace_operator_data;
  laplace_operator_data.dof_index  = get_dof_index_velocity_scalar();
  laplace_operator_data.quad_index = get_quad_index_velocity_standard();

  std::shared_ptr<Poisson::BoundaryDescriptor<0, dim>> boundary_descriptor_streamfunction;
  boundary_descriptor_streamfunction = std::make_shared<Poisson::BoundaryDescriptor<0, dim>>();

  // fill boundary descriptor: Assumption: only Dirichlet BC's
  boundary_descriptor_streamfunction->dirichlet_bc = boundary_descriptor->velocity->dirichlet_bc;

  AssertThrow(boundary_descriptor->velocity->neumann_bc.empty() == true,
              dealii::ExcMessage("Assumption is not fulfilled. Streamfunction calculator is "
                                 "not implemented for this type of boundary conditions."));
  AssertThrow(boundary_descriptor->velocity->symmetry_bc.empty() == true,
              dealii::ExcMessage("Assumption is not fulfilled. Streamfunction calculator is "
                                 "not implemented for this type of boundary conditions."));

  laplace_operator_data.bc = boundary_descriptor_streamfunction;

  laplace_operator_data.kernel_data.IP_factor = 1.0;

  typedef Poisson::LaplaceOperator<dim, Number, 1> Laplace;
  Laplace                                          laplace_operator;
  dealii::AffineConstraints<Number>                constraint_dummy;
  laplace_operator.initialize(*matrix_free,
                              constraint_dummy,
                              laplace_operator_data,
                              true /* assemble_matrix */);

  // setup preconditioner
  std::shared_ptr<PreconditionerBase<Number>> preconditioner;

  // use multigrid preconditioner with Chebyshev smoother
  MultigridData mg_data;

  preconditioner = std::make_shared<MultigridPoisson>(mpi_comm);

  std::shared_ptr<MultigridPoisson> mg_preconditioner =
    std::dynamic_pointer_cast<MultigridPoisson>(preconditioner);

  typedef std::map<dealii::types::boundary_id, dealii::ComponentMask> Map_DBC_ComponentMask;
  Map_DBC_ComponentMask                                               dirichlet_bc_component_mask;

  mg_preconditioner->initialize(mg_data,
                                grid,
                                multigrid_mappings,
                                dof_handler_u_scalar.get_fe(),
                                laplace_operator.get_data(),
                                param.ale_formulation,
                                laplace_operator.get_data().bc->dirichlet_bc,
                                dirichlet_bc_component_mask);

  // initialize solver data
  SolverData solver_data(1e3, 1e-20, 1e-10, LinearSolver::CG);
  bool constexpr compute_performance_metrics = false;
  bool constexpr compute_eigenvalues         = false;
  bool const use_preconditioner              = true;

  typedef Krylov::KrylovSolver<Laplace, PreconditionerBase<Number>, VectorType> SolverType;

  // initialize solver
  SolverType poisson_solver(laplace_operator,
                            *preconditioner,
                            solver_data,
                            use_preconditioner,
                            compute_performance_metrics,
                            compute_eigenvalues);

  // solve Poisson problem
  poisson_solver.solve(dst, rhs);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::compute_q_criterion(VectorType &       dst,
                                                      VectorType const & src) const
{
  q_criterion_calculator.compute_projection_rhs(dst, src);
  inverse_mass_velocity_scalar.apply(dst, dst);
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::apply_inverse_mass_operator(VectorType &       dst,
                                                              VectorType const & src) const
{
  inverse_mass_velocity.apply(dst, src);

  unsigned int const n_iter = inverse_mass_velocity.get_n_iter_global_last();
  return n_iter == dealii::numbers::invalid_unsigned_int ? 0u : n_iter;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::evaluate_add_body_force_term(VectorType & dst,
                                                               double const time) const
{
  this->rhs_operator.evaluate_add(dst, time);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::update_immersed_obstacle(double const time,
                                                           double const scaling_factor_mass)
{
  momentum_operator.update_immersed_obstacle(time);

  immersed_obstacle_coefficient_has_changed =
    immersed_obstacle_coefficient != nullptr and
    immersed_obstacle_coefficient->update(time, scaling_factor_mass);

  if(inverse_mass_immersed_obstacle != nullptr)
  {
    inverse_mass_immersed_obstacle->set_scaling_factor_mass(scaling_factor_mass);
    if(immersed_obstacle_coefficient_has_changed)
    {
      dealii::AlignedVector<dealii::VectorizedArray<Number>> coefficients;
      compute_coefficients_of_cell_batches(coefficients,
                                           *immersed_obstacle_coefficient,
                                           *matrix_free);
      inverse_mass_immersed_obstacle->set_coefficients(coefficients);
    }
    inverse_mass_immersed_obstacle->update();
  }
}

template<int dim, typename Number>
bool
SpatialOperatorBase<dim, Number>::has_immersed_obstacle() const
{
  return momentum_operator.get_immersed_obstacle_kernel() != nullptr;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::apply_immersed_obstacle_add(VectorType &       dst,
                                                              VectorType const & src,
                                                              double const       factor) const
{
  if(has_immersed_obstacle())
    momentum_operator.get_immersed_obstacle_kernel()->apply_add(dst, src, factor);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::rhs_immersed_obstacle_add(VectorType & dst,
                                                            double const factor) const
{
  if(has_immersed_obstacle())
    momentum_operator.get_immersed_obstacle_kernel()->rhs_add(dst, factor);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::apply_immersed_obstacle_to_intermediate_velocity(
  VectorType & velocity) const
{
  if(inverse_mass_immersed_obstacle == nullptr)
    return;

  VectorType rhs;
  rhs.reinit(velocity, true /* omit_zeroing_entries */);
  apply_mass_operator(rhs, velocity);
  rhs_immersed_obstacle_add(rhs, 1.0 / inverse_mass_immersed_obstacle->get_scaling_factor_mass());
  if(has_velocity_dirichlet_normal_rows())
    copy_identity_rows(rhs, velocity, dirichlet_normal_dofs_u);
  inverse_mass_immersed_obstacle->apply(velocity, rhs);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::apply_immersed_obstacle_pressure_operator_add(
  VectorType &       dst,
  VectorType const & src) const
{
  VectorType gradient, velocity, divergence;
  initialize_vector_velocity(gradient);
  initialize_vector_velocity(velocity);
  divergence.reinit(dst, true /* omit_zeroing_entries */);

  gradient_operator.apply(gradient, src);
  inverse_mass_immersed_obstacle->apply_difference(velocity, gradient);
  divergence_operator.apply(divergence, velocity);
  dst.add(-1.0, divergence);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::add_immersed_obstacle_to_laplace_operator(
  Poisson::LaplaceOperator<dim, Number, 1> & laplace_operator)
{
  typedef Poisson::LaplaceOperator<dim, Number, 1>                            LaplaceOperator;
  typedef DeviceImplementation::ImmersedObstaclePressureOperator<dim, Number> OperatorDevice;

  // The operator on the device refers to the partitioner of the Laplace operator.
  immersed_obstacle_pressure_operator_device = nullptr;

  typename LaplaceOperator::FunctionDevice function_device;

  if(param.device == Device::GPU and param.gradp_integrated_by_parts and
     param.gradp_formulation == FormulationPressureGradientTerm::Weak and
     param.divu_integrated_by_parts and
     param.divu_formulation == FormulationVelocityDivergenceTerm::Weak)
  {
    function_device = [this](Portable::VectorDevice<Number> &       dst,
                             Portable::VectorDevice<Number> const & src,
                             Portable::GroupPartitioner const &     partitioner) {
      auto & operator_device = immersed_obstacle_pressure_operator_device;
      if(operator_device == nullptr)
      {
        typename OperatorDevice::Data data;
        data.dof_index_velocity            = get_dof_index_velocity();
        data.dof_index_pressure            = get_dof_index_pressure();
        data.quad_index                    = get_quad_index_velocity_standard();
        data.n_q_points_1d                 = param.degree_u + 1;
        data.gradient_uses_boundary_data   = param.gradp_use_boundary_data;
        data.divergence_uses_boundary_data = param.divu_use_boundary_data;
        data.boundary_descriptor           = boundary_descriptor;

        operator_device = std::make_shared<OperatorDevice>(
          get_matrix_free(), constraint_p, *inverse_mass_immersed_obstacle, partitioner, data);
      }
      operator_device->update();
      operator_device->vmult_add(dst, src);
    };
  }

  laplace_operator.set_additional_operator(
    [this](VectorType & dst, VectorType const & src) {
      apply_immersed_obstacle_pressure_operator_add(dst, src);
    },
    [this]() { return inverse_mass_immersed_obstacle->has_difference(); },
    function_device);
}

template<int dim, typename Number>
dealii::Tensor<1, dim>
SpatialOperatorBase<dim, Number>::calculate_force_on_immersed_obstacle(
  VectorType const & velocity) const
{
  return has_immersed_obstacle() ?
           momentum_operator.get_immersed_obstacle_kernel()->calculate_force(velocity) :
           dealii::Tensor<1, dim>();
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::evaluate_convective_term(VectorType &       dst,
                                                           VectorType const & src,
                                                           Number const       time) const
{
  convective_operator.evaluate_nonlinear_operator(dst, src, time);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::evaluate_pressure_gradient_term(VectorType &       dst,
                                                                  VectorType const & src,
                                                                  double const       time) const
{
  gradient_operator.evaluate(dst, src, time);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::evaluate_velocity_divergence_term(VectorType &       dst,
                                                                    VectorType const & src,
                                                                    double const       time) const
{
  divergence_operator.evaluate(dst, src, time);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::update_velocity_dependent_parameters(
  VectorType const & velocity) const
{
  if(param.viscous_problem() and param.viscosity_is_variable())
    update_viscosity(velocity);

  if(param.use_divergence_penalty)
    div_penalty_kernel->calculate_penalty_parameter(velocity);

  if(param.use_continuity_penalty)
    conti_penalty_kernel->calculate_penalty_parameter(velocity);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::update_viscosity(VectorType const & velocity) const
{
  AssertThrow(param.viscous_problem() and param.viscosity_is_variable(),
              dealii::ExcMessage(
                "Updating viscosity reasonable for variable viscosity models only."));

  // update linearization velocity vector in `viscous_kernel`
  if(viscous_kernel->get_use_velocity_own_storage())
  {
    viscous_kernel->set_velocity_copy(velocity);
  }

  // reset the viscosity stored
  // viscosity = viscosity_newtonian_limit (or prescribed spatial/material viscosity)
  if(param.prescribed_viscosity)
  {
    if(not field_functions->material_viscosities.empty())
    {
      Operators::evaluate_material_viscosity(*matrix_free,
                                             *viscous_kernel,
                                             get_dof_index_velocity(),
                                             field_functions->material_viscosities);
    }
    else
    {
      AssertThrow(field_functions->viscosity != nullptr,
                  dealii::ExcMessage(
                    "Parameters::prescribed_viscosity is true, but FieldFunctions::viscosity "
                    "is not set."));
      Operators::evaluate_prescribed_viscosity(*matrix_free,
                                               *viscous_kernel,
                                               get_dof_index_velocity(),
                                               *field_functions->viscosity);
    }
  }
  else
  {
    viscous_kernel->set_constant_coefficient(viscous_kernel_data.viscosity);
  }

  if constexpr(std::is_same_v<Number, double>)
    if(velocity_operators_single != nullptr)
      velocity_operators_single->update_viscosity(velocity);

  // add contribution from generalized Newtonian model
  // viscosity += generalized_newtonian_viscosity(viscosity_newtonian_limit)
  if(param.generalized_newtonian_model_data.is_active)
  {
    generalized_newtonian_model.add_viscosity(velocity);
  }

  // add contribution from turbulence model
  // viscosity += turbulent_viscosity(viscosity)
  // note that the apparent viscosity is used to compute the turbulent viscosity, such that the
  // *sequence of calls matters*, i.e., we can only compute the turbulent viscosity once the laminar
  // viscosity has been computed
  if(param.turbulence_model_data.is_active)
  {
    turbulence_model.add_viscosity(velocity);
  }
}

template<int dim, typename Number>
double
SpatialOperatorBase<dim, Number>::calculate_dissipation_convective_term(VectorType const & velocity,
                                                                        double const time) const
{
  if(param.convective_problem())
  {
    VectorType dst;
    dst.reinit(velocity, false);
    convective_operator.evaluate_nonlinear_operator(dst, velocity, time);
    return velocity * dst;
  }
  else
  {
    return 0.0;
  }
}

template<int dim, typename Number>
double
SpatialOperatorBase<dim, Number>::calculate_dissipation_viscous_term(
  VectorType const & velocity) const
{
  if(param.viscous_problem())
  {
    VectorType dst;
    dst.reinit(velocity, false);
    viscous_operator.apply(dst, velocity);
    return velocity * dst;
  }
  else
  {
    return 0.0;
  }
}

template<int dim, typename Number>
double
SpatialOperatorBase<dim, Number>::calculate_dissipation_divergence_term(
  VectorType const & velocity) const
{
  if(param.use_divergence_penalty == true)
  {
    VectorType dst;
    dst.reinit(velocity, false);
    div_penalty_operator.apply(dst, velocity);
    return velocity * dst;
  }
  else
  {
    return 0.0;
  }
}

template<int dim, typename Number>
double
SpatialOperatorBase<dim, Number>::calculate_dissipation_continuity_term(
  VectorType const & velocity) const
{
  if(param.use_continuity_penalty == true)
  {
    VectorType dst;
    dst.reinit(velocity, false);
    conti_penalty_operator.apply(dst, velocity);
    return velocity * dst;
  }
  else
  {
    return 0.0;
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::update_after_grid_motion(bool const update_matrix_free)
{
  ProfilerScope const scope("Update after mesh motion");

  if(update_matrix_free)
  {
    ProfilerScope const scope_geometry("Geometry");

    // Since matrix_free points to matrix_free_own_storage, we also update the actual/main
    // MatrixFree object called matrix_free.
    matrix_free_own_storage->update_mapping(*get_mapping());
  }

  if(param.turbulence_model_data.is_active)
  {
    // the mesh (and hence the filter width) changes in case of an ALE formulation
    turbulence_model.calculate_filter_width(*get_mapping());
  }

  if(this->param.viscous_problem())
  {
    ProfilerScope const scope_penalty("Penalty parameter");

    // update SIPG penalty parameter of viscous operator which depends on the deformation
    // of elements
    viscous_kernel->calculate_penalty_parameter(*matrix_free, get_dof_index_velocity());
  }

  if(param.grad_div_penalty())
  {
    // the penalty parameter of the grad-div term depends on the deformation of
    // the elements
    grad_div_operator.update();
    momentum_operator.update_after_grid_motion();
  }
  else if(has_immersed_obstacle())
  {
    momentum_operator.get_immersed_obstacle_kernel()->update_after_grid_motion();
  }

  if(immersed_obstacle_coefficient != nullptr)
    immersed_obstacle_coefficient->update_after_grid_motion();

  // The inverse mass operator might contain matrix-based components, in which cases it needs to be
  // updated after the grid has been deformed.
  inverse_mass_velocity.update();
  inverse_mass_velocity_scalar.update();
  if(mass_operator_device_rows != nullptr)
  {
    mass_operator_device_rows->set_update_needed();
    preconditioner_mass->update();
  }
  reduced_order_port_operators.update_after_grid_motion();

  if(velocity_operators_single != nullptr)
  {
    ProfilerScope const scope_single("Operators in single precision");

    velocity_operators_single->update_after_grid_motion(*get_mapping());
  }

  // note that the update of div-div and continuity penalty terms is done separately

  if(projection_operator_device != nullptr)
  {
    projection_operator_device->set_update_needed();

    if(param.preconditioner_device_projection == Device::GPU and
       param.preconditioner_projection == PreconditionerProjection::InverseMassMatrix)
      preconditioner_projection->update();
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::set_grid_velocity(VectorType const & u_grid_in)
{
  convective_kernel->set_grid_velocity_ptr(u_grid_in);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::setup_projection_solver()
{
  if(has_velocity_dirichlet_normal_rows())
  {
    if(param.device == Device::GPU)
      mass_operator_device_rows =
        Portable::create_mass_operator<dim, dim, Number>(mass_operator, &dirichlet_normal_dofs_u);

    mass_operator_rows =
      std::make_shared<OperatorWithIdentityRows<MassOperator<dim, dim, Number>, VectorType>>(
        mass_operator, dirichlet_normal_dofs_u);
    if(param.inverse_mass_operator.preconditioner == PreconditionerMass::AdditiveSchwarz)
      preconditioner_mass =
        std::make_shared<AdditiveSchwarzPreconditioner<MassOperator<dim, dim, Number>>>(
          mass_operator, true);
    else if(mass_operator_device_rows != nullptr)
    {
      preconditioner_mass =
        std::make_shared<Portable::JacobiPreconditioner<Number>>(mass_operator_device_rows);
      preconditioner_mass->update();
    }
    else
      preconditioner_mass =
        std::make_shared<JacobiPreconditioner<MassOperator<dim, dim, Number>>>(mass_operator, true);
    preconditioner_mass_rows =
      std::make_shared<PreconditionerWithIdentityRows<Number>>(*preconditioner_mass,
                                                               dirichlet_normal_dofs_u);
    if(mass_operator_device_rows != nullptr)
      mass_solver_rows =
        std::make_shared<Portable::KrylovSolver<MassOperator<dim, dim, Number>, Number>>(
          mass_operator,
          mass_operator_device_rows,
          preconditioner_mass->is_implemented_on_device() ? preconditioner_mass.get() :
                                                            preconditioner_mass_rows.get(),
          param.inverse_mass_operator.solver_data,
          true /* use_preconditioner */);
    else
      mass_solver_rows = std::make_shared<
        Krylov::KrylovSolver<OperatorWithIdentityRows<MassOperator<dim, dim, Number>, VectorType>,
                             PreconditionerBase<Number>,
                             VectorType>>(*mass_operator_rows,
                                          *preconditioner_mass_rows,
                                          param.inverse_mass_operator.solver_data,
                                          true /* use_preconditioner */);
  }

  // skip setup of projection solver
  if(not param.penalty_terms_in_separate_step())
    return;

  if(param.device == Device::GPU and param.spatial_discretization == SpatialDiscretization::L2)
  {
    setup_projection_solver_device();
    return;
  }

  // divergence penalty only -> local, elementwise problem for `SpatialDiscretization::L2`
  if(param.use_divergence_penalty == true and param.use_continuity_penalty == false and
     param.spatial_discretization == SpatialDiscretization::L2)
  {
    // elementwise operator
    elementwise_projection_operator =
      std::make_shared<ElementwiseProjOperator>(*projection_operator);

    // elementwise preconditioner
    if(param.preconditioner_projection == PreconditionerProjection::None)
    {
      typedef Elementwise::PreconditionerIdentity<dealii::VectorizedArray<Number>>
        ElementwiseIdentityPreconditioner;

      elementwise_preconditioner_projection = std::make_shared<ElementwiseIdentityPreconditioner>(
        elementwise_projection_operator->get_problem_size());
    }
    else if(param.preconditioner_projection == PreconditionerProjection::InverseMassMatrix)
    {
      typedef Elementwise::InverseMassPreconditioner<dim, dim, Number>
        ElementwiseInverseMassPreconditioner;

      elementwise_preconditioner_projection =
        std::make_shared<ElementwiseInverseMassPreconditioner>(
          projection_operator->get_matrix_free(),
          projection_operator->get_dof_index(),
          projection_operator->get_quad_index());
    }
    else if(param.preconditioner_projection == PreconditionerProjection::PointJacobi)
    {
      typedef Elementwise::JacobiPreconditioner<dim, dim, Number, ProjOperator>
        ElementwiseJacobiPreconditioner;

      elementwise_preconditioner_projection =
        std::make_shared<ElementwiseJacobiPreconditioner>(projection_operator->get_matrix_free(),
                                                          projection_operator->get_dof_index(),
                                                          projection_operator->get_quad_index(),
                                                          *projection_operator,
                                                          false);
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("The specified preconditioner is not implemented."));
    }

    // elementwise solver
    if(param.solver_projection == SolverProjection::CG)
    {
      Elementwise::IterativeSolverData projection_solver_data;
      projection_solver_data.solver_type         = Elementwise::Solver::CG;
      projection_solver_data.solver_data.abs_tol = param.solver_data_projection.abs_tol;
      projection_solver_data.solver_data.rel_tol = param.solver_data_projection.rel_tol;

      typedef Elementwise::
        IterativeSolver<dim, dim, Number, ElementwiseProjOperator, ElementwisePreconditionerBase>
          ElementwiseSolver;

      projection_solver = std::make_shared<ElementwiseSolver>(
        *std::dynamic_pointer_cast<ElementwiseProjOperator>(elementwise_projection_operator),
        *std::dynamic_pointer_cast<ElementwisePreconditionerBase>(
          elementwise_preconditioner_projection),
        projection_solver_data);
    }
    else
    {
      AssertThrow(param.solver_projection == SolverProjection::CG,
                  dealii::ExcMessage("Specified projection solver not implemented."));
    }
  }
  // continuity penalty term with/without divergence penalty term *or* HDIV discretization
  // (where continuity penalty could still be useful in projection/splitting schemes)
  // give a globally coupled problem
  else
  {
    // preconditioner
    if(param.preconditioner_projection == PreconditionerProjection::None)
    {
      // do nothing, preconditioner will not be used
    }
    else if(param.preconditioner_projection == PreconditionerProjection::InverseMassMatrix)
    {
      InverseMassOperatorData<Number> inverse_mass_operator_data;
      inverse_mass_operator_data.dof_index  = get_dof_index_velocity();
      inverse_mass_operator_data.quad_index = get_quad_index_velocity_standard();
      inverse_mass_operator_data.parameters = param.inverse_mass_preconditioner;
      // overwrite invalid combination for HDIV, keep remaining parameters
      if(param.spatial_discretization == SpatialDiscretization::HDIV)
        inverse_mass_operator_data.parameters.implementation_type =
          InverseMassType::GlobalKrylovSolver;

      preconditioner_projection = std::make_shared<InverseMassPreconditioner<dim, dim, Number>>(
        *matrix_free,
        inverse_mass_operator_data,
        param.spatial_discretization == SpatialDiscretization::L2 ? nullptr : &constraint_u);
    }
    else if(param.preconditioner_projection == PreconditionerProjection::PointJacobi)
    {
      // Note that at this point (when initializing the Jacobi preconditioner and calculating the
      // diagonal) the penalty parameter of the projection operator has not been calculated and the
      // time step size has not been set. Hence, 'update_preconditioner = true' should be used for
      // the Jacobi preconditioner in order to use to correct diagonal for preconditioning.
      preconditioner_projection =
        std::make_shared<JacobiPreconditioner<ProjOperator>>(*projection_operator, false);
    }
    else if(param.preconditioner_projection == PreconditionerProjection::BlockJacobi)
    {
      // Note that at this point (when initializing the Jacobi preconditioner)
      // the penalty parameter of the projection operator has not been calculated and the time step
      // size has not been set. Hence, 'update_preconditioner = true' should be used for the
      // `BlockJacobi` preconditioner in order to use to correct diagonal blocks for
      // preconditioning.
      preconditioner_projection =
        std::make_shared<BlockJacobiPreconditioner<ProjOperator>>(*projection_operator, false);
    }
    else if(param.preconditioner_projection == PreconditionerProjection::Multigrid)
    {
      typedef MultigridPreconditionerProjection<dim, Number> Multigrid;

      preconditioner_projection = std::make_shared<Multigrid>(this->mpi_comm);

      std::shared_ptr<Multigrid> mg_preconditioner =
        std::dynamic_pointer_cast<Multigrid>(preconditioner_projection);

      typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
        pair;

      std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
        dirichlet_boundary_conditions = this->projection_operator->get_data().bc->dirichlet_bc;

      // We also need to add DirichletCached boundary conditions. From the
      // perspective of multigrid, there is no difference between standard
      // and cached Dirichlet BCs. Since multigrid does not need information
      // about inhomogeneous boundary data, we simply fill the map with
      // dealii::Functions::ZeroFunction for DirichletCached BCs.
      for(auto iter : this->projection_operator->get_data().bc->dirichlet_cached_bc)
        dirichlet_boundary_conditions.insert(
          pair(iter, new dealii::Functions::ZeroFunction<dim>(dim)));

      // HDIV: the normal component is zero on symmetry boundaries, which the
      // multigrid levels treat like Dirichlet boundaries.
      if(param.spatial_discretization == SpatialDiscretization::HDIV)
      {
        for(auto const & iter : boundary_descriptor->velocity->symmetry_bc)
          dirichlet_boundary_conditions.insert(
            pair(iter.first, std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim)));
      }

      typedef std::map<dealii::types::boundary_id, dealii::ComponentMask> Map_DBC_ComponentMask;
      Map_DBC_ComponentMask dirichlet_bc_component_mask;

      auto const & dof_handler = this->get_dof_handler_u();
      mg_preconditioner->initialize(this->param.multigrid_data_projection,
                                    grid,
                                    multigrid_mappings,
                                    dof_handler.get_fe(),
                                    *this->projection_operator,
                                    this->param.ale_formulation,
                                    dirichlet_boundary_conditions,
                                    dirichlet_bc_component_mask);
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage(
                    "Preconditioner specified for projection step is not implemented."));
    }

    // initialize solver data
    bool constexpr compute_performance_metrics = false;
    bool constexpr compute_eigenvalues         = false;
    bool const use_preconditioner =
      param.preconditioner_projection != PreconditionerProjection::None;

    typedef Krylov::KrylovSolver<ProjOperator, PreconditionerBase<Number>, VectorType> SolverType;

    // initialize solver
    if(has_velocity_dirichlet_normal_rows())
    {
      projection_operator_rows =
        std::make_shared<OperatorWithIdentityRows<ProjOperator, VectorType>>(
          *projection_operator, dirichlet_normal_dofs_u);
      if(use_preconditioner)
        preconditioner_projection_rows =
          std::make_shared<PreconditionerWithIdentityRows<Number>>(*preconditioner_projection,
                                                                   dirichlet_normal_dofs_u);

      projection_solver =
        std::make_shared<Krylov::KrylovSolver<OperatorWithIdentityRows<ProjOperator, VectorType>,
                                              PreconditionerBase<Number>,
                                              VectorType>>(*projection_operator_rows,
                                                           preconditioner_projection_rows.get(),
                                                           param.solver_data_projection,
                                                           use_preconditioner,
                                                           compute_performance_metrics,
                                                           compute_eigenvalues);
    }
    else if(velocity_operators_single != nullptr and
            velocity_operators_single->get_projection_operator() != nullptr)
    {
      if constexpr(std::is_same_v<Number, double>)
        projection_solver = std::make_shared<
          Krylov::KrylovSolverMixedPrecision<ProjOperator, ProjectionOperator<dim, float>>>(
          *projection_operator,
          *velocity_operators_single->get_projection_operator(),
          preconditioner_projection.get(),
          param.preconditioner_projection == PreconditionerProjection::InverseMassMatrix ?
            velocity_operators_single->get_inverse_mass_preconditioner() :
            nullptr,
          param.solver_data_projection,
          use_preconditioner);
    }
    else
    {
      projection_solver = std::make_shared<SolverType>(*projection_operator,
                                                       preconditioner_projection.get(),
                                                       param.solver_data_projection,
                                                       use_preconditioner,
                                                       compute_performance_metrics,
                                                       compute_eigenvalues);
    }
  }
}

template<int dim, typename Number>
Operators::DivergencePenaltyKernelData
SpatialOperatorBase<dim, Number>::get_divergence_penalty_kernel_data() const
{
  Operators::DivergencePenaltyKernelData data;
  data.type_penalty_parameter = param.type_penalty_parameter;
  data.viscosity              = param.viscosity;
  data.degree                 = param.degree_u;
  data.penalty_factor         = param.divergence_penalty_factor;

  return data;
}

template<int dim, typename Number>
Operators::ContinuityPenaltyKernelData
SpatialOperatorBase<dim, Number>::get_continuity_penalty_kernel_data() const
{
  Operators::ContinuityPenaltyKernelData data;
  data.type_penalty_parameter = param.type_penalty_parameter;
  data.which_components       = param.continuity_penalty_components;
  data.viscosity              = param.viscosity;
  data.degree                 = param.degree_u;
  data.penalty_factor         = param.continuity_penalty_factor;

  return data;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::initialize_velocity_operators_single()
{
  if constexpr(std::is_same_v<Number, double>)
  {
    if(param.device != Device::CPU)
      return;

    MomentumOperatorData<dim> const & momentum_data = momentum_operator.get_data();

    // The data of DirichletCached boundary conditions is only available for the operator in double
    // precision. It is needed if the linearized convective term uses the boundary values of the
    // velocity.
    bool const cached_data_needed =
      momentum_data.convective_problem and
      (momentum_data.convective_kernel_data.temporal_treatment ==
         TreatmentOfConvectiveTerm::Implicit or
       momentum_data.convective_kernel_data.consistent_with_nonlinear_operator) and
      not(momentum_data.bc->dirichlet_cached_bc.empty());
    bool const momentum_is_implemented =
      not(cached_data_needed or momentum_equation_contains_outlet_models());

    AssertThrow(momentum_is_implemented or param.is_coupled_solver() or
                  param.solver_data_momentum.mixed_precision != MixedPrecision::IterativeRefinement,
                dealii::ExcMessage(
                  "MixedPrecision::IterativeRefinement is not implemented for the momentum "
                  "equation with implicitly coupled reduced-order models and for an implicit "
                  "convective term with DirichletCached boundary conditions."));

    bool const momentum = param.iterative_refinement_momentum() and momentum_is_implemented;
    bool const projection =
      projection_operator != nullptr and param.iterative_refinement_projection();
    if(not(momentum or projection))
      return;

    auto const & quadrature_vector = matrix_free_data->get_quadrature_vector();

    velocity_operators_single = std::make_shared<VelocityOperatorsSinglePrecision<dim>>(
      *get_mapping(),
      dof_handler_u,
      constraint_u,
      quadrature_vector[get_quad_index_velocity_standard()],
      quadrature_vector[get_quad_index_velocity_linearized()],
      param.use_cell_based_face_loops,
      has_immersed_obstacle());

    if(momentum)
      velocity_operators_single->initialize_momentum_operator(momentum_data, *get_mapping());

    if(projection)
      velocity_operators_single->initialize_projection_operator(*projection_operator);

    velocity_operators_single->initialize_inverse_mass_preconditioner(
      param.inverse_mass_preconditioner);
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::setup_projection_solver_device()
{
  projection_operator_device =
    create_projection_operator_device(*projection_operator,
                                      param.iterative_refinement_projection());

  bool const preconditioner_on_device = param.preconditioner_device_projection == Device::GPU;

  if(param.preconditioner_projection == PreconditionerProjection::InverseMassMatrix)
  {
    if(preconditioner_on_device)
    {
      preconditioner_projection =
        create_inverse_mass_preconditioner_device(*matrix_free,
                                                  get_dof_index_velocity(),
                                                  get_quad_index_velocity_standard(),
                                                  param.iterative_refinement_projection());
    }
    else
    {
      InverseMassOperatorData<Number> inverse_mass_operator_data;
      inverse_mass_operator_data.dof_index  = get_dof_index_velocity();
      inverse_mass_operator_data.quad_index = get_quad_index_velocity_standard();
      inverse_mass_operator_data.parameters = param.inverse_mass_preconditioner;

      preconditioner_projection =
        std::make_shared<InverseMassPreconditioner<dim, dim, Number>>(*matrix_free,
                                                                      inverse_mass_operator_data);
    }
  }
  else if(param.preconditioner_projection == PreconditionerProjection::PointJacobi)
  {
    // As on the CPU, 'update_preconditioner = true' is needed for this preconditioner.
    if(preconditioner_on_device)
      preconditioner_projection =
        std::make_shared<Portable::JacobiPreconditioner<Number>>(projection_operator_device);
    else
      preconditioner_projection =
        std::make_shared<JacobiPreconditioner<ProjOperator>>(*projection_operator, false);
  }
  else
  {
    AssertThrow(param.preconditioner_projection == PreconditionerProjection::None,
                dealii::ExcMessage("The specified preconditioner is not implemented for Device = "
                                   "GPU."));
  }

  projection_solver = std::make_shared<Portable::KrylovSolver<ProjOperator, Number>>(
    *projection_operator,
    projection_operator_device,
    preconditioner_projection.get(),
    param.solver_data_projection,
    param.preconditioner_projection != PreconditionerProjection::None);
}

template<int dim, typename Number>
bool
SpatialOperatorBase<dim, Number>::unsteady_problem_has_to_be_solved() const
{
  return (this->param.solver_type == SolverType::Unsteady);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::update_projection_operator(VectorType const & velocity,
                                                             double const time_step_size) const
{
  AssertThrow(projection_operator.get() != 0,
              dealii::ExcMessage("Projection operator is not initialized."));

  // Update projection operator, i.e., the penalty parameters that depend on the velocity field
  // and the time step size
  projection_operator->update(velocity, time_step_size);

  if constexpr(std::is_same_v<Number, double>)
    if(velocity_operators_single != nullptr)
      velocity_operators_single->update_projection_operator(velocity, time_step_size);

  if(projection_operator_device != nullptr)
    projection_operator_device->set_update_needed(false /* geometry_has_changed */);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::apply_penalty_terms(VectorType &       dst,
                                                      VectorType const & src) const
{
  // The operator on the device contains the mass operator and the penalty terms multiplied by the
  // time step size.
  if(projection_operator_device != nullptr)
  {
    auto const & partitioner = projection_operator_device->get_group_partitioner();

    Portable::VectorDevice<Number> src_device, dst_device;
    projection_operator_device->initialize_dof_vector(src_device);
    projection_operator_device->initialize_dof_vector(dst_device);
    partitioner.copy_to_device(src_device, src);
    projection_operator_device->update_if_needed();
    projection_operator_device->vmult(dst_device, src_device);
    partitioner.copy_to_host(dst, dst_device);

    VectorType mass;
    mass.reinit(dst, true /* omit_zeroing_entries */);
    mass_operator.apply(mass, src);
    dst -= mass;
    dst *= static_cast<Number>(1.0 / projection_operator->get_time_step_size());
  }
  else
  {
    dst = 0.0;
    apply_penalty_terms_add(dst, src);
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::apply_penalty_terms_add(VectorType &       dst,
                                                          VectorType const & src) const
{
  if(param.use_divergence_penalty)
    div_penalty_operator.apply_add(dst, src);
  if(param.use_continuity_penalty)
    conti_penalty_operator.apply_add(dst, src);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::rhs_add_penalty_terms(VectorType & dst, double const time) const
{
  if(param.use_continuity_penalty and param.continuity_penalty_use_boundary_data)
    conti_penalty_operator.rhs_add(dst, time);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::rhs_add_projection_operator(VectorType & dst,
                                                              double const time) const
{
  projection_operator->set_time(time);
  projection_operator->rhs_add(dst);
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::solve_projection(VectorType &       dst,
                                                   VectorType const & src,
                                                   bool const &       update_preconditioner) const
{
  Assert(projection_solver.get() != 0,
         dealii::ExcMessage("Projection solver has not been initialized."));

  projection_solver->update_preconditioner(update_preconditioner);

  // initial guess for the identity rows, see
  // has_velocity_dirichlet_normal_rows()
  if(has_velocity_dirichlet_normal_rows())
    copy_identity_rows(dst, src, dirichlet_normal_dofs_u);

  unsigned int n_iter = projection_solver->solve(dst, src);

  return n_iter;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::local_interpolate_stress_bc_boundary_face(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &,
  Range const & face_range) const
{
  unsigned int const dof_index_u = this->get_dof_index_velocity();
  unsigned int const dof_index_p = this->get_dof_index_pressure();
  unsigned int const quad_index  = this->get_quad_index_velocity_nodal_points();

  FaceIntegratorU integrator_u(matrix_free, face_range, true, dof_index_u, quad_index);
  FaceIntegratorP integrator_p(matrix_free, face_range, true, dof_index_p, quad_index);

  for(unsigned int face = face_range.first; face < face_range.second; face++)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);

    BoundaryTypeU const boundary_type =
      this->boundary_descriptor->velocity->get_boundary_type(boundary_id);

    // a Dirichlet boundary for the fluid is a stress boundary for the structure
    if(boundary_type == BoundaryTypeU::DirichletCached)
    {
      integrator_u.reinit(face);
      integrator_u.gather_evaluate(*velocity_ptr, dealii::EvaluationFlags::gradients);

      integrator_p.reinit(face);
      integrator_p.gather_evaluate(*pressure_ptr, dealii::EvaluationFlags::values);

      for(unsigned int q = 0; q < integrator_u.n_q_points; ++q)
      {
        unsigned int const local_face_number = matrix_free.get_face_info(face).interior_face_no;

        unsigned int const index =
          integrator_u.get_shape_info().face_to_cell_index_nodal[local_face_number][q];

        // Compute traction vector based on unit *outward* normal.
        vector const normal = integrator_u.normal_vector(q);
        tensor const grad_u = integrator_u.get_gradient(q);
        scalar const p      = integrator_p.get_value(q);

        scalar const viscosity = get_viscosity_boundary_face(face, q);

        // Incompressible flow solver is formulated in terms of kinematic viscosity and kinematic
        // pressure, hence multiply by density to get true traction in N/m^2.
        vector const traction =
          param.density * (viscosity * ((grad_u + transpose(grad_u)) * normal) - p * normal);

        integrator_u.submit_dof_value(traction, index);
      }

      integrator_u.set_dof_values(dst);
    }
    else
    {
      AssertThrow(boundary_type == BoundaryTypeU::Dirichlet or
                    boundary_type == BoundaryTypeU::Neumann or
                    boundary_type == BoundaryTypeU::Symmetry,
                  dealii::ExcMessage("BoundaryTypeU not implemented."));
    }
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::distribute_constraint_u(VectorType & velocity) const
{
  if(param.spatial_discretization == SpatialDiscretization::HDIV)
  {
    constraint_u.distribute(velocity);
  }
  else if(param.spatial_discretization == SpatialDiscretization::L2)
  {
    // Do nothing
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented."));
  }
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::project_velocity_dirichlet_normal_values(double const time) const
{
  if(time == dirichlet_normal_values_time)
    return;

  // L2 projection of g * n onto the normal traces of the shape functions on
  // each Dirichlet boundary face. Note that
  // dealii::VectorTools::project_boundary_values_div_conforming() only
  // computes the moments (g * n, phi_i * n) without inverting the face mass
  // matrix, which are not the DoF values of FE_RaviartThomasNodal.
  dealii::FiniteElement<dim> const & fe = dof_handler_u.get_fe();
  dealii::Quadrature<dim - 1> const  quadrature =
    fe.reference_cell().face_reference_cell(0).get_gauss_type_quadrature(fe.degree + 1);
  dealii::FEFaceValues<dim>                fe_face_values(*get_mapping(),
                                           fe,
                                           quadrature,
                                           dealii::update_values | dealii::update_normal_vectors |
                                             dealii::update_quadrature_points |
                                             dealii::update_JxW_values);
  dealii::FEValuesExtractors::Vector const velocity(0);

  unsigned int const                  n_face_dofs = fe.n_dofs_per_face();
  dealii::FullMatrix<double>          face_mass(n_face_dofs, n_face_dofs);
  dealii::Vector<double>              face_rhs(n_face_dofs), face_values(n_face_dofs);
  std::vector<unsigned int>           cell_index(n_face_dofs);
  std::vector<double>                 phi_n(n_face_dofs);
  std::vector<dealii::Vector<double>> g_values(quadrature.size(), dealii::Vector<double>(dim));
  std::vector<dealii::types::global_dof_index> dof_indices(fe.n_dofs_per_cell());

  dirichlet_normal_values_u.assign(dirichlet_normal_dofs_u.size(), 0.0);

  for(auto const & cell : dof_handler_u.active_cell_iterators())
  {
    if(not(cell->is_locally_owned() and cell->at_boundary()))
      continue;

    for(unsigned int const face : cell->face_indices())
    {
      if(not cell->face(face)->at_boundary())
        continue;

      auto const bc =
        boundary_descriptor->velocity->dirichlet_bc.find(cell->face(face)->boundary_id());
      if(bc == boundary_descriptor->velocity->dirichlet_bc.end())
        continue;

      fe_face_values.reinit(cell, face);
      bc->second->set_time(time);
      bc->second->vector_value_list(fe_face_values.get_quadrature_points(), g_values);
      cell->get_dof_indices(dof_indices);

      for(unsigned int i = 0; i < n_face_dofs; ++i)
        cell_index[i] = fe.face_to_cell_index(i, face, cell->combined_face_orientation(face));

      face_mass = 0.0;
      face_rhs  = 0.0;
      for(unsigned int q = 0; q < quadrature.size(); ++q)
      {
        dealii::Tensor<1, dim> const normal = fe_face_values.normal_vector(q);

        double g_n = 0.0;
        for(unsigned int d = 0; d < dim; ++d)
          g_n += g_values[q](d) * normal[d];

        for(unsigned int i = 0; i < n_face_dofs; ++i)
          phi_n[i] = fe_face_values[velocity].value(cell_index[i], q) * normal;

        for(unsigned int i = 0; i < n_face_dofs; ++i)
        {
          face_rhs(i) += g_n * phi_n[i] * fe_face_values.JxW(q);
          for(unsigned int j = 0; j < n_face_dofs; ++j)
            face_mass(i, j) += phi_n[i] * phi_n[j] * fe_face_values.JxW(q);
        }
      }

      face_mass.gauss_jordan();
      face_mass.vmult(face_values, face_rhs);

      for(unsigned int i = 0; i < n_face_dofs; ++i)
      {
        auto const it = std::lower_bound(dirichlet_normal_dofs_u.begin(),
                                         dirichlet_normal_dofs_u.end(),
                                         dof_indices[cell_index[i]]);
        if(it != dirichlet_normal_dofs_u.end() and *it == dof_indices[cell_index[i]])
          dirichlet_normal_values_u[it - dirichlet_normal_dofs_u.begin()] = face_values(i);
      }
    }
  }

  dirichlet_normal_values_time = time;
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::set_velocity_dirichlet_normal_values(VectorType & velocity,
                                                                       double const time) const
{
  // The same condition on all processes, see update_ghost_values() below.
  if(param.spatial_discretization != SpatialDiscretization::HDIV or
     boundary_descriptor->velocity->dirichlet_bc.empty())
    return;

  project_velocity_dirichlet_normal_values(time);

  for(unsigned int i = 0; i < dirichlet_normal_dofs_u.size(); ++i)
    velocity(dirichlet_normal_dofs_u[i]) = dirichlet_normal_values_u[i];

  // These DoFs might be ghosts on other processes, since face integrals read
  // the DoFs of the neighboring cell.
  if(velocity.has_ghost_elements())
    velocity.update_ghost_values();
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::copy_velocity_dirichlet_normal_values(
  VectorType &       dst,
  VectorType const & src) const
{
  // The same condition on all processes, see update_ghost_values() below.
  if(param.spatial_discretization != SpatialDiscretization::HDIV or
     boundary_descriptor->velocity->dirichlet_bc.empty())
    return;

  for(auto const dof : dirichlet_normal_dofs_u)
    dst(dof) = src(dof);

  // These DoFs might be ghosts on other processes, since face integrals read
  // the DoFs of the neighboring cell.
  if(dst.has_ghost_elements())
    dst.update_ghost_values();
}

template<int dim, typename Number>
bool
SpatialOperatorBase<dim, Number>::has_velocity_dirichlet_normal_rows() const
{
  return param.spatial_discretization == SpatialDiscretization::HDIV and
         not boundary_descriptor->velocity->dirichlet_bc.empty();
}

template<int dim, typename Number>
std::vector<dealii::types::global_dof_index> const &
SpatialOperatorBase<dim, Number>::get_velocity_dirichlet_normal_dofs() const
{
  return dirichlet_normal_dofs_u;
}

template<int dim, typename Number>
unsigned int
SpatialOperatorBase<dim, Number>::apply_inverse_mass_operator_dirichlet_normal(
  VectorType &       dst,
  VectorType const & src) const
{
  if(inverse_mass_immersed_obstacle != nullptr)
    return inverse_mass_immersed_obstacle->apply(dst, src);

  if(not has_velocity_dirichlet_normal_rows())
    return apply_inverse_mass_operator(dst, src);

  // the initial guess holds the values of the identity rows, which requires
  // distinct dst and src vectors
  VectorType rhs;
  if(&dst == &src)
  {
    rhs = src;
    return apply_inverse_mass_operator_dirichlet_normal(dst, rhs);
  }

  dst = 0.0;
  copy_identity_rows(dst, src, dirichlet_normal_dofs_u);

  return mass_solver_rows->solve(dst, src);
}

template<int dim, typename Number>
void
SpatialOperatorBase<dim, Number>::zero_velocity_dirichlet_normal_values(VectorType & velocity) const
{
  // The same condition on all processes, see update_ghost_values() below.
  if(param.spatial_discretization != SpatialDiscretization::HDIV or
     boundary_descriptor->velocity->dirichlet_bc.empty())
    return;

  for(auto const dof : dirichlet_normal_dofs_u)
    velocity(dof) = 0.0;

  if(velocity.has_ghost_elements())
    velocity.update_ghost_values();
}

template class SpatialOperatorBase<2, float>;
template class SpatialOperatorBase<3, float>;

template class SpatialOperatorBase<2, double>;
template class SpatialOperatorBase<3, double>;

} // namespace IncNS
} // namespace ExaDG
