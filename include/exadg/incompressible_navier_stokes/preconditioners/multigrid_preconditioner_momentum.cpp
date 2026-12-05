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

#include <exadg/incompressible_navier_stokes/preconditioners/multigrid_preconditioner_momentum.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/quadrature.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
MultigridPreconditioner<dim, Number>::MultigridPreconditioner(MPI_Comm const & comm)
  : Base(comm),
    pde_operator(nullptr),
    mg_operator_type(MultigridOperatorType::ReactionDiffusion),
    mesh_is_moving(false),
    use_reduced_coarse_pressure(false),
    has_penalty_velocity(false)
{
  constraint_p_empty.close();
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::initialize(
  MultigridData const &                                 mg_data,
  std::shared_ptr<Grid<dim> const>                      grid,
  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
  dealii::FiniteElement<dim> const &                    fe,
  PDEOperator const &                                   pde_operator,
  MultigridOperatorType const &                         mg_operator_type,
  bool const                                            grad_div_problem,
  bool const                                            mesh_is_moving,
  Map_DBC const &                                       dirichlet_bc,
  Map_DBC_ComponentMask const &                         dirichlet_bc_component_mask,
  MomentumMultigridAugmentationData<dim> const &        augmentation_data_in,
  MomentumMultigridPenaltyData<dim> const &             penalty_data)
{
  this->pde_operator = &pde_operator;

  this->mg_operator_type = mg_operator_type;

  this->mesh_is_moving = mesh_is_moving;

  this->augmentation_data = augmentation_data_in;

  data = this->pde_operator->get_data();

  // When solving the reaction-convection-diffusion problem, it might be possible
  // that one wants to apply the multigrid preconditioner only to the reaction-diffusion
  // operator (which is symmetric, Chebyshev smoother, etc.) instead of the non-symmetric
  // reaction-convection-diffusion operator. Accordingly, we have to reset which
  // operators should be "active" for the multigrid preconditioner, independently of
  // the actual equation type that is solved.
  AssertThrow(this->mg_operator_type != MultigridOperatorType::Undefined,
              dealii::ExcMessage("Invalid parameter mg_operator_type."));

  if(this->mg_operator_type == MultigridOperatorType::ReactionDiffusion)
  {
    // deactivate convective term for multigrid preconditioner
    data.convective_problem = false;
  }
  else if(this->mg_operator_type == MultigridOperatorType::ReactionConvectionDiffusion)
  {
    AssertThrow(data.convective_problem == true, dealii::ExcMessage("Invalid parameter."));
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented."));
  }

  data.grad_div_problem = grad_div_problem;

  if(penalty_data.use_divergence_penalty or penalty_data.use_continuity_penalty)
  {
    data.divergence_penalty_problem           = penalty_data.use_divergence_penalty;
    data.continuity_penalty_problem           = penalty_data.use_continuity_penalty;
    data.continuity_penalty_use_boundary_data = penalty_data.continuity_penalty_use_boundary_data;
    data.divergence_penalty_kernel_data       = penalty_data.divergence_penalty_kernel_data;
    data.continuity_penalty_kernel_data       = penalty_data.continuity_penalty_kernel_data;
  }

  // The data of DirichletCached boundary conditions is only available at the
  // quadrature points of the fine-level operator. Hence, the multigrid levels
  // treat these boundaries as homogeneous Dirichlet boundaries, as for the
  // constraints. This only affects the linearized convective term, which
  // evaluates the boundary data for the linearization velocity.
  if(not data.bc->dirichlet_cached_bc.empty())
  {
    auto bc_levels = std::make_shared<BoundaryDescriptorU<dim>>(*data.bc);
    for(auto const boundary_id : bc_levels->dirichlet_cached_bc)
      bc_levels->dirichlet_bc.emplace(boundary_id,
                                      std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim));
    bc_levels->dirichlet_cached_bc.clear();
    data.bc = bc_levels;
  }

  MultigridData mg_data_used = mg_data;
  use_reduced_coarse_pressure =
    mg_data_used.involves_h_transfer() or
    (mg_data_used.coarse_problem.preconditioner == MultigridCoarseGridPreconditioner::VertexPatch);
  if(augmentation_data.is_active)
  {
    augmentation_data.divergence_data.bc = data.bc;
    if(mg_data_used.smoother_data.vertex_patch.lu_precision == VertexPatchLUPrecision::Auto)
      mg_data_used.smoother_data.vertex_patch.lu_precision = VertexPatchLUPrecision::Double;
  }

  Base::initialize(mg_data_used,
                   grid,
                   multigrid_mappings,
                   fe,
                   false /*operator_is_singular*/,
                   dirichlet_bc,
                   dirichlet_bc_component_mask,
                   false /*initialize_preconditioners*/);
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::set_penalty_velocity(VectorType const & velocity)
{
  penalty_velocity     = velocity;
  has_penalty_velocity = true;
}


template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::update()
{
  // Update matrix-free objects and operators
  if(mesh_is_moving)
  {
    this->initialize_mapping();

    this->update_matrix_free_objects();

    this->for_all_levels(
      [&](unsigned int const level) { this->get_operator(level)->update_after_grid_motion(); });
  }

  if(data.unsteady_problem)
  {
    this->for_all_levels([&](unsigned int const level) {
      // The operator also depends on the time. This is due to the fact that the linearized
      // convective term does not only depend on the linearized velocity field but also on Dirichlet
      // boundary data which itself depends on the current time.
      this->get_operator(level)->set_time(pde_operator->get_time());
      // In case of adaptive time stepping, the scaling factor of the time derivative term changes
      // over time.
      this->get_operator(level)->set_scaling_factor_mass_operator(
        pde_operator->get_scaling_factor_mass_operator());
    });
  }

  // Update data storage of nonlinear convective and viscous terms if needed.
  bool const update_convective_data =
    mg_operator_type == MultigridOperatorType::ReactionConvectionDiffusion;
  bool const update_viscous_data =
    data.viscous_problem and data.viscous_kernel_data.viscosity_is_variable;
  if(update_convective_data or update_viscous_data)
  {
    VectorType const & vector_linearization = pde_operator->get_velocity();
    unsigned int const finest_level         = this->get_number_of_levels() - 1;

    // Initialize on the finest MG level's own MatrixFree partitioner so that
    // level-specific ghost sets (e.g., hold_all_faces_to_owned_cells = true on
    // augmented levels) match when updating convection and variable viscosity.
    VectorTypeMG vel_fine_level;
    this->get_operator(finest_level)->initialize_dof_vector(vel_fine_level);
    AssertDimension(vel_fine_level.locally_owned_size(), vector_linearization.locally_owned_size());
    for(unsigned int i = 0; i < vel_fine_level.locally_owned_size(); ++i)
      vel_fine_level.local_element(i) =
        static_cast<MultigridNumber>(vector_linearization.local_element(i));

    // copy velocity to finest level
    this->get_operator(finest_level)->set_velocity_copy(vel_fine_level);

    // update variable viscosity on finest level
    if(update_viscous_data)
    {
      this->get_operator(finest_level)->update_viscosity(vel_fine_level);
    }

    // interpolate velocity from fine to coarse level and update data
    this->transfer_from_fine_to_coarse_levels(
      [&](unsigned int const fine_level, unsigned int const coarse_level) {
        auto const & vector_fine_level = this->get_operator(fine_level)->get_velocity();
        VectorTypeMG vector_coarse_transfer;
        this->get_operator(coarse_level)->initialize_dof_vector(vector_coarse_transfer);
        this->transfers->interpolate(fine_level, vector_coarse_transfer, vector_fine_level);

        // Re-pack locally owned values onto the coarse operator's own MatrixFree
        // partitioner so ghost sets (e.g., hold_all_faces_to_owned_cells = true on
        // augmented levels) match when updating convection and variable viscosity.
        VectorTypeMG vector_coarse_level;
        this->get_operator(coarse_level)->initialize_dof_vector(vector_coarse_level);
        vector_coarse_level.copy_locally_owned_data_from(vector_coarse_transfer);

        // set velocity vector
        this->get_operator(coarse_level)->set_velocity_copy(vector_coarse_level);

        // update variable viscosity
        if(update_viscous_data)
        {
          this->get_operator(coarse_level)->update_viscosity(vector_coarse_level);
        }
      });
  }

  bool const update_penalty_data =
    data.divergence_penalty_problem or data.continuity_penalty_problem;
  if(update_penalty_data)
  {
    VectorType         zero_velocity;
    VectorType const * vel_ptr = nullptr;
    if(has_penalty_velocity)
    {
      vel_ptr = &penalty_velocity;
    }
    else if(data.convective_problem)
    {
      vel_ptr = &pde_operator->get_velocity();
    }
    else
    {
      pde_operator->initialize_dof_vector(zero_velocity);
      vel_ptr = &zero_velocity;
    }

    unsigned int const finest_level = this->get_number_of_levels() - 1;
    VectorTypeMG       vel_fine_level;
    this->get_operator(finest_level)->initialize_dof_vector(vel_fine_level);
    AssertDimension(vel_fine_level.locally_owned_size(), vel_ptr->locally_owned_size());
    for(unsigned int i = 0; i < vel_fine_level.locally_owned_size(); ++i)
      vel_fine_level.local_element(i) = static_cast<MultigridNumber>(vel_ptr->local_element(i));

    this->get_operator(finest_level)->update_penalty_parameters(vel_fine_level);

    VectorTypeMG vel_coarse_level;
    this->transfer_from_fine_to_coarse_levels(
      [&](unsigned int const fine_level, unsigned int const coarse_level) {
        this->get_operator(coarse_level)->initialize_dof_vector(vel_coarse_level);
        this->transfers->interpolate(fine_level, vel_coarse_level, vel_fine_level);

        this->get_operator(coarse_level)->update_penalty_parameters(vel_coarse_level);

        this->get_operator(coarse_level)->initialize_dof_vector(vel_fine_level);
        vel_fine_level.copy_locally_owned_data_from(vel_coarse_level);
      });
  }

  // In case the operators have been updated, we also need to update the smoothers and the coarse
  // grid solver. This is generic functionality implemented in the base class.
  if(mesh_is_moving or data.unsteady_problem or update_convective_data or update_viscous_data or
     update_penalty_data or this->update_needed)
  {
    this->update_smoothers();
    this->update_coarse_solver();
  }

  this->update_needed = false;
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::fill_matrix_free_data(
  MatrixFreeData<dim, MultigridNumber> & matrix_free_data,
  unsigned int const                     level,
  unsigned int const                     dealii_tria_level)
{
  matrix_free_data.data.mg_level = dealii_tria_level;

  if(data.unsteady_problem)
    matrix_free_data.append_mapping_flags(MassKernel<dim, Number>::get_mapping_flags());
  // Continuous levels (`cphMG`) do not evaluate face integrals, as for the
  // `ViscousKernel` below.
  if(data.convective_problem)
    matrix_free_data.append_mapping_flags(
      Operators::ConvectiveKernel<dim, Number>::get_mapping_flags(this->level_info[level].is_dg(),
                                                                  this->level_info[level].is_dg()));
  if(data.viscous_problem)
  {
    matrix_free_data.append_mapping_flags(
      Operators::ViscousKernel<dim, Number>::get_mapping_flags(this->level_info[level].is_dg(),
                                                               this->level_info[level].is_dg()));
    if(data.prescribed_viscosity_function)
    {
      MappingFlags flags_visc;
      flags_visc.cells = dealii::update_quadrature_points;
      if(this->level_info[level].is_dg())
        flags_visc.inner_faces = dealii::update_quadrature_points;
      matrix_free_data.append_mapping_flags(flags_visc);
    }
  }
  if(data.grad_div_problem)
    matrix_free_data.append_mapping_flags(
      Operators::GradDivKernel<dim, Number>::get_mapping_flags());
  if(data.divergence_penalty_problem)
    matrix_free_data.append_mapping_flags(
      Operators::DivergencePenaltyKernel<dim, Number>::get_mapping_flags());
  if(data.continuity_penalty_problem and this->level_info[level].is_dg())
    matrix_free_data.append_mapping_flags(
      Operators::ContinuityPenaltyKernel<dim, Number>::get_mapping_flags());
  if(augmentation_data.is_active)
  {
    matrix_free_data.data.hold_all_faces_to_owned_cells = true;
    matrix_free_data.append_mapping_flags(MassKernel<dim, Number>::get_mapping_flags());
    matrix_free_data.append_mapping_flags(
      Operators::DivergenceKernel<dim, Number>::get_mapping_flags());
    matrix_free_data.append_mapping_flags(
      Operators::GradientKernel<dim, Number>::get_mapping_flags());
  }

  if(data.use_cell_based_face_loops and this->level_info[level].is_dg())
  {
    auto tria = &this->dof_handlers[level]->get_triangulation();
    Categorization::do_cell_based_loops(*tria, matrix_free_data.data, dealii_tria_level);
  }

  matrix_free_data.insert_dof_handler(&(*this->dof_handlers[level]), "std_dof_handler");
  matrix_free_data.insert_constraint(&(*this->constraints[level]), "std_dof_handler");

  ElementType const element_type = get_element_type(*this->grid->triangulation);
  unsigned int      n_q_std      = this->level_info[level].degree() + 1;
  if(augmentation_data.is_active and augmentation_data.use_variable_viscosity_weighting)
  {
    unsigned int const fine_degree_p  = augmentation_data.dof_handler_p->get_fe().degree;
    unsigned int const level_degree_u = this->level_info[level].degree();
    bool const is_fine_h = (this->level_info[level].h_level() == this->level_info.back().h_level());
    bool const reduce_p  = (not is_fine_h) or use_reduced_coarse_pressure;
    unsigned int const level_degree_p =
      reduce_p ? std::min(level_degree_u, fine_degree_p) : fine_degree_p;
    n_q_std = std::max(level_degree_u, level_degree_p) + 1;
  }
  std::shared_ptr<dealii::Quadrature<dim>> quadrature =
    create_quadrature<dim>(element_type, n_q_std);
  matrix_free_data.insert_quadrature(*quadrature, "std_quadrature");

  if(augmentation_data.is_active)
  {
    AssertThrow(augmentation_data.dof_handler_p != nullptr,
                dealii::ExcMessage("Pressure DoFHandler is nullptr in augmentation_data."));
    AssertThrow(dealii_tria_level == dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("AugmentedMomentumOperator on h-coarsened levels requires "
                                   "Grid::coarse_triangulations (global coarsening)."));

    unsigned int const n_levels = this->get_number_of_levels();
    if(dof_handlers_p.max_level() != n_levels - 1 or dof_handlers_p.min_level() != 0)
      dof_handlers_p.resize(0, n_levels - 1);

    unsigned int const fine_degree_p  = augmentation_data.dof_handler_p->get_fe().degree;
    unsigned int const level_degree_u = this->level_info[level].degree();
    bool const is_fine_h = (this->level_info[level].h_level() == this->level_info.back().h_level());
    bool const reduce_p  = (not is_fine_h) or use_reduced_coarse_pressure;
    unsigned int const level_degree_p =
      reduce_p ? std::min(level_degree_u, fine_degree_p) : fine_degree_p;

    dealii::DoFHandler<dim> const * dh_p_ptr = nullptr;
    if(is_fine_h and level_degree_p == fine_degree_p)
    {
      dh_p_ptr = augmentation_data.dof_handler_p;
    }
    else
    {
      if(dof_handlers_p[level] == nullptr)
      {
        auto fe_p = create_finite_element<dim>(element_type,
                                               true /*is_dg*/,
                                               1 /*n_components*/,
                                               level_degree_p);
        auto dh_p =
          std::make_shared<dealii::DoFHandler<dim>>(this->dof_handlers[level]->get_triangulation());
        dh_p->distribute_dofs(*fe_p);
        dof_handlers_p[level] = dh_p;
      }
      dh_p_ptr = dof_handlers_p[level].get();
    }

    matrix_free_data.insert_dof_handler(dh_p_ptr, "augmentation_pressure");
    matrix_free_data.insert_constraint(&constraint_p_empty, "augmentation_pressure");

    unsigned int const n_q_u = (is_fine_h and level_degree_p == fine_degree_p) ?
                                 augmentation_data.n_q_points_1d_velocity :
                                 std::max(level_degree_u, level_degree_p) + 1;
    unsigned int const n_q_p = (is_fine_h and level_degree_p == fine_degree_p) ?
                                 augmentation_data.n_q_points_1d_pressure :
                                 level_degree_p + 1;

    std::shared_ptr<dealii::Quadrature<dim>> quad_aug_u =
      create_quadrature<dim>(element_type, n_q_u);
    matrix_free_data.insert_quadrature(*quad_aug_u, "augmentation_quadrature_velocity");

    std::shared_ptr<dealii::Quadrature<dim>> quad_aug_p =
      create_quadrature<dim>(element_type, n_q_p);
    matrix_free_data.insert_quadrature(*quad_aug_p, "augmentation_quadrature_pressure");
  }
}

template<int dim, typename Number>
std::shared_ptr<
  MultigridOperatorBase<dim, typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
MultigridPreconditioner<dim, Number>::initialize_operator(
  unsigned int const level,
  bool const         use_matrix_based_operator_level,
  bool const         assemble_matrix)
{
  (void)assemble_matrix;
  AssertThrow(use_matrix_based_operator_level == false,
              dealii::ExcMessage("Matrix-based implementation not supported."));

  data.dof_index  = this->matrix_free_data_objects[level]->get_dof_index("std_dof_handler");
  data.quad_index = this->matrix_free_data_objects[level]->get_quad_index("std_quadrature");

  // the choice matrix-free vs. matrix-based might be different from what we do on the fine level
  data.use_matrix_based_operator_level = use_matrix_based_operator_level;

  std::shared_ptr<PDEOperatorMG> pde_operator_level;
  if(augmentation_data.is_active)
  {
    AugmentedMomentumOperatorData<dim> aug_op_data;
    aug_op_data.dof_index_pressure =
      this->matrix_free_data_objects[level]->get_dof_index("augmentation_pressure");
    aug_op_data.quad_index_velocity =
      this->matrix_free_data_objects[level]->get_quad_index("augmentation_quadrature_velocity");
    aug_op_data.quad_index_pressure =
      this->matrix_free_data_objects[level]->get_quad_index("augmentation_quadrature_pressure");
    aug_op_data.gamma = augmentation_data.gamma;
    aug_op_data.use_variable_viscosity_weighting =
      augmentation_data.use_variable_viscosity_weighting;
    aug_op_data.inverse_mass_parameters = augmentation_data.inverse_mass_parameters;
    aug_op_data.divergence_data         = augmentation_data.divergence_data;
    aug_op_data.gradient_data           = augmentation_data.gradient_data;

    auto augmented_operator = std::make_shared<AugmentedMomentumOperator<dim, MultigridNumber>>();
    augmented_operator->initialize(*this->matrix_free_objects[level],
                                   *this->constraints[level],
                                   data,
                                   aug_op_data,
                                   this->get_mapping(this->level_info[level].h_level()));
    pde_operator_level = augmented_operator;
  }
  else
  {
    pde_operator_level = std::make_shared<PDEOperatorMG>();
    pde_operator_level->initialize(*this->matrix_free_objects[level],
                                   *this->constraints[level],
                                   data,
                                   this->get_mapping(this->level_info[level].h_level()));
  }

  // The operator also depends on the time. This is due to the fact that the linearized
  // convective term does not only depend on the linearized velocity field but also on Dirichlet
  // boundary data which itself depends on the current time.
  pde_operator_level->set_time(pde_operator->get_time());
  // make sure that scaling factor of time derivative term has been set before the smoothers are
  // initialized
  pde_operator_level->set_scaling_factor_mass_operator(
    pde_operator->get_scaling_factor_mass_operator());

  // initialize MGOperator which is a wrapper around the PDEOperatorMG
  std::shared_ptr<MGOperator> mg_operator(new MGOperator(pde_operator_level));

  return mg_operator;
}

template<int dim, typename Number>
std::shared_ptr<
  MomentumOperator<dim, typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
MultigridPreconditioner<dim, Number>::get_operator(unsigned int level)
{
  std::shared_ptr<MGOperator> mg_operator =
    std::dynamic_pointer_cast<MGOperator>(this->operators[level]);

  return mg_operator->get_pde_operator();
}

template class MultigridPreconditioner<2, float>;
template class MultigridPreconditioner<3, float>;

template class MultigridPreconditioner<2, double>;
template class MultigridPreconditioner<3, double>;

} // namespace IncNS
} // namespace ExaDG
