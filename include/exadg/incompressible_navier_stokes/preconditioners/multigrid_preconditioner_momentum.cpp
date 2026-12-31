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

#include <exadg/incompressible_navier_stokes/device/augmented_momentum_operator.h>
#include <exadg/incompressible_navier_stokes/device/velocity_operators.h>
#include <exadg/incompressible_navier_stokes/preconditioners/multigrid_preconditioner_momentum.h>
#include <exadg/matrix_free/n_q_points.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/quadrature.h>
#include <exadg/solvers_and_preconditioners/portable/augmented_operator.h>

// C/C++
#include <functional>
#include <memory>

namespace ExaDG
{
namespace IncNS
{
namespace
{
/*
 * Transfer with the corrections of GradDivTransferCorrection, on the CPU or on
 * the device. G is the augmentation and M the smoother of the fine level:
 * (I - M G) is applied after the prolongation, and (I - G M) before the
 * restriction.
 */
template<typename VectorType>
class DivergenceCorrectedTransfer : public MultigridTransferBase<VectorType>
{
public:
  struct Level
  {
    // dst = G src, or empty if this level is not corrected
    std::function<void(VectorType &, VectorType const &)> apply_augmentation;
    std::function<void(VectorType &)>                     initialize_vector;
    std::shared_ptr<SmootherBase<VectorType>>             smoother;
  };

  DivergenceCorrectedTransfer(std::shared_ptr<MultigridTransferBase<VectorType>> const & transfer,
                              dealii::MGLevelObject<Level> const &                       levels,
                              bool const         correct_restriction,
                              unsigned int const n_iterations)
    : transfer(transfer),
      levels(levels),
      correct_restriction(correct_restriction),
      n_iterations(n_iterations),
      u(levels.min_level(), levels.max_level()),
      augmentation(levels.min_level(), levels.max_level()),
      correction(levels.min_level(), levels.max_level())
  {
    for(unsigned int l = levels.min_level(); l <= levels.max_level(); ++l)
      if(levels[l].apply_augmentation)
        for(auto * vector : {&u[l], &augmentation[l], &correction[l]})
          levels[l].initialize_vector(*vector);
  }

  void
  interpolate(unsigned int const level, VectorType & dst, VectorType const & src) const final
  {
    transfer->interpolate(level, dst, src);
  }

  void
  restrict_and_add(unsigned int const level, VectorType & dst, VectorType const & src) const final
  {
    if(not levels[level].apply_augmentation or not correct_restriction)
    {
      transfer->restrict_and_add(level, dst, src);
      return;
    }

    levels[level].smoother->vmult_n(correction[level], src, n_iterations);
    levels[level].apply_augmentation(augmentation[level], correction[level]);
    augmentation[level].sadd(-1.0, 1.0, src);
    transfer->restrict_and_add(level, dst, augmentation[level]);
  }

  void
  prolongate_and_add(unsigned int const level, VectorType & dst, VectorType const & src) const final
  {
    if(not levels[level].apply_augmentation)
    {
      transfer->prolongate_and_add(level, dst, src);
      return;
    }

    u[level] = 0.0;
    transfer->prolongate_and_add(level, u[level], src);

    levels[level].apply_augmentation(augmentation[level], u[level]);
    levels[level].smoother->vmult_n(correction[level], augmentation[level], n_iterations);
    dst.add(1.0, u[level], -1.0, correction[level]);
  }

private:
  std::shared_ptr<MultigridTransferBase<VectorType>> transfer;
  dealii::MGLevelObject<Level>                       levels;

  bool const         correct_restriction;
  unsigned int const n_iterations;

  mutable dealii::MGLevelObject<VectorType> u, augmentation, correction;
};
} // namespace

template<int dim, typename Number>
MultigridPreconditioner<dim, Number>::MultigridPreconditioner(MPI_Comm const & comm)
  : Base(comm),
    pde_operator(nullptr),
    mg_operator_type(MultigridOperatorType::ReactionDiffusion),
    mesh_is_moving(false),
    scaling_factor_mass(0.0),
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

  bool const update_obstacle_data =
    data.immersed_obstacle != nullptr and data.immersed_obstacle->is_time_dependent();
  if(update_obstacle_data)
  {
    this->for_all_levels([&](unsigned int const level) {
      this->get_operator(level)->update_immersed_obstacle(
        pde_operator->get_immersed_obstacle_kernel()->get_time());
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

    // The coarse problem is solved on the CPU, which also computes the inverse mass matrices of the
    // augmentation.
    auto const viscosity_is_needed_on_cpu = [&](unsigned int const level) {
      return update_viscous_data and
             (not(this->is_implemented_on_device()) or level == 0 or
              (augmentation_data.is_active and
               augmentation_data.use_variable_viscosity_weighting) or
              not(viscosity_is_computed_on_device(*this->get_operator(level))));
    };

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
    if(viscosity_is_needed_on_cpu(finest_level))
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
        if(viscosity_is_needed_on_cpu(coarse_level))
        {
          this->get_operator(coarse_level)->update_viscosity(vector_coarse_level);
        }
      });
  }

  // ALE: the convective term depends on the grid velocity, which the operators
  // on the multigrid levels need as well
  if(update_convective_data and data.convective_kernel_data.ale)
  {
    VectorType const & grid_velocity = pde_operator->get_grid_velocity();
    unsigned int const finest_level  = this->get_number_of_levels() - 1;

    VectorTypeMG grid_velocity_fine_level;
    this->get_operator(finest_level)->initialize_dof_vector(grid_velocity_fine_level);
    AssertDimension(grid_velocity_fine_level.locally_owned_size(),
                    grid_velocity.locally_owned_size());
    for(unsigned int i = 0; i < grid_velocity_fine_level.locally_owned_size(); ++i)
      grid_velocity_fine_level.local_element(i) =
        static_cast<MultigridNumber>(grid_velocity.local_element(i));

    this->get_operator(finest_level)->set_grid_velocity_copy(grid_velocity_fine_level);

    this->transfer_from_fine_to_coarse_levels(
      [&](unsigned int const fine_level, unsigned int const coarse_level) {
        VectorTypeMG vector_coarse_transfer;
        this->get_operator(coarse_level)->initialize_dof_vector(vector_coarse_transfer);
        this->transfers->interpolate(fine_level,
                                     vector_coarse_transfer,
                                     this->get_operator(fine_level)->get_grid_velocity());

        VectorTypeMG vector_coarse_level;
        this->get_operator(coarse_level)->initialize_dof_vector(vector_coarse_level);
        vector_coarse_level.copy_locally_owned_data_from(vector_coarse_transfer);

        this->get_operator(coarse_level)->set_grid_velocity_copy(vector_coarse_level);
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

  // The operators do not change if only the time has changed.
  bool const update_mass_data =
    data.unsteady_problem and
    scaling_factor_mass != pde_operator->get_scaling_factor_mass_operator();
  scaling_factor_mass = pde_operator->get_scaling_factor_mass_operator();

  // In case the operators have been updated, we also need to update the smoothers and the coarse
  // grid solver. This is generic functionality implemented in the base class.
  if(mesh_is_moving or update_mass_data or update_convective_data or update_viscous_data or
     update_penalty_data or update_obstacle_data or this->update_needed)
  {
    this->update_smoothers(mesh_is_moving);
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
  if(data.immersed_obstacle != nullptr)
    matrix_free_data.append_mapping_flags(
      Operators::ImmersedObstacleKernel<dim, Number>::get_mapping_flags());
  if(data.grad_div_problem)
  {
    MappingFlags flags_grad_div = Operators::GradDivKernel<dim, Number>::get_mapping_flags();
    if(not this->level_info[level].is_dg())
    {
      flags_grad_div.inner_faces    = dealii::update_default;
      flags_grad_div.boundary_faces = dealii::update_default;
    }
    matrix_free_data.append_mapping_flags(flags_grad_div);
  }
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
  std::shared_ptr<dealii::hp::QCollection<dim>> quadrature =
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
        distribute_dofs(*dh_p, *fe_p);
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

    std::shared_ptr<dealii::hp::QCollection<dim>> quad_aug_u =
      create_quadrature<dim>(element_type, n_q_u);
    matrix_free_data.insert_quadrature(*quad_aug_u, "augmentation_quadrature_velocity");

    std::shared_ptr<dealii::hp::QCollection<dim>> quad_aug_p =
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

  // Penalize the velocity in the same points on all levels, i.e., in the quadrature points of
  // pde_operator. Other quadrature points yield a different operator in cells that are partly
  // covered by the obstacle. Points can only be located in active cells.
  MomentumOperatorData<dim> data_level = data;
  if(data.immersed_obstacle != nullptr and
     data.immersed_obstacle->get_type() == ImmersedObstacleType::Mask and
     this->matrix_free_objects[level]->get_mg_level() == dealii::numbers::invalid_unsigned_int)
  {
    auto const kernel = pde_operator->get_immersed_obstacle_kernel();

    if(level + 1 < this->get_number_of_levels() or
       get_max_n_q_points(*this->matrix_free_objects[level], data.quad_index) !=
         get_max_n_q_points(pde_operator->get_matrix_free(), kernel->get_quad_index()))
    {
      data_level.immersed_obstacle =
        std::make_shared<Operators::ImmersedObstacleMaskPoints<dim, Number>>(data.immersed_obstacle,
                                                                             kernel);
    }
  }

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
                                   data_level,
                                   aug_op_data,
                                   this->get_mapping(this->level_info[level].h_level()));
    pde_operator_level = augmented_operator;
  }
  else
  {
    pde_operator_level = std::make_shared<PDEOperatorMG>();
    pde_operator_level->initialize(*this->matrix_free_objects[level],
                                   *this->constraints[level],
                                   data_level,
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
MultigridTransferBase<typename MultigridPreconditioner<dim, Number>::VectorTypeMG> const &
MultigridPreconditioner<dim, Number>::get_multigrid_transfer() const
{
  if(corrected_transfer != nullptr)
    return *corrected_transfer;
  return Base::get_multigrid_transfer();
}

template<int dim, typename Number>
template<typename Vector, typename Operators, typename Smoothers, typename GetAugmentation>
std::shared_ptr<MultigridTransferBase<Vector>>
MultigridPreconditioner<dim, Number>::create_corrected_transfer(
  std::shared_ptr<MultigridTransferBase<Vector>> const & transfer,
  Operators const &                                      operators,
  Smoothers const &                                      smoothers,
  GetAugmentation const &                                get_augmentation) const
{
  typedef GradDivTransferCorrection           Correction;
  typedef DivergenceCorrectedTransfer<Vector> Transfer;

  Correction const correction = augmentation_data.transfer_correction;
  if(not augmentation_data.is_active or correction == Correction::None or
     augmentation_data.transfer_correction_iterations == 0)
    return nullptr;

  bool const all_levels = correction == Correction::AllLevelsProlongation or
                          correction == Correction::AllLevelsSymmetric or
                          correction == Correction::AllLevelsBothTransfers;
  bool const both_transfers = correction == Correction::Symmetric or
                              correction == Correction::BothTransfers or
                              correction == Correction::AllLevelsSymmetric or
                              correction == Correction::AllLevelsBothTransfers;

  bool any_active = false;

  dealii::MGLevelObject<typename Transfer::Level> levels(operators.min_level(),
                                                         operators.max_level());
  for(unsigned int l = operators.min_level() + 1; l <= operators.max_level(); ++l)
  {
    // Restrict standard Prolongation / BothTransfers modes strictly to
    // geometric h-transfers (low-order P_1 levels in phMG), avoiding extra
    // work on high-order fine p-levels; AllLevels* enables p-transfers too.
    bool const h_transition = this->level_info[l].h_level() != this->level_info[l - 1].h_level();
    if(not all_levels and not h_transition)
      continue;

    levels[l].apply_augmentation = get_augmentation(l);
    levels[l].initialize_vector  = [op = operators[l]](Vector & vector) {
      op->initialize_dof_vector(vector);
    };
    levels[l].smoother = smoothers[l];

    any_active = any_active or levels[l].apply_augmentation;
  }

  if(not any_active)
    return nullptr;

  return std::make_shared<Transfer>(transfer,
                                    levels,
                                    both_transfers,
                                    augmentation_data.transfer_correction_iterations);
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::initialize_multigrid_algorithm()
{
  unsigned int const n_levels = this->get_number_of_levels();

  dealii::MGLevelObject<std::shared_ptr<SmootherBase<VectorTypeMG>>> smoothers(0, n_levels - 1);
  for(unsigned int l = 1; l < n_levels; ++l)
    smoothers[l] = this->get_smoother_ptr(l);

  corrected_transfer = create_corrected_transfer<VectorTypeMG>(
    this->transfers,
    this->operators,
    smoothers,
    [&](unsigned int const l) -> std::function<void(VectorTypeMG &, VectorTypeMG const &)> {
      auto const op =
        std::dynamic_pointer_cast<AugmentedMomentumOperator<dim, MultigridNumber>>(get_operator(l));
      // the finest levels have no smoother on the CPU if they are solved on the device
      if(op == nullptr or smoothers[l] == nullptr)
        return {};
      return
        [op](VectorTypeMG & dst, VectorTypeMG const & src) { op->apply_augmentation(dst, src); };
    });

  Base::initialize_multigrid_algorithm();
}

template<int dim, typename Number>
std::shared_ptr<
  MultigridTransferBase<typename MultigridPreconditioner<dim, Number>::VectorTypeDevice>>
MultigridPreconditioner<dim, Number>::create_corrected_transfer_device(
  std::shared_ptr<MultigridTransferBase<VectorTypeDevice>> const &                        transfer,
  dealii::MGLevelObject<std::shared_ptr<Portable::OperatorBase<MultigridNumber>>> const & operators,
  dealii::MGLevelObject<std::shared_ptr<SmootherBase<VectorTypeDevice>>> const & smoothers) const
{
  return create_corrected_transfer<VectorTypeDevice>(
    transfer,
    operators,
    smoothers,
    [&](unsigned int const l) -> std::function<void(VectorTypeDevice &, VectorTypeDevice const &)> {
      auto const op =
        std::dynamic_pointer_cast<Portable::AugmentedOperator<dim, MultigridNumber>>(operators[l]);
      if(op == nullptr)
        return {};
      return [op](VectorTypeDevice & dst, VectorTypeDevice const & src) {
        op->vmult_augmentation(dst, src);
      };
    });
}

template<int dim, typename Number>
bool
MultigridPreconditioner<dim, Number>::prolongate_from_2h_to_fine(VectorType &       dst_fine,
                                                                 VectorType const & src_2h) const
{
  if(this->update_needed or this->get_number_of_h_levels() < 2)
    return false;

  unsigned int const n_levels     = this->get_number_of_levels();
  unsigned int const fine_h_level = this->level_info.back().h_level();
  unsigned int       start_level  = dealii::numbers::invalid_unsigned_int;
  for(unsigned int l = 0; l < n_levels; ++l)
  {
    if(this->level_info[l].h_level() + 1 == fine_h_level)
      start_level = l;
  }
  if(start_level == dealii::numbers::invalid_unsigned_int or start_level + 1 >= n_levels)
    return false;

  dealii::MGLevelObject<VectorTypeMG> vec(start_level, n_levels - 1);
  for(unsigned int l = start_level; l < n_levels; ++l)
    this->operators[l]->initialize_dof_vector(vec[l]);

  if(vec[start_level].locally_owned_size() != src_2h.locally_owned_size())
    return false;

  for(unsigned int i = 0; i < src_2h.locally_owned_size(); ++i)
    vec[start_level].local_element(i) = static_cast<MultigridNumber>(src_2h.local_element(i));

  auto const & transfer_op = this->get_multigrid_transfer();
  for(unsigned int l = start_level + 1; l < n_levels; ++l)
  {
    vec[l] = 0.0;
    transfer_op.prolongate_and_add(l, vec[l], vec[l - 1]);
  }

  AssertDimension(dst_fine.locally_owned_size(), vec[n_levels - 1].locally_owned_size());
  for(unsigned int i = 0; i < dst_fine.locally_owned_size(); ++i)
    dst_fine.local_element(i) = static_cast<Number>(vec[n_levels - 1].local_element(i));

  return true;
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

template<int dim, typename Number>
std::shared_ptr<
  Portable::OperatorBase<typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
MultigridPreconditioner<dim, Number>::initialize_operator_device(unsigned int const level)
{
  if(augmentation_data.is_active)
  {
    auto const augmented_operator =
      std::dynamic_pointer_cast<AugmentedMomentumOperator<dim, MultigridNumber>>(
        get_operator(level));
    AssertThrow(augmented_operator != nullptr, dealii::ExcInternalError());
    return create_augmented_momentum_operator_device<dim, MultigridNumber>(*augmented_operator);
  }

  return create_momentum_operator_device<dim, MultigridNumber>(*get_operator(level),
                                                               false /* mixed_precision */);
}

template class MultigridPreconditioner<2, float>;
template class MultigridPreconditioner<3, float>;

template class MultigridPreconditioner<2, double>;
template class MultigridPreconditioner<3, double>;

} // namespace IncNS
} // namespace ExaDG
