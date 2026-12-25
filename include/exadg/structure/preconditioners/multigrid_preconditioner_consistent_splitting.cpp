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

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/operators/quadrature.h>
#include <exadg/solvers_and_preconditioners/multigrid/constraints.h>
#include <exadg/structure/preconditioners/multigrid_preconditioner_consistent_splitting.h>

namespace ExaDG
{
namespace Structure
{
namespace
{
MappingFlags
get_splitting_mapping_flags()
{
  MappingFlags flags;
  flags.cells = dealii::update_values | dealii::update_gradients | dealii::update_JxW_values |
                dealii::update_quadrature_points;
  flags.boundary_faces = dealii::update_values | dealii::update_gradients |
                         dealii::update_JxW_values | dealii::update_normal_vectors |
                         dealii::update_quadrature_points;
  return flags;
}

/*
 * Copy the locally owned entries of a fine-level vector into the finest
 * multigrid level vector, accounting for a possible DoF renumbering on the
 * multigrid levels.
 */
template<typename VectorTypeMG, typename VectorType>
void
copy_to_finest_level(VectorTypeMG &                    dst,
                     VectorType const &                src,
                     std::vector<unsigned int> const & dof_renumbering)
{
  AssertThrow(dst.locally_owned_size() == src.locally_owned_size(),
              dealii::ExcMessage("Fine-level coefficient vector does not match the finest "
                                 "multigrid level."));

  if(dof_renumbering.empty())
  {
    for(unsigned int i = 0; i < src.locally_owned_size(); ++i)
      dst.local_element(i) = src.local_element(i);
  }
  else
  {
    for(unsigned int i = 0; i < src.locally_owned_size(); ++i)
      dst.local_element(i) = src.local_element(dof_renumbering[i]);
  }
}

template<int dim, typename MultigridNumber>
void
fill_inhomogeneous_level_constraints(dealii::AffineConstraints<MultigridNumber> & constraints,
                                     MGLevelInfo const &                          lvl,
                                     unsigned int const                           finest_h_level,
                                     dealii::DoFHandler<dim> const &              dof_handler,
                                     Grid<dim> const &                            grid)
{
  if(not lvl.is_dg())
  {
    if(lvl.dealii_tria_level() == dealii::numbers::invalid_unsigned_int)
    {
      dealii::IndexSet const relevant_dofs =
        dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);
      constraints.reinit(dof_handler.locally_owned_dofs(), relevant_dofs);
      dealii::DoFTools::make_hanging_node_constraints(dof_handler, constraints);
      if(not grid.periodic_face_pairs.empty() and relevant_dofs.n_elements() > 0)
      {
        auto const & periodic_faces = (lvl.h_level() == finest_h_level) ?
                                        grid.periodic_face_pairs :
                                        grid.coarse_periodic_face_pairs[lvl.h_level()];
        auto         periodic_faces_dof =
          GridUtilities::transform_periodic_face_pairs_to_dof_cell_iterator(periodic_faces,
                                                                            dof_handler);
        dealii::DoFTools::make_periodicity_constraints<dim, dim, MultigridNumber>(
          periodic_faces_dof, constraints);
      }
    }
    else if(not grid.periodic_face_pairs.empty())
    {
      dealii::IndexSet const relevant_dofs =
        dealii::DoFTools::extract_locally_relevant_level_dofs(dof_handler, lvl.h_level());
      constraints.reinit(dof_handler.locally_owned_mg_dofs(lvl.h_level()), relevant_dofs);
      ConstraintUtil::add_periodicity_constraints<dim, MultigridNumber>(dof_handler,
                                                                        lvl.h_level(),
                                                                        grid.periodic_face_pairs,
                                                                        constraints);
    }
  }
  constraints.close();
}
} // namespace

template<int dim, typename Number>
SplittingMomentumMultigrid<dim, Number>::SplittingMomentumMultigrid(MPI_Comm const & mpi_comm)
  : Base(mpi_comm), pde_operator(nullptr), u_lin(nullptr), u_star(nullptr), p_star_carrier(nullptr)
{
}

template<int dim, typename Number>
void
SplittingMomentumMultigrid<dim, Number>::initialize(
  MultigridData const &                                 mg_data,
  std::shared_ptr<Grid<dim> const>                      grid,
  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
  dealii::FiniteElement<dim> const &                    fe,
  PDEOperator const &                                   pde_operator_in,
  Map_DBC const &                                       dirichlet_bc,
  Map_DBC_ComponentMask const &                         dirichlet_bc_component_mask,
  std::set<dealii::types::boundary_id> const &          dirichlet_normal_bc)
{
  pde_operator = &pde_operator_in;
  data         = pde_operator->get_data();

  this->dirichlet_normal_bc = dirichlet_normal_bc;

  Base::initialize(mg_data,
                   grid,
                   multigrid_mappings,
                   fe,
                   false /* operator_is_singular */,
                   dirichlet_bc,
                   dirichlet_bc_component_mask,
                   false /* initialize_preconditioners */);
}

template<int dim, typename Number>
void
SplittingMomentumMultigrid<dim, Number>::set_coefficient_vectors(
  VectorType const * u_lin_in,
  VectorType const * u_star_in,
  VectorType const * p_star_carrier_in)
{
  u_lin          = u_lin_in;
  u_star         = u_star_in;
  p_star_carrier = p_star_carrier_in;
}

template<int dim, typename Number>
void
SplittingMomentumMultigrid<dim, Number>::restrict_to_levels(
  VectorType const &                    fine_vector,
  dealii::MGLevelObject<VectorTypeMG> & vectors)
{
  unsigned int const n_levels     = this->get_number_of_levels();
  unsigned int const finest_level = n_levels - 1;

  if(vectors.n_levels() != n_levels)
    vectors.resize(0, finest_level);

  unsigned int const dof_index = this->matrix_free_data_objects[0]->get_dof_index("split_dof");
  for(unsigned int level = 0; level <= finest_level; ++level)
  {
    if(vectors[level].size() !=
       this->matrix_free_objects[level]->get_dof_handler(dof_index).n_dofs())
      this->matrix_free_objects[level]->initialize_dof_vector(vectors[level], dof_index);
  }

  copy_to_finest_level(vectors[finest_level], fine_vector, this->dof_renumbering);

  this->transfer_from_fine_to_coarse_levels(
    [&](unsigned int const fine_level, unsigned int const coarse_level) {
      this->transfers->interpolate(fine_level, vectors[coarse_level], vectors[fine_level]);
    });

  for(unsigned int level = 0; level <= finest_level; ++level)
  {
    if(this->level_info[level].dealii_tria_level() == dealii::numbers::invalid_unsigned_int)
      constraints_coefficients[level]->distribute(vectors[level]);
  }
}

template<int dim, typename Number>
void
SplittingMomentumMultigrid<dim, Number>::update()
{
  this->for_all_levels([&](unsigned int const level) {
    this->get_operator(level)->set_step_factors(pde_operator->get_mass_factor(),
                                                pde_operator->get_velocity_factor());
    this->get_operator(level)->set_time(pde_operator->get_time());
  });

  if(u_lin != nullptr and p_star_carrier != nullptr)
  {
    bool const extrap_cof = (data.cofactor_treatment == CofactorTreatment::Extrapolated);

    restrict_to_levels(*u_lin, level_u_lin);
    if(extrap_cof)
    {
      AssertThrow(u_star != nullptr, dealii::ExcMessage("u_star not set."));
      restrict_to_levels(*u_star, level_u_star);
    }
    restrict_to_levels(*p_star_carrier, level_p_star);

    this->for_all_levels([&](unsigned int const level) {
      auto const         op = this->get_operator(level);
      unsigned int const dof_index_coeff =
        this->matrix_free_data_objects[level]->get_dof_index("split_coeff");
      op->set_linearization(level_u_lin[level],
                            extrap_cof ? level_u_star[level] : level_u_lin[level]);
      op->set_pressure(level_p_star[level], dof_index_coeff, 0 /* component */);
    });
  }

  this->for_all_levels([&](unsigned int const level) {
    this->get_operator(level)->assemble_matrix_if_matrix_based();
  });

  this->update_smoothers();
  this->update_coarse_solver();

  this->update_needed = false;
}

template<int dim, typename Number>
void
SplittingMomentumMultigrid<dim, Number>::initialize_dof_handler_and_constraints(
  bool const                    operator_is_singular,
  unsigned int const            n_components,
  Map_DBC const &               dirichlet_bc,
  Map_DBC_ComponentMask const & dirichlet_bc_component_mask)
{
  Base::initialize_dof_handler_and_constraints(operator_is_singular,
                                               n_components,
                                               dirichlet_bc,
                                               dirichlet_bc_component_mask);

  constraints_coefficients.resize(this->constraints.min_level(), this->constraints.max_level());
  for(unsigned int level = this->constraints.min_level(); level <= this->constraints.max_level();
      ++level)
  {
    constraints_coefficients[level] =
      std::make_shared<dealii::AffineConstraints<MultigridNumber>>();
    fill_inhomogeneous_level_constraints(*constraints_coefficients[level],
                                         this->level_info[level],
                                         this->level_info.back().h_level(),
                                         *this->dof_handlers[level],
                                         *this->grid);
  }
}

template<int dim, typename Number>
void
SplittingMomentumMultigrid<dim, Number>::fill_matrix_free_data(
  MatrixFreeData<dim, MultigridNumber> & matrix_free_data,
  unsigned int const                     level,
  unsigned int const                     dealii_tria_level)
{
  matrix_free_data.data.mg_level = dealii_tria_level;
  matrix_free_data.append_mapping_flags(get_splitting_mapping_flags());

  matrix_free_data.insert_dof_handler(&(*this->dof_handlers[level]), "split_dof");
  matrix_free_data.insert_constraint(&(*this->constraints[level]), "split_dof");

  matrix_free_data.insert_dof_handler(&(*this->dof_handlers[level]), "split_coeff");
  matrix_free_data.insert_constraint(&(*constraints_coefficients[level]), "split_coeff");

  ElementType const element_type = get_element_type(*this->grid->triangulation);
  std::shared_ptr<dealii::hp::QCollection<dim>> quadrature =
    create_quadrature<dim>(element_type, this->level_info[level].degree() + 2);
  matrix_free_data.insert_quadrature(*quadrature, "split_quad");
}

template<int dim, typename Number>
std::shared_ptr<
  MultigridOperatorBase<dim, typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
SplittingMomentumMultigrid<dim, Number>::initialize_operator(
  unsigned int const level,
  bool const         use_matrix_based_operator_level,
  bool const         assemble_matrix)
{
  SplittingOperatorData<dim> level_data = data;
  level_data.dof_index = this->matrix_free_data_objects[level]->get_dof_index("split_dof");
  level_data.dof_index_coefficients =
    this->matrix_free_data_objects[level]->get_dof_index("split_coeff");
  level_data.dof_index_inhomogeneous = level_data.dof_index_coefficients;
  level_data.quad_index = this->matrix_free_data_objects[level]->get_quad_index("split_quad");
  level_data.use_matrix_based_operator_level = use_matrix_based_operator_level;
  level_data.operator_is_singular            = false;

  auto pde_operator_level = std::make_shared<PDEOperatorMG>();
  pde_operator_level->initialize(*this->matrix_free_objects[level],
                                 *this->constraints[level],
                                 level_data);
  pde_operator_level->set_step_factors(pde_operator->get_mass_factor(),
                                       pde_operator->get_velocity_factor());
  pde_operator_level->set_time(pde_operator->get_time());

  if(assemble_matrix)
    pde_operator_level->assemble_matrix_if_matrix_based();

  return std::make_shared<MGOperator>(pde_operator_level);
}

template<int dim, typename Number>
std::shared_ptr<
  SplittingMomentumOperator<dim,
                            typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
SplittingMomentumMultigrid<dim, Number>::get_operator(unsigned int const level)
{
  std::shared_ptr<MGOperator> mg_operator =
    std::dynamic_pointer_cast<MGOperator>(this->operators[level]);
  return mg_operator->get_pde_operator();
}

template<int dim, typename Number>
SplittingPressureMultigrid<dim, Number>::SplittingPressureMultigrid(MPI_Comm const & mpi_comm)
  : Base(mpi_comm), pde_operator(nullptr), u_components(nullptr)
{
}

template<int dim, typename Number>
void
SplittingPressureMultigrid<dim, Number>::initialize(
  MultigridData const &                                 mg_data,
  std::shared_ptr<Grid<dim> const>                      grid,
  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
  dealii::FiniteElement<dim> const &                    fe,
  PDEOperator const &                                   pde_operator_in,
  bool const                                            operator_is_singular,
  Map_DBC const &                                       dirichlet_bc)
{
  pde_operator = &pde_operator_in;
  data         = pde_operator->get_data();

  Map_DBC_ComponentMask dirichlet_bc_component_mask;

  Base::initialize(mg_data,
                   grid,
                   multigrid_mappings,
                   fe,
                   operator_is_singular,
                   dirichlet_bc,
                   dirichlet_bc_component_mask,
                   false /* initialize_preconditioners */);
}

template<int dim, typename Number>
void
SplittingPressureMultigrid<dim, Number>::set_coefficient_vectors(
  std::array<VectorType, dim> const * u_components_in)
{
  u_components = u_components_in;
}

template<int dim, typename Number>
void
SplittingPressureMultigrid<dim, Number>::update()
{
  if(u_components != nullptr)
  {
    unsigned int const n_levels     = this->get_number_of_levels();
    unsigned int const finest_level = n_levels - 1;
    unsigned int const dof_index    = this->matrix_free_data_objects[0]->get_dof_index("split_dof");

    for(unsigned int d = 0; d < dim; ++d)
    {
      dealii::MGLevelObject<VectorTypeMG> & vectors = level_u_components[d];
      if(vectors.n_levels() != n_levels)
        vectors.resize(0, finest_level);

      for(unsigned int level = 0; level <= finest_level; ++level)
      {
        if(vectors[level].size() !=
           this->matrix_free_objects[level]->get_dof_handler(dof_index).n_dofs())
          this->matrix_free_objects[level]->initialize_dof_vector(vectors[level], dof_index);
      }

      copy_to_finest_level(vectors[finest_level], (*u_components)[d], this->dof_renumbering);

      this->transfer_from_fine_to_coarse_levels(
        [&](unsigned int const fine_level, unsigned int const coarse_level) {
          this->transfers->interpolate(fine_level, vectors[coarse_level], vectors[fine_level]);
        });

      for(unsigned int level = 0; level <= finest_level; ++level)
      {
        if(this->level_info[level].dealii_tria_level() == dealii::numbers::invalid_unsigned_int)
          constraints_coefficients[level]->distribute(vectors[level]);
      }
    }

    this->for_all_levels([&](unsigned int const level) {
      std::array<VectorTypeMG, dim> components;
      unsigned int const            dof_index_coeff =
        this->matrix_free_data_objects[level]->get_dof_index("split_coeff");
      for(unsigned int d = 0; d < dim; ++d)
      {
        this->matrix_free_objects[level]->initialize_dof_vector(components[d], dof_index_coeff);
        components[d].copy_locally_owned_data_from(level_u_components[d][level]);
      }
      this->get_operator(level)->set_configuration_components(components);
    });
  }

  this->for_all_levels([&](unsigned int const level) {
    this->get_operator(level)->assemble_matrix_if_matrix_based();
  });

  this->update_smoothers();
  this->update_coarse_solver();

  this->update_needed = false;
}

template<int dim, typename Number>
void
SplittingPressureMultigrid<dim, Number>::initialize_dof_handler_and_constraints(
  bool const                    operator_is_singular,
  unsigned int const            n_components,
  Map_DBC const &               dirichlet_bc,
  Map_DBC_ComponentMask const & dirichlet_bc_component_mask)
{
  Base::initialize_dof_handler_and_constraints(operator_is_singular,
                                               n_components,
                                               dirichlet_bc,
                                               dirichlet_bc_component_mask);

  constraints_coefficients.resize(this->constraints.min_level(), this->constraints.max_level());
  for(unsigned int level = this->constraints.min_level(); level <= this->constraints.max_level();
      ++level)
  {
    constraints_coefficients[level] =
      std::make_shared<dealii::AffineConstraints<MultigridNumber>>();
    fill_inhomogeneous_level_constraints(*constraints_coefficients[level],
                                         this->level_info[level],
                                         this->level_info.back().h_level(),
                                         *this->dof_handlers[level],
                                         *this->grid);
  }
}

template<int dim, typename Number>
void
SplittingPressureMultigrid<dim, Number>::fill_matrix_free_data(
  MatrixFreeData<dim, MultigridNumber> & matrix_free_data,
  unsigned int const                     level,
  unsigned int const                     dealii_tria_level)
{
  matrix_free_data.data.mg_level = dealii_tria_level;
  matrix_free_data.append_mapping_flags(get_splitting_mapping_flags());

  matrix_free_data.insert_dof_handler(&(*this->dof_handlers[level]), "split_dof");
  matrix_free_data.insert_constraint(&(*this->constraints[level]), "split_dof");

  matrix_free_data.insert_dof_handler(&(*this->dof_handlers[level]), "split_coeff");
  matrix_free_data.insert_constraint(&(*constraints_coefficients[level]), "split_coeff");

  // The variable metric H^T H is a polynomial of degree 2 (dim - 1) k_u in the
  // displacement, so we use the quadrature of the displacement space.
  ElementType const element_type = get_element_type(*this->grid->triangulation);
  std::shared_ptr<dealii::hp::QCollection<dim>> quadrature =
    create_quadrature<dim>(element_type, this->level_info[level].degree() + 3);
  matrix_free_data.insert_quadrature(*quadrature, "split_quad");
}

template<int dim, typename Number>
std::shared_ptr<
  MultigridOperatorBase<dim, typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
SplittingPressureMultigrid<dim, Number>::initialize_operator(
  unsigned int const level,
  bool const         use_matrix_based_operator_level,
  bool const         assemble_matrix)
{
  SplittingOperatorData<dim> level_data = data;
  level_data.dof_index = this->matrix_free_data_objects[level]->get_dof_index("split_dof");
  level_data.dof_index_coefficients =
    this->matrix_free_data_objects[level]->get_dof_index("split_coeff");
  level_data.dof_index_inhomogeneous = level_data.dof_index_coefficients;
  level_data.quad_index = this->matrix_free_data_objects[level]->get_quad_index("split_quad");
  level_data.use_matrix_based_operator_level = use_matrix_based_operator_level;

  auto pde_operator_level = std::make_shared<PDEOperatorMG>();
  pde_operator_level->initialize(*this->matrix_free_objects[level],
                                 *this->constraints[level],
                                 level_data);

  if(assemble_matrix)
    pde_operator_level->assemble_matrix_if_matrix_based();

  return std::make_shared<MGOperator>(pde_operator_level);
}

template<int dim, typename Number>
std::shared_ptr<SplittingPressurePoissonOperator<
  dim,
  typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
SplittingPressureMultigrid<dim, Number>::get_operator(unsigned int const level)
{
  std::shared_ptr<MGOperator> mg_operator =
    std::dynamic_pointer_cast<MGOperator>(this->operators[level]);
  return mg_operator->get_pde_operator();
}

template class SplittingMomentumMultigrid<2, float>;
template class SplittingMomentumMultigrid<2, double>;
template class SplittingMomentumMultigrid<3, float>;
template class SplittingMomentumMultigrid<3, double>;

template class SplittingPressureMultigrid<2, float>;
template class SplittingPressureMultigrid<2, double>;
template class SplittingPressureMultigrid<3, float>;
template class SplittingPressureMultigrid<3, double>;

} // namespace Structure
} // namespace ExaDG
