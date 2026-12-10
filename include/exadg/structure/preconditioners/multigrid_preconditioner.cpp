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
#include <exadg/grid/grid_data.h>
#include <exadg/operators/quadrature.h>
#include <exadg/structure/preconditioners/multigrid_preconditioner.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
MultigridPreconditioner<dim, Number>::MultigridPreconditioner(MPI_Comm const & mpi_comm)
  : Base(mpi_comm), pde_operator(nullptr), nonlinear(true)
{
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::initialize(
  MultigridData const &                                 mg_data,
  std::shared_ptr<Grid<dim> const>                      grid,
  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
  dealii::FiniteElement<dim> const &                    fe,
  ElasticityOperatorBase<dim, Number> const &           pde_operator_in,
  bool const                                            nonlinear_in,
  Map_DBC const &                                       dirichlet_bc,
  Map_DBC_ComponentMask const &                         dirichlet_bc_component_mask,
  double const                                          coarse_level_min_jacobian_in)
{
  pde_operator = &pde_operator_in;

  coarse_level_min_jacobian = coarse_level_min_jacobian_in;

  data = this->pde_operator->get_data();

  nonlinear = nonlinear_in;

  this->dirichlet_normal_bc = data.bc->dirichlet_normal_bc;

  this->dirichlet_bc                = dirichlet_bc;
  this->dirichlet_bc_component_mask = dirichlet_bc_component_mask;

  Base::initialize(mg_data,
                   grid,
                   multigrid_mappings,
                   fe,
                   false /*operator_is_singular*/,
                   dirichlet_bc,
                   dirichlet_bc_component_mask,
                   false /* initialize_preconditioners */);
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::update()
{
  // update operators for all levels
  if(data.unsteady)
  {
    this->for_all_levels([&](unsigned int const level) {
      if(nonlinear)
      {
        this->get_operator_nonlinear(level)->set_time(pde_operator->get_time());
        this->get_operator_nonlinear(level)->set_scaling_factor_mass_operator(
          pde_operator->get_scaling_factor_mass_operator());
        this->get_operator_nonlinear(level)->set_scaling_factor_mass_boundary_operator(
          pde_operator->get_scaling_factor_mass_boundary_operator());
      }
      else
      {
        this->get_operator_linear(level)->set_time(pde_operator->get_time());
        this->get_operator_linear(level)->set_scaling_factor_mass_operator(
          pde_operator->get_scaling_factor_mass_operator());
        this->get_operator_linear(level)->set_scaling_factor_mass_boundary_operator(
          pde_operator->get_scaling_factor_mass_boundary_operator());
      }
    });
  }

  if(nonlinear)
  {
    PDEOperatorNonlinear const * pde_operator_nonlinear =
      dynamic_cast<PDEOperatorNonlinear const *>(pde_operator);

    VectorType const & vector_linearization = pde_operator_nonlinear->get_solution_linearization();

    // convert Number --> MultigridNumber, e.g., double --> float, but only if necessary
    VectorTypeMG         vector_multigrid_type_copy;
    VectorTypeMG const * vector_multigrid_type_ptr;
    if(std::is_same<MultigridNumber, Number>::value)
    {
      vector_multigrid_type_ptr = reinterpret_cast<VectorTypeMG const *>(&vector_linearization);
    }
    else
    {
      if(this->dof_renumbering.empty())
      {
        vector_multigrid_type_copy = vector_linearization;
      }
      else
      {
        this->get_operator_nonlinear(this->get_number_of_levels() - 1)
          ->get_matrix_free()
          .initialize_dof_vector(vector_multigrid_type_copy);
        for(unsigned int i = 0; i < vector_linearization.locally_owned_size(); ++i)
        {
          vector_multigrid_type_copy.local_element(i) =
            vector_linearization.local_element(this->dof_renumbering[i]);
        }
      }
      vector_multigrid_type_ptr = &vector_multigrid_type_copy;
    }

    // TODO the mappings of the coarser grid levels are not updated
    // for renumbered DoFs on the MG levels.
    bool const update_mapping = this->dof_renumbering.empty();

    // Copy displacement vector to finest level
    // Note: This function also re-assembles the sparse matrix in case a matrix-based implementation
    // is used
    this->get_operator_nonlinear(this->get_number_of_levels() - 1)
      ->set_solution_linearization(*vector_multigrid_type_ptr,
                                   true /* update_cell_data */,
                                   update_mapping,
                                   true /* update_matrix_if_necessary */);

    // Nodal restriction of a valid curved high-order deformation to a
    // lower-order coarse level (e.g., p = 2, 3 -> p = 1 on thin curved
    // boundary layers) drops curved edge/face nodes and can artificially
    // invert coarse chords, making the coarse preconditioner matrix strongly
    // indefinite. If the fine level is valid (min J > 0), scale back the
    // coarse linearization vector until min J_coarse >= min_safe_coarse_J, or
    // set it to zero, see Parameters::multigrid_coarse_level_min_jacobian.
    // The min J of a fine level is the (damped) coarse value of the previous
    // level pair, so it is computed once per level.
    bool const                safeguard_coarse_J = coarse_level_min_jacobian > 0.0;
    MultigridNumber const     min_safe_coarse_J  = coarse_level_min_jacobian;
    unsigned int constexpr    max_damping_steps  = 5;
    MultigridNumber constexpr damping_factor     = 0.5;

    auto const finest_operator = this->get_operator_nonlinear(this->get_number_of_levels() - 1);
    MultigridNumber min_J_fine =
      (safeguard_coarse_J and this->get_number_of_levels() > 1) ?
        finest_operator->min_deformation_jacobian(finest_operator->get_solution_linearization()) :
        1.0;

    // interpolate displacement vector from fine to coarse level
    this->transfer_from_fine_to_coarse_levels(
      [&](unsigned int const fine_level, unsigned int const coarse_level) {
        auto const & vector_fine_level =
          this->get_operator_nonlinear(fine_level)->get_solution_linearization();
        auto const coarse_operator     = this->get_operator_nonlinear(coarse_level);
        auto       vector_coarse_level = coarse_operator->get_solution_linearization();
        this->transfers->interpolate(fine_level, vector_coarse_level, vector_fine_level);

        if(safeguard_coarse_J)
        {
          MultigridNumber min_J_coarse =
            coarse_operator->min_deformation_jacobian(vector_coarse_level);
          if(min_J_fine > 0.0)
          {
            for(unsigned int step = 0;
                min_J_coarse < min_safe_coarse_J and step < max_damping_steps;
                ++step)
            {
              vector_coarse_level.zero_out_ghost_values();
              vector_coarse_level *= damping_factor;
              min_J_coarse = coarse_operator->min_deformation_jacobian(vector_coarse_level);
            }
            if(min_J_coarse < min_safe_coarse_J)
            {
              vector_coarse_level.zero_out_ghost_values();
              vector_coarse_level = 0.0;
              min_J_coarse        = 1.0;
            }
          }
          min_J_fine = min_J_coarse;
        }

        // The mappings on the coarse levels are not updated to save costs.
        bool constexpr update_coarse_level_mapping = false;
        coarse_operator->set_solution_linearization(vector_coarse_level,
                                                    true /* update_cell_data */,
                                                    update_coarse_level_mapping,
                                                    true /* update_matrix_if_necessary */);
      });
  }
  else // linear problems
  {
    this->for_all_levels([&](unsigned int const level) {
      this->get_operator_linear(level)->assemble_matrix_if_matrix_based();
    });
  }

  // Update the smoothers and the coarse grid solver. This is generic functionality implemented in
  // the base class.
  this->update_smoothers();
  this->update_coarse_solver();

  this->update_needed = false;
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::shift_reference_configuration(VectorType const & vector)
{
  if(nonlinear)
  {
    // convert Number --> MultigridNumber, e.g., double --> float, but only if necessary
    VectorTypeMG         vector_multigrid_type_copy;
    VectorTypeMG const * vector_multigrid_type_ptr;
    if(std::is_same<MultigridNumber, Number>::value)
    {
      vector_multigrid_type_ptr = reinterpret_cast<VectorTypeMG const *>(&vector);
    }
    else
    {
      if(this->dof_renumbering.empty())
      {
        vector_multigrid_type_copy = vector;
      }
      else
      {
        // TODO: enable reordering when shifting the reference configuration.
        AssertThrow(false,
                    dealii::ExcMessage("Shifting the reference configuration is not implemented "
                                       "for the case of renumbered DoFs on the MG levels."));

        this->get_operator_nonlinear(this->get_number_of_levels() - 1)
          ->get_matrix_free()
          .initialize_dof_vector(vector_multigrid_type_copy);
        for(unsigned int i = 0; i < vector.locally_owned_size(); ++i)
        {
          vector_multigrid_type_copy.local_element(i) =
            vector.local_element(this->dof_renumbering[i]);
        }
      }
      vector_multigrid_type_ptr = &vector_multigrid_type_copy;
    }

    // Shift reference configuration on finest level
    this->get_operator_nonlinear(this->get_number_of_levels() - 1)
      ->shift_reference_configuration(*vector_multigrid_type_ptr);

    // interpolate shift vector from fine to coarse level
    this->transfer_from_fine_to_coarse_levels([&](unsigned int const fine_level,
                                                  unsigned int const coarse_level) {
      auto const & vector_fine_level = this->get_operator_nonlinear(fine_level)->get_shift_vector();
      auto vector_coarse_level = this->get_operator_nonlinear(coarse_level)->get_shift_vector();
      this->transfers->interpolate(fine_level, vector_coarse_level, vector_fine_level);

      // Get multiplicity of `DoFHandler` and relative levels.
      std::vector<dealii::DoFHandler<dim> const *> dof_handler_ptrs;
      std::vector<unsigned int>                    dof_handler_multiplicity;
      std::vector<unsigned int> relative_level_in_dof_handler(this->get_number_of_levels() - 1);
      for(unsigned int i = 0; i < this->get_number_of_levels() - 1 /* fine level excluded */; ++i)
      {
        unsigned int dof_handler_match = dealii::numbers::invalid_unsigned_int;
        for(unsigned int j = 0; j < dof_handler_ptrs.size(); ++j)
        {
          if(this->dof_handlers[i].get() == dof_handler_ptrs[j])
          {
            dof_handler_match = j;
          }
        }
        if(dof_handler_match == dealii::numbers::invalid_unsigned_int)
        {
          // append `DoFHandler`
          dof_handler_ptrs.push_back(this->dof_handlers[i].get());
          dof_handler_multiplicity.push_back(1);

          relative_level_in_dof_handler[i] = 0;
        }
        else
        {
          dof_handler_multiplicity[dof_handler_match] += 1;

          relative_level_in_dof_handler[i] = relative_level_in_dof_handler[i - 1] + 1;
        }
      }

      // Identify the absolute and relative level the vector corresponds based on the vector size.
      // TODO: There might be grids or coarsening strategies, where the DoF number does not uniquely
      // determine the correct grid level.
      unsigned int level_absolute                  = 0;
      unsigned int n_matches                       = 0;
      bool         matching_dof_handler_has_levels = false;
      for(unsigned int i = 0; i < this->get_number_of_levels() - 1 /* fine level excluded */; ++i)
      {
        bool dof_handler_has_levels = false;
        for(unsigned int j = 0; j < dof_handler_ptrs.size(); ++j)
        {
          if(this->dof_handlers[i].get() == dof_handler_ptrs[j])
          {
            dof_handler_has_levels = dof_handler_multiplicity[j] > 1;
            break;
          }
        }
        unsigned int const n_dofs = dof_handler_has_levels ? this->dof_handlers[i]->n_dofs(i) :
                                                             this->dof_handlers[i]->n_dofs();

        if(n_dofs == vector_coarse_level.size())
        {
          n_matches += 1;
          level_absolute                  = i;
          matching_dof_handler_has_levels = dof_handler_has_levels;
        }
      }
      AssertThrow(n_matches == 1,
                  dealii::ExcMessage("DoF number does not uniquely map to level. "
                                     "Cannot identify vector size to multigrid level index map."));

      // The function call for `shift_reference_configuration()` with `dof_handler` and `level`
      // argument is used if the `DoFHandler` has multiple levels only.
      if(matching_dof_handler_has_levels)
      {
        this->get_operator_nonlinear(level_absolute)
          ->shift_reference_configuration(vector_coarse_level,
                                          this->dof_handlers[level_absolute].get(),
                                          relative_level_in_dof_handler[level_absolute]);
      }
      else
      {
        this->get_operator_nonlinear(level_absolute)
          ->shift_reference_configuration(vector_coarse_level);
      }
    });

    // The zero normal constraints depend on the normal vectors of the reference
    // configuration, so we rebuild the constraints of all levels with the
    // shifted level mappings. The level operators and transfer operators refer
    // to the constraint objects, which we refill in place.
    if(not(this->dirichlet_normal_bc.empty()))
    {
      this->for_all_levels([&](unsigned int const level) {
        this->fill_level_constraints(
          *this->constraints[level],
          level,
          *this->dof_handlers[level],
          false /* is_singular */,
          dirichlet_bc,
          dirichlet_bc_component_mask,
          this->get_operator_nonlinear(level)->get_mapping_reference_configuration());

        this->get_operator_nonlinear(level)->reinit_matrix_free_reference_configuration(
          *this->matrix_free_data_objects[level]);
      });

      // The multigrid algorithm refers to the transfer object, so we
      // re-initialize it in place.
      this->transfers->reinit(this->matrix_free_objects, 0 /* dof_index */, this->level_info);
    }
  }
  else // linear problems
  {
    AssertThrow(false,
                dealii::ExcMessage("For infinitesimal deformations, shifting the "
                                   "reference configuration is not necessary. "
                                   "Simply set the desired mapping in the "
                                   "application's create_grid() function."));
  }
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::update_material_stiffness_scaling(
  VectorType const & displacement)
{
  unsigned int const finest_level = this->get_number_of_levels() - 1;

  dealii::MGLevelObject<VectorTypeMG> level_vectors(0, finest_level);
  for(unsigned int level = 0; level <= finest_level; ++level)
  {
    this->matrix_free_objects[level]->initialize_dof_vector(level_vectors[level],
                                                            0 /* dof_index */);
  }

  if(this->dof_renumbering.empty())
  {
    level_vectors[finest_level] = displacement;
  }
  else
  {
    for(unsigned int i = 0; i < displacement.locally_owned_size(); ++i)
    {
      level_vectors[finest_level].local_element(i) =
        displacement.local_element(this->dof_renumbering[i]);
    }
  }

  if(nonlinear)
    this->get_operator_nonlinear(finest_level)
      ->update_material_stiffness_scaling(&level_vectors[finest_level]);
  else
    this->get_operator_linear(finest_level)
      ->update_material_stiffness_scaling(&level_vectors[finest_level]);

  this->transfer_from_fine_to_coarse_levels(
    [&](unsigned int const fine_level, unsigned int const coarse_level) {
      this->transfers->interpolate(fine_level,
                                   level_vectors[coarse_level],
                                   level_vectors[fine_level]);
      if(nonlinear)
        this->get_operator_nonlinear(coarse_level)
          ->update_material_stiffness_scaling(&level_vectors[coarse_level]);
      else
        this->get_operator_linear(coarse_level)
          ->update_material_stiffness_scaling(&level_vectors[coarse_level]);
    });

  this->update_needed = true;
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::initialize_dof_handler_and_constraints(
  bool const                    operator_is_singular,
  unsigned int const            n_components,
  Map_DBC const &               dirichlet_bc,
  Map_DBC_ComponentMask const & dirichlet_bc_component_mask)
{
  Base::initialize_dof_handler_and_constraints(operator_is_singular,
                                               n_components,
                                               dirichlet_bc,
                                               dirichlet_bc_component_mask);

  // additional constraints without Dirichlet degrees of freedom:
  // Due to the interface of the base class MultigridPreconditionerBase, we also need to set up
  // additional DoFHandler objects.
  if(nonlinear)
  {
    constraints_inhomogeneous.resize(this->constraints.min_level(), this->constraints.max_level());
    for(unsigned int level = this->constraints.min_level(); level <= this->constraints.max_level();
        ++level)
    {
      constraints_inhomogeneous[level] =
        std::make_shared<dealii::AffineConstraints<MultigridNumber>>();
    }
  }
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::fill_matrix_free_data(
  MatrixFreeData<dim, MultigridNumber> & matrix_free_data,
  unsigned int const                     level,
  unsigned int const                     dealii_tria_level)
{
  matrix_free_data.data.mg_level = dealii_tria_level;

  if(nonlinear)
    matrix_free_data.append_mapping_flags(PDEOperatorNonlinear::get_mapping_flags());
  else // linear
    matrix_free_data.append_mapping_flags(PDEOperatorLinear::get_mapping_flags());

  matrix_free_data.insert_dof_handler(&(*this->dof_handlers[level]), "elasticity_dof_index");
  matrix_free_data.insert_constraint(&(*this->constraints[level]), "elasticity_dof_index");

  // additional constraints without Dirichlet degrees of freedom
  if(nonlinear)
  {
    matrix_free_data.insert_dof_handler(&(*this->dof_handlers[level]),
                                        "elasticity_dof_index_inhomogeneous");
    matrix_free_data.insert_constraint(&(*constraints_inhomogeneous[level]),
                                       "elasticity_dof_index_inhomogeneous");
  }

  ElementType const element_type = get_element_type(*this->grid->triangulation);
  std::shared_ptr<dealii::Quadrature<dim>> quadrature =
    create_quadrature<dim>(element_type, this->level_info[level].degree() + 1);
  matrix_free_data.insert_quadrature(*quadrature, "elasticity_quadrature");
}

template<int dim, typename Number>
std::shared_ptr<
  NonLinearOperator<dim, typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
MultigridPreconditioner<dim, Number>::get_operator_nonlinear(unsigned int level)
{
  std::shared_ptr<MGOperatorNonlinear> mg_operator =
    std::dynamic_pointer_cast<MGOperatorNonlinear>(this->operators[level]);

  return mg_operator->get_pde_operator();
}

template<int dim, typename Number>
std::shared_ptr<
  LinearOperator<dim, typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
MultigridPreconditioner<dim, Number>::get_operator_linear(unsigned int level)
{
  std::shared_ptr<MGOperatorLinear> mg_operator =
    std::dynamic_pointer_cast<MGOperatorLinear>(this->operators[level]);

  return mg_operator->get_pde_operator();
}

template<int dim, typename Number>
std::shared_ptr<
  MultigridOperatorBase<dim, typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
MultigridPreconditioner<dim, Number>::initialize_operator(
  unsigned int const level,
  bool const         use_matrix_based_operator_level,
  bool const         assemble_matrix)
{
  std::shared_ptr<MGOperatorBase> mg_operator_level;

  data.dof_index = this->matrix_free_data_objects[level]->get_dof_index("elasticity_dof_index");
  if(nonlinear)
  {
    data.dof_index_inhomogeneous =
      this->matrix_free_data_objects[level]->get_dof_index("elasticity_dof_index_inhomogeneous");
  }
  data.quad_index = this->matrix_free_data_objects[level]->get_quad_index("elasticity_quadrature");

  // the choice matrix-free vs. matrix-based might be different from what we do on the fine level
  data.use_matrix_based_operator_level = use_matrix_based_operator_level;

  // NeumannCached data is stored for the fine-level operator only.
  data.neumann_cached_data_available = false;

  if(nonlinear)
  {
    std::shared_ptr<PDEOperatorNonlinearMG> pde_operator_level(new PDEOperatorNonlinearMG());

    if(data.unsteady)
    {
      pde_operator_level->set_time(pde_operator->get_time());
      pde_operator_level->set_scaling_factor_mass_operator(
        pde_operator->get_scaling_factor_mass_operator());
      pde_operator_level->set_scaling_factor_mass_boundary_operator(
        pde_operator->get_scaling_factor_mass_boundary_operator());
    }

    pde_operator_level->initialize(*this->matrix_free_objects[level],
                                   *this->constraints[level],
                                   data,
                                   assemble_matrix);

    // Set undeformed mapping to construct map for spatial integration.
    if(data.spatial_integration or data.problem_type == ProblemType::InverseAnalysis)
    {
      pde_operator_level->set_mapping_undeformed(this->get_mapping_ptr(level));
    }

    mg_operator_level = std::make_shared<MGOperatorNonlinear>(pde_operator_level);
  }
  else // linear
  {
    std::shared_ptr<PDEOperatorLinearMG> pde_operator_level(new PDEOperatorLinearMG());

    if(data.unsteady)
    {
      pde_operator_level->set_time(pde_operator->get_time());
      pde_operator_level->set_scaling_factor_mass_operator(
        pde_operator->get_scaling_factor_mass_operator());
      pde_operator_level->set_scaling_factor_mass_boundary_operator(
        pde_operator->get_scaling_factor_mass_boundary_operator());
    }

    pde_operator_level->initialize(*this->matrix_free_objects[level],
                                   *this->constraints[level],
                                   data,
                                   assemble_matrix);

    mg_operator_level = std::make_shared<MGOperatorLinear>(pde_operator_level);
  }

  return mg_operator_level;
}

template class MultigridPreconditioner<2, float>;
template class MultigridPreconditioner<3, float>;

template class MultigridPreconditioner<2, double>;
template class MultigridPreconditioner<3, double>;

} // namespace Structure
} // namespace ExaDG
