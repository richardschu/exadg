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

// C/C++
#include <iomanip>
#include <iostream>

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/matrix_free/portable/quadrature_point_operator.h>
#include <exadg/operators/quadrature.h>
#include <exadg/solvers_and_preconditioners/multigrid/constraints.h>
#include <exadg/structure/device/material_tangent.h>
#include <exadg/structure/preconditioners/multigrid_preconditioner.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
MultigridPreconditioner<dim, Number>::MultigridPreconditioner(MPI_Comm const & mpi_comm)
  : Base(mpi_comm),
    pde_operator(nullptr),
    nonlinear(true),
    coarse_level_min_jacobian(0.0),
    level_invalid_jacobian_treatment(MultigridLevelInvalidJacobianTreatment::SameAsFine),
    print_level_info(false),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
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
  double const                                          coarse_level_min_jacobian_in,
  MultigridLevelInvalidJacobianTreatment const          level_invalid_jacobian_treatment_in,
  bool const                                            print_level_info_in)
{
  pde_operator = &pde_operator_in;

  coarse_level_min_jacobian        = coarse_level_min_jacobian_in;
  level_invalid_jacobian_treatment = level_invalid_jacobian_treatment_in;
  print_level_info                 = print_level_info_in;

  data = this->pde_operator->get_data();

  nonlinear = nonlinear_in;

  if(nonlinear)
  {
    data.invalid_jacobian_treatment =
      resolve_multigrid_level_invalid_jacobian_treatment(level_invalid_jacobian_treatment,
                                                         data.invalid_jacobian_treatment);

    // Aggregated level diagnostics replace noisy per-level warnings.
    data.warn_on_invalid_jacobian = false;

    if(data.invalid_jacobian_treatment == InvalidJacobianTreatment::LocalQuasiNewton)
    {
      for(auto it = data.material_descriptor->begin(); it != data.material_descriptor->end(); ++it)
      {
        AssertThrow(it->second->type != MaterialType::StVenantKirchhoff,
                    dealii::ExcMessage("MultigridLevelInvalidJacobianTreatment::LocalQuasiNewton "
                                       "requires a hyperelastic material model supporting "
                                       "CacheLevel::ScalarsAndTensors."));
      }

      // Level operators are used exclusively for linearized preconditioning;
      // configure the level cache and formulation required to store and recover
      // the last admissible F per integration point.
      data.stable_formulation      = false;
      data.cache_level             = CacheLevel::ScalarsAndTensors;
      data.force_material_residual = true;
    }
  }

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
  ProfilerScope const scope("Update multigrid");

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
    ProfilerScope const scope_linearization("Linearization");

    PDEOperatorNonlinear const * pde_operator_nonlinear =
      dynamic_cast<PDEOperatorNonlinear const *>(pde_operator);
    AssertThrow(pde_operator_nonlinear != nullptr,
                dealii::ExcMessage(
                  "Expected NonLinearOperator in nonlinear MultigridPreconditioner."));

    restrict_linearization_to_levels(pde_operator_nonlinear->get_solution_linearization());

    // TODO the mappings of the coarser grid levels are not updated
    // for renumbered DoFs on the MG levels.
    unsigned int const finest_level   = this->get_number_of_levels() - 1;
    bool const         update_mapping = this->dof_renumbering.empty();

    for(unsigned int level = 0; level <= finest_level; ++level)
    {
      if(last_level_reports[level].retained_previous_state)
      {
        this->get_operator_nonlinear(level)->assemble_matrix_if_matrix_based();
        continue;
      }

      // The mappings on the coarse levels are not updated to save costs.
      bool const update_level_mapping = (level == finest_level) ? update_mapping : false;
      this->get_operator_nonlinear(level)->set_solution_linearization(
        level_linearization_vectors[level],
        true /* update_cell_data */,
        update_level_mapping,
        true /* update_matrix_if_necessary */);
    }

    if(print_level_info)
    {
      print_aggregated_level_report();
    }
  }
  else // linear problems
  {
    this->for_all_levels([&](unsigned int const level) {
      this->get_operator_linear(level)->assemble_matrix_if_matrix_based();
    });
  }

  // Update the smoothers and the coarse grid solver. This is generic functionality implemented in
  // the base class.
  // The operators on the device do not store the geometry, but compute their coefficients from the
  // operators on the CPU in every update.
  this->update_smoothers(false /* geometry_has_changed */);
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

      this->reinit_constraints_device();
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
MultigridPreconditioner<dim, Number>::restrict_linearization_to_levels(
  VectorType const & fine_vector)
{
  unsigned int const n_levels     = this->get_number_of_levels();
  unsigned int const finest_level = n_levels - 1;

  if(level_linearization_vectors.n_levels() != n_levels)
  {
    level_linearization_vectors.resize(0, finest_level);
    for(unsigned int level = 0; level <= finest_level; ++level)
    {
      this->matrix_free_objects[level]->initialize_dof_vector(level_linearization_vectors[level],
                                                              0 /* dof_index */);
    }
  }
  else
  {
    for(unsigned int level = 0; level <= finest_level; ++level)
    {
      if(level_linearization_vectors[level].size() !=
         this->matrix_free_objects[level]->get_dof_handler(0).n_dofs())
      {
        this->matrix_free_objects[level]->initialize_dof_vector(level_linearization_vectors[level],
                                                                0 /* dof_index */);
      }
    }
  }

  last_level_reports.assign(n_levels, LevelLinearizationReport{});

  if(this->dof_renumbering.empty())
  {
    level_linearization_vectors[finest_level] = fine_vector;
  }
  else
  {
    for(unsigned int i = 0; i < fine_vector.locally_owned_size(); ++i)
    {
      level_linearization_vectors[finest_level].local_element(i) =
        fine_vector.local_element(this->dof_renumbering[i]);
    }
  }

  // Restrict the fine displacement down all levels prior to per-level
  // safeguarding or GlobalQuasiNewton state retention so that damping, zeroing,
  // or retaining an intermediate level does not artificially alter coarser
  // levels.
  this->transfer_from_fine_to_coarse_levels(
    [&](unsigned int const fine_level, unsigned int const coarse_level) {
      this->transfers->interpolate(fine_level,
                                   level_linearization_vectors[coarse_level],
                                   level_linearization_vectors[fine_level]);
    });

  if(nonlinear)
  {
    for(unsigned int level = 0; level <= finest_level; ++level)
    {
      if(this->level_info[level].dealii_tria_level() == dealii::numbers::invalid_unsigned_int)
        constraints_inhomogeneous[level]->distribute(level_linearization_vectors[level]);
    }
  }

  bool const safeguard_coarse_J = nonlinear and (coarse_level_min_jacobian > 0.0);
  bool const check_global_qn =
    nonlinear and (data.invalid_jacobian_treatment == InvalidJacobianTreatment::GlobalQuasiNewton);
  MultigridNumber const tol_J = static_cast<MultigridNumber>(data.jacobian_tolerance);

  {
    auto & rep = last_level_reports[finest_level];
    rep.level  = finest_level;
    rep.degree = this->level_info[finest_level].degree();

    if(nonlinear and (safeguard_coarse_J or check_global_qn or print_level_info))
    {
      auto const            finest_op = this->get_operator_nonlinear(finest_level);
      MultigridNumber const min_J =
        finest_op->min_deformation_jacobian(level_linearization_vectors[finest_level]);
      rep.min_J_raw             = min_J;
      rep.min_J_after_safeguard = min_J;

      if(check_global_qn and min_J <= tol_J)
      {
        rep.retained_previous_state               = true;
        level_linearization_vectors[finest_level] = finest_op->get_solution_linearization();
        rep.min_J_after_safeguard =
          finest_op->min_deformation_jacobian(level_linearization_vectors[finest_level]);
      }
    }
  }

  // Nodal restriction of a curved high-order deformation to a lower-order
  // coarse level (e.g., p = 2, 3 -> p = 1 on thin boundary layers) drops
  // curved edge/face nodes and can artificially invert coarse chords. Apply the
  // integration-point safeguard unconditionally on every coarse level (even
  // when the fine level itself has min J <= 0 on a trial iterate) and share
  // these exact level vectors between `update()` and
  // `update_material_stiffness_scaling()`.
  MultigridNumber const min_safe_coarse_J = static_cast<MultigridNumber>(coarse_level_min_jacobian);
  unsigned int constexpr max_damping_steps = 5;
  MultigridNumber constexpr damping_factor = 0.5;

  for(unsigned int coarse_level = finest_level; coarse_level > 0;)
  {
    --coarse_level;
    auto & vec_coarse = level_linearization_vectors[coarse_level];

    auto & rep = last_level_reports[coarse_level];
    rep.level  = coarse_level;
    rep.degree = this->level_info[coarse_level].degree();

    if(nonlinear)
    {
      auto const      coarse_op    = this->get_operator_nonlinear(coarse_level);
      bool const      need_min_J   = safeguard_coarse_J or check_global_qn or print_level_info;
      MultigridNumber min_J_coarse = need_min_J ? coarse_op->min_deformation_jacobian(vec_coarse) :
                                                  static_cast<MultigridNumber>(1.0);
      rep.min_J_raw                = min_J_coarse;

      if(safeguard_coarse_J)
      {
        for(unsigned int step = 0; min_J_coarse < min_safe_coarse_J and step < max_damping_steps;
            ++step)
        {
          vec_coarse.zero_out_ghost_values();
          vec_coarse *= damping_factor;
          min_J_coarse = coarse_op->min_deformation_jacobian(vec_coarse);
          ++rep.damping_steps;
        }
        if(min_J_coarse < min_safe_coarse_J)
        {
          vec_coarse.zero_out_ghost_values();
          vec_coarse   = 0.0;
          min_J_coarse = 1.0;
          rep.zeroed   = true;
        }
      }

      rep.min_J_after_safeguard = min_J_coarse;

      if(check_global_qn and min_J_coarse <= tol_J)
      {
        rep.retained_previous_state = true;
        vec_coarse                  = coarse_op->get_solution_linearization();
        rep.min_J_after_safeguard   = coarse_op->min_deformation_jacobian(vec_coarse);
      }
    }
  }
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::print_aggregated_level_report() const
{
  if(not pcout.is_active())
    return;

  bool any_action = false;
  for(auto const & rep : last_level_reports)
  {
    if(rep.damping_steps > 0 or rep.zeroed or rep.retained_previous_state or
       rep.min_J_after_safeguard <= data.jacobian_tolerance)
    {
      any_action = true;
      break;
    }
  }

  if(not any_action)
    return;

  pcout << "    [MG levels]";
  for(auto const & rep : last_level_reports)
  {
    if(rep.damping_steps > 0 or rep.zeroed or rep.retained_previous_state or
       rep.min_J_after_safeguard <= data.jacobian_tolerance)
    {
      pcout << " l" << rep.level << "(p=" << rep.degree << "): minJ " << std::fixed
            << std::setprecision(3) << rep.min_J_raw << "->" << rep.min_J_after_safeguard
            << std::defaultfloat;
      if(rep.damping_steps > 0 or rep.zeroed)
        pcout << "(damp=" << rep.damping_steps << ",zero=" << (rep.zeroed ? "y" : "n") << ")";
      if(rep.retained_previous_state)
        pcout << "(retained)";
    }
  }
  pcout << "\n";
}

template<int dim, typename Number>
std::vector<typename MultigridPreconditioner<dim, Number>::LevelLinearizationReport> const &
MultigridPreconditioner<dim, Number>::get_last_level_reports() const
{
  return last_level_reports;
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::update_material_stiffness_scaling(
  VectorType const & displacement)
{
  restrict_linearization_to_levels(displacement);

  this->for_all_levels([&](unsigned int const level) {
    if(nonlinear)
      this->get_operator_nonlinear(level)->update_material_stiffness_scaling(
        &level_linearization_vectors[level]);
    else
      this->get_operator_linear(level)->update_material_stiffness_scaling(
        &level_linearization_vectors[level]);
  });

  this->update_needed = true;
}

template<int dim, typename Number>
void
MultigridPreconditioner<dim, Number>::update_material_fiber_directions(
  VectorType const & displacement)
{
  AssertThrow(nonlinear,
              dealii::ExcMessage("The pull-back of the fiber directions is only implemented "
                                 "for large deformations."));

  restrict_linearization_to_levels(displacement);

  this->for_all_levels([&](unsigned int const level) {
    level_linearization_vectors[level].update_ghost_values();
    this->get_operator_nonlinear(level)->update_material_fiber_directions(
      level_linearization_vectors[level]);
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

      auto const & lvl = this->level_info[level];
      if(not lvl.is_dg())
      {
        auto const & dof_handler = *this->dof_handlers[level];
        if(lvl.dealii_tria_level() == dealii::numbers::invalid_unsigned_int)
        {
          dealii::IndexSet const relevant_dofs =
            dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);
          constraints_inhomogeneous[level]->reinit(dof_handler.locally_owned_dofs(), relevant_dofs);
          dealii::DoFTools::make_hanging_node_constraints(dof_handler,
                                                          *constraints_inhomogeneous[level]);
          if(not this->grid->periodic_face_pairs.empty() and relevant_dofs.n_elements() > 0)
          {
            auto const & periodic_faces = (lvl.h_level() == this->level_info.back().h_level()) ?
                                            this->grid->periodic_face_pairs :
                                            this->grid->coarse_periodic_face_pairs[lvl.h_level()];
            auto         periodic_faces_dof =
              GridUtilities::transform_periodic_face_pairs_to_dof_cell_iterator(periodic_faces,
                                                                                dof_handler);
            dealii::DoFTools::make_periodicity_constraints<dim, dim, MultigridNumber>(
              periodic_faces_dof, *constraints_inhomogeneous[level]);
          }
        }
        else if(not this->grid->periodic_face_pairs.empty())
        {
          dealii::IndexSet const relevant_dofs =
            dealii::DoFTools::extract_locally_relevant_level_dofs(dof_handler, lvl.h_level());
          constraints_inhomogeneous[level]->reinit(dof_handler.locally_owned_mg_dofs(lvl.h_level()),
                                                   relevant_dofs);
          ConstraintUtil::add_periodicity_constraints<dim, MultigridNumber>(
            dof_handler,
            lvl.h_level(),
            this->grid->periodic_face_pairs,
            *constraints_inhomogeneous[level]);
        }
      }
      constraints_inhomogeneous[level]->close();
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
  std::shared_ptr<dealii::hp::QCollection<dim>> quadrature =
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
  Portable::OperatorBase<typename MultigridPreconditionerBase<dim, Number>::MultigridNumber>>
MultigridPreconditioner<dim, Number>::initialize_operator_device(unsigned int const level)
{
  if(nonlinear)
    return Portable::create_quadrature_point_operator<dim, dim, MultigridNumber>(
      *get_operator_nonlinear(level),
      create_material_tangent_evaluator<dim, MultigridNumber>(*get_operator_nonlinear(level)));
  else
    return Portable::create_quadrature_point_operator<dim, dim, MultigridNumber>(
      *get_operator_linear(level));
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
