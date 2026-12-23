/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2023 by the ExaDG authors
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

#ifndef EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_FIBROUS_TISSUE_TEMPLATES_H_
#define EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_FIBROUS_TISSUE_TEMPLATES_H_

// Number of fiber families oriented pairwise symmetric at +-alpha from `E_1` in the `E_1`-`E_2`
// plane. `M_1` is the mean fiber direction, `M_2` lies normal to it in the `E_1`-`E_2` plane.
#define N_FIBER_FAMILIES 2

// deal.II
#include <deal.II/base/vectorization.h>
#include <deal.II/fe/mapping_fe.h>

// ExaDG
#include <exadg/functions_and_boundary_conditions/evaluate_functions.h>
#include <exadg/structure/material/library/incompressible_fibrous_tissue.h>
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>

// ExaDG-Bio
#if EXADG_WITH_EXADG_BIO
#  include <exadg-bio/match_cell_data.h>
#endif

namespace ExaDG
{
namespace Structure
{
template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::IncompressibleFibrousTissue(dealii::MatrixFree<dim, Number> const & matrix_free,
                                            unsigned int const                      dof_index,
                                            unsigned int const                      quad_index,
                                            IncompressibleFibrousTissueData<dim> const & data,
                                            bool const   spatial_integration,
                                            bool const   force_material_residual,
                                            Number const jacobian_tolerance_in)
  : dof_index(dof_index),
    quad_index(quad_index),
    data(data),
    shear_modulus(data.shear_modulus),
    bulk_modulus(data.bulk_modulus),
    fiber_k_1(data.fiber_k_1),
    fiber_k_2(data.fiber_k_2),
    fiber_angle_phi_in_degree(data.fiber_angle_phi_in_degree),
    fiber_H_11(data.fiber_H_11),
    fiber_H_22(data.fiber_H_22),
    fiber_H_33(data.fiber_H_33),
    fiber_switch_limit(data.fiber_switch_limit),
    orientation_vectors_provided(data.e1_orientations != nullptr or
                                 data.e2_orientations != nullptr),
    material_parameters_are_variable(data.shear_modulus_function != nullptr or
                                     data.stiffness_scaling != nullptr),
    robin_k_scaling_is_variable(data.robin_k_scaling != nullptr),
    spatial_integration(spatial_integration),
    force_material_residual(force_material_residual),
    jacobian_tolerance(jacobian_tolerance_in),
    n_q_points_per_cell(matrix_free.get_n_q_points(quad_index)),
    n_active_lanes_per_cell(matrix_free.n_cell_batches(), 0u),
    fiber_switch_mask(matrix_free.n_cell_batches() * matrix_free.get_n_q_points(quad_index) *
                        scalar::size(),
                      static_cast<unsigned char>(0xFFu))
{
  for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
  {
    n_active_lanes_per_cell[cell] =
      static_cast<unsigned char>(matrix_free.n_active_entries_per_cell_batch(cell));
  }
  AssertThrow(data.shear_modulus_function == nullptr or data.stiffness_scaling == nullptr,
              dealii::ExcMessage("Provide either a shear modulus function or a stiffness "
                                 "scaling field, not both."));

  if(robin_k_scaling_is_variable)
  {
    robin_k_scaling_coefficients.initialize(matrix_free,
                                            quad_index,
                                            true /* store_face_data */,
                                            false /* store_cell_based_face_data */);
    robin_k_scaling_coefficients.set_coefficients(dealii::make_vectorized_array<Number>(1.0));
  }

  // initialize (potentially variable) shear modulus
  material_parameters_stored = dealii::make_vectorized_array<Number>(shear_modulus);

  if(material_parameters_are_variable)
  {
    // Allocate vectors for variable coefficients and initialize with constant values.
    // This is an approximation only, but is overwritten in `cell_loop_set_coefficients()`.
    stiffness_scaling_coefficients.initialize(matrix_free, quad_index, false, false);
    stiffness_scaling_coefficients.set_coefficients(dealii::make_vectorized_array<Number>(1.0));
  }

  // Initialize linearization cache and fill with values corresponding to the initial linearization
  // vector assumed to be a zero displacement vector.
  if constexpr(store_scalars(cache_level))
  {
    Jm1_coefficients.initialize(matrix_free, quad_index, false, false);
    Jm1_coefficients.set_coefficients(0.0);

    J_pow_coefficients.initialize(matrix_free, quad_index, false, false);
    J_pow_coefficients.set_coefficients(1.0);

    c1_coefficients.initialize(matrix_free, quad_index, false, false);
    c1_coefficients.set_coefficients(-shear_modulus * ONE_THIRD * static_cast<Number>(dim));
    c2_coefficients.initialize(matrix_free, quad_index, false, false);
    c2_coefficients.set_coefficients(shear_modulus * TWO_NINTHS * static_cast<Number>(dim) +
                                     bulk_modulus);

    // Set scalar linearization data for fiber contribution initially.
    E_i_coefficients.resize(N_FIBER_FAMILIES);
    c3_coefficients.resize(N_FIBER_FAMILIES);
    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      E_i_coefficients[i].initialize(matrix_free, quad_index, false, false);
      E_i_coefficients[i].set_coefficients(0.0);
      c3_coefficients[i].initialize(matrix_free, quad_index, false, false);
      c3_coefficients[i].set_coefficients(2.0 * fiber_k_1);
    }

    if(spatial_integration)
    {
      one_over_J_coefficients.initialize(matrix_free, quad_index, false, false);
      one_over_J_coefficients.set_coefficients(1.0);
    }

    if constexpr(store_tensors(cache_level))
    {
      if(spatial_integration)
      {
        kirchhoff_stress_coefficients.initialize(matrix_free, quad_index, false, false);
        kirchhoff_stress_coefficients.set_coefficients(get_zero_symmetric_tensor<dim, Number>());

        b_coefficients.initialize(matrix_free, quad_index, false, false);
        b_coefficients.set_coefficients(get_identity_symmetric_tensor<dim, Number>());

        // Set tensorial linearization data for fiber contribution initially.
        // Note that these have to be corrected in cell_loop_set_coefficients().
        F_times_H_i_times_FT_coefficients.resize(N_FIBER_FAMILIES);
        for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
        {
          F_times_H_i_times_FT_coefficients[i].initialize(matrix_free, quad_index, false, false);
          F_times_H_i_times_FT_coefficients[i].set_coefficients(
            get_zero_symmetric_tensor<dim, Number>());
        }

        if(force_material_residual)
        {
          gradient_displacement_coefficients.initialize(matrix_free, quad_index, false, false);
          gradient_displacement_coefficients.set_coefficients(get_zero_tensor<dim, Number>());

          second_piola_kirchhoff_stress_coefficients.initialize(matrix_free,
                                                                quad_index,
                                                                false,
                                                                false);
          second_piola_kirchhoff_stress_coefficients.set_coefficients(
            get_zero_symmetric_tensor<dim, Number>());
        }
      }
      else
      {
        gradient_displacement_coefficients.initialize(matrix_free, quad_index, false, false);
        gradient_displacement_coefficients.set_coefficients(get_zero_tensor<dim, Number>());

        F_inv_coefficients.initialize(matrix_free, quad_index, false, false);
        F_inv_coefficients.set_coefficients(get_identity_tensor<dim, Number>());

        C_inv_coefficients.initialize(matrix_free, quad_index, false, false);
        C_inv_coefficients.set_coefficients(get_identity_symmetric_tensor<dim, Number>());

        second_piola_kirchhoff_stress_coefficients.initialize(matrix_free,
                                                              quad_index,
                                                              false,
                                                              false);
        second_piola_kirchhoff_stress_coefficients.set_coefficients(
          get_zero_symmetric_tensor<dim, Number>());
      }
    }
  }

  // Store only the minimal amount for the general case of having a field of
  // material coordinate systems. The mean fiber direction is always needed, since
  // I_i_star(M_1) is used as a fiber switch. However, we need M_2 for postprocessing.
  fiber_direction_M_1.resize(N_FIBER_FAMILIES);
  fiber_direction_M_2.resize(N_FIBER_FAMILIES);
  for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
  {
    fiber_direction_M_1[i].initialize(matrix_free, quad_index, false, false);
    fiber_direction_M_2[i].initialize(matrix_free, quad_index, false, false);
  }

  if constexpr(not store_tensors(cache_level))
  {
    // The structure tensor is reconstructed from M1 and M2 on the fly.
  }
  else
  {
    // The structure tensors are stored for each fiber family.
    fiber_structure_tensor.resize(N_FIBER_FAMILIES);
    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      fiber_structure_tensor[i].initialize(matrix_free, quad_index, false, false);
    }
  }

#if EXADG_WITH_EXADG_BIO
  dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);
  unsigned int const              degree      = dof_handler.get_fe().base_element(0).degree;
  MPI_Comm const &                mpi_comm    = dof_handler.get_mpi_communicator();
  dealii::ConditionalOStream      pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

  // Set default scientific number format.
  pcout << std::scientific << std::setprecision(4);
#endif

  // The vectors created or imported from the binary files in the application
  // increase in h-level and then in p-level (ph-Multigrid expected here).
  std::vector<unsigned int> const & degrees_per_level =
    (data.degree_per_level_ptr != nullptr) ? *data.degree_per_level_ptr : data.degree_per_level;

  if(orientation_vectors_provided)
  {
    AssertThrow(data.e1_orientations != nullptr and data.e2_orientations != nullptr,
                dealii::ExcMessage("Provide orientation DoF vectors for both e1 and e2."));

    AssertThrow(data.e1_orientations->size() > 0,
                dealii::ExcMessage("Provide orientation DoF vectors or `nullptr`."));

    AssertThrow(data.e1_orientations->size() == data.e2_orientations->size(),
                dealii::ExcMessage(
                  "Provide orientation DoF vectors for all levels for e1 and e2."));

    for(unsigned int i = 0; i < data.e1_orientations->size(); ++i)
    {
      AssertThrow((*data.e1_orientations)[i].size() == (*data.e2_orientations)[i].size(),
                  dealii::ExcMessage(
                    "Provide e1 and e2 orientation DoF vectors of equal size for each level."));
    }

    AssertThrow(data.e1_orientations->size() == degrees_per_level.size(),
                dealii::ExcMessage("Provide degree for all levels for e1 and e2."));

    e1_orientation_dof_vector = std::make_shared<VectorType>();
    e2_orientation_dof_vector = std::make_shared<VectorType>();
    matrix_free.initialize_dof_vector(*e1_orientation_dof_vector, dof_index);
    matrix_free.initialize_dof_vector(*e2_orientation_dof_vector, dof_index);

#if EXADG_WITH_EXADG_BIO
    // Read the suitable vector from binary format by matching the initialized vector with the
    // vectors given for all multigrid levels.
    bool found_match = false;
    for(unsigned int i = 0; i < data.e1_orientations->size(); ++i)
    {
      if(e1_orientation_dof_vector->size() == (*data.e1_orientations)[i].size() and
         degree == degrees_per_level[i])
      {
        pcout << "Filling orientation DoF vectors of size " << e1_orientation_dof_vector->size()
              << " (degree = " << degree << ").\n";
        found_match = true;
        e1_orientation_dof_vector->copy_locally_owned_data_from((*data.e1_orientations)[i]);
        e2_orientation_dof_vector->copy_locally_owned_data_from((*data.e2_orientations)[i]);
      }
    }

    e1_orientation_dof_vector->update_ghost_values();
    e2_orientation_dof_vector->update_ghost_values();

    // Dummy data would give wrong results silently or, for orientations, NaN.
    AssertThrow(found_match,
                dealii::ExcMessage("None of the orientation vectors matches size " +
                                   std::to_string(e1_orientation_dof_vector->size()) +
                                   " and degree " + std::to_string(degree) +
                                   ". With adaptive mesh refinement, the vectors of all "
                                   "multigrid levels have to be transferred to the new mesh."));

    pcout << "|E1|_2 = " << e1_orientation_dof_vector->l2_norm() << "\n"
          << "|E2|_2 = " << e2_orientation_dof_vector->l2_norm() << "\n\n";
#else
    AssertThrow(false,
                dealii::ExcMessage("You must link against ExaDG-Bio to enable "
                                   "user-defined material orientations."));
#endif
  }

  if(data.stiffness_scaling != nullptr)
  {
    AssertThrow(data.stiffness_scaling->size() > 0,
                dealii::ExcMessage("Provide stiffness scaling DoF vectors or `nullptr`."));

    AssertThrow(data.stiffness_scaling->size() == degrees_per_level.size(),
                dealii::ExcMessage("Provide degree for all levels for stiffness scaling."));

    stiffness_scaling_dof_vector = std::make_shared<VectorType>();
    matrix_free.initialize_dof_vector(*stiffness_scaling_dof_vector, dof_index);

#if EXADG_WITH_EXADG_BIO
    // Read the suitable vector from binary format by matching the initialized vector with the
    // vectors given for all multigrid levels.
    bool found_match = false;
    for(unsigned int i = 0; i < data.stiffness_scaling->size(); ++i)
    {
      if(stiffness_scaling_dof_vector->size() == (*data.stiffness_scaling)[i].size() and
         degree == degrees_per_level[i])
      {
        pcout << "Filling stiffness scaling DoF vector of size "
              << stiffness_scaling_dof_vector->size() << " (degree = " << degree << ").\n";
        found_match = true;
        stiffness_scaling_dof_vector->copy_locally_owned_data_from((*data.stiffness_scaling)[i]);
      }
    }

    stiffness_scaling_dof_vector->update_ghost_values();

    // Dummy data would give wrong results silently or, for orientations, NaN.
    AssertThrow(found_match,
                dealii::ExcMessage("None of the stiffness scaling vectors matches size " +
                                   std::to_string(stiffness_scaling_dof_vector->size()) +
                                   " and degree " + std::to_string(degree) +
                                   ". With adaptive mesh refinement, the vectors of all "
                                   "multigrid levels have to be transferred to the new mesh."));

    {
      // Compute min, max and mean values of shear modulus.
      Number       min               = 1.0e20;
      Number       max               = -1.0e20;
      Number       mean              = 0.0;
      unsigned int n_nonzero_entries = 0;
      for(unsigned int i = 0; i < stiffness_scaling_dof_vector->locally_owned_size(); ++i)
      {
        Number const & val = stiffness_scaling_dof_vector->local_element(i);
        // Ignore zero entries since only one vector component is filled with data.
        if(std::abs(val) > 0.0)
        {
          if(val < min)
          {
            min = val;
          }
          if(val > max)
          {
            max = val;
          }
          mean += val;
          n_nonzero_entries += 1;
        }
      }
      min  = dealii::Utilities::MPI::min(min, mpi_comm);
      max  = dealii::Utilities::MPI::max(max, mpi_comm);
      mean = dealii::Utilities::MPI::sum(mean, mpi_comm) /
             dealii::Utilities::MPI::sum(n_nonzero_entries, mpi_comm);

      pcout << "  Stiffness scaling DoF vector read with (ignoring zero entries):\n"
            << "  min {eta[|eta| > 0.0]} = " << min << "\n"
            << "  max {eta[|eta| > 0.0]} = " << max << "\n"
            << "  mean{eta[|eta| > 0.0]} = " << mean << "\n\n";
    }
#else
    AssertThrow(false,
                dealii::ExcMessage("You must link against ExaDG-Bio to enable "
                                   "user-defined stiffness scaling."));
#endif
  }

  if(robin_k_scaling_is_variable)
  {
    AssertThrow(data.robin_k_scaling->size() > 0,
                dealii::ExcMessage("Provide Robin parameter scaling DoF vectors or `nullptr`."));

    AssertThrow(data.robin_k_scaling->size() == degrees_per_level.size(),
                dealii::ExcMessage("Provide degree for all levels for `robin_k_scaling`."));

    robin_k_scaling_dof_vector = std::make_shared<VectorType>();
    matrix_free.initialize_dof_vector(*robin_k_scaling_dof_vector, dof_index);

#if EXADG_WITH_EXADG_BIO
    // Read the suitable vector from binary format by matching the initialized vector with the
    // vectors given for all multigrid levels.
    bool found_match = false;
    for(unsigned int i = 0; i < data.robin_k_scaling->size(); ++i)
    {
      if(robin_k_scaling_dof_vector->size() == (*data.robin_k_scaling)[i].size() and
         degree == degrees_per_level[i])
      {
        pcout << "Filling Robin parameter scaling DoF vector of size "
              << robin_k_scaling_dof_vector->size() << " (degree = " << degree << ").\n";
        found_match = true;
        robin_k_scaling_dof_vector->copy_locally_owned_data_from((*data.robin_k_scaling)[i]);
      }
    }

    robin_k_scaling_dof_vector->update_ghost_values();

    // Dummy data would give wrong results silently or, for orientations, NaN.
    AssertThrow(found_match,
                dealii::ExcMessage("None of the Robin parameter scaling vectors matches size " +
                                   std::to_string(robin_k_scaling_dof_vector->size()) +
                                   " and degree " + std::to_string(degree) +
                                   ". With adaptive mesh refinement, the vectors of all "
                                   "multigrid levels have to be transferred to the new mesh."));

    {
      // Compute min, max and mean values of shear modulus.
      Number       min               = 1.0e20;
      Number       max               = -1.0e20;
      Number       mean              = 0.0;
      unsigned int n_nonzero_entries = 0;
      for(unsigned int i = 0; i < robin_k_scaling_dof_vector->locally_owned_size(); ++i)
      {
        Number const & val = robin_k_scaling_dof_vector->local_element(i);
        // Ignore zero entries since only one vector component is filled with data.
        if(std::abs(val) > 0.0)
        {
          if(val < min)
          {
            min = val;
          }
          if(val > max)
          {
            max = val;
          }
          mean += val;
          n_nonzero_entries += 1;
        }
      }
      min  = dealii::Utilities::MPI::min(min, mpi_comm);
      max  = dealii::Utilities::MPI::max(max, mpi_comm);
      mean = dealii::Utilities::MPI::sum(mean, mpi_comm) /
             dealii::Utilities::MPI::sum(n_nonzero_entries, mpi_comm);

      pcout << "  `robin_k_scaling` vector read with (ignoring zero entries):\n"
            << "  min {eta[|eta| > 0.0]} = " << min << "\n"
            << "  max {eta[|eta| > 0.0]} = " << max << "\n"
            << "  mean{eta[|eta| > 0.0]} = " << mean << "\n\n";
    }
#else
    AssertThrow(false,
                dealii::ExcMessage("You must link against ExaDG-Bio to enable "
                                   "user-defined Robin parameter scaling."));
#endif
  }

  // Set the coefficients on the integration point level.
  VectorType dummy;
  matrix_free.loop(&IncompressibleFibrousTissue<dim,
                                                Number,
                                                invalid_jacobian_treatment,
                                                stable_formulation,
                                                cache_level>::cell_loop_set_coefficients,
                   &IncompressibleFibrousTissue<dim,
                                                Number,
                                                invalid_jacobian_treatment,
                                                stable_formulation,
                                                cache_level>::face_loop_set_coefficients,
                   &IncompressibleFibrousTissue<dim,
                                                Number,
                                                invalid_jacobian_treatment,
                                                stable_formulation,
                                                cache_level>::boundary_face_loop_set_coefficients,
                   this,
                   dummy,
                   dummy,
                   false /* zero_dst_vector */);

  // Release vectors after initialization, since cell data is stored. The
  // orientation vectors are kept for update_fiber_directions().
  if(data.stiffness_scaling != nullptr)
  {
    stiffness_scaling_dof_vector.reset();
  }

  if(data.robin_k_scaling != nullptr)
  {
    robin_k_scaling_dof_vector.reset();
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
void
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::cell_loop_set_coefficients(dealii::MatrixFree<dim, Number> const & matrix_free,
                                           VectorType &                            dst,
                                           VectorType const &                      src,
                                           Range const &                           range) const
{
  (void)dst;
  (void)src;

  IntegratorCell integrator(matrix_free, range, dof_index, quad_index);
  IntegratorCell integrator_e1(matrix_free, range, dof_index, quad_index);
  IntegratorCell integrator_e2(matrix_free, range, dof_index, quad_index);
  IntegratorCell integrator_stiffness_scaling(matrix_free, range, dof_index, quad_index);

  // The material coordinate system is initialized constant in the entire domain. Phi is the angle
  // from the circumferential vector `E_1` towards the longitudinal vector `E_2`.
  std::vector<vector>    M_1(N_FIBER_FAMILIES), M_2(N_FIBER_FAMILIES);
  dealii::Tensor<1, dim> E_1_default, E_2_default;
  E_1_default[0] = 1.0;
  E_2_default[1] = 1.0;

  AssertThrow(N_FIBER_FAMILIES <= 2,
              dealii::ExcMessage(
                "Using more than two fiber families, the mean directions overlap."));
  std::vector<Number> fiber_sin_phi(N_FIBER_FAMILIES);
  std::vector<Number> fiber_cos_phi(N_FIBER_FAMILIES);
  for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
  {
    fiber_sin_phi[i] =
      std::sin(pow(-1.0, i + 1) * fiber_angle_phi_in_degree * dealii::numbers::PI / 180.0);
    fiber_cos_phi[i] =
      std::cos(pow(-1.0, i + 1) * fiber_angle_phi_in_degree * dealii::numbers::PI / 180.0);

    M_1[i] = fiber_cos_phi[i] * E_1_default - fiber_sin_phi[i] * E_2_default;
    M_2[i] = fiber_sin_phi[i] * E_1_default + fiber_cos_phi[i] * E_2_default;
  }

  // loop over all cells
  for(unsigned int cell = range.first; cell < range.second; ++cell)
  {
    integrator.reinit(cell);

    if(orientation_vectors_provided)
    {
      integrator_e1.reinit(cell);
      integrator_e1.read_dof_values_plain(*e1_orientation_dof_vector);
      integrator_e1.evaluate(dealii::EvaluationFlags::values);
      integrator_e2.reinit(cell);
      integrator_e2.read_dof_values_plain(*e2_orientation_dof_vector);
      integrator_e2.evaluate(dealii::EvaluationFlags::values);
    }

    if(data.stiffness_scaling != nullptr)
    {
      integrator_stiffness_scaling.reinit(cell);
      integrator_stiffness_scaling.read_dof_values_plain(*stiffness_scaling_dof_vector);
      integrator_stiffness_scaling.evaluate(dealii::EvaluationFlags::values);
    }

    // loop over all quadrature points
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      // Set the stiffness scaling coefficients c(x), which scale the shear
      // modulus, the bulk modulus, and fiber_k_1 alike. Relative to the
      // constant reference `shear_modulus`, since `material_parameters_stored`
      // is overwritten in each evaluation.
      if(material_parameters_are_variable)
      {
        scalar stiffness_scaling;

        if(data.shear_modulus_function != nullptr)
        {
          stiffness_scaling =
            FunctionEvaluator<0, dim, Number>::value(*(data.shear_modulus_function),
                                                     integrator.quadrature_point(q),
                                                     0.0 /*time*/) /
            shear_modulus;
        }
        else if(data.stiffness_scaling != nullptr)
        {
          // Scalar stiffness scaling coefficient is stored in component 0 of the vector-valued DoF
          // vector.
          vector const stiffness_scaling_vec = integrator_stiffness_scaling.get_value(q);

          // Reading in the debug field of f(x) = cos(z) * cos(5*x*y), we can verify correctness.
          bool constexpr check_values_with_debug_field = false;
          if(check_values_with_debug_field)
          {
            dealii::Point<dim, dealii::VectorizedArray<Number>> const q_points =
              integrator_stiffness_scaling.quadrature_point(q);
            if constexpr(dim == 3)
            {
              scalar const val_exact =
                std::cos(q_points[dim - 1]) * std::cos(5.0 * q_points[0] * q_points[1]);
              scalar const & val_approx = stiffness_scaling_vec[0];
              scalar const   rel_error  = std::abs(val_exact - val_approx) / std::abs(val_exact);
              for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(cell); v++)
              {
                if(rel_error[v] > 1e-3)
                {
                  std::cout << "rel_error = " << rel_error[v] << " in (x, y, z) = ("
                            << q_points[0][v] << ", " << q_points[1][v] << ", "
                            << q_points[dim - 1][v] << ") : "
                            << "val_exact = " << val_exact[v] << ", val_approx = " << val_approx[v]
                            << "\n";

                  AssertThrow(false,
                              dealii::ExcMessage("Stored integration point data does not match the "
                                                 "expected analytical function to be provided in "
                                                 "the binary file."));
                }
              }
            }
            else
            {
              AssertThrow(dim == 3, dealii::ExcMessage("Debug field only implemented in 3D."));
            }
          }

          stiffness_scaling = stiffness_scaling_vec[0];
        }
        else
        {
          stiffness_scaling = dealii::make_vectorized_array<Number>(1.0);
          AssertThrow(data.shear_modulus_function == nullptr and data.stiffness_scaling == nullptr,
                      dealii::ExcMessage("Shear modulus function or DoF vector needed "
                                         "to assign spatially varying shear modulus."));
        }

        stiffness_scaling_coefficients.set_coefficient_cell(cell, q, stiffness_scaling);

        if constexpr(store_scalars(cache_level))
        {
          c1_coefficients.set_coefficient_cell(
            cell, q, (-shear_modulus * ONE_THIRD * static_cast<Number>(dim)) * stiffness_scaling);
          c2_coefficients.set_coefficient_cell(
            cell,
            q,
            (shear_modulus * TWO_NINTHS * static_cast<Number>(dim) + bulk_modulus) *
              stiffness_scaling);
          for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
            c3_coefficients[i].set_coefficient_cell(cell, q, (2.0 * fiber_k_1) * stiffness_scaling);
        }
      }

      // Update the fiber mean directions.
      if(orientation_vectors_provided)
      {
        vector const E_1 = normalize_orientation(integrator_e1.get_value(q), E_1_default);
        vector const E_2 = normalize_orientation(integrator_e2.get_value(q), E_2_default);

        for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
        {
          M_1[i] = fiber_cos_phi[i] * E_1 - fiber_sin_phi[i] * E_2;
          M_2[i] = fiber_sin_phi[i] * E_1 + fiber_cos_phi[i] * E_2;
        }
      }
      else
      {
        // The mean fiber directions are never updated after initialization
        // with the default `E_1` and `E_2` vectors.
      }

      // Fill the fiber orientation vectors or the structure tensor directly
      // based on the Euclidean material coordinate system and correct all
      // corresponding stored data initialized wrongly before.
      for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
      {
        fiber_direction_M_1[i].set_coefficient_cell(cell, q, M_1[i]);
        fiber_direction_M_2[i].set_coefficient_cell(cell, q, M_2[i]);
      }

      if constexpr(store_tensors(cache_level))
      {
        for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
        {
          symmetric_tensor const H_i = compute_structure_tensor(M_1[i], M_2[i]);
          fiber_structure_tensor[i].set_coefficient_cell(cell, q, H_i);

          // Update the products with the actual structure tensor.
          if(spatial_integration)
          {
            F_times_H_i_times_FT_coefficients[i].set_coefficient_cell(cell,
                                                                      q,
                                                                      /* I * */ H_i /* * I^T */);
          }
        }
      }
    }
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::Tensor<1, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::normalize_orientation(vector const & E,
                                                                dealii::Tensor<1, dim> const &
                                                                  E_default)
{
  // Guard a potential zero norm, since we want to allow for non-normed
  // orientation vectors given by the user.
  Number constexpr tol = 1e-10;
  scalar const E_norm  = E.norm();

  // factor_default = norm < tol ? 1.0 : 0.0
  scalar const E_default_factor = dealii::compare_and_apply_mask<dealii::SIMDComparison::less_than>(
    E_norm,
    dealii::make_vectorized_array<Number>(static_cast<Number>(tol)),
    dealii::make_vectorized_array<Number>(static_cast<Number>(1.0)),
    dealii::make_vectorized_array<Number>(static_cast<Number>(0.0)));

  // Add tol to norm to make sure we do not get undefined behavior.
  return E_default_factor * E_default +
         ((dealii::make_vectorized_array<Number>(static_cast<Number>(1.0)) - E_default_factor) /
          (E_norm + tol)) *
           E;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
void
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::update_fiber_directions(dealii::MatrixFree<dim, Number> const & matrix_free,
                                        VectorType const &                      displacement) const
{
  VectorType dummy;
  matrix_free.cell_loop(
    &IncompressibleFibrousTissue<dim,
                                 Number,
                                 invalid_jacobian_treatment,
                                 stable_formulation,
                                 cache_level>::cell_loop_update_fiber_directions,
    this,
    dummy,
    displacement);
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
void
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::
  cell_loop_update_fiber_directions(dealii::MatrixFree<dim, Number> const & matrix_free,
                                    VectorType &                            dst,
                                    VectorType const &                      src,
                                    Range const &                           range) const
{
  (void)dst;

  if constexpr(dim == 3)
  {
    IntegratorCell integrator(matrix_free, range, dof_index, quad_index);
    IntegratorCell integrator_e1(matrix_free, range, dof_index, quad_index);
    IntegratorCell integrator_e2(matrix_free, range, dof_index, quad_index);

    // Default orientation as in cell_loop_set_coefficients().
    dealii::Tensor<1, dim> E_1_default, E_2_default;
    E_1_default[0] = 1.0;
    E_2_default[1] = 1.0;

    std::vector<Number> fiber_sin_phi(N_FIBER_FAMILIES);
    std::vector<Number> fiber_cos_phi(N_FIBER_FAMILIES);
    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      fiber_sin_phi[i] =
        std::sin(pow(-1.0, i + 1) * fiber_angle_phi_in_degree * dealii::numbers::PI / 180.0);
      fiber_cos_phi[i] =
        std::cos(pow(-1.0, i + 1) * fiber_angle_phi_in_degree * dealii::numbers::PI / 180.0);
    }

    for(unsigned int cell = range.first; cell < range.second; ++cell)
    {
      integrator.reinit(cell);
      integrator.read_dof_values_plain(src);
      integrator.evaluate(dealii::EvaluationFlags::gradients);

      if(orientation_vectors_provided)
      {
        integrator_e1.reinit(cell);
        integrator_e1.read_dof_values_plain(*e1_orientation_dof_vector);
        integrator_e1.evaluate(dealii::EvaluationFlags::values);
        integrator_e2.reinit(cell);
        integrator_e2.read_dof_values_plain(*e2_orientation_dof_vector);
        integrator_e2.evaluate(dealii::EvaluationFlags::values);
      }

      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        vector E_1, E_2;
        if(orientation_vectors_provided)
        {
          E_1 = normalize_orientation(integrator_e1.get_value(q), E_1_default);
          E_2 = normalize_orientation(integrator_e2.get_value(q), E_2_default);
        }
        else
        {
          for(unsigned int d = 0; d < dim; ++d)
          {
            E_1[d] = E_1_default[d];
            E_2[d] = E_2_default[d];
          }
        }

        tensor F = integrator.get_gradient(q);
        for(unsigned int d = 0; d < dim; ++d)
          F[d][d] += 1.0;
        tensor const F_inv = dealii::invert(F);

        // Normal of the wall surface in the current and reference
        // configuration.
        vector n = cross_product_3d(E_1, E_2);
        n /= n.norm();
        vector N = dealii::transpose(F) * n;
        N /= N.norm();

        for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
        {
          vector const m_1 = fiber_cos_phi[i] * E_1 - fiber_sin_phi[i] * E_2;
          vector       M_1 = F_inv * m_1;
          M_1 /= M_1.norm();
          vector const M_2 = cross_product_3d(N, M_1);

          fiber_direction_M_1[i].set_coefficient_cell(cell, q, M_1);
          fiber_direction_M_2[i].set_coefficient_cell(cell, q, M_2);

          if constexpr(store_tensors(cache_level))
          {
            fiber_structure_tensor[i].set_coefficient_cell(cell,
                                                           q,
                                                           compute_structure_tensor(M_1, M_2));
          }
        }
      }
    }
  }
  else
  {
    (void)matrix_free;
    (void)src;
    (void)range;
    AssertThrow(false,
                dealii::ExcMessage("The pull-back of the fiber directions is only implemented "
                                   "for dim = 3."));
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
void
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::face_loop_set_coefficients(dealii::MatrixFree<dim, Number> const & matrix_free,
                                           VectorType &                            dst,
                                           VectorType const &                      src,
                                           Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;

  // We do not store any coefficients on the inner faces.
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
void
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::
  boundary_face_loop_set_coefficients(dealii::MatrixFree<dim, Number> const & matrix_free,
                                      VectorType &                            dst,
                                      VectorType const &                      src,
                                      Range const &                           range) const
{
  (void)dst;
  (void)src;

  // The boundary face loop is only necessary if the Robin coefficient scaling stored in
  // `robin_k_scaling_coefficients` varies in space. We loop over all boundary faces and interpolate
  // the field given as a vector, whose first component is the Robin parameter scaling. This field
  // is expected to be a volumetric field, and we set the field on *all* boundaries.
  bool const do_boundary_face_loop = robin_k_scaling_is_variable;
  if(do_boundary_face_loop)
  {
    IntegratorFace integrator_robin_k_scaling(
      matrix_free, range, true /* is_interior_face */, dof_index, quad_index);

    // loop over boundary faces and set coeffcients
    for(unsigned int face = range.first; face < range.second; ++face)
    {
      integrator_robin_k_scaling.reinit(face);
      integrator_robin_k_scaling.read_dof_values_plain(*robin_k_scaling_dof_vector);
      integrator_robin_k_scaling.evaluate(dealii::EvaluationFlags::values);

      // loop over all quadrature points
      for(unsigned int q = 0; q < integrator_robin_k_scaling.n_q_points; ++q)
      {
        vector const robin_k_scaling_vec = integrator_robin_k_scaling.get_value(q);

        // Reading in the debug field of f(x) = cos(z) * cos(5*x*y), we can verify correctness.
        bool constexpr overwrite_value = false;
        if constexpr(overwrite_value)
        {
          dealii::Point<dim, dealii::VectorizedArray<Number>> const q_points =
            integrator_robin_k_scaling.quadrature_point(q);

          scalar const robin_k_scaling =
            std::cos(q_points[dim - 1]) * std::cos(5.0 * q_points[0] * q_points[1]);
          robin_k_scaling_coefficients.set_coefficient_face(face, q, robin_k_scaling);
        }
        else
        {
          scalar const robin_k_scaling = robin_k_scaling_vec[0];
          robin_k_scaling_coefficients.set_coefficient_face(face, q, robin_k_scaling);
        }
      }
    }
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
template<bool force_evaluation>
inline dealii::VectorizedArray<Number>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::get_c1(scalar const &           Jm1,
                                                 scalar const &           J_pow,
                                                 symmetric_tensor const & E,
                                                 scalar const &           shear_modulus,
                                                 unsigned int const       cell,
                                                 unsigned int const       q) const
{
  if constexpr(cache_level == CacheLevel::None or force_evaluation)
  {
    if(not material_parameters_are_variable)
    {
      return ((0.5 * bulk_modulus) * compute_JJm1<Number, stable_formulation>(Jm1) -
              shear_modulus * ONE_THIRD * J_pow * compute_I_1<dim, Number, stable_formulation>(E));
    }
    else
    {
      return ((0.5 * bulk_modulus) * stiffness_scaling_coefficients.get_coefficient_cell(cell, q) *
                compute_JJm1<Number, stable_formulation>(Jm1) -
              shear_modulus * ONE_THIRD * J_pow * compute_I_1<dim, Number, stable_formulation>(E));
    }
  }
  else
  {
    return c1_coefficients.get_coefficient_cell(cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
template<bool force_evaluation>
inline dealii::VectorizedArray<Number>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::get_c2(scalar const &           Jm1,
                                                 scalar const &           J_pow,
                                                 symmetric_tensor const & E,
                                                 scalar const &           shear_modulus,
                                                 unsigned int const       cell,
                                                 unsigned int const       q) const
{
  if constexpr(cache_level == CacheLevel::None or force_evaluation)
  {
    if(not material_parameters_are_variable)
    {
      return (bulk_modulus * (compute_JJm1<Number, stable_formulation>(Jm1) + 1.0) +
              TWO_NINTHS * shear_modulus * J_pow * compute_I_1<dim, Number, stable_formulation>(E));
    }
    else
    {
      return (bulk_modulus * stiffness_scaling_coefficients.get_coefficient_cell(cell, q) *
                (compute_JJm1<Number, stable_formulation>(Jm1) + 1.0) +
              TWO_NINTHS * shear_modulus * J_pow * compute_I_1<dim, Number, stable_formulation>(E));
    }
  }
  else
  {
    return c2_coefficients.get_coefficient_cell(cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
template<bool force_evaluation>
inline dealii::VectorizedArray<Number>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::get_c3(vector const &           M_1,
                                                 symmetric_tensor const & E,
                                                 scalar const &           E_i,
                                                 unsigned int const       i,
                                                 unsigned int const       cell,
                                                 unsigned int const       q) const
{
  if constexpr(cache_level == CacheLevel::None or force_evaluation)
  {
    scalar const I_i_star = compute_squared_fiber_stretch<dim, Number, stable_formulation>(M_1, E);

    // fiber_switch = I_i_star < fiber_switch_limit ? 0.0 : 1.0
    scalar const fiber_switch = dealii::compare_and_apply_mask<dealii::SIMDComparison::less_than>(
      I_i_star,
      dealii::make_vectorized_array<Number>(fiber_switch_limit),
      dealii::make_vectorized_array<Number>(static_cast<Number>(0.0)),
      dealii::make_vectorized_array<Number>(static_cast<Number>(1.0)));

    // Enforce an upper bound for the computed value.
    dealii::VectorizedArray<Number> const fiber_k_1_used =
      not material_parameters_are_variable ?
        dealii::make_vectorized_array<Number>(data.fiber_k_1) :
        fiber_k_1 * stiffness_scaling_coefficients.get_coefficient_cell(cell, q);

    return (fiber_switch * (2.0 * fiber_k_1_used) *
            exp_limited<Number>(fiber_k_2 * E_i * E_i,
                                compute_numerical_upper_bound(
                                  fiber_k_1 /* does not account for varying parameter */)));
  }
  else
  {
    return c3_coefficients[i].get_coefficient_cell(cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
template<bool force_evaluation>
inline dealii::VectorizedArray<Number>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::get_J_pow(scalar const &     Jm1,
                                                    unsigned int const cell,
                                                    unsigned int const q) const
{
  if constexpr(cache_level == CacheLevel::None or force_evaluation)
  {
    if constexpr(cache_level == CacheLevel::None)
    {
      // Compute the inverse third root of J^2 via Newton's method:
      //
      // f(x) = x - J^(-2/3) = 0
      // or equivalently
      // f(x) = x^(-3) - J^2 = 0
      // with
      // f'(x) = - 3 x^(-4)
      // and hence the Newton update
      // x_np1 = 4/3 * x_n - J^2/3 * x_n^4.
      //
      // J^(-2/3) = 1 is a good initial guess, since we enforce J = 1
      // implicitly via the constitutive model. We hard-code 3 steps,
      // which were in most tests enough, but might be risky and hence
      // not pay off enough for CacheLevel::ScalarsAndTensors since we are storing
      // related variables anyways.

      scalar const J_sqrd_over_three = ((Jm1 + 2.0) * Jm1 + 1.0) * ONE_THIRD;

      // The first iteration simplifies due to the initial guess x_0 = 1.0,
      // but a one-term Taylor series expansion is more accurate in tests.
      // scalar J_pow = dealii::make_vectorized_array(static_cast<Number>(FOUR_THIRDS));
      // J_pow -= J_sqrd_over_three;
      scalar J_pow = dealii::make_vectorized_array(static_cast<Number>(1.0));
      J_pow -= TWO_THIRDS * Jm1;

      // The remaining Newton iterations are identical.
      scalar J_pow_to_the_fourth = J_pow * J_pow;
      J_pow_to_the_fourth *= J_pow_to_the_fourth;
      J_pow = FOUR_THIRDS * J_pow - J_sqrd_over_three * J_pow_to_the_fourth;

      J_pow_to_the_fourth = J_pow * J_pow;
      J_pow_to_the_fourth *= J_pow_to_the_fourth;
      J_pow = FOUR_THIRDS * J_pow - J_sqrd_over_three * J_pow_to_the_fourth;

      return J_pow;
    }
    else
    {
      return fast_approx_powp1<Number, stable_formulation>(Jm1, static_cast<Number>(-TWO_THIRDS));
    }
  }
  else
  {
    return J_pow_coefficients.get_coefficient_cell(cell, q);
  }
}

// Load the structure tensor (constituents) depending on the cache_level.
// Note that here, we *never* enforce evaluation compared to comparable
// member functions, since the structure tensor or its constituents
// are considered material parameters.
template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
inline dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::compute_structure_tensor(vector const & M_1,
                                                                   vector const & M_2) const
{
  vector M_3 = cross_product_3d(M_1, M_2);
  M_3 /= M_3.norm();

  // The structure tensor is given as:
  // H = H_11 * M1 (x) M1 + H_22 * M2 (x) M2 + H_33 * M3 (x) M3
  // Note that j >= i, since we operate on a `symmetric_tensor`.
  symmetric_tensor result;
  for(unsigned int i = 0; i < dim; ++i)
  {
    for(unsigned int j = i; j < dim; ++j)
    {
      result[i][j] =
        fiber_H_11 * M_1[i] * M_1[j] + fiber_H_22 * M_2[i] * M_2[j] + fiber_H_33 * M_3[i] * M_3[j];
    }
  }

  return result;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
inline dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::get_structure_tensor(vector const & M_1,
                                                               unsigned int   i,
                                                               unsigned int   cell,
                                                               unsigned int   q) const
{
  if constexpr(not store_tensors(cache_level))
  {
    vector const M_2 = fiber_direction_M_2[i].get_coefficient_cell(cell, q);
    return compute_structure_tensor(M_1, M_2);
  }
  else
  {
    (void)M_1;
    return fiber_structure_tensor[i].get_coefficient_cell(cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
template<bool force_evaluation>
inline dealii::VectorizedArray<Number>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::get_E_i(symmetric_tensor const & H_i,
                                                  symmetric_tensor const & E,
                                                  unsigned int const       i,
                                                  unsigned int const       cell,
                                                  unsigned int const       q) const
{
  if constexpr(cache_level == CacheLevel::None or force_evaluation)
  {
    if constexpr(stable_formulation)
    {
      return (2.0 * scalar_product(H_i, E));
    }
    else
    {
      // Note that we add and subtract I to simulate computing C - I.
      symmetric_tensor C = 2.0 * E;
      add_scaled_identity(C, static_cast<Number>(1.0));
      return scalar_product(H_i, C - get_identity_symmetric_tensor<dim, Number>());
    }
  }
  else
  {
    return E_i_coefficients[i].get_coefficient_cell(cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
inline Number
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::compute_numerical_upper_bound(Number const & fiber_k_1)
  const
{
  return (std::max(static_cast<Number>(1e10), dealii::Utilities::fixed_power<3>(fiber_k_1)));
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
void
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::
  do_set_cell_linearization_data(
    std::shared_ptr<CellIntegrator<dim, dim /* n_components */, Number>> const integrator_lin,
    unsigned int const                                                         cell) const
{
  AssertThrow(store_scalars(cache_level),
              dealii::ExcMessage("CacheLevel::Scalars or CacheLevel::ScalarsAndTensors expected."));

  for(unsigned int q = 0; q < integrator_lin->n_q_points; ++q)
  {
    if(material_parameters_are_variable)
    {
      material_parameters_stored =
        stiffness_scaling_coefficients.get_coefficient_cell(cell, q) * shear_modulus;
    }

    tensor Grad_d_lin = integrator_lin->get_gradient(q);
    auto [F, Jm1] =
      compute_modified_F_Jm1<dim, Number, invalid_jacobian_treatment, stable_formulation>(
        Grad_d_lin, jacobian_tolerance);

    // Overwrite computed values with admissible stored ones
    if constexpr(invalid_jacobian_treatment == InvalidJacobianTreatment::LocalQuasiNewton)
    {
      tensor F_old = gradient_displacement_coefficients.get_coefficient_cell(cell, q);
      add_scaled_identity(F_old, static_cast<Number>(1.0));

      bool update_J = false;
      for(unsigned int i = 0; i < Jm1.size(); ++i)
      {
        if(Jm1[i] + 1.0 <= jacobian_tolerance)
        {
          update_J = true;

          for(unsigned int j = 0; j < dim; ++j)
          {
            for(unsigned int k = 0; k < dim; ++k)
            {
              F[j][k][i]          = F_old[j][k][i];
              Grad_d_lin[j][k][i] = F_old[j][k][i];
            }
            Grad_d_lin[j][j][i] -= 1.0;
          }
        }
      }

      if(update_J)
      {
        AssertThrow(stable_formulation == false,
                    dealii::ExcMessage("Storing F_old does not allow for a stable recovery of J."));

        Jm1 = determinant(F) - 1.0;
      }
    }

    Jm1_coefficients.set_coefficient_cell(cell, q, Jm1);

    scalar const J_pow = get_J_pow<true /* force_evaluation */>(Jm1, cell, q);
    J_pow_coefficients.set_coefficient_cell(cell, q, J_pow);

    if(spatial_integration)
    {
      one_over_J_coefficients.set_coefficient_cell(cell, q, 1.0 / (Jm1 + 1.0));
    }

    symmetric_tensor const E =
      compute_E_scaled<dim, Number, Number, stable_formulation>(Grad_d_lin, 1.0);
    scalar const c1 =
      get_c1<true /* force_evaluation */>(Jm1, J_pow, E, material_parameters_stored, cell, q);
    scalar const c2 =
      get_c2<true /* force_evaluation */>(Jm1, J_pow, E, material_parameters_stored, cell, q);

    c1_coefficients.set_coefficient_cell(cell, q, c1);
    c2_coefficients.set_coefficient_cell(cell, q, c2);

    // Fiber and tensorial linearization data.
    if constexpr(cache_level == CacheLevel::Scalars)
    {
      for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
      {
        vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
        vector const           M_2 = fiber_direction_M_2[i].get_coefficient_cell(cell, q);
        symmetric_tensor const H_i = compute_structure_tensor(M_1, M_2);

        scalar const E_i = get_E_i<true /* force_evaluation */>(H_i, E, i, cell, q);
        E_i_coefficients[i].set_coefficient_cell(cell, q, E_i);
        scalar const c3 = get_c3<true /* force_evaluation */>(M_1, E, E_i, i, cell, q);
        c3_coefficients[i].set_coefficient_cell(cell, q, c3);
      }
    }
    else
    {
      tensor const           F_inv = invert(F);
      symmetric_tensor const C_inv = compute_C_inv(F_inv);

      // Set all but the fiber and stress linearization data.
      if(spatial_integration)
      {
        symmetric_tensor const b = compute_H_times_HT(F);
        b_coefficients.set_coefficient_cell(cell, q, b);
        if(force_material_residual)
        {
          gradient_displacement_coefficients.set_coefficient_cell(cell, q, Grad_d_lin);
        }
      }
      else
      {
        gradient_displacement_coefficients.set_coefficient_cell(cell, q, Grad_d_lin);
        F_inv_coefficients.set_coefficient_cell(cell, q, F_inv);
        C_inv_coefficients.set_coefficient_cell(cell, q, C_inv);
      }

      // Set scalar linearization data for fiber contribution and stresses.
      symmetric_tensor S_fiber;
      for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
      {
        vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
        symmetric_tensor const H_i = fiber_structure_tensor[i].get_coefficient_cell(cell, q);

        scalar const E_i = get_E_i<true /* force_evaluation */>(H_i, E, i, cell, q);
        E_i_coefficients[i].set_coefficient_cell(cell, q, E_i);

        scalar const c3 = get_c3<true /* force_evaluation */>(M_1, E, E_i, i, cell, q);
        c3_coefficients[i].set_coefficient_cell(cell, q, c3);

        if(spatial_integration)
        {
          F_times_H_i_times_FT_coefficients[i].set_coefficient_cell(cell,
                                                                    q,
                                                                    compute_push_forward(H_i, F));
        }

        // Note that both stress tensors require S_fiber.
        S_fiber += compute_S_fiber_i(c3, E_i, H_i);
      }

      if(spatial_integration)
      {
        if constexpr(stable_formulation)
        {
          symmetric_tensor const e =
            compute_e_scaled<dim, Number, Number, stable_formulation>(Grad_d_lin, 1.0);
          symmetric_tensor const tau =
            compute_tau_stable(S_fiber, F, e, Jm1, J_pow, material_parameters_stored, cell, q);
          kirchhoff_stress_coefficients.set_coefficient_cell(cell, q, tau);
        }
        else
        {
          symmetric_tensor const tau =
            compute_tau_unstable(S_fiber, F, J_pow, c1, material_parameters_stored);
          kirchhoff_stress_coefficients.set_coefficient_cell(cell, q, tau);
        }
      }

      if(not spatial_integration or force_material_residual)
      {
        if constexpr(stable_formulation)
        {
          S_fiber += compute_S_ground_matrix_stable(
            Grad_d_lin, C_inv, J_pow, Jm1, material_parameters_stored, cell, q);
          second_piola_kirchhoff_stress_coefficients.set_coefficient_cell(cell, q, S_fiber);
        }
        else
        {
          S_fiber += compute_S_ground_matrix_unstable(C_inv, J_pow, c1, material_parameters_stored);
          second_piola_kirchhoff_stress_coefficients.set_coefficient_cell(cell, q, S_fiber);
        }
      }
    }
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::second_piola_kirchhoff_stress(tensor const &
                                                                          gradient_displacement,
                                                                        unsigned int const cell,
                                                                        unsigned int const q) const
{
  if constexpr(cache_level == CacheLevel::None)
  {
    return second_piola_kirchhoff_stress_eval(gradient_displacement, cell, q);
  }
  else if constexpr(cache_level == CacheLevel::Scalars)
  {
    if(material_parameters_are_variable)
    {
      material_parameters_stored =
        stiffness_scaling_coefficients.get_coefficient_cell(cell, q) * shear_modulus;
    }

    tensor const F =
      compute_modified_F<dim, Number, invalid_jacobian_treatment, stable_formulation>(
        gradient_displacement, jacobian_tolerance);
    tensor const           F_inv = invert(F);
    scalar const           Jm1   = Jm1_coefficients.get_coefficient_cell(cell, q);
    symmetric_tensor const C_inv = compute_C_inv(F_inv);
    scalar const           J_pow = get_J_pow<false /* force_evaluation */>(Jm1, cell, q);

    if constexpr(stable_formulation)
    {
      symmetric_tensor S = compute_S_ground_matrix_stable(
        gradient_displacement, C_inv, J_pow, Jm1, material_parameters_stored, cell, q);

      for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
      {
        vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
        vector const           M_2 = fiber_direction_M_2[i].get_coefficient_cell(cell, q);
        symmetric_tensor const H_i = compute_structure_tensor(M_1, M_2);
        scalar const           E_i = E_i_coefficients[i].get_coefficient_cell(cell, q);
        scalar const           c3  = c3_coefficients[i].get_coefficient_cell(cell, q);

        S += compute_S_fiber_i(c3, E_i, H_i);
      }

      return S;
    }
    else
    {
      scalar const c1 = c1_coefficients.get_coefficient_cell(cell, q);

      symmetric_tensor S =
        compute_S_ground_matrix_unstable(C_inv, J_pow, c1, material_parameters_stored);

      for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
      {
        vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
        vector const           M_2 = fiber_direction_M_2[i].get_coefficient_cell(cell, q);
        symmetric_tensor const H_i = compute_structure_tensor(M_1, M_2);
        scalar const           E_i = E_i_coefficients[i].get_coefficient_cell(cell, q);
        scalar const           c3  = c3_coefficients[i].get_coefficient_cell(cell, q);

        S += compute_S_fiber_i(c3, E_i, H_i);
      }

      return S;
    }
  }
  else
  {
    AssertThrow(not store_tensors(cache_level),
                dealii::ExcMessage("CacheLevel::ScalarsAndTensors stores tensorial quantities, "
                                   "use the dedicated function."));

    return second_piola_kirchhoff_stress_coefficients.get_coefficient_cell(cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::second_piola_kirchhoff_stress_eval(tensor const &     gradient_displacement,
                                                   unsigned int const cell,
                                                   unsigned int const q) const
{
  if(material_parameters_are_variable)
  {
    material_parameters_stored =
      stiffness_scaling_coefficients.get_coefficient_cell(cell, q) * shear_modulus;
  }

  auto const [F, Jm1] =
    compute_modified_F_Jm1<dim, Number, invalid_jacobian_treatment, stable_formulation>(
      gradient_displacement, jacobian_tolerance);
  tensor const           F_inv = invert(F);
  symmetric_tensor const C_inv = compute_C_inv(F_inv);
  scalar const           J_pow = get_J_pow<true /* force_evaluation */>(Jm1, cell, q);
  symmetric_tensor const E =
    compute_E_scaled<dim, Number, Number, stable_formulation>(gradient_displacement, 1.0);

  if constexpr(stable_formulation)
  {
    symmetric_tensor S = compute_S_ground_matrix_stable(
      gradient_displacement, C_inv, J_pow, Jm1, material_parameters_stored, cell, q);

    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
      symmetric_tensor const H_i = get_structure_tensor(M_1, i, cell, q);
      scalar const           E_i = get_E_i<true /* force_evaluation */>(H_i, E, i, cell, q);
      scalar const           c3  = get_c3<true /* force_evaluation */>(M_1, E, E_i, i, cell, q);

      S += compute_S_fiber_i(c3, E_i, H_i);
    }

    return S;
  }
  else
  {
    scalar const c1 =
      get_c1<true /* force_evaluation */>(Jm1, J_pow, E, material_parameters_stored, cell, q);

    symmetric_tensor S =
      compute_S_ground_matrix_unstable(C_inv, J_pow, c1, material_parameters_stored);

    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
      symmetric_tensor const H_i = get_structure_tensor(M_1, i, cell, q);
      scalar const           E_i = get_E_i<true /* force_evaluation */>(H_i, E, i, cell, q);
      scalar const           c3  = get_c3<true /* force_evaluation */>(M_1, E, E_i, i, cell, q);

      S += compute_S_fiber_i(c3, E_i, H_i);
    }

    return S;
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::VectorizedArray<Number>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::strain_energy_density_eval(tensor const &
                                                                       gradient_displacement,
                                                                     unsigned int const cell,
                                                                     unsigned int const q) const
{
  scalar const scale = material_parameters_are_variable ?
                         stiffness_scaling_coefficients.get_coefficient_cell(cell, q) :
                         dealii::make_vectorized_array<Number>(static_cast<Number>(1.0));

  auto const [F, Jm1] =
    compute_modified_F_Jm1<dim, Number, invalid_jacobian_treatment, stable_formulation>(
      gradient_displacement, jacobian_tolerance);
  (void)F;

  scalar const           J     = std::max(Jm1 + static_cast<Number>(1.0),
                            dealii::make_vectorized_array<Number>(jacobian_tolerance));
  scalar const           J_pow = get_J_pow<true /* force_evaluation */>(Jm1, cell, q);
  symmetric_tensor const E =
    compute_E_scaled<dim, Number, Number, stable_formulation>(gradient_displacement, 1.0);
  scalar const I_1 = static_cast<Number>(2.0) * trace(E) + static_cast<Number>(dim);

  scalar psi =
    (static_cast<Number>(0.25) * bulk_modulus * scale) *
      (Jm1 * (Jm1 + static_cast<Number>(2.0)) - static_cast<Number>(2.0) * std::log(J)) +
    (static_cast<Number>(0.5) * shear_modulus * scale) * (J_pow * I_1 - static_cast<Number>(dim));

  for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
  {
    vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
    symmetric_tensor const H_i = get_structure_tensor(M_1, i, cell, q);
    scalar const           E_i = get_E_i<true /* force_evaluation */>(H_i, E, i, cell, q);
    scalar const I_i_star = compute_squared_fiber_stretch<dim, Number, stable_formulation>(M_1, E);

    scalar const fiber_switch = dealii::compare_and_apply_mask<dealii::SIMDComparison::less_than>(
      I_i_star,
      dealii::make_vectorized_array<Number>(fiber_switch_limit),
      dealii::make_vectorized_array<Number>(static_cast<Number>(0.0)),
      dealii::make_vectorized_array<Number>(static_cast<Number>(1.0)));

    if(std::abs(fiber_k_2) > static_cast<Number>(1.e-12))
    {
      psi += fiber_switch * (static_cast<Number>(0.5) * fiber_k_1 * scale / fiber_k_2) *
             (exp_limited<Number>(fiber_k_2 * E_i * E_i, compute_numerical_upper_bound(fiber_k_1)) -
              static_cast<Number>(1.0));
    }
    else
    {
      psi += fiber_switch * (static_cast<Number>(0.5) * fiber_k_1 * scale) * (E_i * E_i);
    }
  }

  return psi;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::second_piola_kirchhoff_stress(unsigned int const cell,
                                                                        unsigned int const q) const
{
  if constexpr(not store_tensors(cache_level))
  {
    AssertThrow(store_tensors(cache_level),
                dealii::ExcMessage("This function implements loading a stored stress tensor, but "
                                   "this `cache_level` does not store tensorial quantities."));

    return (std::numeric_limits<Number>::quiet_NaN() *
            get_identity_symmetric_tensor<dim, Number>());
  }
  else
  {
    return second_piola_kirchhoff_stress_coefficients.get_coefficient_cell(cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
inline dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::compute_S_ground_matrix_stable(tensor const &           gradient_displacement,
                                               symmetric_tensor const & C_inv,
                                               scalar const &           J_pow,
                                               scalar const &           Jm1,
                                               scalar const &           shear_modulus,
                                               unsigned int const       cell,
                                               unsigned int const       q) const
{
  symmetric_tensor S =
    compute_E_scaled<dim, Number, scalar, stable_formulation>(gradient_displacement,
                                                              2.0 * shear_modulus * J_pow);

  if(not material_parameters_are_variable)
  {
    add_scaled_identity(S,
                        -ONE_THIRD * trace(S) +
                          (0.5 * bulk_modulus) * compute_JJm1<Number, stable_formulation>(Jm1));
  }
  else
  {
    add_scaled_identity(S,
                        -ONE_THIRD * trace(S) +
                          (0.5 * bulk_modulus *
                           stiffness_scaling_coefficients.get_coefficient_cell(cell, q)) *
                            compute_JJm1<Number, stable_formulation>(Jm1));
  }

  return compute_symmetric_product(C_inv, S);
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
inline dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::compute_S_ground_matrix_unstable(symmetric_tensor const & C_inv,
                                                 scalar const &           J_pow,
                                                 scalar const &           c1,
                                                 scalar const &           shear_modulus) const
{
  symmetric_tensor S = c1 * C_inv;

  add_scaled_identity(S, shear_modulus * J_pow);

  return S;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
inline dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::compute_S_fiber_i(scalar const &           c3,
                                                            scalar const &           E_i,
                                                            symmetric_tensor const & H_i) const
{
  return ((c3 * E_i) * H_i);
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::
  second_piola_kirchhoff_stress_displacement_derivative(tensor const &     gradient_increment,
                                                        tensor const &     gradient_displacement,
                                                        unsigned int const cell,
                                                        unsigned int const q) const
{
  if(material_parameters_are_variable)
  {
    material_parameters_stored =
      stiffness_scaling_coefficients.get_coefficient_cell(cell, q) * shear_modulus;
  }

  if constexpr(cache_level == CacheLevel::None)
  {
    auto const [F, Jm1] =
      compute_modified_F_Jm1<dim, Number, invalid_jacobian_treatment, stable_formulation>(
        gradient_displacement, jacobian_tolerance);
    symmetric_tensor const E =
      compute_E_scaled<dim, Number, Number, stable_formulation>(gradient_displacement, 1.0);
    scalar const J_pow = get_J_pow<false /* force_evaluation */>(Jm1, cell, q);
    scalar const c1 =
      get_c1<false /* force_evaluation */>(Jm1, J_pow, E, material_parameters_stored, cell, q);
    scalar const c2 =
      get_c2<false /* force_evaluation */>(Jm1, J_pow, E, material_parameters_stored, cell, q);
    tensor const           F_inv = invert(F);
    symmetric_tensor const C_inv = compute_C_inv(F_inv);

    tensor const F_inv_times_gradient_increment       = F_inv * gradient_increment;
    scalar const one_over_J_times_Dd_J                = trace(F_inv_times_gradient_increment);
    tensor const transpose_gradient_increment_times_F = transpose(gradient_increment) * F;

    symmetric_tensor Dd_S =
      C_inv * (c2 * one_over_J_times_Dd_J - (TWO_THIRDS * material_parameters_stored * J_pow) *
                                              trace(transpose_gradient_increment_times_F));
    Dd_S += c1 * compute_H_plus_HT(-F_inv_times_gradient_increment * C_inv);
    add_scaled_identity(Dd_S,
                        -material_parameters_stored * TWO_THIRDS * J_pow * one_over_J_times_Dd_J);

    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
      vector const           M_2 = fiber_direction_M_2[i].get_coefficient_cell(cell, q);
      symmetric_tensor const H_i = compute_structure_tensor(M_1, M_2);
      scalar const           E_i = get_E_i<false /* force_evaluation */>(H_i, E, i, cell, q);
      scalar const           c3  = get_c3<false /* force_evaluation */>(M_1, E, E_i, i, cell, q);

      Dd_S += H_i * (c3 * ((2.0 * fiber_k_2) * E_i * E_i + 1.0) *
                     scalar_product(H_i, compute_H_plus_HT(transpose_gradient_increment_times_F)));
    }

    return Dd_S;
  }
  else if constexpr(cache_level == CacheLevel::Scalars)
  {
    tensor const F =
      compute_modified_F<dim, Number, invalid_jacobian_treatment, stable_formulation>(
        gradient_displacement, jacobian_tolerance);
    scalar const           J_pow = J_pow_coefficients.get_coefficient_cell(cell, q);
    scalar const           c1    = c1_coefficients.get_coefficient_cell(cell, q);
    scalar const           c2    = c2_coefficients.get_coefficient_cell(cell, q);
    tensor const           F_inv = invert(F);
    symmetric_tensor const C_inv = compute_C_inv(F_inv);

    tensor const F_inv_times_gradient_increment       = F_inv * gradient_increment;
    scalar const one_over_J_times_Dd_J                = trace(F_inv_times_gradient_increment);
    tensor const transpose_gradient_increment_times_F = transpose(gradient_increment) * F;

    symmetric_tensor Dd_S =
      C_inv * (c2 * one_over_J_times_Dd_J - (TWO_THIRDS * material_parameters_stored * J_pow) *
                                              trace(transpose_gradient_increment_times_F));
    Dd_S += c1 * compute_H_plus_HT(-F_inv_times_gradient_increment * C_inv);
    add_scaled_identity(Dd_S,
                        -material_parameters_stored * TWO_THIRDS * J_pow * one_over_J_times_Dd_J);

    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
      vector const           M_2 = fiber_direction_M_2[i].get_coefficient_cell(cell, q);
      symmetric_tensor const H_i = compute_structure_tensor(M_1, M_2);
      scalar const           E_i = E_i_coefficients[i].get_coefficient_cell(cell, q);
      scalar const           c3  = c3_coefficients[i].get_coefficient_cell(cell, q);

      Dd_S += H_i * (c3 * ((2.0 * fiber_k_2) * E_i * E_i + 1.0) *
                     scalar_product(H_i, compute_H_plus_HT(transpose_gradient_increment_times_F)));
    }

    return Dd_S;
  }
  else
  {
    // Note that we could load F, but F is needed in the nonlinear operator regardless,
    // so we pass it in and use it here instead of loading it twice and not passing it.
    tensor const F =
      compute_modified_F<dim, Number, invalid_jacobian_treatment, stable_formulation>(
        gradient_displacement, jacobian_tolerance);
    scalar const           J_pow = J_pow_coefficients.get_coefficient_cell(cell, q);
    scalar const           c1    = c1_coefficients.get_coefficient_cell(cell, q);
    scalar const           c2    = c2_coefficients.get_coefficient_cell(cell, q);
    tensor const           F_inv = F_inv_coefficients.get_coefficient_cell(cell, q);
    symmetric_tensor const C_inv = C_inv_coefficients.get_coefficient_cell(cell, q);

    tensor const F_inv_times_gradient_increment       = F_inv * gradient_increment;
    scalar const one_over_J_times_Dd_J                = trace(F_inv_times_gradient_increment);
    tensor const transpose_gradient_increment_times_F = transpose(gradient_increment) * F;

    symmetric_tensor Dd_S =
      C_inv * (c2 * one_over_J_times_Dd_J - (TWO_THIRDS * material_parameters_stored * J_pow) *
                                              trace(transpose_gradient_increment_times_F));
    Dd_S += c1 * compute_H_plus_HT(-F_inv_times_gradient_increment * C_inv);
    add_scaled_identity(Dd_S,
                        -material_parameters_stored * TWO_THIRDS * J_pow * one_over_J_times_Dd_J);

    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      symmetric_tensor const H_i = fiber_structure_tensor[i].get_coefficient_cell(cell, q);
      scalar const           E_i = E_i_coefficients[i].get_coefficient_cell(cell, q);
      scalar const           c3  = c3_coefficients[i].get_coefficient_cell(cell, q);

      Dd_S += H_i * (c3 * ((2.0 * fiber_k_2) * E_i * E_i + 1.0) *
                     scalar_product(H_i, compute_H_plus_HT(transpose_gradient_increment_times_F)));
    }

    return Dd_S;
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::kirchhoff_stress(tensor const &     gradient_displacement,
                                                           unsigned int const cell,
                                                           unsigned int const q) const
{
  if constexpr(cache_level == CacheLevel::None)
  {
    return kirchhoff_stress_eval(gradient_displacement, cell, q);
  }
  else if constexpr(cache_level == CacheLevel::Scalars)
  {
    if(material_parameters_are_variable)
    {
      material_parameters_stored =
        stiffness_scaling_coefficients.get_coefficient_cell(cell, q) * shear_modulus;
    }

    symmetric_tensor tau;
    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
      vector const           M_2 = fiber_direction_M_2[i].get_coefficient_cell(cell, q);
      symmetric_tensor const H_i = compute_structure_tensor(M_1, M_2);
      scalar const           E_i = E_i_coefficients[i].get_coefficient_cell(cell, q);
      scalar const           c3  = c3_coefficients[i].get_coefficient_cell(cell, q);

      tau += compute_S_fiber_i(c3, E_i, H_i);
    }

    if constexpr(stable_formulation)
    {
      tensor const F =
        compute_modified_F<dim, Number, invalid_jacobian_treatment, stable_formulation>(
          gradient_displacement, jacobian_tolerance);
      scalar const           Jm1   = Jm1_coefficients.get_coefficient_cell(cell, q);
      scalar const           J_pow = J_pow_coefficients.get_coefficient_cell(cell, q);
      symmetric_tensor const e =
        compute_e_scaled<dim, Number, Number, stable_formulation>(gradient_displacement, 1.0);

      tau = compute_tau_stable(tau, F, e, Jm1, J_pow, material_parameters_stored, cell, q);
    }
    else
    {
      tensor const F =
        compute_modified_F<dim, Number, invalid_jacobian_treatment, stable_formulation>(
          gradient_displacement, jacobian_tolerance);
      scalar const J_pow = J_pow_coefficients.get_coefficient_cell(cell, q);
      scalar const c1    = c1_coefficients.get_coefficient_cell(cell, q);

      tau = compute_tau_unstable(tau, F, J_pow, c1, material_parameters_stored);
    }

    return tau;
  }
  else
  {
    AssertThrow(not store_tensors(cache_level),
                dealii::ExcMessage("CacheLevel::ScalarsAndTensors stores tensorial quantities, "
                                   "use the dedicated function."));

    return kirchhoff_stress_coefficients.get_coefficient_cell(cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::kirchhoff_stress_eval(tensor const &
                                                                  gradient_displacement,
                                                                unsigned int const cell,
                                                                unsigned int const q) const
{
  if(material_parameters_are_variable)
  {
    material_parameters_stored =
      stiffness_scaling_coefficients.get_coefficient_cell(cell, q) * shear_modulus;
  }

  symmetric_tensor const E =
    compute_E_scaled<dim, Number, Number, stable_formulation>(gradient_displacement, 1.0);

  symmetric_tensor tau;
  for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
  {
    vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
    symmetric_tensor const H_i = get_structure_tensor(M_1, i, cell, q);
    scalar const           E_i = get_E_i<true /* force_evaluation */>(H_i, E, i, cell, q);
    scalar const           c3  = get_c3<true /* force_evaluation */>(M_1, E, E_i, i, cell, q);

    tau += compute_S_fiber_i(c3, E_i, H_i);
  }

  auto const [F, Jm1] =
    compute_modified_F_Jm1<dim, Number, invalid_jacobian_treatment, stable_formulation>(
      gradient_displacement, jacobian_tolerance);

  scalar const J_pow = get_J_pow<true /* force_evaluation */>(Jm1, cell, q);
  if constexpr(stable_formulation)
  {
    symmetric_tensor const e =
      compute_e_scaled<dim, Number, Number, stable_formulation>(gradient_displacement, 1.0);
    tau = compute_tau_stable(tau, F, e, Jm1, J_pow, material_parameters_stored, cell, q);
  }
  else
  {
    scalar const c1 =
      get_c1<true /* force_evaluation */>(Jm1, J_pow, E, material_parameters_stored, cell, q);
    tau = compute_tau_unstable(tau, F, J_pow, c1, material_parameters_stored);
  }

  return tau;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::kirchhoff_stress(unsigned int const cell,
                                                           unsigned int const q) const
{
  if constexpr(not store_tensors(cache_level))
  {
    AssertThrow(store_tensors(cache_level),
                dealii::ExcMessage("This function implements loading a stored stress tensor, but "
                                   "this `cache_level` does not store tensorial quantities."));

    return (std::numeric_limits<Number>::quiet_NaN() *
            get_identity_symmetric_tensor<dim, Number>());
  }
  else
  {
    return kirchhoff_stress_coefficients.get_coefficient_cell(cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
inline dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::compute_tau_stable(symmetric_tensor const & S_fiber,
                                                             tensor const &           F,
                                                             symmetric_tensor const & e,
                                                             scalar const &           Jm1,
                                                             scalar const &           J_pow,
                                                             scalar const &           shear_modulus,
                                                             unsigned int const       cell,
                                                             unsigned int const       q) const
{
  // Assume that `S_fiber` holds fiber term pull-back, i.e.,
  // sum_(j=4,6) c_3 * E_i * H_i
  // to apply the push-forward only once for the sum of all terms.

  // Push forward fiber contribution.
  symmetric_tensor tau = compute_push_forward(S_fiber, F);

  // Add remaining terms.
  tau += (2.0 * shear_modulus * J_pow) * e;

  if(not material_parameters_are_variable)
  {
    add_scaled_identity(tau,
                        -TWO_THIRDS * shear_modulus * J_pow * trace(e) +
                          (0.5 * bulk_modulus) * compute_JJm1<Number, stable_formulation>(Jm1));
  }
  else
  {
    add_scaled_identity(tau,
                        -TWO_THIRDS * shear_modulus * J_pow * trace(e) +
                          (0.5 * bulk_modulus *
                           stiffness_scaling_coefficients.get_coefficient_cell(cell, q)) *
                            compute_JJm1<Number, stable_formulation>(Jm1));
  }

  return tau;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
inline dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::compute_tau_unstable(symmetric_tensor const & S_fiber,
                                                               tensor const &           F,
                                                               scalar const &           J_pow,
                                                               scalar const &           c1,
                                                               scalar const & shear_modulus) const
{
  // Assume that `S_fiber` holds fiber term pull-back, i.e.,
  // sum_(j=4,6) c_3 * E_i * H_i
  // to apply the push-forward only once for the sum of all terms.
  symmetric_tensor tau = S_fiber;

  // Add isochoric term, i.e.,
  // mu * J^(-2/3) * I
  // to apply push forward in next step.
  add_scaled_identity(tau, shear_modulus * J_pow);

  // Push forward the summed terms.
  tau = compute_push_forward(tau, F);

  // Add the remaining term.
  add_scaled_identity(tau, c1);

  return tau;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::contract_with_J_times_C(symmetric_tensor const & symmetric_gradient_increment,
                                        tensor const &           gradient_displacement,
                                        unsigned int const       cell,
                                        unsigned int const       q) const
{
  if(material_parameters_are_variable)
  {
    material_parameters_stored =
      stiffness_scaling_coefficients.get_coefficient_cell(cell, q) * shear_modulus;
  }

  if constexpr(cache_level == CacheLevel::None)
  {
    auto const [F, Jm1] =
      compute_modified_F_Jm1<dim, Number, invalid_jacobian_treatment, stable_formulation>(
        gradient_displacement, jacobian_tolerance);
    symmetric_tensor const E =
      compute_E_scaled<dim, Number, Number, stable_formulation>(gradient_displacement, 1.0);
    symmetric_tensor const b     = compute_H_times_HT(F);
    scalar const           J_pow = get_J_pow<false /* force_evaluation */>(Jm1, cell, q);
    scalar const           c1 =
      get_c1<false /* force_evaluation */>(Jm1, J_pow, E, material_parameters_stored, cell, q);
    scalar const c2 =
      get_c2<false /* force_evaluation */>(Jm1, J_pow, E, material_parameters_stored, cell, q);

    symmetric_tensor result = symmetric_gradient_increment * (-2.0 * c1);
    scalar const     c_iso  = -TWO_THIRDS * material_parameters_stored * J_pow;
    result += (c_iso * trace(symmetric_gradient_increment)) * b;
    add_scaled_identity(result,
                        c2 * trace(symmetric_gradient_increment) +
                          c_iso * scalar_product(b, symmetric_gradient_increment));

    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
      vector const           M_2 = fiber_direction_M_2[i].get_coefficient_cell(cell, q);
      symmetric_tensor const H_i = compute_structure_tensor(M_1, M_2);
      scalar const           E_i = get_E_i<false /* force_evaluation */>(H_i, E, i, cell, q);
      scalar const           c3  = get_c3<false /* force_evaluation */>(M_1, E, E_i, i, cell, q);
      symmetric_tensor const F_times_H_i_times_FT = compute_push_forward(H_i, F);

      result += (c3 * ((4.0 * fiber_k_2) * E_i * E_i + 2.0) *
                 scalar_product(F_times_H_i_times_FT, symmetric_gradient_increment)) *
                F_times_H_i_times_FT;
    }

    bound_tensor(result,
                 compute_numerical_upper_bound(
                   fiber_k_1 /* does not account for varying parameter */));
    return result;
  }
  else if constexpr(cache_level == CacheLevel::Scalars)
  {
    tensor const F =
      compute_modified_F<dim, Number, invalid_jacobian_treatment, stable_formulation>(
        gradient_displacement, jacobian_tolerance);
    symmetric_tensor const b     = compute_H_times_HT(F);
    scalar const           J_pow = J_pow_coefficients.get_coefficient_cell(cell, q);
    scalar const           c1    = c1_coefficients.get_coefficient_cell(cell, q);
    scalar const           c2    = c2_coefficients.get_coefficient_cell(cell, q);

    symmetric_tensor result = symmetric_gradient_increment * (-2.0 * c1);
    scalar const     c_iso  = -TWO_THIRDS * material_parameters_stored * J_pow;
    result += (c_iso * trace(symmetric_gradient_increment)) * b;
    add_scaled_identity(result,
                        c2 * trace(symmetric_gradient_increment) +
                          c_iso * scalar_product(b, symmetric_gradient_increment));

    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      vector const           M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
      vector const           M_2 = fiber_direction_M_2[i].get_coefficient_cell(cell, q);
      symmetric_tensor const H_i = compute_structure_tensor(M_1, M_2);
      scalar const           E_i = E_i_coefficients[i].get_coefficient_cell(cell, q);
      scalar const           c3  = c3_coefficients[i].get_coefficient_cell(cell, q);
      symmetric_tensor const F_times_H_i_times_FT = compute_push_forward(H_i, F);

      result += (c3 * ((4.0 * fiber_k_2) * E_i * E_i + 2.0) *
                 scalar_product(F_times_H_i_times_FT, symmetric_gradient_increment)) *
                F_times_H_i_times_FT;
    }

    bound_tensor(result,
                 compute_numerical_upper_bound(
                   fiber_k_1 /* does not account for varying parameter */));
    return result;
  }
  else
  {
    AssertThrow(not store_tensors(cache_level),
                dealii::ExcMessage(
                  "This function is not the optimal choice for CacheLevel::ScalarsAndTensors."));

    return contract_with_J_times_C(symmetric_gradient_increment, cell, q);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::contract_with_J_times_C(symmetric_tensor const &
                                                                    symmetric_gradient_increment,
                                                                  unsigned int const cell,
                                                                  unsigned int const q) const
{
  if(material_parameters_are_variable)
  {
    material_parameters_stored =
      stiffness_scaling_coefficients.get_coefficient_cell(cell, q) * shear_modulus;
  }

  if constexpr(not store_tensors(cache_level))
  {
    AssertThrow(store_tensors(cache_level),
                dealii::ExcMessage("This function requires CacheLevel::ScalarsAndTensors."));

    return (std::numeric_limits<Number>::quiet_NaN() *
            get_identity_symmetric_tensor<dim, Number>());
  }
  else
  {
    symmetric_tensor const b     = b_coefficients.get_coefficient_cell(cell, q);
    scalar const           J_pow = J_pow_coefficients.get_coefficient_cell(cell, q);
    scalar const           c1    = c1_coefficients.get_coefficient_cell(cell, q);
    scalar const           c2    = c2_coefficients.get_coefficient_cell(cell, q);

    symmetric_tensor result = symmetric_gradient_increment * (-2.0 * c1);
    scalar const     c_iso  = -TWO_THIRDS * material_parameters_stored * J_pow;
    result += (c_iso * trace(symmetric_gradient_increment)) * b;
    add_scaled_identity(result,
                        c2 * trace(symmetric_gradient_increment) +
                          c_iso * scalar_product(b, symmetric_gradient_increment));

    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      scalar const           E_i = E_i_coefficients[i].get_coefficient_cell(cell, q);
      scalar const           c3  = c3_coefficients[i].get_coefficient_cell(cell, q);
      symmetric_tensor const F_times_H_i_times_FT =
        F_times_H_i_times_FT_coefficients[i].get_coefficient_cell(cell, q);

      result += (c3 * ((4.0 * fiber_k_2) * E_i * E_i + 2.0) *
                 scalar_product(F_times_H_i_times_FT, symmetric_gradient_increment)) *
                F_times_H_i_times_FT;
    }

    bound_tensor(result,
                 compute_numerical_upper_bound(
                   fiber_k_1 /* does not account for varying parameter */));
    return result;
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::VectorizedArray<Number>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::one_over_J(unsigned int const cell,
                                                     unsigned int const q) const
{
  AssertThrow(spatial_integration and store_scalars(cache_level),
              dealii::ExcMessage("Cannot access precomputed one_over_J."));

  return (one_over_J_coefficients.get_coefficient_cell(cell, q));
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::Tensor<2, dim, dealii::VectorizedArray<Number>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::gradient_displacement(unsigned int const cell,
                                                                unsigned int const q) const
{
  if constexpr(not store_tensors(cache_level))
  {
    AssertThrow(store_tensors(cache_level),
                dealii::ExcMessage("Cannot access precomputed deformation gradient."));
  }

  return (gradient_displacement_coefficients.get_coefficient_cell(cell, q));
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
std::vector<dealii::Tensor<1, dim, dealii::VectorizedArray<Number>>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::get_material_orientation_E1_E2(unsigned int const cell,
                                                                         unsigned int const q) const
{
  // The fiber families just differ in the fiber angle relative to the `E_1` direction towards
  // `E_2`, use any to compute the material orientation as all pairs of `M_1` and `M_2` are based
  // on the same material orientation defined via `E_1` and `E_2`.
  unsigned int constexpr fiber_idx = 0;

  vector const M_1 = fiber_direction_M_1[fiber_idx].get_coefficient_cell(cell, q);
  vector const M_2 = fiber_direction_M_2[fiber_idx].get_coefficient_cell(cell, q);

  Number const fiber_sin_phi =
    std::sin(pow(-1.0, fiber_idx + 1) * fiber_angle_phi_in_degree * dealii::numbers::PI / 180.0);
  Number const fiber_cos_phi =
    std::cos(pow(-1.0, fiber_idx + 1) * fiber_angle_phi_in_degree * dealii::numbers::PI / 180.0);

  // We computed the mean fiber directions as
  // M_1 = fiber_cos_phi * E_1 - fiber_sin_phi * E_2
  // M_2 = fiber_sin_phi * E_1 + fiber_cos_phi * E_2
  // such that we get
  // E_1 = fiber_cos_phi * M_1 + fiber_sin_phi * M_2
  // E_2 = fiber_cos_phi * M_2 - fiber_sin_phi * M_1

  std::vector<vector> E1_E2 = {fiber_cos_phi * M_1 + fiber_sin_phi * M_2,
                               fiber_cos_phi * M_2 - fiber_sin_phi * M_1};

  return E1_E2;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
std::vector<dealii::Tensor<1, dim, dealii::VectorizedArray<Number>>>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::get_mean_fiber_directions_M1(unsigned int const cell,
                                                                       unsigned int const q) const
{
  std::vector<vector> M_1(N_FIBER_FAMILIES);
  for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
  {
    M_1[i] = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
  }

  return M_1;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
dealii::VectorizedArray<Number>
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::get_robin_k_scaling(unsigned int const face,
                                                              unsigned int const q) const
{
  if(robin_k_scaling_is_variable)
  {
    return robin_k_scaling_coefficients.get_coefficient_face(face, q);
  }
  else
  {
    // Avoid loading coefficients even if coefficients are initialized with 1.0. Branching here
    // is easily predictable as it is constant for an entire simulation.
    return dealii::make_vectorized_array<Number>(1.0);
  }
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
unsigned long long
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::update_cell_fiber_switch_state(IntegratorCell const & integrator,
                                               unsigned int const     cell) const
{
  if(cell >= n_active_lanes_per_cell.size())
    return 0;

  unsigned int const n_lanes = n_active_lanes_per_cell[cell];
  unsigned int const n_q     = std::min(integrator.n_q_points, n_q_points_per_cell);
  unsigned long long changes = 0;

  for(unsigned int q = 0; q < n_q; ++q)
  {
    symmetric_tensor const E =
      compute_E_scaled<dim, Number, Number, stable_formulation>(integrator.get_gradient(q), 1.0);

    scalar I_star[N_FIBER_FAMILIES];
    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      vector const M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
      I_star[i]        = compute_squared_fiber_stretch<dim, Number, stable_formulation>(M_1, E);
    }

    std::size_t const base =
      (static_cast<std::size_t>(cell) * n_q_points_per_cell + q) * scalar::size();
    for(unsigned int v = 0; v < n_lanes; ++v)
    {
      unsigned char curr = 0u;
      for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
      {
        if(not(I_star[i][v] < fiber_switch_limit))
          curr = static_cast<unsigned char>(curr | static_cast<unsigned char>(1u << i));
      }
      unsigned char const prev    = fiber_switch_mask[base + v];
      fiber_switch_mask[base + v] = curr;
      if(prev != static_cast<unsigned char>(0xFFu) and prev != curr)
        ++changes;
    }
  }

  return changes;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
unsigned long long
IncompressibleFibrousTissue<
  dim,
  Number,
  invalid_jacobian_treatment,
  stable_formulation,
  cache_level>::count_cell_fiber_switch_differences(IntegratorCell const & integrator,
                                                    unsigned int const     cell) const
{
  if(cell >= n_active_lanes_per_cell.size())
    return 0;

  unsigned int const n_lanes = n_active_lanes_per_cell[cell];
  unsigned int const n_q     = std::min(integrator.n_q_points, n_q_points_per_cell);
  unsigned long long diffs   = 0;

  for(unsigned int q = 0; q < n_q; ++q)
  {
    symmetric_tensor const E =
      compute_E_scaled<dim, Number, Number, stable_formulation>(integrator.get_gradient(q), 1.0);

    scalar I_star[N_FIBER_FAMILIES];
    for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
    {
      vector const M_1 = fiber_direction_M_1[i].get_coefficient_cell(cell, q);
      I_star[i]        = compute_squared_fiber_stretch<dim, Number, stable_formulation>(M_1, E);
    }

    std::size_t const base =
      (static_cast<std::size_t>(cell) * n_q_points_per_cell + q) * scalar::size();
    for(unsigned int v = 0; v < n_lanes; ++v)
    {
      unsigned char const prev = fiber_switch_mask[base + v];
      if(prev == static_cast<unsigned char>(0xFFu))
        continue;

      unsigned char curr = 0u;
      for(unsigned int i = 0; i < N_FIBER_FAMILIES; ++i)
      {
        if(not(I_star[i][v] < fiber_switch_limit))
          curr = static_cast<unsigned char>(curr | static_cast<unsigned char>(1u << i));
      }
      if(prev != curr)
        ++diffs;
    }
  }

  return diffs;
}

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
void
IncompressibleFibrousTissue<dim,
                            Number,
                            invalid_jacobian_treatment,
                            stable_formulation,
                            cache_level>::reset_fiber_switch_state() const
{
  std::fill(fiber_switch_mask.begin(), fiber_switch_mask.end(), static_cast<unsigned char>(0xFFu));
}

// clang-format off
// InvalidJacobianTreatment::GlobalQuasiNewton uses the instances with
// InvalidJacobianTreatment::None, since the integration points are treated
// identically. InvalidJacobianTreatment::LocalQuasiNewton requires
// stable_formulation == false and CacheLevel::ScalarsAndTensors.

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_FIBROUS_TISSUE_TEMPLATES_H_ */
