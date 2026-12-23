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

#ifndef EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_NONLINEAR_OPERATOR_TEMPLATES_H_
#define EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_NONLINEAR_OPERATOR_TEMPLATES_H_

// ExaDG
#include <exadg/grid/mapping_mixed.h>
#include <exadg/postprocessor/write_output.h>
#include <exadg/structure/spatial_discretization/operators/boundary_conditions.h>
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>
#include <exadg/structure/spatial_discretization/operators/nonlinear_operator.h>

// ExaDG-Bio
#if EXADG_WITH_EXADG_BIO
#  include <exadg-bio/match_cell_data.h>
#endif

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::initialize_derived()
{
  integrator_lin.reset();
  integrator_lin_face.reset();
  displacement_lin_state_id = 0;
  cache_state_id            = 0;
  stiffness_state_id        = 0;
  cache_stiffness_state_id  = 0;

  if(this->operator_data.problem_type == ProblemType::InverseAnalysis)
  {
    this->matrix_free->initialize_dof_vector(shift_vector, this->operator_data.dof_index);
  }

  if(this->operator_data.spatial_integration or
     this->operator_data.problem_type == ProblemType::InverseAnalysis)
  {
    // A deep copy of the `matrix_free` object is required to update the
    // underlying mapping.
    this->matrix_free_spatial.copy_from(*this->matrix_free);

    // The spatial mapping is based on the linearization vector and the
    // undeformed mapping. This mapping is also used to store the mapping to the
    // (iteratively computed) stress-free reference configuration in the inverse
    // analysis setting.
    this->mapping_spatial =
      std::make_shared<MappingDoFVector<dim, Number>>(this->operator_data.mapping_degree);

    if(this->operator_data.spatial_integration and
       (not this->operator_data.force_material_residual))
    {
      this->matrix_free_spatial_eval.copy_from(*this->matrix_free);
      this->mapping_spatial_eval =
        std::make_shared<MappingDoFVector<dim, Number>>(this->operator_data.mapping_degree);
      this->matrix_free->initialize_dof_vector(displacement_eval, this->operator_data.dof_index);
    }
  }

  // integrator_lin always refers to evaluation in the reference configuration.
  // In the inverse analysis, this is the (iteratively computed) reference
  // configuration of `matrix_free_spatial`, in which the residual and the
  // linearized operator are evaluated. The `FEEvaluation` objects read the
  // mapping data in `reinit()`, such that they remain valid when the mapping of
  // `matrix_free_spatial` is updated.
  dealii::MatrixFree<dim, Number> const & matrix_free_lin =
    this->operator_data.problem_type == ProblemType::InverseAnalysis ? this->matrix_free_spatial :
                                                                       *this->matrix_free;

  integrator_lin = std::make_shared<CellIntegratorMixed<dim, dim, Number>>(
    matrix_free_lin, this->operator_data.dof_index_inhomogeneous, this->operator_data.quad_index);

  // It should not make a difference here whether we use `dof_index` or
  // `dof_index_inhomogeneous` at this point.
  this->matrix_free->initialize_dof_vector(displacement_lin, this->operator_data.dof_index);

  // The follower loads, i.e., the tractions and the exterior pressure pulled
  // back to the reference configuration, are linearized for the residual
  // evaluated in the reference configuration. The linearized operator then
  // needs the gradient of the increment on boundary faces.
  follower_load_tangent_implemented =
    this->operator_data.pull_back_traction and (not this->operator_data.spatial_integration);
  if(follower_load_tangent_implemented)
  {
    integrator_lin_face = std::make_shared<FaceIntegratorMixed<dim, dim, Number>>(
      matrix_free_lin,
      true,
      this->operator_data.dof_index_inhomogeneous,
      this->operator_data.quad_index);

    this->integrator_flags.face_evaluate |= dealii::EvaluationFlags::gradients;
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::evaluate_nonlinear(VectorType & dst, VectorType const & src) const
{
  bool const spatial_integration_residual =
    this->operator_data.spatial_integration and (not this->operator_data.force_material_residual);
  if(spatial_integration_residual)
  {
    AssertThrow(this->operator_data.pull_back_traction == false,
                dealii::ExcMessage("Neumann data expected in respective "
                                   "configuration for comparison."));
    AssertThrow(this->operator_data.problem_type != ProblemType::InverseAnalysis,
                dealii::ExcMessage("The combination of an inverse analysis problem "
                                   "and spatial integration is not supported."));
    AssertThrow(this->mapping_undeformed.get() != nullptr,
                dealii::ExcMessage("mapping_undeformed not initialized."));

    // Evaluate the spatial-configuration residual on a dedicated evaluation
    // vector and spatial mapping so that `displacement_lin`, `matrix_free_spatial`,
    // and the cached integration-point linearization data remain untouched.
    displacement_eval = src;
    displacement_eval.update_ghost_values();
    this->mapping_spatial_eval->initialize_mapping_from_dof_vector(
      this->mapping_undeformed.get(),
      displacement_eval,
      this->matrix_free->get_dof_handler(this->operator_data.dof_index));
    this->matrix_free_spatial_eval.update_mapping(*mapping_spatial_eval->get_mapping());

    this->matrix_free_spatial_eval.loop(&This::cell_loop_nonlinear,
                                        &This::face_loop_empty,
                                        &This::boundary_face_loop_nonlinear,
                                        this,
                                        dst,
                                        src,
                                        true /* zero_dst_vector */);
  }
  else if(this->operator_data.problem_type == ProblemType::InverseAnalysis)
  {
    this->matrix_free_spatial.loop(&This::cell_loop_nonlinear,
                                   &This::face_loop_empty,
                                   &This::boundary_face_loop_nonlinear,
                                   this,
                                   dst,
                                   src,
                                   true /* zero_dst_vector */);
  }
  else
  {
    this->matrix_free->loop(&This::cell_loop_nonlinear,
                            &This::face_loop_empty,
                            &This::boundary_face_loop_nonlinear,
                            this,
                            dst,
                            src,
                            true /* zero_dst_vector */);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::evaluate_robin_spring(VectorType &       dst,
                                                      VectorType const & src) const
{
  AssertThrow(not this->operator_data.spatial_integration,
              dealii::ExcMessage("Robin spring evaluation not implemented for spatial "
                                 "integration."));

  // The residual is integrated in the current reference configuration in the
  // inverse analysis, see evaluate_nonlinear(). `face_loop_empty()` does
  // nothing and serves as cell loop as well.
  dealii::MatrixFree<dim, Number> const & matrix_free =
    this->operator_data.problem_type == ProblemType::InverseAnalysis ? this->matrix_free_spatial :
                                                                       *this->matrix_free;
  matrix_free.loop(&This::face_loop_empty,
                   &This::face_loop_empty,
                   &This::boundary_face_loop_robin_spring,
                   this,
                   dst,
                   src,
                   true /* zero_dst_vector */);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::evaluate_unconstrained_internal_residual(
  VectorType &       dst,
  VectorType const & src) const
{
  AssertThrow(not this->is_dg,
              dealii::ExcMessage("evaluate_unconstrained_internal_residual supports CG only."));

  this->matrix_free->cell_loop(
    &This::cell_loop_nonlinear_unconstrained, this, dst, src, true /* zero_dst_vector */);
}

template<int dim, typename Number>
bool
NonLinearOperator<dim, Number>::valid_deformation(VectorType const & displacement) const
{
  Number dst = 0.0;

  // dst has to remain zero for a valid deformation state
  this->matrix_free->cell_loop(
    &This::cell_loop_valid_deformation, this, dst, displacement, false /* zero_dst_vector */);

  // sum over all MPI processes
  Number valid = 0.0;
  valid        = dealii::Utilities::MPI::sum(dst, displacement.get_mpi_communicator());

  return (valid == 0.0);
}

template<int dim, typename Number>
Number
NonLinearOperator<dim, Number>::min_deformation_jacobian(VectorType const & displacement) const
{
  Number local_min = std::numeric_limits<Number>::max();

  this->matrix_free->cell_loop(&This::cell_loop_min_deformation_jacobian,
                               this,
                               local_min,
                               displacement,
                               false /* zero_dst_vector */);

  return dealii::Utilities::MPI::min(local_min, displacement.get_mpi_communicator());
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::set_mapping_undeformed(
  std::shared_ptr<dealii::Mapping<dim> const> mapping) const
{
  this->mapping_undeformed = mapping;
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::set_solution_linearization(
  VectorType const & vector,
  bool const         update_cell_data,
  bool const         update_mapping,
  bool const         update_matrix_if_necessary) const
{
  // Check for valid deformation state.
  bool const valid_deformation_field = valid_deformation(vector);
  if(not valid_deformation_field and this->operator_data.warn_on_invalid_jacobian)
  {
    if(dealii::Utilities::MPI::this_mpi_process(
         this->matrix_free->get_dof_handler(this->operator_data.dof_index)
           .get_mpi_communicator()) == 0)
    {
      std::cout << "WARNING: Linearization vector does not "
                << "correspond to an invertible mapping\n";
    }
  }

  if(valid_deformation_field or
     this->operator_data.invalid_jacobian_treatment != InvalidJacobianTreatment::GlobalQuasiNewton)
  {
    AssertThrow(update_cell_data,
                dealii::ExcMessage("NonLinearOperator::set_solution_linearization requires "
                                   "update_cell_data == true so that displacement_lin and cached "
                                   "integration-point data always refer to the same state."));

    displacement_lin = vector;
    displacement_lin.update_ghost_values();
    ++displacement_lin_state_id;

    // update cached linearization data
    this->set_cell_linearization_data(displacement_lin);

    // Update the mapping of the spatial configuration given the current
    // solution. This is invalid for in the inverse analysis setting, were the
    // `mapping_spatial` refers to the iteratively updated reference
    // configuration.
    bool const spatial_integration_update_mapping =
      this->operator_data.spatial_integration and update_mapping;
    if(spatial_integration_update_mapping)
    {
      bool const using_inverse_analysis =
        this->operator_data.problem_type == ProblemType::InverseAnalysis;
      AssertThrow(not using_inverse_analysis,
                  dealii::ExcMessage("The combination of an inverse analysis problem "
                                     "and spatial integration requires additional "
                                     "MatrixFree and Mapping objects."));

      this->mapping_spatial->initialize_mapping_from_dof_vector(this->mapping_undeformed.get(),
                                                                displacement_lin,
                                                                this->matrix_free->get_dof_handler(
                                                                  this->operator_data.dof_index));

      this->matrix_free_spatial.update_mapping(*mapping_spatial->get_mapping());
    }

    if(update_matrix_if_necessary)
    {
      this->assemble_matrix_if_matrix_based();
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::export_configuration(OutputData const & output_data,
                                                     VectorType const & vector) const
{
  if(output_data.write_inverse_analysis_vtu or output_data.write_inverse_analysis_binary)
  {
    AssertThrow(this->operator_data.spatial_integration or
                  this->operator_data.problem_type == ProblemType::InverseAnalysis,
                dealii::ExcMessage("For the Lagrangian approach, use standard postprocessing "
                                   "tools to map the grid by the solution vector."));

    dealii::DoFHandler<dim> const & dof_handler =
      this->matrix_free->get_dof_handler(this->operator_data.dof_index);
    dealii::Triangulation<dim> const & triangulation = dof_handler.get_triangulation();
    MPI_Comm const                     mpi_comm      = dof_handler.get_mpi_communicator();

    if(output_data.write_inverse_analysis_vtu)
    {
      AssertThrow(mapping_spatial.get() != nullptr, dealii::ExcMessage("Mapping not initialized."));
      std::string const filename = this->operator_data.spatial_integration ?
                                     "spatial_configuration" :
                                     "reference_configuration";
      if(vector.size() > 0)
      {
        // A vector is given in the mapped configuration. This is typically the
        // setting in inverse analysis: we have a mapped reference
        // configuration, and the vector given maps to the initial reference
        // configuration up to some tolerance. In general, any vector can be
        // exported though.
        AssertThrow(vector.size() == dof_handler.n_dofs(),
                    dealii::ExcMessage(
                      "Vector provided does not match the operator's DoFHandler."));

        // Set up `VectorWriter` to export the vector in the mapped
        // triangulation.
        OutputDataBase output_data_inverse_analysis;
        output_data_inverse_analysis.directory = output_data.directory;
        output_data_inverse_analysis.filename  = filename;
        output_data_inverse_analysis.degree    = dof_handler.get_fe().degree;
        output_data_inverse_analysis.write_higher_order =
          output_data_inverse_analysis.degree > 1 and dof_handler.get_fe_collection().size() == 1;

        VectorWriter<dim, Number> vector_writer(output_data_inverse_analysis,
                                                0 /* output_counter */,
                                                mpi_comm);
        std::vector<std::string>  component_names(dim, "vector");
        std::vector<bool>         component_is_part_of_vector(dim, true);
        vector_writer.add_data_vector(vector,
                                      dof_handler,
                                      component_names,
                                      component_is_part_of_vector);
        vector_writer.write_pvtu(mapping_spatial->get_mapping().get());
      }
      else
      {
        // No vector given, just export the mapped triangulation. This is
        // normally the case for the forward solve in the spatial configuration.
        write_grid(triangulation,
                   *mapping_spatial->get_mapping(),
                   dof_handler.get_fe().degree + 1 /* n_subdivisions */,
                   output_data.directory,
                   filename,
                   0 /* counter */,
                   mpi_comm);
      }

      // Export initial reference configuration.
      AssertThrow(mapping_undeformed.get() != nullptr,
                  dealii::ExcMessage("mapping_undeformed not initialized."));
      write_grid(triangulation,
                 *mapping_undeformed,
                 dof_handler.get_fe().degree + 1 /* n_subdivisions */,
                 output_data.directory,
                 "initial_reference_configuration",
                 0 /* counter */,
                 mpi_comm);
    }

    if(output_data.write_inverse_analysis_binary)
    {
      // Export the vector to binary in the unmapped configuration for stability
      // reasons. In the case of `ProblemType::InverseAnalysis`, the provided
      // `vector` is the displacement from the current reference configuration
      // to the initial reference configuration. Hence, to use it as a mapping
      // in the forward solver, one would need to multiply by -1, which is not
      // done here for the sake of generality.
#if EXADG_WITH_EXADG_BIO
      dealii::Mapping<dim> const & mapping_dummy        = get_linear_mapping(triangulation);
      using NumberBinaryFile                            = float;
      std::string const filename_binary                 = "vector_in_unmapped_grid";
      bool constexpr point_ordering_from_support_points = false;

      // write_cell_data() evaluates the vector on the locally owned cells.
      VectorType vector_ghosted(vector);
      vector_ghosted.update_ghost_values();

      ExaDG::MatchCellData::write_cell_data<dim, NumberBinaryFile, VectorType>(
        vector_ghosted,
        output_data.directory,
        filename_binary,
        dof_handler.get_fe().degree,
        dof_handler,
        mapping_dummy,
        1 /* sorting_direction */,
        point_ordering_from_support_points,
        false /* minimal_data */,
        mpi_comm,
        false /* print_data */);

      bool constexpr read_binary = false;
      if constexpr(read_binary)
      {
        // Read the vector again from binary format.
        VectorType read_solution(vector);
        read_solution = 0.0;

        ExaDG::MatchCellData::read_cell_data<dim, NumberBinaryFile, VectorType>(
          read_solution,
          output_data.directory + filename_binary,
          dof_handler.get_fe().degree,
          dof_handler,
          mapping_dummy,
          1e-6 /* point_tolerance */,
          point_ordering_from_support_points,
          dim /* n_components_read */,
          mpi_comm,
          false /*print_data*/);

        // Compute difference and log maximum absolute difference in entries.
        read_solution -= vector;
        double const linfty_norm = read_solution.linfty_norm();
        if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
        {
          std::cout << "binary export re-read; norm check:\n"
                    << "0 = ||vector_write - vector_read|| = " << linfty_norm << "\n";
        }
      }
#endif
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::shift_reference_configuration(
  VectorType const &              vector,
  dealii::DoFHandler<dim> const * dof_handler,
  unsigned int const              level)
{
  // Invalid state in `mapping_undeformed` would lead to different behavior in
  // `MappingDoFVector::initialize_mapping_from_dof_vector`.
  AssertThrow(this->mapping_undeformed != nullptr,
              dealii::ExcMessage("Mapping defining initial reference "
                                 "configuration is not set."));
  AssertThrow(this->mapping_spatial != nullptr,
              dealii::ExcMessage("Mapping defining current reference "
                                 "configuration is not initialized."));

  // Check for valid deformation state.
  bool const valid_deformation_field = valid_deformation(vector);
  AssertThrow(valid_deformation_field,
              dealii::ExcMessage("Invalid deformation field; cannot "
                                 "shift reference configuration."));

  AssertThrow(shift_vector.size() == vector.size(),
              dealii::ExcMessage("Provided vector does not match the internal vector."));

  // Set internal copy of the shift vector tracing the state and udpate ghost
  // values.
  set_shift_vector(vector);

  // Update the mapping describing the current reference configuration:
  // .) `mapping_undeformed` is the initial reference configuration
  // .) `vector` is the deformation from the initial to the current reference
  //    configuration
  // .) `mapping_spatial` is the current reference configuration
  // Since both `mapping_undeformed` and `vector` are filled, the final grid
  // position is given by the summed effect of the two arguments
  // `mapping_undeformed` and `vector`. Note that the behavior of
  // `MappingDoFVector::initialize_mapping_from_dof_vector` is different if any
  // of the two arguments is empty.
  if(dof_handler == nullptr)
  {
    // `dof_handler` input argument is invalid; use `DoFHandler` given in own
    // `MatrixFree` object. This is the call variant on the fine grid with
    // easier interface.
    this->mapping_spatial->initialize_mapping_from_dof_vector(this->mapping_undeformed.get(),
                                                              this->shift_vector,
                                                              this->matrix_free->get_dof_handler(
                                                                this->operator_data.dof_index));
  }
  else
  {
    // `dof_handler` input argument is valid and can be used. This is the call
    // variant to update the mappings of the coarse level operators within
    // multigrid.
    this->mapping_spatial->initialize_mapping_from_dof_vector(this->mapping_undeformed.get(),
                                                              this->shift_vector,
                                                              *dof_handler,
                                                              level);
  }

  this->matrix_free_spatial.update_mapping(*mapping_spatial->get_mapping());
}

template<int dim, typename Number>
dealii::Mapping<dim> const &
NonLinearOperator<dim, Number>::get_mapping_reference_configuration() const
{
  AssertThrow(this->mapping_spatial != nullptr,
              dealii::ExcMessage("Mapping defining current reference "
                                 "configuration is not initialized."));

  return *mapping_spatial->get_mapping();
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::reinit_matrix_free_reference_configuration(
  MatrixFreeData<dim, Number> const & matrix_free_data) const
{
  AssertThrow(this->operator_data.problem_type == ProblemType::InverseAnalysis,
              dealii::ExcMessage("Only implemented for the inverse analysis."));

  // The integrators refer to `matrix_free_spatial` and release their scratch
  // data to it on destruction, so we destroy them before the re-initialization
  // and create them again afterwards, see initialize_derived().
  integrator_lin.reset();
  integrator_lin_face.reset();

  // All vectors are initialized with the partitioners of `matrix_free`, while
  // `dealii::MatrixFree::reinit()` creates new partitioners with the same
  // layout. For vectors whose partitioner is not the one of the `MatrixFree`
  // object, deal.II checks the compatibility with a global communication in
  // every loop, so we keep the partitioners of `matrix_free`.
  std::vector<std::shared_ptr<dealii::Utilities::MPI::Partitioner const>> partitioners;
  for(unsigned int c = 0; c < this->matrix_free->n_components(); ++c)
    partitioners.push_back(this->matrix_free->get_dof_info(c).vector_partitioner);

  this->matrix_free_spatial.reinit(get_mapping_reference_configuration(),
                                   matrix_free_data.get_dof_handler_vector(),
                                   matrix_free_data.get_constraint_vector(),
                                   matrix_free_data.get_quadrature_vector(),
                                   matrix_free_data.data);

  for(unsigned int c = 0; c < this->matrix_free_spatial.n_components(); ++c)
  {
    auto & dof_info = const_cast<dealii::internal::MatrixFreeFunctions::DoFInfo &>(
      this->matrix_free_spatial.get_dof_info(c));
    AssertThrow(dof_info.vector_partitioner->is_globally_compatible(*partitioners[c]),
                dealii::ExcMessage("The partitioners changed in the re-initialization."));
    dof_info.vector_partitioner = partitioners[c];
  }

  // Cell data, e.g., of the material, is stored per cell batch of
  // `matrix_free`, so both objects have to contain the same cell batches.
  bool same_cells =
    this->matrix_free_spatial.n_cell_batches() == this->matrix_free->n_cell_batches();
  for(unsigned int cell = 0; same_cells and cell < this->matrix_free->n_cell_batches(); ++cell)
  {
    unsigned int const n_lanes = this->matrix_free->n_active_entries_per_cell_batch(cell);
    same_cells = n_lanes == this->matrix_free_spatial.n_active_entries_per_cell_batch(cell);
    for(unsigned int v = 0; same_cells and v < n_lanes; ++v)
      same_cells = this->matrix_free->get_cell_iterator(cell, v)->id() ==
                   this->matrix_free_spatial.get_cell_iterator(cell, v)->id();
  }
  AssertThrow(same_cells, dealii::ExcMessage("The cell batches changed in the re-initialization."));

  integrator_lin = std::make_shared<CellIntegratorMixed<dim, dim, Number>>(
    this->matrix_free_spatial,
    this->operator_data.dof_index_inhomogeneous,
    this->operator_data.quad_index);

  if(follower_load_tangent_implemented)
  {
    integrator_lin_face = std::make_shared<FaceIntegratorMixed<dim, dim, Number>>(
      this->matrix_free_spatial,
      true,
      this->operator_data.dof_index_inhomogeneous,
      this->operator_data.quad_index);
  }
}

template<int dim, typename Number>
typename NonLinearOperator<dim, Number>::VectorType const &
NonLinearOperator<dim, Number>::get_solution_linearization() const
{
  return displacement_lin;
}

template<int dim, typename Number>
typename NonLinearOperator<dim, Number>::VectorType const &
NonLinearOperator<dim, Number>::get_shift_vector() const
{
  return shift_vector;
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::set_shift_vector(VectorType const & vector)
{
  shift_vector.copy_locally_owned_data_from(vector);
  shift_vector.update_ghost_values();
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::assert_consistent_linearization_state() const
{
#ifdef DEBUG
  Assert(cache_state_id == displacement_lin_state_id,
         dealii::ExcMessage("Cached integration-point linearization data is out of sync "
                            "with displacement_lin."));
  Assert(cache_stiffness_state_id == stiffness_state_id,
         dealii::ExcMessage("Cached integration-point linearization data is out of sync "
                            "with updated material stiffness scaling."));
#endif
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::update_material_stiffness_scaling(
  VectorType const * const displacement) const
{
  Base::update_material_stiffness_scaling(displacement);
  ++stiffness_state_id;
  this->set_cell_linearization_data(this->displacement_lin);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::update_material_fiber_directions(
  VectorType const & displacement) const
{
  dealii::MatrixFree<dim, Number> const & matrix_free_reference =
    this->operator_data.problem_type == ProblemType::InverseAnalysis ? this->matrix_free_spatial :
                                                                       *this->matrix_free;
  this->material_handler.update_fiber_directions(matrix_free_reference, displacement);
  ++stiffness_state_id;
  this->set_cell_linearization_data(this->displacement_lin);
}

template<int dim, typename Number>
unsigned long long
NonLinearOperator<dim, Number>::update_fiber_switch_state(VectorType const & displacement) const
{
  if(not this->material_handler.tracks_fiber_switch_state())
    return 0ull;

  dealii::MatrixFree<dim, Number> const & mf =
    this->operator_data.problem_type == ProblemType::InverseAnalysis ? this->matrix_free_spatial :
                                                                       *this->matrix_free;

  bool const was_ghosted = displacement.has_ghost_elements();
  displacement.update_ghost_values();

  CellIntegratorMixed<dim, dim, Number> integrator_mixed(
    mf, this->operator_data.dof_index_inhomogeneous, this->operator_data.quad_index);
  unsigned long long local_changes = 0ull;
  for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
  {
    integrator_mixed.reinit(cell);
    IntegratorCell & integrator = integrator_mixed.get();
    this->material_handler.reinit(*this->matrix_free, cell);
    std::shared_ptr<Material<dim, Number>> const material = this->material_handler.get_material();
    integrator.read_dof_values(displacement);
    integrator.evaluate(dealii::EvaluationFlags::gradients);
    local_changes += material->update_cell_fiber_switch_state(integrator, cell);
  }

  if(not was_ghosted)
    displacement.zero_out_ghost_values();

  return dealii::Utilities::MPI::sum(local_changes, displacement.get_mpi_communicator());
}

template<int dim, typename Number>
unsigned long long
NonLinearOperator<dim, Number>::count_fiber_switch_differences(
  VectorType const & displacement) const
{
  if(not this->material_handler.tracks_fiber_switch_state())
    return 0ull;

  dealii::MatrixFree<dim, Number> const & mf =
    this->operator_data.problem_type == ProblemType::InverseAnalysis ? this->matrix_free_spatial :
                                                                       *this->matrix_free;

  bool const was_ghosted = displacement.has_ghost_elements();
  displacement.update_ghost_values();

  CellIntegratorMixed<dim, dim, Number> integrator_mixed(
    mf, this->operator_data.dof_index_inhomogeneous, this->operator_data.quad_index);
  unsigned long long local_diffs = 0ull;
  for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
  {
    integrator_mixed.reinit(cell);
    IntegratorCell & integrator = integrator_mixed.get();
    this->material_handler.reinit(*this->matrix_free, cell);
    std::shared_ptr<Material<dim, Number>> const material = this->material_handler.get_material();
    integrator.read_dof_values(displacement);
    integrator.evaluate(dealii::EvaluationFlags::gradients);
    local_diffs += material->count_cell_fiber_switch_differences(integrator, cell);
  }

  if(not was_ghosted)
    displacement.zero_out_ghost_values();

  return dealii::Utilities::MPI::sum(local_diffs, displacement.get_mpi_communicator());
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::reset_fiber_switch_state() const
{
  this->material_handler.reset_fiber_switch_state();
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::release_integrators()
{
  integrator_lin.reset();
  integrator_lin_face.reset();
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::compute_unconstrained_tangent_diagonal(VectorType & diagonal) const
{
  AssertThrow(not this->is_dg,
              dealii::ExcMessage("compute_unconstrained_tangent_diagonal supports CG only."));
  assert_consistent_linearization_state();

  if(this->operator_data.spatial_integration or
     this->operator_data.problem_type == ProblemType::InverseAnalysis)
  {
    OperatorBase<dim, Number, dim /* n_components */> const * const operator_base = this;
    dealii::MatrixFreeTools::compute_diagonal(this->matrix_free_spatial,
                                              diagonal,
                                              &This::cell_compute_matrix,
                                              operator_base,
                                              this->operator_data.dof_index_inhomogeneous,
                                              this->operator_data.quad_index);
  }
  else
  {
    Base::compute_unconstrained_tangent_diagonal(diagonal);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::compute_unconstrained_tangent_diagonal_at(
  VectorType &       diagonal,
  VectorType const & displacement) const
{
  VectorType const    saved_displacement_lin = displacement_lin;
  std::uint64_t const saved_state_id         = displacement_lin_state_id;

  auto const apply_state = [&](VectorType const & vec, std::uint64_t const state_id) {
    displacement_lin = vec;
    displacement_lin.update_ghost_values();
    displacement_lin_state_id = state_id;
    this->set_cell_linearization_data(displacement_lin);

    if(this->operator_data.spatial_integration and
       this->operator_data.problem_type != ProblemType::InverseAnalysis)
    {
      AssertThrow(this->mapping_undeformed.get() != nullptr,
                  dealii::ExcMessage("mapping_undeformed not initialized."));
      this->mapping_spatial->initialize_mapping_from_dof_vector(this->mapping_undeformed.get(),
                                                                displacement_lin,
                                                                this->matrix_free->get_dof_handler(
                                                                  this->operator_data.dof_index));
      this->matrix_free_spatial.update_mapping(*mapping_spatial->get_mapping());
    }
  };

  apply_state(displacement, saved_state_id + 1);
  compute_unconstrained_tangent_diagonal(diagonal);
  apply_state(saved_displacement_lin, saved_state_id);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::apply(VectorType & dst, VectorType const & src) const
{
  AssertThrow(not this->is_dg, dealii::ExcMessage("NonLinearOperator::apply supports CG only"));
  assert_consistent_linearization_state();

  if(this->operator_data.spatial_integration or
     this->operator_data.problem_type == ProblemType::InverseAnalysis)
  {
    // Compute matrix-vector product. Constrained degrees of freedom in the
    // `src` vector will not be used. The function `read_dof_values()` (or
    // `gather_evaluate()`) uses the homogeneous boundary data passed to
    // `dealii::MatrixFree` via `dealii::AffineConstraints` with the standard
    // `dof_index`.
    if(this->evaluate_face_integrals())
    {
      matrix_free_spatial.loop(&This::cell_loop,
                               &This::face_loop_empty,
                               &This::boundary_face_loop_hom_operator,
                               this,
                               dst,
                               src,
                               true /* zero_dst_vector */);
    }
    else
    {
      matrix_free_spatial.cell_loop(&This::cell_loop, this, dst, src, true /* zero_dst_vector */);
    }

    // Constrained degree of freedom are not removed from the system of
    // equations. Instead, we set the diagonal entries of the matrix to 1 for
    // these constrained degrees of freedom. This means that we simply copy the
    // constrained values to the `dst` vector.
    for(unsigned int const constrained_index :
        this->matrix_free_spatial.get_constrained_dofs(this->operator_data.dof_index))
    {
      dst.local_element(constrained_index) = src.local_element(constrained_index);
    }
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::apply(dst, src);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::apply_add(VectorType & dst, VectorType const & src) const
{
  (void)dst;
  (void)src;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::apply_add not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::rhs(VectorType & dst) const
{
  (void)dst;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::rhs not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::rhs_add(VectorType & dst) const
{
  (void)dst;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::rhs_add not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::evaluate(VectorType & dst, VectorType const & src) const
{
  (void)dst;
  (void)src;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::evaluate not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::evaluate_add(VectorType & dst, VectorType const & src) const
{
  (void)dst;
  (void)src;
  AssertThrow(false, dealii::ExcMessage("NonLinearOperator::evaluate_add not implemented."));
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::add_diagonal(VectorType & diagonal) const
{
  AssertThrow(not this->is_dg,
              dealii::ExcMessage("NonLinearOperator::add_diagonal supports CG only"));
  assert_consistent_linearization_state();

  if(this->operator_data.spatial_integration or
     this->operator_data.problem_type == ProblemType::InverseAnalysis)
  {
    // Same as `OperatorBase::add_diagonal()` with `matrix_free_spatial`,
    // including the boundary face integrals of the linearized operator.
    OperatorBase<dim, Number, dim /* n_components */> const * const operator_base = this;
    if(this->evaluate_face_integrals())
    {
      dealii::MatrixFreeTools::compute_diagonal(this->matrix_free_spatial,
                                                diagonal,
                                                &This::cell_compute_matrix,
                                                &This::face_compute_matrix,
                                                &This::boundary_face_compute_matrix,
                                                operator_base,
                                                this->operator_data.dof_index,
                                                this->operator_data.quad_index);
    }
    else
    {
      dealii::MatrixFreeTools::compute_diagonal(this->matrix_free_spatial,
                                                diagonal,
                                                &This::cell_compute_matrix,
                                                operator_base,
                                                this->operator_data.dof_index,
                                                this->operator_data.quad_index);
    }
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::add_diagonal(diagonal);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::reinit_cell_nonlinear(IntegratorCell &   integrator,
                                                      unsigned int const cell) const
{
  integrator.reinit(cell);

  this->material_handler.reinit(*this->matrix_free, cell);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop_nonlinear(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  // Note that `cache_level` does not play a role here, as the residual
  // is evaluated with `src` in any case.
  IntegratorCell integrator_inhom(matrix_free,
                                  range,
                                  this->operator_data.dof_index_inhomogeneous,
                                  this->operator_data.quad_index);

  IntegratorCell integrator(matrix_free,
                            range,
                            this->operator_data.dof_index,
                            this->operator_data.quad_index);

  auto const unsteady_flag = this->operator_data.unsteady ? dealii::EvaluationFlags::values :
                                                            dealii::EvaluationFlags::nothing;

  bool const spatial_integration_residual =
    this->operator_data.spatial_integration and (not this->operator_data.force_material_residual);
  std::unique_ptr<IntegratorCell> integrator_material;
  if(spatial_integration_residual)
  {
    integrator_material =
      std::make_unique<IntegratorCell>(*this->matrix_free,
                                       range,
                                       this->operator_data.dof_index_inhomogeneous,
                                       this->operator_data.quad_index);
  }

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    reinit_cell_nonlinear(integrator_inhom, cell);
    integrator.reinit(cell);

    // Evaluating the Kirchhoff stress in the spatial configuration requires the
    // displacement gradient in the material configuration evaluated on `src`
    // (`displacement_eval`), without mutating `displacement_lin`.
    if(spatial_integration_residual)
    {
      integrator_material->reinit(cell);
      integrator_material->read_dof_values(displacement_eval);
      integrator_material->evaluate(dealii::EvaluationFlags::gradients);
    }

    integrator_inhom.gather_evaluate(src, unsteady_flag | dealii::EvaluationFlags::gradients);

    do_cell_integral_nonlinear(integrator_inhom, integrator_material.get());

    // make sure that we do not write into Dirichlet degrees of freedom
    integrator_inhom.integrate(unsteady_flag | dealii::EvaluationFlags::gradients,
                               integrator.begin_dof_values());
    integrator.distribute_local_to_global(dst);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop_nonlinear_unconstrained(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorCell integrator_inhom(matrix_free,
                                  range,
                                  this->operator_data.dof_index_inhomogeneous,
                                  this->operator_data.quad_index);

  auto const unsteady_flag = this->operator_data.unsteady ? dealii::EvaluationFlags::values :
                                                            dealii::EvaluationFlags::nothing;

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    reinit_cell_nonlinear(integrator_inhom, cell);
    integrator_inhom.gather_evaluate(src, unsteady_flag | dealii::EvaluationFlags::gradients);
    do_cell_integral_nonlinear(integrator_inhom);
    integrator_inhom.integrate_scatter(unsteady_flag | dealii::EvaluationFlags::gradients, dst);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::set_cell_linearization_data(
  VectorType const & linearization_vector) const
{
  if(store_scalars(this->operator_data.cache_level))
  {
    VectorType dummy;
    this->matrix_free->cell_loop(&This::cell_loop_set_linearization_data,
                                 this,
                                 dummy,
                                 linearization_vector);
  }

  cache_state_id           = displacement_lin_state_id;
  cache_stiffness_state_id = stiffness_state_id;
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop_set_linearization_data(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    integrator_lin->reinit(cell);
    this->material_handler.reinit(*this->matrix_free, cell);
    std::shared_ptr<Material<dim, Number>> const material = this->material_handler.get_material();

    integrator_lin->get().read_dof_values(src);
    integrator_lin->get().evaluate(dealii::EvaluationFlags::gradients);

    material->do_set_cell_linearization_data(
      std::shared_ptr<IntegratorCell>(integrator_lin, &integrator_lin->get()), cell);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop_valid_deformation(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  Number &                                dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorCell integrator(matrix_free,
                            range,
                            this->operator_data.dof_index_inhomogeneous,
                            this->operator_data.quad_index);

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    reinit_cell_nonlinear(integrator, cell);

    integrator.gather_evaluate(src, dealii::EvaluationFlags::gradients);

    // loop over all quadrature points
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      // material displacement gradient
      tensor const Grad_d = integrator.get_gradient(q);

      // material deformation gradient
      tensor const       F       = compute_F(Grad_d);
      scalar const       J       = determinant(F);
      unsigned int const n_lanes = matrix_free.n_active_entries_per_cell_batch(cell);
      for(unsigned int v = 0; v < n_lanes; ++v)
      {
        // if deformation is invalid, add a positive value to dst
        if(J[v] <= static_cast<Number>(this->operator_data.jacobian_tolerance))
        {
          dst += 1.0;
        }
      }
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop_min_deformation_jacobian(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  Number &                                dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorCell integrator(matrix_free,
                            range,
                            this->operator_data.dof_index_inhomogeneous,
                            this->operator_data.quad_index);

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    reinit_cell_nonlinear(integrator, cell);
    integrator.gather_evaluate(src, dealii::EvaluationFlags::gradients);

    unsigned int const n_lanes = matrix_free.n_active_entries_per_cell_batch(cell);
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      scalar const J = determinant(compute_F(integrator.get_gradient(q)));
      for(unsigned int v = 0; v < n_lanes; ++v)
        dst = std::min(dst, J[v]);
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::face_loop_empty(dealii::MatrixFree<dim, Number> const & matrix_free,
                                                VectorType &                            dst,
                                                VectorType const &                      src,
                                                Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;

  // OperatorBase<dim, Number, dim /* n_components */>::face_loop_empty(
  //   matrix_free, dst, src, range);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::boundary_face_loop_hom_operator(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  OperatorBase<dim, Number, dim /* n_components */>::boundary_face_loop_hom_operator(matrix_free,
                                                                                     dst,
                                                                                     src,
                                                                                     range);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::boundary_face_loop_nonlinear(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorFace integrator_m_inhom(matrix_free,
                                    range,
                                    true,
                                    this->operator_data.dof_index_inhomogeneous,
                                    this->operator_data.quad_index);

  IntegratorFace integrator_m = IntegratorFace(
    matrix_free, range, true, this->operator_data.dof_index, this->operator_data.quad_index);

  // apply Neumann or Robin BCs
  for(unsigned int face = range.first; face < range.second; face++)
  {
    this->reinit_boundary_face(integrator_m_inhom, face);
    integrator_m.reinit(face);

    // In case of a pull-back of the traction vector, we need to evaluate the
    // displacement gradient to obtain the surface area ratio da/dA. We write
    // the integrator flags explicitly in this case since they depend on the
    // parameter `pull_back_traction`. On Robin boundaries, we need the solution
    // values.
    BoundaryType const boundary_type =
      this->operator_data.bc->get_boundary_type(matrix_free.get_boundary_id(face));
    bool const values_or_gradients_required =
      boundary_type == BoundaryType::Neumann or boundary_type == BoundaryType::NeumannCached or
      boundary_type == BoundaryType::RobinSpringDashpotPressure or
      this->operator_data.pull_back_traction;
    if(values_or_gradients_required)
    {
      integrator_m_inhom.gather_evaluate(src,
                                         dealii::EvaluationFlags::gradients |
                                           dealii::EvaluationFlags::values);
    }

    do_boundary_integral_continuous(integrator_m_inhom,
                                    OperatorType::full,
                                    face,
                                    matrix_free.get_boundary_id(face));

    // make sure that we do not write into Dirichlet degrees of freedom
    integrator_m_inhom.integrate(this->integrator_flags.face_integrate,
                                 integrator_m.begin_dof_values());
    integrator_m.distribute_local_to_global(dst);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::boundary_face_loop_robin_spring(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorFace integrator_m_inhom(matrix_free,
                                    range,
                                    true,
                                    this->operator_data.dof_index_inhomogeneous,
                                    this->operator_data.quad_index);

  IntegratorFace integrator_m = IntegratorFace(
    matrix_free, range, true, this->operator_data.dof_index, this->operator_data.quad_index);

  for(unsigned int face = range.first; face < range.second; face++)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    BoundaryType const boundary_type = this->operator_data.bc->get_boundary_type(boundary_id);
    if(boundary_type != BoundaryType::NeumannCached and
       boundary_type != BoundaryType::RobinSpringDashpotPressure)
      continue;

    auto const it = this->operator_data.bc->robin_bc.find(boundary_id);
    if(it == this->operator_data.bc->robin_bc.end())
      continue;

    // The material is set per cell batch in the cell loops, which this loop
    // does not run, hence set the material of the interior cell.
    unsigned int const cell =
      matrix_free.get_face_info(face).cells_interior[0] / dealii::VectorizedArray<Number>::size();
    this->material_handler.reinit(matrix_free, cell);
    std::shared_ptr<Material<dim, Number>> const material = this->material_handler.get_material();

    this->reinit_boundary_face(integrator_m_inhom, face);
    integrator_m.reinit(face);
    integrator_m_inhom.gather_evaluate(src, dealii::EvaluationFlags::values);

    for(unsigned int q = 0; q < integrator_m_inhom.n_q_points; ++q)
      integrator_m_inhom.submit_value(
        calculate_robin_spring_traction(
          integrator_m_inhom, q, it->second, material->get_robin_k_scaling(face, q)),
        q);

    // make sure that we do not write into Dirichlet degrees of freedom
    integrator_m_inhom.integrate(dealii::EvaluationFlags::values, integrator_m.begin_dof_values());
    integrator_m.distribute_local_to_global(dst);
  }
}

template<int dim, typename Number>
typename NonLinearOperator<dim, Number>::vector
NonLinearOperator<dim, Number>::calculate_robin_spring_traction(
  IntegratorFace const &  integrator,
  unsigned int const      q,
  RobinParameters const & robin_parameters,
  scalar const &          k_scaling) const
{
  scalar const displacement_coefficient_k = robin_parameters.displacement_coefficient_k * k_scaling;

  if(robin_parameters.displacement_normal_projection)
  {
    vector const N = integrator.normal_vector(q);
    return N * (displacement_coefficient_k * (N * integrator.get_value(q)));
  }
  else
  {
    return displacement_coefficient_k * integrator.get_value(q);
  }
}

template<int dim, typename Number>
typename NonLinearOperator<dim, Number>::vector
NonLinearOperator<dim, Number>::pull_back_load(vector const & load,
                                               tensor const & F,
                                               vector const & N,
                                               bool const     is_pressure) const
{
  // da/dA * n = det F F^{-T} * N := n_star
  // -> da/dA = n_star.norm()
  vector const n_star = determinant(F) * (transpose(invert(F)) * N);

  if(is_pressure)
  {
    // The exterior pressure acts on the deformed surface with normal n, i.e.,
    // t = -p n and t_0 = -p da/dA n = -p n_star. The load is p N, so
    // p = load * N.
    return (load * N) * n_star;
  }
  else
  {
    // t_0 = da/dA * t
    return n_star.norm() * load;
  }
}

template<int dim, typename Number>
typename NonLinearOperator<dim, Number>::vector
NonLinearOperator<dim, Number>::pull_back_load_derivative(vector const & load,
                                                          tensor const & F,
                                                          vector const & N,
                                                          tensor const & grad_delta_d,
                                                          bool const     is_pressure) const
{
  tensor const F_inv     = invert(F);
  scalar const J         = determinant(F);
  vector const F_inv_T_N = transpose(F_inv) * N;

  vector const n_star   = J * F_inv_T_N;
  vector const D_n_star = J * (trace(F_inv * grad_delta_d) * F_inv_T_N -
                               transpose(F_inv) * (transpose(grad_delta_d) * F_inv_T_N));

  if(is_pressure)
  {
    // D t_0 = -p D n_star with the load p N.
    return (load * N) * D_n_star;
  }
  else
  {
    // D t_0 = D(da/dA) t with D |n_star| = (n_star * D n_star) / |n_star|.
    return ((n_star * D_n_star) / n_star.norm()) * load;
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::do_boundary_integral_continuous(
  IntegratorFace &                   integrator,
  OperatorType const &               operator_type,
  unsigned int const                 face,
  dealii::types::boundary_id const & boundary_id) const
{
  BoundaryType const boundary_type = this->operator_data.bc->get_boundary_type(boundary_id);

  std::shared_ptr<Material<dim, Number>> material = this->material_handler.get_material();

#ifdef DEBUG
  if(this->operator_data.spatial_integration)
  {
    // Assert nonzero Robin boundary terms for spatial integration. These are
    // integrated over the deformed surface, while, e.g., the constant vector
    // of the velocity terms from the boundary mass operator is integrated over
    // the reference surface.
    auto const it = this->operator_data.bc->robin_bc.find(boundary_id);
    if(it != this->operator_data.bc->robin_bc.end())
    {
      RobinParameters const & robin_parameters = it->second;

      if(std::abs(robin_parameters.displacement_coefficient_k) > 1e-20 or
         std::abs(robin_parameters.velocity_coefficient_c) > 1e-20)
      {
        AssertThrow(boundary_type != BoundaryType::RobinSpringDashpotPressure and
                      boundary_type != BoundaryType::NeumannCached,
                    dealii::ExcMessage(
                      "Residual of Robin terms incomplete for spatial integration."));
      }
    }
  }
#endif

  bool const spatial_integration_residual =
    this->operator_data.spatial_integration and (not this->operator_data.force_material_residual);

  // The linearized operator contains the directional derivative of the
  // follower loads, which requires the point of linearization. NeumannCached
  // loads are not available in the multigrid level operators, which are only
  // used for preconditioning.
  bool const is_pressure    = boundary_type == BoundaryType::RobinSpringDashpotPressure;
  bool const linearize_load = follower_load_tangent_implemented and
                              operator_type == OperatorType::homogeneous and
                              (boundary_type == BoundaryType::Neumann or
                               (boundary_type == BoundaryType::NeumannCached and
                                this->operator_data.neumann_cached_data_available) or
                               is_pressure);
  if(linearize_load)
  {
    integrator_lin_face->reinit(face);
    integrator_lin_face->gather_evaluate(displacement_lin, dealii::EvaluationFlags::gradients);
  }

  vector traction;

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    // Reset traction for each q-point evaluation.
    traction = 0.0;

    // Integrate standard (stored) traction or exterior pressure on Robin
    // boundaries.
    if(boundary_type == BoundaryType::Neumann or boundary_type == BoundaryType::NeumannCached or
       boundary_type == BoundaryType::RobinSpringDashpotPressure)
    {
      if(operator_type == OperatorType::inhomogeneous or operator_type == OperatorType::full)
      {
        // This returns cached value or evaluation in respective configuration.
        traction -= calculate_neumann_value<dim, Number>(
          q, integrator, boundary_type, boundary_id, this->operator_data.bc, this->time);

        if(spatial_integration_residual)
        {
          if(this->operator_data.pull_back_traction)
          {
            // Integrate in spatial domain, traction is given in spatial domain.
            // No additional scaling required.
          }
          else
          {
            // Integrate in spatial domain, traction is given in material
            // domain.
#ifdef DEBUG
            Number norm = 0.0;
            for(unsigned int i = 0; i < dealii::VectorizedArray<Number>::size(); ++i)
            {
              for(unsigned int j = 0; j < dim; ++j)
              {
                norm += std::max(norm, std::abs(traction[j][i]));
              }
            }
            AssertThrow(norm < 1e-20,
                        dealii::ExcMessage(
                          "Nonzero traction not supported for spatial configuration."));
#endif
          }
        }
        else
        {
          if(this->operator_data.pull_back_traction)
          {
            // Integrate in material domain, traction is given in spatial
            // domain.
            traction = pull_back_load(traction,
                                      compute_F(integrator.get_gradient(q)),
                                      integrator.normal_vector(q),
                                      is_pressure);
          }
          else
          {
            // Integrate in material domain, traction is given in material
            // domain. No additional scaling required.
          }
        }
      }
    }

    // check boundary ID in `robin_bc` to add boundary mass integrals from Robin
    // boundaries on `BoundaryType::NeumannCached` or
    // `BoundaryType::RobinSpringDashpotPressure`
    if(boundary_type == BoundaryType::NeumannCached or
       boundary_type == BoundaryType::RobinSpringDashpotPressure)
    {
      if(operator_type == OperatorType::homogeneous or operator_type == OperatorType::full)
      {
        auto const it = this->operator_data.bc->robin_bc.find(boundary_id);

        if(it != this->operator_data.bc->robin_bc.end())
        {
          RobinParameters const & robin_parameters = it->second;

          // Reading in the debug field of f(x) = cos(z) * cos(5*x*y), we can
          // verify correctness.
          bool constexpr check_values_with_debug_field = false;
          if(check_values_with_debug_field)
          {
            dealii::Point<dim, dealii::VectorizedArray<Number>> const q_points =
              integrator.quadrature_point(q);
            if constexpr(dim == 3)
            {
              scalar const val_exact =
                std::cos(q_points[dim - 1]) * std::cos(5.0 * q_points[0] * q_points[1]);
              scalar const & val_approx = material->get_robin_k_scaling(face, q);
              scalar const   rel_error  = std::abs(val_exact - val_approx) / std::abs(val_exact);
              for(unsigned int v = 0;
                  v < integrator.get_matrix_free().n_active_entries_per_face_batch(face);
                  v++)
              {
                if(rel_error[v] > 1e-3)
                {
                  std::cout << "rel_error = " << rel_error[v] << " in (x, y, z) = ("
                            << q_points[0][v] << ", " << q_points[1][v] << ", "
                            << q_points[dim - 1][v] << ") : "
                            << "val_exact = " << val_exact[v] << ", val_approx = " << val_approx[v]
                            << ", boundary_id = " << boundary_id << "\n";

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

          traction += calculate_robin_spring_traction(integrator,
                                                      q,
                                                      robin_parameters,
                                                      material->get_robin_k_scaling(face, q));

          if(this->operator_data.unsteady)
          {
            Number const velocity_coefficient_c = robin_parameters.velocity_coefficient_c;

            if(robin_parameters.velocity_normal_projection)
            {
              vector const N = integrator.normal_vector(q);
              traction += N * (velocity_coefficient_c * this->scaling_factor_mass_boundary *
                               (N * integrator.get_value(q)));
            }
            else
            {
              traction += velocity_coefficient_c * this->scaling_factor_mass_boundary *
                          integrator.get_value(q);
            }
          }
        }
      }
    }

    // Directional derivative of the follower loads in the residual, evaluated
    // at the point of linearization.
    if(linearize_load)
    {
      vector const load = -calculate_neumann_value<dim, Number>(
        q, integrator, boundary_type, boundary_id, this->operator_data.bc, this->time);

      traction += pull_back_load_derivative(load,
                                            compute_F(integrator_lin_face->get_gradient(q)),
                                            integrator.normal_vector(q),
                                            integrator.get_gradient(q),
                                            is_pressure);
    }

    integrator.submit_value(traction, q);
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::reinit_cell_derived(IntegratorCell &   integrator,
                                                    unsigned int const cell) const
{
  Base::reinit_cell_derived(integrator, cell);

  integrator_lin->reinit(cell);

  integrator_lin->get().read_dof_values(displacement_lin);
  integrator_lin->get().evaluate(dealii::EvaluationFlags::gradients);
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::do_cell_integral_nonlinear(
  IntegratorCell &             integrator,
  IntegratorCell const * const integrator_material) const
{
  // Only the variants modifying F and J in place change the evaluation in the
  // integration points.
  switch(this->operator_data.invalid_jacobian_treatment)
  {
    case InvalidJacobianTreatment::None:
    case InvalidJacobianTreatment::GlobalQuasiNewton:
    case InvalidJacobianTreatment::LocalQuasiNewton:
      do_cell_integral_nonlinear_templated<InvalidJacobianTreatment::None>(integrator,
                                                                           integrator_material);
      return;
    case InvalidJacobianTreatment::ClampJacobian:
      do_cell_integral_nonlinear_templated<InvalidJacobianTreatment::ClampJacobian>(
        integrator, integrator_material);
      return;
    case InvalidJacobianTreatment::IdentityShift:
      do_cell_integral_nonlinear_templated<InvalidJacobianTreatment::IdentityShift>(
        integrator, integrator_material);
      return;
  }

  AssertThrow(false, dealii::ExcMessage("This InvalidJacobianTreatment is not implemented."));
}

template<int dim, typename Number>
template<InvalidJacobianTreatment invalid_jacobian_treatment>
void
NonLinearOperator<dim, Number>::do_cell_integral_nonlinear_templated(
  IntegratorCell &             integrator,
  IntegratorCell const * const integrator_material) const
{
  std::shared_ptr<Material<dim, Number>> material = this->material_handler.get_material();
  Number const tol = static_cast<Number>(this->operator_data.jacobian_tolerance);

  if(this->operator_data.spatial_integration and (not this->operator_data.force_material_residual))
  {
    Assert(integrator_material != nullptr,
           dealii::ExcMessage("Material-configuration integrator required for spatial residual."));

    // Evaluate the residual operator in the spatial configuration.
    if(this->operator_data.stable_formulation)
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const Grad_d_eval = integrator_material->get_gradient(q);
        scalar const Jm1_eval =
          compute_modified_Jm1<dim,
                               Number,
                               invalid_jacobian_treatment,
                               true /* stable_formulation */>(Grad_d_eval, tol);
        scalar const           one_over_J_eval = 1.0 / (Jm1_eval + 1.0);
        symmetric_tensor const tau_eval =
          material->kirchhoff_stress_eval(Grad_d_eval, integrator.get_current_cell_index(), q);

        integrator.submit_gradient(tau_eval * one_over_J_eval, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value((this->scaling_factor_mass * this->operator_data.density *
                                   one_over_J_eval) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
    else
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const Grad_d_eval = integrator_material->get_gradient(q);
        scalar const Jm1_eval =
          compute_modified_Jm1<dim,
                               Number,
                               invalid_jacobian_treatment,
                               false /* stable_formulation */>(Grad_d_eval, tol);
        scalar const           one_over_J_eval = 1.0 / (Jm1_eval + 1.0);
        symmetric_tensor const tau_eval =
          material->kirchhoff_stress_eval(Grad_d_eval, integrator.get_current_cell_index(), q);

        integrator.submit_gradient(tau_eval * one_over_J_eval, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                   one_over_J_eval) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
  }
  else
  {
    // Evaluate the residual operator in the material configuration.
    // `integrator_lin` is not initialized on this cell, since we call this cell
    // loop only on the most recent iterate.
    if(this->operator_data.stable_formulation)
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const           Grad_d_lin = integrator.get_gradient(q);
        tensor const           F_lin      = compute_modified_F<dim,
                                                Number,
                                                invalid_jacobian_treatment,
                                                true /* stable_formulation */>(Grad_d_lin, tol);
        symmetric_tensor const S_lin =
          material->second_piola_kirchhoff_stress_eval(Grad_d_lin,
                                                       integrator.get_current_cell_index(),
                                                       q);

        integrator.submit_gradient(F_lin * S_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
    else
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const           Grad_d_lin = integrator.get_gradient(q);
        tensor const           F_lin      = compute_modified_F<dim,
                                                Number,
                                                invalid_jacobian_treatment,
                                                false /* stable_formulation */>(Grad_d_lin, tol);
        symmetric_tensor const S_lin =
          material->second_piola_kirchhoff_stress_eval(Grad_d_lin,
                                                       integrator.get_current_cell_index(),
                                                       q);

        integrator.submit_gradient(F_lin * S_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::do_cell_integral(IntegratorCell & integrator) const
{
  // Only the variants modifying F and J in place change the evaluation in the
  // integration points.
  switch(this->operator_data.invalid_jacobian_treatment)
  {
    case InvalidJacobianTreatment::None:
    case InvalidJacobianTreatment::GlobalQuasiNewton:
    case InvalidJacobianTreatment::LocalQuasiNewton:
      do_cell_integral_templated<InvalidJacobianTreatment::None>(integrator);
      return;
    case InvalidJacobianTreatment::ClampJacobian:
      do_cell_integral_templated<InvalidJacobianTreatment::ClampJacobian>(integrator);
      return;
    case InvalidJacobianTreatment::IdentityShift:
      do_cell_integral_templated<InvalidJacobianTreatment::IdentityShift>(integrator);
      return;
  }

  AssertThrow(false, dealii::ExcMessage("This InvalidJacobianTreatment is not implemented."));
}

template<int dim, typename Number>
template<InvalidJacobianTreatment invalid_jacobian_treatment>
void
NonLinearOperator<dim, Number>::do_cell_integral_templated(IntegratorCell & integrator) const
{
  std::shared_ptr<Material<dim, Number>> material = this->material_handler.get_material();
  Number const tol = static_cast<Number>(this->operator_data.jacobian_tolerance);

  if(this->operator_data.spatial_integration)
  {
    // Evaluate the linearized operator in the spatial configuration.
    if(this->operator_data.cache_level == CacheLevel::None)
    {
      if(this->operator_data.stable_formulation)
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const           Grad_d_lin = integrator_lin->get_gradient(q);
          tensor const           grad_delta = integrator.get_gradient(q);
          symmetric_tensor const delta_tau  = material->contract_with_J_times_C(
            symmetrize(grad_delta), Grad_d_lin, integrator.get_current_cell_index(), q);
          scalar const Jm1_lin =
            compute_modified_Jm1<dim,
                                 Number,
                                 invalid_jacobian_treatment,
                                 true /* stable_formulation */>(Grad_d_lin, tol);
          scalar const           one_over_J_lin = 1.0 / (Jm1_lin + 1.0);
          symmetric_tensor const tau_lin =
            material->kirchhoff_stress(Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient((delta_tau + grad_delta * tau_lin) * one_over_J_lin, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                     one_over_J_lin) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
      else
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const           Grad_d_lin = integrator_lin->get_gradient(q);
          tensor const           grad_delta = integrator.get_gradient(q);
          symmetric_tensor const delta_tau  = material->contract_with_J_times_C(
            symmetrize(grad_delta), Grad_d_lin, integrator.get_current_cell_index(), q);
          scalar const Jm1_lin =
            compute_modified_Jm1<dim,
                                 Number,
                                 invalid_jacobian_treatment,
                                 false /* stable_formulation */>(Grad_d_lin, tol);
          scalar const           one_over_J_lin = 1.0 / (Jm1_lin + 1.0);
          symmetric_tensor const tau_lin =
            material->kirchhoff_stress(Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient((delta_tau + grad_delta * tau_lin) * one_over_J_lin, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                     one_over_J_lin) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
    }
    else if(this->operator_data.cache_level == CacheLevel::Scalars)
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const           Grad_d_lin = integrator_lin->get_gradient(q);
        tensor const           grad_delta = integrator.get_gradient(q);
        symmetric_tensor const delta_tau  = material->contract_with_J_times_C(
          symmetrize(grad_delta), Grad_d_lin, integrator.get_current_cell_index(), q);
        scalar const one_over_J_lin = material->one_over_J(integrator.get_current_cell_index(), q);
        symmetric_tensor const tau_lin =
          material->kirchhoff_stress(Grad_d_lin, integrator.get_current_cell_index(), q);

        integrator.submit_gradient((delta_tau + grad_delta * tau_lin) * one_over_J_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                   one_over_J_lin) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
    else
    {
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        tensor const           grad_delta = integrator.get_gradient(q);
        symmetric_tensor const delta_tau =
          material->contract_with_J_times_C(symmetrize(grad_delta),
                                            integrator.get_current_cell_index(),
                                            q);
        scalar const one_over_J_lin = material->one_over_J(integrator.get_current_cell_index(), q);
        symmetric_tensor const tau_lin =
          material->kirchhoff_stress(integrator.get_current_cell_index(), q);
        integrator.submit_gradient((delta_tau + grad_delta * tau_lin) * one_over_J_lin, q);

        if(this->operator_data.unsteady)
        {
          integrator.submit_value(((this->scaling_factor_mass * this->operator_data.density) *
                                   one_over_J_lin) *
                                    integrator.get_value(q),
                                  q);
        }
      }
    }
  }
  else
  {
    // Evaluate the linearized operator in the material configuration.
    if(not store_tensors(this->operator_data.cache_level))
    {
      if(this->operator_data.stable_formulation)
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const           Grad_d_lin = integrator_lin->get_gradient(q);
          tensor const           Grad_delta = integrator.get_gradient(q);
          tensor const           F_lin      = compute_modified_F<dim,
                                                  Number,
                                                  invalid_jacobian_treatment,
                                                  true /* stable_formulation */>(Grad_d_lin, tol);
          symmetric_tensor const S_lin =
            material->second_piola_kirchhoff_stress(Grad_d_lin,
                                                    integrator.get_current_cell_index(),
                                                    q);
          tensor const delta_P =
            Grad_delta * S_lin +
            F_lin * material->second_piola_kirchhoff_stress_displacement_derivative(
                      Grad_delta, Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient(delta_P, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
      else
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const           Grad_d_lin = integrator_lin->get_gradient(q);
          tensor const           Grad_delta = integrator.get_gradient(q);
          tensor const           F_lin      = compute_modified_F<dim,
                                                  Number,
                                                  invalid_jacobian_treatment,
                                                  false /* stable_formulation */>(Grad_d_lin, tol);
          symmetric_tensor const S_lin =
            material->second_piola_kirchhoff_stress(Grad_d_lin,
                                                    integrator.get_current_cell_index(),
                                                    q);
          tensor const delta_P =
            Grad_delta * S_lin +
            F_lin * material->second_piola_kirchhoff_stress_displacement_derivative(
                      Grad_delta, Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient(delta_P, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
    }
    else
    {
      if(this->operator_data.stable_formulation)
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const Grad_d_lin =
            material->gradient_displacement(integrator.get_current_cell_index(), q);

          tensor const           Grad_delta = integrator.get_gradient(q);
          tensor const           F_lin      = compute_modified_F<dim,
                                                  Number,
                                                  invalid_jacobian_treatment,
                                                  true /*stable_formulation*/>(Grad_d_lin, tol);
          symmetric_tensor const S_lin =
            material->second_piola_kirchhoff_stress(integrator.get_current_cell_index(), q);
          tensor const delta_P =
            Grad_delta * S_lin +
            F_lin * material->second_piola_kirchhoff_stress_displacement_derivative(
                      Grad_delta, Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient(delta_P, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
      else
      {
        for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        {
          tensor const Grad_d_lin =
            material->gradient_displacement(integrator.get_current_cell_index(), q);

          tensor const           Grad_delta = integrator.get_gradient(q);
          tensor const           F_lin      = compute_modified_F<dim,
                                                  Number,
                                                  invalid_jacobian_treatment,
                                                  false /*stable_formulation*/>(Grad_d_lin, tol);
          symmetric_tensor const S_lin =
            material->second_piola_kirchhoff_stress(integrator.get_current_cell_index(), q);
          tensor const delta_P =
            Grad_delta * S_lin +
            F_lin * material->second_piola_kirchhoff_stress_displacement_derivative(
                      Grad_delta, Grad_d_lin, integrator.get_current_cell_index(), q);

          integrator.submit_gradient(delta_P, q);

          if(this->operator_data.unsteady)
          {
            integrator.submit_value((this->scaling_factor_mass * this->operator_data.density) *
                                      integrator.get_value(q),
                                    q);
          }
        }
      }
    }
  }
}

template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::cell_loop(dealii::MatrixFree<dim, Number> const & matrix_free,
                                          VectorType &                            dst,
                                          VectorType const &                      src,
                                          Range const &                           range) const
{
  if(this->operator_data.spatial_integration or
     this->operator_data.problem_type == ProblemType::InverseAnalysis)
  {
    IntegratorCell integrator = IntegratorCell(this->matrix_free_spatial,
                                               range,
                                               this->operator_data.dof_index,
                                               this->operator_data.quad_index);

    for(auto cell = range.first; cell < range.second; ++cell)
    {
      integrator.reinit(cell);
      this->reinit_cell_derived(integrator, cell);

      integrator.gather_evaluate(src, this->integrator_flags.cell_evaluate);

      this->do_cell_integral(integrator);

      integrator.integrate_scatter(this->integrator_flags.cell_integrate, dst);
    }
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::cell_loop(matrix_free, dst, src, range);
  }
}

template<int dim, typename Number>
template<typename SparseMatrix>
void
NonLinearOperator<dim, Number>::internal_calculate_system_matrix_spatial(
  SparseMatrix & system_matrix) const
{
  // Same as `OperatorBase::internal_calculate_system_matrix()` with
  // `matrix_free_spatial`, including the boundary face integrals of the
  // linearized operator.
  OperatorBase<dim, Number, dim /* n_components */> const * const operator_base = this;
  if(this->evaluate_face_integrals())
  {
    dealii::MatrixFreeTools::compute_matrix(this->matrix_free_spatial,
                                            *this->constraint,
                                            system_matrix,
                                            &This::cell_compute_matrix,
                                            &This::face_compute_matrix,
                                            &This::boundary_face_compute_matrix,
                                            operator_base,
                                            this->operator_data.dof_index,
                                            this->operator_data.quad_index);
  }
  else
  {
    dealii::MatrixFreeTools::compute_matrix(this->matrix_free_spatial,
                                            *this->constraint,
                                            system_matrix,
                                            &This::cell_compute_matrix,
                                            operator_base,
                                            this->operator_data.dof_index,
                                            this->operator_data.quad_index);
  }

  // Set diagonal entries of constrained DoFs to 1.0, which is consistent with
  // `apply()` copying the constrained values.
  dealii::DoFHandler<dim> const & dof_handler =
    this->matrix_free->get_dof_handler(this->operator_data.dof_index);
  for(auto const & line : this->constraint->get_lines())
  {
    if(dof_handler.locally_owned_dofs().is_element(line.index))
    {
      system_matrix.set(line.index, line.index, 1.0);
    }
  }
  system_matrix.compress(dealii::VectorOperation::insert);
}

#ifdef DEAL_II_WITH_TRILINOS
template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::calculate_system_matrix(
  dealii::TrilinosWrappers::SparseMatrix & system_matrix) const
{
  assert_consistent_linearization_state();

  if(this->operator_data.spatial_integration or
     this->operator_data.problem_type == ProblemType::InverseAnalysis)
  {
    internal_calculate_system_matrix_spatial(system_matrix);
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::internal_calculate_system_matrix(
      system_matrix);
  }
}
#endif

#ifdef DEAL_II_WITH_PETSC
template<int dim, typename Number>
void
NonLinearOperator<dim, Number>::calculate_system_matrix(
  dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const
{
  assert_consistent_linearization_state();

  if(this->operator_data.spatial_integration or
     this->operator_data.problem_type == ProblemType::InverseAnalysis)
  {
    internal_calculate_system_matrix_spatial(system_matrix);
  }
  else
  {
    OperatorBase<dim, Number, dim /* n_components */>::internal_calculate_system_matrix(
      system_matrix);
  }
}
#endif

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_NONLINEAR_OPERATOR_TEMPLATES_H_ */
