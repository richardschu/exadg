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
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/functions_and_boundary_conditions/evaluate_functions.h>
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/structure/spatial_discretization/operators/elasticity_operator_base.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
ElasticityOperatorBase<dim, Number>::ElasticityOperatorBase()
  : scaling_factor_mass(1.0), scaling_factor_mass_boundary(1.0)
{
}

template<int dim, typename Number>
IntegratorFlags
ElasticityOperatorBase<dim, Number>::get_integrator_flags(bool const unsteady) const
{
  IntegratorFlags flags;

  auto const unsteady_flag =
    unsteady ? dealii::EvaluationFlags::values : dealii::EvaluationFlags::nothing;

  flags.cell_evaluate  = unsteady_flag | dealii::EvaluationFlags::gradients;
  flags.cell_integrate = unsteady_flag | dealii::EvaluationFlags::gradients;

  // evaluation of Neumann and Robin BCs
  flags.face_evaluate  = dealii::EvaluationFlags::values;
  flags.face_integrate = dealii::EvaluationFlags::values;

  return flags;
}

template<int dim, typename Number>
MappingFlags
ElasticityOperatorBase<dim, Number>::get_mapping_flags()
{
  MappingFlags flags;

  flags.cells =
    dealii::update_gradients | dealii::update_JxW_values | dealii::update_quadrature_points;

  flags.boundary_faces = dealii::update_gradients | dealii::update_JxW_values |
                         dealii::update_normal_vectors | dealii::update_quadrature_points;

  return flags;
}

template<int dim, typename Number>
void
ElasticityOperatorBase<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &   matrix_free,
  dealii::AffineConstraints<Number> const & affine_constraints,
  OperatorData<dim> const &                 data,
  bool const                                assemble_matrix)
{
  operator_data = data;

  Base::reinit(matrix_free, affine_constraints, data);

  this->integrator_flags = this->get_integrator_flags(data.unsteady);

  material_handler.initialize(matrix_free,
                              data.dof_index,
                              data.quad_index,
                              data.material_descriptor,
                              data.large_deformation,
                              data.spatial_integration,
                              data.force_material_residual,
                              data.invalid_jacobian_treatment,
                              data.stable_formulation,
                              data.cache_level);

  initialize_derived();

  if(assemble_matrix)
    this->assemble_matrix_if_matrix_based();
}

template<int dim, typename Number>
OperatorData<dim> const &
ElasticityOperatorBase<dim, Number>::get_data() const
{
  return operator_data;
}

template<int dim, typename Number>
void
ElasticityOperatorBase<dim, Number>::update_material_stiffness_scaling(
  VectorType const * const displacement) const
{
  material_handler.update_stiffness_scaling(*this->matrix_free, displacement);
}

template<int dim, typename Number>
Material<dim, Number> const &
ElasticityOperatorBase<dim, Number>::get_material_in_cell(
  dealii::MatrixFree<dim, Number> const & matrix_free_in,
  unsigned int const                      cell) const
{
  AssertThrow(
    &matrix_free_in == &(*this->matrix_free),
    dealii::ExcMessage(
      "`MatrixFree` object underlying this `ElasticityOperatorBase` does not match the one provided."));

  material_handler.reinit(matrix_free_in, cell);

  return *(material_handler.get_material());
}

template<int dim, typename Number>
void
ElasticityOperatorBase<dim, Number>::get_constant_modes(
  std::vector<std::vector<bool>> &   constant_modes,
  std::vector<std::vector<double>> & constant_modes_values) const
{
  (void)constant_modes;

  dealii::DoFHandler<dim> const & dof_handler =
    this->matrix_free->get_dof_handler(this->get_dof_index());

  if(dof_handler.has_level_dofs())
  {
    // Extract coarse level constant modes.
    constant_modes_values = dealii::DoFTools::extract_level_rigid_body_modes(
      this->matrix_free->get_mg_level(),
      *this->matrix_free->get_mapping_info().mapping,
      dof_handler,
      dealii::ComponentMask(dim, true));
  }
  else
  {
    // Extract finest level constant modes.
    constant_modes_values =
      dealii::DoFTools::extract_rigid_body_modes(*this->matrix_free->get_mapping_info().mapping,
                                                 dof_handler,
                                                 dealii::ComponentMask(dim, true));
  }
}

template<int dim, typename Number>
void
ElasticityOperatorBase<dim, Number>::set_scaling_factor_mass_operator(
  double const scaling_factor) const
{
  scaling_factor_mass = scaling_factor;
}

template<int dim, typename Number>
double
ElasticityOperatorBase<dim, Number>::get_scaling_factor_mass_operator() const
{
  return scaling_factor_mass;
}

template<int dim, typename Number>
void
ElasticityOperatorBase<dim, Number>::set_scaling_factor_mass_boundary_operator(
  double const scaling_factor) const
{
  scaling_factor_mass_boundary = scaling_factor;
}

template<int dim, typename Number>
double
ElasticityOperatorBase<dim, Number>::get_scaling_factor_mass_boundary_operator() const
{
  return scaling_factor_mass_boundary;
}

template<int dim, typename Number>
void
ElasticityOperatorBase<dim, Number>::set_inhomogeneous_constrained_values(VectorType & dst) const
{
  // standard Dirichlet boundary conditions
  std::map<dealii::types::global_dof_index, double> boundary_values;
  for(auto dbc : operator_data.bc->dirichlet_bc)
  {
    dbc.second->set_time(this->get_time());
    dealii::ComponentMask mask =
      operator_data.bc->dirichlet_bc_component_mask.find(dbc.first)->second;

    dealii::VectorTools::interpolate_boundary_values(*this->matrix_free->get_mapping_info().mapping,
                                                     this->matrix_free->get_dof_handler(
                                                       operator_data.dof_index),
                                                     dbc.first,
                                                     *dbc.second,
                                                     boundary_values,
                                                     mask);
  }

  // set Dirichlet values in solution vector
  for(auto m : boundary_values)
    if(dst.get_partitioner()->in_local_range(m.first))
      dst[m.first] = m.second;

  // DirichletCached boundary conditions: use plain DoF reads/writes into
  // scratch buffers followed by an additive MPI compression so that (i) cells
  // with multiple DirichletCached faces do not zero out previously processed
  // faces, and (ii) boundary edge/vertex DoFs owned by a rank without a local
  // boundary face still receive the exact inhomogeneous boundary value.
  if(not(operator_data.bc->dirichlet_cached_bc.empty()))
  {
    unsigned int const dof_index  = operator_data.dof_index;
    unsigned int const quad_index = operator_data.quad_index_support_points;

    VectorType bc_val, bc_mask;
    this->matrix_free->initialize_dof_vector(bc_val, dof_index);
    this->matrix_free->initialize_dof_vector(bc_mask, dof_index);
    bc_val.update_ghost_values();
    bc_mask.update_ghost_values();

    IntegratorFace integrator_val(*this->matrix_free, true, dof_index, quad_index);
    IntegratorFace integrator_mask(*this->matrix_free, true, dof_index, quad_index);

    dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> one;
    for(unsigned int d = 0; d < dim; ++d)
      one[d] = dealii::make_vectorized_array<Number>(1.0);

    auto const & shape_info = this->matrix_free->get_shape_info(dof_index, quad_index);
    auto const   bc         = operator_data.bc->get_dirichlet_cached_data();

    for(unsigned int face = this->matrix_free->n_inner_face_batches();
        face <
        this->matrix_free->n_inner_face_batches() + this->matrix_free->n_boundary_face_batches();
        ++face)
    {
      dealii::types::boundary_id const boundary_id = this->matrix_free->get_boundary_id(face);

      BoundaryType const boundary_type = operator_data.bc->get_boundary_type(boundary_id);

      if(boundary_type == BoundaryType::DirichletCached)
      {
        integrator_val.reinit(face);
        integrator_val.read_dof_values_plain(bc_val);

        integrator_mask.reinit(face);
        integrator_mask.read_dof_values_plain(bc_mask);

        unsigned int const local_face_number =
          this->matrix_free->get_face_info(face).interior_face_no;

        for(unsigned int q = 0; q < integrator_val.n_q_points; ++q)
        {
          unsigned int const index = shape_info.face_to_cell_index_nodal[local_face_number][q];

          dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> const g =
            FunctionEvaluator<1, dim, Number>::value(*bc, face, q, quad_index);

          integrator_val.submit_dof_value(g, index);
          integrator_mask.submit_dof_value(one, index);
        }

        integrator_val.set_dof_values_plain(bc_val);
        integrator_mask.set_dof_values_plain(bc_mask);
      }
      else
      {
        AssertThrow(boundary_type == BoundaryType::Dirichlet or
                      boundary_type == BoundaryType::DirichletNormal or
                      boundary_type == BoundaryType::Neumann or
                      boundary_type == BoundaryType::NeumannCached or
                      boundary_type == BoundaryType::RobinSpringDashpotPressure,
                    dealii::ExcMessage("BoundaryType not implemented."));
      }
    }

    unsigned int const owned_size = bc_val.locally_owned_size();
    unsigned int const ghost_size = bc_val.get_partitioner()->n_ghost_indices();

    std::vector<Number> ghost_val(ghost_size), ghost_mask(ghost_size);
    for(unsigned int g = 0; g < ghost_size; ++g)
    {
      ghost_val[g]  = bc_val.local_element(owned_size + g);
      ghost_mask[g] = bc_mask.local_element(owned_size + g);
    }

    bc_val.zero_out_ghost_values();
    bc_mask.zero_out_ghost_values();

    for(unsigned int g = 0; g < ghost_size; ++g)
    {
      bc_val.local_element(owned_size + g)  = ghost_val[g];
      bc_mask.local_element(owned_size + g) = ghost_mask[g];
    }

    bc_val.compress(dealii::VectorOperation::add);
    bc_mask.compress(dealii::VectorOperation::add);

    for(unsigned int i = 0; i < owned_size; ++i)
    {
      if(bc_mask.local_element(i) > static_cast<Number>(0.5))
        dst.local_element(i) = bc_val.local_element(i) / bc_mask.local_element(i);
    }
  }

  // zero out ghost values to return to default state
  dst.zero_out_ghost_values();

  // Periodicity, hanging node and zero normal constraints are enforced strongly
  // for continuous spaces. They may refer to Dirichlet degrees of freedom, so
  // we resolve them after setting the Dirichlet values.
  if(not this->is_dg)
  {
    unsigned int const dof_index_inhomogeneous = this->get_dof_index_inhomogeneous();
    dealii::AffineConstraints<Number> const & constraints =
      this->matrix_free->get_affine_constraints(dof_index_inhomogeneous);
    constraints.distribute(dst);
  }
}

template<int dim, typename Number>
void
ElasticityOperatorBase<dim, Number>::get_reference_coordinates(VectorType & grid_coordinates) const
{
  // Construct `MappingDoFVector` and return grid coordinate vector.
  dealii::DoFHandler<dim> const & dof_handler =
    this->matrix_free->get_dof_handler(operator_data.dof_index);
  dealii::FiniteElement<dim> const & fe = dof_handler.get_fe();

  MappingDoFVector<dim, Number> mapping_dof_vector(fe.degree);

  dealii::Mapping<dim> const & mapping_undeformed = *this->matrix_free->get_mapping_info().mapping;
  // Empty input argument signals that no displacements shall be added to the grid coordinates
  // defined by `mapping_undeformed`. Initializes `dealii::MappingQCache` internally.
  VectorType dummy;
  mapping_dof_vector.initialize_mapping_from_dof_vector(&mapping_undeformed, dummy, dof_handler);

  mapping_dof_vector.fill_grid_coordinates_vector(grid_coordinates, dof_handler);
}


template<int dim, typename Number>
void
ElasticityOperatorBase<dim, Number>::reinit_cell_derived(IntegratorCell &   integrator,
                                                         unsigned int const cell) const
{
  (void)integrator;
  this->material_handler.reinit(*this->matrix_free, cell);
}

template class ElasticityOperatorBase<2, float>;
template class ElasticityOperatorBase<2, double>;

template class ElasticityOperatorBase<3, float>;
template class ElasticityOperatorBase<3, double>;
} // namespace Structure
} // namespace ExaDG
