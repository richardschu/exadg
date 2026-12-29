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

#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/velocity_operators_single_precision.h>
#include <exadg/matrix_free/categorization.h>
#include <exadg/operators/mass_kernel.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim>
VelocityOperatorsSinglePrecision<dim>::VelocityOperatorsSinglePrecision(
  dealii::Mapping<dim> const &              mapping,
  dealii::DoFHandler<dim> const &           dof_handler,
  dealii::AffineConstraints<double> const & constraints_double,
  dealii::hp::QCollection<dim> const &      quadrature,
  dealii::hp::QCollection<dim> const &      quadrature_momentum,
  bool const                                use_cell_based_face_loops,
  bool const                                has_immersed_obstacle)
{
  constraints.copy_from(constraints_double);

  // The flags of all operators, since the additional ones do not increase the costs.
  MatrixFreeData<dim, float> data;
  data.append_mapping_flags(MassKernel<dim, float>::get_mapping_flags());
  data.append_mapping_flags(Operators::ViscousKernel<dim, float>::get_mapping_flags(true, true));
  data.append_mapping_flags(Operators::ConvectiveKernel<dim, float>::get_mapping_flags(true, true));
  data.append_mapping_flags(Operators::DivergencePenaltyKernel<dim, float>::get_mapping_flags());
  data.append_mapping_flags(Operators::ContinuityPenaltyKernel<dim, float>::get_mapping_flags());

  if(has_immersed_obstacle)
    data.append_mapping_flags(
      Operators::ImmersedObstacleKernel<dim, float>::get_mapping_flags());

  if(use_cell_based_face_loops)
    Categorization::do_cell_based_loops(dof_handler.get_triangulation(), data.data);

  data.insert_dof_handler(&dof_handler, "velocity");
  data.insert_constraint(&constraints, "velocity");
  data.insert_quadrature(quadrature, "velocity");
  quad_index_momentum = 0;
  if(not(quadrature_momentum == quadrature))
  {
    data.insert_quadrature(quadrature_momentum, "momentum");
    quad_index_momentum = 1;
  }

  matrix_free.reinit(mapping,
                     data.get_dof_handler_vector(),
                     data.get_constraint_vector(),
                     data.get_quadrature_vector(),
                     data.data);
}

template<int dim>
void
VelocityOperatorsSinglePrecision<dim>::initialize_momentum_operator(
  MomentumOperatorData<dim>    data,
  dealii::Mapping<dim> const & mapping)
{
  data.dof_index  = 0;
  data.quad_index = quad_index_momentum;

  momentum_operator = std::make_shared<MomentumOperator<dim, float>>();
  momentum_operator->initialize(matrix_free, constraints, data, mapping);
}

template<int dim>
void
VelocityOperatorsSinglePrecision<dim>::initialize_projection_operator(
  ProjectionOperator<dim, double> const & projection_operator_double)
{
  ProjectionOperatorData<dim> data = projection_operator_double.get_data();

  data.dof_index  = 0;
  data.quad_index = 0;

  projection_operator = std::make_shared<ProjectionOperator<dim, float>>();
  projection_operator->initialize(matrix_free,
                                  constraints,
                                  data,
                                  projection_operator_double.get_divergence_kernel_data(),
                                  projection_operator_double.get_continuity_kernel_data());
}

template<int dim>
void
VelocityOperatorsSinglePrecision<dim>::initialize_inverse_mass_preconditioner(
  InverseMassParameters const & parameters)
{
  InverseMassOperatorData<float> data;
  data.dof_index  = 0;
  data.quad_index = 0;
  data.parameters = parameters;

  inverse_mass_preconditioner =
    std::make_shared<InverseMassPreconditioner<dim, dim, float>>(matrix_free, data);
}

template<int dim>
void
VelocityOperatorsSinglePrecision<dim>::update_after_grid_motion(
  dealii::Mapping<dim> const & mapping)
{
  matrix_free.update_mapping(mapping);

  if(momentum_operator != nullptr)
    momentum_operator->update_after_grid_motion();

  if(inverse_mass_preconditioner != nullptr)
    inverse_mass_preconditioner->update();
}

template<int dim>
void
VelocityOperatorsSinglePrecision<dim>::update_momentum_operator(
  MomentumOperator<dim, double> const & momentum_operator_double)
{
  momentum_operator->set_scaling_factor_mass_operator(
    momentum_operator_double.get_scaling_factor_mass_operator());

  if(momentum_operator_double.get_immersed_obstacle_kernel() != nullptr)
    momentum_operator->update_immersed_obstacle(
      momentum_operator_double.get_immersed_obstacle_kernel()->get_time());

  MomentumOperatorData<dim> const & data = momentum_operator->get_data();
  if(data.convective_problem)
  {
    // The boundary values of the velocity depend on the time.
    momentum_operator->set_time(momentum_operator_double.get_time());

    convert(velocity_momentum, momentum_operator_double.get_velocity());
    momentum_operator->set_solution_linearization(velocity_momentum);

    if(data.convective_kernel_data.ale)
    {
      VectorType grid_velocity;
      convert(grid_velocity, momentum_operator_double.get_grid_velocity());
      momentum_operator->set_grid_velocity_copy(grid_velocity);
    }
  }
}

template<int dim>
void
VelocityOperatorsSinglePrecision<dim>::update_viscosity(VectorTypeDouble const & velocity)
{
  if(momentum_operator != nullptr)
  {
    VectorType velocity_single;
    convert(velocity_single, velocity);
    momentum_operator->update_viscosity(velocity_single);
  }
}

template<int dim>
void
VelocityOperatorsSinglePrecision<dim>::update_penalty_parameters(VectorTypeDouble const & velocity)
{
  if(momentum_operator != nullptr)
  {
    VectorType velocity_single;
    convert(velocity_single, velocity);
    momentum_operator->update_penalty_parameters(velocity_single);
  }
}

template<int dim>
void
VelocityOperatorsSinglePrecision<dim>::update_projection_operator(VectorTypeDouble const & velocity,
                                                                  double const time_step_size)
{
  if(projection_operator != nullptr)
  {
    convert(velocity_projection, velocity);
    projection_operator->update(velocity_projection, time_step_size);
  }
}

template<int dim>
MomentumOperator<dim, float> const *
VelocityOperatorsSinglePrecision<dim>::get_momentum_operator() const
{
  return momentum_operator.get();
}

template<int dim>
ProjectionOperator<dim, float> const *
VelocityOperatorsSinglePrecision<dim>::get_projection_operator() const
{
  return projection_operator.get();
}

template<int dim>
PreconditionerBase<float> const *
VelocityOperatorsSinglePrecision<dim>::get_inverse_mass_preconditioner() const
{
  return inverse_mass_preconditioner.get();
}

template<int dim>
void
VelocityOperatorsSinglePrecision<dim>::convert(VectorType & dst, VectorTypeDouble const & src) const
{
  if(dst.size() == 0)
    matrix_free.initialize_dof_vector(dst);
  else
    dst.zero_out_ghost_values();
  dst.copy_locally_owned_data_from(src);
}

template class VelocityOperatorsSinglePrecision<2>;
template class VelocityOperatorsSinglePrecision<3>;

} // namespace IncNS
} // namespace ExaDG
