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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_VELOCITY_OPERATORS_SINGLE_PRECISION_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_VELOCITY_OPERATORS_SINGLE_PRECISION_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/projection_operator.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/solvers_and_preconditioners/preconditioners/inverse_mass_preconditioner.h>

namespace ExaDG
{
namespace IncNS
{
/**
 * Operator of the momentum equation, projection operator, and inverse mass preconditioner in single
 * precision for the solvers with MixedPrecision::IterativeRefinement. All operators share one
 * MatrixFree object. They are equivalent to the ones in double precision as
 * long as the update functions are called whenever the latter change.
 */
template<int dim>
class VelocityOperatorsSinglePrecision
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<double> VectorTypeDouble;

  VelocityOperatorsSinglePrecision(dealii::Mapping<dim> const &              mapping,
                                   dealii::DoFHandler<dim> const &           dof_handler,
                                   dealii::AffineConstraints<double> const & constraints,
                                   dealii::hp::QCollection<dim> const &      quadrature,
                                   dealii::hp::QCollection<dim> const &      quadrature_momentum,
                                   bool const use_cell_based_face_loops,
                                   bool const has_immersed_obstacle);

  void
  initialize_momentum_operator(MomentumOperatorData<dim>    data,
                               dealii::Mapping<dim> const & mapping);

  void
  initialize_projection_operator(ProjectionOperator<dim, double> const & projection_operator);

  void
  initialize_inverse_mass_preconditioner(InverseMassParameters const & parameters);

  void
  update_after_grid_motion(dealii::Mapping<dim> const & mapping);

  /**
   * Copies the mass scaling factor, the time, and the velocities of the convective term.
   */
  void
  update_momentum_operator(MomentumOperator<dim, double> const & momentum_operator_double);

  void
  update_viscosity(VectorTypeDouble const & velocity);

  /**
   * Penalty parameters of the momentum operator.
   */
  void
  update_penalty_parameters(VectorTypeDouble const & velocity);

  void
  update_projection_operator(VectorTypeDouble const & velocity, double const time_step_size);

  /**
   * Returns a nullptr if the operator is not initialized.
   */
  MomentumOperator<dim, float> const *
  get_momentum_operator() const;

  /**
   * Returns a nullptr if the operator is not initialized.
   */
  ProjectionOperator<dim, float> const *
  get_projection_operator() const;

  /**
   * Returns a nullptr if the preconditioner is not initialized.
   */
  PreconditionerBase<float> const *
  get_inverse_mass_preconditioner() const;

private:
  typedef dealii::LinearAlgebra::distributed::Vector<float> VectorType;

  void
  convert(VectorType & dst, VectorTypeDouble const & src) const;

  dealii::AffineConstraints<float> constraints;
  dealii::MatrixFree<dim, float>   matrix_free;
  unsigned int                     quad_index_momentum;

  std::shared_ptr<MomentumOperator<dim, float>>               momentum_operator;
  std::shared_ptr<ProjectionOperator<dim, float>>             projection_operator;
  std::shared_ptr<InverseMassPreconditioner<dim, dim, float>> inverse_mass_preconditioner;

  // The operators store pointers to these vectors.
  VectorType velocity_momentum, velocity_projection;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_VELOCITY_OPERATORS_SINGLE_PRECISION_H_ \
        */
