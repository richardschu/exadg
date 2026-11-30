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

#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/grad_div_operator.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
void
GradDivOperator<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &   matrix_free,
  dealii::AffineConstraints<Number> const & affine_constraints,
  GradDivOperatorData<dim> const &          data)
{
  operator_data = data;

  Base::reinit(matrix_free, affine_constraints, data);

  kernel.reinit(matrix_free, data.dof_index, data.kernel_data);

  this->integrator_flags = kernel.get_integrator_flags();
}

template<int dim, typename Number>
void
GradDivOperator<dim, Number>::update()
{
  kernel.calculate_penalty_parameter(this->get_matrix_free(), operator_data.dof_index);
}

template<int dim, typename Number>
void
GradDivOperator<dim, Number>::reinit_face_derived(IntegratorFace &   integrator_m,
                                                  IntegratorFace &   integrator_p,
                                                  unsigned int const face) const
{
  (void)face;

  kernel.reinit_face(integrator_m, integrator_p);
}

template<int dim, typename Number>
void
GradDivOperator<dim, Number>::reinit_boundary_face_derived(IntegratorFace &   integrator_m,
                                                           unsigned int const face) const
{
  (void)face;

  kernel.reinit_boundary_face(integrator_m);
}

template<int dim, typename Number>
void
GradDivOperator<dim, Number>::reinit_face_cell_based_derived(
  IntegratorFace &                 integrator_m,
  IntegratorFace &                 integrator_p,
  unsigned int const               cell,
  unsigned int const               face,
  dealii::types::boundary_id const boundary_id) const
{
  (void)cell;
  (void)face;

  kernel.reinit_face_cell_based(boundary_id, integrator_m, integrator_p);
}

template<int dim, typename Number>
void
GradDivOperator<dim, Number>::do_cell_integral(IntegratorCell & integrator) const
{
  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    integrator.submit_gradient(kernel.get_volume_flux(integrator.get_gradient(q)), q);
}

template<int dim, typename Number>
void
GradDivOperator<dim, Number>::do_face_integral(IntegratorFace & integrator_m,
                                               IntegratorFace & integrator_p) const
{
  for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
  {
    vector const flux = kernel.calculate_flux(integrator_m.get_value(q),
                                              integrator_p.get_value(q),
                                              integrator_m.normal_vector(q));

    integrator_m.submit_value(flux, q);
    integrator_p.submit_value(-flux, q);
  }
}

template<int dim, typename Number>
void
GradDivOperator<dim, Number>::do_face_int_integral(IntegratorFace & integrator_m,
                                                   IntegratorFace & integrator_p) const
{
  (void)integrator_p;

  for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
  {
    vector const value_p; // set exterior value to zero
    integrator_m.submit_value(
      kernel.calculate_flux(integrator_m.get_value(q), value_p, integrator_m.normal_vector(q)), q);
  }
}

template<int dim, typename Number>
void
GradDivOperator<dim, Number>::do_face_ext_integral(IntegratorFace & integrator_m,
                                                   IntegratorFace & integrator_p) const
{
  (void)integrator_m;

  for(unsigned int q = 0; q < integrator_p.n_q_points; ++q)
  {
    vector const value_m; // set interior value to zero
    // the exterior side gets the negative flux, see do_face_integral()
    integrator_p.submit_value(
      -kernel.calculate_flux(value_m, integrator_p.get_value(q), integrator_p.normal_vector(q)), q);
  }
}

template<int dim, typename Number>
void
GradDivOperator<dim, Number>::do_boundary_integral(
  IntegratorFace &                   integrator,
  OperatorType const &               operator_type,
  dealii::types::boundary_id const & boundary_id) const
{
  BoundaryTypeU const boundary_type = operator_data.bc->get_boundary_type(boundary_id);

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    vector const value_m = calculate_interior_value(q, integrator, operator_type);
    vector const value_p = calculate_exterior_value(value_m,
                                                    q,
                                                    integrator,
                                                    operator_type,
                                                    boundary_type,
                                                    boundary_id,
                                                    operator_data.bc,
                                                    this->time);

    integrator.submit_value(kernel.calculate_flux(value_m, value_p, integrator.normal_vector(q)),
                            q);
  }
}

template class GradDivOperator<2, float>;
template class GradDivOperator<2, double>;

template class GradDivOperator<3, float>;
template class GradDivOperator<3, double>;

} // namespace IncNS
} // namespace ExaDG
