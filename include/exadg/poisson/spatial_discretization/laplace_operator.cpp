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
#include <exadg/matrix_free/cell_and_face_ranges.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/poisson/spatial_discretization/laplace_operator.h>
#include <exadg/poisson/spatial_discretization/weak_boundary_conditions.h>

namespace ExaDG
{
namespace Poisson
{
template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::initialize(
  dealii::MatrixFree<dim, Number> const &   matrix_free,
  dealii::AffineConstraints<Number> const & affine_constraints,
  LaplaceOperatorData<rank, dim> const &    data,
  bool const                                assemble_matrix)
{
  operator_data = data;

  Base::reinit(matrix_free, affine_constraints, data);

  kernel.reinit(matrix_free, data.kernel_data, data.dof_index);

  this->integrator_flags = kernel.get_integrator_flags(this->is_dg);

  update_coefficient();

  if(assemble_matrix)
    this->assemble_matrix_if_matrix_based();
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::calculate_penalty_parameter(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  unsigned int const                      dof_index)
{
  kernel.calculate_penalty_parameter(matrix_free, dof_index);
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::update_penalty_parameter()
{
  calculate_penalty_parameter(this->get_matrix_free(), this->get_data().dof_index);
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::update_coefficient()
{
  if(operator_data.cell_coefficient != nullptr)
  {
    dealii::AlignedVector<dealii::VectorizedArray<Number>> coefficients;
    compute_coefficients_of_cell_batches(coefficients,
                                         *operator_data.cell_coefficient,
                                         this->get_matrix_free());
    kernel.set_coefficients(coefficients);
  }
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::vmult(VectorType & dst, VectorType const & src) const
{
  Base::vmult(dst, src);

  if(has_additional_operator())
    additional_operator(dst, src);
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::vmult(
  VectorType &                                                        dst,
  VectorType const &                                                  src,
  std::function<void(const unsigned int, const unsigned int)> const & before,
  std::function<void(const unsigned int, const unsigned int)> const & after) const
{
  if(has_additional_operator())
  {
    before(0, src.locally_owned_size());
    vmult(dst, src);
    after(0, dst.locally_owned_size());
  }
  else
  {
    Base::vmult(dst, src, before, after);
  }
}

template<int dim, typename Number, int n_components>
dealii::AlignedVector<dealii::VectorizedArray<Number>>
LaplaceOperator<dim, Number, n_components>::get_penalty_parameter_of_faces() const
{
  AssertThrow(this->is_dg, dealii::ExcMessage("This function is only implemented for DG."));

  unsigned int const n_inner_faces = this->matrix_free->n_inner_face_batches();
  unsigned int const n_faces       = n_inner_faces + this->matrix_free->n_boundary_face_batches();

  FaceIntegratorMixed<dim, n_components, Number> integrator_m_mixed(*this->matrix_free,
                                                                    true,
                                                                    operator_data.dof_index,
                                                                    operator_data.quad_index);
  FaceIntegratorMixed<dim, n_components, Number> integrator_p_mixed(*this->matrix_free,
                                                                    false,
                                                                    operator_data.dof_index,
                                                                    operator_data.quad_index);

  dealii::AlignedVector<dealii::VectorizedArray<Number>> penalty_parameter(n_faces);
  for(unsigned int face = 0; face < n_faces; ++face)
  {
    integrator_m_mixed.reinit(face);
    if(face < n_inner_faces)
    {
      integrator_p_mixed.reinit(face);
      kernel.reinit_face(integrator_m_mixed.get(),
                         integrator_p_mixed.get(),
                         operator_data.dof_index);
    }
    else
      kernel.reinit_boundary_face(integrator_m_mixed.get(), operator_data.dof_index);

    penalty_parameter[face] = kernel.get_penalty_parameter();
  }

  return penalty_parameter;
}

template<int dim, typename Number, int n_components>
std::array<dealii::AlignedVector<dealii::VectorizedArray<Number>>, 2>
LaplaceOperator<dim, Number, n_components>::get_coefficients_of_faces() const
{
  std::array<dealii::AlignedVector<dealii::VectorizedArray<Number>>, 2> coefficients;

  auto const & coefficients_cells = kernel.get_coefficients();
  if(coefficients_cells.size() == 0)
    return coefficients;

  FaceIntegratorMixed<dim, n_components, Number> integrator_m_mixed(*this->matrix_free,
                                                                    true,
                                                                    operator_data.dof_index,
                                                                    operator_data.quad_index);
  FaceIntegratorMixed<dim, n_components, Number> integrator_p_mixed(*this->matrix_free,
                                                                    false,
                                                                    operator_data.dof_index,
                                                                    operator_data.quad_index);

  unsigned int const n_inner_faces = this->matrix_free->n_inner_face_batches();
  unsigned int const n_faces       = n_inner_faces + this->matrix_free->n_boundary_face_batches();
  coefficients[0].resize(n_faces);
  coefficients[1].resize(n_faces);
  for(unsigned int face = 0; face < n_faces; ++face)
  {
    integrator_m_mixed.reinit(face);
    coefficients[0][face] = integrator_m_mixed.get().read_cell_data(coefficients_cells);
    coefficients[1][face] = coefficients[0][face];
    if(face < n_inner_faces)
    {
      integrator_p_mixed.reinit(face);
      coefficients[1][face] = integrator_p_mixed.get().read_cell_data(coefficients_cells);
    }
  }

  return coefficients;
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::rhs_add_dirichlet_bc_from_dof_vector(
  VectorType &       dst,
  VectorType const & src) const
{
  AssertThrow(this->is_dg, dealii::ExcMessage("This function is only implemented for DG."));

  VectorType tmp;
  tmp.reinit(dst, false /* init with 0 */);

  this->matrix_free->loop(&This::cell_loop_empty,
                          &This::face_loop_empty,
                          &This::boundary_face_loop_inhom_operator_dirichlet_bc_from_dof_vector,
                          this,
                          tmp,
                          src,
                          false /* zero_dst_vector */,
                          dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                          dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);

  // multiply by -1.0 since the boundary face integrals have to be shifted to the right-hand side
  dst.add(-1.0, tmp);
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::rhs_add_dirichlet_bc_from_face_values(
  VectorType &               dst,
  FaceValuesFunction const & face_values) const
{
  AssertThrow(this->is_dg, dealii::ExcMessage("This function is only implemented for DG."));

  VectorType tmp;
  tmp.reinit(dst, false /* init with 0 */);

  FaceIntegratorMixed<dim, n_components, Number> integrator_m_mixed(*this->matrix_free,
                                                                    true,
                                                                    operator_data.dof_index,
                                                                    operator_data.quad_index);

  dealii::AlignedVector<value> boundary_values;

  // the boundary face integrals only write to locally owned cells
  unsigned int const begin = this->matrix_free->n_inner_face_batches();
  unsigned int const end   = begin + this->matrix_free->n_boundary_face_batches();
  for(unsigned int face = begin; face < end; ++face)
  {
    integrator_m_mixed.reinit(face);
    IntegratorFace & integrator_m = integrator_m_mixed.get();
    this->reinit_boundary_face(integrator_m, face);

    boundary_values.resize(integrator_m.n_q_points);
    face_values(face, boundary_values);

    do_boundary_integral_dirichlet_bc_from_values(integrator_m,
                                                  this->matrix_free->get_boundary_id(face),
                                                  boundary_values);

    integrator_m.integrate_scatter(this->integrator_flags.face_integrate, tmp);
  }

  // multiply by -1.0 since the boundary face integrals have to be shifted to
  // the right-hand side
  dst.add(-1.0, tmp);
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::reinit_cell_derived(IntegratorCell &   integrator,
                                                                unsigned int const cell) const
{
  (void)cell;

  kernel.reinit_cell(integrator);
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::reinit_face_derived(IntegratorFace &   integrator_m,
                                                                IntegratorFace &   integrator_p,
                                                                unsigned int const face) const
{
  (void)face;

  kernel.reinit_face(integrator_m, integrator_p, operator_data.dof_index);
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::reinit_boundary_face_derived(
  IntegratorFace &   integrator_m,
  unsigned int const face) const
{
  (void)face;

  kernel.reinit_boundary_face(integrator_m, operator_data.dof_index);
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::reinit_face_cell_based_derived(
  IntegratorFace &                 integrator_m,
  IntegratorFace &                 integrator_p,
  unsigned int const               cell,
  unsigned int const               face,
  dealii::types::boundary_id const boundary_id) const
{
  (void)cell;
  (void)face;

  kernel.reinit_face_cell_based(boundary_id, integrator_m, integrator_p, operator_data.dof_index);
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::do_cell_integral(IntegratorCell & integrator) const
{
  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    integrator.submit_gradient(kernel.calculate_volume_flux(integrator.get_gradient(q)), q);
  }
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::do_face_integral(IntegratorFace & integrator_m,
                                                             IntegratorFace & integrator_p) const
{
  for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
  {
    value value_m = integrator_m.get_value(q);
    value value_p = integrator_p.get_value(q);

    value gradient_flux = kernel.calculate_gradient_flux(value_m, value_p);

    value normal_gradient_m = integrator_m.get_normal_derivative(q);
    value normal_gradient_p = integrator_p.get_normal_derivative(q);

    value value_flux =
      kernel.calculate_value_flux(normal_gradient_m, normal_gradient_p, value_m, value_p);

    integrator_m.submit_normal_derivative(kernel.get_coefficient_m() * gradient_flux, q);
    integrator_p.submit_normal_derivative(kernel.get_coefficient_p() * gradient_flux, q);

    integrator_m.submit_value(-value_flux, q);
    integrator_p.submit_value(value_flux, q); // + sign since n⁺ = -n⁻
  }
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::do_face_int_integral(
  IntegratorFace & integrator_m,
  IntegratorFace & integrator_p) const
{
  (void)integrator_p;

  for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
  {
    // set exterior value to zero
    value value_m = integrator_m.get_value(q);
    value value_p = value();

    value gradient_flux = kernel.calculate_gradient_flux(value_m, value_p);

    // set exterior value to zero
    value normal_gradient_m = integrator_m.get_normal_derivative(q);
    value normal_gradient_p = value();

    value value_flux =
      kernel.calculate_value_flux(normal_gradient_m, normal_gradient_p, value_m, value_p);

    integrator_m.submit_normal_derivative(kernel.get_coefficient_m() * gradient_flux, q);
    integrator_m.submit_value(-value_flux, q);
  }
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::do_face_ext_integral(
  IntegratorFace & integrator_m,
  IntegratorFace & integrator_p) const
{
  (void)integrator_m;

  for(unsigned int q = 0; q < integrator_p.n_q_points; ++q)
  {
    // set value_m to zero
    value value_p = integrator_p.get_value(q);
    value value_m = value();

    value gradient_flux = kernel.calculate_gradient_flux(value_p, value_m);

    // minus sign to get the correct normal vector n⁺ = -n⁻
    value normal_gradient_p = -integrator_p.get_normal_derivative(q);
    value normal_gradient_m = value();

    value value_flux =
      kernel.calculate_value_flux(normal_gradient_m, normal_gradient_p, value_p, value_m);

    // opposite sign since n⁺ = -n⁻
    integrator_p.submit_normal_derivative(-(kernel.get_coefficient_p() * gradient_flux), q);
    integrator_p.submit_value(-value_flux, q);
  }
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::do_boundary_integral(
  IntegratorFace &                   integrator_m,
  OperatorType const &               operator_type,
  dealii::types::boundary_id const & boundary_id) const
{
  BoundaryType boundary_type = operator_data.bc->get_boundary_type(boundary_id);

  for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
  {
    value value_m =
      calculate_interior_value<dim, Number, n_components, rank>(q, integrator_m, operator_type);
    value value_p = calculate_exterior_value<dim, Number, n_components, rank>(value_m,
                                                                              q,
                                                                              integrator_m,
                                                                              operator_type,
                                                                              boundary_type,
                                                                              boundary_id,
                                                                              operator_data.bc,
                                                                              this->time);

    value gradient_flux = kernel.calculate_gradient_flux(value_m, value_p);

    value normal_gradient_m =
      calculate_interior_normal_gradient<dim, Number, n_components, rank>(q,
                                                                          integrator_m,
                                                                          operator_type);
    value normal_gradient_p =
      calculate_exterior_normal_gradient<dim, Number, n_components, rank>(normal_gradient_m,
                                                                          q,
                                                                          integrator_m,
                                                                          operator_type,
                                                                          boundary_type,
                                                                          boundary_id,
                                                                          operator_data.bc,
                                                                          this->time);

    value value_flux =
      kernel.calculate_value_flux(normal_gradient_m, normal_gradient_p, value_m, value_p);

    integrator_m.submit_normal_derivative(kernel.get_coefficient_m() * gradient_flux, q);
    integrator_m.submit_value(-value_flux, q);
  }
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::cell_loop_empty(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;

  // do nothing
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::face_loop_empty(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;

  // do nothing
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::
  boundary_face_loop_inhom_operator_dirichlet_bc_from_dof_vector(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           range) const
{
  IntegratorFace integrator_m = IntegratorFace(
    *this->matrix_free, range, true, operator_data.dof_index, operator_data.quad_index);

  for(unsigned int face = range.first; face < range.second; face++)
  {
    this->reinit_boundary_face(integrator_m, face);

    // deviating from the standard function boundary_face_loop_inhom_operator()
    // because the boundary condition comes from the vector src
    integrator_m.gather_evaluate(src, this->integrator_flags.face_evaluate);

    // the desired boundary value g is obtained as integrator_m.get_value(q)
    dealii::AlignedVector<value> boundary_values(integrator_m.n_q_points);
    for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
      boundary_values[q] = integrator_m.get_value(q);

    do_boundary_integral_dirichlet_bc_from_values(integrator_m,
                                                  matrix_free.get_boundary_id(face),
                                                  boundary_values);

    integrator_m.integrate_scatter(this->integrator_flags.face_integrate, dst);
  }
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::do_boundary_integral_dirichlet_bc_from_values(
  IntegratorFace &                     integrator_m,
  dealii::types::boundary_id const &   boundary_id,
  dealii::AlignedVector<value> const & boundary_values) const
{
  OperatorType const operator_type = OperatorType::inhomogeneous;

  BoundaryType boundary_type = operator_data.bc->get_boundary_type(boundary_id);

  for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
  {
    value value_m =
      calculate_interior_value<dim, Number, n_components, rank>(q, integrator_m, operator_type);

    // deviating from the standard boundary_face_loop_inhom_operator() function,
    // because the boundary condition is given at the quadrature points
    value value_p = value();
    if(boundary_type == BoundaryType::Dirichlet)
    {
      value_p = 2.0 * boundary_values[q];
    }
    else if(boundary_type == BoundaryType::Neumann)
    {
      // do nothing
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage("Boundary type of face is invalid or not implemented."));
    }

    value gradient_flux = kernel.calculate_gradient_flux(value_m, value_p);

    value normal_gradient_m =
      calculate_interior_normal_gradient<dim, Number, n_components, rank>(q,
                                                                          integrator_m,
                                                                          operator_type);
    value normal_gradient_p =
      calculate_exterior_normal_gradient<dim, Number, n_components, rank>(normal_gradient_m,
                                                                          q,
                                                                          integrator_m,
                                                                          operator_type,
                                                                          boundary_type,
                                                                          boundary_id,
                                                                          operator_data.bc,
                                                                          this->time);

    value value_flux =
      kernel.calculate_value_flux(normal_gradient_m, normal_gradient_p, value_m, value_p);

    integrator_m.submit_normal_derivative(kernel.get_coefficient_m() * gradient_flux, q);
    integrator_m.submit_value(-value_flux, q);
  }
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::do_boundary_integral_continuous(
  IntegratorFace &                   integrator_m,
  OperatorType const &               operator_type,
  unsigned int const                 face,
  dealii::types::boundary_id const & boundary_id) const
{
  (void)face;

  if(operator_type == OperatorType::inhomogeneous or operator_type == OperatorType::full)
  {
    BoundaryType boundary_type = operator_data.bc->get_boundary_type(boundary_id);

    for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
    {
      value neumann_value = calculate_neumann_value<dim, Number, n_components, rank>(
        q, integrator_m, boundary_type, boundary_id, operator_data.bc, this->time);

      integrator_m.submit_value(-neumann_value, q);
    }
  }
  else if(operator_type == OperatorType::homogeneous)
  {
    // `OperatorType::homogeneous` does not involve boundary integrals. We still need to submit
    // zeroes for consistency.
    value zero;
    zero = 0.0;
    for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
    {
      integrator_m.submit_value(zero, q);
    }
  }
  else
  {
    AssertThrow(false,
                dealii::ExcMessage("OperatorType not supported in "
                                   "LaplaceOperator::do_boundary_integral_continuous()"));
  }
}

template<int dim, typename Number, int n_components>
void
LaplaceOperator<dim, Number, n_components>::set_inhomogeneous_constrained_values(
  VectorType & dst) const
{
  // standard Dirichlet boundary conditions
  std::map<dealii::types::global_dof_index, double> boundary_values;
  for(auto dbc : operator_data.bc->dirichlet_bc)
  {
    dbc.second->set_time(this->get_time());

    dealii::ComponentMask mask     = dealii::ComponentMask();
    auto                  dbc_mask = operator_data.bc->dirichlet_bc_component_mask.find(dbc.first);
    if(dbc_mask != operator_data.bc->dirichlet_bc_component_mask.end())
      mask = dbc_mask->second;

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

  dst.update_ghost_values();

  // DirichletCached type boundary conditions
  if(not(operator_data.bc->dirichlet_cached_bc.empty()))
  {
    unsigned int const dof_index  = operator_data.dof_index;
    unsigned int const quad_index = operator_data.quad_index_support_points;

    for(auto const & range : get_boundary_face_ranges(*this->matrix_free, dof_index))
    {
      IntegratorFace integrator(*this->matrix_free, range, true, dof_index, quad_index);

      for(unsigned int face = range.first; face < range.second; ++face)
      {
        dealii::types::boundary_id const boundary_id = this->matrix_free->get_boundary_id(face);

        BoundaryType const boundary_type = operator_data.bc->get_boundary_type(boundary_id);

        if(boundary_type == BoundaryType::DirichletCached)
        {
          integrator.reinit(face);
          integrator.read_dof_values(dst);

          for(unsigned int q = 0; q < integrator.n_q_points; ++q)
          {
            unsigned int const local_face_number =
              this->matrix_free->get_face_info(face).interior_face_no;

            unsigned int const index =
              integrator.get_shape_info().face_to_cell_index_nodal[local_face_number][q];

            dealii::Tensor<rank, dim, dealii::VectorizedArray<Number>> g;

            if(boundary_type == BoundaryType::DirichletCached)
            {
              auto bc = operator_data.bc->get_dirichlet_cached_data();

              g = FunctionEvaluator<rank, dim, Number>::value(*bc, face, q, quad_index);
            }
            else
            {
              AssertThrow(false, dealii::ExcMessage("Not implemented."));
            }

            integrator.submit_dof_value(g, index);
          }

          integrator.set_dof_values_plain(dst);
        }
        else
        {
          AssertThrow(boundary_type == BoundaryType::Dirichlet or
                        boundary_type == BoundaryType::Neumann,
                      dealii::ExcMessage("BoundaryType not implemented."));
        }
      }
    }
  }

  // Periodicity and hanging node constraints are enforced strongly for
  // continuous spaces. They may refer to Dirichlet degrees of freedom, so we
  // resolve them after setting the Dirichlet values. `distribute()` sets the
  // locally owned values only, so we discard the ghost values written above
  // and update them afterwards.
  if(not this->is_dg)
  {
    unsigned int const dof_index_inhomogeneous = this->get_dof_index_inhomogeneous();
    dealii::AffineConstraints<Number> const & constraints =
      this->matrix_free->get_affine_constraints(dof_index_inhomogeneous);
    dst.zero_out_ghost_values();
    constraints.distribute(dst);
    dst.update_ghost_values();
  }
}

template class LaplaceOperator<2, float, 1>;
template class LaplaceOperator<2, double, 1>;
template class LaplaceOperator<2, float, 2>;
template class LaplaceOperator<2, double, 2>;

template class LaplaceOperator<3, float, 1>;
template class LaplaceOperator<3, double, 1>;
template class LaplaceOperator<3, float, 3>;
template class LaplaceOperator<3, double, 3>;

} // namespace Poisson
} // namespace ExaDG
