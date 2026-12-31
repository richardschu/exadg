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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_GRAD_DIV_OPERATOR_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_GRAD_DIV_OPERATOR_H_

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/weak_boundary_conditions.h>
#include <exadg/incompressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/matrix_free/integrators.h>
#include <exadg/operators/integrator_flags.h>
#include <exadg/operators/interior_penalty_parameter.h>
#include <exadg/operators/mapping_flags.h>
#include <exadg/operators/operator_base.h>

namespace ExaDG
{
namespace IncNS
{
namespace Operators
{
struct GradDivKernelData
{
  GradDivKernelData() : gamma(0.0), penalty_factor(1.0), viscosity_weighting(false)
  {
  }

  // coefficient of the grad-div term, same unit as the kinematic viscosity
  double gamma;

  // factor of the penalty parameter of the normal jumps, see
  // IP::get_penalty_factor()
  double penalty_factor;

  // multiply the term by the viscosity at the quadrature points, i.e.,
  // gamma * nu instead of gamma, matching gamma B^T M_p(1/nu)^{-1} B
  bool viscosity_weighting;
};

/*
 * Grad-div term for discontinuous velocity spaces,
 *
 *   gamma * [ sum_K (div(u), div(v))_K + sum_F tau_F ([u*n], [v*n])_F ],
 *
 * with the interior penalty parameter tau_F ~ (k+1)^2 / h_F of the viscous
 * term. The faces include the boundary faces, where the exterior value is
 * defined by the boundary conditions as for the other terms (mirror
 * principle). The term is consistent, since the exact solution is
 * divergence-free and has continuous normal components.
 *
 * The term mimics the augmented Lagrangian term gamma * B^T M_p^{-1} B of the
 * discontinuous Galerkin discretization: (M_p^{-1} B u, q) is the L2
 * projection onto the pressure space of the broken divergence minus a lifting
 * of the normal jumps. The lifting is bounded by the face term via the
 * discrete trace inequality, such that
 *
 *   B^T M_p^{-1} B <= C * (cell term + face term)
 *
 * with C independent of h, and the grad-div term in turn is bounded by the
 * norm in which the discretization is inf-sup stable. Together, the Schur
 * complement of the stabilized system satisfies
 *
 *   beta^2 / (C_A nu + C_G gamma) M_p <= S_gamma <= C / gamma M_p,
 *
 * which motivates the Schur complement approximation -S^{-1} ~ (nu + gamma)
 * M_p^{-1} for large gamma. In contrast to B^T M_p^{-1} B, which couples
 * neighbors of neighbors, the grad-div term has the stencil of the other
 * terms of the momentum operator. However, it also acts on discretely
 * divergence-free velocities (parts of the divergence outside of the pressure
 * space, normal jumps), i.e., it changes the discrete solution.
 */
template<int dim, typename Number>
class GradDivKernel
{
private:
  typedef CellIntegrator<dim, dim, Number> IntegratorCell;
  typedef FaceIntegrator<dim, dim, Number> IntegratorFace;

  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> tensor;

public:
  void
  reinit(dealii::MatrixFree<dim, Number> const & matrix_free,
         unsigned int const                      dof_index,
         GradDivKernelData const &               data_in)
  {
    data = data_in;

    calculate_penalty_parameter(matrix_free, dof_index);

    // degree of the finite element, e.g., of a multigrid level
    dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);
    penalty_factor =
      IP::get_penalty_factor<dim, Number>(dof_handler.get_fe().degree,
                                          get_element_type(dof_handler.get_triangulation()),
                                          data.penalty_factor);
  }

  void
  calculate_penalty_parameter(dealii::MatrixFree<dim, Number> const & matrix_free,
                              unsigned int const                      dof_index)
  {
    IP::calculate_penalty_parameter<dim, Number>(array_penalty_parameter, matrix_free, dof_index);
  }

  GradDivKernelData const &
  get_data() const
  {
    return data;
  }

  // penalty parameter of the normal jumps of the current face
  scalar
  get_penalty_parameter() const
  {
    return tau;
  }

  static IntegratorFlags
  get_integrator_flags()
  {
    IntegratorFlags flags;

    flags.cell_evaluate  = dealii::EvaluationFlags::gradients;
    flags.cell_integrate = dealii::EvaluationFlags::gradients;

    flags.face_evaluate  = dealii::EvaluationFlags::values;
    flags.face_integrate = dealii::EvaluationFlags::values;

    return flags;
  }

  static MappingFlags
  get_mapping_flags()
  {
    MappingFlags flags;

    flags.cells       = dealii::update_JxW_values | dealii::update_gradients;
    flags.inner_faces = dealii::update_JxW_values | dealii::update_normal_vectors;
    flags.boundary_faces =
      dealii::update_JxW_values | dealii::update_normal_vectors | dealii::update_quadrature_points;

    return flags;
  }

  void
  reinit_face(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const
  {
    tau = data.gamma * penalty_factor *
          std::max(integrator_m.read_cell_data(array_penalty_parameter),
                   integrator_p.read_cell_data(array_penalty_parameter));
  }

  void
  reinit_boundary_face(IntegratorFace & integrator_m) const
  {
    tau = data.gamma * penalty_factor * integrator_m.read_cell_data(array_penalty_parameter);
  }

  void
  reinit_face_cell_based(dealii::types::boundary_id const boundary_id,
                         IntegratorFace &                 integrator_m,
                         IntegratorFace &                 integrator_p) const
  {
    if(boundary_id == dealii::numbers::internal_face_boundary_id)
      reinit_face(integrator_m, integrator_p);
    else
      reinit_boundary_face(integrator_m);
  }

  /*
   * Volume flux, i.e., the term tested by the gradient of the test function:
   * gamma * div(u) * I.
   */
  inline DEAL_II_ALWAYS_INLINE //
    tensor
    get_volume_flux(tensor const & gradient) const
  {
    tensor       flux;
    scalar const divergence = data.gamma * trace(gradient);
    for(unsigned int d = 0; d < dim; ++d)
      flux[d][d] = divergence;
    return flux;
  }

  /*
   * Face flux tested by the test function of the interior side:
   * tau * ((u⁻ - u⁺) * n⁻) n⁻. The exterior side gets the negative value.
   */
  inline DEAL_II_ALWAYS_INLINE //
    vector
    calculate_flux(vector const & value_m, vector const & value_p, vector const & normal_m) const
  {
    return tau * ((value_m - value_p) * normal_m) * normal_m;
  }

private:
  GradDivKernelData data;

  // inverse length scale of each cell, see IP::calculate_penalty_parameter()
  dealii::AlignedVector<scalar> array_penalty_parameter;

  // factor (k+1)^2 of the interior penalty parameter
  Number penalty_factor = 1.0;

  mutable scalar tau;
};

} // namespace Operators

template<int dim>
struct GradDivOperatorData : public OperatorBaseData
{
  GradDivOperatorData() : OperatorBaseData()
  {
  }

  Operators::GradDivKernelData kernel_data;

  std::shared_ptr<BoundaryDescriptorU<dim> const> bc;
};

/*
 * Stand-alone grad-div operator, used for the inhomogeneous boundary terms on
 * the right-hand side and in the residual. The linearized momentum operator
 * contains the same kernel, see MomentumOperator.
 */
template<int dim, typename Number>
class GradDivOperator : public OperatorBase<dim, Number, dim>
{
private:
  typedef OperatorBase<dim, Number, dim> Base;

  typedef typename Base::IntegratorCell IntegratorCell;
  typedef typename Base::IntegratorFace IntegratorFace;

  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;

public:
  void
  initialize(dealii::MatrixFree<dim, Number> const &   matrix_free,
             dealii::AffineConstraints<Number> const & affine_constraints,
             GradDivOperatorData<dim> const &          data);

  void
  update();

private:
  void
  reinit_face_derived(IntegratorFace &   integrator_m,
                      IntegratorFace &   integrator_p,
                      unsigned int const face) const final;

  void
  reinit_boundary_face_derived(IntegratorFace & integrator_m, unsigned int const face) const final;

  void
  reinit_face_cell_based_derived(IntegratorFace &                 integrator_m,
                                 IntegratorFace &                 integrator_p,
                                 unsigned int const               cell,
                                 unsigned int const               face,
                                 dealii::types::boundary_id const boundary_id) const final;

  void
  do_cell_integral(IntegratorCell & integrator) const final;

  void
  do_face_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const final;

  void
  do_face_int_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const final;

  void
  do_face_ext_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const final;

  void
  do_boundary_integral(IntegratorFace &                   integrator,
                       OperatorType const &               operator_type,
                       dealii::types::boundary_id const & boundary_id) const final;

  GradDivOperatorData<dim> operator_data;

  Operators::GradDivKernel<dim, Number> kernel;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_GRAD_DIV_OPERATOR_H_ \
        */
