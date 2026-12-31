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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_MOMENTUM_OPERATOR_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_MOMENTUM_OPERATOR_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/generalized_newtonian_model.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/continuity_penalty_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/convective_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/divergence_penalty_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/grad_div_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_kernel.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/viscous_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/turbulence_model.h>
#include <exadg/incompressible_navier_stokes/user_interface/viscosity_model_data.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/operators/mass_kernel.h>
#include <exadg/operators/operator_base.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
class ReducedOrderPortOperators;

template<int dim>
struct MomentumOperatorData : public OperatorBaseData
{
  MomentumOperatorData()
    : OperatorBaseData(),
      unsteady_problem(false),
      convective_problem(false),
      viscous_problem(false),
      grad_div_problem(false),
      divergence_penalty_problem(false),
      continuity_penalty_problem(false),
      continuity_penalty_use_boundary_data(false)
  {
  }

  bool unsteady_problem;
  bool convective_problem;
  bool viscous_problem;

  // grad-div term for augmented Lagrangian preconditioning, see GradDivKernel
  bool grad_div_problem;

  // optional divergence and continuity penalty terms in velocity preconditioner
  bool divergence_penalty_problem;
  bool continuity_penalty_problem;
  bool continuity_penalty_use_boundary_data;

  TurbulenceModelData           turbulence_model_data;
  GeneralizedNewtonianModelData generalized_newtonian_model_data;

  std::shared_ptr<dealii::Function<dim>>       prescribed_viscosity_function;
  std::map<dealii::types::material_id, double> material_viscosities;

  // optional penalty term of an obstacle, nullptr if there is no obstacle
  std::shared_ptr<ImmersedObstacle<dim> const> immersed_obstacle;

  Operators::ConvectiveKernelData        convective_kernel_data;
  Operators::ViscousKernelData           viscous_kernel_data;
  Operators::GradDivKernelData           grad_div_kernel_data;
  Operators::DivergencePenaltyKernelData divergence_penalty_kernel_data;
  Operators::ContinuityPenaltyKernelData continuity_penalty_kernel_data;

  std::shared_ptr<BoundaryDescriptorU<dim> const> bc;
};

template<int dim, typename Number>
class MomentumOperator : public OperatorBase<dim, Number, dim>
{
private:
  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> tensor;

  typedef OperatorBase<dim, Number, dim> Base;

  typedef typename Base::VectorType     VectorType;
  typedef typename Base::IntegratorCell IntegratorCell;
  typedef typename Base::IntegratorFace IntegratorFace;

public:
  // required by preconditioner interfaces
  typedef Number value_type;

  MomentumOperator();

  /**
   * This function creates own kernels for the different terms of the combined PDE operator. This
   * function is typically called when using this operator as the PDE operator in multigrid.
   */
  void
  initialize(dealii::MatrixFree<dim, Number> const &   matrix_free,
             dealii::AffineConstraints<Number> const & affine_constraints,
             MomentumOperatorData<dim> const &         data,
             dealii::Mapping<dim> const &              mapping);

  void
  initialize(dealii::MatrixFree<dim, Number> const &                   matrix_free,
             dealii::AffineConstraints<Number> const &                 affine_constraints,
             MomentumOperatorData<dim> const &                         data,
             std::shared_ptr<Operators::ViscousKernel<dim, Number>>    viscous_kernel,
             std::shared_ptr<Operators::ConvectiveKernel<dim, Number>> convective_kernel);

  MomentumOperatorData<dim> const &
  get_data() const;

  Operators::ConvectiveKernelData
  get_convective_kernel_data() const;

  Operators::ViscousKernelData
  get_viscous_kernel_data() const;

  std::shared_ptr<Operators::ViscousKernel<dim, Number>> const &
  get_viscous_kernel() const
  {
    return viscous_kernel;
  }

  std::shared_ptr<Operators::ConvectiveKernel<dim, Number>> const &
  get_convective_kernel() const
  {
    return convective_kernel;
  }

  /**
   * `operator_device` is the equivalent operator on the device (GPU). It is updated the next time
   * it is used after the linearization of this operator has changed.
   */
  void
  set_operator_device(std::shared_ptr<Portable::OperatorBase<Number>> operator_device_in)
  {
    operator_device = operator_device_in;
  }

  VectorType const &
  get_velocity() const;

  VectorType const &
  get_grid_velocity() const;

  /*
   * Interface required by Newton solver.
   */
  void
  set_solution_linearization(VectorType const & velocity);

  /*
   * Update of operator (required, e.g., for multigrid).
   */
  virtual void
  update_after_grid_motion();

  void
  set_velocity_copy(VectorType const & velocity) const;

  void
  set_velocity_ptr(VectorType const & velocity) const;

  void
  set_grid_velocity_copy(VectorType const & grid_velocity) const;

  Number
  get_scaling_factor_mass_operator() const;

  void
  set_scaling_factor_mass_operator(Number const & number);

  virtual void
  update_viscosity(VectorType const & velocity) const;

  void
  update_penalty_parameters(VectorType const & velocity) const;

  /*
   * Kernels of the penalty terms, nullptr if the operator does not contain these terms.
   */
  std::shared_ptr<Operators::DivergencePenaltyKernel<dim, Number> const>
  get_divergence_penalty_kernel() const
  {
    return div_penalty_kernel;
  }

  std::shared_ptr<Operators::ContinuityPenaltyKernel<dim, Number> const>
  get_continuity_penalty_kernel() const
  {
    return conti_penalty_kernel;
  }

  /*
   * Kernel of the grad-div term, nullptr if the operator does not contain this term.
   */
  std::shared_ptr<Operators::GradDivKernel<dim, Number> const>
  get_grad_div_kernel() const
  {
    return grad_div_kernel;
  }

  /*
   * Kernel of the penalty term of the obstacle, nullptr if there is no obstacle.
   */
  std::shared_ptr<Operators::ImmersedObstacleKernel<dim, Number>>
  get_immersed_obstacle_kernel() const
  {
    return immersed_obstacle_kernel;
  }

  /*
   * Set the time at which the state of the obstacle is evaluated.
   */
  void
  update_immersed_obstacle(double const time) const;

  void
  set_reduced_order_port_operators(
    ReducedOrderPortOperators<dim, Number> const * port_operators_in);

  /*
   * Interfaces of OperatorBase.
   */
  void
  apply(VectorType & dst, VectorType const & src) const override;

  void
  apply_before_after(
    VectorType &                                                        dst,
    VectorType const &                                                  src,
    std::function<void(const unsigned int, const unsigned int)> const & before,
    std::function<void(const unsigned int, const unsigned int)> const & after) const override;

  void
  apply_add(VectorType & dst, VectorType const & src) const override;

  void
  add_diagonal(VectorType & diagonal) const override;

  void
  rhs(VectorType & dst) const final;

  void
  rhs_add(VectorType & dst) const final;

  void
  evaluate(VectorType & dst, VectorType const & src) const final;

  void
  evaluate_add(VectorType & dst, VectorType const & src) const final;

  std::vector<dealii::Tensor<1, dim>>
  get_transport_velocity_at_vertices() const final;

private:
  void
  initialize_grad_div_kernel();

  void
  initialize_penalty_kernels();

  void
  initialize_immersed_obstacle_kernel();

  // weight of the grad-div term at a quadrature point: the viscosity for
  // Operators::GradDivKernelData::viscosity_weighting, else one
  scalar
  get_grad_div_weight_cell(unsigned int const cell, unsigned int const q) const;

  scalar
  get_grad_div_weight_interior_face(unsigned int const face, unsigned int const q) const;

  scalar
  get_grad_div_weight_boundary_face(unsigned int const face, unsigned int const q) const;

  void
  reinit_cell_derived(IntegratorCell & integrator, unsigned int const cell) const final;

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

protected:
  // linearized operator
  void
  do_cell_integral(IntegratorCell & integrator) const final;

  // linearized operator
  void
  do_face_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const final;

  // linearized operator
  void
  do_face_int_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const final;

  // linearized operator

  // TODO
  // This function is currently only needed due to limitations of deal.II which do
  // currently not allow to access neighboring data in case of cell-based face loops.
  // Once this functionality is available, this function should be removed again.
  void
  do_face_int_integral_cell_based(IntegratorFace & integrator_m,
                                  IntegratorFace & integrator_p) const final;

  // linearized operator
  void
  do_face_ext_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const final;

  // linearized operator
  void
  do_boundary_integral(IntegratorFace &                   integrator,
                       OperatorType const &               operator_type,
                       dealii::types::boundary_id const & boundary_id) const final;

private:
  MomentumOperatorData<dim> operator_data;

  std::shared_ptr<MassKernel<dim, Number>>                         mass_kernel;
  std::shared_ptr<Operators::ConvectiveKernel<dim, Number>>        convective_kernel;
  std::shared_ptr<Portable::OperatorBase<Number>>                  operator_device;
  std::shared_ptr<Operators::ViscousKernel<dim, Number>>           viscous_kernel;
  std::shared_ptr<Operators::GradDivKernel<dim, Number>>           grad_div_kernel;
  std::shared_ptr<Operators::DivergencePenaltyKernel<dim, Number>> div_penalty_kernel;
  std::shared_ptr<Operators::ContinuityPenaltyKernel<dim, Number>> conti_penalty_kernel;
  std::shared_ptr<Operators::ImmersedObstacleKernel<dim, Number>>  immersed_obstacle_kernel;

  // Flag signaling that the `viscous_kernel` is managed by this class.
  bool viscous_kernel_own_storage;

  // Variable viscosity models for when `viscous_kernel` is managed by this class.
  mutable TurbulenceModel<dim, Number>           turbulence_model_own_storage;
  mutable GeneralizedNewtonianModel<dim, Number> generalized_newtonian_model_own_storage;

  double scaling_factor_mass;

  ReducedOrderPortOperators<dim, Number> const * reduced_order_port_operators = nullptr;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_MOMENTUM_OPERATOR_H_ \
        */
