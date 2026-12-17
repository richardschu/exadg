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

#ifndef EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_CONSISTENT_SPLITTING_OPERATORS_H_
#define EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_CONSISTENT_SPLITTING_OPERATORS_H_

// C/C++
#include <array>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/operators/operator_base.h>
#include <exadg/structure/user_interface/boundary_descriptor.h>
#include <exadg/structure/user_interface/enum_types.h>
#include <exadg/structure/user_interface/material_descriptor.h>

namespace ExaDG
{
namespace Structure
{
/*
 * Compute cofactor matrix H = cof(F) for 2D and 3D deformation gradients F
 * using polynomial cofactor expressions without division by det(F).
 */
template<int dim, typename ValueType>
inline DEAL_II_ALWAYS_INLINE //
  dealii::Tensor<2, dim, ValueType>
  compute_cofactor(dealii::Tensor<2, dim, ValueType> const & F)
{
  dealii::Tensor<2, dim, ValueType> H;
  if constexpr(dim == 2)
  {
    H[0][0] = F[1][1];
    H[0][1] = -F[1][0];
    H[1][0] = -F[0][1];
    H[1][1] = F[0][0];
  }
  else
  {
    H[0][0] = F[1][1] * F[2][2] - F[1][2] * F[2][1];
    H[0][1] = F[1][2] * F[2][0] - F[1][0] * F[2][2];
    H[0][2] = F[1][0] * F[2][1] - F[1][1] * F[2][0];
    H[1][0] = F[2][1] * F[0][2] - F[2][2] * F[0][1];
    H[1][1] = F[2][2] * F[0][0] - F[2][0] * F[0][2];
    H[1][2] = F[2][0] * F[0][1] - F[2][1] * F[0][0];
    H[2][0] = F[0][1] * F[1][2] - F[0][2] * F[1][1];
    H[2][1] = F[0][2] * F[1][0] - F[0][0] * F[1][2];
    H[2][2] = F[0][0] * F[1][1] - F[0][1] * F[1][0];
  }
  return H;
}

/*
 * Directional derivative D(cof F)[dF], used both for the linearized momentum
 * cofactor tangent and for the exact polynomial rate H_dot = D(cof F)[Grad V].
 */
template<int dim, typename ValueType>
inline DEAL_II_ALWAYS_INLINE //
  dealii::Tensor<2, dim, ValueType>
  compute_cofactor_directional_derivative(dealii::Tensor<2, dim, ValueType> const & F,
                                          dealii::Tensor<2, dim, ValueType> const & dF)
{
  dealii::Tensor<2, dim, ValueType> dH;
  if constexpr(dim == 2)
  {
    dH[0][0] = dF[1][1];
    dH[0][1] = -dF[1][0];
    dH[1][0] = -dF[0][1];
    dH[1][1] = dF[0][0];
  }
  else
  {
    for(unsigned int i = 0; i < 3; ++i)
    {
      unsigned int const i1 = (i + 1) % 3;
      unsigned int const i2 = (i + 2) % 3;
      for(unsigned int j = 0; j < 3; ++j)
      {
        unsigned int const j1 = (j + 1) % 3;
        unsigned int const j2 = (j + 2) % 3;
        dH[i][j] = dF[i1][j1] * F[i2][j2] + F[i1][j1] * dF[i2][j2] - dF[i1][j2] * F[i2][j1] -
                   F[i1][j2] * dF[i2][j1];
      }
    }
  }
  return dH;
}

/*
 * Ramped exterior pressure of a Robin boundary at time t.
 */
double
get_robin_exterior_pressure(RobinParameters const & robin_parameters, double const time);

/*
 * Shear modulus of the incompressible neo-Hookean material at all cell
 * quadrature points of `matrix_free`, ordered as [cell batch][q].
 */
template<int dim, typename Number>
dealii::AlignedVector<dealii::VectorizedArray<Number>>
compute_shear_modulus_at_cell_quadrature_points(dealii::MatrixFree<dim, Number> const & matrix_free,
                                                unsigned int const                      dof_index,
                                                unsigned int const                      quad_index,
                                                MaterialDescriptor const & material_descriptor);

template<int dim>
struct SplittingOperatorData : public OperatorBaseData
{
  std::shared_ptr<BoundaryDescriptor<dim> const> bc;
  std::shared_ptr<MaterialDescriptor const>      material_descriptor;

  CofactorTreatment cofactor_treatment          = CofactorTreatment::Implicit;
  double            augmented_lagrangian_factor = 0.0;
  double            grad_div_parameter          = 0.0;
  double            density                     = 1.0;
  bool              pull_back_traction          = false;

  // DoF index without Dirichlet constraints used to read coefficient vectors
  // on the DoFHandler of the operator.
  unsigned int dof_index_coefficients = dealii::numbers::invalid_unsigned_int;
};

/*
 * Matrix-free linearized tangent operator of the consistent splitting
 * momentum step with augmented Lagrangian, grad-div stabilization, and
 * Robin spring-dashpot-pressure boundaries. The operator owns its
 * quadrature-point coefficients, which are evaluated from vectors on its own
 * MatrixFree object, such that it can be used on multigrid levels.
 */
template<int dim, typename Number>
class SplittingMomentumOperator : public OperatorBase<dim, Number, dim>
{
public:
  typedef Number                         value_type;
  typedef OperatorBase<dim, Number, dim> Base;
  typedef typename Base::VectorType      VectorType;
  typedef typename Base::IntegratorCell  IntegratorCell;
  typedef typename Base::IntegratorFace  IntegratorFace;

  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> tensor;

  SplittingMomentumOperator();

  void
  initialize(dealii::MatrixFree<dim, Number> const &   matrix_free_in,
             dealii::AffineConstraints<Number> const & constraints_in,
             SplittingOperatorData<dim> const &        data_in);

  SplittingOperatorData<dim> const &
  get_data() const;

  /*
   * Mass factor rho_0 (gamma_0/dt)^2 (+ damping) and velocity factor
   * gamma_0/dt of the current step.
   */
  void
  set_step_factors(double const mass_factor_in, double const velocity_factor_in);

  double
  get_mass_factor() const;

  double
  get_velocity_factor() const;

  /*
   * Point of linearization u_lin, extrapolated displacement u_star (used for
   * the extrapolated cofactor only), and optional BDF velocity history sum
   * u_hist_vel (used for the exact implicit-cofactor grad-div tangent), read
   * via dof_index_coefficients.
   */
  void
  set_linearization(VectorType const & u_lin,
                    VectorType const & u_star,
                    VectorType const * u_hist_vel = nullptr);

  /*
   * Extrapolated pressure p^*, read from the component `first_component` of
   * the vector `p` on the DoFHandler with index `dof_index_p`.
   */
  void
  set_pressure(VectorType const & p, unsigned int const dof_index_p, unsigned int const component);

  bool
  has_robin_boundary() const;

  /*
   * Restrict the operator to the mass term and the linear Robin spring and
   * dashpot tangents (no elastic, pressure, augmentation or follower terms),
   * used for the pressure-increment correction.
   */
  void
  set_mass_and_support_only(bool const flag);

private:
  void
  reinit_cell_derived(IntegratorCell & integrator, unsigned int const cell) const override;

  void
  do_cell_integral(IntegratorCell & integrator) const override;

  void
  do_boundary_integral_continuous(IntegratorFace &                   integrator,
                                  OperatorType const &               operator_type,
                                  unsigned int const                 face,
                                  dealii::types::boundary_id const & boundary_id) const override;

  bool
  has_follower_pressure() const;

  SplittingOperatorData<dim> operator_data;

  double mass_factor;
  double velocity_factor;
  bool   mass_and_support_only = false;

  unsigned int         n_q_points_cell;
  unsigned int         n_q_points_face;
  mutable unsigned int current_cell;

  dealii::AlignedVector<scalar> mu_q;
  dealii::AlignedVector<tensor> F_lin_q;
  dealii::AlignedVector<tensor> H_lin_q;
  dealii::AlignedVector<scalar> J_lin_q;
  dealii::AlignedVector<tensor> H_mom_q;
  dealii::AlignedVector<scalar> J_mom_q;
  dealii::AlignedVector<tensor> gV_lin_q;
  bool                          has_gV_lin;
  dealii::AlignedVector<scalar> p_star_q;

  // F at the point of linearization on boundary faces for the follower
  // pressure tangent, ordered as [boundary face batch][q].
  dealii::AlignedVector<tensor> F_lin_face_q;
};

/*
 * Matrix-free variable-metric pressure Poisson operator
 *   (H Grad q_h, rho_0^{-1} H Grad p_h)_{Omega_0}
 * with H = cof(F) evaluated on a given configuration.
 */
template<int dim, typename Number>
class SplittingPressurePoissonOperator : public OperatorBase<dim, Number, 1>
{
public:
  typedef Number                        value_type;
  typedef OperatorBase<dim, Number, 1>  Base;
  typedef typename Base::VectorType     VectorType;
  typedef typename Base::IntegratorCell IntegratorCell;

  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> tensor;

  SplittingPressurePoissonOperator();

  void
  initialize(dealii::MatrixFree<dim, Number> const &   matrix_free_in,
             dealii::AffineConstraints<Number> const & constraints_in,
             SplittingOperatorData<dim> const &        data_in);

  SplittingOperatorData<dim> const &
  get_data() const;

  /*
   * Configuration from a vector-valued displacement on the DoFHandler with
   * index `dof_index_u`.
   */
  void
  set_configuration(VectorType const & u, unsigned int const dof_index_u);

  /*
   * Configuration from the displacement components, each given as scalar
   * field on the DoFHandler of the operator (read via dof_index_coefficients).
   */
  void
  set_configuration_components(std::array<VectorType, dim> const & u_components);

  /*
   * Traction-boundary pressure values written into constrained DoFs by
   * set_inhomogeneous_constrained_values().
   */
  void
  set_boundary_pressure(VectorType const *                 boundary_pressure_in,
                        std::vector<unsigned char> const * boundary_dof_flags_in);

  void
  set_inhomogeneous_constrained_values(VectorType & solution) const override;

  /*
   * Weak Robin (impedance) rows (alpha p_h, q_h)_{Gamma} on the boundaries
   * `ids`, with alpha at the boundary face quadrature points, ordered as
   * [boundary face batch][q]. Enables the boundary face integrals; must be
   * called before the operator is evaluated.
   */
  void
  set_robin_boundary(std::set<dealii::types::boundary_id> const & ids,
                     dealii::AlignedVector<scalar> const *        alpha_face_q_in);

private:
  typedef typename Base::IntegratorFace IntegratorFace;

  void
  reinit_cell_derived(IntegratorCell & integrator, unsigned int const cell) const override;

  void
  do_cell_integral(IntegratorCell & integrator) const override;

  void
  do_boundary_integral_continuous(IntegratorFace &                   integrator,
                                  OperatorType const &               operator_type,
                                  unsigned int const                 face,
                                  dealii::types::boundary_id const & boundary_id) const override;

  SplittingOperatorData<dim> operator_data;

  unsigned int         n_q_points_cell;
  unsigned int         n_q_points_face = 0;
  mutable unsigned int current_cell;

  std::set<dealii::types::boundary_id> robin_ids;
  dealii::AlignedVector<scalar> const * robin_alpha_face_q = nullptr;

  dealii::AlignedVector<tensor> H_q;

  VectorType const *                 boundary_pressure;
  std::vector<unsigned char> const * boundary_dof_flags;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_CONSISTENT_SPLITTING_OPERATORS_H_ */
