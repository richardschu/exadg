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

#ifndef EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_FIBROUS_TISSUE_H_
#define EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_FIBROUS_TISSUE_H_

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/point.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/operators/variable_coefficients.h>
#include <exadg/structure/material/material.h>

namespace ExaDG
{
namespace Structure
{
template<int dim>
struct IncompressibleFibrousTissueData : public MaterialData
{
  typedef dealii::LinearAlgebra::distributed::Vector<float> VectorType;

  IncompressibleFibrousTissueData(
    MaterialType const &                             type,
    double const &                                   shear_modulus,
    double const &                                   bulk_modulus,
    double const &                                   fiber_angle_phi_in_degree,
    double const &                                   fiber_H_11,
    double const &                                   fiber_H_22,
    double const &                                   fiber_H_33,
    double const &                                   fiber_k_1,
    double const &                                   fiber_k_2,
    double const &                                   fiber_switch_limit,
    std::shared_ptr<std::vector<VectorType> const>   e1_orientations,
    std::shared_ptr<std::vector<VectorType> const>   e2_orientations,
    std::shared_ptr<std::vector<VectorType> const>   stiffness_scaling,
    std::shared_ptr<std::vector<VectorType> const>   robin_k_scaling,
    std::vector<unsigned int> const                  degree_per_level,
    double const &                                   point_tolerance,
    Type2D const &                                   type_two_dim,
    std::shared_ptr<dealii::Function<dim>> const     shear_modulus_function = nullptr,
    std::shared_ptr<std::vector<unsigned int> const> degree_per_level_ptr   = nullptr)
    : MaterialData(type),
      shear_modulus(shear_modulus),
      shear_modulus_function(shear_modulus_function),
      bulk_modulus(bulk_modulus),
      fiber_angle_phi_in_degree(fiber_angle_phi_in_degree),
      fiber_H_11(fiber_H_11),
      fiber_H_22(fiber_H_22),
      fiber_H_33(fiber_H_33),
      fiber_k_1(fiber_k_1),
      fiber_k_2(fiber_k_2),
      fiber_switch_limit(fiber_switch_limit),
      e1_orientations(e1_orientations),
      e2_orientations(e2_orientations),
      stiffness_scaling(stiffness_scaling),
      robin_k_scaling(robin_k_scaling),
      degree_per_level(degree_per_level),
      degree_per_level_ptr(degree_per_level_ptr),
      point_tolerance(point_tolerance),
      type_two_dim(type_two_dim)
  {
  }

  // Reference shear modulus mu. A spatially varying stiffness is given either
  // by `shear_modulus_function` mu(x) or by the field `stiffness_scaling` c(x)
  // (not both) and scales all stiffness parameters, i.e., the shear modulus,
  // `bulk_modulus`, and `fiber_k_1`, by the same factor c(x) = mu(x) / mu,
  // like the StiffnessScalingHook of the other material models.
  double                                 shear_modulus;
  std::shared_ptr<dealii::Function<dim>> shear_modulus_function;

  double bulk_modulus;

  double fiber_angle_phi_in_degree;
  double fiber_H_11;
  double fiber_H_22;
  double fiber_H_33;
  double fiber_k_1;
  double fiber_k_2;
  double fiber_switch_limit;

  std::shared_ptr<std::vector<VectorType> const>   e1_orientations;
  std::shared_ptr<std::vector<VectorType> const>   e2_orientations;
  std::shared_ptr<std::vector<VectorType> const>   stiffness_scaling;
  std::shared_ptr<std::vector<VectorType> const>   robin_k_scaling;
  std::vector<unsigned int> const                  degree_per_level;
  std::shared_ptr<std::vector<unsigned int> const> degree_per_level_ptr;
  double                                           point_tolerance;

  Type2D type_two_dim;
};

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
class IncompressibleFibrousTissue : public Material<dim, Number>
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number>  VectorType;
  typedef std::pair<unsigned int, unsigned int>               Range;
  typedef CellIntegrator<dim, dim /* n_components */, Number> IntegratorCell;
  typedef FaceIntegrator<dim, dim /* n_components */, Number> IntegratorFace;

  typedef dealii::VectorizedArray<Number>                                  scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>>          vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>>          tensor;
  typedef dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>> symmetric_tensor;

  IncompressibleFibrousTissue(dealii::MatrixFree<dim, Number> const &      matrix_free,
                              unsigned int const                           dof_index,
                              unsigned int const                           quad_index,
                              IncompressibleFibrousTissueData<dim> const & data,
                              bool const                                   spatial_integration,
                              bool const                                   force_material_residual,
                              Number const jacobian_tolerance = get_J_tol<Number>());

  /*
   * The second Piola-Kirchhoff stress is defined as S = S_vol + S_iso + S_c
   * (Flory split to the ground matrix, collagen contribution considers full
   * deformation gradient), where we have strain energy density functions
   * Psi_vol and Psi_iso defined as
   *
   * Psi_vol = bulk_modulus/4 * ( J^2 - 1 - 2*ln(J) )
   *
   * Psi_iso = shear_modulus/2 * ( I_1_bar - trace(I) )
   *
   * Psi_c   = sum_(i=4,6) k_1/(2*k_2) * ( exp(k_2*E_i^2) - 1 ) if I_i > 1 ,
   *                       0 else.
   *
   * Here, we have the classic relations
   *
   * F = I + Grad(displacement) ,
   *
   * J = det(F) ,
   *
   * C = F^T * F ,
   *
   * I_1 = tr(C) ,
   *
   * I_1_bar = J^(-2/3) * I_1 ,
   *
   * I_i = (M_1 (x) M_1) : C ,
   *
   * with mean fiber direction M_1 for fiber family i. We compute a
   * strain-like measure for each fiber family i,
   *
   * E_i = H_i : (C - I) ,
   *
   * structure tensor
   *
   * H_i = sum_(j=1,2,3) H_jj * M_j (x) M_j ,
   *
   * for fiber family i, mean fiber direction M_1, tangential fiber
   * direction M_2 and orthogonal (no dispersion) fiber direction M_3.
   * The coefficients H_jj, j = 1,2,3, are derived from fiber dispersion
   * parameters a and b,
   *
   * H_11 = (1 - H_33)/2 * (1 + Bessel_1(a) / Bessel_0(a)) ,
   *
   * H_22 = (1 - H_33)/2 * (1 - Bessel_1(a) / Bessel_0(a)) ,
   *
   * H_33 = 1/(4*b) - exp(-2*b) / ( sqrt(2*pi*b) * erf(sqrt(2*b)) ) ,
   *
   * where Bessel_1() and Bessel_0() are the Bessel functions of first
   * kind of order 0 and 1, and erf() is the error function, such that
   * given the fiber parameters, Hjj, j = 1,2,3 can be computed once up
   * front. We thus end up with
   *
   * S_vol = bulk_modulus/2 * (J^2 - 1) C^(-1)
   *
   * S_iso = shear_modulus * J^(-2/3) * ( I - 1/3 * I_1 * C^(-1) )
   *
   * S_c   = sum_(i=4,6) 2*k_1 * exp(k_2*E_i^2) * E_i * H_i if I_i > 1 ,
   *                     0 else.
   *
   */
  symmetric_tensor
  second_piola_kirchhoff_stress(tensor const &     gradient_displacement,
                                unsigned int const cell,
                                unsigned int const q) const final;

  symmetric_tensor
  second_piola_kirchhoff_stress_eval(tensor const &     gradient_displacement,
                                     unsigned int const cell,
                                     unsigned int const q) const final;

  scalar
  strain_energy_density_eval(tensor const &     gradient_displacement,
                             unsigned int const cell,
                             unsigned int const q) const final;

  symmetric_tensor
  second_piola_kirchhoff_stress(unsigned int const cell, unsigned int const q) const final;

  symmetric_tensor
  second_piola_kirchhoff_stress_displacement_derivative(tensor const &     gradient_increment,
                                                        tensor const &     gradient_displacement,
                                                        unsigned int const cell,
                                                        unsigned int const q) const final;

  symmetric_tensor
  kirchhoff_stress(tensor const &     gradient_displacement,
                   unsigned int const cell,
                   unsigned int const q) const final;

  symmetric_tensor
  kirchhoff_stress_eval(tensor const &     gradient_displacement,
                        unsigned int const cell,
                        unsigned int const q) const final;

  symmetric_tensor
  kirchhoff_stress(unsigned int const cell, unsigned int const q) const final;

  symmetric_tensor
  contract_with_J_times_C(symmetric_tensor const & symmetric_gradient_increment,
                          tensor const &           gradient_displacement,
                          unsigned int const       cell,
                          unsigned int const       q) const final;

  symmetric_tensor
  contract_with_J_times_C(symmetric_tensor const & symmetric_gradient_increment,
                          unsigned int const       cell,
                          unsigned int const       q) const final;

  /*
   * Store linearization data depending on cache level.
   */
  void
  do_set_cell_linearization_data(
    std::shared_ptr<CellIntegrator<dim, dim /* n_components */, Number>> const integrator_lin,
    unsigned int const                                                         cell) const final;

  scalar
  one_over_J(unsigned int const cell, unsigned int const q) const final;

  tensor
  gradient_displacement(unsigned int const cell, unsigned int const q) const final;

  // Return the local material orientation.
  std::vector<vector>
  get_material_orientation_E1_E2(unsigned int const cell, unsigned int const q) const final;

  // Return the stored mean fiber orientation `M_1` per fiber family.
  std::vector<vector>
  get_mean_fiber_directions_M1(unsigned int const cell, unsigned int const q) const final;

  // Return the local scaling for the Robin boundary condition's displacemet component.
  scalar
  get_robin_k_scaling(unsigned int const face, unsigned int const q) const final;

  /*
   * Pull back the fiber directions to the reference configuration of
   * `matrix_free`. The orientation vectors `E_1`, `E_2` (or the default ones)
   * describe the circumferential and longitudinal directions in the current
   * configuration, which `displacement` maps the reference configuration to.
   * With the deformation gradient F, the spatial mean fiber direction
   * m_1 = cos(phi) E_1 - sin(phi) E_2 and the wall normal
   * n = E_1 x E_2 / |E_1 x E_2|, we set
   *   M_1 = F^-1 m_1 / |F^-1 m_1| (mean fiber direction as a material line),
   *   N   = F^T n / |F^T n|       (normal of the material wall surface),
   *   M_2 = N x M_1               (in the wall surface, orthogonal to M_1).
   * For zero displacement and orthonormal `E_1`, `E_2`, these are the
   * directions set at setup. Only implemented for dim = 3.
   */
  void
  update_fiber_directions(dealii::MatrixFree<dim, Number> const & matrix_free,
                          VectorType const &                      displacement) const final;

  bool
  tracks_fiber_switch_state() const final
  {
    return true;
  }

  unsigned long long
  update_cell_fiber_switch_state(IntegratorCell const & integrator,
                                 unsigned int const     cell) const final;

  unsigned long long
  count_cell_fiber_switch_differences(IntegratorCell const & integrator,
                                      unsigned int const     cell) const final;

  void
  reset_fiber_switch_state() const final;

  MaterialLawDevice
  get_law_device() const final
  {
    return modify_F_and_J_in_place(invalid_jacobian_treatment) ?
             MaterialLawDevice::NotImplemented :
             MaterialLawDevice::IncompressibleNeoHookean;
  }

  dealii::Tensor<1, 3, scalar>
  get_parameters_device(unsigned int const cell, unsigned int const q) const final
  {
    dealii::Tensor<1, 3, scalar> parameters;
    parameters[0] = bulk_modulus;
    parameters[1] = shear_modulus;
    parameters[2] = fiber_k_1;
    if(material_parameters_are_variable)
      parameters *= stiffness_scaling_coefficients.get_coefficient_cell(cell, q);

    return parameters;
  }

  bool
  parameters_may_change() const final
  {
    return false;
  }

  FiberParametersDevice
  get_fiber_parameters_device() const final
  {
    FiberParametersDevice parameters;
    parameters.n_families              = fiber_direction_M_1.size();
    parameters.k_2                     = fiber_k_2;
    parameters.switch_limit            = fiber_switch_limit;
    parameters.upper_bound_exponential = compute_numerical_upper_bound(fiber_k_1);
    return parameters;
  }

  std::pair<vector, symmetric_tensor>
  get_fiber_data_device(unsigned int const family,
                        unsigned int const cell,
                        unsigned int const q) const final
  {
    vector const M_1 = fiber_direction_M_1[family].get_coefficient_cell(cell, q);
    return {M_1, get_structure_tensor(M_1, family, cell, q)};
  }

private:
  /*
   * Store factors involving (potentially variable) shear modulus in integration points in cells,
   * inner faces and boundary faces.
   */
  void
  cell_loop_set_coefficients(dealii::MatrixFree<dim, Number> const & matrix_free,
                             VectorType &                            dst,
                             VectorType const &                      src,
                             Range const &                           range) const;

  void
  cell_loop_update_fiber_directions(dealii::MatrixFree<dim, Number> const & matrix_free,
                                    VectorType &                            dst,
                                    VectorType const &                      src,
                                    Range const &                           range) const;

  /*
   * Normalize the orientation vector `E`, which is replaced by `E_default`
   * where its norm is below a tolerance.
   */
  static vector
  normalize_orientation(vector const & E, dealii::Tensor<1, dim> const & E_default);

  void
  face_loop_set_coefficients(dealii::MatrixFree<dim, Number> const & matrix_free,
                             VectorType &                            dst,
                             VectorType const &                      src,
                             Range const &                           range) const;

  void
  boundary_face_loop_set_coefficients(dealii::MatrixFree<dim, Number> const & matrix_free,
                                      VectorType &                            dst,
                                      VectorType const &                      src,
                                      Range const &                           range) const;

  /*
   * Helper functions to replace frequently appearing terms.
   */
  template<bool force_evaluation>
  DEAL_II_ALWAYS_INLINE scalar
  get_c1(scalar const &           Jm1,
         scalar const &           J_pow,
         symmetric_tensor const & E,
         scalar const &           shear_modulus,
         unsigned int const       cell,
         unsigned int const       q) const;

  template<bool force_evaluation>
  DEAL_II_ALWAYS_INLINE scalar
  get_c2(scalar const &           Jm1,
         scalar const &           J_pow,
         symmetric_tensor const & E,
         scalar const &           shear_modulus,
         unsigned int const       cell,
         unsigned int const       q) const;

  template<bool force_evaluation>
  DEAL_II_ALWAYS_INLINE scalar
  get_c3(vector const &           M_1,
         symmetric_tensor const & E,
         scalar const &           E_i,
         unsigned int const       i,
         unsigned int const       cell,
         unsigned int const       q) const;

  template<bool force_evaluation>
  DEAL_II_ALWAYS_INLINE scalar
  get_J_pow(scalar const & Jm1, unsigned int const cell, unsigned int const q) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_structure_tensor(vector const & M_1, vector const & M_2) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  get_structure_tensor(vector const &     M_1,
                       unsigned int const i,
                       unsigned int const cell,
                       unsigned int const q) const;

  template<bool force_evaluation>
  DEAL_II_ALWAYS_INLINE scalar
  get_E_i(symmetric_tensor const & H_i,
          symmetric_tensor const & E,
          unsigned int const       i,
          unsigned int const       cell,
          unsigned int const       q) const;

  DEAL_II_ALWAYS_INLINE Number
  compute_numerical_upper_bound(Number const & fiber_k_1) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_S_ground_matrix_stable(tensor const &           gradient_displacement,
                                 symmetric_tensor const & C_inv,
                                 scalar const &           J_pow,
                                 scalar const &           Jm1,
                                 scalar const &           shear_modulus,
                                 unsigned int const       cell,
                                 unsigned int const       q) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_S_ground_matrix_unstable(symmetric_tensor const & C_inv,
                                   scalar const &           J_pow,
                                   scalar const &           c1,
                                   scalar const &           shear_modulus) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_S_fiber_i(scalar const & c3, scalar const & E_i, symmetric_tensor const & H_i) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_tau_stable(symmetric_tensor const & S_fiber,
                     tensor const &           F,
                     symmetric_tensor const & e,
                     scalar const &           Jm1,
                     scalar const &           J_pow,
                     scalar const &           shear_modulus,
                     unsigned int const       cell,
                     unsigned int const       q) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_tau_unstable(symmetric_tensor const & S_fiber,
                       tensor const &           F,
                       scalar const &           J_pow,
                       scalar const &           c1,
                       scalar const &           shear_modulus) const;

  /*
   * Data required to evaluate the tangent, loaded or computed depending on the
   * `cache_level`.
   */
  struct TangentData
  {
    tensor           F;
    symmetric_tensor E; // only for CacheLevel::None
    scalar           J_pow;
    scalar           c1;
    scalar           c2;
  };

  DEAL_II_ALWAYS_INLINE TangentData
  get_tangent_data(tensor const &     gradient_displacement,
                   unsigned int const cell,
                   unsigned int const q) const;

  /*
   * Structure tensor, strain-like quantity and coefficient of fiber family `i`,
   * loaded or computed depending on the `cache_level`. The Green-Lagrange
   * strain `E` is only used for CacheLevel::None.
   */
  struct FiberData
  {
    symmetric_tensor H_i;
    scalar           E_i;
    scalar           c3;
  };

  DEAL_II_ALWAYS_INLINE FiberData
  get_fiber_data(symmetric_tensor const & E,
                 unsigned int const       i,
                 unsigned int const       cell,
                 unsigned int const       q) const;

  /*
   * Contraction of the spatial tangent of the ground matrix with the symmetric gradient increment,
   * i.e., J * c : (X), with the left Cauchy-Green tensor b = F * F^T.
   */
  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_J_times_C_contraction_ground_matrix(symmetric_tensor const & symmetric_gradient_increment,
                                              symmetric_tensor const & b,
                                              scalar const &           J_pow,
                                              scalar const &           c1,
                                              scalar const &           c2) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_J_times_C_contraction_fiber_i(symmetric_tensor const & symmetric_gradient_increment,
                                        symmetric_tensor const & F_times_H_i_times_FT,
                                        scalar const &           E_i,
                                        scalar const &           c3) const;

  unsigned int dof_index;
  unsigned int quad_index;

  IncompressibleFibrousTissueData<dim> const & data;
  Number const                                 shear_modulus;
  Number const                                 bulk_modulus;
  Number const                                 fiber_k_1;
  Number const                                 fiber_k_2;
  Number const                                 fiber_angle_phi_in_degree;
  Number const                                 fiber_H_11;
  Number const                                 fiber_H_22;
  Number const                                 fiber_H_33;
  Number const                                 fiber_switch_limit;

  // Shear modulus at the current quadrature point, i.e., `shear_modulus` times
  // `stiffness_scaling_coefficients` if `material_parameters_are_variable`.
  // Overwritten in each evaluation, i.e., not a constant reference value.
  mutable scalar material_parameters_stored;

  bool const orientation_vectors_provided;

  // cache coefficients for spatially varying material parameters and exterior support:
  // scaling factor of the material parameters per quadrature point, set once at
  // setup in cell_loop_set_coefficients()
  bool                                 material_parameters_are_variable;
  mutable VariableCoefficients<scalar> stiffness_scaling_coefficients;

  bool                                 robin_k_scaling_is_variable;
  mutable VariableCoefficients<scalar> robin_k_scaling_coefficients;

  // cache linearization data depending on cache_level and spatial_integration
  bool         spatial_integration;
  bool         force_material_residual;
  Number const jacobian_tolerance;

  // required for nonlinear operator
  mutable VariableCoefficients<scalar> one_over_J_coefficients;
  mutable VariableCoefficients<tensor> gradient_displacement_coefficients;

  mutable std::vector<VariableCoefficients<vector>> fiber_direction_M_1;
  mutable std::vector<VariableCoefficients<vector>> fiber_direction_M_2;

  std::shared_ptr<VectorType> e1_orientation_dof_vector;
  std::shared_ptr<VectorType> e2_orientation_dof_vector;
  std::shared_ptr<VectorType> stiffness_scaling_dof_vector;
  std::shared_ptr<VectorType> robin_k_scaling_dof_vector;

  // scalar cache level
  mutable VariableCoefficients<scalar> Jm1_coefficients;
  mutable VariableCoefficients<scalar> J_pow_coefficients;
  mutable VariableCoefficients<scalar> c1_coefficients;
  mutable VariableCoefficients<scalar> c2_coefficients;

  mutable std::vector<VariableCoefficients<scalar>> c3_coefficients;
  mutable std::vector<VariableCoefficients<scalar>> E_i_coefficients;

  // tensor cache level
  mutable VariableCoefficients<symmetric_tensor> kirchhoff_stress_coefficients;
  mutable VariableCoefficients<symmetric_tensor> b_coefficients;

  mutable VariableCoefficients<symmetric_tensor> second_piola_kirchhoff_stress_coefficients;
  mutable VariableCoefficients<tensor>           F_inv_coefficients;
  mutable VariableCoefficients<symmetric_tensor> C_inv_coefficients;

  mutable std::vector<VariableCoefficients<symmetric_tensor>> fiber_structure_tensor;
  mutable std::vector<VariableCoefficients<symmetric_tensor>> F_times_H_i_times_FT_coefficients;

  // Per-quadrature-point active-family bitmask (0xFF before first evaluation)
  // used to count tension-compression switch transitions across Newton steps.
  unsigned int                       n_q_points_per_cell;
  std::vector<unsigned char>         n_active_lanes_per_cell;
  mutable std::vector<unsigned char> fiber_switch_mask;
};
} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_FIBROUS_TISSUE_H_ */
