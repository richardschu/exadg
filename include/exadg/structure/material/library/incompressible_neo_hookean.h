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

#ifndef EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_NEO_HOOKEAN_H_
#define EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_NEO_HOOKEAN_H_

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/point.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/operators/variable_coefficients.h>
#include <exadg/structure/material/material.h>
#include <exadg/structure/material/stiffness_scaling.h>

namespace ExaDG
{
namespace Structure
{
template<int dim>
struct IncompressibleNeoHookeanData : public MaterialData
{
  IncompressibleNeoHookeanData(
    MaterialType const &                             type,
    double const &                                   shear_modulus,
    double const &                                   bulk_modulus,
    Type2D const &                                   type_two_dim,
    std::shared_ptr<dealii::Function<dim>> const     shear_modulus_function = nullptr,
    std::shared_ptr<dealii::Function<dim>> const     bulk_modulus_function  = nullptr,
    std::shared_ptr<StiffnessScalingHook<dim> const> stiffness_scaling_hook = nullptr)
    : MaterialData(type),
      shear_modulus(shear_modulus),
      shear_modulus_function(shear_modulus_function),
      bulk_modulus(bulk_modulus),
      bulk_modulus_function(bulk_modulus_function),
      type_two_dim(type_two_dim),
      stiffness_scaling_hook(stiffness_scaling_hook)
  {
  }

  double                                 shear_modulus;
  std::shared_ptr<dealii::Function<dim>> shear_modulus_function;

  double                                 bulk_modulus;
  std::shared_ptr<dealii::Function<dim>> bulk_modulus_function;
  Type2D                                 type_two_dim;

  std::shared_ptr<StiffnessScalingHook<dim> const> stiffness_scaling_hook;
};

template<int dim,
         typename Number,
         InvalidJacobianTreatment invalid_jacobian_treatment,
         bool                     stable_formulation,
         CacheLevel               cache_level>
class IncompressibleNeoHookean : public Material<dim, Number>
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;
  typedef std::pair<unsigned int, unsigned int>              Range;
  typedef CellIntegrator<dim, dim, Number>                   IntegratorCell;

  typedef dealii::VectorizedArray<Number>                                  scalar;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>>          tensor;
  typedef dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>> symmetric_tensor;

  IncompressibleNeoHookean(dealii::MatrixFree<dim, Number> const &   matrix_free,
                           unsigned int const                        dof_index,
                           unsigned int const                        quad_index,
                           IncompressibleNeoHookeanData<dim> const & data,
                           bool const                                spatial_integration,
                           bool const                                force_material_residual,
                           Number const jacobian_tolerance = get_J_tol<Number>());

  /*
   * The second Piola-Kirchhoff stress is defined as S = S_vol + S_iso (Flory split),
   * where we have strain energy density functions Psi_vol and Psi_iso defined as
   *
   * Psi_vol = bulk_modulus / 4 * ( J^2 - 1 - 2 * ln(J) )
   *
   * and
   *
   * Psi_iso = shear_modulus / 2 * ( I_1_bar - trace(I) )
   *
   * with the classic relations
   *
   * F = I + Grad(displacement) ,
   *
   * J = det(F) ,
   *
   * C = F^T * F ,
   *
   * I_1 = tr(C) ,
   *
   * I_1_bar = J^(-2/3) * I_1
   *
   * such that we end up with
   *
   * S_vol = bulk_modulus / 2 * (J^2 - 1) C^(-1)
   *
   * S_iso = shear_modulus * J^(-2/3) * ( I - 1/3 * I_1 * C^(-1) )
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
    parameters[0] = parameters_are_variable ?
                      bulk_modulus_coefficients.get_coefficient_cell(cell, q) :
                      dealii::make_vectorized_array<Number>(data.bulk_modulus);
    parameters[1] = parameters_are_variable ?
                      shear_modulus_coefficients.get_coefficient_cell(cell, q) :
                      dealii::make_vectorized_array<Number>(data.shear_modulus);
    return parameters;
  }

  bool
  parameters_may_change() const final
  {
    return data.stiffness_scaling_hook != nullptr;
  }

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

  void
  update_stiffness_scaling(dealii::MatrixFree<dim, Number> const & matrix_free,
                           dealii::LinearAlgebra::distributed::Vector<Number> const * const
                             displacement = nullptr) const final;

private:
  /*
   * Store factors involving (potentially variable) shear modulus.
   */
  void
  cell_loop_set_coefficients(dealii::MatrixFree<dim, Number> const & matrix_free,
                             VectorType &,
                             VectorType const & src,
                             Range const &      cell_range) const;

  /*
   * Helper functions to replace frequently appearing terms.
   */
  template<bool force_evaluation>
  DEAL_II_ALWAYS_INLINE scalar
  get_c1(scalar const &           Jm1,
         scalar const &           J_pow,
         symmetric_tensor const & E,
         scalar const &           shear_modulus_stored,
         scalar const &           bulk_modulus_stored,
         unsigned int const       cell,
         unsigned int const       q) const;

  template<bool force_evaluation>
  DEAL_II_ALWAYS_INLINE scalar
  get_c2(scalar const &           Jm1,
         scalar const &           J_pow,
         symmetric_tensor const & E,
         scalar const &           shear_modulus_stored,
         scalar const &           bulk_modulus_stored,
         unsigned int const       cell,
         unsigned int const       q) const;

  template<bool force_evaluation>
  DEAL_II_ALWAYS_INLINE scalar
  get_J_pow(scalar const & Jm1, unsigned int const cell, unsigned int const q) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_S_stable(tensor const &           gradient_displacement,
                   symmetric_tensor const & C_inv,
                   scalar const &           J_pow,
                   scalar const &           Jm1,
                   scalar const &           shear_modulus,
                   scalar const &           bulk_modulus) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_S_unstable(symmetric_tensor const & C_inv,
                     scalar const &           J_pow,
                     scalar const &           c1,
                     scalar const &           shear_modulus) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_tau_stable(tensor const & gradient_displacement,
                     scalar const & Jm1,
                     scalar const & J_pow,
                     scalar const & shear_modulus,
                     scalar const & bulk_modulus) const;

  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_tau_unstable(tensor const & F,
                       scalar const & J_pow,
                       scalar const & c1,
                       scalar const & shear_modulus) const;

  /*
   * Data required to evaluate the tangent, loaded or computed depending on the
   * `cache_level`.
   */
  struct TangentData
  {
    tensor F;
    scalar J_pow;
    scalar c1;
    scalar c2;
  };

  DEAL_II_ALWAYS_INLINE TangentData
  get_tangent_data(tensor const &     gradient_displacement,
                   unsigned int const cell,
                   unsigned int const q) const;

  /*
   * Contraction of the spatial tangent with the symmetric gradient increment,
   * i.e., J * c : (X), with the left Cauchy-Green tensor b = F * F^T.
   */
  DEAL_II_ALWAYS_INLINE symmetric_tensor
  compute_J_times_C_contraction(symmetric_tensor const & symmetric_gradient_increment,
                                symmetric_tensor const & b,
                                scalar const &           J_pow,
                                scalar const &           c1,
                                scalar const &           c2) const;

  unsigned int dof_index;
  unsigned int quad_index;

  IncompressibleNeoHookeanData<dim> const & data;

  mutable scalar shear_modulus_stored;
  mutable scalar bulk_modulus_stored;

  // cache coefficients for spatially varying material parameters
  bool                                 parameters_are_variable;
  mutable VariableCoefficients<scalar> shear_modulus_coefficients;
  mutable VariableCoefficients<scalar> bulk_modulus_coefficients;

  // cache linearization data depending on cache_level and spatial_integration
  bool         spatial_integration;
  bool         force_material_residual;
  Number const jacobian_tolerance;
  mutable bool has_linearization_data = false;

  // required for nonlinear operator
  mutable VariableCoefficients<scalar> one_over_J_coefficients;
  mutable VariableCoefficients<tensor> gradient_displacement_coefficients;

  // scalar cache level
  mutable VariableCoefficients<scalar> Jm1_coefficients;
  mutable VariableCoefficients<scalar> J_pow_coefficients;
  mutable VariableCoefficients<scalar> c1_coefficients;
  mutable VariableCoefficients<scalar> c2_coefficients;

  // tensor cache level
  mutable VariableCoefficients<symmetric_tensor> kirchhoff_stress_coefficients;
  mutable VariableCoefficients<symmetric_tensor> b_coefficients;

  mutable VariableCoefficients<symmetric_tensor> second_piola_kirchhoff_stress_coefficients;
  mutable VariableCoefficients<tensor>           F_inv_coefficients;
  mutable VariableCoefficients<symmetric_tensor> C_inv_coefficients;
};
} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_MATERIAL_LIBRARY_INCOMPRESSIBLE_NEO_HOOKEAN_H_ */
