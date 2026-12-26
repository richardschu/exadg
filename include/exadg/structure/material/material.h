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

#ifndef EXADG_STRUCTURE_MATERIAL_MATERIAL_H_
#define EXADG_STRUCTURE_MATERIAL_MATERIAL_H_

// C/C++
#include <utility>

// deal.II
#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/structure/material/material_data.h>
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>

namespace ExaDG
{
namespace Structure
{
/**
 * Material laws whose linearization is implemented on the device (GPU), see TangentEvaluatorDevice.
 */
enum class MaterialLawDevice : unsigned int
{
  NotImplemented,
  StVenantKirchhoff,
  CompressibleNeoHookean,
  // optionally with fibers
  IncompressibleNeoHookean
};

/**
 * Constant parameters of the fibers, see IncompressibleFibrousTissue.
 */
struct FiberParametersDevice
{
  unsigned int n_families              = 0;
  double       k_2                     = 0.0;
  double       switch_limit            = 0.0;
  double       upper_bound_exponential = 0.0;
};

template<int dim, typename Number>
class Material
{
public:
  typedef dealii::VectorizedArray<Number>                                  scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>>          vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>>          tensor;
  typedef dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>> symmetric_tensor;
  typedef CellIntegrator<dim, dim /* n_components */, Number>              IntegratorCell;

  virtual ~Material()
  {
  }

  /**
   * Material law evaluated on the device. If it is implemented, get_parameters_device() (and
   * get_fiber_data_device()) has to return the parameters in the quadrature points.
   */
  virtual MaterialLawDevice
  get_law_device() const
  {
    return MaterialLawDevice::NotImplemented;
  }

  /**
   * Returns first Lame parameter and shear modulus (St. Venant-Kirchhoff, compressible
   * neo-Hookean), or bulk modulus and shear modulus (incompressible neo-Hookean), and the stiffness
   * of the fibers.
   */
  virtual dealii::Tensor<1, 3, scalar>
  get_parameters_device(unsigned int const cell, unsigned int const q) const
  {
    (void)cell;
    (void)q;
    AssertThrow(false, dealii::ExcMessage("Not implemented on the GPU."));
    return dealii::Tensor<1, 3, scalar>();
  }

  /**
   * Whether the parameters may change after the setup.
   */
  virtual bool
  parameters_may_change() const
  {
    return false;
  }

  virtual FiberParametersDevice
  get_fiber_parameters_device() const
  {
    return FiberParametersDevice();
  }

  /**
   * Mean direction and structure tensor of a fiber family.
   */
  virtual std::pair<vector, symmetric_tensor>
  get_fiber_data_device(unsigned int const family,
                        unsigned int const cell,
                        unsigned int const q) const
  {
    (void)family;
    (void)cell;
    (void)q;
    AssertThrow(false, dealii::ExcMessage("Not implemented on the GPU."));
    return std::pair<vector, symmetric_tensor>();
  }

  /*
   * Total Lagrangian Formulation: evaluate 2nd Piola-Kirchhoff stress tensor given
   * the gradient of the displacement field with respect to the reference configuration
   * (not to be confused with the deformation gradient).
   */
  virtual symmetric_tensor
  second_piola_kirchhoff_stress(tensor const &     gradient_displacement,
                                unsigned int const cell,
                                unsigned int const q) const
  {
    (void)gradient_displacement;
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage("For a total Lagrangian formulation, "
                                   "overwrite this method in derived class."));

    symmetric_tensor dummy;
    return dummy;
  }

  /*
   * Variant of the above function to force evaluation (not loading) a stress tensor.
   */
  virtual symmetric_tensor
  second_piola_kirchhoff_stress_eval(tensor const &     gradient_displacement,
                                     unsigned int const cell,
                                     unsigned int const q) const
  {
    (void)gradient_displacement;
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage("For a total Lagrangian formulation, "
                                   "overwrite this method in derived class."));

    symmetric_tensor dummy;
    return dummy;
  }

  /*
   * Evaluate the Lagrangian strain-energy density Psi(Grad(u)) at a quadrature
   * point. The default form 1/2 S : E is exact for quadratic energy laws in E
   * (such as St. Venant-Kirchhoff); non-quadratic hyperelastic models override
   * this function.
   */
  virtual scalar
  strain_energy_density_eval(tensor const &     gradient_displacement,
                             unsigned int const cell,
                             unsigned int const q) const
  {
    symmetric_tensor const E =
      compute_E_scaled<dim, Number, Number, true>(gradient_displacement, 1.0);
    symmetric_tensor const S =
      this->second_piola_kirchhoff_stress_eval(gradient_displacement, cell, q);
    return static_cast<Number>(0.5) * scalar_product(S, E);
  }

  /*
   * Variant of the above function intended for loading a stored stress tensor.
   */
  virtual symmetric_tensor
  second_piola_kirchhoff_stress(unsigned int const cell, unsigned int const q) const
  {
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage("For a total Lagrangian formulation, "
                                   "overwrite this method in derived class."));

    symmetric_tensor dummy;
    return dummy;
  }

  /*
   * Total Lagrangian Formulation: evaluate the directional derivative with respect
   * to the displacement of the 2nd Piola-Kirchhoff stress tensor given gradient of
   * the displacement increment with respect to the reference configuration
   * `gradient_increment` and the gradient of the current linearization point
   * `gradient_displacement`.
   */
  virtual symmetric_tensor
  second_piola_kirchhoff_stress_displacement_derivative(tensor const &     gradient_increment,
                                                        tensor const &     gradient_displacement,
                                                        unsigned int const cell,
                                                        unsigned int const q) const
  {
    (void)gradient_increment;
    (void)gradient_displacement;
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage("For a total Lagrangian formulation, "
                                   "overwrite this method in derived class."));

    symmetric_tensor dummy;
    return dummy;
  }

  /*
   * Lagrangian formulation with integration in the spatial configuration: provide
   * Kirchhoff stress tau = J * sigma = F * S * F^T given the gradient of the
   * displacement field with respect to the reference configuration
   * (not to be confused with the deformation gradient).
   */
  virtual symmetric_tensor
  kirchhoff_stress(tensor const &     gradient_displacement,
                   unsigned int const cell,
                   unsigned int const q) const
  {
    (void)gradient_displacement;
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage("For a Lagrangian formulation in spatial domain, "
                                   "overwrite this method in derived class."));

    symmetric_tensor dummy;
    return dummy;
  }

  /*
   * Variant of the above function to force evaluation (not loading) a stress tensor.
   */
  virtual symmetric_tensor
  kirchhoff_stress_eval(tensor const &     gradient_displacement,
                        unsigned int const cell,
                        unsigned int const q) const
  {
    (void)gradient_displacement;
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage("For a Lagrangian formulation in spatial domain, "
                                   "overwrite this method in derived class."));

    symmetric_tensor dummy;
    return dummy;
  }

  /*
   * Variant of the above function intended for loading a stored stress tensor.
   */
  virtual symmetric_tensor
  kirchhoff_stress(unsigned int const cell, unsigned int const q) const
  {
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage("For a Lagrangian formulation in spatial domain, "
                                   "overwrite this method in derived class."));

    symmetric_tensor dummy;
    return dummy;
  }

  /*
   * Lagrangian formulation with integration in the spatial configuration: provide
   * operation J*c:(X), where c is the spatial tangent tensor and X is a symmetric
   * second order tensor.
   */
  virtual symmetric_tensor
  contract_with_J_times_C(symmetric_tensor const & symmetric_gradient_increment,
                          tensor const &           gradient_displacement,
                          unsigned int const       cell,
                          unsigned int const       q) const
  {
    (void)symmetric_gradient_increment;
    (void)gradient_displacement;
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage("For a Lagrangian formulation in spatial domain, "
                                   "overwrite this method in derived class."));

    symmetric_tensor dummy;
    return dummy;
  }

  virtual symmetric_tensor
  contract_with_J_times_C(symmetric_tensor const & symmetric_gradient_increment,
                          unsigned int const       cell,
                          unsigned int const       q) const
  {
    (void)symmetric_gradient_increment;
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage("For a Lagrangian formulation in spatial domain, "
                                   "overwrite this method in derived class."));

    symmetric_tensor dummy;
    return dummy;
  }

  /*
   * Update the linearization data stored for in each integration point via VariableCoefficients
   * given the current linearization vector.
   */
  virtual void
  do_set_cell_linearization_data(
    std::shared_ptr<CellIntegrator<dim, dim /* n_components */, Number>> const integrator_lin,
    unsigned int const                                                         cell) const
  {
    (void)integrator_lin;
    (void)cell;
  }

  virtual scalar
  one_over_J(unsigned int const cell, unsigned int const q) const
  {
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage(
                  "Overwrite this method in derived class to access stored one_over_J."));

    scalar dummy;
    return dummy;
  }

  virtual tensor
  gradient_displacement(unsigned int const cell, unsigned int const q) const
  {
    (void)cell;
    (void)q;
    AssertThrow(false,
                dealii::ExcMessage(
                  "Overwrite this method in derived class to access stored deformation gradient."));

    tensor dummy;
    return dummy;
  }

  /*
   * Return the stored material orientations `E_1` and `E_2`.
   */
  virtual std::vector<vector>
  get_material_orientation_E1_E2(unsigned int const cell, unsigned int const q) const
  {
    (void)cell;
    (void)q;
    AssertThrow(
      false,
      dealii::ExcMessage(
        "Overwrite this method in derived class to access stored material orientation data."));

    std::vector<vector> dummy;
    return dummy;
  }

  /*
   * Return the stored mean fiber orientation `M_1` per fiber family.
   */
  virtual std::vector<vector>
  get_mean_fiber_directions_M1(unsigned int const cell, unsigned int const q) const
  {
    (void)cell;
    (void)q;
    AssertThrow(
      false,
      dealii::ExcMessage(
        "Overwrite this method in derived class to access stored mean fiber orientation data."));

    std::vector<vector> dummy;
    return dummy;
  }

  /*
   * Get the scaling parameter for the Robin boundary condition's displacement component. Overwrite
   * this function in the derived class to, e.g., provide stored values of a parameter field or
   * evaluate a more elaborate analytical function.
   */
  virtual scalar
  get_robin_k_scaling(unsigned int const face, unsigned int const q) const
  {
    (void)face;
    (void)q;

    return dealii::make_vectorized_array<Number>(1.0);
  }

  /*
   * Re-evaluate optional quadrature-point stiffness scaling hook (e.g.,
   * combined element-metric and deformation-Jacobian mesh stiffening).
   */
  virtual void
  update_stiffness_scaling(
    dealii::MatrixFree<dim, Number> const &                          matrix_free,
    dealii::LinearAlgebra::distributed::Vector<Number> const * const displacement = nullptr) const
  {
    (void)matrix_free;
    (void)displacement;
  }

  /*
   * Pull back the fiber directions given in the current configuration to the
   * reference configuration of `matrix_free`, where `displacement` maps the
   * reference configuration to the current one. No-op for materials without
   * fibers.
   */
  virtual void
  update_fiber_directions(
    dealii::MatrixFree<dim, Number> const &                    matrix_free,
    dealii::LinearAlgebra::distributed::Vector<Number> const & displacement) const
  {
    (void)matrix_free;
    (void)displacement;
  }

  /*
   * Optional diagnostic tracking of constitutive tension-compression active-set
   * transitions across quadrature points (implemented by dispersed HGO fibrous
   * tissue models).
   */
  virtual bool
  tracks_fiber_switch_state() const
  {
    return false;
  }

  virtual unsigned long long
  update_cell_fiber_switch_state(IntegratorCell const & integrator, unsigned int const cell) const
  {
    (void)integrator;
    (void)cell;
    return 0;
  }

  virtual unsigned long long
  count_cell_fiber_switch_differences(IntegratorCell const & integrator,
                                      unsigned int const     cell) const
  {
    (void)integrator;
    (void)cell;
    return 0;
  }

  virtual void
  reset_fiber_switch_state() const
  {
  }
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_MATERIAL_MATERIAL_H_ */
