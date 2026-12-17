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

#ifndef EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_ELASTICITY_OPERATOR_BASE_H_
#define EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_ELASTICITY_OPERATOR_BASE_H_

// ExaDG
#include <exadg/operators/operator_base.h>
#include <exadg/structure/material/material_handler.h>
#include <exadg/structure/user_interface/boundary_descriptor.h>
#include <exadg/structure/user_interface/material_descriptor.h>

namespace ExaDG
{
namespace Structure
{
template<int dim>
struct OperatorData : public OperatorBaseData
{
  OperatorData()
    : OperatorBaseData(),
      problem_type(ProblemType::Undefined),
      large_deformation(false),
      pull_back_traction(false),
      spatial_integration(false),
      force_material_residual(false),
      stable_formulation(false),
      invalid_jacobian_treatment(InvalidJacobianTreatment::None),
      jacobian_tolerance(1.0e-3),
      warn_on_invalid_jacobian(true),
      cache_level(CacheLevel::None),
      mapping_degree(1),
      unsteady(false),
      density(1.0),
      quad_index_support_points(0),
      neumann_cached_data_available(true)
  {
  }

  std::shared_ptr<BoundaryDescriptor<dim> const> bc;
  std::shared_ptr<MaterialDescriptor const>      material_descriptor;

  ProblemType problem_type;

  // Boolean parameter differentiating between linear elasticity and finite strain theory
  bool large_deformation;

  // These two parameters are only relevant for nonlinear operator
  // with large deformations. When set to true, the traction t
  // is pulled back to the reference configuration, t_0 = da/dA t.
  // Spatial integration of the cell integral using an updated mapping
  // is enabled via spatial_integration, where the residual evaluation
  // may be forced to be evalutated in the material configuration.
  bool pull_back_traction;
  bool spatial_integration;
  bool force_material_residual;

  // Adopt numerically stable variants of the material models.
  bool stable_formulation;

  // For nonlinear material models, treatment of inadmissible deformation
  // states with J <= jacobian_tolerance, see InvalidJacobianTreatment.
  InvalidJacobianTreatment invalid_jacobian_treatment;
  double                   jacobian_tolerance;
  bool                     warn_on_invalid_jacobian;

  // This variable determines how much data is being precomputed
  // and stored in the integration points.
  CacheLevel cache_level;

  unsigned int mapping_degree;

  // activates mass operator in operator evaluation for unsteady problems
  bool unsteady;

  // density
  double density;

  // for DirichletCached boundary conditions, another quadrature rule
  // is needed to set the constrained DoFs.
  unsigned int quad_index_support_points;

  // The data of NeumannCached boundary conditions is only stored for the
  // operator on the fine level, but not for the multigrid level operators.
  bool neumann_cached_data_available;
};

template<int dim, typename Number>
class ElasticityOperatorBase : public OperatorBase<dim, Number, dim>
{
public:
  typedef Number value_type;

protected:
  typedef OperatorBase<dim, Number, dim> Base;
  typedef typename Base::IntegratorCell  IntegratorCell;
  typedef typename Base::VectorType      VectorType;
  typedef typename Base::IntegratorFace  IntegratorFace;

public:
  ElasticityOperatorBase();

  virtual ~ElasticityOperatorBase()
  {
  }

  IntegratorFlags
  get_integrator_flags(bool const unsteady) const;

  static MappingFlags
  get_mapping_flags();

  void
  initialize(dealii::MatrixFree<dim, Number> const &   matrix_free,
             dealii::AffineConstraints<Number> const & affine_constraints,
             OperatorData<dim> const &                 data,
             bool const                                assemble_matrix);

  OperatorData<dim> const &
  get_data() const;

  Material<dim, Number> const &
  get_material_in_cell(dealii::MatrixFree<dim, Number> const & matrix_free_in,
                       unsigned int const                      cell) const;

  /*
   * Provide near null space basis vectors, i.e., rigid body modes used in AMG setup.
   */
  void
  get_constant_modes(std::vector<std::vector<bool>> &   constant_modes,
                     std::vector<std::vector<double>> & constant_modes_values) const override;

  void
  set_scaling_factor_mass_operator(double const scaling_factor) const;

  double
  get_scaling_factor_mass_operator() const;

  void
  set_scaling_factor_mass_boundary_operator(double const scaling_factor) const;

  double
  get_scaling_factor_mass_boundary_operator() const;

  void
  set_inhomogeneous_constrained_values(VectorType & dst) const final;

  /*
   * Fill a DoF vector with the grid coordinates using the mapping stored in `this->matrix_free`,
   * which always refers to the Lagrangian reference frame.
   */
  void
  get_reference_coordinates(VectorType & grid_coordinates) const;

  virtual void
  update_material_stiffness_scaling(VectorType const * const displacement = nullptr) const;

  /*
   * Pull back the fiber directions of the material to the reference
   * configuration, see `Material::update_fiber_directions()`.
   */
  virtual void
  update_material_fiber_directions(VectorType const & displacement) const;

  /*
   * Evaluate the internal volume stress residual and tangent diagonal without
   * zeroing Dirichlet / DirichletCached boundary DoFs (retaining periodicity,
   * hanging-node, and DirichletNormal constraints via dof_index_inhomogeneous).
   */
  void
  evaluate_unconstrained_linear_residual(VectorType & dst, VectorType const & src) const;

  virtual void
  compute_unconstrained_tangent_diagonal(VectorType & diagonal) const;

protected:
  void
  cell_loop_linear_unconstrained(dealii::MatrixFree<dim, Number> const &       matrix_free,
                                 VectorType &                                  dst,
                                 VectorType const &                            src,
                                 std::pair<unsigned int, unsigned int> const & range) const;

  void
  reinit_cell_derived(IntegratorCell & integrator, unsigned int const cell) const override;

  virtual void
  initialize_derived(){};

  OperatorData<dim> operator_data;

  mutable MaterialHandler<dim, Number> material_handler;

  mutable double scaling_factor_mass;
  mutable double scaling_factor_mass_boundary;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_ELASTICITY_OPERATOR_BASE_H_ */
