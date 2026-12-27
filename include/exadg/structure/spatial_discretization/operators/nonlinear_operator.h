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

#ifndef EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_NONLINEAR_OPERATOR_H_
#define EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_NONLINEAR_OPERATOR_H_

// C/C++
#include <cstdint>

// ExaDG
#include <exadg/grid/mapping_dof_vector.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/structure/postprocessor/output_generator.h>
#include <exadg/structure/spatial_discretization/operators/elasticity_operator_base.h>
#ifdef DEAL_II_WITH_TRILINOS
#  include <deal.II/lac/trilinos_sparse_matrix.h>
#endif
#ifdef DEAL_II_WITH_PETSC
#  include <deal.II/lac/petsc_sparse_matrix.h>
#endif

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
class NonLinearOperator : public ElasticityOperatorBase<dim, Number>
{
private:
  typedef ElasticityOperatorBase<dim, Number> Base;

  typedef typename Base::VectorType     VectorType;
  typedef typename Base::IntegratorCell IntegratorCell;
  typedef typename Base::IntegratorFace IntegratorFace;

  typedef NonLinearOperator<dim, Number> This;

  typedef std::pair<unsigned int, unsigned int> Range;

  typedef dealii::VectorizedArray<Number>                                  scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>>          vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>>          tensor;
  typedef dealii::SymmetricTensor<2, dim, dealii::VectorizedArray<Number>> symmetric_tensor;

private:
  /**
   * Initialize function.
   */
  void
  initialize_derived() override;

public:
  /**
   * Evaluates the non-linear operator.
   *
   * This function ensures that constrained degrees of freedom are set to zero
   * in the dst vector. Note, however, that this function does not ensure
   * that Dirichlet degrees of freedom are set to the prescribed inhomogeneous
   * boundary data in the src vector. This needs to be done separately prior to
   * calling this function.
   */
  void
  evaluate_nonlinear(VectorType & dst, VectorType const & src) const;

  /**
   * Evaluates the internal volume stress residual (Grad(v_h), P_h)_Omega
   * without zeroing Dirichlet / DirichletCached boundary DoFs (using
   * dof_index_inhomogeneous).
   */
  void
  evaluate_unconstrained_internal_residual(VectorType & dst, VectorType const & src) const;

  /**
   * Evaluates the spring terms of the Robin boundaries, (v_h, k d_h)_Gamma or
   * (v_h, N k (N * d_h))_Gamma, in the configuration the residual is
   * integrated in.
   */
  void
  evaluate_robin_spring(VectorType & dst, VectorType const & src) const;

  /**
   * Returns true if deformation state is valid.
   */
  bool
  valid_deformation(VectorType const & displacement) const;

  /**
   * Returns the global minimum deformation Jacobian det(I + Grad(d)) across all
   * active quadrature points.
   */
  Number
  min_deformation_jacobian(VectorType const & displacement) const;

  /**
   * Linearized operator: Sets the linearization vector.
   */
  void
  set_solution_linearization(VectorType const & vector,
                             bool const         update_cell_data,
                             bool const         update_mapping,
                             bool const         update_matrix_if_necessary) const;

  /**
   * Set the mapping pointer for the undeformed mapping.
   */
  void
  set_mapping_undeformed(std::shared_ptr<dealii::Mapping<dim> const> mapping) const;

  /**
   * Set the current reference configuration to be the initial reference configuration shifted by
   * the vector in the argument. In the multigrid case, the `DoFHandler` and suitable multigrid
   * level index have to be provided.
   */
  void
  shift_reference_configuration(VectorType const &              vector,
                                dealii::DoFHandler<dim> const * dof_handler = nullptr,
                                unsigned int const level = dealii::numbers::invalid_unsigned_int);

  /**
   * Returns the mapping of the current reference configuration set by
   * shift_reference_configuration().
   */
  dealii::Mapping<dim> const &
  get_mapping_reference_configuration() const;

  /**
   * Re-initializes the `MatrixFree` object of the current reference
   * configuration from `matrix_free_data`, whose constraints might have been
   * rebuilt for the current reference configuration. Call
   * shift_reference_configuration() first.
   */
  void
  reinit_matrix_free_reference_configuration(
    MatrixFreeData<dim, Number> const & matrix_free_data) const;

  /**
   * Export the current configuration the operator is defined in. For the spatial integration
   * approach, this is the spatial configuration (material configuration plus displacement map), for
   * the inverse analysis, this is the current reference configuration considered (initial material
   * configuration minus prestress displacement map). The vector, if non-empty, is exported as well.
   */
  void
  export_configuration(OutputData const & output_data, VectorType const & vector) const;

  /**
   * Linearized operator: Returns the linearization vector.
   */
  VectorType const &
  get_solution_linearization() const;

  /**
   * Returns the shift vector used for shifting the reference configuration for inverse analysis
   * problems.
   */
  VectorType const &
  get_shift_vector() const;

  /**
   * Set the shift vector used for shifting the initial reference configuration.
   */
  void
  set_shift_vector(VectorType const & vector);

  /**
   * Set cell data given a linearization vector.
   */
  void
  set_cell_linearization_data(VectorType const & linearization_vector) const;

  void
  update_material_stiffness_scaling(VectorType const * const displacement = nullptr) const override;

  /*
   * In the inverse analysis, the fiber directions are pulled back to the
   * current reference configuration of `matrix_free_spatial`.
   */
  void
  update_material_fiber_directions(VectorType const & displacement) const override;

  /*
   * Update the stored tension-compression fiber switch mask at `displacement`
   * and return the global number of quadrature points across all MPI ranks
   * whose active fiber-family state changed since the previous call (0 on the
   * first call or for materials without fibers).
   */
  unsigned long long
  update_fiber_switch_state(VectorType const & displacement) const;

  /*
   * Count the global number of quadrature points whose active fiber-family
   * state at `displacement` differs from the stored state of the last
   * linearization without modifying the stored state.
   */
  unsigned long long
  count_fiber_switch_differences(VectorType const & displacement) const;

  void
  reset_fiber_switch_state() const;

  void
  release_integrators();

  void
  compute_unconstrained_tangent_diagonal(VectorType & diagonal) const override;

  /**
   * Computes the unconstrained tangent diagonal linearized around `displacement`
   * while restoring the operator's active linearization state afterwards.
   */
  void
  compute_unconstrained_tangent_diagonal_at(VectorType &       diagonal,
                                            VectorType const & displacement) const;

  void
  cell_loop_set_linearization_data(dealii::MatrixFree<dim, Number> const & matrix_free,
                                   VectorType &                            dst,
                                   VectorType const &                      src,
                                   Range const &                           range) const;

  /**
   * Overwrite members in OperatorBase to optionally use spatial integration
   * via matrix_free_spatial.
   */
  dealii::MatrixFree<dim, Number> const &
  get_matrix_free_homogeneous() const override;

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
  rhs(VectorType & dst) const override;

  void
  rhs_add(VectorType & dst) const override;

  void
  evaluate(VectorType & dst, VectorType const & src) const override;

  void
  evaluate_add(VectorType & dst, VectorType const & src) const override;

  void
  add_diagonal(VectorType & diagonal) const override;

  /*
   * Initialize sparse matrix.
   */
#ifdef DEAL_II_WITH_TRILINOS
  void
  calculate_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix) const override;
#endif

#ifdef DEAL_II_WITH_PETSC
  void
  calculate_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const override;
#endif

private:
  /*
   * Assemble the matrix of the linearized operator evaluated via
   * `matrix_free_spatial` (Trilinos or PETSc matrices).
   */
  template<typename SparseMatrix>
  void
  internal_calculate_system_matrix_spatial(SparseMatrix & system_matrix) const;

  /*
   * Non-linear operator.
   */
  void
  reinit_cell_nonlinear(IntegratorCell & integrator, unsigned int const cell) const;

  /*
   * The Newton solver does not update degrees of freedom constrained by hanging nodes or
   * periodicity. Integrators resolve them when reading, but a mapping reads all values, so they
   * have to be resolved before the mapping of the deformed configuration is updated.
   */
  void
  resolve_hanging_node_and_periodicity_constraints(VectorType & displacement) const;

  void
  cell_loop_nonlinear(dealii::MatrixFree<dim, Number> const & matrix_free,
                      VectorType &                            dst,
                      VectorType const &                      src,
                      Range const &                           range) const;

  void
  cell_loop_nonlinear_unconstrained(dealii::MatrixFree<dim, Number> const & matrix_free,
                                    VectorType &                            dst,
                                    VectorType const &                      src,
                                    Range const &                           range) const;

  /*
   * Redefined member functions of OperatorBase for MatrixFree interface.
   */
  void
  face_loop_empty(dealii::MatrixFree<dim, Number> const & matrix_free,
                  VectorType &                            dst,
                  VectorType const &                      src,
                  Range const &                           range) const;

  void
  boundary_face_loop_hom_operator(dealii::MatrixFree<dim, Number> const & matrix_free,
                                  VectorType &                            dst,
                                  VectorType const &                      src,
                                  Range const &                           range) const;

  void
  boundary_face_loop_nonlinear(dealii::MatrixFree<dim, Number> const & matrix_free,
                               VectorType &                            dst,
                               VectorType const &                      src,
                               Range const &                           range) const;

  void
  boundary_face_loop_robin_spring(dealii::MatrixFree<dim, Number> const & matrix_free,
                                  VectorType &                            dst,
                                  VectorType const &                      src,
                                  Range const &                           range) const;

  /*
   * Spring term of the Robin boundary condition with the displacement
   * evaluated in `integrator` and the spring stiffness scaled by `k_scaling`.
   */
  vector
  calculate_robin_spring_traction(IntegratorFace const &  integrator,
                                  unsigned int const      q,
                                  RobinParameters const & robin_parameters,
                                  scalar const &          k_scaling) const;

  /*
   * A cell loop that checks whether the Jacobian determinant is positive for all q-points.
   * Prior to calling this function, inhomogeneous Dirichlet degrees of freedom need to be
   * set correctly.
   */
  void
  cell_loop_valid_deformation(dealii::MatrixFree<dim, Number> const & matrix_free,
                              Number &                                dst,
                              VectorType const &                      src,
                              Range const &                           range) const;

  void
  cell_loop_min_deformation_jacobian(dealii::MatrixFree<dim, Number> const & matrix_free,
                                     Number &                                dst,
                                     VectorType const &                      src,
                                     Range const &                           range) const;

  /*
   * Calculates the integral
   *
   *  (v_h, factor * density * d_h)_Omega + (Grad(v_h), P_h)_Omega ,
   *
   * with 1st Piola-Kirchhoff stress tensor P_h
   *
   *  P_h = F_h * S_h ,
   *
   * 2nd Piola-Kirchhoff stress tensor S_h
   *
   *  S_h = function(E_h) ,
   *
   * Green-Lagrange strain tensor E_h
   *
   *  E_h = 1/2 (F_h^T * F_h - 1) ,
   *
   * material deformation gradient F_h
   *
   *  F_h = 1 + Grad(d_h) ,
   *
   * where
   *
   *  d_h denotes the displacement vector.
   */
  void
  do_cell_integral_nonlinear(IntegratorCell &             integrator,
                             IntegratorCell const * const integrator_material = nullptr) const;

  /*
   * Implementation of do_cell_integral_nonlinear() for the treatment of
   * inadmissible deformation states in the integration points, see
   * InvalidJacobianTreatment, and integration in the spatial or the material
   * configuration.
   */
  template<InvalidJacobianTreatment invalid_jacobian_treatment,
           bool                     stable_formulation,
           bool                     spatial_integration_residual>
  void
  do_cell_integral_nonlinear_templated(
    IntegratorCell &             integrator,
    IntegratorCell const * const integrator_material = nullptr) const;

  /*
   * Computes boundary integrals
   *
   * inhomogeneous operator:
   *  - (v_h, t_0)_{Gamma_N} - (v_h, - p * N)_{Gamma_R} ,
   *
   *
   * with traction
   *
   *  t_0 = da/dA t ,
   *
   * and exterior pressure p. If the traction is specified as force per surface area of the
   * underformed body, the specified traction t is interpreted as t_0 = t, and no pull-back is
   * necessary.
   *
   * homogeneous operator on Robin boundary:
   *  + (v_h, k * d_h + c * factor_velocity * d_h)_{Gamma_R} ,
   *
   * with spring stiffness k, dashpot coefficient c and time integration coefficient
   * factor_velocity, which together with the remainding terms added via a const_vector on the rhs
   * constitutes the complete .
   *
   * With a pull-back of the traction in the material configuration, all loads
   * act on the deformed surface (follower loads), see pull_back_load(), and the
   * homogeneous operator additionally contains their directional derivatives,
   * see pull_back_load_derivative(), with F evaluated at the point of
   * linearization d_lin.
   */
  void
  do_boundary_integral_continuous(IntegratorFace &                   integrator_m,
                                  OperatorType const &               operator_type,
                                  unsigned int const                 face,
                                  dealii::types::boundary_id const & boundary_id) const final;

  /*
   * Pull-back of a load given in the spatial configuration to the material
   * configuration with n_star = J F^{-T} N, |n_star| = da/dA:
   *
   * traction t (Neumann boundaries):  t_0 = |n_star| t ,
   * exterior pressure p:              t_0 = -p n_star ,
   *
   * where `load` is the evaluated traction t, or p N for the exterior pressure.
   */
  vector
  pull_back_load(vector const & load,
                 tensor const & F,
                 vector const & N,
                 bool const     is_pressure) const;

  /*
   * Directional derivative D t_0[delta d] of the load t_0 of pull_back_load()
   * for a given traction t or exterior pressure p:
   *
   * traction t:         D t_0 = (n_star * D n_star) / |n_star| t ,
   * exterior pressure:  D t_0 = -p D n_star ,
   *
   * with D n_star = J (tr(F^{-1} Grad(delta d)) F^{-T}
   *                    - F^{-T} Grad(delta d)^T F^{-T}) N .
   */
  vector
  pull_back_load_derivative(vector const & load,
                            tensor const & F,
                            vector const & N,
                            tensor const & grad_delta_d,
                            bool const     is_pressure) const;

  /*
   * Linearized operator.
   */
  void
  reinit_cell_derived(IntegratorCell & integrator, unsigned int const cell) const final;

  /*
   * Calculates the integral
   *
   *  (v_h, factor * density * delta d_h)_Omega + (Grad(v_h), delta P_h)_Omega
   *
   * with the directional derivative of the 1st Piola-Kirchhoff stress tensor P_h
   *
   *  delta P_h = d(P)/d(d)|_{d_lin} * delta d_h ,
   *
   * with the point of linearization
   *
   *  d_lin ,
   *
   * and displacement increment
   *
   *  delta d_h .
   *
   * Computing the linearization yields
   *
   *  delta P_h = + Grad(delta_d) * S(d_lin)
   *              + F(d_lin) * (C_lin : (F^T(d_lin) * Grad(delta d))) .
   *
   *  The dependency of the boundary loads on the displacements d through the
   *  pull-back is linearized in do_boundary_integral_continuous().
   */
  void
  do_cell_integral(IntegratorCell & integrator) const override;

  /*
   * Implementation of do_cell_integral() for the treatment of inadmissible
   * deformation states in the integration points, see InvalidJacobianTreatment,
   * the data stored in the integration points, see CacheLevel, and integration
   * in the spatial or the material configuration.
   */
  template<InvalidJacobianTreatment invalid_jacobian_treatment,
           bool                     stable_formulation,
           CacheLevel               cache_level,
           bool                     spatial_integration>
  void
  do_cell_integral_templated(IntegratorCell & integrator) const;

  /**
   * Overwrite members in OperatorBase to optionally use spatial integration via
   * `matrix_free_spatial`. This is also used for inverse analysis, since we have to update the
   * mapping *and* potentially check results solving the forward problem.
   */
  void
  cell_loop(dealii::MatrixFree<dim, Number> const & matrix_free,
            VectorType &                            dst,
            VectorType const &                      src,
            Range const &                           range) const override;

  void
  assert_consistent_linearization_state() const;

  // Declared before `integrator_lin` and `integrator_lin_face`, which may refer
  // to it and release their scratch data to it on destruction.
  mutable dealii::MatrixFree<dim, Number> matrix_free_spatial;
  mutable dealii::MatrixFree<dim, Number> matrix_free_spatial_eval;

  mutable std::shared_ptr<CellIntegratorMixed<dim, dim, Number>> integrator_lin;
  mutable VectorType                                             displacement_lin;
  mutable VectorType                                             displacement_eval;

  // Monotonic counters ensuring `displacement_lin`, cached integration-point
  // linearization data, and variable material stiffness scaling always refer to
  // the same operator state when evaluating the linearized tangent.
  mutable std::uint64_t displacement_lin_state_id = 0;
  mutable std::uint64_t cache_state_id            = 0;
  mutable std::uint64_t stiffness_state_id        = 0;
  mutable std::uint64_t cache_stiffness_state_id  = 0;

  // Evaluates the point of linearization on boundary faces for the
  // linearization of the follower loads.
  mutable std::shared_ptr<FaceIntegratorMixed<dim, dim, Number>> integrator_lin_face;

  // The follower loads are used with pull_back_traction. This flag states
  // whether the linearized operator contains their directional derivative for
  // the current configuration, see do_boundary_integral_continuous().
  bool follower_load_tangent_implemented = false;

  VectorType shift_vector;

  mutable std::shared_ptr<MappingDoFVector<dim, Number>> mapping_spatial;
  mutable std::shared_ptr<MappingDoFVector<dim, Number>> mapping_spatial_eval;
  mutable std::shared_ptr<dealii::Mapping<dim> const>    mapping_undeformed;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATORS_NONLINEAR_OPERATOR_H_ */
