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

#ifndef EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATOR_CONSISTENT_SPLITTING_H_
#define EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATOR_CONSISTENT_SPLITTING_H_

// C/C++
#include <array>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/grid/grid.h>
#include <exadg/matrix_free/integrators.h>
#include <exadg/matrix_free/matrix_free_data.h>
#include <exadg/operators/inverse_mass_operator.h>
#include <exadg/operators/operator_base.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/newton_solver.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/solvers/iterative_solvers_dealii_wrapper.h>
#include <exadg/structure/preconditioners/multigrid_preconditioner_consistent_splitting.h>
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/structure/spatial_discretization/operators/consistent_splitting_operators.h>
#include <exadg/structure/user_interface/boundary_descriptor.h>
#include <exadg/structure/user_interface/field_functions.h>
#include <exadg/structure/user_interface/material_descriptor.h>
#include <exadg/structure/user_interface/parameters.h>

namespace ExaDG
{
namespace Structure
{
/*
 * Spatial discretization and matrix-free sub-step solvers for the two-step
 * consistent splitting formulation of incompressible finite-strain elasticity.
 */
template<int dim, typename Number>
class OperatorConsistentSplitting : public dealii::EnableObserverPointer
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> tensor;

  typedef std::pair<unsigned int, unsigned int> Range;

  OperatorConsistentSplitting(
    std::shared_ptr<Grid<dim> const>                grid_in,
    std::shared_ptr<dealii::Mapping<dim> const>     mapping_in,
    std::shared_ptr<BoundaryDescriptor<dim> const>  boundary_descriptor_in,
    std::shared_ptr<FieldFunctions<dim> const>      field_functions_in,
    std::shared_ptr<MaterialDescriptor const>       material_descriptor_in,
    Parameters const &                              param_in,
    MPI_Comm const &                                mpi_comm_in,
    std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings_in = nullptr);

  void
  setup();

  void
  initialize_dof_vector_displacement(VectorType & vec) const;

  void
  initialize_dof_vector_pressure(VectorType & vec) const;

  void
  prescribe_initial_conditions(VectorType & displacement,
                               VectorType & velocity,
                               VectorType & pressure,
                               double const time) const;

  bool
  has_initial_pressure_function() const;

  bool
  is_pressure_singular() const;

  dealii::DoFHandler<dim> const &
  get_dof_handler_displacement() const;

  dealii::DoFHandler<dim> const &
  get_dof_handler_pressure() const;

  dealii::types::global_dof_index
  get_number_of_dofs() const;

  /*
   * Step 1: Solve the augmented momentum balance for end-of-step displacement
   * u^{n+1} given extrapolated displacement u^*, extrapolated pressure p^*,
   * and BDF velocity/acceleration history sums.
   */
  std::tuple<unsigned int, unsigned int>
  solve_momentum_step(VectorType &       u_np,
                      VectorType const & u_star,
                      VectorType const & p_star,
                      VectorType const & u_hist_vel,
                      VectorType const & v_hist_acc,
                      double const       gamma0,
                      double const       dt,
                      double const       time,
                      bool const         update_preconditioner);

  /*
   * Step 2: Solve the consistent physical-pressure Poisson equation on the
   * updated configuration u^{n+1} with C^0-recovered elastic stress divergence,
   * polynomial cofactor rate H_dot : Grad V^{n+1}, consistent displacement
   * Neumann data, isochorically projected traction Dirichlet data, and
   * current-step Leray (c1) + Baumgarte (c0) volume-defect stabilization;
   * c1 = c0 = 0 disables the stabilization.
   */
  unsigned int
  solve_pressure_step(VectorType &       p_np,
                      VectorType const & u_np,
                      VectorType const & v_np,
                      VectorType const & bdf_boundary_acc,
                      double const       dt,
                      double const       time,
                      double const       leray_factor,
                      double const       volume_penalty_factor,
                      bool const         update_preconditioner);

  /*
   * Pressure-increment correction (splitting_pressure_increment_correction):
   * u_np += theta du with (mass + Robin support tangent) du =
   * ((p_np - p_used) H(u_np), Grad w). The caller recomputes the velocity.
   */
  void
  apply_pressure_increment_correction(VectorType &       u_np,
                                      VectorType const & p_np,
                                      VectorType const & p_used,
                                      double const       gamma0,
                                      double const       dt,
                                      double const       time);

  /*
   * Diagnostic error and constraint-violation norms integrated over Omega_0.
   */
  void
  compute_volume_error_norms(VectorType const & u,
                             double &           l2_error_Jm1,
                             double &           linfty_error_Jm1) const;

  double
  compute_velocity_divergence_l2_norm(VectorType const & u, VectorType const & v) const;

  /*
   * Change of the normal pressure load on the Robin boundaries,
   * ||dp H N||_{L2(Gamma_R)} with H = cof F(u), together with the reference
   * area |Gamma_R| (both zero without Robin boundaries). With dp = p^{(1)} - p^*
   * this measures how much the pressure load would change if the momentum
   * step were solved again.
   */
  std::pair<double, double>
  compute_robin_pressure_load_change(VectorType const & u, VectorType const & dp) const;

  /*
   * Lumped-L2 projection of J - 1 onto the (homogeneously constrained) pressure
   * space, sqrt(sum_i b_i^2 / m_i) with b_i = (J - 1, q_i), m_i = (1, q_i): the
   * part of the volume defect that the Baumgarte load c0/dt^2 (J - 1, q_h) of
   * the PPE actually sees.
   */
  double
  compute_projected_volume_defect(VectorType const & u) const;

  double
  compute_displacement_l2_error(VectorType const &      u,
                                dealii::Function<dim> & exact_u,
                                double const            time) const;

  double
  compute_velocity_l2_error(VectorType const &      v,
                            dealii::Function<dim> & exact_v,
                            double const            time) const;

  void
  compute_pressure_errors(VectorType const &      p,
                          dealii::Function<dim> & exact_p,
                          double const            time,
                          bool const              shift_mean_if_singular,
                          double &                l2_error,
                          double &                linfty_error,
                          double &                boundary_linfty_error) const;

  Parameters const &
  get_parameters() const
  {
    return param;
  }

private:
  class MomentumResidualWrapper
  {
  public:
    MomentumResidualWrapper(OperatorConsistentSplitting<dim, Number> const & op_in) : op(op_in)
    {
    }

    void
    evaluate_residual(VectorType & dst, VectorType const & src) const
    {
      op.evaluate_momentum_residual(dst, src);
    }

  private:
    OperatorConsistentSplitting<dim, Number> const & op;
  };

  class MomentumLinearizedWrapper
  {
  public:
    MomentumLinearizedWrapper(OperatorConsistentSplitting<dim, Number> & op_in) : op(op_in)
    {
    }

    void
    set_solution_linearization(VectorType const & src)
    {
      op.set_momentum_linearization(src);
    }

  private:
    OperatorConsistentSplitting<dim, Number> & op;
  };

  void
  initialize_dofs_and_constraints();

  void
  initialize_material_coefficients();

  void
  set_displacement_inhomogeneous_bc(VectorType & u, double const time) const;

  void
  set_momentum_linearization(VectorType const & u_lin);

  void
  evaluate_momentum_residual(VectorType & dst, VectorType const & u_trial) const;

  void
  compute_traction_boundary_pressure(VectorType const & u_np,
                                     VectorType const & v_np,
                                     double const       time);

  /*
   * Traction per reference area on a Neumann or Robin boundary for the
   * displacement u, velocity v and (if available) deformation gradient F at
   * a face quadrature point: given traction (scaled by da/dA if pulled back),
   * follower exterior pressure -p H N (-p N without pull-back), and Robin
   * spring and (optionally) dashpot -k u - c v.
   */
  vector
  compute_reference_traction(FaceIntegrator<dim, dim, Number> const & integrator,
                             unsigned int const                       q,
                             BoundaryType const                       boundary_type,
                             dealii::types::boundary_id const         boundary_id,
                             tensor const &                           F,
                             vector const &                           u,
                             vector const &                           v,
                             double const                             time,
                             bool const                               include_dashpot) const;

  void
  setup_preconditioners();

  /*
   * Nodal interpolation of the pressure p into the first component of a
   * vector in the displacement space, and of the displacement components
   * into the pressure space, used for the multigrid level coefficients.
   */
  void
  interpolate_pressure_into_displacement_space(VectorType & dst, VectorType const & p) const;

  void
  interpolate_displacement_into_pressure_space(std::array<VectorType, dim> & dst,
                                               VectorType const &            u) const;

  void
  recover_projected_elastic_stress(VectorType const & u_np);

  std::shared_ptr<Grid<dim> const>                grid;
  std::shared_ptr<dealii::Mapping<dim> const>     mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;
  std::shared_ptr<BoundaryDescriptor<dim> const>  boundary_descriptor;
  std::shared_ptr<FieldFunctions<dim> const>      field_functions;
  std::shared_ptr<MaterialDescriptor const>       material_descriptor;
  Parameters const &                              param;
  MPI_Comm const                                  mpi_comm;
  dealii::ConditionalOStream                      pcout;

  std::shared_ptr<dealii::FiniteElement<dim>> fe_u;
  std::shared_ptr<dealii::FiniteElement<dim>> fe_p;
  dealii::DoFHandler<dim>                     dof_handler_u;
  dealii::DoFHandler<dim>                     dof_handler_p;

  dealii::AffineConstraints<Number> affine_constraints_u;
  dealii::AffineConstraints<Number> affine_constraints_u_inhom;
  dealii::AffineConstraints<Number> affine_constraints_p;
  dealii::AffineConstraints<Number> affine_constraints_p_inhom;

  bool                                 has_traction_boundary;
  std::set<dealii::types::boundary_id> traction_boundary_ids;
  std::vector<unsigned char>           is_traction_boundary_dof;

  // Traction boundaries with a strong pressure trace, and Robin boundaries
  // with a weak impedance condition (splitting_robin_pressure_impedance_factor).
  bool                                 has_pressure_dirichlet_boundary = false;
  std::set<dealii::types::boundary_id> pressure_dirichlet_ids;
  std::set<dealii::types::boundary_id> robin_weak_pressure_ids;
  dealii::AlignedVector<scalar>        robin_alpha_face_q;
  // Strong-trace pressure DoFs on Robin boundaries (splitting_robin_trace_relaxation).
  std::vector<unsigned char> is_robin_trace_dof;

  unsigned int dof_index_u;
  unsigned int dof_index_u_inhom;
  unsigned int dof_index_p;
  unsigned int dof_index_p_inhom;
  unsigned int quad_index;
  unsigned int quad_index_nodal_u;
  unsigned int quad_index_nodal_p;

  std::shared_ptr<MatrixFreeData<dim, Number>>     matrix_free_data;
  std::shared_ptr<dealii::MatrixFree<dim, Number>> matrix_free;

  unsigned int n_q_points_cell;
  unsigned int n_q_points_face;

  dealii::AlignedVector<scalar> mu_cell_q;
  // Gradient of a spatially varying shear modulus at cell quadrature points,
  // needed by the cellwise and distributional stress divergence Div(mu F).
  bool                          has_variable_shear_modulus = false;
  dealii::AlignedVector<vector> grad_mu_cell_q;
  dealii::AlignedVector<scalar> mu_bface_q;
  dealii::AlignedVector<scalar> mu_iface_m_q;
  dealii::AlignedVector<scalar> mu_iface_p_q;

  // Cached quadrature-point states for the momentum residual and PPE.
  mutable dealii::AlignedVector<scalar> p_star_q;
  mutable dealii::AlignedVector<tensor> H_ppe_q;

  // Pointers and step scalars active during the momentum Newton solve.
  mutable VectorType const * active_u_star;
  mutable VectorType const * active_p_star;
  mutable VectorType const * active_u_hist_vel;
  mutable VectorType const * active_v_hist_acc;
  mutable double             active_gamma0;
  mutable double             active_dt;
  mutable double             active_time;

  // Row-wise C^0-projected elastic Piola stress Pi_h^{(a)} in V_{h,u}.
  std::array<VectorType, dim>           projected_stress_rows;
  InverseMassOperator<dim, dim, Number> inverse_mass_u_unconstrained;

  // Matrix-free traction-boundary L^2 projection data for pressure Dirichlet BC.
  VectorType boundary_mass_p_inv_diag;
  VectorType projected_boundary_pressure;

  // Matrix-free momentum and PPE operators, preconditioners, and solvers.
  SplittingMomentumOperator<dim, Number>          momentum_operator;
  std::shared_ptr<PreconditionerBase<Number>>     momentum_preconditioner;
  std::shared_ptr<Krylov::SolverBase<VectorType>> momentum_linear_solver;
  std::unique_ptr<MomentumResidualWrapper>        momentum_residual_wrapper;
  std::unique_ptr<MomentumLinearizedWrapper>      momentum_linearized_wrapper;
  std::shared_ptr<Newton::Solver<VectorType,
                                 MomentumResidualWrapper,
                                 MomentumLinearizedWrapper,
                                 Krylov::SolverBase<VectorType>>>
    momentum_newton_solver;

  // Mass + Robin support operator of the pressure-increment correction.
  SplittingMomentumOperator<dim, Number>      correction_operator;
  std::shared_ptr<PreconditionerBase<Number>> correction_preconditioner;

  SplittingPressurePoissonOperator<dim, Number>   ppe_operator;
  std::shared_ptr<PreconditionerBase<Number>>     ppe_preconditioner;
  std::shared_ptr<Krylov::SolverBase<VectorType>> ppe_linear_solver;

  // Fine-level coefficient vectors of the multigrid preconditioners.
  VectorType                  momentum_linearization;
  VectorType                  p_star_carrier;
  std::array<VectorType, dim> displacement_in_pressure_space;

  std::shared_ptr<SplittingMomentumMultigrid<dim, Number>> momentum_multigrid;
  std::shared_ptr<SplittingPressureMultigrid<dim, Number>> pressure_multigrid;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATOR_CONSISTENT_SPLITTING_H_ */
