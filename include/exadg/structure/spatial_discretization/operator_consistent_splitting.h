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
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/structure/user_interface/boundary_descriptor.h>
#include <exadg/structure/user_interface/field_functions.h>
#include <exadg/structure/user_interface/material_descriptor.h>
#include <exadg/structure/user_interface/parameters.h>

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

// forward declaration
template<int dim, typename Number>
class OperatorConsistentSplitting;

/*
 * Matrix-free linearized tangent operator for the consistent splitting
 * momentum equation with augmented Lagrangian and grad-div stabilization.
 */
template<int dim, typename Number>
class SplittingMomentumOperator : public OperatorBase<dim, Number, dim>
{
public:
  typedef Number                         value_type;
  typedef OperatorBase<dim, Number, dim> Base;
  typedef typename Base::VectorType      VectorType;
  typedef typename Base::IntegratorCell  IntegratorCell;

  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> tensor;

  SplittingMomentumOperator();

  void
  initialize(dealii::MatrixFree<dim, Number> const &          matrix_free_in,
             dealii::AffineConstraints<Number> const &        constraints_in,
             OperatorBaseData const &                         data_in,
             OperatorConsistentSplitting<dim, Number> const * parent_in);

  void
  set_step_factors(double const mass_factor_in, double const velocity_factor_in);

private:
  void
  reinit_cell_derived(IntegratorCell & integrator, unsigned int const cell) const override;

  void
  do_cell_integral(IntegratorCell & integrator) const override;

  OperatorConsistentSplitting<dim, Number> const * parent;
  mutable unsigned int                             current_cell;
  double                                           mass_factor;
  double                                           velocity_factor;
};

/*
 * Matrix-free variable-metric pressure Poisson operator
 *   (H Grad q_h, rho_0^{-1} H Grad p_h)_{Omega_0}
 * evaluated on the updated end-of-step configuration F^{n+1}.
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
  initialize(dealii::MatrixFree<dim, Number> const &          matrix_free_in,
             dealii::AffineConstraints<Number> const &        constraints_in,
             OperatorBaseData const &                         data_in,
             OperatorConsistentSplitting<dim, Number> const * parent_in);

  void
  set_inhomogeneous_constrained_values(VectorType & solution) const override;

private:
  void
  reinit_cell_derived(IntegratorCell & integrator, unsigned int const cell) const override;

  void
  do_cell_integral(IntegratorCell & integrator) const override;

  OperatorConsistentSplitting<dim, Number> const * parent;
  mutable unsigned int                             current_cell;
};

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

  OperatorConsistentSplitting(std::shared_ptr<Grid<dim> const>               grid_in,
                              std::shared_ptr<dealii::Mapping<dim> const>    mapping_in,
                              std::shared_ptr<BoundaryDescriptor<dim> const> boundary_descriptor_in,
                              std::shared_ptr<FieldFunctions<dim> const>     field_functions_in,
                              std::shared_ptr<MaterialDescriptor const>      material_descriptor_in,
                              Parameters const &                             param_in,
                              MPI_Comm const &                               mpi_comm_in);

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
   * Diagnostic error and constraint-violation norms integrated over Omega_0.
   */
  void
  compute_volume_error_norms(VectorType const & u,
                             double &           l2_error_Jm1,
                             double &           linfty_error_Jm1) const;

  double
  compute_velocity_divergence_l2_norm(VectorType const & u, VectorType const & v) const;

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

  // Quadrature-point accessors used by the matrix-free sub-operators.
  Parameters const &
  get_parameters() const
  {
    return param;
  }

  scalar
  get_mu_cell(unsigned int const cell, unsigned int const q) const
  {
    return mu_cell_q[cell * n_q_points_cell + q];
  }

  tensor const &
  get_F_lin(unsigned int const cell, unsigned int const q) const
  {
    return F_lin_q[cell * n_q_points_cell + q];
  }

  tensor const &
  get_H_lin(unsigned int const cell, unsigned int const q) const
  {
    return H_lin_q[cell * n_q_points_cell + q];
  }

  scalar
  get_J_lin(unsigned int const cell, unsigned int const q) const
  {
    return J_lin_q[cell * n_q_points_cell + q];
  }

  tensor const &
  get_H_mom(unsigned int const cell, unsigned int const q) const
  {
    return H_mom_q[cell * n_q_points_cell + q];
  }

  scalar
  get_J_mom(unsigned int const cell, unsigned int const q) const
  {
    return J_mom_q[cell * n_q_points_cell + q];
  }

  scalar
  get_p_star(unsigned int const cell, unsigned int const q) const
  {
    return p_star_q[cell * n_q_points_cell + q];
  }

  tensor const &
  get_H_ppe(unsigned int const cell, unsigned int const q) const
  {
    return H_ppe_q[cell * n_q_points_cell + q];
  }

  VectorType const &
  get_projected_boundary_pressure() const
  {
    return projected_boundary_pressure;
  }

  std::vector<unsigned char> const &
  get_traction_boundary_dof_flags() const
  {
    return is_traction_boundary_dof;
  }

private:
  friend class SplittingMomentumOperator<dim, Number>;
  friend class SplittingPressurePoissonOperator<dim, Number>;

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
  compute_traction_boundary_pressure(VectorType const & u_np, double const time);

  void
  recover_projected_elastic_stress(VectorType const & u_np);

  std::shared_ptr<Grid<dim> const>               grid;
  std::shared_ptr<dealii::Mapping<dim> const>    mapping;
  std::shared_ptr<BoundaryDescriptor<dim> const> boundary_descriptor;
  std::shared_ptr<FieldFunctions<dim> const>     field_functions;
  std::shared_ptr<MaterialDescriptor const>      material_descriptor;
  Parameters const &                             param;
  MPI_Comm const                                 mpi_comm;
  dealii::ConditionalOStream                     pcout;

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

  unsigned int dof_index_u;
  unsigned int dof_index_u_inhom;
  unsigned int dof_index_p;
  unsigned int dof_index_p_inhom;
  unsigned int quad_index;

  std::shared_ptr<MatrixFreeData<dim, Number>>     matrix_free_data;
  std::shared_ptr<dealii::MatrixFree<dim, Number>> matrix_free;

  unsigned int n_q_points_cell;
  unsigned int n_q_points_face;

  dealii::AlignedVector<scalar> mu_cell_q;
  dealii::AlignedVector<scalar> mu_bface_q;

  // Cached quadrature-point states for the momentum Newton loop and PPE.
  mutable dealii::AlignedVector<tensor> F_lin_q;
  mutable dealii::AlignedVector<tensor> H_lin_q;
  mutable dealii::AlignedVector<scalar> J_lin_q;
  mutable dealii::AlignedVector<tensor> H_mom_q;
  mutable dealii::AlignedVector<scalar> J_mom_q;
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

  SplittingPressurePoissonOperator<dim, Number>   ppe_operator;
  std::shared_ptr<PreconditionerBase<Number>>     ppe_preconditioner;
  std::shared_ptr<Krylov::SolverBase<VectorType>> ppe_linear_solver;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_OPERATOR_CONSISTENT_SPLITTING_H_ */
