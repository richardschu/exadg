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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_PRECONDITIONERS_BFBT_PRECONDITIONER_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_PRECONDITIONERS_BFBT_PRECONDITIONER_H_

// deal.II
#include <deal.II/fe/mapping.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/divergence_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/gradient_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>

#ifdef DEAL_II_WITH_TRILINOS
namespace ExaDG
{
namespace IncNS
{
template<int dim>
struct BFBTPreconditionerData
{
  // divergence operator B (with a minus sign) whose matrix is assembled
  DivergenceOperatorData<dim> divergence_data;

  // pressure level undefined: B C^{-1} B^T has the constants as kernel
  bool operator_is_singular = false;

  // solver for B C^{-1} B^T: CG preconditioned by one AMG V-cycle, with
  // max_iter and rel_tol (abs_tol unused)
  SolverData solver_data;
};

/*
 * Weighted BFBT approximation of the inverse Schur complement (Rudi,
 * Stadler, Ghattas, SIAM J. Sci. Comput. 39, 2017),
 *
 *   (B A^{-1} B^T)^{-1} ~ (B C^{-1} B^T)^{-1} (B C^{-1} A C^{-1} B^T)
 *                         (B C^{-1} B^T)^{-1},
 *
 * with C = diag(A), which carries the viscosity weighting. B C^{-1} B^T is
 * assembled from the divergence matrix B and solved by CG with an AMG
 * preconditioner; the middle term is applied with the matrix-free operators.
 * The rows of velocity degrees of freedom with strongly imposed values (the
 * normal components on Dirichlet boundaries of H(div) elements) are removed
 * from B^T by a zero entry in C^{-1}.
 */
template<int dim, typename Number>
class BFBTPreconditioner : public PreconditionerBase<Number>
{
public:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

  void
  initialize(dealii::MatrixFree<dim, Number> const &              matrix_free,
             dealii::Mapping<dim> const &                         mapping,
             dealii::AffineConstraints<Number> const &            constraint_u,
             BFBTPreconditionerData<dim> const &                  data,
             MomentumOperator<dim, Number> const &                momentum_operator,
             DivergenceOperator<dim, Number> const &              divergence_operator,
             GradientOperator<dim, Number> const &                gradient_operator,
             std::vector<dealii::types::global_dof_index> const & identity_rows);

  void
  vmult(VectorType & dst, VectorType const & src) const final;

  // recomputes C = diag(A), B C^{-1} B^T, and the AMG preconditioner
  void
  update() final;

  // average number of CG iterations per solve with B C^{-1} B^T
  double
  get_average_inner_iterations() const;

private:
  void
  assemble_divergence_matrix_transpose();

  unsigned int
  solve_inner(VectorType & dst, VectorType const & src) const;

  dealii::MatrixFree<dim, Number> const *              matrix_free         = nullptr;
  dealii::Mapping<dim> const *                         mapping             = nullptr;
  dealii::AffineConstraints<Number> const *            constraint_u        = nullptr;
  MomentumOperator<dim, Number> const *                momentum_operator   = nullptr;
  DivergenceOperator<dim, Number> const *              divergence_operator = nullptr;
  GradientOperator<dim, Number> const *                gradient_operator   = nullptr;
  std::vector<dealii::types::global_dof_index> const * identity_rows       = nullptr;
  BFBTPreconditionerData<dim>                          data;

  // B^T, rows: velocity, columns: pressure
  dealii::TrilinosWrappers::SparseMatrix divergence_matrix_transpose;

  // B C^{-1} B^T
  dealii::TrilinosWrappers::SparseMatrix    schur_matrix;
  dealii::TrilinosWrappers::PreconditionAMG amg;

  VectorType inverse_diagonal;

  mutable VectorType velocity_1, velocity_2, pressure_1;

  mutable dealii::TrilinosWrappers::MPI::Vector trilinos_src, trilinos_dst;

  mutable unsigned int n_inner_solves     = 0;
  mutable unsigned int n_inner_iterations = 0;
};

} // namespace IncNS
} // namespace ExaDG
#endif

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_PRECONDITIONERS_BFBT_PRECONDITIONER_H_ */
