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

#ifndef EXADG_OPERATORS_OPERATOR_BASE_H_
#define EXADG_OPERATORS_OPERATOR_BASE_H_

// deal.II
#include <deal.II/base/subscriptor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/lapack_full_matrix.h>
#ifdef DEAL_II_WITH_TRILINOS
#  include <deal.II/lac/trilinos_sparse_matrix.h>
#endif
#ifdef DEAL_II_WITH_PETSC
#  include <deal.II/lac/petsc_sparse_matrix.h>
#endif
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/matrix_free/categorization.h>
#include <exadg/matrix_free/integrators.h>

#include <exadg/solvers_and_preconditioners/preconditioners/elementwise_preconditioners.h>
#include <exadg/solvers_and_preconditioners/preconditioners/enum_types.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_woodbury_data.h>
#include <exadg/solvers_and_preconditioners/solvers/enum_types.h>
#include <exadg/solvers_and_preconditioners/solvers/wrapper_elementwise_solvers.h>
#include <exadg/solvers_and_preconditioners/utilities/invert_diagonal.h>

#include <exadg/utilities/lazy_ptr.h>

#include <exadg/operators/elementwise_operator.h>
#include <exadg/operators/enum_types.h>
#include <exadg/operators/integrator_flags.h>
#include <exadg/operators/mapping_flags.h>
#include <exadg/operators/operator_type.h>

namespace ExaDG
{
namespace Schwarz
{
template<int dim>
struct HDivCondensedOperatorData;
}

struct OperatorBaseData
{
  OperatorBaseData()
    : dof_index(0),
      dof_index_inhomogeneous(dealii::numbers::invalid_unsigned_int),
      quad_index(0),
      use_matrix_based_operator_level(false),
      sparse_matrix_type(SparseMatrixType::Undefined),
      operator_is_singular(false),
      use_cell_based_face_loops(false),
      implement_block_diagonal_preconditioner_matrix_free(false),
      solver_block_diagonal(Elementwise::Solver::GMRES),
      preconditioner_block_diagonal(Elementwise::Preconditioner::InverseMassMatrix),
      solver_data_block_diagonal(SolverData(1000, 1.e-12, 1.e-2, LinearSolver::Undefined, 1000)),
      throw_if_block_diagonal_solver_not_converged(false)
  {
  }

  unsigned int dof_index;

  // In addition to the "standard" dof_index above, we need a separate dof index to evaluate
  // inhomogeneous boundary data correctly. This "inhomogeneous" dof index corresponds to an
  // AffineConstraints object that only applies periodicity and hanging node constraints.
  unsigned int dof_index_inhomogeneous;

  unsigned int quad_index;

  // this parameter can be used to use sparse matrices for the vmult() operation. The default
  // case is to use a matrix-free implementation, i.e. use_matrix_based_operator_level = false.
  bool use_matrix_based_operator_level;

  SparseMatrixType sparse_matrix_type;

  // Solution of linear systems of equations and preconditioning
  bool operator_is_singular;

  bool use_cell_based_face_loops;

  // block Jacobi preconditioner
  bool implement_block_diagonal_preconditioner_matrix_free;

  // elementwise iterative solution of block Jacobi problems
  Elementwise::Solver         solver_block_diagonal;
  Elementwise::Preconditioner preconditioner_block_diagonal;
  SolverData                  solver_data_block_diagonal;

  // see Elementwise::IterativeSolverData::throw_if_not_converged
  bool throw_if_block_diagonal_solver_not_converged;
};

template<int dim, typename Number, int n_components = 1>
class OperatorBase : public dealii::EnableObserverPointer
{
public:
  typedef OperatorBase<dim, Number, n_components> This;

  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  typedef std::pair<unsigned int, unsigned int>                   Range;
  typedef CellIntegrator<dim, n_components, Number>               IntegratorCell;
  typedef FaceIntegrator<dim, n_components, Number>               IntegratorFace;
  typedef dealii::AlignedVector<dealii::VectorizedArray<Number>>  LocalVector;

  static unsigned int const dimension            = dim;
  static unsigned int const vectorization_length = dealii::VectorizedArray<Number>::size();

  typedef dealii::LAPACKFullMatrix<Number> LAPACKMatrix;

  typedef dealii::FullMatrix<dealii::TrilinosScalar> FullMatrix_;

  OperatorBase();

  virtual ~OperatorBase()
  {
    if(data.sparse_matrix_type == SparseMatrixType::PETSc)
    {
#ifdef DEAL_II_WITH_PETSC
      if(system_matrix_petsc.m() > 0)
      {
        PetscErrorCode ierr = VecDestroy(&petsc_vector_dst);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
        ierr = VecDestroy(&petsc_vector_src);
        AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
      }
#endif
    }
  }

  /*
   *  Getters and setters.
   */
  void
  set_time(double const time) const;

  double
  get_time() const;

  unsigned int
  get_level() const;

  dealii::AffineConstraints<Number> const &
  get_affine_constraints() const;

  dealii::MatrixFree<dim, Number> const &
  get_matrix_free() const;

  /*
   * Object used to evaluate the homogeneous operator. It is different from get_matrix_free() for
   * operators that are evaluated on a deformed mesh.
   */
  virtual dealii::MatrixFree<dim, Number> const &
  get_matrix_free_homogeneous() const
  {
    return *matrix_free;
  }

  unsigned int
  get_dof_index() const;

  unsigned int
  get_dof_index_inhomogeneous() const;

  unsigned int
  get_quad_index() const;

  /*
   * Returns whether the operator is singular, e.g., the Laplace operator with pure Neumann boundary
   * conditions is singular.
   */
  bool
  operator_is_singular() const;

  void
  vmult(VectorType & dst, VectorType const & src) const;

  /*
   * Matrix-vector product with operations `before(begin, end)` and
   * `after(begin, end)` on index ranges of the vectors, used by solvers fusing
   * their vector updates with the operator evaluation (e.g. `dealii::SolverCG`
   * or `dealii::PreconditionChebyshev` with a `dealii::DiagonalMatrix`
   * preconditioner). These operations are passed by the solver; `before` has
   * to be executed before `src` is read and `after` once `dst` is final in the
   * range. For DG, they are fused into the matrix-free loop. For continuous
   * elements and matrix-based operators, `before` and `after` are executed on
   * all indices around `apply()` (or `apply_matrix_based()`), which gives the
   * same result as the standard `vmult()` and is a safe fallback for derived
   * classes overriding `apply()` only.
   */
  void
  vmult(VectorType &                                                        dst,
        VectorType const &                                                  src,
        std::function<void(const unsigned int, const unsigned int)> const & before,
        std::function<void(const unsigned int, const unsigned int)> const & after) const;

  void
  vmult_add(VectorType & dst, VectorType const & src) const;

  void
  vmult_interface_down(VectorType & dst, VectorType const & src) const;

  void
  vmult_add_interface_up(VectorType & dst, VectorType const & src) const;

  dealii::types::global_dof_index
  m() const;

  dealii::types::global_dof_index
  n() const;

  Number
  el(unsigned int const, unsigned int const) const;

  bool
  is_empty_locally() const;

  void
  initialize_dof_vector(VectorType & vector) const;

  /*
   * For time-dependent problems, the function set_time() needs to be called prior to the present
   * function.
   */
  virtual void
  set_inhomogeneous_constrained_values(VectorType & solution) const;

  void
  set_constrained_dofs_to_zero(VectorType & vector) const;

  void
  calculate_inverse_diagonal(VectorType & diagonal) const;

  /*
   * Initialize block diagonal preconditioner: initialize everything related to block diagonal
   * preconditioner.
   */
  virtual void
  initialize_block_diagonal_preconditioner(bool const initialize) const;

  /*
   * Update block diagonal preconditioner: Recompute block matrices in case of matrix-based
   * implementation.
   */
  virtual void
  update_block_diagonal_preconditioner() const;

  /**
   * This function applies the inverse block diagonal to a src vector and stores the result in the
   * dst vector. This function may be called with identical dst, src vectors.
   */
  virtual void
  apply_inverse_block_diagonal(VectorType & dst, VectorType const & src) const;

  /*
   * Algebraic multigrid (AMG): sparse matrix (Trilinos) methods
   */
#ifdef DEAL_II_WITH_TRILINOS
  virtual void
  init_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix,
                     MPI_Comm const &                         mpi_comm) const;

  virtual void
  calculate_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix) const;
#endif

  /*
   * Algebraic multigrid (AMG): sparse matrix (PETSc) methods
   */
#ifdef DEAL_II_WITH_PETSC
  virtual void
  init_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix,
                     MPI_Comm const &                           mpi_comm) const;

  virtual void
  calculate_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const;
#endif

  /*
   * Provide near null space basis vectors used e.g. in AMG setup. ExaDG assumes a scalar Laplace
   * operator as default, filling `constant_modes`, which can be overwritten in derived classes if
   * necessary. `constant_modes_values` may alternatively be used to provide non-trivial modes.
   */
  virtual void
  get_constant_modes(std::vector<std::vector<bool>> &   constant_modes,
                     std::vector<std::vector<double>> & constant_modes_values) const;

  /*
   * Evaluate the homogeneous part of an operator. The homogeneous operator is the operator that is
   * obtained for homogeneous boundary conditions. This operation is typically applied in linear
   * iterative solvers (as well as multigrid preconditioners and smoothers). Operations of this type
   * are called apply_...() and vmult_...() as required by deal.II interfaces.
   */
  virtual void
  apply(VectorType & dst, VectorType const & src) const;

  /*
   * Version of apply() with fused operations `before` and `after`, see
   * vmult(). Derived classes overriding apply() have to override this function
   * as well.
   */
  virtual void
  apply_before_after(
    VectorType &                                                        dst,
    VectorType const &                                                  src,
    std::function<void(const unsigned int, const unsigned int)> const & before,
    std::function<void(const unsigned int, const unsigned int)> const & after) const;

  /*
   * See function apply() for a description.
   */
  virtual void
  apply_add(VectorType & dst, VectorType const & src) const;

  void
  assemble_matrix_if_matrix_based() const;

  /*
   * Matrix-based version of the apply function. This function is used if
   * use_matrix_based_operator_level = true.
   */
  void
  apply_matrix_based(VectorType & dst, VectorType const & src) const;

  /*
   * See function apply_matrix_based() for a description.
   */
  void
  apply_matrix_based_add(VectorType & dst, VectorType const & src) const;

  /*
   * evaluate inhomogeneous parts of operator related to inhomogeneous boundary face integrals.
   * Operations of this type are called rhs_...() since these functions are called to calculate the
   * vector forming the right-hand side vector of linear systems of equations. Functions of type
   * rhs only make sense for linear operators (but they have e.g. no meaning for linearized
   * operators of nonlinear problems). For this reason, these functions are currently defined
   * 'virtual' to provide the opportunity to override and assert these functions in derived classes.
   *
   * For continuous Galerkin discretizations, this function calls internally the member function
   * set_inhomogeneous_constrained_values(). Hence, prior to calling this function, one needs to
   * call set_time() for a correct evaluation in case of time-dependent problems.
   *
   * This function sets the dst vector to zero, and afterwards calls rhs_add().
   */
  virtual void
  rhs(VectorType & dst) const;

  /*
   * See function rhs() for a description.
   */
  virtual void
  rhs_add(VectorType & dst) const;

  /*
   * Evaluate the operator including homogeneous and inhomogeneous contributions. The typical use
   * case would be explicit time integration where a splitting into homogeneous and inhomogeneous
   * contributions is not required. Functions of type evaluate only make sense for linear operators
   * (but they have e.g. no meaning for linearized operators of nonlinear problems). For this
   * reason, these functions are currently defined 'virtual' to provide the opportunity to override
   * and assert these functions in derived classes.
   *
   * Unlike the function rhs(), this function does not internally call the function
   * set_inhomogeneous_constrained_values() prior to evaluation. Hence, one needs to explicitly call
   * the function set_inhomogeneous_constrained_values() in case of continuous Galerkin
   * discretizations with inhomogeneous Dirichlet boundary conditions before calling the present
   * function.
   */
  virtual void
  evaluate(VectorType & dst, VectorType const & src) const;

  /*
   * See function evaluate() for a description.
   */
  virtual void
  evaluate_add(VectorType & dst, VectorType const & src) const;

  /*
   * point Jacobi preconditioner (diagonal)
   */
  void
  calculate_diagonal(VectorType & diagonal) const;

  virtual void
  add_diagonal(VectorType & diagonal) const;

  /*
   * block Jacobi preconditioner (block-diagonal)
   */
  void
  add_block_diagonal_matrices(std::vector<LAPACKMatrix> & matrices) const;

  void
  apply_inverse_block_diagonal_matrix_based(VectorType & dst, VectorType const & src) const;

  // matrix-free implementation

  // This function has to initialize everything related to the block diagonal preconditioner when
  // using the matrix-free variant with elementwise iterative solvers and matrix-free operator
  // evaluation.
  void
  initialize_block_diagonal_preconditioner_matrix_free(bool const initialize) const;

  // updates block diagonal preconditioner when using the matrix-free variant with elementwise
  // iterative solvers and matrix-free operator evaluation.
  void
  update_block_diagonal_preconditioner_matrix_free() const;

  // initializes block diagonal preconditioner for matrix-based variant
  void
  initialize_block_diagonal_preconditioner_matrix_based(bool const initialize) const;

  // updates block diagonal preconditioner for matrix-based variant
  void
  update_block_diagonal_preconditioner_matrix_based() const;

  void
  apply_add_block_diagonal_elementwise(unsigned int const                            cell,
                                       dealii::VectorizedArray<Number> * const       dst,
                                       dealii::VectorizedArray<Number> const * const src,
                                       unsigned int const problem_size) const;

  /*
   * Patch matrices for Schwarz-type preconditioners: cuts the rows and columns
   * of the given global degrees of freedom (e.g., of all cells around a
   * vertex) out of the assembled system matrix. The degrees of freedom may
   * belong to other processes.
   */
  virtual void
  compute_patch_matrices(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<float>> &                          patch_matrices) const;

  virtual void
  compute_patch_matrices(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<double>> &                         patch_matrices) const;

  /*
   * Matrix-free patch operator (DG only): block i of the vectors holds the
   * copy i of the degrees of freedom of each cell, i.e., the copy that
   * belongs to the patch of degree of freedom i of the patch element on the
   * cell, see Schwarz::PatchLayout. The operator is the homogeneous
   * operator restricted to each patch, i.e., with zero values outside the
   * patch, and applied to all patches at once.
   */
  virtual void
  apply_patch_operator(BlockVectorType &                         dst,
                       BlockVectorType const &                   src,
                       Schwarz::PatchLayout<dim, Number> const & layout) const;

  /*
   * Returns the velocity of the convective term at the vertices of the locally
   * owned cells, see for_each_cell_vertex() for the order of the values. Only
   * for operators with convective term.
   */
  virtual std::vector<dealii::Tensor<1, dim>>
  get_transport_velocity_at_vertices() const;

  /*
   * Number of face hops in the cell-to-cell coupling stencil of the operator
   * for discontinuous elements (1 for standard DG face integrals; 2 for
   * augmented operators containing B^T M_p^{-1} B). Used by
   * Schwarz::PatchColoring.
   */
  virtual unsigned int
  get_patch_conflict_hops() const
  {
    return 1;
  }

  /*
   * Setup and update hooks for the matrix-free compressed-Schur Woodbury
   * vertex-patch solver (Schwarz::PatchSolverWoodbury). Implemented by
   * augmented velocity operators.
   */
  virtual void
  setup_woodbury_patch_data(Schwarz::PatchLayout<dim, Number> const & layout,
                            Schwarz::WoodburyPatchSystem<dim> &       system,
                            bool const                                need_off_diagonal_faces) const
  {
    (void)layout;
    (void)system;
    (void)need_off_diagonal_faces;
    AssertThrow(false,
                dealii::ExcMessage(
                  "setup_woodbury_patch_data() is not implemented for this operator."));
  }

  virtual void
  update_woodbury_patch_data(Schwarz::PatchLayout<dim, Number> const & layout,
                             Schwarz::WoodburyPatchSystem<dim> &       system,
                             bool const need_off_diagonal_faces) const
  {
    (void)layout;
    (void)system;
    (void)need_off_diagonal_faces;
    AssertThrow(false,
                dealii::ExcMessage(
                  "update_woodbury_patch_data() is not implemented for this operator."));
  }

  /*
   * Matrix-free assembly of volume-harmonic face-skeleton blocks and interior
   * cell-bubble blocks for PatchSolverHDivCondensed.
   */
  virtual void
  compute_hdiv_condensed_data(Schwarz::HDivCondensedOperatorData<dim> & data) const;

  /*
   * Quadratic forms v^T A_K v of the local operators (DG only), computed
   * lane by lane for vectors `vectors` of cell-local degrees of freedom
   * (lexicographic order of the integrator, the same for all lanes):
   * - cell integrals of cell batch `cell`,
   * - face integrals of interior face batch `face`, where the vector is
   *   given on both sides, [v_m; v_p]^T A_F [v_m; v_p],
   * - homogeneous boundary face integrals of boundary face batch `face`.
   * These are the building blocks of matrix-free diagonals of Galerkin
   * operators.
   */
  virtual void
  compute_cell_quadratic_forms(unsigned int const               cell,
                               std::vector<LocalVector> const & vectors,
                               LocalVector &                    forms) const;

  virtual void
  compute_inner_face_quadratic_forms(unsigned int const               face,
                                     std::vector<LocalVector> const & vectors_m,
                                     std::vector<LocalVector> const & vectors_p,
                                     LocalVector &                    forms) const;

  virtual void
  compute_boundary_face_quadratic_forms(unsigned int const               face,
                                        std::vector<LocalVector> const & vectors,
                                        LocalVector &                    forms) const;

  /*
   * Returns whether the cell integrals depend on the values of the solution or are tested with the
   * values of the test functions.
   */
  bool
  cell_integral_needs_values() const
  {
    return (integrator_flags.cell_evaluate | integrator_flags.cell_integrate) &
           dealii::EvaluationFlags::values;
  }

  /*
   * Linear map from the values and gradients of the solution to the values and gradients submitted
   * by the homogeneous cell integral, in every quadrature point of cell batch `cell`. Both are
   * given in reference coordinates, i.e. the map contains the geometry, the quadrature weights and
   * all coefficients. Entry (i, j) of the matrix of quadrature point q is stored in `matrices[(q *
   * n + i) * n + j]` with n = n_components * (dim + 1), where index c belongs to the value of
   * component c, and index n_components + c * dim + d to its derivative d. Rows and columns that
   * are not used by the operator are zero. The integrator needs to be set up with
   * get_matrix_free_homogeneous().
   */
  void
  compute_quadrature_point_matrices(IntegratorCell &   integrator,
                                    unsigned int const cell,
                                    LocalVector &      matrices) const;

  /*
   * Calls `function(face, n_q_points, matrices)` for all boundary face batches on which the
   * homogeneous boundary face integrals do not vanish (e.g. Robin boundary conditions of continuous
   * elements). The matrices have the same format as in compute_quadrature_point_matrices(), where
   * the derivatives are ordered as in dealii::FEFaceEvaluation::begin_gradients(). Integrals that
   * are tested with the gradients of the test functions are not supported.
   */
  void
  loop_over_boundary_face_quadrature_point_matrices(
    std::function<void(unsigned int const, unsigned int const, LocalVector const &)> const &
      function) const;

  /*
   * Returns whether the boundary face integrals depend on the gradients of the solution.
   */
  bool
  boundary_face_integral_needs_gradients() const
  {
    return integrator_flags.face_evaluate & dealii::EvaluationFlags::gradients;
  }

protected:
  void
  reinit(dealii::MatrixFree<dim, Number> const &   matrix_free,
         dealii::AffineConstraints<Number> const & constraints,
         OperatorBaseData const &                  data);

  void
  reinit_cell(IntegratorCell & integrator, unsigned int const cell) const;

  void
  reinit_face(IntegratorFace &   integrator_m,
              IntegratorFace &   integrator_p,
              unsigned int const face) const;

  void
  reinit_boundary_face(IntegratorFace & integrator_m, unsigned int const face) const;

  void
  reinit_face_cell_based(IntegratorFace &                 integrator_m,
                         IntegratorFace &                 integrator_p,
                         unsigned int const               cell,
                         unsigned int const               face,
                         dealii::types::boundary_id const boundary_id) const;

  /*
   * These methods have to be overwritten by derived classes because these functions are
   * operator-specific and define how the operator looks like.
   */

  // standard integration procedure with separate loops for cell and face integrals
  virtual void
  do_cell_integral(IntegratorCell & integrator) const;

  virtual void
  do_face_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const;

  virtual void
  do_boundary_integral(IntegratorFace &                   integrator,
                       OperatorType const &               operator_type,
                       dealii::types::boundary_id const & boundary_id) const;

  virtual void
  do_boundary_integral_continuous(IntegratorFace &                   integrator,
                                  OperatorType const &               operator_type,
                                  unsigned int const                 face,
                                  dealii::types::boundary_id const & boundary_id) const;

  // The computation of the diagonal and block-diagonal requires face integrals of type
  // interior (int) and exterior (ext)
  virtual void
  do_face_int_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const;

  virtual void
  do_face_ext_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const;

  // This function is currently only needed due to limitations of deal.II which do
  // currently not allow to access neighboring data in case of cell-based face loops.
  // Once this functionality is available, this function should be removed again.
  // Since only special operators need to evaluate neighboring data, this function
  // simply redirects to do_face_int_integral() if this function is not overwritten
  // by a derived class (such as convective terms that require an additional
  // evaluation of velocity fields for example).
  virtual void
  do_face_int_integral_cell_based(IntegratorFace & integrator_m,
                                  IntegratorFace & integrator_p) const;

  /*
   * Matrix-free object.
   */
  lazy_ptr<dealii::MatrixFree<dim, Number>> matrix_free;

  /*
   * Physical time (required for time-dependent problems).
   */
  mutable double time;

  /*
   * Constraint matrix.
   */
  lazy_ptr<dealii::AffineConstraints<Number>> constraint;

  mutable dealii::AffineConstraints<double> constraint_double;

  /*
   * Cell and face integrator flags.
   */
  IntegratorFlags integrator_flags;

private:
  /*
   * Is the operator used as a multigrid level operator?
   */
  bool is_mg;

protected:
  /*
   * Is the discretization based on discontinuous Galerkin method?
   */
  bool is_dg;

  /*
   * Block Jacobi preconditioner/smoother: matrix-free version with elementwise iterative solver
   */
  typedef Elementwise::OperatorBase<dim, Number, This> ElementwiseOperator;
  typedef Elementwise::PreconditionerBase<dealii::VectorizedArray<Number>>
    ElementwisePreconditionerBase;
  typedef Elementwise::
    IterativeSolver<dim, n_components, Number, ElementwiseOperator, ElementwisePreconditionerBase>
      ElementwiseSolver;

  mutable std::shared_ptr<ElementwiseOperator>           elementwise_operator;
  mutable std::shared_ptr<ElementwisePreconditionerBase> elementwise_preconditioner;
  mutable std::shared_ptr<ElementwiseSolver>             elementwise_solver;

private:
  virtual void
  reinit_cell_derived(IntegratorCell & integrator, unsigned int const cell) const;

  virtual void
  reinit_face_derived(IntegratorFace &   integrator_m,
                      IntegratorFace &   integrator_p,
                      unsigned int const face) const;

  virtual void
  reinit_boundary_face_derived(IntegratorFace & integrator_m, unsigned int const face) const;

  virtual void
  reinit_face_cell_based_derived(IntegratorFace &                 integrator_m,
                                 IntegratorFace &                 integrator_p,
                                 unsigned int const               cell,
                                 unsigned int const               face,
                                 dealii::types::boundary_id const boundary_id) const;

  /*
   * Appends zero matrices of the size of each cell such that there is one matrix per entry of the
   * first `n_cell_batches` cell batches.
   */
  void
  resize_block_diagonal_matrices(std::vector<LAPACKMatrix> & matrices,
                                 unsigned int const          n_cell_batches) const;

  /*
   * Helper functions:
   *
   * The diagonal, block-diagonal, as well as the system matrix (assembled into a sparse matrix) are
   * computed columnwise. This means that column i of the block-matrix is computed by evaluating the
   * operator for a unit vector which takes a value of 1 in row i and is 0 for all other entries.
   */
  void
  create_standard_basis(unsigned int j, IntegratorCell & integrator) const;

  void
  create_standard_basis(unsigned int j, IntegratorFace & integrator) const;

  void
  create_standard_basis(unsigned int     j,
                        IntegratorFace & integrator_1,
                        IntegratorFace & integrator_2) const;

  /*
   * This function calculates cell integrals for the full (= homogeneous + inhomogeneous) part,
   * where inhomogeneous part may occur for continuous Galerkin discretizations due to inhomogeneous
   * Dirichlet BCs. A prerequisite to call this function is to set inhomogeneous Dirichlet degrees
   * of freedom appropriately in the DoF-vector src. In case the DoF-vector src is zero apart from
   * the inhomogeneous Dirichlet degrees of freedom, this function calculates only the inhomogeneous
   * part of the operator, because the homogeneous operator is zero in this case. For DG
   * discretizations, this function is equivalent to cell_loop().
   */
  void
  cell_loop_full_operator(dealii::MatrixFree<dim, Number> const & matrix_free,
                          VectorType &                            dst,
                          VectorType const &                      src,
                          Range const &                           range) const;

protected:
  /*
   * This function loops over all cells and calculates cell integrals.
   */
  virtual void
  cell_loop(dealii::MatrixFree<dim, Number> const & matrix_free,
            VectorType &                            dst,
            VectorType const &                      src,
            Range const &                           range) const;

private:
  /*
   * This function loops over all interior faces and calculates face integrals.
   */
  void
  face_loop(dealii::MatrixFree<dim, Number> const & matrix_free,
            VectorType &                            dst,
            VectorType const &                      src,
            Range const &                           range) const;

  /*
   * The following functions loop over all boundary faces and calculate boundary face integrals.
   * Depending on the operator type, we distinguish between boundary face integrals of type
   * homogeneous, inhomogeneous, and full.
   */

protected:
  // homogeneous operator
  void
  boundary_face_loop_hom_operator(dealii::MatrixFree<dim, Number> const & matrix_free,
                                  VectorType &                            dst,
                                  VectorType const &                      src,
                                  Range const &                           range) const;

private:
  // inhomogeneous operator
  void
  boundary_face_loop_inhom_operator(dealii::MatrixFree<dim, Number> const & matrix_free,
                                    VectorType &                            dst,
                                    VectorType const &                      src,
                                    Range const &                           range) const;

  // full operator
  void
  boundary_face_loop_full_operator(dealii::MatrixFree<dim, Number> const & matrix_free,
                                   VectorType &                            dst,
                                   VectorType const &                      src,
                                   Range const &                           range) const;

  /*
   * inhomogeneous operator: For the inhomogeneous operator, we only have to calculate boundary face
   * integrals. The matrix-free implementation, however, does not offer interfaces for boundary face
   * integrals only. Hence we have to provide empty functions for cell and interior face integrals.
   */
  void
  cell_loop_empty(dealii::MatrixFree<dim, Number> const & matrix_free,
                  VectorType &                            dst,
                  VectorType const &                      src,
                  Range const &                           range) const;

  void
  face_loop_empty(dealii::MatrixFree<dim, Number> const & matrix_free,
                  VectorType &                            dst,
                  VectorType const &                      src,
                  Range const &                           range) const;

protected:
  /*
   * Adds the diagonal for continuous elements. The cell integrals are evaluated by sum
   * factorization if the element and the constraints allow it, see `CellDiagonal`.
   */
  void
  add_diagonal_continuous(dealii::MatrixFree<dim, Number> const & matrix_free,
                          VectorType &                            diagonal) const;

  void
  cell_loop_diagonal(dealii::MatrixFree<dim, Number> const & matrix_free,
                     VectorType &                            dst,
                     VectorType const &                      src,
                     Range const &                           range) const;

  /*
   * Calculate matrix and diagonal using `dealii::MatrixFreeTools`.
   */
  void
  cell_compute_matrix(IntegratorCell & integrator) const;

  void
  face_compute_matrix(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const;

  void
  boundary_face_compute_matrix(IntegratorFace & integrator_m) const;

  /*
   * Homogeneous boundary face integral in the quadrature points for continuous and discontinuous
   * elements.
   */
  void
  do_homogeneous_boundary_integral(IntegratorFace & integrator_m, unsigned int const face) const;

private:
  void
  cell_based_loop_diagonal(dealii::MatrixFree<dim, Number> const & matrix_free,
                           VectorType &                            dst,
                           VectorType const &                      src,
                           Range const &                           range) const;

  /*
   * Calculate (assemble) block diagonal.
   */
  void
  cell_loop_block_diagonal(dealii::MatrixFree<dim, Number> const & matrix_free,
                           std::vector<LAPACKMatrix> &             matrices,
                           std::vector<LAPACKMatrix> const &       src,
                           Range const &                           range) const;

  void
  face_loop_block_diagonal(dealii::MatrixFree<dim, Number> const & matrix_free,
                           std::vector<LAPACKMatrix> &             matrices,
                           std::vector<LAPACKMatrix> const &       src,
                           Range const &                           range) const;

  void
  boundary_face_loop_block_diagonal(dealii::MatrixFree<dim, Number> const & matrix_free,
                                    std::vector<LAPACKMatrix> &             matrices,
                                    std::vector<LAPACKMatrix> const &       src,
                                    Range const &                           range) const;

  // cell-based variant for computation of both cell and face integrals
  void
  cell_based_loop_block_diagonal(dealii::MatrixFree<dim, Number> const & matrix_free,
                                 std::vector<LAPACKMatrix> &             matrices,
                                 std::vector<LAPACKMatrix> const &       src,
                                 Range const &                           range) const;

  /*
   * Apply inverse block diagonal:
   *
   *  we compute dst = B^{-1} * src
   */
  void
  cell_loop_apply_inverse_block_diagonal_matrix_based(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           range) const;

protected:
  /*
   * Hook for derived operators with couplings beyond the standard cell/flux
   * sparsity pattern (e.g., nonlocal Schur-type terms).
   */
  virtual void
  add_additional_sparsity(dealii::DynamicSparsityPattern & dsp) const;

  /*
   * Set up sparse matrix internally for templated matrix type (Trilinos or
   * PETSc matrices)
   */
  template<typename SparseMatrix>
  void
  internal_init_system_matrix(SparseMatrix &                   system_matrix,
                              dealii::DynamicSparsityPattern & dsp,
                              MPI_Comm const &                 mpi_comm) const;

  template<typename SparseMatrix>
  void
  internal_calculate_system_matrix(SparseMatrix & system_matrix) const;

private:
  /*
   * This function sets entries of the DoF-vector corresponding to constraint DoFs to one.
   */
  void
  set_constrained_dofs_to_one(VectorType & vector) const;

protected:
  /*
   * Do we have to evaluate (boundary) face integrals for this operator? For example, operators
   * such as the mass operator only involve cell integrals.
   */
  bool
  evaluate_face_integrals() const;

  /*
   * Returns the data of neighboring cells accessed by the face integrals for the given flags. The
   * loops of dealii::MatrixFree then only exchange this data between processes.
   */
  typename dealii::MatrixFree<dim, Number>::DataAccessOnFaces
  get_data_access_on_faces(dealii::EvaluationFlags::EvaluationFlags const flags) const;

private:
  /*
   * Compute patch matrices, see compute_patch_matrices().
   */
  template<typename PatchNumber>
  void
  compute_patch_matrices_impl(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<PatchNumber>> &                    patch_matrices) const;

  template<typename SparseMatrix, typename PatchNumber>
  void
  internal_compute_patch_matrices(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<PatchNumber>> &                    patch_matrices) const;

  /*
   * Data structure containing all operator-specific data.
   */
  OperatorBaseData data;

  /*
   * Multigrid level: 0 <= level <= max_level. If the operator is not used as a multigrid
   * level operator, this variable takes a value of dealii::numbers::invalid_unsigned_int.
   */
  unsigned int level;

  /*
   * Vector of matrices for block-diagonal preconditioners.
   */
  mutable std::vector<LAPACKMatrix> matrices;

  unsigned int n_mpi_processes;

  // sparse matrices for matrix-based vmult
  mutable bool system_matrix_based_been_initialized;

#ifdef DEAL_II_WITH_TRILINOS
  mutable dealii::TrilinosWrappers::SparseMatrix system_matrix_trilinos;
#endif

#ifdef DEAL_II_WITH_PETSC
  mutable dealii::PETScWrappers::MPI::SparseMatrix system_matrix_petsc;

  // PETSc vector objects to avoid re-allocation in every vmult() operation
  mutable Vec petsc_vector_src;
  mutable Vec petsc_vector_dst;
#endif
};

} // namespace ExaDG

#endif /* EXADG_OPERATORS_OPERATOR_BASE_H_ */
