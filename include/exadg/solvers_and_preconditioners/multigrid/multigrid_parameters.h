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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_PARAMETERS_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_PARAMETERS_H_

// C/C++
#include <string>
#include <vector>

// deal.II
#include <deal.II/lac/petsc_precondition.h>
#include <deal.II/lac/trilinos_precondition.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/solver_data.h>
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
enum class MultigridType
{
  Undefined,
  hMG,
  chMG,
  hcMG,
  cMG,
  pMG,
  cpMG,
  pcMG,
  hpMG,
  chpMG,
  hcpMG,
  hpcMG,
  phMG,
  cphMG,
  pchMG,
  phcMG
};

enum class PSequenceType
{
  GoToOne,
  DecreaseByOne,
  Bisect,
  BisectConservative,
  Manual
};

enum class MultigridSmoother
{
  Chebyshev,
  GMRES,
  CG,
  Jacobi
};

enum class AMGType
{
  ML,
  BoomerAMG
};

enum class AMGOperatorType
{
  ScalarLaplace,
  VectorLaplace,
  Elasticity
};

enum class MultigridCoarseGridSolver
{
  Chebyshev,
  CG,
  GMRES,
  AMG,
  Direct
};

/*
 * Sparse direct solver of the coarse problem (MultigridCoarseGridSolver::Direct):
 * - AmesosKLU: KLU of Trilinos, all processes send the matrix to one process,
 * - PETScMUMPS: parallel solver MUMPS through PETSc,
 * - PETScMUMPSBLR: as PETScMUMPS with block low-rank compression (1e-4),
 * - MUMPSFloat: as PETScMUMPS with a factorization in single precision, i.e.
 *   half the memory.
 */
enum class MultigridCoarseGridDirectSolver
{
  AmesosKLU,
  PETScMUMPS,
  PETScMUMPSBLR,
  MUMPSFloat
};

enum class MultigridCoarseGridPreconditioner
{
  None,
  PointJacobi,
  BlockJacobi,
  AMG,
  VertexPatch
};

#ifdef DEAL_II_WITH_TRILINOS
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
using TrilinosAMGData = dealii::TrilinosWrappers::PreconditionAMG::AdditionalData;
#  else
// Trilinos >= 17: MueLu instead of ML. Keeps the ML parameters that the MueLu wrapper of deal.II
// does not have, so that the applications do not have to be changed.
struct TrilinosAMGData : public dealii::TrilinosWrappers::PreconditionAMG::AdditionalData
{
  unsigned int                     n_cycles              = 1;
  bool                             higher_order_elements = false; // no MueLu equivalent, unused
  std::vector<std::vector<double>> constant_modes_values;
};
#  endif
#endif

struct AMGData
{
  AMGData()
  {
    amg_type = AMGType::ML;

#ifdef DEAL_II_WITH_TRILINOS
    amg_operator_type       = AMGOperatorType::ScalarLaplace;
    ml_data.smoother_sweeps = 1;
    ml_data.n_cycles        = 1;
    ml_data.smoother_type   = "ILU";
#endif

#ifdef DEAL_II_WITH_PETSC
    boomer_data.n_sweeps_coarse = 1;
    boomer_data.max_iter        = 1;
    boomer_data.relaxation_type_down =
      dealii::PETScWrappers::PreconditionBoomerAMG::AdditionalData::RelaxationType::Chebyshev;
    boomer_data.relaxation_type_up =
      dealii::PETScWrappers::PreconditionBoomerAMG::AdditionalData::RelaxationType::Chebyshev;
    boomer_data.relaxation_type_coarse =
      dealii::PETScWrappers::PreconditionBoomerAMG::AdditionalData::RelaxationType::Chebyshev;
#endif
  };

  void
  print(dealii::ConditionalOStream const & pcout) const;

  AMGType amg_type;

  // Multigrid on the GPU: AMG for the coarse grid problem runs on the GPU if the number of unknowns
  // is larger than this value (only AMGType::ML with MueLu). A smaller problem is faster on the
  // CPU. The other parameters are the same for the CPU and the GPU. The smoother "Chebyshev" is
  // recommended for the GPU, since "ILU" is slow there.
  unsigned int min_unknowns_device = 2000;

#ifdef DEAL_II_WITH_TRILINOS
  AMGOperatorType amg_operator_type;
  TrilinosAMGData ml_data;
#endif

#ifdef DEAL_II_WITH_PETSC
  dealii::PETScWrappers::PreconditionBoomerAMG::AdditionalData boomer_data;
#endif
};

enum class PreconditionerSmoother
{
  None,
  PointJacobi,
  BlockJacobi,
  AdditiveSchwarz,
  VertexPatch
};

/*
 * Solver for the local problems of PreconditionerSmoother::VertexPatch, see
 * VertexPatchPreconditioner. Direct factorizes the patch matrices cut out of
 * the assembled sparse matrix. The other solvers are matrix-free and solve
 * the problems of all patches simultaneously, with separate scalars (step
 * lengths, convergence checks) for each patch.
 */
enum class VertexPatchSolver
{
  Direct,
  CG,
  GMRES,
  Multigrid,
  Woodbury
};

/*
 * Preconditioner of the iterative patch solvers VertexPatchSolver::CG and
 * VertexPatchSolver::GMRES. Multigrid applies one cycle of the patch
 * multigrid method, see VertexPatchMultigridData.
 */
enum class VertexPatchSolverPreconditioner
{
  None,
  PointJacobi,
  BlockJacobi,
  Multigrid
};

/*
 * Number type of the LU factorizations of VertexPatchSolver::Direct. Auto uses
 * the template parameter LUNumber of SchwarzPreconditioner (by default the
 * number type of the operator, and double for the augmented momentum multigrid
 * preconditioner).
 */
enum class VertexPatchLUPrecision
{
  Auto,
  Float,
  Double
};

/*
 * Combination of the vertex patch solutions:
 * - Additive: weighted sum of the solutions of all patches,
 * - Multiplicative: one patch after the other with updated residuals (not
 *   symmetric),
 * - SymmetricMultiplicative: the same followed by the reverse order.
 */
enum class VertexPatchCombination
{
  Additive,
  Multiplicative,
  SymmetricMultiplicative
};

/*
 * Order of the vertex patches for the multiplicative combinations: Hash does
 * not consider the operator, Downwind follows the velocity of the convective
 * term, see Schwarz::PatchColoring.
 */
enum class VertexPatchOrdering
{
  Hash,
  Downwind
};

/*
 * Coarse-level solver of the patch multigrid method. The coarse level holds
 * one continuous linear degree of freedom per patch and vector component,
 * i.e., the coarse problems are block diagonal with one block of size
 * n_components per patch. Direct inverts these blocks, CG and GMRES are
 * preconditioned by point Jacobi.
 */
enum class VertexPatchCoarseSolver
{
  Direct,
  CG,
  GMRES
};

/*
 * Correction of the iterative patch solvers in the divergence-free subspace of
 * the discontinuous patch space (2d quadrilaterals, vector-valued operators):
 * D = C (C^T A C)^{-1} C^T with the curls C of continuous stream functions on
 * each patch, see Schwarz::DivergenceFreeLevel, and the discontinuous patch
 * operator A. With the V-cycle of the patch multigrid method or the Krylov
 * solver V, Multiplicative applies D, V, D one after the other on the
 * residual (symmetric for symmetric A and V), Additive applies V + D.
 */
enum class VertexPatchDivergenceFreeCorrection
{
  None,
  Multiplicative,
  Additive
};

/*
 * Smoother of the patch multigrid method:
 * - Chebyshev: point Jacobi, one eigenvalue estimate for all patches,
 * - ChebyshevPatchwise: point Jacobi, one eigenvalue estimate per patch,
 * - Jacobi: damped point Jacobi,
 * - GMRES: preconditioned by point Jacobi, separately on each patch,
 * - BlockJacobi, BlockGMRES: the same with the inverse cell blocks of the
 *   operator on the discontinuous level, and Chebyshev on all other levels.
 */
enum class VertexPatchMultigridSmoother
{
  Chebyshev,
  ChebyshevPatchwise,
  Jacobi,
  GMRES,
  BlockJacobi,
  BlockGMRES
};

/*
 * Inverse cell blocks of VertexPatchSolverPreconditioner::BlockJacobi and of
 * the patch multigrid smoothers BlockJacobi and BlockGMRES: the block diagonal
 * preconditioner of the operator, or dense inverses of the blocks cut out of
 * the assembled operator.
 */
enum class VertexPatchCellBlocks
{
  Operator,
  DenseInverse
};

/*
 * Coarse correction c of the patch multigrid method: Galerkin adds c,
 * MinimalResidual adds w c with the weight w that minimizes the residual on
 * each patch (nonlinear), None only smooths on the discontinuous level.
 */
enum class VertexPatchCoarseCorrection
{
  Galerkin,
  MinimalResidual,
  None
};

/*
 * Patch multigrid method (cp-multigrid on each patch): the discontinuous
 * patch space of degree k, the continuous patch spaces of degrees
 * k, k_1, ..., 1 (p-sequence) with zero values on the patch boundary, and a
 * coarse solver on degree 1. The operators on the continuous levels are the
 * Galerkin operators of the discontinuous patch operator.
 */
struct VertexPatchMultigridData
{
  VertexPatchMultigridData()
    : p_sequence(PSequenceType::Bisect),
      smoother(VertexPatchMultigridSmoother::Chebyshev),
      smoother_iterations(2),
      relaxation_factor(1.0),
      cell_blocks(VertexPatchCellBlocks::DenseInverse),
      coarse_correction(VertexPatchCoarseCorrection::Galerkin),
      smoothing_range(20),
      iterations_eigenvalue_estimation(20),
      coarse_solver(VertexPatchCoarseSolver::Direct),
      coarse_solver_data(SolverData(100, 1.e-12, 1.e-6)),
      divergence_free_correction(VertexPatchDivergenceFreeCorrection::None),
      n_cycles(1)
  {
  }

  void
  print(dealii::ConditionalOStream const & pcout) const;

  PSequenceType p_sequence;

  /*
   * Whether one cycle is a linear operation.
   */
  bool
  is_linear() const
  {
    return smoother != VertexPatchMultigridSmoother::GMRES and
           smoother != VertexPatchMultigridSmoother::BlockGMRES and
           coarse_correction != VertexPatchCoarseCorrection::MinimalResidual;
  }

  VertexPatchMultigridSmoother smoother;

  // Chebyshev degree, number of Jacobi steps or GMRES iterations
  unsigned int smoother_iterations;

  // only for the smoothers Jacobi and BlockJacobi
  double relaxation_factor;

  // only for the smoothers BlockJacobi and BlockGMRES
  VertexPatchCellBlocks cell_blocks;

  VertexPatchCoarseCorrection coarse_correction;

  double smoothing_range;

  unsigned int iterations_eigenvalue_estimation;

  VertexPatchCoarseSolver coarse_solver;

  // only for VertexPatchCoarseSolver::CG and VertexPatchCoarseSolver::GMRES
  // (GMRES does not restart, max_krylov_size is ignored)
  SolverData coarse_solver_data;

  VertexPatchDivergenceFreeCorrection divergence_free_correction;

  // number of cycles for VertexPatchSolver::Multigrid
  unsigned int n_cycles;
};

struct VertexPatchData
{
  VertexPatchData()
    : combination(VertexPatchCombination::Additive),
      ordering(VertexPatchOrdering::Hash),
      solver(VertexPatchSolver::Direct),
      lu_precision(VertexPatchLUPrecision::Auto),
      woodbury_inner_iterations(0),
      woodbury_compress_traces(true),
      woodbury_share_cell_factors(true),
      woodbury_cache_unweighted_traces(true),
      preconditioner(VertexPatchSolverPreconditioner::PointJacobi),
      cell_blocks(VertexPatchCellBlocks::DenseInverse),
      solver_data(SolverData(100, 1.e-12, 1.e-2)),
      divergence_free_correction(VertexPatchDivergenceFreeCorrection::None),
      print_timings(false)
  {
  }

  void
  print(dealii::ConditionalOStream const & pcout) const;

  VertexPatchCombination combination;

  // not for VertexPatchCombination::Additive
  VertexPatchOrdering ordering;

  VertexPatchSolver solver;

  // only for VertexPatchSolver::Direct
  VertexPatchLUPrecision lu_precision;

  // only for VertexPatchSolver::Woodbury: 0 = single Woodbury apply,
  // > 0 = max inner local patch GMRES iterations preconditioned by Woodbury
  unsigned int woodbury_inner_iterations;

  // ablation toggles for VertexPatchSolver::Woodbury (all true by default):
  // compress exterior pressure traces, share cell-diagonal LU factors across
  // overlapping stars, and reuse unweighted trace bases across updates
  bool woodbury_compress_traces;
  bool woodbury_share_cell_factors;
  bool woodbury_cache_unweighted_traces;

  // only for VertexPatchSolver::CG and VertexPatchSolver::GMRES
  VertexPatchSolverPreconditioner preconditioner;

  // only for VertexPatchSolverPreconditioner::BlockJacobi
  VertexPatchCellBlocks cell_blocks;

  // maximum number of iterations and tolerances of each patch, only for
  // VertexPatchSolver::CG and VertexPatchSolver::GMRES (GMRES does not
  // restart, max_krylov_size is ignored)
  SolverData solver_data;

  // correction around the solvers VertexPatchSolver::CG and
  // VertexPatchSolver::GMRES, VertexPatchMultigridData has its own one
  VertexPatchDivergenceFreeCorrection divergence_free_correction;

  // for VertexPatchSolver::Multigrid and
  // VertexPatchSolverPreconditioner::Multigrid
  VertexPatchMultigridData multigrid;

  // optional diagnostic wall-time breakdown printed at destruction
  bool print_timings;
};

struct SmootherData
{
  SmootherData()
    : smoother(MultigridSmoother::Chebyshev),
      preconditioner(PreconditionerSmoother::PointJacobi),
      iterations(5),
      relaxation_factor(0.8),
      smoothing_range(20),
      iterations_eigenvalue_estimation(20)
  {
  }

  void
  print(dealii::ConditionalOStream const & pcout) const;

  // Type of smoother
  MultigridSmoother smoother;

  // Preconditioner used for smoother
  PreconditionerSmoother preconditioner;

  // Number of iterations
  unsigned int iterations;

  // damping/relaxation factor for Jacobi smoother
  double relaxation_factor;

  // Chebyshev smoother: sets the smoothing range (range of eigenvalues to be smoothed)
  double smoothing_range;

  // Chebyshev smoother: number of CG iterations for estimation of eigenvalues
  unsigned int iterations_eigenvalue_estimation;

  // only for PreconditionerSmoother::VertexPatch
  VertexPatchData vertex_patch;
};

struct CoarseGridData
{
  CoarseGridData()
    : solver(MultigridCoarseGridSolver::Chebyshev),
      direct_solver(MultigridCoarseGridDirectSolver::AmesosKLU),
      preconditioner(MultigridCoarseGridPreconditioner::PointJacobi),
      solver_data(SolverData(1e4, 1.e-12, 1.e-3)),
      amg_data(AMGData())
  {
  }

  void
  print(dealii::ConditionalOStream const & pcout) const;

  // Coarse grid solver
  MultigridCoarseGridSolver solver;

  // Direct solver backend for MultigridCoarseGridSolver::Direct
  MultigridCoarseGridDirectSolver direct_solver;

  // Coarse grid preconditioner
  MultigridCoarseGridPreconditioner preconditioner;

  // Solver data for coarse grid solver
  SolverData solver_data;

  // Configuration of AMG settings
  AMGData amg_data;
};


struct MultigridData
{
  MultigridData()
    : type(MultigridType::hMG),
      p_sequence(PSequenceType::Bisect),
      coarse_degree(1),
      min_degree_matrix_free(1),
      smoother_data(SmootherData()),
      coarse_problem(CoarseGridData())
  {
  }

  void
  print(dealii::ConditionalOStream const & pcout) const;

  bool
  involves_h_transfer() const;

  bool
  involves_c_transfer() const;

  bool
  involves_p_transfer() const;

  /*
   * Aborts if these settings are not implemented on the GPU, see
   * Portable::Multigrid. `is_dg` states whether the elements of the operator
   * are discontinuous, `is_hdiv` whether they are H(div) elements, and
   * `parameter` is the name of the parameter that moves the multigrid method to
   * the CPU.
   */
  void
  check_device(bool const          is_dg,
               bool const          create_coarse_triangulations,
               std::string const & parameter,
               bool const          is_hdiv = false) const;

  // Multigrid type: p-MG vs. h-MG
  MultigridType type;

  // Sequence of polynomial degrees during p-multigrid
  PSequenceType p_sequence;

  // Minimum (coarse) polynomial degree of the p-multigrid sequence
  unsigned int coarse_degree;

  // Use matrix-free implementation for `degrees >= min_degree_matrix_free`, e.g. if
  // `min_degree_matrix_free = 2`, multigrid will use a matrix-based implementation for `degree = 1`
  // only. The default case is `min_degree_matrix_free = 1`, i.e. a matrix-free implementation is
  // used on all multigrid levels. When AMG is used as coarse-grid solver/preconditioner, a
  // matrix-based implementation is used for AMG independently of this parameter.
  unsigned int min_degree_matrix_free;

  // Smoother data
  SmootherData smoother_data;

  // Coarse grid problem
  CoarseGridData coarse_problem;

  // Multigrid on the GPU: Levels with fewer unknowns run on the CPU, since the time per level is
  // limited by the latency of the GPU for small problems. The finest level always runs on the GPU.
  unsigned int min_unknowns_device = 50000;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_MULTIGRID_MULTIGRID_PARAMETERS_H_ */
