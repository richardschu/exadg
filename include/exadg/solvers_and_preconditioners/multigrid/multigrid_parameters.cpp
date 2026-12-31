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

// deal.II
#include <deal.II/base/exceptions.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>

namespace ExaDG
{
bool
MultigridData::involves_h_transfer() const
{
  if(type != MultigridType::pMG and type != MultigridType::cpMG and type != MultigridType::pcMG and
     type != MultigridType::cMG)
  {
    return true;
  }
  else
  {
    return false;
  }
}

bool
MultigridData::involves_c_transfer() const
{
  if(type == MultigridType::hMG or type == MultigridType::pMG or type == MultigridType::hpMG or
     type == MultigridType::phMG)
  {
    return false;
  }
  else
  {
    return true;
  }
}

bool
MultigridData::involves_p_transfer() const
{
  if(type != MultigridType::hMG and type != MultigridType::hcMG and type != MultigridType::chMG and
     type != MultigridType::cMG)
  {
    return true;
  }
  else
  {
    return false;
  }
}

void
MultigridData::check_device(bool const          is_dg,
                            bool const          create_coarse_triangulations,
                            std::string const & parameter,
                            bool const          is_hdiv) const
{
  std::string const hint = " Use " + parameter + " = CPU for other settings.";

  AssertThrow(not(involves_h_transfer()) or create_coarse_triangulations,
              dealii::ExcMessage("Multigrid on the GPU needs global coarsening "
                                 "(GridData::create_coarse_triangulations)." +
                                 hint));

  bool const is_krylov_smoother = smoother_data.smoother == MultigridSmoother::GMRES or
                                  smoother_data.smoother == MultigridSmoother::CG;

  if(smoother_data.preconditioner == PreconditionerSmoother::PointJacobi or
     (smoother_data.preconditioner == PreconditionerSmoother::None and is_krylov_smoother))
    return;

  AssertThrow(not(is_hdiv) or
                (smoother_data.preconditioner == PreconditionerSmoother::VertexPatch and
                 smoother_data.vertex_patch.solver == VertexPatchSolver::Direct),
              dealii::ExcMessage("The smoothers on the GPU are only implemented with point Jacobi "
                                 "or vertex patches with VertexPatchSolver::Direct for H(div) "
                                 "elements." +
                                 hint));

  AssertThrow((is_dg or is_hdiv) and not(involves_c_transfer()),
              dealii::ExcMessage("The smoothers on the GPU are only implemented with point Jacobi "
                                 "for continuous elements, also if they are only used on coarser "
                                 "multigrid levels (c-transfer)." +
                                 hint));

  AssertThrow(smoother_data.preconditioner != PreconditionerSmoother::None,
              dealii::ExcMessage("The Chebyshev and Jacobi smoothers need a preconditioner."));

  AssertThrow(smoother_data.preconditioner != PreconditionerSmoother::VertexPatch or
                ((smoother_data.vertex_patch.solver == VertexPatchSolver::Direct or
                  (smoother_data.vertex_patch.solver == VertexPatchSolver::Woodbury and
                   smoother_data.vertex_patch.woodbury_inner_iterations == 0)) and
                 (smoother_data.vertex_patch.combination == VertexPatchCombination::Additive or
                  smoother_data.vertex_patch.ordering == VertexPatchOrdering::Hash)),
              dealii::ExcMessage("Vertex patches are only implemented on the GPU for "
                                 "VertexPatchSolver::Direct, or Woodbury without inner "
                                 "iterations, and VertexPatchOrdering::Hash." +
                                 hint));
}

void
AMGData::print(dealii::ConditionalOStream const & pcout) const
{
  print_parameter(pcout, "    AMG type", amg_type);

  if(amg_type == AMGType::ML)
  {
#ifdef DEAL_II_WITH_TRILINOS
    print_parameter(pcout, "    Smoother sweeps", ml_data.smoother_sweeps);
    print_parameter(pcout, "    Number of cycles", ml_data.n_cycles);
    print_parameter(pcout, "    Smoother type", ml_data.smoother_type);
#endif
  }
  else if(amg_type == AMGType::BoomerAMG)
  {
#ifdef DEAL_II_WITH_PETSC
    print_parameter(pcout, "    Smoother sweeps", boomer_data.n_sweeps_coarse);
    print_parameter(pcout, "    Number of cycles", boomer_data.max_iter);
    print_parameter(pcout, "    Smoother type down", boomer_data.relaxation_type_down);
    print_parameter(pcout, "    Smoother type up", boomer_data.relaxation_type_up);
    print_parameter(pcout, "    Smoother type coarse", boomer_data.relaxation_type_coarse);
#endif
  }
  else
  {
    AssertThrow(false, dealii::ExcNotImplemented());
  }
}

void
SmootherData::print(dealii::ConditionalOStream const & pcout) const
{
  print_parameter(pcout, "Smoother", smoother);
  print_parameter(pcout, "Preconditioner smoother", preconditioner);
  print_parameter(pcout, "Iterations smoother", iterations);

  if(smoother == MultigridSmoother::Jacobi)
  {
    print_parameter(pcout, "Relaxation factor", relaxation_factor);
  }

  if(smoother == MultigridSmoother::Chebyshev)
  {
    print_parameter(pcout, "Smoothing range", smoothing_range);
    print_parameter(pcout, "Iterations eigenvalue estimation", iterations_eigenvalue_estimation);
  }

  if(preconditioner == PreconditionerSmoother::VertexPatch)
  {
    vertex_patch.print(pcout);
  }
}

void
VertexPatchMultigridData::print(dealii::ConditionalOStream const & pcout) const
{
  print_parameter(pcout, "Patch multigrid p-sequence", p_sequence);
  if(smoother != VertexPatchMultigridSmoother::Chebyshev)
    print_parameter(pcout, "Patch multigrid smoother", smoother);
  if(smoother == VertexPatchMultigridSmoother::Jacobi or
     smoother == VertexPatchMultigridSmoother::BlockJacobi)
    print_parameter(pcout, "Patch multigrid relaxation factor", relaxation_factor);
  if(smoother == VertexPatchMultigridSmoother::BlockJacobi or
     smoother == VertexPatchMultigridSmoother::BlockGMRES)
    print_parameter(pcout, "Patch multigrid cell blocks", cell_blocks);
  if(coarse_correction != VertexPatchCoarseCorrection::Galerkin)
    print_parameter(pcout, "Patch multigrid coarse correction", coarse_correction);
  print_parameter(pcout, "Patch multigrid smoother iterations", smoother_iterations);
  print_parameter(pcout, "Patch multigrid smoothing range", smoothing_range);
  print_parameter(pcout,
                  "Patch multigrid iterations eigenvalue estimation",
                  iterations_eigenvalue_estimation);
  print_parameter(pcout, "Patch multigrid divergence-free correction", divergence_free_correction);
  print_parameter(pcout, "Patch multigrid coarse solver", coarse_solver);
  if(coarse_solver != VertexPatchCoarseSolver::Direct)
    coarse_solver_data.print(pcout);
}

void
VertexPatchData::print(dealii::ConditionalOStream const & pcout) const
{
  if(combination != VertexPatchCombination::Additive)
  {
    print_parameter(pcout, "Vertex patch combination", combination);
    print_parameter(pcout, "Vertex patch ordering", ordering);
  }

  print_parameter(pcout, "Vertex patch solver", solver);

  if(solver == VertexPatchSolver::Direct and lu_precision != VertexPatchLUPrecision::Auto)
    print_parameter(pcout, "Vertex patch LU precision", lu_precision);

  if(solver == VertexPatchSolver::Woodbury)
  {
    print_parameter(pcout, "Vertex patch Woodbury inner iterations", woodbury_inner_iterations);
    if(woodbury_inner_iterations > 0)
      print_parameter(pcout, "Vertex patch Woodbury relative tolerance", solver_data.rel_tol);
  }

  if(solver == VertexPatchSolver::CG or solver == VertexPatchSolver::GMRES)
  {
    print_parameter(pcout, "Vertex patch preconditioner", preconditioner);
    solver_data.print(pcout);
    if(divergence_free_correction != VertexPatchDivergenceFreeCorrection::None)
      print_parameter(pcout, "Vertex patch divergence-free correction", divergence_free_correction);
  }

  if(solver == VertexPatchSolver::Multigrid)
    print_parameter(pcout, "Patch multigrid cycles", multigrid.n_cycles);

  if(solver == VertexPatchSolver::Multigrid or
     preconditioner == VertexPatchSolverPreconditioner::Multigrid)
    multigrid.print(pcout);
}

void
CoarseGridData::print(dealii::ConditionalOStream const & pcout) const
{
  print_parameter(pcout, "Coarse grid solver", solver);

  if(solver == MultigridCoarseGridSolver::Direct)
  {
    if(direct_solver != MultigridCoarseGridDirectSolver::AmesosKLU)
      print_parameter(pcout, "Coarse grid direct solver", direct_solver);
    return;
  }

  print_parameter(pcout, "Coarse grid preconditioner", preconditioner);

  solver_data.print(pcout);

  if(solver == MultigridCoarseGridSolver::AMG or
     preconditioner == MultigridCoarseGridPreconditioner::AMG)
  {
    amg_data.print(pcout);
  }
}

void
MultigridData::print(dealii::ConditionalOStream const & pcout) const
{
  print_parameter(pcout, "Multigrid type", type);

  if(involves_p_transfer())
  {
    print_parameter(pcout, "p-sequence", p_sequence);
    if(coarse_degree != 1)
      print_parameter(pcout, "Coarse degree", coarse_degree);
  }

  print_parameter(pcout, "Min degree matrix-free", min_degree_matrix_free);

  smoother_data.print(pcout);

  coarse_problem.print(pcout);
}

} // namespace ExaDG
