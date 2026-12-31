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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PRECONDITIONER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PRECONDITIONER_H_

// C/C++
#include <cmath>
#include <iostream>
#include <memory>
#include <string>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_coloring.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_hdiv_condensed.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_solvers.h>

namespace ExaDG
{
/*
 * Schwarz preconditioner on the patches of a Schwarz::PatchLayout (cell patches
 * or vertex patches). VertexPatchCombination::Additive:
 *
 *   P^{-1} = W (sum_patches R_P^T A_P^{-1} R_P) W,
 *
 * where R_P restricts to the degrees of freedom of the cells of patch P,
 * A_P = R_P A R_P^T is the operator restricted to the patch (i.e., with
 * homogeneous Dirichlet conditions on the patch boundary), and
 * W = diag(1 / sqrt(m_i)) with the number m_i of patches containing degree of
 * freedom i (symmetric weighting). For discontinuous elements, m_i is the
 * number of patches containing a cell, see Schwarz::PatchLayout::n_copies.
 * For H(div) conforming elements and discontinuous elements on mixed meshes,
 * W = (max_i m_i)^{-1/2} I, since weights that differ between the cells would
 * destroy the zero divergence of the patch solutions.
 *
 * VertexPatchCombination::Multiplicative starts from x = 0 and computes
 *
 *   x <- x + sum_{P in color c} R_P^T A_P^{-1} R_P (src - A x)
 *
 * for all colors c, see Schwarz::PatchColoring, which is the same as treating
 * one patch after the other. SymmetricMultiplicative continues with the colors
 * in reverse order and is symmetric for symmetric operators and patch solvers.
 * Each color needs one application of the operator and, for the matrix-free
 * patch solvers, the solution of the problems of all patches. With
 * VertexPatchOrdering::Downwind, the colors follow the velocity of the
 * convective term and are recomputed in each update().
 *
 * The patch problems are solved by one of the solvers of VertexPatchSolver:
 *
 * - VertexPatchSolver::Direct, see Schwarz::PatchSolverDenseLU, uses only the
 *   generic interface of the operator and its DoFHandler, i.e., it works for
 *   any dimension, number of components, and finite element (discontinuous
 *   or continuous), on active meshes and on multigrid levels. The LU
 *   factorizations use the number type LUNumber.
 *
 * - The matrix-free solvers (discontinuous elements on conforming meshes of
 *   hypercubes or simplices without periodic faces; VertexPatchSolver::
 *   Multigrid and VertexPatchSolverPreconditioner::Multigrid for nodal
 *   elements, on simplices up to degree 3) solve the problems of all
 *   patches at once in the number type of
 *   the operator, see Schwarz::PatchSolverKrylov (VertexPatchSolver::CG,
 *   VertexPatchSolver::GMRES) and Schwarz::PatchSolverMultigrid
 *   (VertexPatchSolver::Multigrid). Krylov methods make the preconditioner
 *   nonlinear unless the patch problems are solved accurately, so the outer
 *   solver should be flexible.
 *
 * In parallel, a patch is treated by the process that owns its degree of
 * freedom of the patch element, see Schwarz::PatchLayout. The values of
 * degrees of freedom of ghost cells are communicated. This requires the
 * ghost layer to contain all cells that share a vertex with a locally owned
 * cell, which is the case for deal.II's distributed triangulations.
 *
 * At destruction, the preconditioner prints the number of applications, for
 * the multiplicative combinations the average number of color steps per
 * application, and for iterative patch solvers the average of the maximum
 * number of patch iterations (per application or color step).
 */
template<typename Operator, typename LUNumber = typename Operator::value_type>
class SchwarzPreconditioner : public PreconditionerBase<typename Operator::value_type>
{
public:
  typedef typename Operator::value_type                      Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  static unsigned int const dim = Operator::dimension;

  SchwarzPreconditioner(Operator const &         underlying_operator_in,
                        bool const               initialize,
                        Schwarz::PatchType const patch_type,
                        VertexPatchData const &  data,
                        std::string const &      name_in)
    : underlying_operator(underlying_operator_in),
      mpi_comm(underlying_operator_in.get_matrix_free()
                 .get_dof_handler(underlying_operator_in.get_dof_index())
                 .get_mpi_communicator()),
      n_dofs_cached(underlying_operator_in.m()),
      combination(data.combination),
      ordering(data.ordering),
      print_timings(data.print_timings),
      name(name_in)
  {
    bool const direct   = (data.solver == VertexPatchSolver::Direct);
    bool const woodbury = (data.solver == VertexPatchSolver::Woodbury);

    layout.reinit(underlying_operator.get_matrix_free(),
                  underlying_operator.get_dof_index(),
                  patch_type,
                  not direct and not woodbury /* copies for the matrix-free solvers */);

    if(direct)
    {
      patch_dofs.reinit(layout);
      if(data.lu_precision == VertexPatchLUPrecision::Double)
      {
        patch_solver =
          std::make_unique<Schwarz::PatchSolverDenseLU<Operator, double>>(underlying_operator,
                                                                          patch_dofs);
      }
      else if(data.lu_precision == VertexPatchLUPrecision::Float)
      {
        patch_solver =
          std::make_unique<Schwarz::PatchSolverDenseLU<Operator, float>>(underlying_operator,
                                                                         patch_dofs);
      }
      else
      {
        patch_solver =
          std::make_unique<Schwarz::PatchSolverDenseLU<Operator, LUNumber>>(underlying_operator,
                                                                            patch_dofs);
      }
    }
    else if(woodbury)
    {
      auto const & fe = underlying_operator.get_matrix_free()
                          .get_dof_handler(underlying_operator.get_dof_index())
                          .get_fe();
      if(fe.conforming_space == dealii::FiniteElementData<dim>::Hdiv)
      {
        if(data.lu_precision == VertexPatchLUPrecision::Float)
        {
          patch_solver = std::make_unique<Schwarz::PatchSolverHDivCondensed<Operator, float>>(
            underlying_operator, layout, data);
        }
        else
        {
          patch_solver = std::make_unique<Schwarz::PatchSolverHDivCondensed<Operator, double>>(
            underlying_operator, layout, data);
        }
      }
      else
      {
        patch_solver = std::make_unique<Schwarz::PatchSolverWoodbury<Operator>>(underlying_operator,
                                                                                layout,
                                                                                data);
      }
    }
    else if(data.solver == VertexPatchSolver::Multigrid)
    {
      patch_solver = std::make_unique<Schwarz::PatchSolverMultigrid<Operator>>(underlying_operator,
                                                                               layout,
                                                                               data.multigrid);
    }
    else
    {
      patch_solver =
        std::make_unique<Schwarz::PatchSolverKrylov<Operator>>(underlying_operator, layout, data);
    }

    if(combination == VertexPatchCombination::Additive)
    {
      setup_weights();
      underlying_operator.initialize_dof_vector(weighted_src);
    }
    else
    {
      coloring.reinit(layout, underlying_operator.get_patch_conflict_hops());
      if(ordering == VertexPatchOrdering::Hash)
        coloring.compute_colors();

      underlying_operator.initialize_dof_vector(residual);
      underlying_operator.initialize_dof_vector(correction);
    }

    if(initialize)
      this->update();
  }

  ~SchwarzPreconditioner()
  {
    if(n_applications > 0)
    {
      dealii::ConditionalOStream pcout(std::cout,
                                       dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
      pcout << name << " (" << n_dofs_cached << " dofs): " << n_applications << " applications";
      if(combination != VertexPatchCombination::Additive)
        pcout << ", average of color steps " << double(n_patch_solves) / double(n_applications);
      if(patch_solver->is_iterative())
        pcout << ", average of max patch iterations "
              << double(n_patch_iterations) / double(n_patch_solves);
      pcout << std::endl;

      if(print_timings)
      {
        patch_solver->print_timings(pcout, mpi_comm);
        if(combination != VertexPatchCombination::Additive)
        {
          double const t_matvec = dealii::Utilities::MPI::max(time_color_matvec, mpi_comm);
          pcout << "  Schwarz color residual matvec: " << t_matvec << " s" << std::endl;
        }
      }
    }
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    AssertThrow(not this->update_needed,
                dealii::ExcMessage(name + " can not be applied because it needs to be updated."));

    if(combination == VertexPatchCombination::Additive)
      apply_additive(dst, src);
    else
      apply_multiplicative(dst, src);

    ++n_applications;
  }

  /*
   * Recomputes the data of the patch problems (e.g., factorizes the patch
   * matrices) and the downwind order of the patches. Call this function after
   * the operator has changed.
   */
  void
  update() final
  {
    patch_solver->update();

    if(combination != VertexPatchCombination::Additive and
       ordering == VertexPatchOrdering::Downwind)
      update_downwind_colors();

    this->update_needed = false;
  }

private:
  void
  apply_additive(VectorType & dst, VectorType const & src) const
  {
    weighted_src = src;
    weighted_src.scale(weights);

    n_patch_iterations += patch_solver->solve(dst, weighted_src);
    ++n_patch_solves;

    dst.scale(weights);
  }

  void
  apply_multiplicative(VectorType & dst, VectorType const & src) const
  {
    unsigned int const n_colors = coloring.get_n_colors();

    solve_color(dst, src, 0);

    for(unsigned int color = 1; color < n_colors; ++color)
      add_color_correction(dst, src, color);

    if(combination == VertexPatchCombination::SymmetricMultiplicative)
      for(unsigned int color = n_colors - 1; color > 0; --color)
        add_color_correction(dst, src, color - 1);
  }

  void
  add_color_correction(VectorType & dst, VectorType const & src, unsigned int const color) const
  {
    if(print_timings)
    {
      dealii::Timer timer;
      underlying_operator.vmult(residual, dst);
      residual.sadd(-1.0, 1.0, src);
      time_color_matvec += timer.wall_time();
    }
    else
    {
      underlying_operator.vmult(residual, dst);
      residual.sadd(-1.0, 1.0, src);
    }

    solve_color(correction, residual, color);
    dst += correction;
  }

  void
  solve_color(VectorType & dst, VectorType const & src, unsigned int const color) const
  {
    n_patch_iterations += patch_solver->solve_color(dst, src, coloring.get_colors(), color);
    ++n_patch_solves;
  }

  /*
   * Recomputes the colors with the velocity of the convective term at the
   * vertices of the patches (average over the cells of the patch).
   */
  void
  update_downwind_colors()
  {
    std::vector<dealii::Tensor<1, dim>> const cell_velocity =
      underlying_operator.get_transport_velocity_at_vertices();

    // velocity components and number of cells of each patch
    unsigned int const  n_values = dim + 1;
    std::vector<double> sums(layout.reduction.n_local_patches() * n_values, 0.0);
    for(unsigned int i = 0; i < layout.cell_patch.size(); ++i)
    {
      if(layout.cell_patch[i] != dealii::numbers::invalid_unsigned_int)
      {
        for(unsigned int d = 0; d < dim; ++d)
          sums[layout.cell_patch[i] * n_values + d] += cell_velocity[i][d];
        sums[layout.cell_patch[i] * n_values + dim] += 1.0;
      }
    }
    layout.reduction.sum(sums, n_values);

    std::vector<dealii::Tensor<1, dim>> velocity(layout.patch_partitioner->locally_owned_size());
    for(unsigned int p = 0; p < velocity.size(); ++p)
      for(unsigned int d = 0; d < dim; ++d)
        velocity[p][d] = sums[p * n_values + d] / sums[p * n_values + dim];

    // The tolerance ignores couplings almost perpendicular to the velocity,
    // whose sign depends on round-off in single precision.
    coloring.compute_downwind_colors(velocity, 1.e-4);
  }

  /*
   * W = diag(1 / sqrt(m_i)) with the number m_i of patches containing degree
   * of freedom i, and W = (max_i m_i)^{-1/2} I for H(div) conforming elements.
   */
  void
  setup_weights()
  {
    underlying_operator.initialize_dof_vector(weights);

    if(layout.is_dg)
    {
      weights = Number(1.0 / std::sqrt(double(layout.n_copies)));
      return;
    }

    if(patch_dofs.partitioner == nullptr)
      patch_dofs.reinit(layout);

    // continuous elements: count the patches of each degree of freedom
    VectorType multiplicity(patch_dofs.partitioner);
    for(auto const & indices : patch_dofs.local_indices)
      for(unsigned int const i : indices)
        multiplicity.local_element(i) += 1.0;
    multiplicity.compress(dealii::VectorOperation::add);

    // H(div) elements: a constant weight keeps the correction a sum of patch
    // corrections, so that divergence-free patch corrections give a
    // divergence-free correction, which grad-div robustness requires.
    bool const constant_weight = underlying_operator.get_matrix_free()
                                   .get_dof_handler(underlying_operator.get_dof_index())
                                   .get_fe()
                                   .conforming_space == dealii::FiniteElementData<dim>::Hdiv;
    Number const m_max = constant_weight ? multiplicity.linfty_norm() : Number(0.0);

    for(unsigned int i = 0; i < weights.locally_owned_size(); ++i)
    {
      Number const m = multiplicity.local_element(i);
      weights.local_element(i) =
        (m > 0.0) ? Number(1.0 / std::sqrt(constant_weight ? m_max : m)) : Number(0.0);
    }
  }

  Operator const &                underlying_operator;
  MPI_Comm const                  mpi_comm;
  dealii::types::global_dof_index n_dofs_cached;

  VertexPatchCombination const combination;
  VertexPatchOrdering const    ordering;
  bool const                   print_timings;

  std::string const name;

  Schwarz::PatchLayout<dim, Number> layout;

  // degrees of freedom of the patches, only for VertexPatchSolver::Direct
  Schwarz::PatchDoFs<dim, Number> patch_dofs;

  std::unique_ptr<Schwarz::PatchSolverBase<Operator>> patch_solver;

  // only for VertexPatchCombination::Additive
  VectorType         weights;
  mutable VectorType weighted_src;

  // only for the multiplicative combinations
  Schwarz::PatchColoring<dim> coloring;
  mutable VectorType          residual, correction;

  mutable unsigned int       n_applications     = 0;
  mutable unsigned long long n_patch_solves     = 0;
  mutable unsigned long long n_patch_iterations = 0;
  mutable double             time_color_matvec  = 0.0;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PRECONDITIONER_H_ */
