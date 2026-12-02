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

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_solvers.h>

namespace ExaDG
{
/*
 * Additive Schwarz preconditioner on the patches of a Schwarz::PatchLayout
 * (cell patches or vertex patches):
 *
 *   P^{-1} = W (sum_patches R_P^T A_P^{-1} R_P) W,
 *
 * where R_P restricts to the degrees of freedom of the cells of patch P,
 * A_P = R_P A R_P^T is the operator restricted to the patch (i.e., with
 * homogeneous Dirichlet conditions on the patch boundary), and
 * W = diag(1 / sqrt(m_i)) with the number m_i of patches containing degree of
 * freedom i (symmetric weighting). For discontinuous elements, m_i is the
 * number of patches containing a cell, see Schwarz::PatchLayout::n_copies.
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
 * At destruction, the preconditioner prints the number of applications and,
 * for iterative patch solvers, the average of the maximum number of patch
 * iterations per application.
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
    : underlying_operator(underlying_operator_in), name(name_in)
  {
    bool const direct = (data.solver == VertexPatchSolver::Direct);

    layout.reinit(underlying_operator.get_matrix_free(),
                  underlying_operator.get_dof_index(),
                  patch_type,
                  not direct /* copies for the matrix-free solvers */);

    if(direct)
    {
      patch_dofs.reinit(layout);
      patch_solver =
        std::make_unique<Schwarz::PatchSolverDenseLU<Operator, LUNumber>>(underlying_operator,
                                                                          patch_dofs);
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

    setup_weights();

    underlying_operator.initialize_dof_vector(weighted_src);

    if(initialize)
      this->update();
  }

  ~SchwarzPreconditioner()
  {
    if(n_applications > 0)
    {
      dealii::ConditionalOStream pcout(std::cout,
                                       dealii::Utilities::MPI::this_mpi_process(
                                         underlying_operator.get_matrix_free()
                                           .get_dof_handler(underlying_operator.get_dof_index())
                                           .get_mpi_communicator()) == 0);
      pcout << name << " (" << underlying_operator.m() << " dofs): " << n_applications
            << " applications";
      if(patch_solver->is_iterative())
        pcout << ", average of max patch iterations "
              << double(n_patch_iterations) / double(n_applications);
      pcout << std::endl;
    }
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    AssertThrow(not this->update_needed,
                dealii::ExcMessage(name + " can not be applied because it needs to be updated."));

    weighted_src = src;
    weighted_src.scale(weights);

    n_patch_iterations += patch_solver->solve(dst, weighted_src);
    ++n_applications;

    dst.scale(weights);
  }

  /*
   * Recomputes the data of the patch problems (e.g., factorizes the patch
   * matrices). Call this function after the operator has changed.
   */
  void
  update() final
  {
    patch_solver->update();
    this->update_needed = false;
  }

private:
  /*
   * W = diag(1 / sqrt(m_i)) with the number m_i of patches containing degree
   * of freedom i.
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

    // continuous elements: count the patches of each degree of freedom
    VectorType multiplicity(patch_dofs.partitioner);
    for(auto const & indices : patch_dofs.local_indices)
      for(unsigned int const i : indices)
        multiplicity.local_element(i) += 1.0;
    multiplicity.compress(dealii::VectorOperation::add);

    for(unsigned int i = 0; i < weights.locally_owned_size(); ++i)
    {
      Number const m           = multiplicity.local_element(i);
      weights.local_element(i) = (m > 0.0) ? Number(1.0 / std::sqrt(m)) : Number(0.0);
    }
  }

  Operator const & underlying_operator;

  std::string const name;

  Schwarz::PatchLayout<dim, Number> layout;

  // degrees of freedom of the patches, only for VertexPatchSolver::Direct
  Schwarz::PatchDoFs<dim, Number> patch_dofs;

  std::unique_ptr<Schwarz::PatchSolverBase<Operator>> patch_solver;

  VectorType         weights;
  mutable VectorType weighted_src;

  mutable unsigned int       n_applications     = 0;
  mutable unsigned long long n_patch_iterations = 0;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_SCHWARZ_PRECONDITIONER_H_ */
