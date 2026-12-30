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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_ALGEBRAIC_MULTIGRID_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_ALGEBRAIC_MULTIGRID_H_

// deal.II
#include <deal.II/base/config.h>

#if defined(DEAL_II_WITH_TRILINOS) && !defined(DEAL_II_TRILINOS_WITH_EPETRA) && \
  defined(DEAL_II_TRILINOS_WITH_TPETRA_MUELU)
#  define EXADG_WITH_PORTABLE_ALGEBRAIC_MULTIGRID

// deal.II
#  include <deal.II/lac/trilinos_sparse_matrix.h>

// Trilinos
#  include <Teuchos_ParameterList.hpp>

// ExaDG
#  include <exadg/matrix_free/portable/group_partitioner.h>
#  include <exadg/matrix_free/portable/vector.h>
#  include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#  include <exadg/solvers_and_preconditioners/solvers/solver_data.h>

// C/C++
#  include <memory>
#  include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Algebraic multigrid on the device (GPU, or CPU if deal.II is not compiled for a GPU) with MueLu.
 * The matrix is assembled on the CPU and copied, while the setup of the levels and the application
 * run on the device in double precision. The matrix on the coarsest level is factorized on the CPU.
 *
 * If several ranks share a device, the matrix contains the rows of all of them, and only one of the
 * ranks works with MueLu.
 */
class AlgebraicMultigrid
{
public:
  AlgebraicMultigrid();

  ~AlgebraicMultigrid();

  /**
   * Copies the matrix and sets up the levels. `near_null_space` contains the values of the locally
   * owned degrees of freedom for every mode. The structure of the matrix is only copied by the
   * first call, i.e. it must not change. If the vectors have a different numbering than the matrix,
   * `new_indices` contains the local row of the matrix for every locally owned entry of a vector.
   */
  void
  initialize(dealii::TrilinosWrappers::SparseMatrix const & matrix,
             Teuchos::ParameterList const &                 parameters,
             std::vector<std::vector<double>> const &       near_null_space,
             unsigned int const                             n_cycles,
             std::vector<unsigned int> const &              new_indices = {});

  /**
   * Applies `n_cycles` cycles with a vanishing initial guess.
   */
  template<typename Number>
  void
  vmult(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const;

  /**
   * Krylov solver on the device with this preconditioner, returns the number of iterations.
   */
  template<typename Number>
  unsigned int
  solve(VectorDevice<Number> &            dst,
        VectorDevice<Number> const &      src,
        MultigridCoarseGridSolver const & solver_type,
        SolverData const &                solver_data) const;

  /**
   * Numbering of the vectors, must only be called after `initialize()`.
   */
  GroupPartitioner const &
  get_group_partitioner() const;

private:
  // hides the types of Trilinos, which take long to compile
  struct Implementation;

  std::unique_ptr<Implementation> implementation;
};

} // namespace Portable
} // namespace ExaDG

#endif

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_ALGEBRAIC_MULTIGRID_H_ */
