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
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SPARSE_DIRECT_MUMPS_FLOAT_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SPARSE_DIRECT_MUMPS_FLOAT_H_

// C/C++
#include <memory>

// deal.II
#include <deal.II/lac/la_parallel_vector.h>
#ifdef DEAL_II_WITH_PETSC
#  include <deal.II/lac/petsc_sparse_matrix.h>
#endif

namespace ExaDG
{
/**
 * Sparse direct solver MUMPS in single precision, which needs half the memory of the factorization
 * in double precision. This is sufficient as coarse solver of multigrid, which uses single
 * precision anyway. Only available if the library `smumps` was found, see is_available().
 */
class SparseDirectMUMPSFloat
{
public:
  SparseDirectMUMPSFloat();

  ~SparseDirectMUMPSFloat();

  /**
   * Returns whether ExaDG was configured with the single precision version of MUMPS.
   */
  static bool
  is_available();

#ifdef DEAL_II_WITH_PETSC
  /**
   * Factorizes the matrix. The ordering of the first call is used for all later calls, where the
   * matrix needs to have the same sparsity pattern.
   */
  void
  factorize(dealii::PETScWrappers::MPI::SparseMatrix const & matrix);
#endif

  /**
   * Solves the linear system. The vectors have the same distribution as the rows of the matrix.
   */
  template<typename Number>
  void
  solve(dealii::LinearAlgebra::distributed::Vector<Number> &       dst,
        dealii::LinearAlgebra::distributed::Vector<Number> const & src) const;

private:
  struct Data;

  std::unique_ptr<Data> data;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_SOLVERS_SPARSE_DIRECT_MUMPS_FLOAT_H_ */
