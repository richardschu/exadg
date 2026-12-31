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

// Test SparseDirectMUMPSFloat for an unsymmetric finite difference matrix, whose entries change
// twice after the first factorization. The last process has no rows.

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/petsc_sparse_matrix.h>
#include <deal.II/lac/sparsity_tools.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/sparse_direct_mumps_float.h>

// C/C++
#include <cmath>
#include <iostream>
#include <vector>

namespace ExaDG
{
template<typename Number>
void
test(dealii::ConditionalOStream & pcout)
{
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  MPI_Comm const     comm    = MPI_COMM_WORLD;
  unsigned int const n_ranks = dealii::Utilities::MPI::n_mpi_processes(comm);
  unsigned int const rank    = dealii::Utilities::MPI::this_mpi_process(comm);

  unsigned int const n      = 40;
  unsigned int const n_dofs = n * n;

  unsigned int const n_ranks_with_rows = std::max(1U, n_ranks - 1);
  dealii::IndexSet   owned(n_dofs);
  if(rank < n_ranks_with_rows)
    owned.add_range(n_dofs * rank / n_ranks_with_rows, n_dofs * (rank + 1) / n_ranks_with_rows);

  // calls function(row, column, value) for all entries of the owned rows
  auto const for_each_entry = [&](double const velocity, auto const & function) {
    for(unsigned int const row : owned)
    {
      unsigned int const i = row % n, j = row / n;
      function(row, row, 4.0 + 1.0 / n);
      if(i > 0)
        function(row, row - 1, -1.0 - velocity);
      if(i + 1 < n)
        function(row, row + 1, -1.0 + velocity);
      if(j > 0)
        function(row, row - n, -1.0);
      if(j + 1 < n)
        function(row, row + n, -1.0);
    }
  };

  dealii::DynamicSparsityPattern dsp(n_dofs, n_dofs, owned);
  for_each_entry(0.5,
                 [&](unsigned int const i, unsigned int const j, double const) { dsp.add(i, j); });

  std::vector<VectorType> solutions(3, VectorType(owned, comm)), src(solutions);
  VectorType              dst(owned, comm);
  for(unsigned int k = 0; k < solutions.size(); ++k)
    for(unsigned int const i : owned)
      solutions[k](i) = std::sin(0.01 * (k + 1) * i);

  SparseDirectMUMPSFloat solver;
  for(double const velocity : {0.5, 0.2, 0.9})
  {
    // The solver must not depend on any object of PETSc after the factorization.
    {
      dealii::PETScWrappers::MPI::SparseMatrix matrix;
      matrix.reinit(owned, owned, dsp, comm);
      for_each_entry(velocity, [&](unsigned int const i, unsigned int const j, double const value) {
        matrix.set(i, j, value);
      });
      matrix.compress(dealii::VectorOperation::insert);

      solver.factorize(matrix);

      dealii::PETScWrappers::MPI::Vector petsc_solution(owned, comm), petsc_src(owned, comm);
      for(unsigned int k = 0; k < solutions.size(); ++k)
      {
        for(unsigned int const i : owned)
          petsc_solution(i) = solutions[k](i);
        petsc_solution.compress(dealii::VectorOperation::insert);
        matrix.vmult(petsc_src, petsc_solution);
        for(unsigned int const i : owned)
          src[k](i) = petsc_src(i);
      }
    }

    double max_error = 0.0;
    for(unsigned int k = 0; k < solutions.size(); ++k)
    {
      solver.solve(dst, src[k]);

      dst -= solutions[k];
      max_error = std::max<double>(max_error, dst.l2_norm() / solutions[k].l2_norm());
    }

    // The error has to be small, but not in the range of double precision.
    pcout << "  " << (max_error < 1.0e-4 and max_error > 1.0e-12 ? "OK" : "FAILED") << std::endl;
  }
}
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  try
  {
    pcout << "Vectors in single precision:" << std::endl;
    ExaDG::test<float>(pcout);
    pcout << "Vectors in double precision:" << std::endl;
    ExaDG::test<double>(pcout);
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}
