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

// C/C++
#include <algorithm>
#include <limits>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/solvers/sparse_direct_mumps_float.h>

#if defined(EXADG_WITH_SMUMPS) && defined(DEAL_II_WITH_PETSC)
#  define EXADG_USE_SMUMPS
#  include <petscmat.h>
#  include <smumps_c.h>
#endif

namespace ExaDG
{
#ifdef EXADG_USE_SMUMPS

struct SparseDirectMUMPSFloat::Data
{
  // values of the parameter `job` of MUMPS
  enum class Job : int
  {
    Initialize = -1,
    Terminate  = -2,
    Analyze    = 1,
    Factorize  = 2,
    Solve      = 3
  };

  ~Data()
  {
    if(is_initialized)
    {
      mumps.job = static_cast<int>(Job::Terminate);
      smumps_c(&mumps);
    }

    solution_exchange.reinit(0);
    if(mpi_comm != MPI_COMM_NULL)
      dealii::Utilities::MPI::free_communicator(mpi_comm);
  }

  void
  run(Job const job)
  {
    mumps.job = static_cast<int>(job);
    smumps_c(&mumps);
    AssertThrow(mumps.infog[0] >= 0,
                dealii::ExcMessage("MUMPS in single precision failed in job " +
                                   std::to_string(static_cast<int>(job)) +
                                   " with INFOG(1) = " + std::to_string(mumps.infog[0]) +
                                   " and INFOG(2) = " + std::to_string(mumps.infog[1]) + "."));
  }

  // Parameter with the number used in the documentation of MUMPS, which starts with 1.
  void
  set_control(unsigned int const number, int const value)
  {
    mumps.icntl[number - 1] = value;
  }

  SMUMPS_STRUC_C mumps = {};

  bool is_initialized = false;

  // locally owned rows of the matrix
  std::vector<MUMPS_INT> rows, columns;
  std::vector<float>     values;

  dealii::IndexSet owned;

  // Copy of the communicator, since PETSc may free the one of the matrix together with the matrix.
  MPI_Comm mpi_comm = MPI_COMM_NULL;

  // indices and values of the right-hand side and of the solution on this process
  std::vector<MUMPS_INT> rhs_indices, solution_indices;
  std::vector<float>     rhs, solution;

  // The ghost entries are the entries of the solution computed by this process.
  dealii::LinearAlgebra::distributed::Vector<float> solution_exchange;
};

SparseDirectMUMPSFloat::SparseDirectMUMPSFloat() = default;

SparseDirectMUMPSFloat::~SparseDirectMUMPSFloat() = default;

bool
SparseDirectMUMPSFloat::is_available()
{
  return true;
}

void
SparseDirectMUMPSFloat::factorize(dealii::PETScWrappers::MPI::SparseMatrix const & matrix)
{
  bool const is_first_call = data == nullptr;
  if(is_first_call)
  {
    data           = std::make_unique<Data>();
    data->mpi_comm = dealii::Utilities::MPI::duplicate_communicator(matrix.get_mpi_communicator());
    data->owned    = matrix.locally_owned_range_indices();

    AssertThrow(matrix.m() < static_cast<dealii::types::global_dof_index>(
                               std::numeric_limits<MUMPS_INT>::max()),
                dealii::ExcMessage("The matrix is too large for MUMPS."));
  }

  // Copy the locally owned rows. MUMPS uses indices that start with 1.
  data->rows.clear();
  data->columns.clear();
  data->values.clear();
  Mat const petsc_matrix =
    const_cast<dealii::PETScWrappers::MPI::SparseMatrix &>(matrix).petsc_matrix();
  for(dealii::types::global_dof_index const row : data->owned)
  {
    PetscInt            n_columns;
    PetscInt const *    columns;
    PetscScalar const * values;
    PetscErrorCode      ierr = MatGetRow(petsc_matrix, row, &n_columns, &columns, &values);
    AssertThrow(ierr == 0, dealii::ExcMessage("MatGetRow failed."));
    for(PetscInt i = 0; i < n_columns; ++i)
    {
      data->rows.push_back(row + 1);
      data->columns.push_back(columns[i] + 1);
      data->values.push_back(static_cast<float>(values[i]));
    }
    ierr = MatRestoreRow(petsc_matrix, row, &n_columns, &columns, &values);
    AssertThrow(ierr == 0, dealii::ExcMessage("MatRestoreRow failed."));
  }

  SMUMPS_STRUC_C & mumps = data->mumps;
  if(is_first_call)
  {
    mumps.comm_fortran = MPI_Comm_c2f(data->mpi_comm);
    mumps.par          = 1; // process 0 also computes
    mumps.sym          = 0; // unsymmetric matrix
    data->run(Data::Job::Initialize);
    data->is_initialized = true;

    // no output
    for(unsigned int const number : {1, 2, 3})
      data->set_control(number, -1);
    data->set_control(4, 0);

    data->set_control(7, 5);    // nested dissection of METIS
    data->set_control(14, 100); // additional workspace in percent for pivoting
    data->set_control(18, 3);   // distributed matrix
    data->set_control(20, 10);  // distributed right-hand side
    data->set_control(21, 1);   // distributed solution
  }

  mumps.n       = matrix.m();
  mumps.nnz_loc = data->values.size();
  mumps.irn_loc = data->rows.data();
  mumps.jcn_loc = data->columns.data();
  mumps.a_loc   = data->values.data();

  if(is_first_call)
    data->run(Data::Job::Analyze);
  data->run(Data::Job::Factorize);

  // The matrix is not needed for solving.
  data->rows    = {};
  data->columns = {};
  data->values  = {};
  mumps.irn_loc = nullptr;
  mumps.jcn_loc = nullptr;
  mumps.a_loc   = nullptr;

  data->rhs_indices.clear();
  for(dealii::types::global_dof_index const row : data->owned)
    data->rhs_indices.push_back(row + 1);
  data->rhs.resize(data->rhs_indices.size());

  // The distribution of the solution can change with every factorization, and is only known after
  // the first solution.
  data->solution_indices.resize(std::max(1, mumps.info[23 - 1]));
  data->solution.resize(data->solution_indices.size());
  data->solution_exchange.reinit(0);

  mumps.nrhs     = 1;
  mumps.nloc_rhs = data->rhs.size();
  mumps.lrhs_loc = std::max<MUMPS_INT>(1, data->rhs.size());
  mumps.irhs_loc = data->rhs_indices.data();
  mumps.rhs_loc  = data->rhs.data();
  mumps.lsol_loc = data->solution.size();
  mumps.isol_loc = data->solution_indices.data();
  mumps.sol_loc  = data->solution.data();
}

template<typename Number>
void
SparseDirectMUMPSFloat::solve(dealii::LinearAlgebra::distributed::Vector<Number> &       dst,
                              dealii::LinearAlgebra::distributed::Vector<Number> const & src) const
{
  AssertThrow(data != nullptr, dealii::ExcMessage("The matrix has not been factorized."));
  AssertDimension(src.locally_owned_size(), data->rhs.size());

  for(unsigned int i = 0; i < data->rhs.size(); ++i)
    data->rhs[i] = static_cast<float>(src.local_element(i));

  data->run(Data::Job::Solve);

  unsigned int const n_solution = data->mumps.info[23 - 1];

  auto & exchange = data->solution_exchange;
  if(exchange.size() == 0)
  {
    std::vector<dealii::types::global_dof_index> indices(n_solution);
    for(unsigned int i = 0; i < n_solution; ++i)
      indices[i] = data->solution_indices[i] - 1;
    std::sort(indices.begin(), indices.end());

    dealii::IndexSet ghosts(data->owned.size());
    ghosts.add_indices(indices.begin(), indices.end());
    exchange.reinit(data->owned, ghosts, data->mpi_comm);
  }

  // Every entry is computed by one process, i.e. the sum is the solution.
  exchange = 0.0f;
  for(unsigned int i = 0; i < n_solution; ++i)
    exchange(data->solution_indices[i] - 1) = data->solution[i];
  exchange.compress(dealii::VectorOperation::add);

  for(unsigned int i = 0; i < data->rhs.size(); ++i)
    dst.local_element(i) = exchange.local_element(i);
}

#else

struct SparseDirectMUMPSFloat::Data
{
};

SparseDirectMUMPSFloat::SparseDirectMUMPSFloat()
{
  AssertThrow(false,
              dealii::ExcMessage("ExaDG was configured without the single precision version of "
                                 "MUMPS (library smumps), which is installed with PETSc."));
}

SparseDirectMUMPSFloat::~SparseDirectMUMPSFloat() = default;

bool
SparseDirectMUMPSFloat::is_available()
{
  return false;
}

#  ifdef DEAL_II_WITH_PETSC
void
SparseDirectMUMPSFloat::factorize(dealii::PETScWrappers::MPI::SparseMatrix const &)
{
}
#  endif

template<typename Number>
void
SparseDirectMUMPSFloat::solve(dealii::LinearAlgebra::distributed::Vector<Number> &,
                              dealii::LinearAlgebra::distributed::Vector<Number> const &) const
{
}

#endif

template void
SparseDirectMUMPSFloat::solve(dealii::LinearAlgebra::distributed::Vector<float> &,
                              dealii::LinearAlgebra::distributed::Vector<float> const &) const;
template void
SparseDirectMUMPSFloat::solve(dealii::LinearAlgebra::distributed::Vector<double> &,
                              dealii::LinearAlgebra::distributed::Vector<double> const &) const;

} // namespace ExaDG
