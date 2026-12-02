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

/*
 * The inverse block diagonal of an operator (block Jacobi): the matrix-free
 * implementation (elementwise Krylov solvers with tight tolerances, cell
 * based loops) and the matrix-based implementation with separate loops over
 * cells and faces (serial only) give the result of the matrix-based
 * implementation with cell based loops. Laplace (elementwise CG) and
 * convection-diffusion (elementwise GMRES). The additive Schwarz
 * preconditioner on cell patches (dense LU of the cell blocks of the
 * assembled matrix) gives the same result for discontinuous elements, with
 * a double LU exactly and with AdditiveSchwarzPreconditioner (float LU) up
 * to float accuracy.
 */

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/additive_schwarz_preconditioner.h>

#include "vertex_patch_test_utilities.h"

using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

typedef dealii::LinearAlgebra::distributed::Vector<double> VectorType;

struct Variant
{
  std::string      name;
  OperatorBaseData data;
};

std::vector<Variant>
create_variants(Elementwise::Solver const solver)
{
  std::vector<Variant> variants;

  if(dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) == 1)
  {
    Variant variant;
    variant.name                           = "matrix-based, face loops";
    variant.data.use_cell_based_face_loops = false;
    variants.push_back(variant);
  }

  std::vector<std::pair<Elementwise::Preconditioner, std::string>> const preconditioners = {
    {Elementwise::Preconditioner::None, "None"},
    {Elementwise::Preconditioner::PointJacobi, "PointJacobi"},
    {Elementwise::Preconditioner::InverseMassMatrix, "InverseMassMatrix"}};

  for(auto const & [preconditioner, name] : preconditioners)
  {
    Variant variant;
    variant.name = std::string("matrix-free, ") +
                   (solver == Elementwise::Solver::CG ? "CG" : "GMRES") + " + " + name;
    variant.data.use_cell_based_face_loops                           = true;
    variant.data.implement_block_diagonal_preconditioner_matrix_free = true;
    variant.data.solver_block_diagonal                               = solver;
    variant.data.preconditioner_block_diagonal                       = preconditioner;
    variant.data.solver_data_block_diagonal =
      SolverData(1000, 1e-30, 1e-13, LinearSolver::Undefined, 200);
    variants.push_back(variant);
  }

  return variants;
}

template<typename Operator>
void
check_variants(std::function<std::shared_ptr<Operator>(OperatorBaseData const &)> const & create,
               Elementwise::Solver const                                                  solver,
               std::string const &                                                        name,
               dealii::ConditionalOStream const &                                         pcout)
{
  pcout << "  " << name << std::endl;

  unsigned int const rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  OperatorBaseData reference_data;
  reference_data.use_cell_based_face_loops = true;
  auto reference_operator                  = create(reference_data);
  reference_operator->initialize_block_diagonal_preconditioner(true);

  VectorType src, reference, dst;
  reference_operator->initialize_dof_vector(src);
  reference_operator->initialize_dof_vector(reference);
  reference_operator->initialize_dof_vector(dst);
  fill_random(src, 23 * rank + 4);
  reference_operator->apply_inverse_block_diagonal(reference, src);

  for(auto const & variant : create_variants(solver))
  {
    auto op = create(variant.data);
    op->initialize_block_diagonal_preconditioner(true);
    op->apply_inverse_block_diagonal(dst, src);
    dst -= reference;
    pcout << "    " << std::left << std::setw(40) << variant.name << " "
          << check(dst.linfty_norm() / reference.linfty_norm(), 1e-9) << std::endl;
  }

  {
    VertexPatchData data;
    data.solver = VertexPatchSolver::Direct;
    SchwarzPreconditioner<Operator, double> additive_schwarz(
      *reference_operator, true, Schwarz::PatchType::Cell, data, "Additive Schwarz (double LU)");
    additive_schwarz.vmult(dst, src);
    dst -= reference;
    pcout << "    " << std::left << std::setw(40) << "additive Schwarz (cell patches)"
          << " " << check(dst.linfty_norm() / reference.linfty_norm(), 1e-9) << std::endl;
  }

  {
    AdditiveSchwarzPreconditioner<Operator> additive_schwarz(*reference_operator, true);
    additive_schwarz.vmult(dst, src);
    dst -= reference;
    pcout << "    " << std::left << std::setw(40) << "AdditiveSchwarzPreconditioner (float LU)"
          << " " << check(dst.linfty_norm() / reference.linfty_norm(), 1e-4) << std::endl;
  }
}

template<int dim>
void
test(MeshType const mesh_type, unsigned int const n_refinements, unsigned int const degree)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  Setup<dim, double> setup(mesh_type,
                           n_refinements,
                           degree,
                           1,
                           dealii::numbers::invalid_unsigned_int,
                           true /* cell_based_loops */);
  pcout << to_string(mesh_type) << ": " << setup.describe() << std::endl;

  check_variants<Poisson::LaplaceOperator<dim, double, 1>>(
    [&](OperatorBaseData const & data) {
      return create_laplace_operator<dim, double, 1>(setup, data);
    },
    Elementwise::Solver::CG,
    "Laplace",
    pcout);

  check_variants<ConvDiff::CombinedOperator<dim, double>>(
    [&](OperatorBaseData const & data) {
      return create_convection_diffusion_operator<dim, double>(setup, data);
    },
    Elementwise::Solver::GMRES,
    "ConvectionDiffusion",
    pcout);

  pcout << std::endl;
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    test<2>(MeshType::Deformed, 1, 3);
    test<3>(MeshType::Cartesian, 1, 2);
  }
  catch(std::exception & exc)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }
  catch(...)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }

  return 0;
}
