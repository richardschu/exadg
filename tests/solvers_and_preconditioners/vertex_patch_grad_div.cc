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
 * Vertex patch problems of the augmented Lagrangian velocity block A + gamma
 * G (viscous term plus DG grad-div term, viscosity 1) in 2d: the patch
 * multigrid method compared with the dense LU patch solves
 * (VertexPatchSolver::Direct) for growing gamma, on Cartesian, sheared
 * (affine) and deformed (non-affine) meshes, with a Neumann boundary at
 * the largest x coordinate or Dirichlet boundaries only, without and with the
 * divergence-free correction (VertexPatchDivergenceFreeCorrection). Printed
 * per variant:
 * - a fixed number of patch multigrid cycles: the remaining difference to
 *   the LU result and the average reduction per cycle,
 * - patch CG with one multigrid cycle as preconditioner to a relative
 *   tolerance: the check against the LU result; the destructor prints the
 *   patch iterations.
 * The robustness of the patch solvers in gamma is what the test documents.
 * The divergence-free space contains the kernel of the grad-div term on the
 * patches on affine meshes with Dirichlet boundaries only. On patches
 * touching the Neumann boundary, the kernel also contains curls of stream
 * functions that are nonzero on Neumann boundary entities not containing the
 * patch vertex, which are not in the space.
 */

#include "vertex_patch_test_utilities.h"

#include <exadg/solvers_and_preconditioners/preconditioners/vertex_patch_preconditioner.h>
#include <exadg/utilities/enum_utilities.h>

using namespace ExaDG;
using namespace ExaDG::VertexPatchTest;

template<typename VectorType>
double
relative_difference(VectorType const & a, VectorType const & b)
{
  VectorType diff = a;
  diff -= b;
  return dealii::Utilities::MPI::max(diff.linfty_norm() / b.linfty_norm(), MPI_COMM_WORLD);
}

template<typename Operator>
void
check_variants(Operator const & op, dealii::ConditionalOStream const & pcout)
{
  typedef typename Operator::value_type                      Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  unsigned int const n_cycles = 10;
  unsigned int const rank     = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  VectorType src, reference, dst;
  op.initialize_dof_vector(src);
  op.initialize_dof_vector(reference);
  op.initialize_dof_vector(dst);
  fill_random(src, 3 * rank + 1);

  VertexPatchPreconditioner<Operator> direct(op, true, VertexPatchData());
  direct.vmult(reference, src);

  for(VertexPatchDivergenceFreeCorrection const correction :
      {VertexPatchDivergenceFreeCorrection::None,
       VertexPatchDivergenceFreeCorrection::Multiplicative,
       VertexPatchDivergenceFreeCorrection::Additive})
  {
    std::string const name = (correction == VertexPatchDivergenceFreeCorrection::None) ?
                               "Multigrid" :
                               "Multigrid + DF " + Utilities::enum_to_string(correction);

    {
      VertexPatchData data;
      data.solver                               = VertexPatchSolver::Multigrid;
      data.multigrid.n_cycles                   = n_cycles;
      data.multigrid.divergence_free_correction = correction;

      VertexPatchPreconditioner<Operator> multigrid(op, true, data);
      multigrid.vmult(dst, src);

      double const difference = relative_difference(dst, reference);
      pcout << "    " << name << " x " << n_cycles << ": difference " << std::scientific
            << std::setprecision(1) << difference << ", reduction per cycle " << std::fixed
            << std::setprecision(2) << std::pow(difference, 1.0 / n_cycles) << std::defaultfloat
            << std::setprecision(6) << std::endl;
    }

    {
      VertexPatchData data;
      data.solver                               = VertexPatchSolver::CG;
      data.preconditioner                       = VertexPatchSolverPreconditioner::Multigrid;
      data.solver_data                          = SolverData(500, 1e-30, 1e-8);
      data.multigrid.divergence_free_correction = correction;

      VertexPatchPreconditioner<Operator> cg_multigrid(op, true, data);
      cg_multigrid.vmult(dst, src);

      pcout << "    CG + " << name
            << " (1e-8): " << check(relative_difference(dst, reference), 1e-6) << std::endl;
    }
  }
}

template<int dim, typename Number>
void
test(MeshType const mesh_type, unsigned int const n_refinements, unsigned int const degree)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  Setup<dim, Number> setup(mesh_type, n_refinements, degree, dim);

  for(bool const neumann : {true, false})
  {
    pcout << to_string(mesh_type) << (neumann ? ", Neumann at max x" : ", Dirichlet only") << ": "
          << setup.describe() << std::endl;

    for(double const gamma : {0.0, 1.0, 1e2, 1e4, 1e6})
    {
      pcout << "  gamma = " << gamma << std::endl;
      auto op = create_grad_div_stokes_operator<dim, Number>(setup, gamma, {}, neumann);
      check_variants(*op, pcout);
    }

    pcout << std::endl;
  }
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    for(MeshType const mesh_type : {MeshType::Cartesian, MeshType::Sheared, MeshType::Deformed})
    {
      test<2, double>(mesh_type, 1, 2);
      test<2, double>(mesh_type, 1, 3);
    }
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
