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
 * Smoothers (VertexPatchMultigridSmoother) and coarse corrections
 * (VertexPatchCoarseCorrection) of the patch multigrid method compared with
 * the dense LU patch solves (VertexPatchSolver::Direct), for a
 * convection-diffusion operator and for the viscous term plus grad-div term
 * with the divergence-free correction. Printed per variant: the remaining
 * difference to the LU result after a fixed number of cycles and the average
 * reduction per cycle. The block smoothers are checked to give the same
 * result with both types of cell blocks (VertexPatchCellBlocks).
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
check_variants(Operator const &                          op,
               VertexPatchDivergenceFreeCorrection const correction,
               dealii::ConditionalOStream const &        pcout)
{
  typedef typename Operator::value_type                      Number;
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;
  typedef VertexPatchMultigridSmoother                       Smoother;

  unsigned int const n_cycles = 5;

  VectorType src, reference, dst, dst_operator;
  op.initialize_dof_vector(src);
  op.initialize_dof_vector(reference);
  op.initialize_dof_vector(dst);
  op.initialize_dof_vector(dst_operator);
  fill_random(src, 3 * dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) + 1);

  VertexPatchPreconditioner<Operator> direct(op, true, VertexPatchData());
  direct.vmult(reference, src);

  for(Smoother const smoother : {Smoother::Chebyshev,
                                 Smoother::ChebyshevPatchwise,
                                 Smoother::Jacobi,
                                 Smoother::GMRES,
                                 Smoother::BlockJacobi,
                                 Smoother::BlockGMRES})
    for(VertexPatchCoarseCorrection const coarse_correction :
        {VertexPatchCoarseCorrection::Galerkin,
         VertexPatchCoarseCorrection::MinimalResidual,
         VertexPatchCoarseCorrection::None})
    {
      VertexPatchData data;
      data.solver                               = VertexPatchSolver::Multigrid;
      data.multigrid.n_cycles                   = n_cycles;
      data.multigrid.smoother                   = smoother;
      data.multigrid.relaxation_factor          = 0.7;
      data.multigrid.coarse_correction          = coarse_correction;
      data.multigrid.divergence_free_correction = correction;

      VertexPatchPreconditioner<Operator> multigrid(op, true, data);
      multigrid.vmult(dst, src);

      double const difference = relative_difference(dst, reference);
      pcout << "    " << Utilities::enum_to_string(smoother) << ", "
            << Utilities::enum_to_string(coarse_correction) << ": difference " << std::scientific
            << std::setprecision(1) << difference << ", reduction per cycle " << std::fixed
            << std::setprecision(2) << std::pow(difference, 1.0 / n_cycles) << std::defaultfloat
            << std::setprecision(6) << std::endl;

      if(smoother == Smoother::BlockJacobi or smoother == Smoother::BlockGMRES)
      {
        data.multigrid.cell_blocks = VertexPatchCellBlocks::Operator;
        VertexPatchPreconditioner<Operator> multigrid_operator(op, true, data);
        multigrid_operator.vmult(dst_operator, src);
        pcout << "    cell blocks: " << check(relative_difference(dst_operator, dst), 1e-8)
              << std::endl;
      }
    }
}

template<int dim, typename Number>
void
test(MeshType const mesh_type, unsigned int const degree)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  OperatorBaseData base_data;
  base_data.use_cell_based_face_loops = true;

  unsigned int const invalid = dealii::numbers::invalid_unsigned_int;
  {
    Setup<dim, Number> setup(mesh_type, 1, degree, 1, invalid, true);
    pcout << to_string(mesh_type) << ", convection-diffusion: " << setup.describe() << std::endl;
    auto op = create_convection_diffusion_operator<dim, Number>(setup, base_data);
    check_variants(*op, VertexPatchDivergenceFreeCorrection::None, pcout);
  }
  {
    Setup<dim, Number> setup(mesh_type, 1, degree, dim, invalid, true);
    pcout << to_string(mesh_type) << ", grad-div, gamma = 100: " << setup.describe() << std::endl;
    auto op = create_grad_div_stokes_operator<dim, Number>(setup, 100.0, base_data);
    check_variants(*op, VertexPatchDivergenceFreeCorrection::Multiplicative, pcout);
  }
}

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

    test<2, double>(MeshType::Cartesian, 3);
    test<2, double>(MeshType::Deformed, 2);
  }
  catch(std::exception & exc)
  {
    std::cerr << "Exception on processing: " << std::endl << exc.what() << std::endl;
    return 1;
  }

  return 0;
}
