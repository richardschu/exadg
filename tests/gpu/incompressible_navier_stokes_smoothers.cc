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
 * Compares the solutions of the coupled solver on the device with the ones on the CPU, see
 * incompressible_navier_stokes.h, for the smoothers of the multigrid preconditioner of the velocity
 * block: Krylov methods and Schwarz methods on cells and vertex patches.
 */

// ExaDG
#include "incompressible_navier_stokes.h"

namespace ExaDG
{
namespace
{
using namespace IncNS;

template<int dim>
void
test_smoothers(dealii::ConditionalOStream & pcout)
{
  Configuration config;
  config.degree                       = 2;
  config.temporal_discretization      = TemporalDiscretization::BDFCoupledSolution;
  config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
  config.multigrid_operator_type      = MultigridOperatorType::ReactionConvectionDiffusion;
  config.preconditioner_momentum      = MomentumPreconditioner::Multigrid;

  // In 3D, the reference solution uses point Jacobi, since vertex patches are expensive on the CPU.
  // The solution does not depend on the smoother up to the tolerances of the solvers.
  auto const test = [&](std::string const & name) {
    Configuration config_reference = config;
    if(dim == 3)
      config_reference.preconditioner_smoother = PreconditionerSmoother::PointJacobi;
    test_solve<dim>(name, config_reference, config, Device::GPU, pcout, dim == 2 ? 1.0e-8 : 1.0e-7);
  };

  config.smoother_momentum = MultigridSmoother::GMRES;
  test("GMRES, point Jacobi");

  if(dim == 2)
  {
    config.preconditioner_smoother = PreconditionerSmoother::None;
    test("GMRES");

    config.preconditioner_smoother = PreconditionerSmoother::BlockJacobi;
    test("GMRES, block Jacobi");
  }

  config.preconditioner_smoother = PreconditionerSmoother::VertexPatch;
  test("GMRES, vertex patches, periodic mesh");

  config.periodic = false;
  test("GMRES, vertex patches");

  if(dim == 2)
  {
    config.moving_mesh = true;
    test("GMRES, vertex patches, moving mesh");
    config.moving_mesh = false;

    config.smoother_momentum = MultigridSmoother::Jacobi;
    config.patch_combination = VertexPatchCombination::Multiplicative;
    test("Richardson, multiplicative vertex patches");
    config.patch_combination = VertexPatchCombination::Additive;
  }

  config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Explicit;
  config.multigrid_operator_type      = MultigridOperatorType::ReactionDiffusion;
  config.smoother_momentum            = MultigridSmoother::Chebyshev;
  test("Chebyshev, vertex patches");

  config.smoother_momentum = MultigridSmoother::CG;
  test("CG, vertex patches");

  config.element_type = ElementType::Simplex;
  test("CG, vertex patches, simplices");

  config.element_type            = ElementType::Mixed;
  config.preconditioner_smoother = PreconditionerSmoother::BlockJacobi;
  test("CG, block Jacobi, mixed mesh");
}

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  try
  {
    pcout << "2D:" << std::endl;
    ExaDG::test_smoothers<2>(pcout);
    pcout << "3D:" << std::endl;
    ExaDG::test_smoothers<3>(pcout);
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}
