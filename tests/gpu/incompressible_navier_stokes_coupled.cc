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
 * Compares the solutions of the consistent splitting scheme and the coupled solver on the device
 * with the ones on the CPU, see incompressible_navier_stokes.h.
 */

// ExaDG
#include "incompressible_navier_stokes.h"

namespace ExaDG
{
namespace
{
using namespace IncNS;

/**
 * Coupled solver, whose block preconditioners use multigrid on the device.
 */
template<int dim>
void
test_coupled_solver(dealii::ConditionalOStream & pcout)
{
  std::string const name = "coupled solver";

  Configuration config;
  config.degree                  = dim == 2 ? 3 : 2;
  config.temporal_discretization = TemporalDiscretization::BDFCoupledSolution;
  config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
  test_solve<dim>(name, config, pcout);

  config.penalty_terms_in_preconditioner = true;
  test_solve<dim>(name + ", penalty terms in the preconditioner", config, pcout);
  config.penalty_terms_in_preconditioner = false;

  config.iterative_pressure_block = true;
  test_solve<dim>(name + ", iterative solution of the pressure block", config, pcout);
  config.moving_mesh = true;
  test_solve<dim>(name + ", moving mesh", config, pcout);
  config.moving_mesh              = false;
  config.iterative_pressure_block = false;

  config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
  config.multigrid_operator_type      = MultigridOperatorType::ReactionConvectionDiffusion;
  config.smoother_momentum            = MultigridSmoother::Jacobi;
  test_solve<dim>(name + ", implicit convective term", config, pcout);
}

/**
 * Consistent splitting scheme, which uses the same solvers as the other splitting schemes.
 */
template<int dim>
void
test_consistent_splitting(dealii::ConditionalOStream & pcout)
{
  std::string const name = "consistent splitting";

  Configuration config;
  config.degree                  = dim == 2 ? 3 : 2;
  config.temporal_discretization = TemporalDiscretization::BDFConsistentSplitting;
  test_solve<dim>(name, config, pcout);

  config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
  config.moving_mesh             = true;
  test_solve<dim>(name + ", momentum multigrid, moving mesh", config, pcout);
  config.moving_mesh = false;

  config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
  config.solver_momentum              = LinearSolver::FGMRES;
  test_solve<dim>(name + ", implicit convective term", config, pcout);
}

template<int dim>
void
run()
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  pcout << dim << "D:" << std::endl;

  test_consistent_splitting<dim>(pcout);
  test_coupled_solver<dim>(pcout);
}

} // namespace
} // namespace ExaDG

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  try
  {
    ExaDG::run<2>();
    ExaDG::run<3>();
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}
