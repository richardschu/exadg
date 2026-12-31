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
 * Compares the solver for H(div) elements, where the momentum equation and the global mass matrix
 * are solved on the device, with the one on the CPU, see incompressible_navier_stokes.h.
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
run()
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  pcout << dim << "D:" << std::endl;

  Configuration config;
  config.degree                  = dim == 2 ? 3 : 2;
  config.spatial_discretization  = SpatialDiscretization::HDIV;
  config.use_divergence_penalty  = false;
  config.use_continuity_penalty  = false;
  config.preconditioner_momentum = MomentumPreconditioner::PointJacobi;

  test_operators<dim>("H(div)", config, pcout);
  config.formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;
  config.variable_viscosity       = true;
  config.use_divergence_penalty   = true;
  test_operators<dim>("H(div), variable viscosity", config, pcout);
  test_operators<dim, float>("H(div), variable viscosity", config, pcout);

  // matrices of vertex patches
  config.compare_vertex_patches = true;
  config.hanging_nodes          = false;
  test_operators<dim>("H(div), periodic", config, pcout);
  config.periodic = false;
  test_operators<dim>("H(div)", config, pcout);
  test_operators<dim, float>("H(div)", config, pcout);
  config.periodic               = true;
  config.hanging_nodes          = true;
  config.compare_vertex_patches = false;

  config.use_divergence_penalty   = false;
  config.formulation_viscous_term = FormulationViscousTerm::LaplaceFormulation;
  config.variable_viscosity       = false;

  for(auto const scheme : {TemporalDiscretization::BDFDualSplitting,
                           TemporalDiscretization::BDFPressureCorrection,
                           TemporalDiscretization::BDFConsistentSplitting})
  {
    std::string const name =
      std::string("H(div), ") +
      (scheme == TemporalDiscretization::BDFDualSplitting      ? "dual splitting" :
       scheme == TemporalDiscretization::BDFPressureCorrection ? "pressure correction" :
                                                                 "consistent splitting");

    config.temporal_discretization = scheme;
    config.preconditioner_momentum = MomentumPreconditioner::PointJacobi;
    test_solve<dim>(name, config, pcout);

    config.preconditioner_mass = PreconditionerMass::AdditiveSchwarz;
    test_solve<dim>(name + ", Schwarz preconditioner of the mass matrix", config, pcout);
    config.preconditioner_mass = PreconditionerMass::PointJacobi;

    // Global coarsening does not support multigrid levels with discontinuous or H(div) elements
    // and periodic boundaries, also on the CPU.
    config.periodic                = false;
    config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
    test_solve<dim>(name + ", momentum multigrid", config, pcout);
    config.preconditioners_on_cpu = {"Momentum"};
    test_solve<dim>(name + ", momentum multigrid on the CPU", config, pcout);
    config.preconditioners_on_cpu = {};
    config.periodic               = true;

    config.preconditioner_momentum      = MomentumPreconditioner::PointJacobi;
    config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
    config.solver_momentum              = LinearSolver::GMRES;
    test_solve<dim>(name + ", implicit convective term", config, pcout);
    config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Explicit;
    config.solver_momentum              = LinearSolver::CG;
  }

  config.periodic                = false;
  config.temporal_discretization = TemporalDiscretization::BDFCoupledSolution;
  config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
  test_solve<dim>("H(div), coupled solver", config, pcout);
  config.preconditioners_on_cpu = {"Momentum"};
  test_solve<dim>("H(div), coupled solver, momentum multigrid on the CPU", config, pcout);
  config.preconditioners_on_cpu = {};

  // vertex patches, the solutions are only equal up to the tolerance of the nonlinear solver
  config.hanging_nodes           = false;
  config.smoother_momentum       = MultigridSmoother::GMRES;
  config.preconditioner_smoother = PreconditionerSmoother::VertexPatch;
  test_solve<dim>(
    "H(div), coupled solver, vertex patches", config, config, Device::GPU, pcout, 1.0e-6);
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
