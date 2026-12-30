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
 * Compares the solutions of the dual splitting and the pressure-correction scheme on the device
 * with the ones on the CPU, including moving meshes, variable viscosity, and the case without
 * pressure boundaries, see incompressible_navier_stokes.h.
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

  for(auto const scheme :
      {TemporalDiscretization::BDFDualSplitting, TemporalDiscretization::BDFPressureCorrection})
  {
    std::string const name =
      scheme == TemporalDiscretization::BDFDualSplitting ? "dual splitting" : "pressure correction";

    Configuration config;
    config.degree                  = dim == 2 ? 3 : 2;
    config.temporal_discretization = scheme;
    test_solve<dim>(name, config, pcout);

    config.separate_penalty_step = true;
    test_solve<dim>(name + ", separate penalty step", config, pcout);
    config.preconditioners_on_cpu = {""};
    test_solve<dim>(name + ", preconditioners on the CPU", config, pcout);
    // settings that are not related to the splitting scheme
    bool const test_all = scheme == TemporalDiscretization::BDFDualSplitting;

    config.preconditioners_on_cpu = {"Projection", "Momentum"};
    if(test_all)
      test_solve<dim>(name + ", two preconditioners on the CPU", config, pcout);
    config.preconditioners_on_cpu = {};
    config.separate_penalty_step  = false;

    config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
    test_solve<dim>(name + ", momentum multigrid", config, pcout);
    config.smoother_momentum = MultigridSmoother::Jacobi;
    if(test_all)
      test_solve<dim>(name + ", momentum multigrid, Jacobi smoother", config, pcout);
    config.smoother_momentum      = MultigridSmoother::Chebyshev;
    config.preconditioners_on_cpu = {"Momentum"};
    if(test_all)
      test_solve<dim>(name + ", momentum multigrid on the CPU", config, pcout);
    config.preconditioners_on_cpu  = {};
    config.preconditioner_momentum = MomentumPreconditioner::InverseMassMatrix;

    config.amg_coarse_solver = true;
    if(test_all)
      test_solve<dim>(name + ", algebraic multigrid as coarse grid solver", config, pcout);
    config.only_dirichlet = true;
    test_solve<dim>(name + ", algebraic multigrid as coarse grid solver, no pressure boundary",
                    config,
                    pcout);
    config.only_dirichlet    = false;
    config.amg_coarse_solver = false;

    config.separate_penalty_step      = true;
    config.mixed_precision_projection = MixedPrecision::None;
    config.mixed_precision_momentum   = MixedPrecision::None;
    if(test_all)
      test_solve<dim>(name + ", double precision", config, pcout);
    config.mixed_precision_projection = MixedPrecision::Automatic;
    config.mixed_precision_momentum   = MixedPrecision::Automatic;

    config.preconditioner_pressure   = PreconditionerPressurePoisson::PointJacobi;
    config.preconditioner_projection = PreconditionerProjection::PointJacobi;
    config.preconditioner_momentum   = MomentumPreconditioner::PointJacobi;
    test_solve<dim>(name + ", point Jacobi", config, pcout);
    config.separate_penalty_step = false;

    config.preconditioner_pressure   = PreconditionerPressurePoisson::Multigrid;
    config.preconditioner_projection = PreconditionerProjection::InverseMassMatrix;
    config.preconditioner_momentum   = MomentumPreconditioner::InverseMassMatrix;
    config.formulation_viscous_term  = FormulationViscousTerm::DivergenceFormulation;
    config.variable_viscosity        = true;
    test_solve<dim>(name + ", variable viscosity", config, pcout);
    config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
    test_solve<dim>(name + ", variable viscosity, momentum multigrid", config, pcout);
    config.preconditioner_momentum = MomentumPreconditioner::InverseMassMatrix;
    config.variable_viscosity      = false;

    config.only_dirichlet = true;
    test_solve<dim>(name + ", no pressure boundary", config, pcout);
    config.only_dirichlet = false;

    config.use_continuity_penalty = false;
    config.separate_penalty_step  = true;
    test_solve<dim>(name + ", divergence penalty only", config, pcout);
    config.separate_penalty_step  = false;
    config.use_continuity_penalty = true;

    config.moving_mesh = true;
    test_solve<dim>(name + ", moving mesh", config, pcout);
    config.separate_penalty_step = true;
    test_solve<dim>(name + ", moving mesh, separate penalty step", config, pcout);
    config.separate_penalty_step   = false;
    config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
    test_solve<dim>(name + ", moving mesh, momentum multigrid", config, pcout);
    config.preconditioner_momentum = MomentumPreconditioner::InverseMassMatrix;
    config.moving_mesh             = false;

    {
      Configuration config;
      config.degree                       = dim == 2 ? 3 : 2;
      config.temporal_discretization      = scheme;
      config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
      config.solver_momentum              = LinearSolver::GMRES;
      config.quadrature                   = QuadratureRuleLinearization::Overintegration32k;
      test_solve<dim>(name + ", implicit convective term", config, pcout);

      config.variable_viscosity = true;
      config.implicit_viscosity = true;
      config.quadrature         = QuadratureRuleLinearization::Standard;
      test_solve<dim>(name + ", implicit convective term and viscosity", config, pcout);
      config.variable_viscosity = false;
      config.implicit_viscosity = false;

      config.solver_momentum         = LinearSolver::FGMRES;
      config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
      test_solve<dim>(name + ", implicit convective term, multigrid", config, pcout);
      config.multigrid_operator_type = MultigridOperatorType::ReactionConvectionDiffusion;
      config.smoother_momentum       = MultigridSmoother::Jacobi;
      test_solve<dim>(name + ", implicit convective term, multigrid with convective term",
                      config,
                      pcout);

      config.treatment_of_convective_term = TreatmentOfConvectiveTerm::LinearlyImplicit;
      test_solve<dim>(name + ", linearly implicit convective term", config, pcout);
      config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
      config.moving_mesh                  = true;
      test_solve<dim>(name + ", implicit convective term, moving mesh", config, pcout);
    }

    config.element_type = ElementType::Simplex;
    test_solve<dim>(name + ", simplices", config, pcout);

    config.preconditioner_momentum = MomentumPreconditioner::PointJacobi;
    config.variable_viscosity      = true;
    if(test_all)
      test_solve<dim>(name + ", simplices, variable viscosity, point Jacobi", config, pcout);

    config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
    test_solve<dim>(name + ", simplices, variable viscosity, momentum multigrid", config, pcout);

    config.element_type = ElementType::Mixed;
    test_solve<dim>(name + ", mixed mesh, variable viscosity, momentum multigrid", config, pcout);

    config.preconditioner_momentum = MomentumPreconditioner::InverseMassMatrix;
    config.variable_viscosity      = false;
    test_solve<dim>(name + ", mixed mesh", config, pcout);

    config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
    config.amg_coarse_solver       = true;
    if(test_all)
      test_solve<dim>(name + ", mixed mesh, algebraic multigrid as coarse grid solver",
                      config,
                      pcout);
  }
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
