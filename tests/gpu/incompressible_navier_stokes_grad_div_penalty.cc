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
 * Compares the grad-div term (GradDivFormulation::Penalty) of the momentum operator, and the
 * coupled solver with this term in the multigrid preconditioner on the device and on the CPU.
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
test_all_operators(dealii::ConditionalOStream & pcout)
{
  Configuration config;
  config.degree               = 2;
  config.grad_div_formulation = GradDivFormulation::Penalty;
  config.grad_div_coefficient = 5.0;

  Configuration const config_laplace = config;
  config.formulation_viscous_term    = FormulationViscousTerm::DivergenceFormulation;

  test_operators<dim>("Laplace formulation", config_laplace, pcout);
  test_operators<dim>("divergence formulation", config, pcout);

  // no divergence and continuity penalty terms in the same operator
  config.use_divergence_penalty = false;
  config.use_continuity_penalty = false;
  test_operators<dim>("only grad-div term", config, pcout);
  config.use_divergence_penalty = true;
  config.use_continuity_penalty = true;

  config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
  test_operators<dim>("implicit convective term", config, pcout);

  config.element_type       = ElementType::Simplex;
  config.variable_viscosity = true;
  test_operators<dim>("simplices, variable viscosity", config, pcout);
  test_operators<dim, float>("simplices, variable viscosity", config, pcout);

  config.element_type = ElementType::Mixed;
  test_operators<dim>("mixed mesh, variable viscosity", config, pcout);

  // The coefficient is multiplied by the viscosity.
  config.element_type                 = ElementType::Simplex;
  config.preconditioner_momentum      = MomentumPreconditioner::PointJacobi;
  config.spatial_discretization       = SpatialDiscretization::HDIV;
  config.use_divergence_penalty       = false;
  config.use_continuity_penalty       = false;
  config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Explicit;
  test_operators<dim>("H(div) elements, simplices, variable viscosity", config, pcout);
}

template<int dim>
void
test_coupled_solver(dealii::ConditionalOStream & pcout)
{
  Configuration config;
  config.degree                       = 2;
  config.temporal_discretization      = TemporalDiscretization::BDFCoupledSolution;
  config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
  config.multigrid_operator_type      = MultigridOperatorType::ReactionConvectionDiffusion;
  config.preconditioner_momentum      = MomentumPreconditioner::Multigrid;
  config.smoother_momentum            = MultigridSmoother::GMRES;
  config.preconditioner_smoother      = PreconditionerSmoother::VertexPatch;
  config.periodic                     = false;
  config.grad_div_coefficient         = 1.0;

  if(dim == 2)
  {
    config.grad_div_formulation = GradDivFormulation::Penalty;
    test_solve<dim>("penalty, vertex patches", config, pcout);

    config.grad_div_formulation = GradDivFormulation::AugmentationPenaltyPreconditioner;
    test_solve<dim>("augmentation, vertex patches", config, pcout);
  }

  config.grad_div_formulation = GradDivFormulation::AugmentationPenaltyPreconditioner;
  config.element_type         = ElementType::Simplex;
  config.variable_viscosity   = true;
  test_solve<dim>("augmentation, vertex patches, simplices, variable viscosity", config, pcout);
}

template<int dim>
void
run()
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  pcout << dim << "D:" << std::endl;

  test_all_operators<dim>(pcout);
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
