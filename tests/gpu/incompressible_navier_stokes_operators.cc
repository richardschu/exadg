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
 * Compares the operators on the device with the ones on the CPU for all formulations and types of
 * boundary conditions, see incompressible_navier_stokes.h.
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

  for(unsigned int degree = 2; degree <= (dim == 2 ? Parameters::max_degree_device : 4); ++degree)
  {
    Configuration config;
    config.degree = degree;
    test_operators<dim>("Laplace formulation", config, pcout);
    config.formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;
    config.separate_penalty_step    = true;
    test_operators<dim>("divergence formulation", config, pcout);
  }
  {
    Configuration config;
    config.formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;
    config.variable_viscosity       = true;
    test_operators<dim, float>("variable viscosity", config, pcout);
    test_operators<dim>("variable viscosity", config, pcout);
    config.penalty_formulation   = PenaltyTermDivergenceFormulation::NotSymmetrized;
    config.continuity_components = ContinuityPenaltyComponents::All;
    test_operators<dim>("not symmetrized, all components", config, pcout);
  }
  {
    Configuration config;
    config.variable_viscosity     = true;
    config.use_continuity_penalty = false;
    test_operators<dim>("Laplace formulation, variable viscosity, divergence penalty",
                        config,
                        pcout);
    config.use_continuity_penalty = true;
    config.use_divergence_penalty = false;
    test_operators<dim>("Laplace formulation, variable viscosity, continuity penalty",
                        config,
                        pcout);
  }

  for(auto const formulation : {FormulationConvectiveTerm::DivergenceFormulation,
                                FormulationConvectiveTerm::ConvectiveFormulation})
    for(auto const treatment :
        {TreatmentOfConvectiveTerm::Implicit, TreatmentOfConvectiveTerm::LinearlyImplicit})
    {
      std::string const name =
        (treatment == TreatmentOfConvectiveTerm::Implicit ? "implicit " : "linearly implicit ") +
        std::string("convective term, ") +
        (formulation == FormulationConvectiveTerm::DivergenceFormulation ?
           "divergence formulation" :
           "convective formulation");

      Configuration config;
      config.treatment_of_convective_term = treatment;
      config.formulation_convective_term  = formulation;
      config.solver_momentum              = LinearSolver::GMRES;
      for(unsigned int degree = 2; degree <= (dim == 2 ? Parameters::max_degree_device : 3);
          ++degree)
      {
        config.degree = degree;
        test_operators<dim>(name, config, pcout);
      }

      config.degree                     = 3;
      config.formulation_viscous_term   = FormulationViscousTerm::DivergenceFormulation;
      config.quadrature                 = QuadratureRuleLinearization::Overintegration32k;
      config.exact_linearization_upwind = treatment == TreatmentOfConvectiveTerm::Implicit;
      config.use_outflow_bc             = true;
      config.type_dirichlet_bc          = TypeDirichletBCs::Direct;
      test_operators<dim>(name + ", over-integration", config, pcout);
      test_operators<dim, float>(name + ", over-integration", config, pcout);

      config.quadrature         = QuadratureRuleLinearization::Standard;
      config.variable_viscosity = true;
      test_operators<dim>(name + ", variable viscosity", config, pcout);
    }
}

/**
 * Simplices and meshes with several types of cells.
 */
template<int dim>
void
run_general_cells(ElementType const element_type)
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  pcout << dim << "D, " << (element_type == ElementType::Simplex ? "simplices:" : "mixed mesh:")
        << std::endl;

  Configuration config;
  config.element_type = element_type;
  for(unsigned int degree = 2; degree <= Parameters::max_degree_device_general; ++degree)
  {
    config.degree                   = degree;
    config.formulation_viscous_term = FormulationViscousTerm::LaplaceFormulation;
    config.variable_viscosity       = false;
    test_operators<dim>("Laplace formulation", config, pcout);
    config.formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;
    config.separate_penalty_step    = true;
    test_operators<dim>("divergence formulation", config, pcout);
    config.separate_penalty_step = false;
    config.variable_viscosity    = true;
    test_operators<dim>("variable viscosity", config, pcout);
  }

  config.degree = 2;
  test_operators<dim, float>("variable viscosity", config, pcout);
  config.formulation_viscous_term = FormulationViscousTerm::LaplaceFormulation;
  test_operators<dim>("Laplace formulation, variable viscosity", config, pcout);
  config.formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;
  config.penalty_formulation      = PenaltyTermDivergenceFormulation::NotSymmetrized;
  config.continuity_components    = ContinuityPenaltyComponents::All;
  test_operators<dim>("not symmetrized, all components", config, pcout);
  // The CPU does not support the divergence penalty without continuity penalty for these cells.
  config.use_divergence_penalty = false;
  test_operators<dim>("continuity penalty", config, pcout);
  config.use_divergence_penalty = true;

  config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
  config.solver_momentum              = LinearSolver::GMRES;
  for(auto const formulation : {FormulationConvectiveTerm::DivergenceFormulation,
                                FormulationConvectiveTerm::ConvectiveFormulation})
    for(bool const variable_viscosity : {false, true})
    {
      config.formulation_convective_term = formulation;
      config.variable_viscosity          = variable_viscosity;
      test_operators<dim>(std::string("implicit convective term, ") +
                            (formulation == FormulationConvectiveTerm::DivergenceFormulation ?
                               "divergence formulation" :
                               "convective formulation") +
                            (variable_viscosity ? ", variable viscosity" : ""),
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

    for(auto const element_type : {ExaDG::ElementType::Simplex, ExaDG::ElementType::Mixed})
    {
      ExaDG::run_general_cells<2>(element_type);
      ExaDG::run_general_cells<3>(element_type);
    }
  }
  catch(std::exception const & exception)
  {
    std::cerr << exception.what() << std::endl;
    return 1;
  }

  return 0;
}
