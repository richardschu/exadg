/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

// Compares the solutions of the incompressible Navier-Stokes solvers with mixed precision to the
// ones in double precision. The tolerances of the solvers are far below single precision.

// ExaDG
#include "../gpu/incompressible_navier_stokes.h"

namespace ExaDG
{
namespace
{
template<int dim>
void
test(std::string const &          name,
     Configuration const &        config,
     MixedPrecision const         mixed_precision,
     dealii::ConditionalOStream & pcout)
{
  Configuration config_double              = config;
  config_double.mixed_precision_projection = MixedPrecision::None;
  config_double.mixed_precision_momentum   = MixedPrecision::None;
  config_double.mixed_precision_coupled    = MixedPrecision::None;

  Configuration config_mixed = config_double;
  if(mixed_precision == MixedPrecision::IterativeRefinement)
    config_mixed.mixed_precision_projection = mixed_precision;
  config_mixed.mixed_precision_momentum = mixed_precision;
  if(mixed_precision == MixedPrecision::KrylovBasis)
    config_mixed.mixed_precision_coupled = mixed_precision;

  test_solve<dim>(name, config_double, config_mixed, Device::CPU, pcout);
}

template<int dim>
void
run()
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0);

  Configuration config_default;
  config_default.degree = dim == 2 ? 3 : 2;

  pcout << "Iterative refinement, " << dim << "D:" << std::endl;
  {
    auto const test_refinement = [&](std::string const & name, Configuration const & config) {
      test<dim>(name, config, MixedPrecision::IterativeRefinement, pcout);
    };

    Configuration config = config_default;
    test_refinement("dual splitting", config);
    config.temporal_discretization = TemporalDiscretization::BDFPressureCorrection;
    test_refinement("pressure correction", config);
    config.temporal_discretization = TemporalDiscretization::BDFConsistentSplitting;
    test_refinement("consistent splitting", config);

    // preconditioners in double precision
    config                           = config_default;
    config.preconditioner_projection = PreconditionerProjection::PointJacobi;
    config.preconditioner_momentum   = MomentumPreconditioner::PointJacobi;
    test_refinement("point Jacobi", config);
    config.preconditioner_projection = PreconditionerProjection::None;
    config.preconditioner_momentum   = MomentumPreconditioner::Multigrid;
    test_refinement("no preconditioner and multigrid", config);

    // convective term
    config                              = config_default;
    config.solver_momentum              = LinearSolver::GMRES;
    config.treatment_of_convective_term = TreatmentOfConvectiveTerm::LinearlyImplicit;
    test_refinement("linearly implicit convective term", config);
    config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
    config.quadrature                   = QuadratureRuleLinearization::Overintegration32k;
    test_refinement("implicit convective term", config);
    config.moving_mesh = true;
    test_refinement("implicit convective term, moving mesh", config);

    // coefficients and geometry that change in every time step
    config                          = config_default;
    config.formulation_viscous_term = FormulationViscousTerm::DivergenceFormulation;
    config.variable_viscosity       = true;
    test_refinement("variable viscosity", config);
    config.implicit_viscosity = true;
    test_refinement("implicit variable viscosity", config);
    config             = config_default;
    config.moving_mesh = true;
    test_refinement("moving mesh", config);

    config              = config_default;
    config.element_type = ElementType::Simplex;
    test_refinement("simplices", config);
    config.element_type = ElementType::Mixed;
    test_refinement("mixed mesh", config);
  }

  pcout << "Krylov basis in single precision, " << dim << "D:" << std::endl;
  {
    auto const test_basis = [&](std::string const & name, Configuration const & config) {
      test<dim>(name, config, MixedPrecision::KrylovBasis, pcout);
    };

    Configuration config                = config_default;
    config.treatment_of_convective_term = TreatmentOfConvectiveTerm::Implicit;
    config.solver_momentum              = LinearSolver::GMRES;
    test_basis("GMRES", config);
    config.solver_momentum         = LinearSolver::FGMRES;
    config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
    test_basis("FGMRES", config);
    config.temporal_discretization = TemporalDiscretization::BDFCoupledSolution;
    test_basis("FGMRES with block vectors", config);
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
