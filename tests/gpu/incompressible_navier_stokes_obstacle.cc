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
 * Compares the operators and the solutions with a moving obstacle that is not resolved by the mesh
 * on the device with the ones on the CPU, see incompressible_navier_stokes.h.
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

  for(auto const obstacle : {Obstacle::Mask, Obstacle::SeedPoints})
  {
    std::string const type = obstacle == Obstacle::Mask ? "mask" : "seed points";

    Configuration config;
    config.degree   = dim == 2 ? 3 : 2;
    config.obstacle = obstacle;

    for(auto const element_type :
        {ElementType::Hypercube, ElementType::Simplex, ElementType::Mixed})
    {
      config.element_type            = element_type;
      config.preconditioner_momentum = MomentumPreconditioner::InverseMassMatrix;

      std::string const name = type + (element_type == ElementType::Hypercube ? "" :
                                       element_type == ElementType::Simplex   ? ", simplices" :
                                                                                ", mixed mesh");

      test_operators<dim>(name, config, pcout);

      config.preconditioner_momentum = MomentumPreconditioner::Multigrid;
      for(auto const & [scheme, name_scheme] :
          {std::make_pair(TemporalDiscretization::BDFDualSplitting, ", dual splitting"),
           std::make_pair(TemporalDiscretization::BDFPressureCorrection, ", pressure correction"),
           std::make_pair(TemporalDiscretization::BDFConsistentSplitting, ", consistent splitting"),
           std::make_pair(TemporalDiscretization::BDFCoupledSolution, ", coupled solver")})
      {
        // the schemes do not depend on the dimension
        if(dim == 3 and scheme != TemporalDiscretization::BDFPressureCorrection)
          continue;

        bool const is_coupled = scheme == TemporalDiscretization::BDFCoupledSolution;

        config.temporal_discretization = scheme;
        config.solver_momentum         = is_coupled ? LinearSolver::FGMRES : LinearSolver::CG;
        test_solve<dim>(name + name_scheme, config, pcout);

        if(element_type == ElementType::Hypercube)
        {
          config.moving_mesh = true;
          test_solve<dim>(name + name_scheme + ", moving mesh", config, pcout);
          config.moving_mesh = false;
        }
      }
      config.temporal_discretization = TemporalDiscretization::BDFDualSplitting;
      config.solver_momentum         = LinearSolver::CG;
    }

    // partly covered cells at the boundaries
    if(obstacle == Obstacle::Mask)
    {
      config.obstacle_radius         = 0.6;
      config.temporal_discretization = TemporalDiscretization::BDFPressureCorrection;
      for(auto const element_type : {ElementType::Hypercube, ElementType::Simplex})
      {
        config.element_type = element_type;
        test_solve<dim>(type + " at the boundaries" +
                          (element_type == ElementType::Simplex ? ", simplices" : ""),
                        config,
                        pcout);
      }
      config.temporal_discretization = TemporalDiscretization::BDFDualSplitting;
      config.obstacle_radius         = 0.23;
    }

    // H(div) elements
    config.element_type            = ElementType::Hypercube;
    config.preconditioner_momentum = MomentumPreconditioner::PointJacobi;
    config.spatial_discretization  = SpatialDiscretization::HDIV;
    config.use_divergence_penalty  = false;
    config.use_continuity_penalty  = false;
    test_operators<dim>(type + ", H(div)", config, pcout);
    test_solve<dim>(type + ", H(div), dual splitting", config, pcout);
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
