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
 * Order of accuracy in time with divergence and continuity penalty terms as part of the momentum
 * equation and in an incremental separate step, see
 * Parameters::apply_penalty_terms_in_postprocessing_step. Unsteady flow through a 2D channel with
 * two outlets.
 */

// C/C++
#include <iostream>
#include <string>
#include <vector>

// ExaDG
#include "channel_with_outlets.h"

using namespace ExaDG;
using namespace ExaDG::IncNS;

int
main(int argc, char ** argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  MPI_Comm const                           comm = MPI_COMM_WORLD;
  dealii::ConditionalOStream pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0);

  using VectorType = dealii::LinearAlgebra::distributed::Vector<double>;

  struct Setup
  {
    std::string               name;
    TemporalDiscretization    temporal_discretization;
    TreatmentOfConvectiveTerm convective_term;
    bool                      multigrid;
  };

  std::vector<Setup> const setups{{"coupled solver",
                                   TemporalDiscretization::BDFCoupledSolution,
                                   TreatmentOfConvectiveTerm::Explicit,
                                   false},
                                  {"pressure correction, implicit convective term",
                                   TemporalDiscretization::BDFPressureCorrection,
                                   TreatmentOfConvectiveTerm::Implicit,
                                   false},
                                  {"dual splitting",
                                   TemporalDiscretization::BDFDualSplitting,
                                   TreatmentOfConvectiveTerm::Explicit,
                                   true},
                                  {"consistent splitting",
                                   TemporalDiscretization::BDFConsistentSplitting,
                                   TreatmentOfConvectiveTerm::Explicit,
                                   false}};

  auto const set_outlets = [](BoundaryDescriptor<2> & boundary_descriptor) {
    for(unsigned int const boundary_id : {2, 3})
      boundary_descriptor.pressure->dirichlet_bc[boundary_id] =
        std::make_shared<dealii::Functions::ZeroFunction<2>>(1);
  };

  try
  {
    for(Setup const & setup : setups)
    {
      pcout << setup.name << std::endl;

      std::vector<VectorType> velocities;
      for(bool const momentum_step : {false, true})
      {
        auto const set_parameters = [&](Parameters & param) {
          param.treatment_of_convective_term               = setup.convective_term;
          param.use_divergence_penalty                     = true;
          param.use_continuity_penalty                     = true;
          param.continuity_penalty_components              = ContinuityPenaltyComponents::Normal;
          param.continuity_penalty_use_boundary_data       = true;
          param.type_penalty_parameter                     = TypePenaltyParameter::ConvectiveTerm;
          param.apply_penalty_terms_in_postprocessing_step = not momentum_step;
          param.newton_solver_data_momentum = Newton::SolverData(100, 1.e-13, 1.e-11);
          if(setup.multigrid)
          {
            param.preconditioner_momentum          = MomentumPreconditioner::Multigrid;
            param.multigrid_operator_type_momentum = MultigridOperatorType::ReactionDiffusion;
          }
        };

        std::vector<VectorType> velocity(3);
        for(unsigned int i = 0; i < velocity.size(); ++i)
        {
          unsigned int const n_steps = 40 << i;

          run_channel(
            comm,
            setup.temporal_discretization,
            1.0 /* density */,
            2 /* n_outlets */,
            set_outlets,
            []() {},
            0.4 / n_steps,
            n_steps,
            2 /* bdf_order */,
            FormulationPressureGradientTerm::Weak,
            nullptr,
            false,
            true,
            true,
            Device::CPU,
            1 /* n_refinements */,
            set_parameters,
            &velocity[i]);
        }

        // ratio of the differences of consecutive time step sizes: 1/2 for a first-order and 1/4
        // for a second-order scheme
        VectorType difference_fine(velocity[2]), difference_coarse(velocity[1]);
        difference_fine -= velocity[1];
        difference_coarse -= velocity[0];
        double const ratio = difference_fine.l2_norm() / difference_coarse.l2_norm();

        pcout << (momentum_step ? "  momentum step:    " : "  incremental step: ")
              << (ratio < 0.36 ? "[PASS]" : "[FAIL] ratio " + std::to_string(ratio)) << std::endl;

        velocities.push_back(velocity[2]);
      }

      // both schemes converge to the same solution
      VectorType difference(velocities[0]);
      difference -= velocities[1];
      double const relative_difference = difference.l2_norm() / velocities[1].l2_norm();
      pcout << "  same velocity:    "
            << (relative_difference < 1.e-4 ?
                  "[PASS]" :
                  "[FAIL] difference " + std::to_string(relative_difference))
            << std::endl;
    }
  }
  catch(std::exception const & exc)
  {
    std::cerr << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
