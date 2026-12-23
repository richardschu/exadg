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

// ExaDG
#include <exadg/incompressible_navier_stokes/driver.h>
#include <exadg/incompressible_navier_stokes/input_file.h>
#include <exadg/incompressible_navier_stokes/user_interface/declare_get_application.h>
#include <exadg/time_integration/resolution_parameters.h>
#include <exadg/utilities/general_parameters.h>

namespace ExaDG
{
template<int dim, typename Number>
void
run(std::string const & input_file,
    unsigned int const  degree,
    unsigned int const  refine_space,
    unsigned int const  refine_time,
    MPI_Comm const &    mpi_comm,
    bool const          is_test)
{
  dealii::Timer timer;
  timer.restart();

  IncNS::check_input_file<dim, Number>(input_file, mpi_comm);

  std::shared_ptr<IncNS::ApplicationBase<dim, Number>> application =
    IncNS::get_application<dim, Number>(input_file, mpi_comm);

  application->set_parameters_convergence_study(degree, refine_space, refine_time);

  std::shared_ptr<IncNS::Driver<dim, Number>> driver =
    std::make_shared<IncNS::Driver<dim, Number>>(mpi_comm, application, is_test, false);

  driver->setup();

  driver->solve();

  if(not(is_test))
    driver->print_performance_results(timer.wall_time());
}

void
run(std::string const & input_file, MPI_Comm const & mpi_comm)
{
  GeneralParameters const                 general(input_file);
  SpatialResolutionParametersMinMax const spatial(input_file);
  TemporalResolutionParameters const      temporal(input_file);

  auto const run_dim = [&]<int dim>() {
    run<dim, double>(input_file,
                     spatial.degree_min,
                     spatial.refine_space_min,
                     temporal.refine_time_min,
                     mpi_comm,
                     general.is_test);
  };

  if(general.dim == 2)
    run_dim.template operator()<2>();
  else
    run_dim.template operator()<3>();
}

} // namespace ExaDG

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

    MPI_Comm mpi_comm(MPI_COMM_WORLD);

    bool const is_root = dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0;

    std::string const json_folder =
      "../../../../../tests/restart/json_files_incompressible_navier_stokes_mixed/";

    // Meshes with several types of cells, where the restarted run uses the same
    // number of processes and an identical or a refined discretization.
    for(std::string const name : {"dual_splitting_identical_2d",
                                  "coupled_refined_2d",
                                  "consistent_splitting_moving_mesh_2d",
                                  "pressure_correction_refined_3d"})
    {
      for(std::string const type : {"reference", "restart"})
      {
        std::string const input_file = "input_" + type + "_" + name + ".json";
        if(is_root)
          std::cout << "\n\n\n--> input file : " << input_file << "\n";

        ExaDG::run(json_folder + input_file, mpi_comm);
      }
    }
  }
  catch(std::exception & exc)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;

    return 1;
  }
  catch(...)
  {
    std::cerr << std::endl
              << std::endl
              << "----------------------------------------------------" << std::endl;
    std::cerr << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }

  return 0;
}

// application
#include "../applications/incompressible_navier_stokes/navier_stokes_manufactured/application.h"
