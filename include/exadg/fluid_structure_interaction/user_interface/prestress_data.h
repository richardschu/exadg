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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_USER_INTERFACE_PRESTRESS_DATA_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_USER_INTERFACE_PRESTRESS_DATA_H_

// C/C++
#include <filesystem>
#include <string>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_handler.h>

// ExaDG
#include <exadg/time_integration/json_metadata.h>
#include <exadg/time_integration/restart.h>
#include <exadg/time_integration/restart_data.h>
#include <exadg/utilities/enum_patterns.h>

namespace ExaDG
{
namespace FSI
{
/*
 * Prestressed start of fluid--structure interaction.
 *
 * The geometry of the computational meshes is the loaded (imaged) state.
 * `Compute` solves an inverse problem for the stress-free reference
 * configuration X_0 of the structure under the load of the fluid, and stores
 * the result in `directory` ("prestress state"). `Read` starts the
 * fluid--structure interaction from this state: the structure uses X_0 as
 * reference configuration with the initial displacement u_dia (X_0 -> imaged
 * geometry), the fluid starts from the stored fluid state, and the fluid mesh
 * stays the imaged mesh, i.e., the mesh motion is driven by the structure
 * displacement minus u_dia.
 */
enum class PrestressMode
{
  None,
  Compute,
  Read
};

/*
 * Load of the inverse problem:
 *  - ConstantPressure: the constant pressure `pressure` and zero velocity,
 *  - FluidState: the fluid state at the time `fluid_end_time`, up to which
 *    the fluid runs alone on the rigid imaged geometry from the start time.
 *    If `fluid_end_time` is not larger than the start time, this is the
 *    initial fluid state, e.g., zero velocity and the Windkessel pressure p0.
 * In both cases, the load is the nodal force of the fluid on the structure
 * computed as in the coupling with `TractionTransfer::Residual`.
 */
enum class PrestressLoad
{
  ConstantPressure,
  FluidState
};

struct PrestressData
{
  void
  add_parameters(dealii::ParameterHandler & prm)
  {
    prm.add_parameter("PrestressMode",
                      mode,
                      "Prestressed start: None, Compute (inverse analysis), or Read.",
                      Patterns::Enum<PrestressMode>(),
                      false);
    prm.add_parameter("PrestressLoad",
                      load,
                      "Load of the inverse analysis: ConstantPressure or FluidState.",
                      Patterns::Enum<PrestressLoad>(),
                      false);
    prm.add_parameter("PrestressDirectory",
                      directory,
                      "Directory of the prestress state.",
                      dealii::Patterns::Anything(),
                      false);
    prm.add_parameter("PrestressFluidEndTime",
                      fluid_end_time,
                      "PrestressLoad = FluidState: the fluid runs alone up to this time.",
                      dealii::Patterns::Double(),
                      false);
    prm.add_parameter("PrestressPressure",
                      pressure,
                      "Pressure of PrestressLoad = ConstantPressure (physical units).",
                      dealii::Patterns::Double(),
                      false);
    prm.add_parameter("PrestressLoadIncrement",
                      load_increment,
                      "Load increment of the inverse analysis.",
                      dealii::Patterns::Double(1e-6, 1.0),
                      false);
    prm.add_parameter("PrestressRelTol",
                      rel_tol,
                      "Relative tolerance of the fixed-point iteration of the inverse analysis.",
                      dealii::Patterns::Double(0.0, 1.0),
                      false);
    prm.add_parameter("PrestressMaxIter",
                      max_iter,
                      "Maximum number of fixed-point iterations of the inverse analysis.",
                      dealii::Patterns::Integer(1),
                      false);
    prm.add_parameter("PrestressPullBackFibers",
                      pull_back_fiber_directions,
                      "Pull back the fiber directions to the stress-free configuration.",
                      dealii::Patterns::Bool(),
                      false);
    prm.add_parameter("PrestressSpringsAtImagedGeometry",
                      springs_at_imaged_geometry,
                      "The Robin springs are at rest in the imaged geometry.",
                      dealii::Patterns::Bool(),
                      false);
  }

  bool
  active() const
  {
    return mode != PrestressMode::None;
  }

  std::string
  get_directory() const
  {
    return (directory.empty() or directory.back() == '/') ? directory : directory + "/";
  }

  std::string
  info_filename() const
  {
    return get_directory() + "prestress_info.json";
  }

  /*
   * Restart data of the stored structure and fluid vectors.
   */
  RestartData
  restart_data(std::string const & field) const
  {
    RestartData data;
    data.directory                      = get_directory();
    data.directory_coarse_triangulation = get_directory();
    data.filename                       = field;
    data.n_snapshots_keep               = 1;
    data.discretization_identical       = true;
    data.consider_mapping_write         = false;
    data.consider_mapping_read_source   = false;
    return data;
  }

  /*
   * Read the info file of the prestress state on all processes.
   */
  JsonMetadata
  read_info(MPI_Comm const & mpi_comm) const
  {
    return read_json_metadata(mpi_comm, info_filename());
  }

  PrestressMode mode      = PrestressMode::None;
  PrestressLoad load      = PrestressLoad::FluidState;
  std::string   directory = "./prestress/";
  double        pressure  = 0.0;

  // end time of the fluid alone, the initial fluid state if not larger than
  // the start time
  double fluid_end_time = -1.0;

  // inverse analysis
  double       load_increment             = 0.1;
  double       rel_tol                    = 1.e-6;
  unsigned int max_iter                   = 200;
  bool         pull_back_fiber_directions = true;

  // The Robin springs act on the displacement from the imaged geometry
  // instead of from the stress-free configuration, in the inverse analysis
  // and in the coupled problem. The springs then carry no load in the imaged
  // geometry, so the structure has to carry the load without them.
  bool springs_at_imaged_geometry = false;
};

/*
 * Copy the restart files of the fluid stored with the prefix
 * `source.directory + source.filename` to `target.directory + target.filename`,
 * such that the fluid restarts from the prestress state while the restart
 * files written later do not overwrite the prestress state.
 */
inline void
copy_restart_files(RestartData const & source, RestartData const & target, MPI_Comm const & comm)
{
  bool const same_files =
    (source.directory + source.filename == target.directory + target.filename);
  if(dealii::Utilities::MPI::this_mpi_process(comm) == 0 and not same_files)
  {
    std::filesystem::create_directories(target.directory);
    std::filesystem::create_directories(target.directory_coarse_triangulation);

    // The coarse triangulation goes to `directory_coarse_triangulation`, all
    // other files to `directory`.
    auto const copy_with_prefix = [&](std::string const & source_directory) {
      for(auto const & entry : std::filesystem::directory_iterator(source_directory))
      {
        std::string const name = entry.path().filename().string();
        if(entry.is_regular_file() and name.rfind(source.filename + ".", 0) == 0)
        {
          std::string const suffix = name.substr(source.filename.size());
          bool const        coarse = suffix.rfind(".coarse_triangulation", 0) == 0;
          std::string const target_directory =
            coarse ? target.directory_coarse_triangulation : target.directory;
          std::filesystem::copy_file(entry.path(),
                                     target_directory + target.filename + suffix,
                                     std::filesystem::copy_options::overwrite_existing);
        }
      }
    };

    copy_with_prefix(source.directory);
    if(source.directory_coarse_triangulation != source.directory)
      copy_with_prefix(source.directory_coarse_triangulation);
  }

  MPI_Barrier(comm);
}

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_USER_INTERFACE_PRESTRESS_DATA_H_ */
