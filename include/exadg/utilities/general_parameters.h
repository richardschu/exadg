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

#ifndef EXADG_UTILITIES_GENERAL_PARAMETERS_H_
#define EXADG_UTILITIES_GENERAL_PARAMETERS_H_

// deal.II
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/vectorization.h>

// Kokkos
#include <Kokkos_Core.hpp>

// C/C++
#include <fstream>
#include <string>
#include <type_traits>
#include <utility>

// ExaDG
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/utilities/device.h>
#include <exadg/utilities/enum_patterns.h>

namespace ExaDG
{
struct GeneralParameters
{
  GeneralParameters()
  {
  }

  /**
   * Reads the parameters and aborts if the device selected in the input file can not be used. A
   * solver that is able to run on the GPU has to state this explicitly by @p gpu_is_implemented.
   */
  GeneralParameters(std::string const & input_file, bool const gpu_is_implemented = false)
  {
    dealii::ParameterHandler prm;
    add_parameters(prm);
    prm.parse_input(input_file, "", true, true);

    check_device(gpu_is_implemented);
  }

  /**
   * Reads only the devices, i.e. all other parameters of the section "General" have their default
   * values. This function is meant for applications of solvers that are able to run on the GPU,
   * which do not necessarily have an input file (e.g. tests).
   */
  static GeneralParameters
  read_devices(std::string const & input_file)
  {
    GeneralParameters general;

    if(not(input_file.empty()) and std::ifstream(input_file).good())
    {
      dealii::ParameterHandler prm;
      prm.enter_subsection("General");
      general.add_device_parameters(prm);
      prm.leave_subsection();
      prm.parse_input(input_file, "", true, true);

      general.check_device(true /* gpu_is_implemented */);
    }

    return general;
  }

  void
  check_device(bool const gpu_is_implemented) const
  {
    // Is Kokkos (and hence deal.II) compiled for a GPU?
    bool constexpr deal_ii_supports_gpu =
      not(std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>);

#ifdef EXADG_WITH_GPU
    bool constexpr gpu_is_available = true;
    static_assert(deal_ii_supports_gpu, "EXADG_WITH_GPU requires a deal.II build for the GPU.");
#else
    bool constexpr gpu_is_available = false;
#endif

    if(uses_gpu())
    {
      AssertThrow(gpu_is_implemented,
                  dealii::ExcMessage("The input file selects Device = GPU, but this solver is only "
                                     "implemented for the CPU. Use Device = CPU."));

      AssertThrow(gpu_is_available,
                  dealii::ExcMessage("The input file selects Device = GPU, but ExaDG is not "
                                     "compiled with GPU support (EXADG_WITH_GPU), which requires a "
                                     "deal.II build for the GPU."));

      Portable::RankGroup::set_max_size(n_ranks_per_device_max);
    }
    else
    {
      // deal.II disables the vectorization on the CPU if it is compiled with nvcc.
      AssertThrow(not(deal_ii_supports_gpu) or dealii::VectorizedArray<double>::size() > 1,
                  dealii::ExcMessage("The input file selects Device = CPU, but deal.II is compiled "
                                     "for the GPU without vectorization on the CPU. Use a deal.II "
                                     "build for the CPU."));
    }
  }

  void
  add_parameters(dealii::ParameterHandler & prm)
  {
    prm.enter_subsection("General");
    {
      prm.add_parameter("Precision",
                        precision,
                        "Floating point precision.",
                        dealii::Patterns::Selection("float|double"),
                        false);
      prm.add_parameter(
        "Dim", dim, "Number of space dimension.", dealii::Patterns::Integer(2, 3), true);
      prm.add_parameter("IsTest",
                        is_test,
                        "Set to true if the program is run as a test.",
                        dealii::Patterns::Bool(),
                        false);
      add_device_parameters(prm);
    }
    prm.leave_subsection();
  }

private:
  void
  add_device_parameters(dealii::ParameterHandler & prm)
  {
    prm.add_parameter("Device",
                      device,
                      "Device used to solve linear systems of equations.",
                      Patterns::Enum<Device>(),
                      false);
    prm.add_parameter("PreconditionerDevice",
                      preconditioner_device,
                      "Device used to apply the preconditioner, only relevant for Device = GPU.",
                      Patterns::Enum<Device>(),
                      false);
    for(auto const & [name, device_of_preconditioner] :
        {std::make_pair("PressurePoisson", &preconditioner_device_pressure_poisson),
         std::make_pair("Projection", &preconditioner_device_projection),
         std::make_pair("Momentum", &preconditioner_device_momentum)})
      prm.add_parameter("PreconditionerDevice" + std::string(name),
                        *device_of_preconditioner,
                        "Incompressible Navier-Stokes: device used to apply this preconditioner. "
                        "Default: same as PreconditionerDevice.",
                        dealii::Patterns::Selection("Default|CPU|GPU"),
                        false);
    prm.add_parameter("DeviceStructure",
                      device_structure,
                      "Fluid-structure interaction: device used by the solver of the structure. "
                      "Default: same as Device.",
                      dealii::Patterns::Selection("Default|CPU|GPU"),
                      false);
    prm.add_parameter("DeviceMeshMotion",
                      device_mesh_motion,
                      "Incompressible Navier-Stokes and fluid-structure interaction: device used "
                      "to solve for the motion of the mesh. Default: same as Device.",
                      dealii::Patterns::Selection("Default|CPU|GPU"),
                      false);
    prm.add_parameter("MaxRanksPerGPU",
                      n_ranks_per_device_max,
                      "Maximum number of MPI ranks that share a GPU by using it only through one "
                      "of them. The other ranks accelerate the parts that run on the CPU, e.g. "
                      "the setup. 0: all ranks assigned to the same GPU, 1: every rank uses its "
                      "GPU directly.",
                      dealii::Patterns::Integer(0),
                      false);
  }

public:
  std::string precision = "double";

  unsigned int dim = 2;

  bool is_test = false;

  Device device = Device::CPU;

  Device preconditioner_device = Device::GPU;

  // Incompressible Navier-Stokes solver: "Default" (same as `preconditioner_device`), "CPU", "GPU"
  std::string preconditioner_device_pressure_poisson = "Default";
  std::string preconditioner_device_projection       = "Default";
  std::string preconditioner_device_momentum         = "Default";

  // Moving meshes and fluid-structure interaction: "Default" (same as `device`), "CPU", "GPU"
  std::string device_structure   = "Default";
  std::string device_mesh_motion = "Default";

  Device
  get_preconditioner_device(std::string const & device_of_preconditioner) const
  {
    return get_device(device_of_preconditioner, preconditioner_device);
  }

  Device
  get_device_structure() const
  {
    return get_device(device_structure, device);
  }

  Device
  get_device_mesh_motion() const
  {
    return get_device(device_mesh_motion, device);
  }

  bool
  uses_gpu() const
  {
    return device == Device::GPU or get_device_structure() == Device::GPU or
           get_device_mesh_motion() == Device::GPU;
  }

  unsigned int n_ranks_per_device_max = 0;

private:
  static Device
  get_device(std::string const & name, Device const default_device)
  {
    if(name == "Default")
      return default_device;
    return name == "GPU" ? Device::GPU : Device::CPU;
  }
};

} // namespace ExaDG

#endif /* EXADG_UTILITIES_GENERAL_PARAMETERS_H_ */
