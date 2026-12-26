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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_USER_INTERFACE_APPLICATION_BASE_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_USER_INTERFACE_APPLICATION_BASE_H_

// deal.II
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>

// ExaDG
#include <exadg/fluid_structure_interaction/user_interface/prestress_data.h>
#include <exadg/grid/grid.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/incompressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/incompressible_navier_stokes/user_interface/field_functions.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/operators/resolution_parameters.h>
#include <exadg/poisson/user_interface/analytical_solution.h>
#include <exadg/poisson/user_interface/boundary_descriptor.h>
#include <exadg/poisson/user_interface/field_functions.h>
#include <exadg/poisson/user_interface/parameters.h>
#include <exadg/postprocessor/output_parameters.h>
#include <exadg/structure/material/library/st_venant_kirchhoff.h>
#include <exadg/structure/postprocessor/postprocessor.h>
#include <exadg/structure/user_interface/boundary_descriptor.h>
#include <exadg/structure/user_interface/field_functions.h>
#include <exadg/structure/user_interface/material_descriptor.h>
#include <exadg/structure/user_interface/parameters.h>
#include <exadg/utilities/general_parameters.h>

namespace ExaDG
{
namespace StructureFSI
{
template<int dim, typename Number>
class ApplicationBase
{
public:
  ApplicationBase(std::string parameter_file, MPI_Comm const & comm)
    : mpi_comm(comm),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0),
      parameter_file(parameter_file)
  {
  }

  virtual ~ApplicationBase()
  {
  }

  virtual void
  add_parameters(dealii::ParameterHandler & prm)
  {
    resolution.add_parameters(prm, "SpatialResolutionStructure");
    output_parameters.add_parameters(prm, "Output");
  }

  virtual void
  parse_parameters()
  {
    dealii::ParameterHandler prm;
    this->add_parameters(prm);
    prm.parse_input(parameter_file, "", true, true);
  }

  void
  setup(std::shared_ptr<Grid<dim>> &                      grid,
        std::shared_ptr<dealii::Mapping<dim>> &           mapping,
        std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings)
  {
    this->parse_parameters();

    set_resolution_parameters();

    // parameters
    set_parameters();
    if(param.enable_adaptivity)
      param.grid.create_coarse_triangulations = true;
    apply_prestress_parameters();

    GeneralParameters const general = GeneralParameters::read_devices(parameter_file);
    param.set_devices(general.get_device_structure(), general.preconditioner_device);

    param.check();
    // Some FSI specific Asserts
    if(param.large_deformation)
    {
      AssertThrow(param.pull_back_traction == true,
                  dealii::ExcMessage(
                    "Invalid parameter in context of fluid-structure interaction."));
    }
    else
    {
      // The traction is not pulled back for linear elasticity, while the fluid
      // domain is still deformed in the ALE formulation.
      pcout << std::endl
            << "WARNING: Fluid-structure interaction with linear elasticity: the fluid "
            << "traction is applied in the reference configuration of the structure "
            << "without transformation." << std::endl;
    }
    param.print(pcout, "List of parameters for structure:");

    // grid
    grid = std::make_shared<Grid<dim>>();
    create_grid(*grid, mapping, multigrid_mappings);
    print_grid_info(pcout, *grid);

    // boundary conditions
    boundary_descriptor = std::make_shared<Structure::BoundaryDescriptor<dim>>();
    set_boundary_descriptor();
    verify_boundary_conditions(*boundary_descriptor, *grid);

    // material_descriptor
    material_descriptor = std::make_shared<Structure::MaterialDescriptor>();
    set_material_descriptor();

    // field functions
    field_functions = std::make_shared<Structure::FieldFunctions<dim>>();
    set_field_functions();
  }

  Structure::Parameters const &
  get_parameters() const
  {
    return param;
  }

  /*
   * Prestressed start, set by the FSI driver before setup().
   */
  void
  set_prestress_data(FSI::PrestressData const & data)
  {
    prestress_data = data;
  }

  FSI::PrestressData const &
  get_prestress_data() const
  {
    return prestress_data;
  }

  std::shared_ptr<Structure::BoundaryDescriptor<dim> const>
  get_boundary_descriptor() const
  {
    return boundary_descriptor;
  }

  std::shared_ptr<Structure::MaterialDescriptor const>
  get_material_descriptor() const
  {
    return material_descriptor;
  }

  std::shared_ptr<Structure::FieldFunctions<dim> const>
  get_field_functions() const
  {
    return field_functions;
  }

  virtual std::shared_ptr<Structure::PostProcessor<dim, Number>>
  create_postprocessor() = 0;

private:
  /*
   * In `PrestressMode::Compute`, the structure solves the inverse problem for
   * the stress-free reference configuration instead of the time-dependent
   * problem. In `PrestressMode::Read`, it starts at the time of the stored
   * fluid state, if there is one.
   */
  void
  apply_prestress_parameters()
  {
    // `PrestressMode::Read`: the structure starts at the time of the stored
    // fluid state, from which the fluid restarts.
    if(prestress_data.mode == FSI::PrestressMode::Read and not param.restarted_simulation)
    {
      JsonMetadata const info = prestress_data.read_info(mpi_comm);
      if(info.get_bool("fluid_state_stored"))
        param.start_time = info.get_double("time");
    }

    if(prestress_data.mode != FSI::PrestressMode::Compute)
      return;

    param.problem_type                   = Structure::ProblemType::InverseAnalysis;
    param.restarted_simulation           = false;
    param.restart_data.write_restart     = false;
    param.large_deformation              = true;
    param.pull_back_body_force           = true;
    param.pull_back_traction             = true;
    param.spatial_integration            = false;
    param.load_increment                 = prestress_data.load_increment;
    param.use_extrapolation_continuation = true;
    // A failed evaluation rejects the last step in the `ArmijoAitken` ramp,
    // hence few retries with reduced load increments are sufficient.
    param.inverse_analysis_max_retries_per_step = 2;
    param.weak_damping_active                   = false;
    param.temporal_discretization = Structure::TemporalDiscretizationScheme::GeneralizedAlpha;

    param.inverse_analysis_use_separate_ramp_solver = true;
    param.inverse_analysis_acceleration_method_ramp =
      FixedPointSolver::AccelerationMethod::ArmijoAitken;
    param.inverse_analysis_acceleration_method_final =
      FixedPointSolver::AccelerationMethod::IQN_ILS;
    param.inverse_analysis_solver_parameters                    = FixedPointSolver::Parameters();
    param.inverse_analysis_solver_parameters.abs_tol            = 1.0e-20;
    param.inverse_analysis_solver_parameters.rel_tol            = prestress_data.rel_tol;
    param.inverse_analysis_solver_parameters.omega_init         = 0.3;
    param.inverse_analysis_solver_parameters.reused_time_steps  = 0;
    param.inverse_analysis_solver_parameters.max_iter           = prestress_data.max_iter;
    param.inverse_analysis_solver_parameters.delay_acceleration = 0;
    param.inverse_analysis_solver_parameters.drop_tol_QR        = 1.0e-2;
    param.inverse_analysis_pull_back_fiber_directions = prestress_data.pull_back_fiber_directions;
    param.inverse_analysis_robin_springs_at_target    = prestress_data.springs_at_imaged_geometry;

    // The fixed-point iteration needs accurate linear solves. The Newton
    // tolerances stay as set by the application: a tighter relative tolerance
    // can lie below the round-off level of the forward problem.
    param.solver_data.rel_tol = std::min(param.solver_data.rel_tol, 1.0e-6);
  }

protected:
  MPI_Comm const mpi_comm;

  dealii::ConditionalOStream pcout;

  Structure::Parameters                               param;
  FSI::PrestressData                                  prestress_data;
  std::shared_ptr<Structure::MaterialDescriptor>      material_descriptor;
  std::shared_ptr<Structure::BoundaryDescriptor<dim>> boundary_descriptor;
  std::shared_ptr<Structure::FieldFunctions<dim>>     field_functions;

  std::string parameter_file;

  OutputParameters output_parameters;

private:
  void
  set_resolution_parameters()
  {
    param.degree               = resolution.degree;
    param.grid.n_refine_global = resolution.refine_space;
  }

  virtual void
  set_parameters() = 0;

  virtual void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) = 0;

  virtual void
  set_boundary_descriptor() = 0;

  virtual void
  set_material_descriptor() = 0;

  virtual void
  set_field_functions() = 0;

  SpatialResolutionParameters resolution;
};

} // namespace StructureFSI

namespace FluidFSI
{
template<int dim, typename Number>
class ApplicationBase
{
public:
  ApplicationBase(std::string parameter_file, MPI_Comm const & comm)
    : mpi_comm(comm),
      pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0),
      parameter_file(parameter_file)
  {
  }

  virtual ~ApplicationBase()
  {
  }

  virtual void
  add_parameters(dealii::ParameterHandler & prm)
  {
    resolution.add_parameters(prm, "SpatialResolutionFluid");
    output_parameters.add_parameters(prm, "Output");
  }

  virtual void
  parse_parameters()
  {
    dealii::ParameterHandler prm;
    this->add_parameters(prm);
    prm.parse_input(parameter_file, "", true, true);
  }

  void
  setup(std::shared_ptr<Grid<dim>> &                      grid,
        std::shared_ptr<dealii::Mapping<dim>> &           mapping,
        std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings)
  {
    this->parse_parameters();

    set_resolution_parameters();

    // parameters
    set_parameters();
    if(param.enable_adaptivity)
      param.grid.create_coarse_triangulations = true;
    apply_prestress_parameters();
    set_device_parameters();
    param.check(pcout);
    param.print(pcout, "List of parameters for incompressible flow solver:");

    // Some FSI specific Asserts
    AssertThrow(param.problem_type == IncNS::ProblemType::Unsteady,
                dealii::ExcMessage("Invalid parameter in context of fluid-structure interaction."));
    AssertThrow(param.ale_formulation == true,
                dealii::ExcMessage("Invalid parameter in context of fluid-structure interaction."));

    // grid
    grid = std::make_shared<Grid<dim>>();
    create_grid(*grid, mapping, multigrid_mappings);
    print_grid_info(pcout, *grid);

    // boundary conditions
    boundary_descriptor = std::make_shared<IncNS::BoundaryDescriptor<dim>>();
    set_boundary_descriptor();
    IncNS::verify_boundary_conditions<dim>(*boundary_descriptor, *grid);

    // field functions
    field_functions = std::make_shared<IncNS::FieldFunctions<dim>>();
    set_field_functions();

    /*
     * ALE
     */
    if(param.mesh_movement_type == IncNS::MeshMovementType::Poisson)
    {
      // parameters
      // ALE and fluid use the same Grid. The Poisson operator relies on grid
      // parameters, e.g., the element type, which have to be consistent with
      // the grid.
      ale_poisson_param.grid = param.grid;
      set_parameters_ale_poisson();
      assert_grid_data_of_fluid(ale_poisson_param.grid, "Poisson");
      set_devices_mesh_motion(ale_poisson_param);
      ale_poisson_param.check();
      AssertThrow(ale_poisson_param.right_hand_side == false,
                  dealii::ExcMessage("Parameter does not make sense in context of FSI."));

      ale_poisson_param.print(pcout, "List of parameters for ALE solver (Poisson):");

      // boundary conditions
      ale_poisson_boundary_descriptor = std::make_shared<Poisson::BoundaryDescriptor<1, dim>>();
      set_boundary_descriptor_ale_poisson();
      verify_boundary_conditions(*ale_poisson_boundary_descriptor, *grid);

      // field functions
      ale_poisson_field_functions = std::make_shared<Poisson::FieldFunctions<dim>>();
      set_field_functions_ale_poisson();
    }
    else if(param.mesh_movement_type == IncNS::MeshMovementType::Elasticity)
    {
      // parameters
      // ALE and fluid use the same Grid. The elasticity operator relies on grid
      // parameters, e.g., the element type, which have to be consistent with
      // the grid.
      ale_elasticity_param.grid = param.grid;
      set_parameters_ale_elasticity();
      assert_grid_data_of_fluid(ale_elasticity_param.grid, "elasticity");
      set_devices_mesh_motion(ale_elasticity_param);
      ale_elasticity_param.check();
      AssertThrow(ale_elasticity_param.body_force == false,
                  dealii::ExcMessage("Parameter does not make sense in context of FSI."));

      ale_elasticity_param.print(pcout, "List of parameters for ALE solver (elasticity):");

      // boundary conditions
      ale_elasticity_boundary_descriptor = std::make_shared<Structure::BoundaryDescriptor<dim>>();
      set_boundary_descriptor_ale_elasticity();
      verify_boundary_conditions(*ale_elasticity_boundary_descriptor, *grid);

      // material_descriptor
      ale_elasticity_material_descriptor = std::make_shared<Structure::MaterialDescriptor>();
      set_material_descriptor_ale_elasticity();

      // field functions
      ale_elasticity_field_functions = std::make_shared<Structure::FieldFunctions<dim>>();
      set_field_functions_ale_elasticity();
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("not implemented."));
    }
  }

  IncNS::Parameters const &
  get_parameters() const
  {
    return param;
  }

  /*
   * Prestressed start, set by the FSI driver before setup().
   */
  void
  set_prestress_data(FSI::PrestressData const & data)
  {
    prestress_data = data;
  }

  std::shared_ptr<IncNS::BoundaryDescriptor<dim> const>
  get_boundary_descriptor() const
  {
    return boundary_descriptor;
  }

  std::shared_ptr<IncNS::FieldFunctions<dim> const>
  get_field_functions() const
  {
    return field_functions;
  }

  virtual std::shared_ptr<IncNS::PostProcessorBase<dim, Number>>
  create_postprocessor() = 0;

  /*
   * Called after each motion of the grid, i.e., after the ALE mapping has been
   * updated to `time`, and before the dependent data structures are updated.
   * Applications may update data depending on the mapping here, e.g., boundary
   * data on moving boundaries. The default implementation does nothing.
   */
  virtual void
  update_after_grid_motion(double const time)
  {
    (void)time;
  }

  Poisson::Parameters const &
  get_parameters_ale_poisson() const
  {
    return ale_poisson_param;
  }

  std::shared_ptr<Poisson::BoundaryDescriptor<1, dim> const>
  get_boundary_descriptor_ale_poisson() const
  {
    return ale_poisson_boundary_descriptor;
  }

  std::shared_ptr<Poisson::FieldFunctions<dim> const>
  get_field_functions_ale_poisson() const
  {
    return ale_poisson_field_functions;
  }

  Structure::Parameters const &
  get_parameters_ale_elasticity() const
  {
    return ale_elasticity_param;
  }

  std::shared_ptr<Structure::BoundaryDescriptor<dim> const>
  get_boundary_descriptor_ale_elasticity() const
  {
    return ale_elasticity_boundary_descriptor;
  }

  std::shared_ptr<Structure::MaterialDescriptor const>
  get_material_descriptor_ale_elasticity() const
  {
    return ale_elasticity_material_descriptor;
  }

  std::shared_ptr<Structure::FieldFunctions<dim> const>
  get_field_functions_ale_elasticity() const
  {
    return ale_elasticity_field_functions;
  }

private:
  /*
   * `PrestressMode::Compute` with `PrestressLoad::FluidState`: the fluid runs
   * up to `PrestressData::fluid_end_time`, and its state is written to the
   * prestress directory by the FSI driver, with the restart data set here.
   * `PrestressMode::Read`: a simulation that is not restarted starts from the
   * stored fluid state, if there is one. Its files are copied to the restart
   * location of this simulation, such that restart files written later do
   * not overwrite the prestress state.
   */
  void
  apply_prestress_parameters()
  {
    if(prestress_data.mode == FSI::PrestressMode::Compute and
       prestress_data.load == FSI::PrestressLoad::FluidState)
    {
      RestartData const prestress_restart_data = prestress_data.restart_data("fluid");
      param.restart_data.directory             = prestress_restart_data.directory;
      param.restart_data.directory_coarse_triangulation =
        prestress_restart_data.directory_coarse_triangulation;
      param.restart_data.filename         = prestress_restart_data.filename;
      param.restart_data.n_snapshots_keep = 1;
      param.restart_data.write_restart    = false;

      if(prestress_data.fluid_end_time > param.start_time)
        param.end_time = prestress_data.fluid_end_time;
    }
    else if(prestress_data.mode == FSI::PrestressMode::Read and not param.restarted_simulation)
    {
      JsonMetadata const info = prestress_data.read_info(mpi_comm);
      if(info.get_bool("fluid_state_stored"))
      {
        FSI::copy_restart_files(prestress_data.restart_data("fluid"), param.restart_data, mpi_comm);
        param.restarted_simulation = true;
        param.start_with_low_order = false;
        // Same start time as the structure, such that both write restart
        // files at the same times.
        param.start_time                            = info.get_double("time");
        param.restart_data.discretization_identical = true;
        pcout << std::endl
              << "Prestressed start: the fluid starts from the state stored in "
              << prestress_data.get_directory() << std::endl;
      }
    }
  }

  FSI::PrestressData prestress_data;

protected:
  MPI_Comm const mpi_comm;

  dealii::ConditionalOStream pcout;

  // fluid
  IncNS::Parameters                               param;
  std::shared_ptr<IncNS::FieldFunctions<dim>>     field_functions;
  std::shared_ptr<IncNS::BoundaryDescriptor<dim>> boundary_descriptor;

  // ALE mesh motion

  // Poisson-type mesh motion
  Poisson::Parameters                                  ale_poisson_param;
  std::shared_ptr<Poisson::FieldFunctions<dim>>        ale_poisson_field_functions;
  std::shared_ptr<Poisson::BoundaryDescriptor<1, dim>> ale_poisson_boundary_descriptor;

  // elasticity-type mesh motion
  Structure::Parameters                               ale_elasticity_param;
  std::shared_ptr<Structure::FieldFunctions<dim>>     ale_elasticity_field_functions;
  std::shared_ptr<Structure::BoundaryDescriptor<dim>> ale_elasticity_boundary_descriptor;
  std::shared_ptr<Structure::MaterialDescriptor>      ale_elasticity_material_descriptor;

  std::string parameter_file;

  OutputParameters output_parameters;

private:
  void
  set_resolution_parameters()
  {
    param.degree_u             = resolution.degree;
    param.grid.n_refine_global = resolution.refine_space;
  }

  // ALE and fluid use the same Grid, i.e., the grid parameters of the ALE
  // solver are those of the fluid and must not be changed in
  // set_parameters_ale_*().
  // To be called after set_parameters(), selects the devices specified in the input file.
  void
  set_device_parameters()
  {
    GeneralParameters const general = GeneralParameters::read_devices(parameter_file);

    param.set_devices(
      general.device,
      general.get_preconditioner_device(general.preconditioner_device_pressure_poisson),
      general.get_preconditioner_device(general.preconditioner_device_projection),
      general.get_preconditioner_device(general.preconditioner_device_momentum),
      general.get_device_mesh_motion() == Device::GPU /* coarse_triangulations_needed */);
  }

  template<typename ParametersMeshMotion>
  void
  set_devices_mesh_motion(ParametersMeshMotion & parameters) const
  {
    GeneralParameters const general = GeneralParameters::read_devices(parameter_file);
    parameters.set_devices(general.get_device_mesh_motion(), general.preconditioner_device);
  }

  void
  assert_grid_data_of_fluid(GridData const & data, std::string const & solver) const
  {
    AssertThrow(data.triangulation_type == param.grid.triangulation_type and
                  data.element_type == param.grid.element_type and
                  data.partitioning_type == param.grid.partitioning_type and
                  data.n_refine_global == param.grid.n_refine_global and
                  data.file_name == param.grid.file_name and
                  data.create_coarse_triangulations == param.grid.create_coarse_triangulations,
                dealii::ExcMessage("The grid parameters of the ALE solver (" + solver +
                                   ") are those of the fluid. Do not change them in "
                                   "set_parameters_ale_*()."));
  }

  // fluid
  virtual void
  set_parameters() = 0;

  virtual void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) = 0;

  virtual void
  set_boundary_descriptor() = 0;

  virtual void
  set_field_functions() = 0;

  // ALE

  // Poisson type mesh motion
  virtual void
  set_parameters_ale_poisson() = 0;

  virtual void
  set_boundary_descriptor_ale_poisson() = 0;

  virtual void
  set_field_functions_ale_poisson() = 0;

  // elasticity type mesh motion
  virtual void
  set_parameters_ale_elasticity() = 0;

  virtual void
  set_boundary_descriptor_ale_elasticity() = 0;

  virtual void
  set_material_descriptor_ale_elasticity() = 0;

  virtual void
  set_field_functions_ale_elasticity() = 0;

  SpatialResolutionParameters resolution;
};
} // namespace FluidFSI

namespace FSI
{
template<int dim, typename Number>
class ApplicationBase
{
public:
  virtual void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    structure->add_parameters(prm);
    fluid->add_parameters(prm);
  }

  virtual ~ApplicationBase()
  {
  }

  std::shared_ptr<StructureFSI::ApplicationBase<dim, Number>> structure;
  std::shared_ptr<FluidFSI::ApplicationBase<dim, Number>>     fluid;
};

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_USER_INTERFACE_APPLICATION_BASE_H_ */
