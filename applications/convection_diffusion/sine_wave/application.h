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

#ifndef APPLICATIONS_CONVECTION_DIFFUSION_SINE_WAVE_APPLICATION_H_
#define APPLICATIONS_CONVECTION_DIFFUSION_SINE_WAVE_APPLICATION_H_

// test case for a purely convective problem or a convection-diffusion problem
// sine wave that is advected from left to right by a constant velocity field,
// and damped if the diffusivity is not zero

#include <exadg/grid/hyper_rectangle.h>
#include <exadg/grid/mesh_movement_functions.h>

namespace ExaDG
{
namespace ConvDiff
{
template<int dim>
class Solution : public dealii::Function<dim>
{
public:
  Solution(double const diffusivity, unsigned int const n_components = 1, double const time = 0.)
    : dealii::Function<dim>(n_components, time), diffusivity(diffusivity)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/) const final
  {
    double t = this->get_time();

    double const pi = dealii::numbers::PI;

    double result = std::sin(pi * (p[0] - t)) * std::exp(-diffusivity * pi * pi * t);

    return result;
  }

private:
  double const diffusivity;
};

/**
 * Normal derivative of the solution at the right boundary, where the normal
 * vector points in x-direction.
 */
template<int dim>
class NeumannBC : public dealii::Function<dim>
{
public:
  NeumannBC(double const diffusivity) : dealii::Function<dim>(1, 0.0), diffusivity(diffusivity)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const /*component*/) const final
  {
    double const t  = this->get_time();
    double const pi = dealii::numbers::PI;

    return pi * std::cos(pi * (p[0] - t)) * std::exp(-diffusivity * pi * pi * t);
  }

private:
  double const diffusivity;
};

template<int dim, typename Number>
class Application : public ApplicationBase<dim, Number>
{
public:
  Application(std::string input_file, MPI_Comm const & comm)
    : ApplicationBase<dim, Number>(input_file, comm)
  {
  }

  void
  add_parameters(dealii::ParameterHandler & prm) final
  {
    ApplicationBase<dim, Number>::add_parameters(prm);

    prm.enter_subsection("Application");
    {
      prm.add_parameter("WriteRestart", write_restart, "Should restart files be written?");
      prm.add_parameter("ReadRestart", read_restart, "Is this a restarted simulation?");
      prm.add_parameter("RestartIdenticalDiscretization",
                        restart_identical_discretization,
                        "Is the discretization the same as in the restart files?");
      prm.add_parameter("ElementType", element_type, "Element type: Hypercube, Simplex, or Mixed.");
      prm.add_parameter("MappingDegree", mapping_degree, "Polynomial degree of the mapping.");
      prm.add_parameter("Diffusivity", diffusivity, "Diffusivity, purely convective if zero.");
      prm.add_parameter("EndTime", end_time, "End time of the simulation.");
      prm.add_parameter("TimeStepSize", time_step_size, "Constant time step size for BDF.");
      prm.add_parameter("TemporalDiscretization",
                        temporal_discretization,
                        "Temporal discretization: ExplRK or BDF.");
      prm.add_parameter("TreatmentOfConvectiveTerm",
                        treatment_of_convective_term,
                        "Treatment of the convective term: Explicit or Implicit.");
      prm.add_parameter("Preconditioner", preconditioner, "Preconditioner for implicit problems.");
      prm.add_parameter("VelocityInDoFVector",
                        velocity_in_dof_vector,
                        "Store the analytical velocity field in a DoF vector.");
    }
    prm.leave_subsection();
  }

private:
  void
  set_parameters() final
  {
    // MATHEMATICAL MODEL
    this->param.problem_type = ProblemType::Unsteady;
    this->param.equation_type =
      diffusivity > 0.0 ? EquationType::ConvectionDiffusion : EquationType::Convection;
    this->param.analytical_velocity_field   = true;
    this->param.right_hand_side             = false;
    this->param.ale_formulation             = ale;
    this->param.formulation_convective_term = FormulationConvectiveTerm::ConvectiveFormulation;

    // PHYSICAL QUANTITIES
    this->param.start_time  = start_time;
    this->param.end_time    = end_time;
    this->param.diffusivity = diffusivity;

    // TEMPORAL DISCRETIZATION
    this->param.temporal_discretization      = temporal_discretization;
    this->param.time_integrator_rk           = TimeIntegratorRK::ExplRK3Stage7Reg2;
    this->param.treatment_of_convective_term = treatment_of_convective_term;
    this->param.adaptive_time_stepping = temporal_discretization == TemporalDiscretization::ExplRK;
    this->param.order_time_integrator  = 2;
    this->param.start_with_low_order   = false;
    this->param.calculation_of_time_step_size =
      temporal_discretization == TemporalDiscretization::BDF ? TimeStepCalculation::UserSpecified :
      diffusivity > 0.0 ? TimeStepCalculation::CFLAndDiffusion :
                          TimeStepCalculation::CFL;
    this->param.time_step_size   = time_step_size;
    this->param.cfl              = 0.2;
    this->param.diffusion_number = 0.01;

    // SPATIAL DISCRETIZATION
    this->param.grid.triangulation_type           = element_type == ElementType::Hypercube ?
                                                      TriangulationType::Distributed :
                                                      TriangulationType::FullyDistributed;
    this->param.grid.element_type                 = element_type;
    this->param.grid.create_coarse_triangulations = element_type != ElementType::Hypercube;
    this->param.mapping_degree                    = mapping_degree;
    this->param.mapping_degree_coarse_grids       = this->param.mapping_degree;

    // convective term
    this->param.numerical_flux_convective_operator =
      NumericalFluxConvectiveOperator::LaxFriedrichsFlux;

    // viscous term
    this->param.IP_factor = 1.0;

    // SOLVER
    this->param.solver_data    = SolverData(1e4, 1.e-20, 1.e-6, LinearSolver::GMRES, 100);
    this->param.preconditioner = preconditioner;
    this->param.mg_operator_type =
      treatment_of_convective_term == TreatmentOfConvectiveTerm::Implicit ?
        MultigridOperatorType::ReactionConvectionDiffusion :
        MultigridOperatorType::ReactionDiffusion;
    // use default parameters of multigrid preconditioner

    // output of solver information
    this->param.solver_info_data.interval_time = (end_time - start_time) / 20;

    // NUMERICAL PARAMETERS
    this->param.use_combined_operator                   = true;
    this->param.store_analytical_velocity_in_dof_vector = velocity_in_dof_vector;

    // restart
    this->param.restarted_simulation       = read_restart;
    this->param.restart_data.write_restart = write_restart;
    // write restart every 40% of the simulation time
    this->param.restart_data.interval_time = (this->param.end_time - this->param.start_time) * 0.4;
    this->param.restart_data.interval_wall_time             = 1.e6;
    this->param.restart_data.interval_time_steps            = 1e8;
    this->param.restart_data.directory_coarse_triangulation = this->output_parameters.directory;
    this->param.restart_data.directory                      = this->output_parameters.directory;
    this->param.restart_data.filename = this->output_parameters.filename + "_restart";

    this->param.restart_data.discretization_identical     = restart_identical_discretization;
    this->param.restart_data.consider_mapping_write       = true;
    this->param.restart_data.consider_mapping_read_source = true;

    this->param.restart_data.rpe_rtree_level            = 0;
    this->param.restart_data.rpe_tolerance_unit_cell    = 1e-6;
    this->param.restart_data.rpe_enforce_unique_mapping = false;
  }

  void
  create_grid(Grid<dim> &                                       grid,
              std::shared_ptr<dealii::Mapping<dim>> &           mapping,
              std::shared_ptr<MultigridMappings<dim, Number>> & multigrid_mappings) final
  {
    (void)mapping;
    (void)multigrid_mappings;

    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim, dim> &                        tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> & periodic_face_pairs,
          unsigned int const                                       global_refinements,
          std::vector<unsigned int> const &                        vector_local_refinements) {
        (void)periodic_face_pairs;
        (void)vector_local_refinements;

        // hypercube volume is [left,right]^dim
        if(element_type == ElementType::Hypercube)
        {
          dealii::GridGenerator::hyper_cube(tria, left, right);
        }
        else
        {
          dealii::Point<dim> p1, p2;
          for(unsigned int d = 0; d < dim; ++d)
          {
            p1[d] = left;
            p2[d] = right;
          }
          // four layers in the last direction contain all types of cells in 3d
          std::vector<unsigned int> repetitions(dim, 2);
          if(element_type == ElementType::Mixed and dim == 3)
            repetitions[dim - 1] = 4;
          create_subdivided_hyper_rectangle(tria, repetitions, p1, p2, element_type);
        }

        // set boundary id of 1 at right boundary (outflow)
        for(auto cell : tria)
        {
          for(auto const & f : cell.face_indices())
          {
            if((std::fabs(cell.face(f)->center()(0) - right) < 1e-12))
              cell.face(f)->set_boundary_id(1);
          }
        }

        // Save the *coarse* triangulation for later deserialization.
        if(write_restart and this->param.grid.triangulation_type == TriangulationType::Serial)
        {
          save_coarse_triangulation<dim>(this->param.restart_data, tria);
        }

        tria.refine_global(global_refinements);
      };

    GridUtilities::create_triangulation_with_multigrid<dim>(grid,
                                                            this->mpi_comm,
                                                            this->param.grid,
                                                            this->param.involves_h_multigrid(),
                                                            lambda_create_triangulation,
                                                            {} /* no local refinements */);

    // mappings
    GridUtilities::create_mapping_with_multigrid(mapping,
                                                 multigrid_mappings,
                                                 this->param.grid.element_type,
                                                 this->param.mapping_degree,
                                                 this->param.mapping_degree_coarse_grids,
                                                 this->param.involves_h_multigrid());
  }

  std::shared_ptr<dealii::Function<dim>>
  create_mesh_movement_function() final
  {
    std::shared_ptr<dealii::Function<dim>> mesh_motion;

    MeshMovementData<dim> data;
    data.temporal                       = MeshMovementAdvanceInTime::Sin;
    data.shape                          = MeshMovementShape::SineZeroAtBoundary; // SineAligned;
    data.dimensions[0]                  = std::abs(right - left);
    data.dimensions[1]                  = std::abs(right - left);
    data.amplitude                      = 0.08 * (right - left); // A_max = (right-left)/(2*pi)
    data.period                         = end_time;
    data.t_start                        = 0.0;
    data.t_end                          = end_time;
    data.spatial_number_of_oscillations = 1.0;
    mesh_motion.reset(new CubeMeshMovementFunctions<dim>(data));

    return mesh_motion;
  }

  void
  set_boundary_descriptor() final
  {
    typedef typename std::pair<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      pair;

    this->boundary_descriptor->dirichlet_bc.insert(pair(0, new Solution<dim>(diffusivity)));
    if(diffusivity > 0.0)
      this->boundary_descriptor->neumann_bc.insert(pair(1, new NeumannBC<dim>(diffusivity)));
    else
      this->boundary_descriptor->neumann_bc.insert(
        pair(1, new dealii::Functions::ZeroFunction<dim>(1)));
  }


  void
  set_field_functions() final
  {
    this->field_functions->initial_solution.reset(new Solution<dim>(diffusivity));
    this->field_functions->right_hand_side.reset(new dealii::Functions::ZeroFunction<dim>(1));
    std::vector<double> velocity = std::vector<double>(dim, 0.0);
    velocity[0]                  = 1.0;
    this->field_functions->velocity.reset(new dealii::Functions::ConstantFunction<dim>(velocity));
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;
    pp_data.output_data.time_control_data.is_active        = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time       = start_time;
    pp_data.output_data.time_control_data.trigger_interval = (end_time - start_time) / 100.0;
    pp_data.output_data.directory = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename  = this->output_parameters.filename;
    pp_data.output_data.degree    = this->param.degree;
    // Higher-order output is not available for 3D simplices and mixed meshes.
    pp_data.output_data.write_higher_order = not(
      (element_type == ElementType::Simplex and dim == 3) or element_type == ElementType::Mixed);

    pp_data.error_data.time_control_data.is_active        = true;
    pp_data.error_data.time_control_data.start_time       = start_time;
    pp_data.error_data.time_control_data.trigger_interval = (end_time - start_time) / 20.0;
    pp_data.error_data.analytical_solution.reset(new Solution<dim>(diffusivity, 1));

    std::shared_ptr<PostProcessorBase<dim, Number>> pp;
    pp.reset(new PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return pp;
  }

  double const start_time = 0.0;
  double       end_time   = 8.0;

  double const left  = -1.0;
  double const right = +1.0;

  bool const ale = false;

  bool read_restart                     = false;
  bool write_restart                    = false;
  bool restart_identical_discretization = false;

  ElementType  element_type   = ElementType::Hypercube;
  unsigned int mapping_degree = 1;

  double diffusivity    = 0.0;
  double time_step_size = 1.0e-1;

  TemporalDiscretization    temporal_discretization      = TemporalDiscretization::ExplRK;
  TreatmentOfConvectiveTerm treatment_of_convective_term = TreatmentOfConvectiveTerm::Explicit;
  Preconditioner            preconditioner               = Preconditioner::InverseMassMatrix;

  bool velocity_in_dof_vector = false;
};

} // namespace ConvDiff

} // namespace ExaDG

#include <exadg/convection_diffusion/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_CONVECTION_DIFFUSION_SINE_WAVE_APPLICATION_H_ */
