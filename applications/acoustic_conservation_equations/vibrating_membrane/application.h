/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2023 by the ExaDG authors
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

#ifndef APPLICATIONS_ACOUSTIC_CONSERVATION_EQUATIONS_VIBRATING_MEMBRANE_APPLICATION_H_
#define APPLICATIONS_ACOUSTIC_CONSERVATION_EQUATIONS_VIBRATING_MEMBRANE_APPLICATION_H_

#include <deal.II/base/function.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/grid/grid_generator.h>

#include <exadg/grid/grid_utilities.h>
#include <exadg/grid/hyper_rectangle.h>

namespace ExaDG
{
namespace Acoustics
{
template<int dim>
class AnalyticalSolutionPressure : public dealii::Function<dim>
{
public:
  AnalyticalSolutionPressure(double const modes, double const speed_of_sound)
    : dealii::Function<dim>(1, 0.0), M(modes), c(speed_of_sound)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const) const final
  {
    double const t  = this->get_time();
    double const pi = dealii::numbers::PI;

    double result = std::cos(M * std::sqrt(dim) * pi * c * t);

    if constexpr(dim == 2)
      result *= std::sin(M * pi * p[0]) * std::sin(M * pi * p[1]);
    else if constexpr(dim == 3)
      result *= std::sin(M * pi * p[0]) * std::sin(M * pi * p[1]) * std::sin(M * pi * p[2]);

    return result;
  }

private:
  double const M, c;
};

template<int dim>
class AnalyticalSolutionVelocity : public dealii::Function<dim>
{
public:
  explicit AnalyticalSolutionVelocity(double const modes,
                                      double const speed_of_sound,
                                      double const density)
    : dealii::Function<dim>(dim, 0.0), M(modes), c(speed_of_sound), rho(density)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component) const final
  {
    double const t  = this->get_time();
    double const pi = dealii::numbers::PI;

    double result = -std::sin(M * std::sqrt(dim) * pi * c * t) / (std::sqrt(dim) * rho * c);

    if constexpr(dim == 2)
    {
      if(component == 0)
        result *= std::cos(M * pi * p[0]) * std::sin(M * pi * p[1]);
      else if(component == 1)
        result *= std::sin(M * pi * p[0]) * std::cos(M * pi * p[1]);
    }
    else if constexpr(dim == 3)
    {
      if(component == 0)
        result *= std::cos(M * pi * p[0]) * std::sin(M * pi * p[1]) * std::sin(M * pi * p[2]);
      else if(component == 1)
        result *= std::sin(M * pi * p[0]) * std::cos(M * pi * p[1]) * std::sin(M * pi * p[2]);
      else if(component == 2)
        result *= std::sin(M * pi * p[0]) * std::sin(M * pi * p[1]) * std::cos(M * pi * p[2]);
    }

    return rho * result;
  }

private:
  double const M, c, rho;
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
      // MATHEMATICAL MODEL
      prm.add_parameter("Formulation", this->param.formulation, "Formulation.");

      // PHYSICAL QUANTITIES
      prm.add_parameter("SpeedOfSound",
                        this->param.speed_of_sound,
                        "Speed of sound.",
                        dealii::Patterns::Double());

      prm.add_parameter("Density", density, "Density.", dealii::Patterns::Double());


      // TEMPORAL DISCRETIZATION
      prm.add_parameter("TimeIntegrationScheme",
                        this->param.calculation_of_time_step_size,
                        "How to calculate time step size.");

      prm.add_parameter("UserSpecifiedTimeStepSize",
                        this->param.time_step_size,
                        "UserSpecified Timestep size.",
                        dealii::Patterns::Double());

      prm.add_parameter("CFL", this->param.cfl, "CFL number.", dealii::Patterns::Double());

      prm.add_parameter("OrderTimeIntegrator",
                        this->param.order_time_integrator,
                        "Order of time integration.",
                        dealii::Patterns::Integer(1));

      // SPATIAL DISCRETIZATION
      prm.add_parameter("ElementType", element_type, "Element type: Hypercube, Simplex, or Mixed.");

      prm.add_parameter("TriangulationType", triangulation_type, "Type of triangulation used.");

      // RESTART
      prm.add_parameter("WriteRestart", write_restart, "Should restart files be written?");

      prm.add_parameter("ReadRestart", read_restart, "Is this a restarted simulation?");

      prm.add_parameter("RestartIdenticalDiscretization",
                        restart_identical_discretization,
                        "Is the discretization the same as in the restart files?");

      // APPLICATION SPECIFIC
      prm.add_parameter("RuntimeInNumberOfPeriods",
                        number_of_periods,
                        "Number of temporal oscillations during runtime.",
                        dealii::Patterns::Double(1.0e-12));

      prm.add_parameter("Modes", modes, "Number of Modes.", dealii::Patterns::Double(1.0e-12));
    }
    prm.leave_subsection();
  }

private:
  void
  set_parameters() final
  {
    // PHYSICAL QUANTITIES
    this->param.start_time = start_time;
    this->param.end_time   = number_of_periods * compute_period_duration();

    // TEMPORAL DISCRETIZATION
    this->param.start_with_low_order = false;

    // output of solver information
    this->param.solver_info_data.interval_time = (this->param.end_time - this->param.start_time);

    // SPATIAL DISCRETIZATION
    this->param.grid.triangulation_type = triangulation_type;
    this->param.grid.element_type       = element_type;
    this->param.mapping_degree          = 1;
    this->param.degree_p                = this->param.degree_u;
    this->param.degree_u                = this->param.degree_p;

    // restart
    this->param.restarted_simulation       = read_restart;
    this->param.restart_data.write_restart = write_restart;
    // write restart after 80% of the simulation time
    this->param.restart_data.interval_time = (this->param.end_time - this->param.start_time) * 0.8;
    this->param.restart_data.directory_coarse_triangulation = this->output_parameters.directory;
    this->param.restart_data.directory                      = this->output_parameters.directory;
    this->param.restart_data.filename = this->output_parameters.filename + "_restart";
    this->param.restart_data.discretization_identical = restart_identical_discretization;
  }

  void
  create_grid(Grid<dim> & grid, std::shared_ptr<dealii::Mapping<dim>> & mapping) final
  {
    auto const lambda_create_triangulation =
      [&](dealii::Triangulation<dim, dim> & tria,
          std::vector<dealii::GridTools::PeriodicFacePair<
            typename dealii::Triangulation<dim>::cell_iterator>> & /*periodic_face_pairs*/,
          unsigned int const global_refinements,
          std::vector<unsigned int> const & /* vector_local_refinements*/) {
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

        for(const auto & face : tria.active_face_iterators())
          if(face->at_boundary())
            face->set_boundary_id(1);

        tria.refine_global(global_refinements);
      };

    GridUtilities::create_triangulation<dim>(
      grid, this->mpi_comm, this->param.grid, lambda_create_triangulation, {});

    GridUtilities::create_mapping(mapping,
                                  this->param.grid.element_type,
                                  this->param.mapping_degree);
  }

  void
  set_boundary_descriptor() final
  {
    this->boundary_descriptor->pressure_dbc.insert(std::make_pair(
      1, std::make_shared<AnalyticalSolutionPressure<dim>>(modes, this->param.speed_of_sound)));
  }

  void
  set_field_functions() final
  {
    this->field_functions->initial_solution_pressure =
      std::make_shared<AnalyticalSolutionPressure<dim>>(modes, this->param.speed_of_sound);

    this->field_functions->initial_solution_velocity =
      std::make_shared<AnalyticalSolutionVelocity<dim>>(modes, this->param.speed_of_sound, density);

    this->field_functions->right_hand_side =
      std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
  }

  std::shared_ptr<PostProcessorBase<dim, Number>>
  create_postprocessor() final
  {
    PostProcessorData<dim> pp_data;

    // write output for visualization of results
    pp_data.output_data.time_control_data.is_active  = this->output_parameters.write;
    pp_data.output_data.time_control_data.start_time = start_time;
    pp_data.output_data.time_control_data.trigger_interval =
      (this->param.end_time - start_time) / 20.0;
    pp_data.output_data.directory      = this->output_parameters.directory + "vtu/";
    pp_data.output_data.filename       = this->output_parameters.filename;
    pp_data.output_data.write_pressure = true;
    pp_data.output_data.write_velocity = true;
    // Higher-order output is not available for 3D simplices and mixed meshes.
    pp_data.output_data.write_higher_order = not(
      (element_type == ElementType::Simplex and dim == 3) or element_type == ElementType::Mixed);
    pp_data.output_data.degree = this->param.degree_u;

    // pointwise output
    pp_data.pointwise_output_data.time_control_data.is_active  = false;
    pp_data.pointwise_output_data.time_control_data.start_time = start_time;
    pp_data.pointwise_output_data.time_control_data.end_time   = this->param.end_time;
    pp_data.pointwise_output_data.time_control_data.trigger_interval =
      (this->param.end_time - start_time) / 1000.0;
    pp_data.pointwise_output_data.directory =
      this->output_parameters.directory + "pointwise_output/";
    pp_data.pointwise_output_data.filename       = this->output_parameters.filename;
    pp_data.pointwise_output_data.write_pressure = true;
    pp_data.pointwise_output_data.write_velocity = true;
    pp_data.pointwise_output_data.update_points_before_evaluation = false;
    dealii::Point<dim> evaluation_point;
    evaluation_point[0] = 0.5 * (right - left);
    evaluation_point[1] = 0.5 * (right - left);
    pp_data.pointwise_output_data.evaluation_points.push_back(evaluation_point);

    // calculation of pressure error
    pp_data.error_data_p.time_control_data.is_active        = true;
    pp_data.error_data_p.time_control_data.start_time       = start_time;
    pp_data.error_data_p.time_control_data.trigger_interval = (this->param.end_time - start_time);
    pp_data.error_data_p.analytical_solution =
      std::make_shared<AnalyticalSolutionPressure<dim>>(modes, this->param.speed_of_sound);
    pp_data.error_data_p.calculate_relative_errors = false; // at some times the solution is 0
    pp_data.error_data_p.name                      = "pressure";

    // ... velocity error
    pp_data.error_data_u.time_control_data.is_active        = true;
    pp_data.error_data_u.time_control_data.start_time       = start_time;
    pp_data.error_data_u.time_control_data.trigger_interval = (this->param.end_time - start_time);
    pp_data.error_data_u.analytical_solution =
      std::make_shared<AnalyticalSolutionVelocity<dim>>(modes, this->param.speed_of_sound, density);
    pp_data.error_data_u.calculate_relative_errors = false; // at some times the solution is 0
    pp_data.error_data_u.name                      = "velocity";

    // sound energy calculation
    pp_data.sound_energy_data.time_control_data.is_active  = false;
    pp_data.sound_energy_data.time_control_data.start_time = this->param.start_time;
    pp_data.sound_energy_data.density                      = density;
    pp_data.sound_energy_data.speed_of_sound               = this->param.speed_of_sound;
    pp_data.sound_energy_data.time_control_data.trigger_every_time_steps = 1;
    pp_data.sound_energy_data.directory = this->output_parameters.directory + "sound_energy/";

    std::shared_ptr<PostProcessorBase<dim, Number>> pp;
    pp.reset(new PostProcessor<dim, Number>(pp_data, this->mpi_comm));

    return pp;
  }

  // problem specific parameters like physical dimensions, etc.
  double modes             = 2.0;
  double number_of_periods = 1.0;
  double density           = 1.0;

  double
  compute_period_duration()
  {
    AssertThrow(this->param.speed_of_sound > 0.0, dealii::ExcMessage("speed_of_sound not set."));
    return 2.0 / (modes * std::sqrt(dim) * this->param.speed_of_sound);
  }

  double const left  = 0.0;
  double const right = 1.0;

  double const start_time = 0.0;

  ElementType       element_type       = ElementType::Hypercube;
  TriangulationType triangulation_type = TriangulationType::Distributed;

  bool write_restart                    = false;
  bool read_restart                     = false;
  bool restart_identical_discretization = false;
};

} // namespace Acoustics

} // namespace ExaDG

#include <exadg/acoustic_conservation_equations/user_interface/implement_get_application.h>

#endif /* APPLICATIONS_ACOUSTIC_CONSERVATION_EQUATIONS_VIBRATING_MEMBRANE_APPLICATION_H_ */
