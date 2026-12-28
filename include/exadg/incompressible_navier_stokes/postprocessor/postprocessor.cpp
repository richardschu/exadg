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

// C/C++
#include <iomanip>
#include <iostream>
#include <sstream>

// boost

// ExaDG
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/utilities/evaluate_convergence_study.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
PostProcessor<dim, Number>::PostProcessor(PostProcessorData<dim> const & postprocessor_data,
                                          MPI_Comm const &               comm)
  : mpi_comm(comm),
    pp_data(postprocessor_data),
    output_generator(comm),
    pointwise_output_generator(comm),
    error_calculator_u(comm),
    error_calculator_p(comm),
    lift_and_drag_calculator(comm),
    pressure_difference_calculator(comm),
    div_and_mass_error_calculator(comm),
    kinetic_energy_calculator(comm),
    kinetic_energy_spectrum_calculator(comm),
    line_plot_calculator(comm),
    particle_calculator(comm)
{
}

template<int dim, typename Number>
PostProcessor<dim, Number>::~PostProcessor()
{
  // Evaluate the convergence study.
  std::vector<std::string> error_directories;
  if(pp_data.error_data_u.compute_convergence_table)
    error_directories.push_back(pp_data.error_data_u.directory);
  if(pp_data.error_data_p.compute_convergence_table)
    error_directories.push_back(pp_data.error_data_p.directory);

  evaluate_convergence_study(mpi_comm, error_directories);
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::setup(Operator const & pde_operator, bool const restarted_simulation)
{
  navier_stokes_operator = &pde_operator;

  time_control_mean_velocity.setup(pp_data.output_data.mean_velocity, restarted_simulation);

  initialize_derived_fields();

  output_generator.setup(navier_stokes_operator->get_dof_handler_u(),
                         navier_stokes_operator->get_dof_handler_p(),
                         *navier_stokes_operator->get_mapping(),
                         pp_data.output_data,
                         restarted_simulation);

  pointwise_output_generator.setup(navier_stokes_operator->get_dof_handler_u(),
                                   navier_stokes_operator->get_dof_handler_p(),
                                   *navier_stokes_operator->get_mapping(),
                                   pp_data.pointwise_output_data,
                                   restarted_simulation);

  error_calculator_u.setup(navier_stokes_operator->get_dof_handler_u(),
                           *navier_stokes_operator->get_mapping(),
                           pp_data.error_data_u,
                           restarted_simulation);

  error_calculator_p.setup(navier_stokes_operator->get_dof_handler_p(),
                           *navier_stokes_operator->get_mapping(),
                           pp_data.error_data_p,
                           restarted_simulation);

  lift_and_drag_calculator.setup(navier_stokes_operator->get_dof_handler_u(),
                                 navier_stokes_operator->get_matrix_free(),
                                 navier_stokes_operator->get_dof_index_velocity(),
                                 navier_stokes_operator->get_dof_index_pressure(),
                                 navier_stokes_operator->get_quad_index_velocity_standard(),
                                 pp_data.lift_and_drag_data,
                                 restarted_simulation);

  pressure_difference_calculator.setup(navier_stokes_operator->get_dof_handler_p(),
                                       *navier_stokes_operator->get_mapping(),
                                       pp_data.pressure_difference_data,
                                       restarted_simulation);

  div_and_mass_error_calculator.setup(navier_stokes_operator->get_matrix_free(),
                                      navier_stokes_operator->get_dof_index_velocity(),
                                      navier_stokes_operator->get_quad_index_velocity_standard(),
                                      pp_data.mass_data,
                                      restarted_simulation);

  kinetic_energy_calculator.setup(*navier_stokes_operator,
                                  navier_stokes_operator->get_matrix_free(),
                                  navier_stokes_operator->get_dof_index_velocity(),
                                  navier_stokes_operator->get_quad_index_velocity_standard(),
                                  pp_data.kinetic_energy_data,
                                  restarted_simulation);

  kinetic_energy_spectrum_calculator.setup(navier_stokes_operator->get_matrix_free(),
                                           navier_stokes_operator->get_dof_handler_u(),
                                           pp_data.kinetic_energy_spectrum_data,
                                           restarted_simulation);

  particle_calculator.setup(navier_stokes_operator->get_dof_handler_u(),
                            *navier_stokes_operator->get_mapping(),
                            pp_data.particle_data,
                            restarted_simulation);

  line_plot_calculator.setup(navier_stokes_operator->get_dof_handler_u(),
                             navier_stokes_operator->get_dof_handler_p(),
                             *navier_stokes_operator->get_mapping(),
                             pp_data.line_plot_data,
                             restarted_simulation);

  network = navier_stokes_operator->get_boundary_descriptor()->get_reduced_order_network();
  if(network != nullptr)
    network->setup_output(restarted_simulation);

  windkessel_boundaries =
    navier_stokes_operator->get_boundary_descriptor()->pressure->collect_windkessel_boundaries();
  windkessel_flow_rates.clear();
  windkessel_flow_rate_calculator.reset();

  if(not windkessel_boundaries.empty())
  {
    for(auto const & wk : windkessel_boundaries)
    {
      windkessel_flow_rates.insert({wk->get_boundary_id(), static_cast<Number>(0.0)});
      windkessel_flow_rates.insert({wk->get_reference_id(), static_cast<Number>(0.0)});
    }

    windkessel_flow_rate_data.calculate     = true;
    windkessel_flow_rate_data.write_to_file = false;
    windkessel_flow_rate_data.directory     = ".";

    windkessel_flow_rate_calculator = std::make_unique<FlowRateCalculator<dim, Number>>(
      navier_stokes_operator->get_matrix_free(),
      navier_stokes_operator->get_dof_index_velocity(),
      navier_stokes_operator->get_quad_index_velocity_standard(),
      windkessel_flow_rate_data,
      mpi_comm);
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::prepare_coarsening_and_refinement()
{
  mean_velocity_transfer.reset();
  mean_velocity_was_available = false;

  if(pp_data.output_data.mean_velocity.is_active and mean_velocity.is_initialized())
  {
    mean_velocity_was_available = mean_velocity.has_valid_solution();
    mean_velocity_transfer =
      std::make_shared<SolutionTransfer<dim, VectorType>>(navier_stokes_operator->get_dof_handler_u());
    std::vector<VectorType *> ptrs = {&mean_velocity.get_nonconst()};
    mean_velocity_transfer->prepare_coarsening_and_refinement(ptrs);
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::setup_after_coarsening_and_refinement()
{
  // The line plots evaluate the solution at the points anew in each call.
  AssertThrow(not pp_data.kinetic_energy_spectrum_data.time_control_data.is_active and
                not pp_data.particle_data.time_control_data.is_active,
              dealii::ExcMessage("The kinetic energy spectrum and the particle tracking do not "
                                 "support adaptive mesh refinement."));

  initialize_derived_fields();

  pointwise_output_generator.setup_after_coarsening_and_refinement();

  lift_and_drag_calculator.update_matrix_free(
    navier_stokes_operator->get_matrix_free(),
    navier_stokes_operator->get_dof_index_velocity(),
    navier_stokes_operator->get_dof_index_pressure(),
    navier_stokes_operator->get_quad_index_velocity_standard());

  div_and_mass_error_calculator.update_matrix_free(
    navier_stokes_operator->get_matrix_free(),
    navier_stokes_operator->get_dof_index_velocity(),
    navier_stokes_operator->get_quad_index_velocity_standard());

  kinetic_energy_calculator.update_matrix_free(
    navier_stokes_operator->get_matrix_free(),
    navier_stokes_operator->get_dof_index_velocity(),
    navier_stokes_operator->get_quad_index_velocity_standard());

  if(not windkessel_boundaries.empty())
  {
    windkessel_flow_rate_calculator = std::make_unique<FlowRateCalculator<dim, Number>>(
      navier_stokes_operator->get_matrix_free(),
      navier_stokes_operator->get_dof_index_velocity(),
      navier_stokes_operator->get_quad_index_velocity_standard(),
      windkessel_flow_rate_data,
      mpi_comm);
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::interpolate_after_coarsening_and_refinement()
{
  if(mean_velocity_transfer != nullptr)
  {
    std::vector<VectorType *>                 ptrs            = {&mean_velocity.get_nonconst()};
    dealii::AffineConstraints<Number> const * constraints_ptr =
      navier_stokes_operator->get_parameters().spatial_discretization ==
          SpatialDiscretization::HDIV ?
        &navier_stokes_operator->get_constraint_u() :
        nullptr;
    mean_velocity_transfer->interpolate_after_coarsening_and_refinement(ptrs, constraints_ptr);
    mean_velocity.set_available(mean_velocity_was_available);
    mean_velocity_transfer.reset();
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::do_postprocessing(VectorType const &     velocity,
                                              VectorType const &     pressure,
                                              double const           time,
                                              types::time_step const time_step_number)
{
  invalidate_derived_fields();

  /*
   *  compute mean velocity
   */
  if(time_control_mean_velocity.needs_evaluation(time, time_step_number))
  {
    AssertThrow(Utilities::is_unsteady_timestep(time_step_number),
                dealii::ExcMessage(
                  "Calculating mean velocity does not make sense for steady problems."));

    mean_velocity.evaluate(velocity);
  }


  /*
   *  write output
   */
  if(output_generator.time_control.needs_evaluation(time, time_step_number))
  {
    std::vector<dealii::ObserverPointer<SolutionField<dim, Number>>> additional_fields_vtu;
    if(pp_data.output_data.write_vorticity)
    {
      vorticity.evaluate(velocity);
      additional_fields_vtu.push_back(&vorticity);
    }
    if(pp_data.output_data.write_vorticity_magnitude)
    {
      vorticity_magnitude.evaluate(vorticity.evaluate_get(velocity));
      additional_fields_vtu.push_back(&vorticity_magnitude);
    }
    if(pp_data.output_data.write_streamfunction)
    {
      streamfunction.evaluate(vorticity.evaluate_get(velocity));
      additional_fields_vtu.push_back(&streamfunction);
    }
    if(pp_data.output_data.write_divergence)
    {
      divergence.evaluate(velocity);
      additional_fields_vtu.push_back(&divergence);
    }
    if(pp_data.output_data.write_shear_rate)
    {
      shear_rate.evaluate(velocity);
      additional_fields_vtu.push_back(&shear_rate);
    }
    if(pp_data.output_data.write_viscosity)
    {
      viscosity.evaluate(velocity);
      additional_fields_vtu.push_back(&viscosity);
    }
    if(pp_data.output_data.write_velocity_magnitude)
    {
      velocity_magnitude.evaluate(velocity);
      additional_fields_vtu.push_back(&velocity_magnitude);
    }
    if(pp_data.output_data.write_q_criterion)
    {
      q_criterion.evaluate(velocity);
      additional_fields_vtu.push_back(&q_criterion);
    }
    if(pp_data.output_data.mean_velocity.is_active)
    {
      additional_fields_vtu.push_back(&mean_velocity);
    }
    if(pp_data.output_data.write_cfl)
    {
      cfl_vector.evaluate(velocity);
      additional_fields_vtu.push_back(&cfl_vector);
    }

    output_generator.evaluate(velocity,
                              pressure,
                              additional_fields_vtu,
                              time,
                              Utilities::is_unsteady_timestep(time_step_number));
  }

  /*
   *  write pointwise output
   */
  if(pointwise_output_generator.time_control.needs_evaluation(time, time_step_number))
  {
    pointwise_output_generator.evaluate(velocity,
                                        pressure,
                                        time,
                                        Utilities::is_unsteady_timestep(time_step_number));
  }

  /*
   *  calculate error
   */
  if(error_calculator_u.time_control.needs_evaluation(time, time_step_number))
    error_calculator_u.evaluate(velocity, time, Utilities::is_unsteady_timestep(time_step_number));
  if(error_calculator_p.time_control.needs_evaluation(time, time_step_number))
    error_calculator_p.evaluate(pressure, time, Utilities::is_unsteady_timestep(time_step_number));

  /*
   *  calculation of lift and drag coefficients
   */
  if(lift_and_drag_calculator.time_control.needs_evaluation(time, time_step_number))
    lift_and_drag_calculator.evaluate(velocity, pressure, time);

  /*
   *  calculation of pressure difference
   */
  if(pressure_difference_calculator.time_control.needs_evaluation(time, time_step_number))
    pressure_difference_calculator.evaluate(pressure, time);

  /*
   *  Analysis of divergence and mass error
   */
  if(div_and_mass_error_calculator.time_control.needs_evaluation(time, time_step_number))
  {
    div_and_mass_error_calculator.evaluate(velocity,
                                           time,
                                           Utilities::is_unsteady_timestep(time_step_number));
  }

  /*
   *  calculation of kinetic energy
   */
  if(kinetic_energy_calculator.time_control.needs_evaluation(time, time_step_number))
  {
    kinetic_energy_calculator.evaluate(velocity,
                                       time,
                                       Utilities::is_unsteady_timestep(time_step_number));
  }

  /*
   *  calculation of kinetic energy spectrum
   */
  if(kinetic_energy_spectrum_calculator.time_control.needs_evaluation(time, time_step_number))
  {
    kinetic_energy_spectrum_calculator.evaluate(velocity,
                                                time,
                                                Utilities::is_unsteady_timestep(time_step_number));
  }

  /*
   *  calculation of particle trajectory
   *  `is_active` only controls output, particles are advanced every timestep but only printed
   * sometimes
   */
  if(pp_data.particle_data.time_control_data.is_active)
  {
    particle_calculator.evaluate(
      velocity, time, particle_calculator.time_control.needs_evaluation(time, time_step_number));
  }

  /*
   *  Evaluate fields along lines
   */
  if(line_plot_calculator.time_control.needs_evaluation(time, time_step_number))
    line_plot_calculator.evaluate(velocity, pressure);

  /*
   *  Reduced-order models at the outlets
   */
  if(network != nullptr and network->needs_output(time, time_step_number))
  {
    auto const & port_operators = navier_stokes_operator->get_reduced_order_port_operators();

    std::vector<double> flow_rates, mean_pressures, areas;
    port_operators.compute_flow_rates(velocity, flow_rates);
    port_operators.compute_port_mean_pressures_and_areas(pressure, mean_pressures, areas);
    network->write_output(time, flow_rates, mean_pressures, areas);
  }

  /*
   *  Update / integrate Windkessel 0D outlet models
   */
  if(not windkessel_boundaries.empty())
  {
    windkessel_flow_rate_calculator->calculate_flow_rates(velocity, time, windkessel_flow_rates);
    navier_stokes_operator->get_reduced_order_port_operators().subtract_flow_rate_divergence(
      windkessel_flow_rates);

    for(auto & wk : windkessel_boundaries)
    {
      double const q_i   = static_cast<double>(windkessel_flow_rates.at(wk->get_boundary_id()));
      double const q_ref = static_cast<double>(windkessel_flow_rates.at(wk->get_reference_id()));

      if(not wk->is_time_integrator_managed())
      {
        wk->set_flow_rates(q_i, q_ref);
        wk->update_current_time(time);
        wk->integrate_windkessel();
      }
      else
      {
        wk->set_reported_flow_rates(q_i, q_ref, time);
      }
    }
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::write_windkessel_restart_state(JsonMetadata & state) const
{
  state.put("n_windkessel_boundaries", static_cast<unsigned int>(windkessel_boundaries.size()));
  for(unsigned int i = 0; i < windkessel_boundaries.size(); ++i)
  {
    JsonMetadata state_i;
    windkessel_boundaries[i]->write_restart_state(state_i);
    state.put("windkessel_" + std::to_string(i), state_i);
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::read_windkessel_restart_state(JsonMetadata const & state)
{
  unsigned int const n_wk = state.get_integer<unsigned int>("n_windkessel_boundaries");
  AssertThrow(n_wk == windkessel_boundaries.size(),
              dealii::ExcMessage("The number of Windkessel boundaries changed at restart."));
  for(unsigned int i = 0; i < windkessel_boundaries.size(); ++i)
    windkessel_boundaries[i]->read_restart_state(
      state.get_child("windkessel_" + std::to_string(i)));
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::log_windkessel_restart_state(std::string const & action,
                                                         std::string const & caller_name) const
{
  dealii::ConditionalOStream pcout(std::cout,
                                   dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);
  for(auto const & wk : windkessel_boundaries)
  {
    std::ostringstream line;
    line << "  " << caller_name << ": restart state " << action << " for Windkessel boundary "
         << wk->get_boundary_id() << ": t = " << std::scientific << std::setprecision(10)
         << wk->get_time() << ", p = " << wk->get_pressure() << "\n";
    pcout << line.str();
  }
}

template<int dim, typename Number>
std::string
PostProcessor<dim, Number>::get_restart_state() const
{
  bool const write_network = network != nullptr and network->has_restart_state();

  std::vector<double> const & flow_rate_change =
    navier_stokes_operator->get_reduced_order_port_operators().get_flow_rate_change();

  if(windkessel_boundaries.empty() and not write_network)
    return std::string();

  JsonMetadata state("State of the reduced-order models at the outlets.");
  if(not windkessel_boundaries.empty())
  {
    write_windkessel_restart_state(state);
    log_windkessel_restart_state("written", "PostProcessor");
  }
  if(write_network)
  {
    JsonMetadata state_network;
    network->write_restart_state(state_network);
    state.put("network", state_network);
  }
  if(not flow_rate_change.empty())
    state.put("outlet_flow_rate_change", flow_rate_change);
  std::vector<double> const & flow_rate_divergence =
    navier_stokes_operator->get_reduced_order_port_operators().get_flow_rate_divergence();
  if(not flow_rate_divergence.empty())
    state.put("outlet_flow_rate_divergence", flow_rate_divergence);
  return state.to_string();
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::set_restart_state(std::string const & state)
{
  bool const read_network = network != nullptr and network->has_restart_state();

  AssertThrow(not read_network or not state.empty(),
              dealii::ExcMessage("The restart files do not contain the state of the network."));
  if(state.empty())
    return;

  JsonMetadata const metadata = JsonMetadata::from_string(state);
  if(not windkessel_boundaries.empty())
  {
    read_windkessel_restart_state(metadata);
    log_windkessel_restart_state("read", "PostProcessor");
  }
  if(read_network)
    network->read_restart_state(metadata.get_child("network"));
  if(metadata.has("outlet_flow_rate_change"))
    navier_stokes_operator->get_reduced_order_port_operators().set_flow_rate_change(
      metadata.get_double_vector("outlet_flow_rate_change"));
  if(metadata.has("outlet_flow_rate_divergence"))
    navier_stokes_operator->get_reduced_order_port_operators().set_flow_rate_divergence(
      metadata.get_double_vector("outlet_flow_rate_divergence"));
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::initialize_derived_fields()
{
  // vorticity
  if(pp_data.output_data.write_vorticity or pp_data.output_data.write_streamfunction or
     pp_data.output_data.write_vorticity_magnitude)
  {
    vorticity.type              = SolutionFieldType::vector;
    vorticity.name              = "vorticity";
    vorticity.dof_handler       = &navier_stokes_operator->get_dof_handler_u();
    vorticity.initialize_vector = [&](VectorType & dst) {
      navier_stokes_operator->initialize_vector_velocity(dst);
    };
    vorticity.recompute_solution_field = [&](VectorType & dst, VectorType const & src) {
      navier_stokes_operator->compute_vorticity(dst, src);
    };

    vorticity.reinit();
  }

  // vorticity magnitude
  if(pp_data.output_data.write_vorticity_magnitude)
  {
    AssertThrow(pp_data.output_data.write_vorticity == true,
                dealii::ExcMessage("You need to activate write_vorticity."));

    vorticity_magnitude.type              = SolutionFieldType::scalar;
    vorticity_magnitude.name              = "vorticity_magnitude";
    vorticity_magnitude.dof_handler       = &navier_stokes_operator->get_dof_handler_u_scalar();
    vorticity_magnitude.initialize_vector = [&](VectorType & dst) {
      navier_stokes_operator->initialize_vector_velocity_scalar(dst);
    };
    vorticity_magnitude.recompute_solution_field = [&](VectorType & dst, const VectorType & src) {
      navier_stokes_operator->compute_vorticity_magnitude(dst, src);
    };

    vorticity_magnitude.reinit();
  }


  // streamfunction
  if(pp_data.output_data.write_streamfunction)
  {
    AssertThrow(pp_data.output_data.write_vorticity == true,
                dealii::ExcMessage("You need to activate write_vorticity."));

    streamfunction.type              = SolutionFieldType::scalar;
    streamfunction.name              = "streamfunction";
    streamfunction.dof_handler       = &navier_stokes_operator->get_dof_handler_u_scalar();
    streamfunction.initialize_vector = [&](VectorType & dst) {
      navier_stokes_operator->initialize_vector_velocity_scalar(dst);
    };
    streamfunction.recompute_solution_field = [&](VectorType & dst, VectorType const & src) {
      navier_stokes_operator->compute_streamfunction(dst, src);
    };

    streamfunction.reinit();
  }

  // divergence
  if(pp_data.output_data.write_divergence)
  {
    divergence.type              = SolutionFieldType::scalar;
    divergence.name              = "div_u";
    divergence.dof_handler       = &navier_stokes_operator->get_dof_handler_u_scalar();
    divergence.initialize_vector = [&](VectorType & dst) {
      navier_stokes_operator->initialize_vector_velocity_scalar(dst);
    };
    divergence.recompute_solution_field = [&](VectorType & dst, VectorType const & src) {
      navier_stokes_operator->compute_divergence(dst, src);
    };

    divergence.reinit();
  }

  // shear rate
  if(pp_data.output_data.write_shear_rate)
  {
    shear_rate.type              = SolutionFieldType::scalar;
    shear_rate.name              = "shear_rate";
    shear_rate.dof_handler       = &navier_stokes_operator->get_dof_handler_u_scalar();
    shear_rate.initialize_vector = [&](VectorType & dst) {
      navier_stokes_operator->initialize_vector_velocity_scalar(dst);
    };
    shear_rate.recompute_solution_field = [&](VectorType & dst, VectorType const & src) {
      navier_stokes_operator->compute_shear_rate(dst, src);
    };

    shear_rate.reinit();
  }

  // viscosity
  if(pp_data.output_data.write_viscosity)
  {
    viscosity.type              = SolutionFieldType::scalar;
    viscosity.name              = "viscosity";
    viscosity.dof_handler       = &navier_stokes_operator->get_dof_handler_u_scalar();
    viscosity.initialize_vector = [&](VectorType & dst) {
      navier_stokes_operator->initialize_vector_velocity_scalar(dst);
    };
    viscosity.recompute_solution_field = [&](VectorType & dst, VectorType const &) {
      // this only *accesses* the currently stored viscosity field
      navier_stokes_operator->access_viscosity(dst);
    };

    viscosity.reinit();
  }

  // velocity magnitude
  if(pp_data.output_data.write_velocity_magnitude)
  {
    velocity_magnitude.type              = SolutionFieldType::scalar;
    velocity_magnitude.name              = "velocity_magnitude";
    velocity_magnitude.dof_handler       = &navier_stokes_operator->get_dof_handler_u_scalar();
    velocity_magnitude.initialize_vector = [&](VectorType & dst) {
      navier_stokes_operator->initialize_vector_velocity_scalar(dst);
    };
    velocity_magnitude.recompute_solution_field = [&](VectorType & dst, VectorType const & src) {
      navier_stokes_operator->compute_velocity_magnitude(dst, src);
    };

    velocity_magnitude.reinit();
  }

  // q criterion
  if(pp_data.output_data.write_q_criterion)
  {
    q_criterion.type              = SolutionFieldType::scalar;
    q_criterion.name              = "q_criterion";
    q_criterion.dof_handler       = &navier_stokes_operator->get_dof_handler_u_scalar();
    q_criterion.initialize_vector = [&](VectorType & dst) {
      navier_stokes_operator->initialize_vector_velocity_scalar(dst);
    };
    q_criterion.recompute_solution_field = [&](VectorType & dst, VectorType const & src) {
      navier_stokes_operator->compute_q_criterion(dst, src);
    };

    q_criterion.reinit();
  }

  // mean velocity
  if(pp_data.output_data.mean_velocity.is_active)
  {
    mean_velocity.type              = SolutionFieldType::vector;
    mean_velocity.name              = "mean_velocity";
    mean_velocity.dof_handler       = &navier_stokes_operator->get_dof_handler_u();
    mean_velocity.initialize_vector = [&](VectorType & dst) {
      navier_stokes_operator->initialize_vector_velocity(dst);
    };
    mean_velocity.recompute_solution_field = [&](VectorType & dst, VectorType const & velocity) {
      unsigned int const counter = time_control_mean_velocity.get_counter();
      dst.sadd((double)counter, 1.0, velocity);
      dst *= 1. / (double)(counter + 1);
    };

    mean_velocity.reinit();
  }

  // cfl
  if(pp_data.output_data.write_cfl)
  {
    cfl_vector.type                     = SolutionFieldType::cellwise;
    cfl_vector.name                     = "cfl_relative";
    cfl_vector.initialize_vector        = [&](VectorType &) {};
    cfl_vector.recompute_solution_field = [&](VectorType & dst, VectorType const & src) {
      // This time step size corresponds to CFL = 1.
      auto const time_step_size = navier_stokes_operator->calculate_time_step_cfl(src);
      // The computed cell-vector of CFL values contains relative CFL numbers with a value of
      // CFL = 1 in the most critical cell and CFL < 1 in other cells.
      navier_stokes_operator->calculate_cfl_from_time_step(dst, src, time_step_size);
    };

    cfl_vector.reinit();
  }
}

template<int dim, typename Number>
void
PostProcessor<dim, Number>::invalidate_derived_fields()
{
  vorticity.invalidate();
  divergence.invalidate();
  shear_rate.invalidate();
  viscosity.invalidate();
  velocity_magnitude.invalidate();
  vorticity_magnitude.invalidate();
  streamfunction.invalidate();
  q_criterion.invalidate();
  cfl_vector.invalidate();
  mean_velocity.invalidate();
}

template class PostProcessor<2, float>;
template class PostProcessor<2, double>;

template class PostProcessor<3, float>;
template class PostProcessor<3, double>;

} // namespace IncNS
} // namespace ExaDG
