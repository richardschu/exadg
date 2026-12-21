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

// likwid
#ifdef EXADG_WITH_LIKWID
#  include <likwid.h>
#endif

// ExaDG
#include <exadg/functions_and_boundary_conditions/verify_boundary_conditions.h>
#include <exadg/operators/throughput_parameters.h>
#include <exadg/structure/driver.h>
#include <exadg/time_integration/restart.h>
#include <exadg/utilities/print_solver_results.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
Driver<dim, Number>::Driver(MPI_Comm const &                              comm,
                            std::shared_ptr<ApplicationBase<dim, Number>> app,
                            bool const                                    is_test,
                            bool const                                    is_throughput_study)
  : mpi_comm(comm),
    pcout(std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0),
    is_test(is_test),
    is_throughput_study(is_throughput_study),
    application(app)
{
  print_general_info<Number>(pcout, mpi_comm, is_test);
}

template<int dim, typename Number>
void
Driver<dim, Number>::setup()
{
  dealii::Timer timer;
  timer.restart();

  pcout << std::endl << "Setting up elasticity solver:" << std::endl;

  application->setup(grid, mapping, multigrid_mappings);

  if(multigrid_mappings != nullptr and multigrid_mappings->get_mapping_dof_vector() != nullptr)
  {
    grid->attach_mapping_dof_vector(multigrid_mappings->get_mapping_dof_vector());
  }

  if(application->get_parameters().restarted_simulation)
  {
    restore_adapted_grid_for_restart(*grid,
                                     application->get_parameters().grid,
                                     application->get_parameters().restart_data,
                                     application->get_parameters().involves_h_multigrid(),
                                     mpi_comm);
  }

  bool setup_scalar_postprocessing_field = false;
  bool setup_vector_postprocessing_field = false;
  if(not is_throughput_study)
  {
    // initialize postprocessor, i.e., get user parameters
    postprocessor                     = application->create_postprocessor();
    setup_scalar_postprocessing_field = postprocessor->requires_scalar_postprocessing_field();
    setup_vector_postprocessing_field = postprocessor->requires_vector_postprocessing_field();
  }

  // setup spatial operator
  pde_operator = std::make_shared<Operator<dim, Number>>(grid,
                                                         mapping,
                                                         multigrid_mappings,
                                                         application->get_boundary_descriptor(),
                                                         application->get_field_functions(),
                                                         application->get_material_descriptor(),
                                                         application->get_parameters(),
                                                         "elasticity",
                                                         setup_scalar_postprocessing_field,
                                                         setup_vector_postprocessing_field,
                                                         mpi_comm);

  // The splitting operator solves, the present operator only postprocesses.
  if(application->get_parameters().problem_type == ProblemType::Unsteady and
     application->get_parameters().temporal_discretization ==
       TemporalDiscretizationScheme::BDFConsistentSplitting and
     not is_throughput_study)
    pde_operator->set_postprocessing_only();

  pde_operator->setup();

  if(not is_throughput_study)
  {
    // set up postprocessor
    postprocessor->setup(*pde_operator, application->get_parameters().restarted_simulation);

    // initialize time integrator/driver
    if(application->get_parameters().problem_type == ProblemType::Unsteady)
    {
      if(application->get_parameters().temporal_discretization ==
         TemporalDiscretizationScheme::BDFConsistentSplitting)
      {
        splitting_operator = std::make_shared<OperatorConsistentSplitting<dim, Number>>(
          grid,
          mapping,
          application->get_boundary_descriptor(),
          application->get_field_functions(),
          application->get_material_descriptor(),
          application->get_parameters(),
          mpi_comm,
          multigrid_mappings);
        splitting_operator->setup();

        time_integrator_splitting = std::make_shared<TimeIntBDFConsistentSplitting<dim, Number>>(
          splitting_operator,
          pde_operator,
          postprocessor,
          application->get_parameters(),
          mpi_comm,
          is_test);
        time_integrator_splitting->setup(application->get_parameters().restarted_simulation);
      }
      else
      {
        time_integrator = std::make_shared<TimeIntGenAlpha<dim, Number>>(
          pde_operator, postprocessor, application->get_parameters(), mpi_comm, is_test);
        time_integrator->setup(application->get_parameters().restarted_simulation);
      }
    }
    else if(application->get_parameters().problem_type == ProblemType::Steady)
    {
      driver_steady = std::make_shared<DriverSteady<dim, Number>>(
        pde_operator, postprocessor, application->get_parameters(), mpi_comm, is_test);
      driver_steady->setup();
    }
    else if(application->get_parameters().problem_type == ProblemType::QuasiStatic)
    {
      driver_quasi_static = std::make_shared<DriverQuasiStatic<dim, Number>>(
        pde_operator, postprocessor, application->get_parameters(), mpi_comm, is_test);
      driver_quasi_static->setup();

      if(application->get_parameters().enable_adaptivity)
      {
        driver_quasi_static->set_adaptive_refinement_callback(
          [this](VectorType const & current_solution,
                 unsigned int const step_number,
                 double const       load_factor) {
            if(trigger_coarsening_and_refinement_now(
                 application->get_parameters().amr_data.trigger_every_n_time_steps, step_number))
            {
              mark_cells_coarsening_and_refinement(current_solution);
              do_adaptive_refinement(load_factor);
            }
          });
      }
    }
    else if(application->get_parameters().problem_type == ProblemType::InverseAnalysis)
    {
      driver_inverse_analysis = std::make_shared<DriverInverseAnalysis<dim, Number>>(
        pde_operator, postprocessor, application->get_parameters(), mpi_comm, is_test);
      driver_inverse_analysis->setup();
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Not implemented."));
    }
  }

  timer_tree.insert({"Elasticity", "Setup"}, timer.wall_time());
}

template<int dim, typename Number>
void
Driver<dim, Number>::mark_cells_coarsening_and_refinement(VectorType const & displacement) const
{
  mark_cells_kelly_error_estimator(
    *grid->triangulation,
    pde_operator->get_dof_handler(),
    pde_operator->get_affine_constraints_periodicity_and_hanging_nodes(),
    pde_operator->get_mapping(),
    displacement,
    application->get_parameters().degree + 1 /* n_face_quadrature_points */,
    application->get_parameters().amr_data);
}

template<int dim, typename Number>
void
Driver<dim, Number>::mark_cells_coarsening_and_refinement_splitting(
  VectorType const & displacement,
  VectorType const & pressure) const
{
  std::vector<dealii::Vector<float>> field_errors(2);
  compute_kelly_error_estimator(*grid->triangulation,
                                splitting_operator->get_dof_handler_displacement(),
                                splitting_operator->get_affine_constraints_displacement_inhom(),
                                splitting_operator->get_mapping(),
                                displacement,
                                application->get_parameters().degree + 1,
                                field_errors[0]);

  unsigned int const n_q_points_p =
    splitting_operator->get_dof_handler_pressure().get_fe().degree + 1;
  compute_kelly_error_estimator(*grid->triangulation,
                                splitting_operator->get_dof_handler_pressure(),
                                splitting_operator->get_affine_constraints_pressure_inhom(),
                                splitting_operator->get_mapping(),
                                pressure,
                                n_q_points_p,
                                field_errors[1]);

  dealii::Vector<float> combined_error;
  combine_cell_error_estimates(*grid->triangulation, field_errors, {1.0, 1.0}, combined_error);

  mark_cells_from_error_estimate(*grid->triangulation,
                                 combined_error,
                                 application->get_parameters().amr_data);
}

template<int dim, typename Number>
void
Driver<dim, Number>::setup_after_coarsening_and_refinement() const
{
  if(not grid->has_mapping_dof_vector() and
     (multigrid_mappings == nullptr or multigrid_mappings->get_mapping_dof_vector() == nullptr))
  {
    std::shared_ptr<dealii::MappingQCache<dim>> const mapping_q_cache =
      std::dynamic_pointer_cast<dealii::MappingQCache<dim>>(mapping);
    AssertThrow(mapping_q_cache.get() == nullptr,
                dealii::ExcMessage(
                  "Use ExaDG::MappingDoFVector registered with Grid instead of a standalone "
                  "dealii::MappingQCache when adaptive mesh refinement is enabled."));
  }

  pde_operator->setup_after_coarsening_and_refinement();

  if(splitting_operator != nullptr)
    splitting_operator->setup_after_coarsening_and_refinement();

  if(postprocessor != nullptr)
    postprocessor->setup_after_coarsening_and_refinement();
}

template<int dim, typename Number>
bool
Driver<dim, Number>::do_adaptive_refinement(double const load_or_time) const
{
  limit_coarsening_and_refinement(*grid->triangulation,
                                  application->get_parameters().amr_data,
                                  grid->min_amr_level);

  if(not any_cells_flagged_for_coarsening_or_refinement(*grid->triangulation))
    return false;

  grid->triangulation->prepare_coarsening_and_refinement();

  ProblemType const problem_type = application->get_parameters().problem_type;
  std::vector<VectorType *> empty_vectors;

  if(problem_type == ProblemType::Unsteady)
  {
    if(time_integrator_splitting != nullptr)
    {
      pde_operator->prepare_coarsening_and_refinement(empty_vectors);
      time_integrator_splitting->prepare_coarsening_and_refinement();
    }
    else
    {
      time_integrator->prepare_coarsening_and_refinement();
    }
  }
  else if(problem_type == ProblemType::Steady)
  {
    driver_steady->prepare_coarsening_and_refinement();
  }
  else if(problem_type == ProblemType::QuasiStatic)
  {
    driver_quasi_static->prepare_coarsening_and_refinement();
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Adaptive refinement not supported for problem type."));
  }

  GridUtilities::execute_coarsening_and_refinement(
    *grid,
    application->get_parameters().grid,
    application->get_parameters().involves_h_multigrid(),
    application->get_parameters().amr_data.preserve_boundary_cells);

  setup_after_coarsening_and_refinement();

  if(problem_type == ProblemType::Unsteady)
  {
    if(time_integrator_splitting != nullptr)
    {
      pde_operator->interpolate_after_coarsening_and_refinement(empty_vectors);
      time_integrator_splitting->interpolate_after_coarsening_and_refinement();
    }
    else
    {
      time_integrator->interpolate_after_coarsening_and_refinement();
    }
  }
  else if(problem_type == ProblemType::Steady)
  {
    driver_steady->interpolate_after_coarsening_and_refinement();
  }
  else if(problem_type == ProblemType::QuasiStatic)
  {
    driver_quasi_static->interpolate_after_coarsening_and_refinement(load_or_time);
  }

  return true;
}

template<int dim, typename Number>
void
Driver<dim, Number>::solve() const
{
  if(application->get_parameters().problem_type == ProblemType::Unsteady)
  {
    if(application->get_parameters().temporal_discretization ==
       TemporalDiscretizationScheme::BDFConsistentSplitting)
    {
      if(not application->get_parameters().restarted_simulation)
        time_integrator_splitting->compute_consistent_initial_pressure_if_needed();

      if(application->get_parameters().enable_adaptivity)
      {
        while(not time_integrator_splitting->finished())
        {
          time_integrator_splitting->advance_one_timestep_pre_solve(true);
          time_integrator_splitting->advance_one_timestep_solve();

          if(trigger_coarsening_and_refinement_now(
               application->get_parameters().amr_data.trigger_every_n_time_steps,
               time_integrator_splitting->get_total_number_of_time_steps()))
          {
            mark_cells_coarsening_and_refinement_splitting(
              time_integrator_splitting->get_displacement_np(),
              time_integrator_splitting->get_pressure_np());
            do_adaptive_refinement(time_integrator_splitting->get_next_time());
          }

          time_integrator_splitting->advance_one_timestep_post_solve();
        }
      }
      else
      {
        time_integrator_splitting->timeloop();
      }
    }
    else
    {
      time_integrator->compute_initial_acceleration(
        application->get_parameters().restarted_simulation);

      if(application->get_parameters().enable_adaptivity)
      {
        while(not time_integrator->finished())
        {
          time_integrator->advance_one_timestep_pre_solve(true);
          time_integrator->advance_one_timestep_solve();

          if(trigger_coarsening_and_refinement_now(
               application->get_parameters().amr_data.trigger_every_n_time_steps,
               time_integrator->get_total_number_of_time_steps()))
          {
            mark_cells_coarsening_and_refinement(time_integrator->get_displacement_np());
            do_adaptive_refinement(time_integrator->get_next_time());
          }

          time_integrator->advance_one_timestep_post_solve();
        }
      }
      else
      {
        time_integrator->timeloop();
      }
    }
  }
  else if(application->get_parameters().problem_type == ProblemType::Steady)
  {
    if(application->get_parameters().enable_adaptivity)
    {
      bool first_cycle = true;
      run_steady_adaptive_refinement_loop(
        true,
        application->get_parameters().amr_data,
        [&]() {
          driver_steady->solve_single_cycle(first_cycle /* do_initial_postprocessing */);
          first_cycle = false;
        },
        [&]() -> bool {
          mark_cells_coarsening_and_refinement(driver_steady->get_solution());
          return do_adaptive_refinement();
        },
        pcout);
    }
    else
    {
      driver_steady->solve();
    }
  }
  else if(application->get_parameters().problem_type == ProblemType::QuasiStatic)
  {
    driver_quasi_static->solve();
  }
  else if(application->get_parameters().problem_type == ProblemType::InverseAnalysis)
  {
    driver_inverse_analysis->solve();
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented."));
  }
}

template<int dim, typename Number>
void
Driver<dim, Number>::print_performance_results(double const total_time) const
{
  pcout << std::endl
        << "_________________________________________________________________________________"
        << std::endl
        << std::endl;

  pcout << "Performance results for elasticity solver:" << std::endl;

  // Iterations
  if(application->get_parameters().problem_type == ProblemType::QuasiStatic)
  {
    pcout << std::endl << "Average number of iterations:" << std::endl;
    driver_quasi_static->print_iterations();
  }
  else if(application->get_parameters().problem_type == ProblemType::InverseAnalysis)
  {
    pcout << std::endl << "Average number of iterations:" << std::endl;
    driver_inverse_analysis->print_iterations();
  }
  else if(application->get_parameters().problem_type == ProblemType::Unsteady)
  {
    pcout << std::endl << "Average number of iterations:" << std::endl;
    if(application->get_parameters().temporal_discretization ==
       TemporalDiscretizationScheme::BDFConsistentSplitting)
    {
      time_integrator_splitting->print_iterations();
    }
    else
    {
      time_integrator->print_iterations();
    }
  }

  timer_tree.insert({"Elasticity"}, total_time);

  if(application->get_parameters().problem_type == ProblemType::Unsteady)
  {
    if(application->get_parameters().temporal_discretization ==
       TemporalDiscretizationScheme::BDFConsistentSplitting)
    {
      timer_tree.insert({"Elasticity"}, time_integrator_splitting->get_timings());
    }
    else
    {
      timer_tree.insert({"Elasticity"}, time_integrator->get_timings());
    }
  }
  else if(application->get_parameters().problem_type == ProblemType::Steady)
  {
    timer_tree.insert({"Elasticity"}, driver_steady->get_timings());
  }
  else if(application->get_parameters().problem_type == ProblemType::QuasiStatic)
  {
    timer_tree.insert({"Elasticity"}, driver_quasi_static->get_timings());
  }
  else if(application->get_parameters().problem_type == ProblemType::InverseAnalysis)
  {
    timer_tree.insert({"Elasticity"}, driver_inverse_analysis->get_timings());
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented."));
  }

  pcout << std::endl << "Timings for level 1:" << std::endl;
  timer_tree.print_level(pcout, 1);

  pcout << std::endl << "Timings for level 2:" << std::endl;
  timer_tree.print_level(pcout, 2);

  // Throughput in DoFs/s per time step per core
  dealii::types::global_dof_index const DoFs = (splitting_operator != nullptr) ?
                                                 splitting_operator->get_number_of_dofs() :
                                                 pde_operator->get_number_of_dofs();
  unsigned int const N_mpi_processes         = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);

  dealii::Utilities::MPI::MinMaxAvg total_time_data =
    dealii::Utilities::MPI::min_max_avg(total_time, mpi_comm);
  double const total_time_avg = total_time_data.avg;

  if(application->get_parameters().problem_type == ProblemType::Unsteady)
  {
    unsigned int const N_time_steps = (time_integrator_splitting != nullptr) ?
                                        time_integrator_splitting->get_number_of_time_steps() :
                                        time_integrator->get_number_of_time_steps();
    print_throughput_unsteady(pcout, DoFs, total_time_avg, N_time_steps, N_mpi_processes);
  }
  else
  {
    print_throughput_steady(pcout, DoFs, total_time_avg, N_mpi_processes);
  }

  // computational costs in CPUh
  print_costs(pcout, total_time_avg, N_mpi_processes);

  pcout << std::endl
        << "_________________________________________________________________________________"
        << std::endl
        << std::endl;
}

template<int dim, typename Number>
std::tuple<unsigned int, dealii::types::global_dof_index, double>
Driver<dim, Number>::apply_operator(OperatorType const & operator_type,
                                    unsigned int const   n_repetitions_inner,
                                    unsigned int const   n_repetitions_outer) const
{
  pcout << std::endl << "Computing matrix-vector product ..." << std::endl;

  dealii::LinearAlgebra::distributed::Vector<Number> dst, src, linearization;
  pde_operator->initialize_dof_vector(src);
  pde_operator->initialize_dof_vector(dst);
  src = 1.0;

  if(application->get_parameters().large_deformation)
  {
    pde_operator->initialize_dof_vector(linearization);
    linearization = 1.0;

    // note that this function assembles the matrix in case of a matrix-based implementation
    pde_operator->set_solution_linearization(linearization);
  }
  else
  {
    pde_operator->assemble_matrix_if_matrix_based();
  }

  double wall_time = std::numeric_limits<double>::max();
  {
    dealii::Timer global_timer;
    global_timer.restart();
    dealii::Utilities::MPI::MinMaxAvg global_time;

    do
    {
      for(unsigned int i_outer = 0; i_outer < n_repetitions_outer; ++i_outer)
      {
        dealii::Timer timer;
        timer.restart();

#ifdef EXADG_WITH_LIKWID
        unsigned int const degree = application->get_parameters().degree;
        LIKWID_MARKER_START(("degree_" + std::to_string(degree)).c_str());
#endif

        // apply matrix-vector product several times
        for(unsigned int i = 0; i < n_repetitions_inner; ++i)
        {
          if(operator_type == OperatorType::Evaluate)
          {
            // Contains update of mapping for `large_deformation == true`, but
            // does neither update underlying matrices of operators nor cell data.
            pde_operator->evaluate_elasticity_operator(dst, src, 1.0, 0.0, 0.0);
          }
          else if(operator_type == OperatorType::Apply)
          {
            if(i == 0 and application->get_parameters().large_deformation)
            {
              pde_operator->set_solution_linearization(linearization);
            }
            pde_operator->apply_elasticity_operator(dst, src);
          }
        }

#ifdef EXADG_WITH_LIKWID
        LIKWID_MARKER_STOP(("degree_" + std::to_string(degree)).c_str());
#endif

        MPI_Barrier(mpi_comm);
        dealii::Utilities::MPI::MinMaxAvg wall_time_inner =
          dealii::Utilities::MPI::min_max_avg(timer.wall_time(), mpi_comm);

        wall_time = std::min(wall_time, wall_time_inner.avg / (double)n_repetitions_inner);
      }

      global_time = dealii::Utilities::MPI::min_max_avg(global_timer.wall_time(), mpi_comm);
    } while(global_time.avg < 1.0 /*wall time in seconds*/);
  }

  // calculate throughput
  dealii::types::global_dof_index const dofs = pde_operator->get_number_of_dofs();

  double const throughput = (double)dofs / wall_time;

  unsigned int const N_mpi_processes = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);

  if(not(is_test))
  {
    // clang-format off
	    pcout << std::endl
	          << std::scientific << std::setprecision(4)
	          << "DoFs/sec:        " << throughput << std::endl
	          << "DoFs/(sec*core): " << throughput/(double)N_mpi_processes << std::endl;
    // clang-format on
  }

  pcout << std::endl << " ... done." << std::endl << std::endl;

  return std::tuple<unsigned int, dealii::types::global_dof_index, double>(
    application->get_parameters().degree, dofs, throughput);
}

template class Driver<2, float>;
template class Driver<3, float>;

template class Driver<2, double>;
template class Driver<3, double>;

} // namespace Structure
} // namespace ExaDG
