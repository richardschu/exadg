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

// deal.II
#include <deal.II/base/exceptions.h>

// ExaDG
#include <exadg/structure/user_interface/parameters.h>
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
namespace Structure
{
Parameters::Parameters()
  : // MATHEMATICAL MODEL
    problem_type(ProblemType::Undefined),
    body_force(false),
    large_deformation(false),
    pull_back_body_force(false),
    pull_back_traction(false),
    spatial_integration(false),

    force_material_residual(false),
    stable_formulation(false),
    invalid_jacobian_treatment(InvalidJacobianTreatment::None),
    jacobian_tolerance(1.0e-3),
    cache_level(CacheLevel::None),

    // PHYSICAL QUANTITIES
    density(1.0),

    // WEAK LINEAR DAMPING
    weak_damping_active(false),
    weak_damping_coefficient(0.0),

    // TEMPORAL DISCRETIZATION
    start_time(0.0),
    end_time(1.0),
    time_step_size(1.0),
    max_number_of_time_steps(std::numeric_limits<unsigned int>::max()),
    n_refine_time(0),
    temporal_discretization(TemporalDiscretizationScheme::GeneralizedAlpha),
    bdf_order(2),
    bdf_start_with_low_order(true),
    gen_alpha_type(GenAlphaType::GenAlpha),
    spectral_radius(1.0),
    solver_info_data(SolverInfoData()),
    restarted_simulation(false),
    restart_data(RestartData()),

    // quasi-static solver
    load_increment(1.0),

    // The inverse analysis and quasi static solvers use extrapolation during
    // the load ramping to get an improved initial guess. This might be less
    // robust than taking the previous load step's solution, and is hence
    // optional.
    use_extrapolation_continuation(true),

    // SPATIAL DISCRETIZATION
    grid(GridData()),
    mapping_degree(1),
    mapping_degree_coarse_grids(1),
    degree(1),
    enable_adaptivity(false),
    amr_data(AdaptiveMeshRefinementData()),
    pressure_degree(PressureDegree::MixedOrder),
    splitting_cofactor_treatment(CofactorTreatment::Implicit),
    splitting_stress_divergence_recovery(StressDivergenceRecovery::ProjectedC0),
    splitting_include_geometric_rate(true),
    splitting_isochoric_traction_bc(true),
    splitting_leray_use_bdf_history(false),
    splitting_leray_factor(0.75),
    splitting_volume_penalty_factor(0.25),
    splitting_volume_penalty_crossover_time_step(0.02),
    splitting_leray_factor_startup(1.0),
    splitting_volume_penalty_factor_startup(0.5),
    splitting_augmented_lagrangian_factor(10.0),
    splitting_grad_div_parameter(0.0),
    splitting_dashpot_in_pressure_trace(true),
    splitting_subiterations(1),
    splitting_print_step_diagnostics(false),
    use_matrix_based_operator(false),
    sparse_matrix_type(SparseMatrixType::Undefined),

    // SOLVER
    inverse_analysis_solver_parameters(FixedPointSolver::Parameters()),
    inverse_analysis_use_separate_ramp_solver(false),
    inverse_analysis_acceleration_method_ramp(FixedPointSolver::AccelerationMethod::IQN_ILS),
    inverse_analysis_acceleration_method_final(FixedPointSolver::AccelerationMethod::IQN_ILS),
    inverse_analysis_max_retries_per_step(10),
    inverse_analysis_pull_back_fiber_directions(false),
    inverse_analysis_robin_springs_at_target(false),
    newton_solver_data(Newton::SolverData(1e4, 1.e-12, 1.e-6)),
    solver_data(SolverData(1e4, 1.e-12, 1.e-6, LinearSolver::Undefined, 100)),
    preconditioner(Preconditioner::AMG),
    device(Device::CPU),
    preconditioner_device(Device::GPU),
    update_preconditioner(false),
    update_preconditioner_every_time_steps(1),
    update_preconditioner_every_newton_iterations(10),
    update_preconditioner_once_newton_converged(false),
    multigrid_data(MultigridData()),
    multigrid_coarse_level_min_jacobian(0.0),
    multigrid_level_invalid_jacobian_treatment(MultigridLevelInvalidJacobianTreatment::SameAsFine),
    pressure_solver_data(SolverData(1e4, 1.e-12, 1.e-8, LinearSolver::CG, 100)),
    pressure_preconditioner(Preconditioner::PointJacobi),
    pressure_multigrid_data(MultigridData())
{
  // Reset the acceleration method since `DriverInverseAnalysis` fills the data
  // structure.
  inverse_analysis_solver_parameters.acceleration_method =
    FixedPointSolver::AccelerationMethod::Undefined;
}

void
Parameters::check() const
{
  // MATHEMATICAL MODEL
  AssertThrow(problem_type != ProblemType::Undefined,
              dealii::ExcMessage("Parameter must be defined."));

  if(problem_type == ProblemType::QuasiStatic or problem_type == ProblemType::InverseAnalysis)
  {
    AssertThrow(large_deformation == true,
                dealii::ExcMessage("QuasiStatic and InverseAnalysis solvers only "
                                   "implemented for nonlinear formulation."));
  }

  if(restarted_simulation or restart_data.write_restart)
  {
    AssertThrow(problem_type == ProblemType::Unsteady,
                dealii::ExcMessage("Restart is only implemented for ProblemType::Unsteady."));
    AssertThrow(restart_data.discretization_identical,
                dealii::ExcMessage("Restart with changing discretization is not "
                                   "implemented for Structure."));
  }

  if(weak_damping_active)
  {
    AssertThrow(problem_type == ProblemType::Unsteady,
                dealii::ExcMessage("Weak damping only well-defined for ProblemType::Unsteady."));
    AssertThrow(weak_damping_coefficient > 0.0,
                dealii::ExcMessage("Weak damping coefficient defined positive."));
  }

  if(spatial_integration)
  {
    AssertThrow(large_deformation == true,
                dealii::ExcMessage("Spatial integration only different from "
                                   "material configuration for finite strain problems."));

    AssertThrow(mapping_degree == degree,
                dealii::ExcMessage("Mapping degree and approximation degree "
                                   "need to match for spatial integration."));
  }

  AssertThrow(jacobian_tolerance > 0.0 and jacobian_tolerance < 1.0,
              dealii::ExcMessage("jacobian_tolerance must lie strictly in (0, 1)."));

  if(large_deformation and invalid_jacobian_treatment == InvalidJacobianTreatment::LocalQuasiNewton)
  {
    AssertThrow(not stable_formulation,
                dealii::ExcMessage("InvalidJacobianTreatment::LocalQuasiNewton requires "
                                   "stable_formulation == false."));
    AssertThrow(cache_level == CacheLevel::ScalarsAndTensors and
                  ((not spatial_integration) or force_material_residual),
                dealii::ExcMessage("InvalidJacobianTreatment::LocalQuasiNewton requires "
                                   "CacheLevel::ScalarsAndTensors and the residual "
                                   "evaluated in the material configuration, i.e., "
                                   "spatial_integration == false or "
                                   "force_material_residual == true."));
  }

  if(problem_type == ProblemType::InverseAnalysis)
  {
    AssertThrow(mapping_degree == degree,
                dealii::ExcMessage("Mapping degree and approximation degree "
                                   "need to match for inverse analysis."));
    if(involves_h_multigrid())
    {
      AssertThrow(mapping_degree_coarse_grids == degree,
                  dealii::ExcMessage("Mapping degree on coarse grids and approximation"
                                     "degree need to match to update coarse mappings."));
    }
    AssertThrow(spatial_integration == false,
                dealii::ExcMessage("Spatial integration not implemented for inverse analysis."));
    AssertThrow(large_deformation == true,
                dealii::ExcMessage("Inverse analysis only implemented for nonlinear formulation."));
    AssertThrow(pull_back_body_force == true,
                dealii::ExcMessage("Not pulling back the body force is "
                                   "inconsistent for inverse analysis."));
    AssertThrow(pull_back_traction == true,
                dealii::ExcMessage("Not pulling back the traction is "
                                   "inconsistent for inverse analysis."));

    AssertThrow(inverse_analysis_solver_parameters.acceleration_method ==
                  FixedPointSolver::AccelerationMethod::Undefined,
                dealii::ExcMessage("Acceleration method is overwritten by "
                                   "`inverse_analysis_acceleration_method_ramp`/`_final`."));
  }

  // SPATIAL DISCRETIZATION
  grid.check();

  if(enable_adaptivity)
  {
    AssertThrow(problem_type != ProblemType::InverseAnalysis,
                dealii::ExcMessage(
                  "Adaptive mesh refinement is not implemented for ProblemType::InverseAnalysis."));
    check_adaptivity(amr_data, grid);
  }

  AssertThrow(degree > 0, dealii::ExcMessage("Polynomial degree must be larger than zero."));
  AssertThrow(mapping_degree > 0, dealii::ExcMessage("Mapping degree must be larger than zero."));
  if(involves_h_multigrid())
  {
    AssertThrow(mapping_degree_coarse_grids > 0,
                dealii::ExcMessage("Mapping degree for coarse grids must be larger than zero."));
  }

  if(use_matrix_based_operator)
  {
    AssertThrow(sparse_matrix_type != SparseMatrixType::Undefined,
                dealii::ExcMessage("Parameter must be defined."));
  }

  // SOLVER
  AssertThrow(solver_data.linear_solver != LinearSolver::Undefined,
              dealii::ExcMessage("Parameter must be defined."));

  if(device == Device::GPU)
  {
    unsigned int const max_degree = get_max_degree_device(grid.element_type);
    AssertThrow(degree <= max_degree,
                dealii::ExcMessage("Device = GPU is only implemented up to degree " +
                                   std::to_string(max_degree) + " for this type of elements."));
    AssertThrow(not(use_matrix_based_operator),
                dealii::ExcMessage("Device = GPU is only implemented for matrix-free operators."));
    AssertThrow(temporal_discretization != TemporalDiscretizationScheme::BDFConsistentSplitting,
                dealii::ExcMessage("Device = GPU is not implemented for BDFConsistentSplitting."));

    if(preconditioner_device == Device::GPU)
    {
      AssertThrow(preconditioner == Preconditioner::None or
                    preconditioner == Preconditioner::PointJacobi or
                    preconditioner == Preconditioner::Multigrid or
                    (preconditioner == Preconditioner::AMG and
                     multigrid_data.coarse_problem.amg_data.amg_type == AMGType::ML),
                  dealii::ExcMessage("This preconditioner is not implemented on the GPU. Use "
                                     "PreconditionerDevice = CPU."));

      if(preconditioner == Preconditioner::Multigrid)
      {
        AssertThrow((multigrid_data.smoother_data.smoother == MultigridSmoother::Chebyshev or
                     multigrid_data.smoother_data.smoother == MultigridSmoother::Jacobi) and
                      multigrid_data.smoother_data.preconditioner ==
                        PreconditionerSmoother::PointJacobi,
                    dealii::ExcMessage("Multigrid on the GPU is only implemented for the Chebyshev "
                                       "and Jacobi smoothers with point Jacobi. Use "
                                       "PreconditionerDevice = CPU for other settings."));
        AssertThrow(not(multigrid_data.involves_h_transfer()) or grid.create_coarse_triangulations,
                    dealii::ExcMessage("Multigrid on the GPU needs global coarsening "
                                       "(GridData::create_coarse_triangulations)."));
      }
    }
  }

  AssertThrow(multigrid_coarse_level_min_jacobian >= 0.0 and
                multigrid_coarse_level_min_jacobian < 1.0,
              dealii::ExcMessage("multigrid_coarse_level_min_jacobian must lie in [0, 1)."));

  if(temporal_discretization == TemporalDiscretizationScheme::BDFConsistentSplitting)
  {
    AssertThrow(problem_type == ProblemType::Unsteady,
                dealii::ExcMessage("BDFConsistentSplitting requires ProblemType::Unsteady."));
    AssertThrow(large_deformation,
                dealii::ExcMessage("BDFConsistentSplitting requires large_deformation == true."));
    AssertThrow(bdf_order == 1 or bdf_order == 2,
                dealii::ExcMessage("bdf_order must be 1 or 2 for BDFConsistentSplitting."));
    AssertThrow(splitting_leray_factor >= 0.0,
                dealii::ExcMessage("splitting_leray_factor must be non-negative."));
    AssertThrow(splitting_volume_penalty_factor >= 0.0,
                dealii::ExcMessage("splitting_volume_penalty_factor must be non-negative."));
    AssertThrow(splitting_volume_penalty_crossover_time_step >= 0.0,
                dealii::ExcMessage(
                  "splitting_volume_penalty_crossover_time_step must be non-negative."));
    AssertThrow(splitting_augmented_lagrangian_factor >= 0.0,
                dealii::ExcMessage("splitting_augmented_lagrangian_factor must be non-negative."));
    AssertThrow(splitting_grad_div_parameter >= 0.0,
                dealii::ExcMessage("splitting_grad_div_parameter must be non-negative."));
    AssertThrow(splitting_subiterations >= 1,
                dealii::ExcMessage("splitting_subiterations must be at least 1."));
  }
}

bool
Parameters::involves_h_multigrid() const
{
  if(preconditioner == Preconditioner::Multigrid and multigrid_data.involves_h_transfer())
    return true;
  else if(temporal_discretization == TemporalDiscretizationScheme::BDFConsistentSplitting and
          pressure_preconditioner == Preconditioner::Multigrid and
          pressure_multigrid_data.involves_h_transfer())
    return true;
  else
    return false;
}

void
Parameters::set_devices(Device const device_in, Device const preconditioner_device_in)
{
  device                = device_in;
  preconditioner_device = preconditioner_device_in;

  // Multigrid on the GPU needs global coarsening.
  if(device == Device::GPU and preconditioner_device == Device::GPU and involves_h_multigrid())
    grid.create_coarse_triangulations = true;
}

void
Parameters::print(dealii::ConditionalOStream const & pcout, std::string const & name) const
{
  pcout << std::endl << name << std::endl;

  // MATHEMATICAL MODEL
  print_parameters_mathematical_model(pcout);

  // PHYSICAL QUANTITIES
  print_parameters_physical_quantities(pcout);

  // TEMPORAL DISCRETIZATION
  print_parameters_temporal_discretization(pcout);

  // SPATIAL DISCRETIZATION
  print_parameters_spatial_discretization(pcout);

  // SOLVER
  print_parameters_solver(pcout);
}

void
Parameters::print_parameters_mathematical_model(dealii::ConditionalOStream const & pcout) const
{
  pcout << std::endl << "Mathematical model:" << std::endl;

  print_parameter(pcout, "Problem type", problem_type);

  print_parameter(pcout, "Body force", body_force);

  print_parameter(pcout, "Large deformation", large_deformation);

  if(large_deformation)
  {
    print_parameter(pcout, "Pull back body force", pull_back_body_force);
    print_parameter(pcout, "Pull back traction", pull_back_traction);
    print_parameter(pcout, "Perform cell integral in spatial configuration", spatial_integration);
    if(std::abs(jacobian_tolerance - 1.0e-3) > 1.0e-15)
      print_parameter(pcout, "Jacobian tolerance", jacobian_tolerance);
  }
}

void
Parameters::print_parameters_physical_quantities(dealii::ConditionalOStream const & pcout) const
{
  pcout << std::endl << "Physical quantities:" << std::endl;

  if(problem_type == ProblemType::Unsteady)
  {
    print_parameter(pcout, "Density", density);

    if(weak_damping_active)
    {
      print_parameter(pcout, "Weak damping coefficient", weak_damping_coefficient);
    }
  }
}

void
Parameters::print_parameters_temporal_discretization(dealii::ConditionalOStream const & pcout) const
{
  pcout << std::endl << "Temporal discretization:" << std::endl;

  if(problem_type == ProblemType::QuasiStatic or problem_type == ProblemType::InverseAnalysis)
  {
    print_parameter(pcout, "load_increment", load_increment);
  }

  if(problem_type == ProblemType::Unsteady)
  {
    print_parameter(pcout, "Start time", start_time);
    print_parameter(pcout, "End time", end_time);
    print_parameter(pcout, "Max. number of time steps", max_number_of_time_steps);
    print_parameter(pcout, "Temporal refinements", n_refine_time);
    if(temporal_discretization == TemporalDiscretizationScheme::BDFConsistentSplitting)
    {
      print_parameter(pcout, "Temporal discretization", temporal_discretization);
      print_parameter(pcout, "BDF order", bdf_order);
      print_parameter(pcout, "Start with low order", bdf_start_with_low_order);
    }
    else
    {
      print_parameter(pcout, "Time integration type", gen_alpha_type);
      print_parameter(pcout, "Spectral radius", spectral_radius);
    }
    solver_info_data.print(pcout);
    if(restarted_simulation)
      restart_data.print(pcout);
  }
}

void
Parameters::print_parameters_spatial_discretization(dealii::ConditionalOStream const & pcout) const
{
  pcout << std::endl << "Spatial Discretization:" << std::endl;

  grid.print(pcout);

  print_parameter(pcout, "Mapping degree", mapping_degree);

  if(involves_h_multigrid())
    print_parameter(pcout, "Mapping degree coarse grids", mapping_degree_coarse_grids);

  print_parameter(pcout, "Polynomial degree", degree);

  if(enable_adaptivity)
  {
    amr_data.print(pcout,
                   problem_type == ProblemType::Unsteady or
                     problem_type == ProblemType::QuasiStatic);
  }

  if(temporal_discretization == TemporalDiscretizationScheme::BDFConsistentSplitting)
  {
    print_parameter(pcout, "Pressure degree", pressure_degree);
    print_parameter(pcout, "Cofactor treatment", splitting_cofactor_treatment);
    print_parameter(pcout, "Stress divergence recovery", splitting_stress_divergence_recovery);
    print_parameter(pcout, "Include geometric cofactor rate", splitting_include_geometric_rate);
    print_parameter(pcout, "Isochoric traction pressure BC", splitting_isochoric_traction_bc);
    print_parameter(pcout, "Leray uses BDF velocity history", splitting_leray_use_bdf_history);
    print_parameter(pcout, "Leray divergence factor c1", splitting_leray_factor);
    print_parameter(pcout, "Volume penalty factor c0", splitting_volume_penalty_factor);
    print_parameter(pcout,
                    "Volume penalty crossover time step",
                    splitting_volume_penalty_crossover_time_step);
    if(bdf_order > 1 and bdf_start_with_low_order)
    {
      print_parameter(pcout,
                      "Leray factor c1 (BDF1 startup)",
                      splitting_leray_factor_startup >= 0.0 ? splitting_leray_factor_startup :
                                                              splitting_leray_factor);
      print_parameter(pcout,
                      "Volume penalty c0 (BDF1 startup)",
                      splitting_volume_penalty_factor_startup >= 0.0 ?
                        splitting_volume_penalty_factor_startup :
                        splitting_volume_penalty_factor);
    }
    print_parameter(pcout, "Augmented Lagrangian factor", splitting_augmented_lagrangian_factor);
    print_parameter(pcout, "Grad-div parameter", splitting_grad_div_parameter);
    print_parameter(pcout, "Dashpot in pressure trace", splitting_dashpot_in_pressure_trace);
    print_parameter(pcout, "Momentum/pressure subiterations", splitting_subiterations);
    print_parameter(pcout, "Print step diagnostics", splitting_print_step_diagnostics);
  }

  print_parameter(pcout, "Use matrix-based operator", use_matrix_based_operator);

  if(use_matrix_based_operator)
  {
    print_parameter(pcout, "Sparse matrix type", sparse_matrix_type);
  }
}

void
Parameters::print_parameters_solver(dealii::ConditionalOStream const & pcout) const
{
  pcout << std::endl << "Solver:" << std::endl;

  // Inverse Analysis solver
  if(problem_type == ProblemType::InverseAnalysis)
  {
    pcout << std::endl << "Inverse analysis solver:" << std::endl;
    inverse_analysis_solver_parameters.print(pcout);
    print_parameter(pcout,
                    "Use separate fixed point solvers",
                    inverse_analysis_use_separate_ramp_solver);
    print_parameter(pcout, "Use extrapolation in ramp phase", use_extrapolation_continuation);
    print_parameter(pcout,
                    "Acceleration method (ramp phase)",
                    inverse_analysis_acceleration_method_ramp);
    print_parameter(pcout,
                    "Acceleration method (final phase)",
                    inverse_analysis_acceleration_method_final);
    // Print only if active, such that outputs of existing tests do not change.
    if(inverse_analysis_pull_back_fiber_directions)
      print_parameter(pcout, "Pull back fiber directions", true);
    if(inverse_analysis_robin_springs_at_target)
      print_parameter(pcout, "Robin springs at rest in target", true);
  }

  // nonlinear solver
  if(large_deformation)
  {
    pcout << std::endl << "Newton:" << std::endl;
    newton_solver_data.print(pcout);
  }

  // linear solver
  pcout << std::endl << "Linear solver:" << std::endl;
  solver_data.print(pcout);

  // Print only if active, such that outputs of existing tests do not change.
  if(device == Device::GPU)
  {
    print_parameter(pcout, "Device", device);
    print_parameter(pcout, "Preconditioner device", preconditioner_device);
  }

  // preconditioner for linear system of equations
  print_parameter(pcout, "Preconditioner", preconditioner);

  if(preconditioner == Preconditioner::Multigrid)
  {
    multigrid_data.print(pcout);

    if(large_deformation and multigrid_coarse_level_min_jacobian > 0.0)
      print_parameter(pcout, "Min. Jacobian on coarse levels", multigrid_coarse_level_min_jacobian);

    if(large_deformation and multigrid_level_invalid_jacobian_treatment !=
                               MultigridLevelInvalidJacobianTreatment::SameAsFine)
    {
      print_parameter(pcout,
                      "Invalid Jacobian treatment on MG levels",
                      multigrid_level_invalid_jacobian_treatment);
    }
  }
  if(temporal_discretization == TemporalDiscretizationScheme::BDFConsistentSplitting)
  {
    pcout << std::endl << "Pressure Poisson solver:" << std::endl;
    pressure_solver_data.print(pcout);
    print_parameter(pcout, "Pressure preconditioner", pressure_preconditioner);
    if(pressure_preconditioner == Preconditioner::Multigrid)
      pressure_multigrid_data.print(pcout);
  }
}

} // namespace Structure
} // namespace ExaDG
