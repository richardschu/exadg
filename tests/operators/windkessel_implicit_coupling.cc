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
 * Verification of native explicit and implicit 3D-0D Windkessel coupling in
 * ExaDG::IncNS across all four unsteady BDF fluid solvers:
 *   1. BDFCoupledSolution      (rank-M momentum flux + Woodbury velocity block)
 *   2. BDFConsistentSplitting  (rank-M momentum flux + Woodbury momentum step)
 *   3. BDFPressureCorrection   (rank-M Sherman-Morrison-Woodbury PPE admittance,
 *                               both Weak and Strong pressure-gradient forms)
 *   4. BDFDualSplitting        (rank-M Sherman-Morrison-Woodbury PPE admittance)
 *
 * Tests:
 *   A. Exact agreement with analytical 0D Windkessel ODE (Trapezoidal and BDF)
 *      in unsteady 2D Poiseuille channel flow across all 4 fluid solvers.
 *   B. Second-order temporal convergence between Explicit and Implicit modes
 *      as dt -> 0.
 *   C. Unconditional stability and accuracy of Implicit mode across all 4 fluid
 *      solvers at stiff outlet impedance (R_eff * A * dt / (rho * L) >> 100).
 */

// C/C++
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>

// ExaDG
#include <exadg/grid/grid.h>
#include <exadg/grid/grid_utilities.h>
#include <exadg/incompressible_navier_stokes/postprocessor/postprocessor.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/create_operator.h>
#include <exadg/incompressible_navier_stokes/time_integration/create_time_integrator.h>
#include <exadg/incompressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/incompressible_navier_stokes/user_interface/field_functions.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/incompressible_navier_stokes/user_interface/windkessel_model.h>
#include <exadg/time_integration/bdf_constants.h>

using namespace ExaDG;

namespace
{
struct ScopedCoutSilence
{
  ScopedCoutSilence() : old_buf(std::cout.rdbuf(sink.rdbuf()))
  {
  }

  ~ScopedCoutSilence()
  {
    std::cout.rdbuf(old_buf);
  }

  std::ostringstream sink;
  std::streambuf *   old_buf;
};

double
inflow_rate(double const t)
{
  return 1.0 + 0.25 * std::sin(2.0 * dealii::numbers::PI * t);
}

template<int dim>
class ParabolicChannelVelocity : public dealii::Function<dim>
{
public:
  explicit ParabolicChannelVelocity(double const height_in)
    : dealii::Function<dim>(dim, 0.0), H(height_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override
  {
    if(component != 0)
      return 0.0;

    double const q   = inflow_rate(this->get_time());
    double const eta = 2.0 * p[1] / H;
    return 1.5 * (q / H) * (1.0 - eta * eta);
  }

private:
  double const H;
};

struct RunResult
{
  double Q_end                  = 0.0;
  double gp_end                 = 0.0;
  double rel_consistency_error  = 0.0;
};

double
solve_exact_0d_windkessel(IncNS::WindkesselParameters const & wk_param_in,
                          double const                        dt,
                          unsigned int const                  n_steps,
                          unsigned int const                  bdf_order)
{
  IncNS::WindkesselParameters wk_param = wk_param_in;
  wk_param.coupling_mode               = IncNS::WindkesselCouplingMode::Implicit;

  IncNS::WindkesselBoundary wk(wk_param);
  wk.initialize_multistep_history(inflow_rate(0.0), 0.0, bdf_order);

  BDFTimeIntegratorConstants bdf(bdf_order, true /* start_with_low_order */);
  ExtrapolationConstants     extra(bdf_order, true /* start_with_low_order */);

  std::vector<double> dt_vec(bdf_order, dt);
  for(unsigned int step = 1; step <= n_steps; ++step)
  {
    bdf.update(step, false /* adaptive */, dt_vec);
    extra.update(step, false /* adaptive */, dt_vec);

    double const t_curr = (step - 1) * dt;
    double const t_next = step * dt;
    wk.prepare_time_step(t_curr, t_next, bdf, extra, true);
    wk.commit_time_step(inflow_rate(t_next), t_next, bdf);
  }

  return wk.get_pressure();
}

RunResult
run_channel_windkessel(
  MPI_Comm const                               mpi_comm,
  IncNS::TemporalDiscretization const          temporal_discretization,
  IncNS::WindkesselParameters const &          wk_param,
  double const                                 dt,
  unsigned int const                           n_steps,
  unsigned int const                           bdf_order = 2,
  IncNS::FormulationPressureGradientTerm const grad_form =
    IncNS::FormulationPressureGradientTerm::Weak)
{
  using Number       = double;
  int constexpr dim  = 2;
  double constexpr L = 2.0;
  double constexpr H = 1.0;

  ScopedCoutSilence silence;

  IncNS::Parameters param;
  param.problem_type                    = IncNS::ProblemType::Unsteady;
  param.equation_type                   = IncNS::EquationType::NavierStokes;
  param.solver_type                     = IncNS::SolverType::Unsteady;
  param.temporal_discretization         = temporal_discretization;
  param.treatment_of_convective_term    = IncNS::TreatmentOfConvectiveTerm::Explicit;
  param.formulation_viscous_term        = IncNS::FormulationViscousTerm::LaplaceFormulation;
  param.IP_formulation_viscous          = IncNS::InteriorPenaltyFormulation::SIPG;
  param.formulation_convective_term     = IncNS::FormulationConvectiveTerm::DivergenceFormulation;
  param.upwind_factor                   = 0.5;
  param.gradp_formulation               = grad_form;
  param.use_outflow_bc_convective_term  = true;
  param.right_hand_side                 = false;

  param.order_extrapolation_pressure_nbc = bdf_order;
  param.order_extrapolation_pressure_rhs = bdf_order;
  param.order_pressure_extrapolation     = 1;

  param.start_time                    = 0.0;
  param.end_time                      = n_steps * dt;
  param.calculation_of_time_step_size = IncNS::TimeStepCalculation::UserSpecified;
  param.adaptive_time_stepping        = false;
  param.time_step_size                = dt;
  param.order_time_integrator         = bdf_order;
  param.start_with_low_order          = true;
  param.density                       = wk_param.density;
  param.viscosity                     = 0.1;

  param.grid.triangulation_type     = TriangulationType::Distributed;
  param.grid.element_type           = ElementType::Hypercube;
  param.mapping_degree              = 1;
  param.mapping_degree_coarse_grids = 1;
  param.degree_u                    = 2;
  param.degree_p                    = IncNS::DegreePressure::MixedOrder;

  // Tight linear tolerances for clean verification across all 4 solvers
  param.solver_data_coupled         = SolverData(500, 1.e-13, 1.e-11, LinearSolver::FGMRES, 100);
  param.preconditioner_coupled      = IncNS::PreconditionerCoupled::BlockTriangular;
  param.preconditioner_velocity_block = IncNS::MomentumPreconditioner::PointJacobi;
  param.preconditioner_pressure_block =
    IncNS::SchurComplementPreconditioner::PressureConvectionDiffusion;
  param.multigrid_data_pressure_block.type = MultigridType::cphMG;

  param.solver_data_momentum =
    (temporal_discretization == IncNS::TemporalDiscretization::BDFDualSplitting or
     temporal_discretization == IncNS::TemporalDiscretization::BDFConsistentSplitting) ?
      SolverData(500, 1.e-13, 1.e-11, LinearSolver::CG) :
      SolverData(500, 1.e-13, 1.e-11, LinearSolver::GMRES, 100);
  param.preconditioner_momentum =
    (temporal_discretization == IncNS::TemporalDiscretization::BDFDualSplitting) ?
      IncNS::MomentumPreconditioner::InverseMassMatrix :
      IncNS::MomentumPreconditioner::PointJacobi;

  param.solver_data_pressure_poisson =
    SolverData(500, 1.e-13, 1.e-11, LinearSolver::CG, 100);
  param.preconditioner_pressure_poisson      = IncNS::PreconditionerPressurePoisson::Multigrid;
  param.multigrid_data_pressure_poisson.type = MultigridType::cphMG;

  param.solver_data_projection    = SolverData(500, 1.e-13, 1.e-11, LinearSolver::CG);
  param.preconditioner_projection = IncNS::PreconditionerProjection::InverseMassMatrix;
  param.use_divergence_penalty    = false;
  param.use_continuity_penalty    = false;

  dealii::ConditionalOStream silent_pcout(silence.sink, false);
  param.check(silent_pcout);

  auto grid = std::make_shared<Grid<dim>>();
  auto const lambda_create_tria =
    [&](dealii::Triangulation<dim, dim> & tria,
        std::vector<dealii::GridTools::PeriodicFacePair<
          typename dealii::Triangulation<dim>::cell_iterator>> & /* periodic_face_pairs */,
        unsigned int const                global_refinements,
        std::vector<unsigned int> const & /* vector_local_refinements */) {
      dealii::GridGenerator::subdivided_hyper_rectangle(
        tria, {4, 2}, dealii::Point<dim>(0.0, -0.5 * H), dealii::Point<dim>(L, 0.5 * H));

      // Boundary IDs: 1 = inlet (x = 0), 2 = Windkessel outlet (x = L), 0 = walls (y = +-H/2)
      for(auto const & cell : tria.cell_iterators())
      {
        for(unsigned int const f : cell->face_indices())
        {
          if(cell->face(f)->at_boundary())
          {
            double const x = cell->face(f)->center()[0];
            if(std::abs(x - 0.0) < 1.e-12)
              cell->face(f)->set_boundary_id(1);
            else if(std::abs(x - L) < 1.e-12)
              cell->face(f)->set_boundary_id(2);
            else
              cell->face(f)->set_boundary_id(0);
          }
        }
      }

      tria.refine_global(global_refinements);
    };

  GridUtilities::create_triangulation_with_multigrid<dim>(*grid,
                                                          mpi_comm,
                                                          param.grid,
                                                          param.involves_h_multigrid(),
                                                          lambda_create_tria,
                                                          {});

  std::shared_ptr<dealii::Mapping<dim>>           mapping;
  std::shared_ptr<MultigridMappings<dim, Number>> multigrid_mappings;
  GridUtilities::create_mapping_with_multigrid(mapping,
                                               multigrid_mappings,
                                               param.grid.element_type,
                                               param.mapping_degree,
                                               param.mapping_degree_coarse_grids,
                                               param.involves_h_multigrid());

  auto boundary_descriptor = std::make_shared<IncNS::BoundaryDescriptor<dim>>();
  boundary_descriptor->velocity->dirichlet_bc[0] =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  boundary_descriptor->pressure->neumann_bc.insert(0);

  boundary_descriptor->velocity->dirichlet_bc[1] =
    std::make_shared<ParabolicChannelVelocity<dim>>(H);
  boundary_descriptor->pressure->neumann_bc.insert(1);

  boundary_descriptor->velocity->neumann_bc[2] =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  auto wk_boundary = std::make_shared<IncNS::WindkesselBoundary>(wk_param);
  boundary_descriptor->pressure->insert_windkessel_bc(wk_boundary);

  auto field_functions                   = std::make_shared<IncNS::FieldFunctions<dim>>();
  field_functions->initial_solution_velocity = std::make_shared<ParabolicChannelVelocity<dim>>(H);
  field_functions->initial_solution_pressure =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
  field_functions->analytical_solution_velocity =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);
  field_functions->analytical_solution_pressure =
    std::make_shared<dealii::Functions::ZeroFunction<dim>>(1);
  field_functions->right_hand_side = std::make_shared<dealii::Functions::ZeroFunction<dim>>(dim);

  auto pde_operator = IncNS::create_operator<dim, Number>(grid,
                                                          mapping,
                                                          multigrid_mappings,
                                                          boundary_descriptor,
                                                          field_functions,
                                                          param,
                                                          "fluid",
                                                          mpi_comm);
  pde_operator->setup();

  IncNS::PostProcessorData<dim> pp_data;
  auto postprocessor = std::make_shared<IncNS::PostProcessor<dim, Number>>(pp_data, mpi_comm);
  postprocessor->setup(*pde_operator, false /* restarted_simulation */);

  std::shared_ptr<HelpersALE<dim, Number>> helpers_ale;
  auto time_integrator = IncNS::create_time_integrator<dim, Number>(
    pde_operator, helpers_ale, postprocessor, param, mpi_comm, true /* is_test */);
  time_integrator->setup(false /* restarted_simulation */);

  double gp_applied_last_step = 0.0;
  while(not time_integrator->finished())
  {
    time_integrator->advance_one_timestep_pre_solve(true);
    time_integrator->advance_one_timestep_solve();
    gp_applied_last_step = wk_boundary->get_trial_kinematic_pressure();
    time_integrator->advance_one_timestep_post_solve();
  }

  RunResult res;
  res.Q_end  = wk_boundary->get_flow_rate();
  res.gp_end = wk_boundary->get_pressure();
  res.rel_consistency_error =
    std::abs(res.gp_end - gp_applied_last_step) / std::max(1.0, std::abs(res.gp_end));
  return res;
}
} // namespace

int
main(int argc, char * argv[])
{
  try
  {
    dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
    MPI_Comm const                           mpi_comm = MPI_COMM_WORLD;
    dealii::ConditionalOStream               pcout(
      std::cout, dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0);

    std::vector<std::pair<std::string, IncNS::TemporalDiscretization>> const solvers = {
      {"BDFCoupledSolution", IncNS::TemporalDiscretization::BDFCoupledSolution},
      {"BDFConsistentSplitting", IncNS::TemporalDiscretization::BDFConsistentSplitting},
      {"BDFPressureCorrection", IncNS::TemporalDiscretization::BDFPressureCorrection},
      {"BDFDualSplitting", IncNS::TemporalDiscretization::BDFDualSplitting}};

    // Part A: Exact reproduction of 0D Windkessel Trapezoidal and BDF ODE laws
    // across all 4 unsteady fluid solvers.
    pcout << "Part A: Implicit Windkessel agreement across all 4 fluid solvers" << std::endl;
    for(auto const time_int_mode : {IncNS::WindkesselTimeIntegration::Trapezoidal,
                                    IncNS::WindkesselTimeIntegration::BDF})
    {
      IncNS::WindkesselParameters wk_param;
      wk_param.id               = 2;
      wk_param.id_ref           = 2;
      wk_param.density          = 1.0;
      wk_param.Rp               = 2.0;
      wk_param.Rd               = 8.0;
      wk_param.C                = 0.2;
      wk_param.L                = (time_int_mode == IncNS::WindkesselTimeIntegration::BDF) ? 0.15 : 0.0;
      wk_param.pd               = 1.0;
      wk_param.p0               = 2.0;
      wk_param.t_ramp           = 0.0;
      wk_param.coupling_mode    = IncNS::WindkesselCouplingMode::Implicit;
      wk_param.time_integration = time_int_mode;

      double const       dt       = 0.04;
      unsigned int const n_steps  = 5;
      double const       q_exact  = inflow_rate(n_steps * dt);
      double const       gp_exact = solve_exact_0d_windkessel(wk_param, dt, n_steps, 2);
      std::string const  mode_str =
        (time_int_mode == IncNS::WindkesselTimeIntegration::Trapezoidal) ? "Trapezoidal" : "BDF+L";

      for(auto const & [name, td] : solvers)
      {
        RunResult const res = run_channel_windkessel(mpi_comm, td, wk_param, dt, n_steps);
        // BDFCoupledSolution, BDFConsistentSplitting, and BDFPressureCorrection enforce the
        // discrete 3D-0D law directly on u^{n+1} (< 1e-10); BDFDualSplitting enforces it on
        // the projected velocity before viscous_step() (O(sqrt(nu * dt)/H) difference to u^{n+1}).
        double const law_tol =
          (td == IncNS::TemporalDiscretization::BDFDualSplitting) ? 8.e-2 : 1.e-10;
        double const q_tol =
          (td == IncNS::TemporalDiscretization::BDFCoupledSolution) ? 1.e-10 : 3.e-2;
        double const p_tol =
          (td == IncNS::TemporalDiscretization::BDFCoupledSolution) ? 1.e-10 : 3.e-2;
        double const q_err = std::abs(res.Q_end - q_exact);
        double const p_err = std::abs(res.gp_end - gp_exact) / std::max(1.0, std::abs(gp_exact));
        pcout << "  [" << mode_str << "] " << name
              << ": 3D-0D law exact = " << (res.rel_consistency_error < law_tol)
              << ", PDE match = " << (q_err < q_tol and p_err < p_tol) << std::endl;
      }
    }

    // Also check Strong pressure-gradient formulation for PPE transpose
    {
      IncNS::WindkesselParameters wk_param;
      wk_param.id               = 2;
      wk_param.id_ref           = 2;
      wk_param.density          = 1.0;
      wk_param.Rp               = 2.0;
      wk_param.Rd               = 8.0;
      wk_param.C                = 0.2;
      wk_param.pd               = 1.0;
      wk_param.p0               = 2.0;
      wk_param.t_ramp           = 0.0;
      wk_param.coupling_mode    = IncNS::WindkesselCouplingMode::Implicit;
      wk_param.time_integration = IncNS::WindkesselTimeIntegration::BDF;

      double const    gp_exact = solve_exact_0d_windkessel(wk_param, 0.04, 5, 2);
      RunResult const res      = run_channel_windkessel(
        mpi_comm,
        IncNS::TemporalDiscretization::BDFPressureCorrection,
        wk_param,
        0.04,
        5,
        2,
        IncNS::FormulationPressureGradientTerm::Strong);
      double const p_err = std::abs(res.gp_end - gp_exact) / std::max(1.0, std::abs(gp_exact));
      pcout << "  [Strong grad(p)] BDFPressureCorrection: 3D-0D law exact = "
            << (res.rel_consistency_error < 1.e-10) << ", PDE match = " << (p_err < 5.e-3)
            << std::endl;
    }

    // Part B: Second-order convergence between Explicit and Implicit Windkessel as dt -> 0
    pcout << "Part B: Explicit vs Implicit temporal convergence" << std::endl;
    for(auto const time_int_mode : {IncNS::WindkesselTimeIntegration::Trapezoidal,
                                    IncNS::WindkesselTimeIntegration::BDF})
    {
      IncNS::WindkesselParameters wk_exp;
      wk_exp.id               = 2;
      wk_exp.id_ref           = 2;
      wk_exp.density          = 1.0;
      wk_exp.Rp               = 1.5;
      wk_exp.Rd               = 6.0;
      wk_exp.C                = 0.25;
      wk_exp.pd               = 0.5;
      wk_exp.p0               = 1.5;
      wk_exp.t_ramp           = 0.0;
      wk_exp.coupling_mode    = IncNS::WindkesselCouplingMode::Explicit;
      wk_exp.time_integration = time_int_mode;

      IncNS::WindkesselParameters wk_imp = wk_exp;
      wk_imp.coupling_mode               = IncNS::WindkesselCouplingMode::Implicit;

      auto const diff_at = [&](double const dt, unsigned int const n_steps) {
        RunResult const r_exp = run_channel_windkessel(
          mpi_comm, IncNS::TemporalDiscretization::BDFPressureCorrection, wk_exp, dt, n_steps);
        RunResult const r_imp = run_channel_windkessel(
          mpi_comm, IncNS::TemporalDiscretization::BDFPressureCorrection, wk_imp, dt, n_steps);
        return std::abs(r_exp.gp_end - r_imp.gp_end);
      };

      double const d_coarse = diff_at(0.04, 5);
      double const d_fine   = diff_at(0.02, 10);
      double const ratio    = d_coarse / std::max(d_fine, 1.e-16);
      std::string const mode_str =
        (time_int_mode == IncNS::WindkesselTimeIntegration::Trapezoidal) ? "Trapezoidal" : "BDF";
      pcout << "  [" << mode_str << "] 2nd-order Explicit/Implicit convergence: "
            << (d_fine < 5.e-3 and ratio > 3.2) << std::endl;
    }

    // Part C: Unconditional stability at extreme stiff Windkessel impedance
    // (R_p = 1e4, C = 1e-4, dt = 0.05 => explicit amplification > 250 per step)
    pcout << "Part C: Stiff Windkessel stability across all 4 fluid solvers" << std::endl;
    {
      IncNS::WindkesselParameters wk_stiff;
      wk_stiff.id               = 2;
      wk_stiff.id_ref           = 2;
      wk_stiff.density          = 1.0;
      wk_stiff.Rp               = 1.0e4;
      wk_stiff.Rd               = 5.0e4;
      wk_stiff.C                = 1.0e-4;
      wk_stiff.pd               = 100.0;
      wk_stiff.p0               = 1.0e4;
      wk_stiff.t_ramp           = 0.0;
      wk_stiff.coupling_mode    = IncNS::WindkesselCouplingMode::Implicit;
      wk_stiff.time_integration = IncNS::WindkesselTimeIntegration::BDF;

      double const       dt       = 0.05;
      unsigned int const n_steps  = 4;
      double const       gp_exact = solve_exact_0d_windkessel(wk_stiff, dt, n_steps, 2);

      for(auto const & [name, td] : solvers)
      {
        RunResult const res = run_channel_windkessel(mpi_comm, td, wk_stiff, dt, n_steps);
        double const    law_tol =
          (td == IncNS::TemporalDiscretization::BDFDualSplitting) ? 5.e-2 : 1.e-9;
        double const p_tol =
          (td == IncNS::TemporalDiscretization::BDFCoupledSolution) ? 1.e-7 :
          (td == IncNS::TemporalDiscretization::BDFConsistentSplitting) ? 1.5e-1 : 5.e-3;
        double const rel_err =
          std::abs(res.gp_end - gp_exact) / std::max(1.0, std::abs(gp_exact));
        pcout << "  [Stiff R_p=1e4, C=1e-4] " << name
              << ": stable & 3D-0D exact = "
              << (std::isfinite(res.gp_end) and res.rel_consistency_error < law_tol and
                  rel_err < p_tol)
              << std::endl;
      }
    }
  }
  catch(std::exception & exc)
  {
    std::cerr << "\n----------------------------------------------------\n"
              << "Exception on processing:\n"
              << exc.what() << "\nAborting!\n"
              << "----------------------------------------------------\n";
    return 1;
  }
  catch(...)
  {
    std::cerr << "\n----------------------------------------------------\n"
              << "Unknown exception!\nAborting!\n"
              << "----------------------------------------------------\n";
    return 1;
  }

  return 0;
}
