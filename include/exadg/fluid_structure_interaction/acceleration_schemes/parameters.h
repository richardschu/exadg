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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_ACCELERATION_SCHEMES_PARAMETERS_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_ACCELERATION_SCHEMES_PARAMETERS_H_

// deal.II
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/patterns.h>

// ExaDG
#include <exadg/fluid_structure_interaction/user_interface/prestress_data.h>
#include <exadg/incompressible_navier_stokes/user_interface/divergence_correction_iterations_data.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/fixed_point_solver.h>
#include <exadg/utilities/enum_patterns.h>

namespace ExaDG
{
namespace FSI
{
// Fields updated in the coupling iterations of a time step after the first one:
//  - Implicit: mesh, fluid velocity and pressure, and structure.
//  - GeometricExplicit: fluid velocity and pressure, and structure.
//  - ImplicitPressureStructure: fluid pressure and structure. The fluid
//    velocity is updated once more after the coupling iterations.
//  - ImplicitVelocityStructure: fluid velocity and structure.
// All fields are updated in the first coupling iteration.
enum class UpdateMethod
{
  Undefined,
  Implicit,
  GeometricExplicit,
  ImplicitPressureStructure,
  ImplicitVelocityStructure
};

// The Robin coupling condition
// sigma_s * n_s + alpha * v_s = sigma_f * n_s + alpha * g
// is applied on the structure side only, where g is the velocity given to the
// fluid as Dirichlet data in the current coupling iteration. The fluid sees a
// pure Dirichlet condition u_f = g. The alpha terms cancel at convergence, so
// alpha affects the convergence of the partitioned scheme, but the converged
// solution only up to the tolerance of the partitioned scheme.
enum class CouplingMethod
{
  Undefined,
  DirichletNeumann,
  DirichletRobinFixedParameter,
  DirichletRobinAdaptiveParameter
};

// Transfer of the fluid traction to the structure:
//  - PointEvaluation: the fluid traction sigma_f n_f is interpolated into the
//    fluid velocity space and evaluated in the quadrature points of the
//    structure, where it is applied as NeumannCached boundary condition.
//  - Residual: the fluid computes the force in its quadrature points of the
//    interface, i.e., the numerical fluxes of the momentum equation on the
//    boundary (the interior penalty flux of the viscous term, the pressure, the
//    convective flux and, if InterfaceForceContinuityPenalty is true, the
//    boundary term of the continuity penalty), integrated over the deformed
//    fluid interface. The
//    structure receives the corresponding force vector via the transpose of
//    the evaluation of the structure velocity in these points, which makes the
//    transfer energy conserving and applicable to non-matching grids. The force
//    is a dead load in the structure within a coupling iteration. Since the
//    force is integrated over the deformed interface, it contains the change of
//    the interface area also for linear elasticity, whereas PointEvaluation
//    applies the traction on the reference interface in this case.
// The default is PointEvaluation.
enum class TractionTransfer
{
  PointEvaluation,
  Residual
};

// The initial guess used in the FSI coupling loop is computed using an extrapolation of suitable
// order (defined within the single-field time integrators) or the last iterate from the previous
// time step.
enum class InitialGuessCouplingScheme
{
  SolutionExtrapolatedToEndOfTimeStep,
  ConvergedSolutionOfPreviousTimeStep
};

enum class CouplingScheme
{
  Partitioned,
  Monolithic
};

enum class BlockPreconditionerType
{
  BlockJacobi,
  BlockGaussSeidelFluidFirst,
  BlockGaussSeidelStructureFirst,
  BlockLowerTriangularSchur,
  BlockLDUSchur
};

enum class SchurPreconditionerType
{
  StructureOnly,
  LocalRobin,
  AddedMassDtN
};

enum class AddedMassVariant
{
  ExactPoisson,
  MultigridVcycle,
  FrozenMesh,
  LowRankWoodbury
};

enum class MonolithicGeometryUpdate
{
  FixedPoint,
  InsideResidual
};

enum class PartitionedConvergenceCriterion
{
  DisplacementIncrement,
  CoupledForceResidual,
  Both
};

struct Parameters
{
  Parameters()
    : coupling_scheme(CouplingScheme::Partitioned),
      acceleration_method(FixedPointSolver::AccelerationMethod::Undefined),
      update_method(UpdateMethod::Implicit),
      coupling_method(CouplingMethod::DirichletNeumann),
      robin_parameter_scale(0.0),
      abs_tol(1.e-12),
      rel_tol(1.e-3),
      omega_init(0.1),
      initial_guess_coupling_scheme(
        InitialGuessCouplingScheme::SolutionExtrapolatedToEndOfTimeStep),
      displacement_extrapolation_order(2),
      reused_time_steps(0),
      partitioned_max_iter(100),
      drop_tol_QR(FixedPointSolver::Parameters().drop_tol_QR),
      drop_tol_QR_max_norm(FixedPointSolver::Parameters().drop_tol_QR_max_norm),
      geometric_tolerance(1.e-10),
      traction_transfer(TractionTransfer::PointEvaluation),
      interface_force_continuity_penalty(true),
      block_preconditioner_type(BlockPreconditionerType::BlockLDUSchur),
      schur_preconditioner_type(SchurPreconditionerType::AddedMassDtN),
      added_mass_variant(AddedMassVariant::MultigridVcycle),
      monolithic_geometry_update(MonolithicGeometryUpdate::FixedPoint),
      monolithic_max_newton_iter(30),
      monolithic_max_krylov_iter(100),
      monolithic_krylov_restart(50),
      monolithic_linear_rel_tol(1.e-2),
      schur_solver_rel_tol(1.e-2),
      schur_solver_max_iter(30),
      added_mass_vcycles(1),
      added_mass_poisson_rel_tol(1.e-6),
      added_mass_update_every_time_steps(10),
      added_mass_low_rank(16),
      include_viscous_impedance(true),
      include_outlet_impedance_in_preconditioner(true),
      include_outlet_impedance_in_block_p00(true),
      include_net_volume_robin_correction(false),
      jfnk_perturbation(1.e-7),
      use_interface_trace_probe_scaling(true),
      partitioned_convergence_criterion(PartitionedConvergenceCriterion::DisplacementIncrement),
      partitioned_inexact_inner_solvers(false),
      partitioned_inner_rel_tol_factor(0.1),
      print_detailed_work_stats(false),
      print_extended_diagnostics(false),
      run_operator_diagnostics(false),
      operator_diagnostics_output_file("")
  {
  }

  void
  add_parameters(dealii::ParameterHandler & prm, std::string const & subsection_name = "FSI")
  {
    prm.enter_subsection(subsection_name);
    {
      prm.add_parameter("CouplingScheme",
                        coupling_scheme,
                        "FSI coupling scheme: Partitioned or Monolithic.",
                        Patterns::Enum<CouplingScheme>(),
                        false);
      prm.add_parameter("AccelerationMethod",
                        acceleration_method,
                        "Acceleration method.",
                        Patterns::Enum<FixedPointSolver::AccelerationMethod>(),
                        false);
      prm.add_parameter(
        "UpdateMethod", update_method, "Update method.", Patterns::Enum<UpdateMethod>(), false);
      prm.add_parameter("CouplingMethod",
                        coupling_method,
                        "Coupling method.",
                        Patterns::Enum<CouplingMethod>(),
                        false);
      prm.add_parameter("RobinParameterScale",
                        robin_parameter_scale,
                        "Robin parameter alpha in kg/(m^2 s) for "
                        "DirichletRobinFixedParameter. For "
                        "DirichletRobinAdaptiveParameter and for Monolithic "
                        "LocalRobin preconditioning, a length l in m "
                        "giving alpha = l * rho_f * gamma_0 / dt (0 selects "
                        "0.02 * |Gamma|^{1/(dim-1)}), see Badia, Nobile and "
                        "Vergara, J. Comput. Phys. 227 (2008).",
                        dealii::Patterns::Double(),
                        false);
      prm.add_parameter(
        "AbsTol", abs_tol, "Absolute solver tolerance.", dealii::Patterns::Double(0.0, 1.0), true);
      prm.add_parameter(
        "RelTol", rel_tol, "Relative solver tolerance.", dealii::Patterns::Double(0.0, 1.0), true);
      prm.add_parameter("OmegaInit",
                        omega_init,
                        "Initial relaxation parameter.",
                        dealii::Patterns::Double(0.0, 1.0),
                        false);
      prm.add_parameter("InitialGuessCouplingScheme",
                        initial_guess_coupling_scheme,
                        "Scheme for initial guess for the FSI coupling loop at every time step.",
                        Patterns::Enum<InitialGuessCouplingScheme>(),
                        false);
      prm.add_parameter("DisplacementExtrapolationOrder",
                        displacement_extrapolation_order,
                        "Polynomial order (1 or 2) of the displacement extrapolation d* at the "
                        "start of a time step.",
                        dealii::Patterns::Integer(1, 2),
                        false);
      prm.add_parameter("ReusedTimeSteps",
                        reused_time_steps,
                        "Number of time steps reused for acceleration.",
                        dealii::Patterns::Integer(0, 100),
                        false);
      prm.add_parameter("PartitionedMaxIter",
                        partitioned_max_iter,
                        "Maximum number of fixed-point iterations.",
                        dealii::Patterns::Integer(1, 1000),
                        false);
      prm.add_parameter("DropTolQR",
                        drop_tol_QR,
                        "IQN methods: drop a column in the QR decomposition if its norm after "
                        "orthogonalization is below DropTolQR times its initial norm.",
                        dealii::Patterns::Double(0.0, 1.0),
                        false);
      prm.add_parameter("DropTolQRMaxNorm",
                        drop_tol_QR_max_norm,
                        "IQN methods: drop a column in the QR decomposition if its norm after "
                        "orthogonalization is below DropTolQRMaxNorm times the largest initial "
                        "norm of all columns, 0 disables this criterion.",
                        dealii::Patterns::Double(0.0, 1.0),
                        false);
      prm.add_parameter("GeometricTolerance",
                        geometric_tolerance,
                        "Tolerance used to locate points at FSI interface.",
                        dealii::Patterns::Double(0.0, 1.0),
                        false);
      prm.add_parameter("TractionTransfer",
                        traction_transfer,
                        "Transfer of the fluid traction to the structure.",
                        Patterns::Enum<TractionTransfer>(),
                        false);
      prm.add_parameter("InterfaceForceContinuityPenalty",
                        interface_force_continuity_penalty,
                        "Include the boundary term of the continuity penalty operator in the "
                        "residual-based fluid interface force.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("BlockPreconditionerType",
                        block_preconditioner_type,
                        "2x2 block preconditioner for composed FSI operators.",
                        Patterns::Enum<BlockPreconditionerType>(),
                        false);
      prm.add_parameter("SchurPreconditionerType",
                        schur_preconditioner_type,
                        "Interface Schur-complement approximation.",
                        Patterns::Enum<SchurPreconditionerType>(),
                        false);
      prm.add_parameter("AddedMassVariant",
                        added_mass_variant,
                        "Cost/robustness variant of AddedMassDtN.",
                        Patterns::Enum<AddedMassVariant>(),
                        false);
      prm.add_parameter("MonolithicGeometryUpdate",
                        monolithic_geometry_update,
                        "ALE mesh treatment for monolithic UpdateMethod::Implicit.",
                        Patterns::Enum<MonolithicGeometryUpdate>(),
                        false);
      prm.add_parameter("MonolithicMaxNewtonIter",
                        monolithic_max_newton_iter,
                        "Maximum outer Newton iterations of monolithic FSI.",
                        dealii::Patterns::Integer(1, 1000),
                        false);
      prm.add_parameter("MonolithicMaxKrylovIter",
                        monolithic_max_krylov_iter,
                        "Maximum FGMRES iterations per monolithic Newton step.",
                        dealii::Patterns::Integer(1, 1000),
                        false);
      prm.add_parameter("MonolithicKrylovRestart",
                        monolithic_krylov_restart,
                        "FGMRES basis restart size for monolithic FSI.",
                        dealii::Patterns::Integer(1, 500),
                        false);
      prm.add_parameter("MonolithicLinearRelTol",
                        monolithic_linear_rel_tol,
                        "Relative FGMRES tolerance per monolithic Newton step.",
                        dealii::Patterns::Double(1.e-14, 1.0),
                        false);
      prm.add_parameter("SchurSolverRelTol",
                        schur_solver_rel_tol,
                        "Relative tolerance of inner (A_ss + S_fs) solve.",
                        dealii::Patterns::Double(1.e-14, 1.0),
                        false);
      prm.add_parameter("SchurSolverMaxIter",
                        schur_solver_max_iter,
                        "Maximum iterations of inner (A_ss + S_fs) solve (0 = single MG V-cycle).",
                        dealii::Patterns::Integer(0, 1000),
                        false);
      prm.add_parameter("AddedMassVcycles",
                        added_mass_vcycles,
                        "Number of pressure-Laplace MG V-cycles in AddedMassDtN.",
                        dealii::Patterns::Integer(1, 20),
                        false);
      prm.add_parameter("AddedMassPoissonRelTol",
                        added_mass_poisson_rel_tol,
                        "Relative CG tolerance for ExactPoisson AddedMassDtN.",
                        dealii::Patterns::Double(1.e-14, 1.0),
                        false);
      prm.add_parameter("AddedMassUpdateEveryTimeSteps",
                        added_mass_update_every_time_steps,
                        "Rebuild stride in time steps for FrozenMesh and LowRankWoodbury.",
                        dealii::Patterns::Integer(1, 10000),
                        false);
      prm.add_parameter("AddedMassLowRank",
                        added_mass_low_rank,
                        "Subspace rank r for LowRankWoodbury AddedMassDtN.",
                        dealii::Patterns::Integer(1, 200),
                        false);
      prm.add_parameter("IncludeViscousImpedance",
                        include_viscous_impedance,
                        "Include local Nitsche viscous impedance in Schur preconditioner.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("IncludeOutletImpedanceInPreconditioner",
                        include_outlet_impedance_in_preconditioner,
                        "Include implicit 0D/1D port-admittance Woodbury correction in the "
                        "wall Schur preconditioner.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("IncludeOutletImpedanceInBlockP00",
                        include_outlet_impedance_in_block_p00,
                        "Include implicit 0D/1D port-admittance Woodbury correction in the "
                        "pressure block P_00 of Mode 1 PressureStructureMonolithicSolver.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("IncludeNetVolumeRobinCorrection",
                        include_net_volume_robin_correction,
                        "Include rank-1 scalar net-volume outlet impedance filter in "
                        "partitioned Dirichlet-Robin coupling iterations.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("JFNKPerturbation",
                        jfnk_perturbation,
                        "Relative finite-difference step for monolithic JFNK fluid probes.",
                        dealii::Patterns::Double(1.e-13, 1.e-1),
                        false);
      prm.add_parameter("UseInterfaceTraceProbeScaling",
                        use_interface_trace_probe_scaling,
                        "Normalize JFNK probe perturbation by interface trace norm ||T w|| "
                        "instead of solid volume norm ||w||.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("PartitionedConvergenceCriterion",
                        partitioned_convergence_criterion,
                        "Convergence criterion for partitioned FSI solver.",
                        Patterns::Enum<PartitionedConvergenceCriterion>(),
                        false);
      prm.add_parameter("PartitionedInexactInnerSolvers",
                        partitioned_inexact_inner_solvers,
                        "Abbreviate inner fluid and solid solves during early partitioned "
                        "coupling iterations.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("PartitionedInnerRelTolFactor",
                        partitioned_inner_rel_tol_factor,
                        "Factor multiplying the current partitioned relative residual ratio "
                        "to set inner solver tolerances when PartitionedInexactInnerSolvers "
                        "is enabled.",
                        dealii::Patterns::Double(1.e-4, 1.0),
                        false);
      prm.add_parameter("PrintDetailedWorkStats",
                        print_detailed_work_stats,
                        "Print machine-readable [FSI_WORK_STATS] V-cycle and residual summary.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("PrintExtendedDiagnostics",
                        print_extended_diagnostics,
                        "Print multigrid level summaries, per-step mechanical/port diagnostics, "
                        "and partitioned iteration residual histories.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("RunOperatorDiagnostics",
                        run_operator_diagnostics,
                        "Run virtual-work, Schur-complement, FD-Jacobian, and generalized-spectrum "
                        "diagnostics on the final time step.",
                        dealii::Patterns::Bool(),
                        false);
      prm.add_parameter("OperatorDiagnosticsOutputFile",
                        operator_diagnostics_output_file,
                        "Optional CSV path to write generalized eigenvalues and modal energies.",
                        dealii::Patterns::Anything(),
                        false);
    }
    divergence_correction_iterations.add_parameters(prm);
    prestress.add_parameters(prm);
    prm.leave_subsection();
  }

  void
  check() const
  {
    // The point evaluation of the fluid traction uses the quadrature points of
    // the structure, which are given in the stress-free configuration in case
    // of a prestressed start.
    AssertThrow(not prestress.active() or traction_transfer == TractionTransfer::Residual,
                dealii::ExcMessage("FSI::Parameters: a prestressed start (PrestressMode) "
                                   "requires TractionTransfer = Residual."));

    divergence_correction_iterations.check();
    AssertThrow(not divergence_correction_iterations.is_active() or
                  update_method == UpdateMethod::ImplicitPressureStructure,
                dealii::ExcMessage("FSI::Parameters: the iterations of the divergence correction "
                                   "of the coupling scheme are only implemented for UpdateMethod = "
                                   "ImplicitPressureStructure. Use the parameters of the fluid for "
                                   "the other update methods."));

    if(coupling_scheme == CouplingScheme::Partitioned)
    {
      AssertThrow(acceleration_method != FixedPointSolver::AccelerationMethod::Undefined,
                  dealii::ExcMessage("FSI::Parameters: AccelerationMethod must be specified when "
                                     "CouplingScheme = Partitioned."));
      AssertThrow(partitioned_max_iter >= 1,
                  dealii::ExcMessage("FSI::Parameters: PartitionedMaxIter must be >= 1."));
    }
    else if(coupling_scheme == CouplingScheme::Monolithic)
    {
      bool const needs_inner_krylov =
        (schur_preconditioner_type == SchurPreconditionerType::LocalRobin) or
        (schur_preconditioner_type == SchurPreconditionerType::AddedMassDtN and
         added_mass_variant != AddedMassVariant::LowRankWoodbury);
      AssertThrow(not needs_inner_krylov or schur_solver_max_iter >= 1,
                  dealii::ExcMessage(
                    "FSI::Parameters: SchurSolverMaxIter = 0 applies only the unperturbed "
                    "structure preconditioner and ignores fluid added-mass / Robin impedance; "
                    "set SchurSolverMaxIter >= 1 (or use StructureOnly / LowRankWoodbury)."));
    }
  }

  CouplingScheme                       coupling_scheme;
  FixedPointSolver::AccelerationMethod acceleration_method;
  UpdateMethod                         update_method;
  CouplingMethod                       coupling_method;
  double                               robin_parameter_scale;
  double                               abs_tol;
  double                               rel_tol;
  double                               omega_init;
  InitialGuessCouplingScheme           initial_guess_coupling_scheme;
  unsigned int                         displacement_extrapolation_order;
  unsigned int                         reused_time_steps;
  unsigned int                         partitioned_max_iter;
  double                               drop_tol_QR;
  double                               drop_tol_QR_max_norm;

  // tolerance used to locate points at the fluid-structure interface
  double geometric_tolerance;

  // transfer of the fluid traction to the structure
  TractionTransfer traction_transfer;
  bool             interface_force_continuity_penalty;

  // monolithic solver and FSI preconditioner parameters
  BlockPreconditionerType  block_preconditioner_type;
  SchurPreconditionerType  schur_preconditioner_type;
  AddedMassVariant         added_mass_variant;
  MonolithicGeometryUpdate monolithic_geometry_update;
  unsigned int             monolithic_max_newton_iter;
  unsigned int             monolithic_max_krylov_iter;
  unsigned int             monolithic_krylov_restart;
  double                   monolithic_linear_rel_tol;
  double                   schur_solver_rel_tol;
  unsigned int             schur_solver_max_iter;
  unsigned int             added_mass_vcycles;
  double                   added_mass_poisson_rel_tol;
  unsigned int             added_mass_update_every_time_steps;
  unsigned int             added_mass_low_rank;
  bool                     include_viscous_impedance;
  bool                     include_outlet_impedance_in_preconditioner;
  bool                     include_outlet_impedance_in_block_p00;
  bool                     include_net_volume_robin_correction;
  double                   jfnk_perturbation;
  bool                     use_interface_trace_probe_scaling;

  // partitioned fairness, tuning, and detailed work-accounting options
  PartitionedConvergenceCriterion partitioned_convergence_criterion;
  bool                            partitioned_inexact_inner_solvers;
  double                          partitioned_inner_rel_tol_factor;
  bool                            print_detailed_work_stats;
  bool                            print_extended_diagnostics;
  bool                            run_operator_diagnostics;
  std::string                     operator_diagnostics_output_file;

  // Iterations of the divergence correction for UpdateMethod::ImplicitPressureStructure and the
  // dual or the consistent splitting scheme: the coupling iterations of pressure and structure, and
  // the final update of the fluid velocity are repeated within a time step. The mesh and the
  // transport velocity do not change. The solution converges to the one of
  // UpdateMethod::GeometricExplicit with the coupled solution approach.
  IncNS::DivergenceCorrectionIterationsData divergence_correction_iterations;

  // prestressed start
  PrestressData prestress;
};

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_ACCELERATION_SCHEMES_PARAMETERS_H_ */
