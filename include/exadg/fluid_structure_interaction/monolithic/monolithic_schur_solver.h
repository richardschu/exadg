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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_MONOLITHIC_SCHUR_SOLVER_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_MONOLITHIC_SCHUR_SOLVER_H_

// C/C++
#include <functional>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/fluid_structure_interaction/acceleration_schemes/parameters.h>
#include <exadg/fluid_structure_interaction/monolithic/fsi_schur_preconditioner.h>
#include <exadg/fluid_structure_interaction/single_field_solvers/fluid.h>
#include <exadg/fluid_structure_interaction/single_field_solvers/structure.h>
#include <exadg/functions_and_boundary_conditions/interface_coupling.h>
#include <exadg/utilities/timer_tree.h>

namespace ExaDG
{
namespace FSI
{
/*
 * General solver-agnostic monolithic Schur-complement Newton-Krylov (FGMRES)
 * FSI solver acting on the structure generalized-alpha mid-step displacement
 * d_{n+1-alpha_f}:
 *
 *   R_mono(d_mid) = R_s(d_mid) - f_{Gamma,mid}(U_f(d_mid), g(d_mid)) = 0 .
 *
 * Works across all four fluid time-integration schemes (BDFCoupledSolution,
 * BDFDualSplitting, BDFPressureCorrection, BDFConsistentSplitting), all
 * convective treatments (Explicit, LinearlyImplicit, Implicit), Newtonian and
 * Generalized Newtonian rheology, and all FSI UpdateMethods (Implicit with
 * FixedPoint or InsideResidual ALE geometry updates, GeometricExplicit,
 * ImplicitVelocityStructure, ImplicitPressureStructure).
 *
 * The linearized system applies the exact analytical matrix-free structure
 * tangent A_ss(d_mid) without nested structure Newton iterations, combined
 * with clean directional fluid traction probes from a polished Newton base
 * state, right-preconditioned by FSISchurPreconditioner.
 */
template<int dim, typename Number>
class MonolithicSchurSolver
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  MonolithicSchurSolver(Parameters const & parameters_in,
                        MPI_Comm const &   comm_in,
                        bool const         is_test_in);

  void
  setup(std::shared_ptr<SolverFluid<dim, Number>>          fluid_in,
        std::shared_ptr<SolverStructure<dim, Number>>      structure_in,
        std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid_in,
        std::shared_ptr<InterfaceCoupling<1, dim, Number>> fluid_to_structure_in);

  void
  solve(std::function<void(VectorType const &)> const & move_mesh_fn,
        VectorType &                                    traction_fluid_n,
        VectorType &                                    traction_fluid_np);

  void
  print_iterations(dealii::ConditionalOStream const & pcout_in) const;

  struct WorkStats
  {
    unsigned int       n_time_steps             = 0;
    unsigned long long n_newton_iterations      = 0;
    unsigned long long n_krylov_iterations      = 0;
    unsigned long long n_line_search_backtracks = 0;
    unsigned long long n_geom_probe_upgrades    = 0;
    unsigned long long n_fluid_residual_solves  = 0;
    unsigned long long n_jfnk_fluid_probes      = 0;
    unsigned long long n_jfnk_zero_trace_skips  = 0;
    typename FSISchurPreconditionerBase<Number>::DetailedStats schur_stats;
  };

  WorkStats
  get_work_stats() const
  {
    WorkStats s;
    s.n_time_steps             = n_time_steps;
    s.n_newton_iterations      = n_newton_iterations;
    s.n_krylov_iterations      = n_krylov_iterations;
    s.n_line_search_backtracks = n_line_search_backtracks;
    s.n_geom_probe_upgrades    = n_geom_probe_upgrades;
    s.n_fluid_residual_solves  = n_fluid_residual_solves;
    s.n_jfnk_fluid_probes      = n_jfnk_fluid_probes;
    s.n_jfnk_zero_trace_skips  = n_jfnk_zero_trace_skips;
    if(schur_preconditioner.get() != nullptr)
      s.schur_stats = schur_preconditioner->get_detailed_stats();
    return s;
  }

  std::shared_ptr<TimerTree>
  get_timings() const
  {
    return timer_tree;
  }

  VectorType const &
  get_last_initial_wall_residual() const
  {
    return last_initial_wall_residual;
  }

private:
  void
  determine_fluid_update_flags(bool const is_first_solve,
                               bool &     update_velocity,
                               bool &     update_pressure) const;

  void
  extract_unblended_fluid_traction(VectorType & traction_np,
                                   bool const   update_velocity,
                                   bool const   update_pressure);

  Parameters const           parameters;
  MPI_Comm const             mpi_comm;
  dealii::ConditionalOStream pcout;
  bool const                 is_test;

  std::shared_ptr<SolverFluid<dim, Number>>          fluid;
  std::shared_ptr<SolverStructure<dim, Number>>      structure;
  std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid;
  std::shared_ptr<InterfaceCoupling<1, dim, Number>> fluid_to_structure;

  std::shared_ptr<FSISchurPreconditioner<dim, Number>> schur_preconditioner;
  std::shared_ptr<TimerTree>                           timer_tree;

  std::vector<dealii::Tensor<1, dim, double>> force_fluid_velocity;
  std::vector<dealii::Tensor<1, dim, double>> force_fluid_pressure;

  unsigned int       n_time_steps             = 0;
  unsigned long long n_newton_iterations      = 0;
  unsigned long long n_krylov_iterations      = 0;
  unsigned long long n_line_search_backtracks = 0;
  unsigned long long n_geom_probe_upgrades    = 0;
  unsigned long long n_fluid_residual_solves  = 0;
  unsigned long long n_jfnk_fluid_probes      = 0;
  unsigned long long n_jfnk_zero_trace_skips  = 0;
  VectorType         last_initial_wall_residual;
};

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_MONOLITHIC_SCHUR_SOLVER_H_ */
