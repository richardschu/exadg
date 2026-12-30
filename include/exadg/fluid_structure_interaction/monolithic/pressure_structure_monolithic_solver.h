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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_PRESSURE_STRUCTURE_MONOLITHIC_SOLVER_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_PRESSURE_STRUCTURE_MONOLITHIC_SOLVER_H_

// C/C++
#include <functional>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/fluid_structure_interaction/acceleration_schemes/parameters.h>
#include <exadg/fluid_structure_interaction/monolithic/fsi_block_preconditioner.h>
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
 * Composed 2x2 monolithic Newton-FGMRES solver for
 * UpdateMethod::ImplicitPressureStructure across all splitting fluid solvers
 * (BDFDualSplitting, BDFConsistentSplitting, BDFPressureCorrection).
 *
 * Solves the dimensionally equilibrated 2x2 block system in
 * (\hat{phi}, d_{n+1-alpha_f}) with \hat{phi} = s_phi * phi directly using
 * matrix-free single-field operator evaluations and FSIBlockPreconditioner +
 * FSISchurPreconditioner, requiring zero inner fluid PPE solves and zero inner
 * structure Newton solves per outer FGMRES step.
 */
template<int dim, typename Number>
class PressureStructureMonolithicSolver
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;

  PressureStructureMonolithicSolver(Parameters const & parameters_in,
                                    MPI_Comm const &   comm_in,
                                    bool const         is_test_in);

  void
  setup(std::shared_ptr<SolverFluid<dim, Number>>          fluid_in,
        std::shared_ptr<SolverStructure<dim, Number>>      structure_in,
        std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid_in,
        std::shared_ptr<InterfaceCoupling<1, dim, Number>> fluid_to_structure_in);

  /*
   * If the coupled problem is solved again in the same time step (`is_repetition`), the mesh and
   * the intermediate fluid velocity do not change, and the solver starts from the last solution.
   */
  void
  solve(std::function<void(VectorType const &)> const & move_mesh_fn,
        VectorType &                                    traction_fluid_n,
        VectorType &                                    traction_fluid_np,
        bool const                                      is_repetition = false);

  void
  print_iterations(dealii::ConditionalOStream const & pcout_in) const;

  struct WorkStats
  {
    unsigned int       n_time_steps             = 0;
    unsigned long long n_newton_iterations      = 0;
    unsigned long long n_krylov_iterations      = 0;
    unsigned long long n_line_search_backtracks = 0;
    unsigned long long n_block_p00_vcycles      = 0;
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
    s.n_block_p00_vcycles      = n_block_p00_vcycles;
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
  double
  compute_pressure_scaling_factor() const;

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
  unsigned long long n_block_p00_vcycles      = 0;
  VectorType         last_initial_wall_residual;

  // norm of the first residual of the time step
  double initial_residual_norm = 0.0;
};

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_PRESSURE_STRUCTURE_MONOLITHIC_SOLVER_H_ */
