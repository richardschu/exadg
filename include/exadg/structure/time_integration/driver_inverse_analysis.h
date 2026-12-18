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

#ifndef EXADG_STRUCTURE_TIME_INTEGRATION_DRIVER_INVERSE_ANALYSIS_H_
#define EXADG_STRUCTURE_TIME_INTEGRATION_DRIVER_INVERSE_ANALYSIS_H_

// C/C++
#include <functional>

// deal.II
#include <deal.II/base/timer.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/fixed_point_solver.h>
#include <exadg/solvers_and_preconditioners/nonlinear_solvers/newton_solver_data.h>
#include <exadg/utilities/timer_tree.h>

namespace ExaDG
{
namespace Structure
{
// forward declarations
class Parameters;

template<int dim, typename Number>
class PostProcessor;

namespace Interface
{
template<typename Number>
class Operator;
}

template<int dim, typename Number>
class DriverInverseAnalysis
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

public:
  DriverInverseAnalysis(std::shared_ptr<Interface::Operator<Number>> operator_in,
                        std::shared_ptr<PostProcessor<dim, Number>>  postprocessor_in,
                        Parameters const &                           param_in,
                        MPI_Comm const &                             mpi_comm_in,
                        bool const                                   is_test_in);

  void
  setup();

  void
  solve();

  void
  print_iterations() const;

  std::shared_ptr<TimerTree>
  get_timings() const;

  /*
   * Optional external nodal force, applied as a dead load scaled with the load
   * factor in every load step, in addition to the loads given by the boundary
   * conditions, see `Operator::set_fsi_interface_force()`. `assemble_force`
   * assembles the force before each forward solve, i.e., with the constraints
   * of the current reference configuration, which depend on it for zero
   * normal displacements. Call before solve().
   */
  void
  set_external_force(std::function<void(VectorType &)> const & assemble_force);

  /*
   * The displacement from the stress-free reference configuration to the
   * configuration the inverse problem is solved for. Available after solve().
   */
  VectorType const &
  get_displacement() const;

  /*
   * Fixed-point iterations and accumulated Newton iterations of solve().
   */
  unsigned int
  get_number_of_fixed_point_iterations() const;

private:
  // Pull back the fiber directions to the current reference configuration, see
  // `Parameters::inverse_analysis_pull_back_fiber_directions`.
  void
  update_fiber_directions(VectorType const & displacement) const;

  void
  initialize_vectors();

  void
  initialize_solution();

  bool
  check_convergence(VectorType const & update,
                    VectorType const & iterate,
                    unsigned int const step_number,
                    double const       load_factor);

  void
  do_solve();

  void
  output_solver_info_header(double const load_factor);

  std::tuple<unsigned int, unsigned int>
  solve_step(VectorType & iterate, double const load_factor, bool const update_preconditioner);

  void
  postprocessing(bool const errors_only = false, bool const export_configuration = false) const;

  std::shared_ptr<Interface::Operator<Number>> pde_operator;

  std::shared_ptr<PostProcessor<dim, Number>> postprocessor;

  Parameters const & param;

  MPI_Comm const mpi_comm;

  bool const is_test;

  dealii::ConditionalOStream pcout;

  // vectors
  VectorType solution;

  // assembles the external nodal force, empty if not used
  std::function<void(VectorType &)> assemble_external_force;

  // We need to store a vector in order to extrapolate the solution to the next load step and obtain
  // an accurate initial guess for the Newton solver.
  VectorType displacement_increment;

  // For the purpose of extrapolating the displacements, we also need to store the load_increment
  // of the last load step.
  double last_load_increment;

  unsigned int step_number;

  // The inverse problem is solved by solving a sequence of forward problems. Once the full load is
  // applied, iterate until the displacement increment is sufficiently small.
  FixedPointSolver::Parameters inverse_analysis_solver_parameters;

  // tolerance for `load_factor` to be considered as fully applied
  static double constexpr eps_load_factor = 1.e-10;

  std::shared_ptr<TimerTree> timer_tree;
  std::shared_ptr<TimerTree> timer_tree_fixed_point_solver_ramp;
  std::shared_ptr<TimerTree> timer_tree_fixed_point_solver_final;

  std::pair<
    unsigned int /* calls */,
    std::tuple<unsigned long long, unsigned long long> /* iteration counts {Newton, linear}*/>
    iterations;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_TIME_INTEGRATION_DRIVER_INVERSE_ANALYSIS_H_ */
