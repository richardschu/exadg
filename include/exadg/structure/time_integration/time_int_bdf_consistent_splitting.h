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

#ifndef EXADG_STRUCTURE_TIME_INTEGRATION_TIME_INT_BDF_CONSISTENT_SPLITTING_H_
#define EXADG_STRUCTURE_TIME_INTEGRATION_TIME_INT_BDF_CONSISTENT_SPLITTING_H_

// C/C++
#include <array>

// C/C++
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

// deal.II
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/structure/postprocessor/postprocessor.h>
#include <exadg/structure/spatial_discretization/operator.h>
#include <exadg/structure/spatial_discretization/operator_consistent_splitting.h>
#include <exadg/structure/user_interface/parameters.h>
#include <exadg/time_integration/time_int_bdf_base.h>

namespace ExaDG
{
namespace Structure
{
/*
 * BDF1/BDF2 consistent splitting time integrator for incompressible
 * finite-strain hyperelastodynamics. Each time step solves an augmented
 * momentum balance using extrapolated pressure followed by a variable-metric
 * physical-pressure Poisson equation on the updated configuration.
 */
template<int dim, typename Number>
class TimeIntBDFConsistentSplitting : public TimeIntBDFBase
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  TimeIntBDFConsistentSplitting(
    std::shared_ptr<OperatorConsistentSplitting<dim, Number>> splitting_operator_in,
    std::shared_ptr<Operator<dim, Number> const>              postprocessing_operator_in,
    std::shared_ptr<PostProcessor<dim, Number>>               postprocessor_in,
    Parameters const &                                        param_in,
    MPI_Comm const &                                          mpi_comm_in,
    bool const                                                is_test_in);

  void
  compute_consistent_initial_pressure_if_needed();

  void
  print_iterations() const;

  // Average Newton iterations, accumulated linear momentum iterations, and
  // pressure Poisson iterations per time step.
  std::array<double, 3>
  get_average_iterations() const;

  VectorType const &
  get_displacement() const;

  VectorType const &
  get_velocity() const;

  VectorType const &
  get_pressure() const;

  VectorType const &
  get_displacement_np() const;

  VectorType const &
  get_pressure_np() const;

  void
  prepare_coarsening_and_refinement() override;

  void
  interpolate_after_coarsening_and_refinement() override;

private:
  void
  get_vectors(std::vector<VectorType *> & vectors_u, std::vector<VectorType *> & vectors_p);

  void
  allocate_vectors() final;

  void
  initialize_current_solution() final;

  void
  initialize_former_multistep_dof_vectors() final;

  double
  calculate_time_step_size() final;

  double
  recalculate_time_step_size() const final;

  void
  prepare_vectors_for_next_timestep() final;

  void
  do_timestep_solve() final;

  void
  setup_derived() final;

  void
  postprocessing() const final;

  bool
  print_solver_info() const final;

  // Leray and Baumgarte factors (c1, c0) of the current step.
  std::pair<double, double>
  get_stabilization_factors() const;

  void
  read_restart_vectors() final;

  void
  write_restart_vectors() const final;

  std::shared_ptr<OperatorConsistentSplitting<dim, Number>> splitting_operator;
  std::shared_ptr<Operator<dim, Number> const>              postprocessing_operator;
  std::shared_ptr<PostProcessor<dim, Number>>               postprocessor;
  Parameters const &                                        param;
  unsigned int const                                        refine_steps_time;

  // Multistep history vectors: index 0 is t_n, index 1 is t_{n-1}.
  std::vector<VectorType> displacement;
  std::vector<VectorType> velocity;
  std::vector<VectorType> pressure;

  VectorType displacement_np;
  VectorType velocity_np;
  VectorType pressure_np;

  // Scratch vector partitioned for postprocessing_operator if present.
  mutable VectorType postprocessing_displacement;

  std::pair<unsigned int, std::tuple<unsigned long long, unsigned long long>> iterations_momentum;
  std::pair<unsigned int, unsigned long long>                                 iterations_pressure;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_TIME_INTEGRATION_TIME_INT_BDF_CONSISTENT_SPLITTING_H_ */
