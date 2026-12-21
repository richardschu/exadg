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

#ifndef EXADG_STRUCTURE_TIME_INTEGRATION_TIME_INT_GEN_ALPHA_H_
#define EXADG_STRUCTURE_TIME_INTEGRATION_TIME_INT_GEN_ALPHA_H_

// deal.II
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/structure/postprocessor/postprocessor.h>
#include <exadg/time_integration/time_int_gen_alpha_base.h>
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

class Parameters;
} // namespace Interface

template<int dim, typename Number>
class TimeIntGenAlpha : public TimeIntGenAlphaBase<Number>
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

public:
  TimeIntGenAlpha(std::shared_ptr<Interface::Operator<Number>> operator_in,
                  std::shared_ptr<PostProcessor<dim, Number>>  postprocessor_in,
                  Parameters const &                           param_in,
                  MPI_Comm const &                             mpi_comm_in,
                  bool const                                   is_test_in);

  void
  setup(bool const do_restart) final;

  /*
   * This function needs to be called before the first time step is performed. In case of a restart,
   * the vector acceleration_n is read from restart files and nothing has to be done here.
   */
  void
  compute_initial_acceleration(bool const do_restart);

  void
  print_iterations() const;

  void
  extrapolate_displacement_to_np(VectorType & displacement, unsigned int const order = 2);

  VectorType const &
  get_displacement_np();

  VectorType const &
  get_displacement_n();

  void
  extrapolate_velocity_to_np(VectorType & velocity);

  VectorType const &
  get_velocity_n();

  VectorType const &
  get_velocity_np();

  void
  set_displacement(VectorType const & displacement);

  /**
   * Set the velocity given to the fluid as Dirichlet data in the current
   * iteration of a partitioned fluid--structure interaction scheme. It enters
   * the right-hand side via the Robin coupling condition at the interface.
   */
  void
  set_velocity_fsi_interface(VectorType const & velocity);

  /**
   * This function is for coupled multi-physics problems applying partitioned solution algorithms.
   * Set `first_coupling_iteration = true` in the first iteration of the partitioned scheme within
   * each time step.
   */
  void
  advance_one_timestep_partitioned_solve(bool const first_coupling_iteration);

  void
  register_additional_restart_vector(VectorType * vector);

  void
  register_additional_amr_vector(VectorType * vector);

  void
  prepare_coarsening_and_refinement() override;

  void
  interpolate_after_coarsening_and_refinement() override;

  void
  compute_step_const_vector(VectorType & const_vector) const;

  void
  compute_mid_displacement_from_np(VectorType & d_mid, VectorType const & d_np) const;

  void
  compute_displacement_np_from_mid(VectorType & d_np, VectorType const & d_mid) const;

  void
  compute_velocity_np_from_mid_displacement(VectorType & v_np, VectorType const & d_mid) const;

  double
  get_velocity_derivative_wrt_mid_displacement() const;

  double
  get_step_scaling_factor_acceleration() const;

  double
  get_step_scaling_factor_velocity() const;

  double
  get_step_mid_time() const;

  bool
  should_update_preconditioner() const;

  void
  commit_monolithic_step(VectorType const & d_mid,
                         unsigned int const newton_iter,
                         unsigned int const linear_iter);

  std::tuple<unsigned long long, unsigned long long, unsigned long long>
  get_structure_work_stats() const
  {
    return {iterations.first, std::get<0>(iterations.second), std::get<1>(iterations.second)};
  }

private:
  void
  get_vectors(std::vector<VectorType *> & vectors);

  void
  do_timestep_solve() final;

  void
  prepare_vectors_for_next_timestep() final;

  void
  do_write_restart(std::string const & filename) const final;

  void
  do_read_restart(JsonMetadata const & header) final;

  void
  postprocessing() const final;

  bool
  print_solver_info() const final;

  std::shared_ptr<Interface::Operator<Number>> pde_operator;

  std::shared_ptr<PostProcessor<dim, Number>> postprocessor;

  // number of refinement steps, where the time step size is reduced in
  // factors of 2 with each refinement
  unsigned int const refine_steps_time;

  Parameters const & param;

  MPI_Comm const mpi_comm;

  dealii::ConditionalOStream pcout;

  // DoF vectors
  VectorType displacement_n, displacement_np;
  VectorType velocity_n, velocity_np;
  VectorType acceleration_n, acceleration_np;

  // required for strongly-coupled partitioned FSI
  bool       first_coupling_iteration;
  bool       store_solution;
  VectorType displacement_last_iter;
  VectorType velocity_fsi_interface;

  std::vector<VectorType *> additional_restart_vectors;
  std::vector<VectorType *> additional_amr_vectors;

  std::pair<
    unsigned int /* number of calls */,
    std::tuple<unsigned long long, unsigned long long> /* iteration counts {Newton, linear}*/>
    iterations;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_TIME_INTEGRATION_TIME_INT_GEN_ALPHA_H_ */
