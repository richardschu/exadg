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

#ifndef EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_INTERFACE_H_
#define EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_INTERFACE_H_

// deal.II
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/structure/postprocessor/output_generator.h>
#include <exadg/structure/time_integration/time_int_gen_alpha.h>

namespace ExaDG
{
namespace Structure
{
namespace Interface
{
template<typename Number>
class Operator
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  Operator()
  {
  }

  virtual ~Operator()
  {
  }

  virtual void
  initialize_dof_vector(VectorType & src) const = 0;

  virtual void
  prescribe_initial_displacement(VectorType & displacement, double const time) const = 0;

  virtual void
  prescribe_initial_velocity(VectorType & velocity, double const time) const = 0;

  virtual void
  compute_initial_acceleration(VectorType &       acceleration,
                               VectorType const & displacement,
                               VectorType const & velocity,
                               double const       time) const = 0;

  virtual void
  shift_reference_configuration(VectorType const & vector) = 0;

  // Pull back the fiber directions of the material to the reference
  // configuration, which `displacement` maps to the current configuration.
  virtual void
  update_material_fiber_directions(VectorType const & displacement) const = 0;

  // Nodal force vector acting on the structure as a dead load, see
  // `Operator::set_fsi_interface_force()`.
  virtual void
  set_fsi_interface_force(VectorType const & force) const = 0;

  virtual void
  export_configuration(OutputData const & output_data, VectorType const & vector) const = 0;

  virtual void
  get_reference_coordinates(VectorType & grid_coordinates) const = 0;

  virtual void
  evaluate_mass_operator(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  apply_add_damping_operator(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  evaluate_add_boundary_mass_operator(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  evaluate_add_boundary_mass_operator_fsi_robin(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  set_fsi_robin_parameters(std::set<dealii::types::boundary_id> const & boundary_IDs,
                           double const &                               robin_parameter) const = 0;

  virtual std::tuple<unsigned int, unsigned int>
  solve_nonlinear(VectorType &       sol,
                  VectorType const & rhs,
                  double const       scaling_factor_acceleration,
                  double const       scaling_factor_velocity,
                  double const       time,
                  bool const         update_preconditioner) const = 0;

  virtual void
  rhs(VectorType & dst, double const time) const = 0;

  virtual unsigned int
  solve_linear(VectorType &       sol,
               VectorType const & rhs,
               double const       scaling_factor_acceleration,
               double const       scaling_factor_velocity,
               double const       time,
               bool const         update_preconditioner) const = 0;

  virtual void
  serialize_vectors(std::vector<VectorType const *> const & vectors) const = 0;

  virtual void
  deserialize_vectors(std::vector<VectorType *> & vectors) = 0;

  virtual void
  setup_after_coarsening_and_refinement() = 0;

  virtual void
  prepare_coarsening_and_refinement(std::vector<VectorType *> & vectors) = 0;

  virtual void
  interpolate_after_coarsening_and_refinement(std::vector<VectorType *> & vectors) = 0;

  virtual bool
  is_nonlinear() const = 0;

  virtual void
  resolve_step_constraints(VectorType & sol_mid, double const time) const = 0;

  virtual bool
  is_valid_deformation(VectorType const & sol_mid) const = 0;

  virtual void
  evaluate_step_residual(VectorType &       dst,
                         VectorType const & sol_mid,
                         VectorType const & const_vector,
                         double const       scaling_factor_acceleration,
                         double const       scaling_factor_velocity,
                         double const       time) const = 0;

  virtual void
  linearize_for_step(VectorType const & sol_mid,
                     double const       scaling_factor_acceleration,
                     double const       scaling_factor_velocity,
                     double const       time,
                     bool const         update_preconditioner) const = 0;

  virtual void
  apply_step_tangent(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  apply_preconditioner(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  set_inexact_solver_mode(bool const   active,
                          double const rel_tol_override,
                          bool const   allow_tightening = false) const
  {
    (void)active;
    (void)rel_tol_override;
    (void)allow_tightening;
  }

  struct OperatorEvalStats
  {
    unsigned long long residual_evaluations                    = 0;
    unsigned long long tangent_linearizations                  = 0;
    unsigned long long preconditioner_updates                  = 0;
    unsigned long long fiber_switch_changes                    = 0;
    unsigned long long last_linearization_fiber_switch_changes = 0;
    unsigned long long last_trial_fiber_switch_changes         = 0;
  };

  virtual OperatorEvalStats
  get_operator_eval_stats() const
  {
    return OperatorEvalStats{};
  }

  virtual void
  reset_fiber_switch_tracking() const
  {
  }

  virtual void
  set_print_extended_diagnostics(bool const enable) const
  {
    (void)enable;
  }

  struct StepMechanicalDiagnostics
  {
    double kinetic_energy    = 0.0;
    double elastic_energy    = 0.0;
    double min_jacobian      = 1.0;
    double max_fiber_stretch = 1.0;
  };

  virtual StepMechanicalDiagnostics
  compute_step_mechanical_diagnostics(VectorType const & displacement,
                                      VectorType const & velocity) const
  {
    (void)displacement;
    (void)velocity;
    return StepMechanicalDiagnostics{};
  }
};

} // namespace Interface
} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_SPATIAL_DISCRETIZATION_INTERFACE_H_ */
