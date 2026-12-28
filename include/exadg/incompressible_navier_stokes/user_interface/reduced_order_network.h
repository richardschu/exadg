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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_REDUCED_ORDER_NETWORK_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_REDUCED_ORDER_NETWORK_H_

// C/C++
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/types.h>
#include <deal.II/lac/full_matrix.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_graph.h>
#include <exadg/time_integration/bdf_constants.h>
#include <exadg/time_integration/extrapolation_constants.h>
#include <exadg/time_integration/json_metadata.h>
#include <exadg/utilities/numbers.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Coupling strategy between 3D incompressible Navier-Stokes boundary ports and
 * reduced-order (0D lump-parameter Windkessel, 0D closed-loop circulation, or
 * 1D wave-propagation) boundary networks.
 */
enum class WindkesselCouplingMode
{
  Explicit,
  Implicit
};

/*
 * Temporal discretization of the reduced-order 0D ODE system.
 */
enum class WindkesselTimeIntegration
{
  Trapezoidal,
  BDF
};

/*
 * Stage governing what kinematic pressure value `g_p` a port Dirichlet function
 * returns when queried by ExaDG spatial operators:
 *  - PredictorOrCurrent: returns the full kinematic port pressure
 *    (extrapolated/predicted before a solve, or latest trial/committed
 *    `g_p = R_eff * Q + g_hist` once available).
 *  - ImplicitRhs: returns only the affine history offset `g_hist` while the
 *    homogeneous flux term `+B_u * R_eff * B_u^T * U` is evaluated implicitly
 *    on the left-hand side of the velocity/coupled operator.
 */
enum class PortPressureEvaluationStage
{
  PredictorOrCurrent,
  ImplicitRhs
};

/*
 * Abstract port-impedance interface for reduced-order (0D or 1D) vascular/lung
 * networks coupled to 3D pressure-Dirichlet boundary ports Gamma_1, ..., Gamma_M.
 *
 * Over a time step [t_n, t_{n+1}], eliminating internal 0D/1D degrees of
 * freedom (or linearizing a nonlinear 0D/1D network at the current iterate)
 * yields the affine kinematic port relation
 *
 *   g_p^{n+1}(Q^{n+1}) = R_eff * Q^{n+1} + g_hist^{n+1},
 *
 * where Q_k = \int_{\Gamma_k} u \cdot n d\Gamma is the outward volumetric flow
 * rate at port k, g_{p,k} = P_k / \rho_f is the kinematic pressure, and
 * R_eff \in R^{M x M} is diagonal for independent Windkessels and dense for
 * coupled 0D closed-loop or 1D branching networks.
 */
class ReducedOrderNetworkInterface
{
public:
  virtual ~ReducedOrderNetworkInterface() = default;

  virtual std::vector<dealii::types::boundary_id> const &
  get_port_boundary_ids() const = 0;

  virtual unsigned int
  n_ports() const
  {
    return static_cast<unsigned int>(get_port_boundary_ids().size());
  }

  /*
   * Called with the outlets of the 3D domain that belong to the ports. Allows to
   * compare their area and position with the data of the network. The area is zero
   * if the 3D domain has no boundary with this ID.
   */
  virtual void
  check_outlets(std::vector<NetworkOutlet> const & outlets, unsigned int const dim)
  {
    (void)outlets;
    (void)dim;
  }

  /*
   * State for a restart, written and read by the postprocessor. Windkessel
   * boundaries are written by the postprocessor itself.
   */
  virtual bool
  has_restart_state() const
  {
    return false;
  }

  virtual void
  write_restart_state(JsonMetadata & state) const
  {
    (void)state;
  }

  virtual void
  read_restart_state(JsonMetadata const & state)
  {
    (void)state;
  }

  /*
   * Output, called by the postprocessor. The values of the 3D domain at the ports are
   * the flow rates, the mean kinematic pressures, and the areas.
   */
  virtual void
  setup_output(bool const restarted_simulation)
  {
    (void)restarted_simulation;
  }

  virtual bool
  needs_output(double const time, types::time_step const time_step_number) const
  {
    (void)time;
    (void)time_step_number;
    return false;
  }

  virtual void
  write_output(double const                time,
               std::vector<double> const & flow_rates_3d,
               std::vector<double> const & mean_pressures_3d,
               std::vector<double> const & areas_3d)
  {
    (void)time;
    (void)flow_rates_3d;
    (void)mean_pressures_3d;
    (void)areas_3d;
  }

  /*
   * True if at least one port couples Q^{n+1} implicitly into the 3D PDE
   * operators (requiring R_eff != 0 in the 3D momentum/coupled or PPE solve).
   */
  virtual bool
  has_implicit_coupling() const = 0;

  /*
   * True if at least one port is advanced by TimeIntBDF at step commit rather
   * than by the legacy postprocessor predictor-corrector hook.
   */
  virtual bool
  has_time_integrator_managed_ports() const = 0;

  /*
   * Initializes history states at t = t_0 from initial port flow rates Q(u_0)
   * (skipped on restarted simulations where history is deserialized).
   */
  virtual void
  initialize_from_initial_flow_rates(std::vector<double> const & initial_flow_rates,
                                     double const                start_time,
                                     unsigned int const          max_bdf_order) = 0;

  /*
   * Computes R_eff, g_hist^{n+1}, and explicit/predicted port pressures for the
   * step [current_time, next_time] without mutating committed history (safe to
   * call across FSI coupling subiterations and JFNK probes).
   */
  virtual void
  prepare_time_step(double const                       current_time,
                    double const                       next_time,
                    BDFTimeIntegratorConstants const & bdf,
                    ExtrapolationConstants const &     extra,
                    bool const                         reset_trial_to_prediction = true) = 0;

  virtual dealii::FullMatrix<double> const &
  get_effective_impedance_matrix() const = 0;

  virtual std::vector<double> const &
  get_history_pressure_vector() const = 0;

  virtual std::vector<double> const &
  get_predicted_pressure_vector() const = 0;

  virtual std::vector<double> const &
  get_trial_pressure_vector() const = 0;

  virtual void
  set_evaluation_stage(PortPressureEvaluationStage const stage) = 0;

  virtual PortPressureEvaluationStage
  get_evaluation_stage() const = 0;

  /*
   * Updates volatile trial port pressures g_p_trial = R_eff * Q_trial + g_hist
   * from a candidate velocity field's port flow rates without mutating history.
   */
  virtual void
  update_trial_flow_rates(std::vector<double> const & flow_rates_np) = 0;

  /*
   * Temporarily overrides or restores the kinematic pressures returned by the
   * port BoundaryTypeP::Dirichlet functions (used when separating homogeneous
   * and inhomogeneous port contributions in projection-type PPE solves).
   */
  virtual void
  set_override_port_pressures(std::vector<double> const & pressures_kinematic) = 0;

  virtual void
  clear_override_port_pressures() = 0;

  /*
   * Sets the volatile trial port pressures directly, e.g. from the converged
   * Woodbury PPE solve in BDFPressureCorrection / BDFDualSplitting / Mode 1,
   * or to restore a saved state after a probe solve.
   */
  virtual void
  set_trial_port_pressures(std::vector<double> const & pressures_kinematic_np) = 0;

  /*
   * Commits the completed time step at t_{n+1}, advancing internal 0D/1D states.
   */
  virtual void
  commit_time_step(std::vector<double> const &        flow_rates_np,
                   double const                       next_time,
                   BDFTimeIntegratorConstants const & bdf) = 0;

  virtual double
  get_fluid_density() const
  {
    return 1.0;
  }

  virtual double
  get_max_committed_port_law_defect_pa() const
  {
    return 0.0;
  }

  virtual double
  get_rms_committed_port_law_defect_pa() const
  {
    return 0.0;
  }
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_REDUCED_ORDER_NETWORK_H_ */
