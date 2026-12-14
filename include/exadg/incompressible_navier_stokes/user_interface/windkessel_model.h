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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_WINDKESSEL_MODEL_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_WINDKESSEL_MODEL_H_

// C/C++
#include <iostream>
#include <memory>
#include <vector>

// Boost
#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/serialization/access.hpp>
#include <boost/serialization/vector.hpp>

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/point.h>
#include <deal.II/base/types.h>
#include <deal.II/base/utilities.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/user_interface/reduced_order_network.h>

namespace ExaDG
{
namespace IncNS
{
struct WindkesselParameters
{
  double density = 1060.0;  // [kg / m^3], fluid density
  double ratio   = 1.0;     // [-], Qref/Qi
  double Rd      = 1.0e9;   // [Pa s / m^3]
  double Rp      = 0.2e8;   // [Pa s / m^3]
  double C       = 0.15e-9; // [m^3 / Pa]
  double L       = 0.0;     // [Pa s^2 / m^3], WK4 inertance
  double pd      = 7e3;     // [Pa], distal pressure
  double pe      = 0.0;     // [Pa], external pressure
  double p0      = 0.0;     // [Pa], initial compliance pressure
  double Rd_ref  = 1.0e9;   // [Pa s / m^3]
  double C_ref   = 1.0e9;   // [m^3 / Pa]
  double t_ramp  = 0.3;     // [s], cosine ramp duration for pd

  dealii::types::boundary_id id     = 1; // Qi
  dealii::types::boundary_id id_ref = 2; // Qref

  WindkesselCouplingMode    coupling_mode    = WindkesselCouplingMode::Explicit;
  WindkesselTimeIntegration time_integration = WindkesselTimeIntegration::Trapezoidal;

  void
  print(MPI_Comm const & mpi_comm = MPI_COMM_WORLD) const
  {
    if(dealii::Utilities::MPI::this_mpi_process(mpi_comm) == 0)
    {
      std::cout << "\n"
                << "  INITIALIZING Windkessel boundary -> id = " << id << "\n"
                << "    ratio         = " << ratio << "\n"
                << "    Rd            = " << Rd << "\n"
                << "    Rp            = " << Rp << "\n"
                << "    C             = " << C << "\n"
                << "    pd            = " << pd << "\n"
                << "    p0            = " << p0 << "\n"
                << "    Rd_ref        = " << Rd_ref << "\n"
                << "    C_ref         = " << C_ref << "\n"
                << "    t_ramp        = " << t_ramp << "\n";
      if(L != 0.0)
        std::cout << "    L             = " << L << "\n";
      if(pe != 0.0)
        std::cout << "    pe            = " << pe << "\n";
      if(coupling_mode != WindkesselCouplingMode::Explicit)
        std::cout << "    coupling      = Implicit\n";
      if(time_integration != WindkesselTimeIntegration::Trapezoidal)
        std::cout << "    time_int      = BDF\n";
    }
  }
};

/*
 * Single-port 3- or 4-element Windkessel model supporting:
 *  1. Legacy postprocessor-driven Explicit Trapezoidal mode (reproducing
 *     exadg-bio's WindkesselBoundary bit-for-bit, including its 12-field Boost
 *     binary restart archive).
 *  2. Time-integrator-driven Explicit BDF-J mode (order-J flow-rate
 *     extrapolation Q_pred^{n+1} = sum_i beta_i Q^{n-i} + BDF-J state commit).
 *  3. Operator-coupled Implicit Trapezoidal and Implicit BDF-J modes
 *     (g_p^{n+1} = R_eff * Q^{n+1} + g_hist^{n+1}).
 */
class WindkesselBoundary
{
public:
  explicit WindkesselBoundary(WindkesselParameters const & param_in);

  void
  update_windkessel_parameters(double const & inlet_reference_radius,
                               double const & inlet_radius);

  dealii::types::boundary_id
  get_boundary_id() const;

  dealii::types::boundary_id
  get_reference_id() const;

  WindkesselParameters
  get_parameters() const;

  bool
  is_implicit() const
  {
    return param.coupling_mode == WindkesselCouplingMode::Implicit;
  }

  bool
  is_time_integrator_managed() const
  {
    return is_implicit() or (param.time_integration == WindkesselTimeIntegration::BDF);
  }

  /*
   * Legacy explicit Trapezoidal postprocessor hooks (also used to record
   * Q_n and Q_ref_n for output logging in time-integrator-managed modes).
   */
  void
  set_flow_rates(double const Q_n_in, double const Q_ref_n_in);

  void
  set_reported_flow_rates(double const Q_n_in, double const Q_ref_n_in, double const time_in);

  void
  update_current_time(double const t_n_in);

  void
  integrate_windkessel();

  /*
   * Time-integrator-managed hooks (Explicit BDF, Implicit Trapezoidal, Implicit BDF).
   */
  void
  initialize_multistep_history(double const       Q_initial,
                               double const       start_time,
                               unsigned int const max_bdf_order);

  void
  prepare_time_step(double const                       current_time,
                    double const                       next_time,
                    BDFTimeIntegratorConstants const & bdf,
                    ExtrapolationConstants const &     extra,
                    bool const                         reset_trial_to_prediction = true);

  void
  update_trial_flow_rate(double const Q_trial_np1);

  void
  set_trial_kinematic_pressure(double const gp_kinematic_np1, double const Q_trial_np1);

  void
  restore_trial_kinematic_pressure(double const gp_kinematic_np1)
  {
    if(is_implicit())
      gp_trial_kinematic = gp_kinematic_np1;
  }

  void
  commit_time_step(double const                       Q_final_np1,
                   double const                       next_time,
                   BDFTimeIntegratorConstants const & bdf);

  void
  set_evaluation_stage(PortPressureEvaluationStage const stage)
  {
    evaluation_stage = stage;
  }

  PortPressureEvaluationStage
  get_evaluation_stage() const
  {
    return evaluation_stage;
  }

  void
  set_override_kinematic_pressure(double const gp_override)
  {
    has_override_pressure       = true;
    override_kinematic_pressure = gp_override;
  }

  void
  clear_override_kinematic_pressure()
  {
    has_override_pressure = false;
  }

  /*
   * Kinematic pressure [m^2/s^2] reported in time-series files and summaries
   * at the committed time t_n.
   */
  double
  get_pressure() const;

  /*
   * Predicted kinematic pressure [m^2/s^2] for t_{n+1}.
   */
  double
  get_pressure_predicted() const;

  /*
   * Value returned to dealii::Function<dim> (WindkesselOutlet<dim>) during PDE
   * boundary integral evaluation according to coupling_mode, evaluation_stage,
   * and any active override.
   */
  double
  get_boundary_condition_value() const;

  double
  get_effective_kinematic_resistance() const
  {
    return R_eff_kinematic;
  }

  double
  get_history_kinematic_pressure() const
  {
    return g_hist_kinematic;
  }

  double
  get_trial_kinematic_pressure() const
  {
    return gp_trial_kinematic;
  }

  double
  get_flow_rate() const
  {
    return Q_n;
  }

  double
  get_reference_flow_rate() const
  {
    return Q_ref_n;
  }

  double
  get_time() const;

  double
  get_last_committed_port_law_defect_pa() const
  {
    return last_committed_port_law_defect_pa;
  }

  double
  get_max_committed_port_law_defect_pa() const
  {
    return max_committed_port_law_defect_pa;
  }

  double
  get_rms_committed_port_law_defect_pa() const;

  void
  serialize_multistep_extension(boost::archive::binary_oarchive & oa) const;

  void
  deserialize_multistep_extension(boost::archive::binary_iarchive & ia);

private:
  friend class boost::serialization::access;

  /*
   * Exact 12-field legacy binary serialization matching exadg-bio's
   * PostProcessorCardiovascular restart archives byte-for-byte.
   */
  template<class Archive>
  void
  serialize(Archive & ar, unsigned int const /* version */)
  {
    ar & pc_np1;
    ar & pp_np1;
    ar & pp_n;
    ar & Q_np1;
    ar & Q_n;
    ar & Q_ref_n;
    ar & Q_nm1;
    ar & t_n;
    ar & dt_n;
    ar & t_nm1;
    ar & dt_nm1;
    ar & n_flow_rate_updates;
  }

  double
  get_distal_pressure(double const time) const;

  double
  get_distal_conductance() const;

  double
  integrate_trapezoidal(double const pp_start,
                        double const Q_start,
                        double const Q_end,
                        double const t_start,
                        double const t_end) const;

  void
  ensure_history_initialized(unsigned int const required_size);

  WindkesselParameters param;

  // Legacy 12 state variables (kept in exact sync across all modes)
  double       pc_np1;
  double       pp_np1;
  double       pp_n;
  double       Q_np1;
  double       Q_n;
  double       Q_ref_n;
  double       Q_nm1;
  double       t_n;
  double       dt_n;
  double       t_nm1;
  double       dt_nm1;
  unsigned int n_flow_rate_updates;

  // Extended multistep state for BDF-J and Implicit modes
  // pc_tilde_history[i] = (p_c - p_e) at t_{n-i}, Q_history[i] = Q at t_{n-i}
  bool                multistep_initialized = false;
  std::vector<double> pc_tilde_history;
  std::vector<double> Q_history;
  double              committed_kinematic_pressure = 0.0;

  // Step coefficients for [t_n, t_{n+1}]
  double step_current_time   = 0.0;
  double step_next_time      = 0.0;
  double step_dt             = 0.0;
  double R_eff_kinematic     = 0.0;
  double g_hist_kinematic    = 0.0;
  double pc_coeff_Q          = 0.0;
  double pc_tilde_hist_const = 0.0;
  double gp_pred_kinematic   = 0.0;
  double gp_trial_kinematic  = 0.0;
  double Q_trial_current     = 0.0;

  PortPressureEvaluationStage evaluation_stage            = PortPressureEvaluationStage::PredictorOrCurrent;
  bool                        has_override_pressure       = false;
  double                      override_kinematic_pressure = 0.0;

  double             last_committed_port_law_defect_pa   = 0.0;
  double             max_committed_port_law_defect_pa    = 0.0;
  double             sum_sq_committed_port_law_defect_pa = 0.0;
  unsigned long long n_committed_implicit_steps          = 0;
};

/*
 * Spatial dealii::Function<dim> wrapper registered in BoundaryDescriptorP::dirichlet_bc.
 */
template<int dim>
class WindkesselOutlet : public dealii::Function<dim>
{
public:
  explicit WindkesselOutlet(std::shared_ptr<WindkesselBoundary> windkessel_boundary_in,
                            double const                        initial_time = 0.0);

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const override;

  std::shared_ptr<WindkesselBoundary> const &
  get_windkessel_boundary() const
  {
    return windkessel_boundary;
  }

private:
  std::shared_ptr<WindkesselBoundary> windkessel_boundary;
};

/*
 * Multi-port diagonal Windkessel implementation of ReducedOrderNetworkInterface.
 * Future coupled 0D closed-loop or 1D vascular networks implement the same
 * ReducedOrderNetworkInterface with dense R_eff.
 */
class WindkesselNetwork : public ReducedOrderNetworkInterface
{
public:
  explicit WindkesselNetwork(
    std::vector<std::shared_ptr<WindkesselBoundary>> const & outlets_in);

  std::vector<dealii::types::boundary_id> const &
  get_port_boundary_ids() const override
  {
    return port_ids;
  }

  std::vector<std::shared_ptr<WindkesselBoundary>> const &
  get_outlets() const
  {
    return outlets;
  }

  bool
  has_implicit_coupling() const override
  {
    return any_implicit;
  }

  bool
  has_time_integrator_managed_ports() const override
  {
    return any_time_integrator_managed;
  }

  void
  initialize_from_initial_flow_rates(std::vector<double> const & initial_flow_rates,
                                     double const                start_time,
                                     unsigned int const          max_bdf_order) override;

  void
  prepare_time_step(double const                       current_time,
                    double const                       next_time,
                    BDFTimeIntegratorConstants const & bdf,
                    ExtrapolationConstants const &     extra,
                    bool const                         reset_trial_to_prediction = true) override;

  dealii::FullMatrix<double> const &
  get_effective_impedance_matrix() const override
  {
    return R_eff_matrix;
  }

  std::vector<double> const &
  get_history_pressure_vector() const override
  {
    return g_hist_vec;
  }

  std::vector<double> const &
  get_predicted_pressure_vector() const override
  {
    return g_pred_vec;
  }

  std::vector<double> const &
  get_trial_pressure_vector() const override
  {
    return g_trial_vec;
  }

  void
  set_evaluation_stage(PortPressureEvaluationStage const stage) override;

  PortPressureEvaluationStage
  get_evaluation_stage() const override
  {
    return current_stage;
  }

  void
  update_trial_flow_rates(std::vector<double> const & flow_rates_np) override;

  void
  set_override_port_pressures(std::vector<double> const & pressures_kinematic) override;

  void
  clear_override_port_pressures() override;

  void
  set_trial_port_pressures(std::vector<double> const & pressures_kinematic_np,
                           std::vector<double> const & flow_rates_np) override;

  void
  restore_trial_port_pressures(std::vector<double> const & pressures_kinematic_np) override;

  void
  commit_time_step(std::vector<double> const &        flow_rates_np,
                   double const                       next_time,
                   BDFTimeIntegratorConstants const & bdf) override;

  double
  get_fluid_density() const override;

  double
  get_max_committed_port_law_defect_pa() const override;

  double
  get_rms_committed_port_law_defect_pa() const override;

private:
  std::vector<std::shared_ptr<WindkesselBoundary>> outlets;
  std::vector<dealii::types::boundary_id>          port_ids;
  bool                                             any_implicit                = false;
  bool                                             any_time_integrator_managed = false;
  PortPressureEvaluationStage                      current_stage =
    PortPressureEvaluationStage::PredictorOrCurrent;

  dealii::FullMatrix<double> R_eff_matrix;
  std::vector<double>        g_hist_vec;
  std::vector<double>        g_pred_vec;
  std::vector<double>        g_trial_vec;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_USER_INTERFACE_WINDKESSEL_MODEL_H_ */
