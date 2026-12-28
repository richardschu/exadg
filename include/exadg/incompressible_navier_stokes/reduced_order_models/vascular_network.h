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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_VASCULAR_NETWORK_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_VASCULAR_NETWORK_H_

// C/C++
#include <memory>
#include <string>
#include <vector>

// deal.II
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_graph.h>
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_operator.h>
#include <exadg/incompressible_navier_stokes/reduced_order_models/network_output_generator.h>
#include <exadg/incompressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/incompressible_navier_stokes/user_interface/reduced_order_network.h>
#include <exadg/time_integration/runge_kutta_ode.h>

namespace ExaDG
{
namespace IncNS
{
enum class NetworkTimeIntegration
{
  // Runge-Kutta scheme given by a Butcher tableau, explicit or implicit
  RungeKutta,
  // BDF scheme with the order, the constants, and the time steps of the 3D domain,
  // up to second order
  BDF
};

struct VascularNetworkData
{
  // VTK file, see read_network_vtk()
  std::string file_name;

  // Density, viscosity, and velocity profile. The density has to be the one of the
  // 3D domain.
  NetworkFluidData fluid;

  // The flow rates Q of the outlets of the 3D domain are extrapolated from previous
  // time steps (Explicit), or the ones of the new time step (Implicit). This choice
  // is independent of the time integration of the network.
  WindkesselCouplingMode coupling_mode = WindkesselCouplingMode::Implicit;

  // Continuous quantity at an outlet of the 3D domain that is connected to a 1D element:
  // the pressure P, or the total pressure P + rho/2 (Q/A)^2 with the areas of the 1D
  // element and of the outlet.
  bool use_total_pressure_at_ports = false;

  NetworkTimeIntegration time_integration = NetworkTimeIntegration::RungeKutta;

  // Runge-Kutta scheme of the network. The BDF scheme uses only the parameters of
  // Newton's method.
  ButcherTableau tableau = ButcherTableau(RungeKuttaScheme::SDIRK2);
  RungeKuttaData runge_kutta;

  NetworkOutputData output;
};

/*
 * Network of reduced-order models that is connected to one or several outlets of
 * the 3D domain.
 *
 * In each time step, the network is advanced from t_n to t_{n+1}, which yields the
 * pressures P(Q^{n+1}) at the ports. The flow rates are linear in time between Q^n and
 * Q^{n+1} for Runge-Kutta schemes. The BDF scheme needs only Q^{n+1}. Explicit coupling uses the
 * extrapolated flow rates, implicit coupling the linearization
 *
 *   P(Q) = R_eff Q + P_hist ,  R_eff = dP/dQ ,
 *
 * which is exact for a network of 0D elements. 1D elements are nonlinear, and P(Q) is
 * linearized at the extrapolated flow rates. The state of the network changes only in
 * commit_time_step(). All MPI ranks compute the same network.
 */
class VascularNetwork : public ReducedOrderNetworkInterface
{
public:
  /*
   * Reads and checks the network. Warnings are printed by the first rank.
   */
  VascularNetwork(VascularNetworkData const & data, MPI_Comm const & mpi_comm);

  VascularNetwork(NetworkGraph const &        network,
                  VascularNetworkData const & data,
                  MPI_Comm const &            mpi_comm);

  std::vector<dealii::types::boundary_id> const &
  get_port_boundary_ids() const final
  {
    return network_operator->get_port_boundary_ids();
  }

  void
  check_outlets(std::vector<NetworkOutlet> const & outlets, unsigned int const dim) final;

  bool
  has_implicit_coupling() const final
  {
    return data.coupling_mode == WindkesselCouplingMode::Implicit;
  }

  bool
  has_time_integrator_managed_ports() const final
  {
    return true;
  }

  void
  initialize_from_initial_flow_rates(std::vector<double> const & initial_flow_rates,
                                     double const                start_time,
                                     unsigned int const          max_bdf_order) final;

  void
  prepare_time_step(double const                       current_time,
                    double const                       next_time,
                    BDFTimeIntegratorConstants const & bdf,
                    ExtrapolationConstants const &     extra,
                    bool const                         reset_trial_to_prediction = true) final;

  dealii::FullMatrix<double> const &
  get_effective_impedance_matrix() const final
  {
    return R_eff;
  }

  std::vector<double> const &
  get_history_pressure_vector() const final
  {
    return pressure_history;
  }

  std::vector<double> const &
  get_predicted_pressure_vector() const final
  {
    return pressure_predicted;
  }

  std::vector<double> const &
  get_trial_pressure_vector() const final
  {
    return pressure_trial;
  }

  void
  set_evaluation_stage(PortPressureEvaluationStage const stage) final
  {
    evaluation_stage = stage;
  }

  PortPressureEvaluationStage
  get_evaluation_stage() const final
  {
    return evaluation_stage;
  }

  void
  update_trial_flow_rates(std::vector<double> const & flow_rates_np) final;

  void
  set_override_port_pressures(std::vector<double> const & pressures_kinematic) final;

  void
  clear_override_port_pressures() final;

  void
  set_trial_port_pressures(std::vector<double> const & pressures_kinematic_np) final;

  void
  commit_time_step(std::vector<double> const &        flow_rates_np,
                   double const                       next_time,
                   BDFTimeIntegratorConstants const & bdf) final;

  void
  setup_output(bool const restarted_simulation) final;

  bool
  needs_output(double const time, types::time_step const time_step_number) const final;

  void
  write_output(double const                time,
               std::vector<double> const & flow_rates_3d,
               std::vector<double> const & mean_pressures_3d,
               std::vector<double> const & areas_3d) final;

  bool
  has_restart_state() const final
  {
    return true;
  }

  /*
   * All values are stored with full precision, such that a restart reproduces the
   * continuous simulation.
   */
  void
  write_restart_state(JsonMetadata & state) const final;

  void
  read_restart_state(JsonMetadata const & state) final;

  double
  get_fluid_density() const final
  {
    return data.fluid.density;
  }

  double
  get_max_committed_port_law_defect_pa() const final
  {
    return max_defect;
  }

  double
  get_rms_committed_port_law_defect_pa() const final;

  /*
   * Kinematic pressure at a port for the boundary condition of the 3D domain.
   */
  double
  get_boundary_condition_value(unsigned int const port) const;

  /*
   * State at the end of the last time step: kinematic pressures and flow rates at
   * the ports, pressures [Pa] at all nodes, and flow rates in all elements.
   */
  double
  get_time() const
  {
    return time;
  }

  std::vector<double> const &
  get_port_pressures() const
  {
    return committed.port_pressures;
  }

  std::vector<double> const &
  get_port_flow_rates() const
  {
    return flow_rate_history[0];
  }

  std::vector<double> const &
  get_node_pressures() const
  {
    return committed.node_pressures;
  }

  std::vector<VesselOutput>
  get_vessel_output() const
  {
    return network_operator->compute_vessel_output(committed.y);
  }

  std::vector<double> const &
  get_element_flow_rates() const
  {
    return committed.element_flow_rates;
  }

  /*
   * Inflow minus outflow minus the change of the stored volume since the start of
   * the simulation. The flow rates are integrated in time by the trapezoidal rule.
   */
  double
  get_volume_error() const
  {
    return volume_error;
  }

  NetworkGraph const &
  get_network() const
  {
    return network;
  }

private:
  using VectorType = ODESystem::VectorType;

  /*
   * State of the network for given flow rates.
   */
  struct State
  {
    VectorType          y;
    std::vector<double> node_pressures;
    std::vector<double> element_flow_rates; // at the start
    std::vector<double> element_flow_rates_end;
    std::vector<double> port_pressures; // kinematic
  };

  bool
  uses_bdf() const
  {
    return data.time_integration == NetworkTimeIntegration::BDF;
  }

  /*
   * State at the end of the time step for given flow rates at this time.
   */
  State
  solve_time_step(std::vector<double> const &        flow_rates_np,
                  double const                       next_time,
                  BDFTimeIntegratorConstants const & bdf);

  /*
   * Solves gamma0 y^{n+1} - sum_i alpha_i y^{n-i} = dt f(t_{n+1}, y^{n+1}).
   */
  void
  advance_bdf(VectorType &                       y,
              std::vector<double> const &        flow_rates_np,
              double const                       next_time,
              BDFTimeIntegratorConstants const & bdf);

  void
  compute_output(State &                     state,
                 std::vector<double> const & flow_rates,
                 std::vector<double> const & flow_rate_derivatives) const;

  /*
   * Sum of the flow rates into the network minus the ones out of it.
   */
  double
  compute_net_inflow() const;

  /*
   * Throws an exception if there are errors, the first rank prints the warnings.
   */
  void
  report(NetworkCheckResult const & result) const;

  /*
   * Warnings about explicit Runge-Kutta schemes with a limited stability.
   */
  NetworkCheckResult
  check_tableau() const;

  VascularNetworkData const data;
  MPI_Comm const            mpi_comm;
  NetworkGraph              network;

  std::shared_ptr<NetworkOperator> network_operator;
  std::shared_ptr<RungeKuttaBase>  runge_kutta;

  // state at the end of the last time step, flow_rate_history[i] = Q^{n-i},
  // solution_history[i] = y^{n-1-i} (only for the BDF scheme)
  double                           time = 0.0;
  State                            committed;
  std::vector<std::vector<double>> flow_rate_history;
  std::vector<VectorType>          solution_history;

  // areas of the outlets of the 3D domain
  std::vector<double> outlet_areas;

  bool outlets_checked = false;

  // current time step
  unsigned int                n_sub_steps = 1;
  dealii::FullMatrix<double>  R_eff;
  std::vector<double>         pressure_history;
  std::vector<double>         pressure_predicted;
  std::vector<double>         pressure_trial;
  std::vector<double>         pressure_override;
  PortPressureEvaluationStage evaluation_stage = PortPressureEvaluationStage::PredictorOrCurrent;

  double volume_error = 0.0;

  std::shared_ptr<NetworkOutputGenerator> output_generator;

  double             max_defect            = 0.0;
  double             sum_of_squared_defect = 0.0;
  unsigned long long n_time_steps          = 0;
};

/*
 * Pressure at a port of a network, boundary condition of the 3D domain.
 */
template<int dim>
class NetworkPortPressure : public dealii::Function<dim>
{
public:
  NetworkPortPressure(std::shared_ptr<VascularNetwork const> const network_in,
                      unsigned int const                           port_in)
    : dealii::Function<dim>(1, 0.0), network(network_in), port(port_in)
  {
  }

  double
  value(dealii::Point<dim> const & p, unsigned int const component = 0) const final
  {
    (void)p;
    (void)component;
    return network->get_boundary_condition_value(port);
  }

private:
  std::shared_ptr<VascularNetwork const> const network;
  unsigned int const                           port;
};

/*
 * Prescribes the pressures of the network at all outlets that belong to its ports.
 * The boundary condition of the velocity has to be set as for other outlets.
 */
template<int dim>
void
set_vascular_network(BoundaryDescriptor<dim> &                boundary_descriptor,
                     std::shared_ptr<VascularNetwork> const & network)
{
  for(auto const & windkessel : boundary_descriptor.pressure->collect_windkessel_boundaries())
    AssertThrow(not windkessel->is_time_integrator_managed(),
                dealii::ExcMessage("Add implicit Windkessel models to the network instead of "
                                   "using them together with a network."));

  std::vector<dealii::types::boundary_id> const & ids = network->get_port_boundary_ids();
  for(unsigned int port = 0; port < ids.size(); ++port)
  {
    bool const is_new =
      boundary_descriptor.pressure->dirichlet_bc
        .insert({ids[port], std::make_shared<NetworkPortPressure<dim>>(network, port)})
        .second;
    AssertThrow(is_new,
                dealii::ExcMessage("The pressure at boundary ID " + std::to_string(ids[port]) +
                                   " is prescribed by a network and by another function."));
  }

  boundary_descriptor.set_reduced_order_network(network);
}

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_REDUCED_ORDER_MODELS_VASCULAR_NETWORK_H_ */
