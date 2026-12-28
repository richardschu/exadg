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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_REDUCED_ORDER_PORT_OPERATORS_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_REDUCED_ORDER_PORT_OPERATORS_H_

// C/C++
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/numerics/vector_tools_mean_value.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/gradient_operator.h>
#include <exadg/incompressible_navier_stokes/user_interface/reduced_order_network.h>
#include <exadg/matrix_free/integrators.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/operators/inverse_mass_operator.h>
#include <exadg/poisson/spatial_discretization/laplace_operator.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Matrix-free boundary port operators and Sherman-Morrison-Woodbury solvers
 * coupling 3D velocity/pressure fields on ports Gamma_1, ..., Gamma_M to an
 * arbitrary reduced-order (0D Windkessel, 0D closed-loop, or 1D vascular)
 * network satisfying
 *
 *   g_p^{n+1} = R_eff * Q^{n+1} + g_hist^{n+1},   Q_k = b_k^T U.
 *
 * Supports:
 *  1. Velocity-space rank-M coupling `+B_u * R_eff * B_u^T` for
 *     BDFCoupledSolution and BDFConsistentSplitting (including exact Point-
 *     Jacobi diagonal entries and a rank-M Woodbury velocity preconditioner).
 *  2. Pressure-space rank-M outlet admittance `+L_bc * M_WK * C_p^T` for
 *     BDFPressureCorrection, BDFDualSplitting, FSI Mode 1 (Pres-Wall), and
 *     AddedMassDtNOperator while keeping Poisson::LaplaceOperator 100% SPD.
 */
template<int dim, typename Number>
class ReducedOrderPortOperators
{
public:
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;
  using scalar     = dealii::VectorizedArray<Number>;
  using vector     = dealii::Tensor<1, dim, scalar>;

  ReducedOrderPortOperators() = default;

  void
  initialize(dealii::MatrixFree<dim, Number> const &             matrix_free_in,
             dealii::AffineConstraints<Number> const &           constraint_u_in,
             dealii::AffineConstraints<Number> const &           constraint_p_in,
             unsigned int const                                  dof_index_u_in,
             unsigned int const                                  dof_index_p_in,
             unsigned int const                                  quad_index_u_standard_in,
             GradientOperatorData<dim> const &                   gradient_data_in,
             InverseMassOperator<dim, dim, Number> const &       inverse_mass_u_in,
             std::shared_ptr<ReducedOrderNetworkInterface> const network_in,
             MPI_Comm const &                                    mpi_comm_in)
  {
    matrix_free           = &matrix_free_in;
    constraint_u          = &constraint_u_in;
    constraint_p          = &constraint_p_in;
    dof_index_u           = dof_index_u_in;
    dof_index_p           = dof_index_p_in;
    quad_index_u_standard = quad_index_u_standard_in;
    gradient_data         = gradient_data_in;
    inverse_mass_u        = &inverse_mass_u_in;
    network               = network_in;
    mpi_comm              = mpi_comm_in;

    port_ids.clear();
    port_index_map.clear();
    flux_vectors_u.clear();
    momentum_coupling_active   = false;
    ppe_geometry_dirty         = true;
    ppe_harmonic_dirty         = true;
    ppe_precond_woodbury_dirty = true;
    ell_vectors_p.clear();
    cp_vectors_p.clear();
    psi_exact_p.clear();
    ++geometry_generation;

    if(network == nullptr or network->n_ports() == 0)
      return;

    port_ids             = network->get_port_boundary_ids();
    unsigned int const m = static_cast<unsigned int>(port_ids.size());
    for(unsigned int k = 0; k < m; ++k)
      port_index_map[port_ids[k]] = k;

    flux_vectors_u.resize(m);
    for(unsigned int k = 0; k < m; ++k)
      matrix_free->initialize_dof_vector(flux_vectors_u[k], dof_index_u);

    R_eff_current.reinit(m, m);
    assemble_velocity_flux_vectors();

    network->check_outlets(compute_outlets(), dim);
  }

  bool
  has_ports() const
  {
    return (network != nullptr) and (network->n_ports() > 0);
  }

  bool
  has_implicit_coupling() const
  {
    return has_ports() and network->has_implicit_coupling();
  }

  unsigned int
  n_ports() const
  {
    return static_cast<unsigned int>(port_ids.size());
  }

  std::shared_ptr<ReducedOrderNetworkInterface> const &
  get_network() const
  {
    return network;
  }

  std::vector<VectorType> const &
  get_velocity_flux_vectors() const
  {
    return flux_vectors_u;
  }

  void
  update_after_grid_motion()
  {
    if(not has_ports())
      return;

    assemble_velocity_flux_vectors();
    ppe_geometry_dirty = true;
    ppe_harmonic_dirty = true;
    ++geometry_generation;
  }

  unsigned long long
  get_geometry_generation() const
  {
    return geometry_generation;
  }

  unsigned long long
  get_impedance_generation() const
  {
    return impedance_generation;
  }

  /*
   * Computes outward volumetric flow rates Q_k = b_k^T velocity across all
   * registered ports in a single batched MPI reduction.
   */
  void
  compute_flow_rates(VectorType const & velocity, std::vector<double> & flow_rates) const
  {
    unsigned int const m = n_ports();
    flow_rates.assign(m, 0.0);
    if(m == 0)
      return;

    std::vector<double> local_sums(m, 0.0);
    unsigned int const  n_local = velocity.locally_owned_size();
    for(unsigned int k = 0; k < m; ++k)
    {
      double acc = 0.0;
      for(unsigned int i = 0; i < n_local; ++i)
        acc += static_cast<double>(flux_vectors_u[k].local_element(i)) *
               static_cast<double>(velocity.local_element(i));
      local_sums[k] = acc;
    }

    dealii::Utilities::MPI::sum(local_sums, mpi_comm, flow_rates);
  }

  /*
   * Computes area-averaged interior DG kinematic pressure traces
   *   \bar{p}_{h,k} = (1 / |\Gamma_k|) \int_{\Gamma_k} p_h^- d\Gamma
   * and deformed cross-sectional port areas |\Gamma_k| across all ports.
   */
  void
  compute_port_mean_pressures_and_areas(VectorType const &    pressure,
                                        std::vector<double> & mean_kinematic_pressures,
                                        std::vector<double> & port_areas) const
  {
    unsigned int const m = n_ports();
    mean_kinematic_pressures.assign(m, 0.0);
    port_areas.assign(m, 0.0);
    if(m == 0)
      return;

    bool const p_had_ghosts = pressure.has_ghost_elements();
    if(not p_had_ghosts)
      pressure.update_ghost_values();

    std::vector<double> local_buf(2 * m, 0.0);

    FaceIntegratorMixed<dim, 1, Number> integrator_p_mixed(*matrix_free,
                                                           true,
                                                           dof_index_p,
                                                           quad_index_u_standard);

    unsigned int const first_bface = matrix_free->n_inner_face_batches();
    unsigned int const end_bface   = first_bface + matrix_free->n_boundary_face_batches();

    for(unsigned int face = first_bface; face < end_bface; ++face)
    {
      dealii::types::boundary_id const bid = matrix_free->get_boundary_id(face);
      auto const                       it  = port_index_map.find(bid);
      if(it == port_index_map.end())
        continue;

      unsigned int const k = it->second;
      integrator_p_mixed.reinit(face);
      FaceIntegrator<dim, 1, Number> & integrator_p = integrator_p_mixed.get();
      integrator_p.gather_evaluate(pressure, dealii::EvaluationFlags::values);
      unsigned int const n_lanes = matrix_free->n_active_entries_per_face_batch(face);

      double p_int = 0.0;
      double a_int = 0.0;
      for(unsigned int q = 0; q < integrator_p.n_q_points; ++q)
      {
        scalar const p_val = integrator_p.get_value(q);
        scalar const jxw   = integrator_p.JxW(q);
        for(unsigned int v = 0; v < n_lanes; ++v)
        {
          double const w = static_cast<double>(jxw[v]);
          p_int += static_cast<double>(p_val[v]) * w;
          a_int += w;
        }
      }
      local_buf[k] += p_int;
      local_buf[m + k] += a_int;
    }

    if(not p_had_ghosts)
      pressure.zero_out_ghost_values();

    std::vector<double> global_buf(2 * m, 0.0);
    dealii::Utilities::MPI::sum(local_buf, mpi_comm, global_buf);
    for(unsigned int k = 0; k < m; ++k)
    {
      port_areas[k] = global_buf[m + k];
      mean_kinematic_pressures[k] =
        (port_areas[k] > 1.e-30) ? (global_buf[k] / port_areas[k]) : 0.0;
    }
  }

  /*
   * Computes area and center of the boundaries that belong to the ports.
   */
  std::vector<NetworkOutlet>
  compute_outlets() const
  {
    unsigned int const m = n_ports();

    // area and first moments
    std::vector<double> local(4 * m, 0.0), global(4 * m, 0.0);

    FaceIntegratorMixed<dim, 1, Number> integrator_mixed(*matrix_free,
                                                         true,
                                                         dof_index_p,
                                                         quad_index_u_standard);

    unsigned int const first_face = matrix_free->n_inner_face_batches();
    unsigned int const end_face   = first_face + matrix_free->n_boundary_face_batches();
    for(unsigned int face = first_face; face < end_face; ++face)
    {
      auto const it = port_index_map.find(matrix_free->get_boundary_id(face));
      if(it == port_index_map.end())
        continue;

      integrator_mixed.reinit(face);
      FaceIntegrator<dim, 1, Number> & integrator = integrator_mixed.get();
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        auto const   point = integrator.quadrature_point(q);
        scalar const JxW   = integrator.JxW(q);
        for(unsigned int v = 0; v < matrix_free->n_active_entries_per_face_batch(face); ++v)
        {
          local[4 * it->second] += JxW[v];
          for(unsigned int d = 0; d < dim; ++d)
            local[4 * it->second + 1 + d] += point[d][v] * JxW[v];
        }
      }
    }
    dealii::Utilities::MPI::sum(local, mpi_comm, global);

    std::vector<NetworkOutlet> outlets(m);
    for(unsigned int k = 0; k < m; ++k)
    {
      outlets[k].boundary_id = port_ids[k];
      outlets[k].area        = global[4 * k];
      if(outlets[k].area > 0.0)
        for(unsigned int d = 0; d < dim; ++d)
          outlets[k].center[d] = global[4 * k + 1 + d] / outlets[k].area;
    }
    return outlets;
  }

  /*
   * Activates or deactivates `+B_u * R_eff * B_u^T` in MomentumOperator and
   * OperatorCoupled (used by BDFCoupledSolution and BDFConsistentSplitting).
   */
  void
  set_momentum_coupling_active(bool const active)
  {
    if(not has_implicit_coupling())
    {
      momentum_coupling_active = false;
      return;
    }

    if(active)
      refresh_impedance_matrix_from_network();

    momentum_coupling_active = active;
  }

  bool
  is_momentum_coupling_active() const
  {
    return momentum_coupling_active;
  }

  void
  refresh_impedance_matrix_from_network()
  {
    if(not has_implicit_coupling())
      return;

    R_eff_current = network->get_effective_impedance_matrix();
    ++impedance_generation;
  }

  dealii::FullMatrix<double> const &
  get_effective_impedance_matrix() const
  {
    return R_eff_current;
  }

  void
  apply_momentum_add(VectorType & dst, VectorType const & src) const
  {
    if(not momentum_coupling_active or port_ids.empty())
      return;

    unsigned int const  m = n_ports();
    std::vector<double> Q(m, 0.0);
    compute_flow_rates(src, Q);

    for(unsigned int j = 0; j < m; ++j)
    {
      double w_j = 0.0;
      for(unsigned int k = 0; k < m; ++k)
        w_j += R_eff_current(j, k) * Q[k];

      if(std::abs(w_j) > 0.0)
        dst.add(static_cast<Number>(w_j), flux_vectors_u[j]);
    }
  }

  void
  add_momentum_diagonal(VectorType & diagonal) const
  {
    if(not momentum_coupling_active or port_ids.empty())
      return;

    unsigned int const m       = n_ports();
    unsigned int const n_local = diagonal.locally_owned_size();

    for(unsigned int i = 0; i < n_local; ++i)
    {
      double diag_add = 0.0;
      for(unsigned int j = 0; j < m; ++j)
      {
        double const bj = static_cast<double>(flux_vectors_u[j].local_element(i));
        if(bj == 0.0)
          continue;
        for(unsigned int k = 0; k < m; ++k)
          diag_add +=
            bj * R_eff_current(j, k) * static_cast<double>(flux_vectors_u[k].local_element(i));
      }
      diagonal.local_element(i) += static_cast<Number>(diag_add);
    }
  }

  /*
   * Pressure-Poisson & Projection port operators (for BDFPressureCorrection,
   * BDFDualSplitting, FSI Mode 1 Pres-Wall, and AddedMassDtNOperator).
   *
   * Given r_proj_base = rhs_projection(phi = 0, g_p_ports = 0), ensures the
   * geometric port vectors (ell_k, c_{p,k}, D^{mass}) are up-to-date and
   * computes the affine port-pressure map
   *
   *   g_p^{n+1}(phi) = g_{p,0}^{n+1} - M_WK * (C_p^T phi),
   *
   * where
   *   W_loc   = (I_M + (dt/gamma0) * R_eff * D^{mass})^{-1},
   *   g_{p,0} = W_loc * (g_hist + R_eff * (B_u^T M_u^{-1} r_proj_base + Q_change)),
   *   M_WK    = (dt/gamma0) * W_loc * R_eff.
   *
   * Q_change is the extrapolated change of the flow rates after the pressure step, see
   * update_flow_rate_change(), minus the part of the flow rates that violates the mass
   * balance, see update_flow_rate_divergence().
   */
  void
  prepare_ppe_step(
    Poisson::LaplaceOperator<dim, Number, 1> const &              laplace_op,
    VectorType const &                                            r_proj_base,
    double const                                                  dt_over_gamma0,
    std::function<void(VectorType &, VectorType const &)> const & custom_inv_proj_u = nullptr) const
  {
    AssertThrow(has_implicit_coupling(),
                dealii::ExcMessage("prepare_ppe_step requires active implicit port coupling."));

    ensure_ppe_geometry_vectors(laplace_op);

    unsigned int const m = n_ports();
    if(custom_inv_proj_u)
    {
      // Refresh port projection traces C_p = G_hom^T P_proj^{-1} B_u and local
      // admittance D^{proj} = B_u^T P_proj^{-1} B_u with the active penalized
      // projection operator P_proj = M_u + A_{div+conti} so the PPE port law
      // matches BDFPressureCorrection::projection_step identically.
      std::vector<VectorType> inv_proj_b(m);
      for(unsigned int k = 0; k < m; ++k)
      {
        matrix_free->initialize_dof_vector(inv_proj_b[k], dof_index_u);
        custom_inv_proj_u(inv_proj_b[k], flux_vectors_u[k]);
        apply_gradient_homogeneous_transpose(cp_vectors_p[k], inv_proj_b[k]);
      }
      for(unsigned int k = 0; k < m; ++k)
      {
        std::vector<double> col(m, 0.0);
        compute_flow_rates(inv_proj_b[k], col);
        for(unsigned int j = 0; j < m; ++j)
          D_mass_ports(j, k) = col[j];
      }
      if(not ppe_harmonic_dirty and psi_exact_p.size() == m)
      {
        Cp_T_Psi_exact.reinit(m, m);
        for(unsigned int k = 0; k < m; ++k)
        {
          std::vector<double> col(m, 0.0);
          compute_cp_dot(psi_exact_p[k], col);
          for(unsigned int j = 0; j < m; ++j)
            Cp_T_Psi_exact(j, k) = col[j];
        }
      }
    }

    dealii::FullMatrix<double> R_eff  = network->get_effective_impedance_matrix();
    std::vector<double> const  g_hist = network->get_history_pressure_vector();

    VectorType u_proj_base;
    matrix_free->initialize_dof_vector(u_proj_base, dof_index_u);
    if(custom_inv_proj_u)
      custom_inv_proj_u(u_proj_base, r_proj_base);
    else
      inverse_mass_u->apply(u_proj_base, r_proj_base);

    std::vector<double> Q_base(m, 0.0);
    compute_flow_rates(u_proj_base, Q_base);

    Q_base_ppe         = Q_base;
    dt_over_gamma0_ppe = dt_over_gamma0;
    if(flow_rate_change.size() == m)
      for(unsigned int k = 0; k < m; ++k)
        Q_base[k] += dt_over_gamma0 * flow_rate_change[k];
    subtract_flow_rate_divergence(Q_base);

    compute_local_port_matrices(R_eff, dt_over_gamma0, W_loc_ppe, M_WK_ppe);

    gp0_ppe.assign(m, 0.0);
    std::vector<double> rhs_gp(m, 0.0);
    for(unsigned int j = 0; j < m; ++j)
    {
      double rq = g_hist[j];
      for(unsigned int k = 0; k < m; ++k)
        rq += R_eff(j, k) * Q_base[k];
      rhs_gp[j] = rq;
    }
    for(unsigned int j = 0; j < m; ++j)
    {
      double acc = 0.0;
      for(unsigned int k = 0; k < m; ++k)
        acc += W_loc_ppe(j, k) * rhs_gp[k];
      gp0_ppe[j] = acc;
    }

    ppe_precond_woodbury_dirty = true;
  }

  /*
   * Prepares only the homogeneous matrix M_WK = (dt/gamma0) * W_loc * R_eff
   * (used by AddedMassDtNOperator where g_hist = 0 and Q_base = 0).
   */
  void
  prepare_homogeneous_ppe_impedance(Poisson::LaplaceOperator<dim, Number, 1> const & laplace_op,
                                    double const                                     dt_over_gamma0,
                                    dealii::FullMatrix<double> &                     M_WK_out) const
  {
    AssertThrow(has_implicit_coupling(),
                dealii::ExcMessage(
                  "prepare_homogeneous_ppe_impedance requires implicit coupling."));

    ensure_ppe_geometry_vectors(laplace_op);
    dealii::FullMatrix<double> W_loc_tmp;
    compute_local_port_matrices(network->get_effective_impedance_matrix(),
                                dt_over_gamma0,
                                W_loc_tmp,
                                M_WK_out);
  }

  std::vector<double> const &
  get_ppe_base_port_pressures() const
  {
    return gp0_ppe;
  }

  dealii::FullMatrix<double> const &
  get_ppe_woodbury_matrix() const
  {
    return M_WK_ppe;
  }

  dealii::FullMatrix<double> const &
  get_ppe_local_mass_matrix() const
  {
    return D_mass_ports;
  }

  std::vector<VectorType> const &
  get_ppe_port_lift_vectors() const
  {
    return ell_vectors_p;
  }

  std::vector<VectorType> const &
  get_ppe_port_trace_vectors() const
  {
    return cp_vectors_p;
  }

  /*
   * Evaluates g_p^{n+1}(phi) = g_{p,0}^{n+1} - M_WK * (C_p^T phi) and sets it
   * as the network's trial port pressure. The network does not need the port flow
   * rates here: commit_time_step() evaluates Q^{n+1} = B_u^T u^{n+1} from the final
   * velocity.
   */
  void
  update_network_trial_from_ppe_solution(VectorType const & phi) const
  {
    unsigned int const  m = n_ports();
    std::vector<double> cp_dot_phi(m, 0.0);
    compute_cp_dot(phi, cp_dot_phi);

    std::vector<double> gp_np1 = gp0_ppe;
    for(unsigned int j = 0; j < m; ++j)
      for(unsigned int k = 0; k < m; ++k)
        gp_np1[j] -= M_WK_ppe(j, k) * cp_dot_phi[k];

    network->set_trial_port_pressures(gp_np1);

    // Flow rates of the projected velocity
    //   Q = Q_base - dt/gamma0 * (D^{mass} g_p + C_p^T phi)
    Q_ppe = Q_base_ppe;
    for(unsigned int j = 0; j < m; ++j)
    {
      double sum = cp_dot_phi[j];
      for(unsigned int k = 0; k < m; ++k)
        sum += D_mass_ports(j, k) * gp_np1[k];
      Q_ppe[j] -= dt_over_gamma0_ppe * sum;
    }
  }

  /*
   * Activates the correction described in update_flow_rate_change().
   */
  void
  set_extrapolate_flow_rate_change(bool const activate)
  {
    extrapolate_flow_rate_change = activate;
  }

  /*
   * To be called at the end of a time step with the final velocity. The steps after
   * the pressure step, e.g. the viscous step of the dual splitting scheme, change the
   * flow rates by an amount proportional to dt/gamma0. The next pressure step uses
   * the change of this time step, which is an error of second order. A linear
   * extrapolation from two time steps is unstable.
   */
  void
  update_flow_rate_change(VectorType const & velocity) const
  {
    unsigned int const m = n_ports();
    if(not extrapolate_flow_rate_change or not has_implicit_coupling() or Q_ppe.size() != m)
      return;

    std::vector<double> flow_rates_final;
    compute_flow_rates(velocity, flow_rates_final);

    flow_rate_change.resize(m);
    for(unsigned int k = 0; k < m; ++k)
      flow_rate_change[k] = (flow_rates_final[k] - Q_ppe[k]) / dt_over_gamma0_ppe;
  }

  /*
   * The final velocity of a splitting scheme is not exactly divergence-free. The
   * projection of this velocity u with zero pressure at the ports has the flow rates
   *
   *   Q_k - m_k,  m_k = int psi_k div(u) dx,
   *
   * with the port functions psi_k, i.e. without solving for the projection. These flow
   * rates fulfill the mass balance and are used for the reduced-order models.
   * divergence is the weak divergence of u, tested with the pressure shape functions.
   */
  void
  update_flow_rate_divergence(VectorType const &                               divergence,
                              Poisson::LaplaceOperator<dim, Number, 1> const & laplace_op,
                              PreconditionerBase<Number> *                     ppe_precond) const
  {
    if(not has_ports())
      return;

    ensure_ppe_harmonic_basis(laplace_op, ppe_precond);
    flow_rate_divergence.resize(n_ports());
    for(unsigned int k = 0; k < n_ports(); ++k)
      flow_rate_divergence[k] = static_cast<double>(psi_exact_p[k] * divergence);
  }

  /*
   * Q_k -= m_k with m_k of the last call of update_flow_rate_divergence(), i.e. of the
   * previous time step while a time step is solved. m_k is of second order.
   */
  void
  subtract_flow_rate_divergence(std::vector<double> & flow_rates) const
  {
    if(flow_rate_divergence.size() == flow_rates.size())
      for(unsigned int k = 0; k < flow_rates.size(); ++k)
        flow_rates[k] -= flow_rate_divergence[k];
  }

  // The same for flow rates with the boundary ID as key, boundaries that are not a port
  // do not change.
  template<typename Map>
  void
  subtract_flow_rate_divergence(Map & flow_rates) const
  {
    if(flow_rate_divergence.size() == n_ports())
      for(unsigned int k = 0; k < n_ports(); ++k)
        if(auto const it = flow_rates.find(port_ids[k]); it != flow_rates.end())
          it->second -= flow_rate_divergence[k];
  }

  // needed for a restart, empty if not used
  std::vector<double> const &
  get_flow_rate_divergence() const
  {
    return flow_rate_divergence;
  }

  void
  set_flow_rate_divergence(std::vector<double> const & flow_rate_divergence_in) const
  {
    AssertThrow(flow_rate_divergence_in.size() == n_ports(),
                dealii::ExcDimensionMismatch(flow_rate_divergence_in.size(), n_ports()));
    flow_rate_divergence = flow_rate_divergence_in;
  }

  /*
   * History part of the pressures at the ports for the flow rates of the solution, i.e.
   * g_hist - R_eff * m, see subtract_flow_rate_divergence().
   */
  std::vector<double>
  get_history_pressures() const
  {
    std::vector<double> g_hist = network->get_history_pressure_vector();
    if(flow_rate_divergence.size() == n_ports())
    {
      dealii::FullMatrix<double> const & R_eff = network->get_effective_impedance_matrix();
      for(unsigned int j = 0; j < n_ports(); ++j)
        for(unsigned int k = 0; k < n_ports(); ++k)
          g_hist[j] -= R_eff(j, k) * flow_rate_divergence[k];
    }
    return g_hist;
  }

  /*
   * Change of the flow rates divided by dt/gamma0, needed for a restart. Empty if not
   * used.
   */
  std::vector<double> const &
  get_flow_rate_change() const
  {
    return flow_rate_change;
  }

  void
  set_flow_rate_change(std::vector<double> const & flow_rate_change_in) const
  {
    if(not extrapolate_flow_rate_change)
      return;

    AssertThrow(flow_rate_change_in.size() == n_ports(),
                dealii::ExcDimensionMismatch(flow_rate_change_in.size(), n_ports()));
    flow_rate_change = flow_rate_change_in;
  }

  /*
   * Exact Sherman-Morrison-Woodbury correction turning phi_base = L_p^{-1} r
   * into phi = (L_p + L_bc * M_WK * C_p^T)^{-1} r:
   *
   *   phi = phi_base - Psi * c,  c = (I_M + M_WK * C_p^T Psi)^{-1} * M_WK * (C_p^T phi_base).
   *
   * The port functions Psi are the solutions of L_p * psi_k = ell_k on the initial mesh
   * and move with the mesh afterwards, see ensure_ppe_harmonic_basis(). On a moved
   * mesh, phi then has the residual (L_p * Psi - L_bc) * c. It is removed by solving for
   * the sum over all ports at once and by applying the correction to the result again.
   * residual_tolerance is the residual that does not need to be reduced further.
   */
  unsigned int
  apply_exact_ppe_woodbury_correction(VectorType &                                     phi,
                                      Poisson::LaplaceOperator<dim, Number, 1> const & laplace_op,
                                      PreconditionerBase<Number> *                     ppe_precond,
                                      double const residual_tolerance) const
  {
    unsigned int const m = n_ports();
    if(m == 0)
      return 0;

    unsigned int n_iter = ensure_ppe_harmonic_basis(laplace_op, ppe_precond);

    std::vector<double> coeff;
    apply_ppe_woodbury_correction_with_port_functions(phi, coeff);

    // The residual decreases in each iteration by a factor of the size of the relative
    // residual of the port functions.
    unsigned int const n_iter_max = 20;
    VectorType         residual, delta;
    for(unsigned int i = 0; psi_moved_with_mesh; ++i)
    {
      double const norm = compute_residual_of_port_functions(residual, coeff, laplace_op);
      if(norm <= residual_tolerance)
        break;

      AssertThrow(i < n_iter_max,
                  dealii::ExcMessage("The pressure at the outlets with reduced-order models did "
                                     "not converge on the moved mesh."));

      delta.reinit(phi);
      n_iter +=
        solve_ppe_without_ports(delta, residual, laplace_op, ppe_precond, 0.5 * residual_tolerance);
      apply_ppe_woodbury_correction_with_port_functions(delta, coeff);
      phi.add(static_cast<Number>(1.0), delta);
    }

    if(laplace_op.operator_is_singular())
      dealii::VectorTools::subtract_mean_value(phi);

    return n_iter;
  }

  /*
   * Shifts a solved pressure field by the harmonic function with the values delta_gp[k]
   * at the ports, i.e. by sum_k delta_gp[k] * psi_k. On a moved mesh, one solve for the
   * sum over all ports removes the residual, see apply_exact_ppe_woodbury_correction().
   * The tolerance is relative to the pressures gp at the ports.
   */
  unsigned int
  apply_harmonic_port_pressure_shift(VectorType &                                     pressure,
                                     std::vector<double> const &                      delta_gp,
                                     Poisson::LaplaceOperator<dim, Number, 1> const & laplace_op,
                                     PreconditionerBase<Number> *                     ppe_precond,
                                     double const                                     abs_tol,
                                     double const                                     rel_tol) const
  {
    unsigned int const m = n_ports();
    if(m == 0)
      return 0;

    AssertThrow(delta_gp.size() == m, dealii::ExcDimensionMismatch(delta_gp.size(), m));
    unsigned int n_iter = ensure_ppe_harmonic_basis(laplace_op, ppe_precond);

    for(unsigned int k = 0; k < m; ++k)
      if(std::abs(delta_gp[k]) > 0.0)
        pressure.add(static_cast<Number>(delta_gp[k]), psi_exact_p[k]);

    if(psi_moved_with_mesh)
    {
      std::vector<double> const gp = network->get_trial_pressure_vector();
      VectorType                residual(pressure);
      residual = 0.0;
      for(unsigned int k = 0; k < m; ++k)
        residual.add(static_cast<Number>(gp[k]), ell_vectors_p[k]);
      double const tolerance = std::max(abs_tol, rel_tol * residual.l2_norm());

      std::vector<double> coeff(delta_gp);
      for(double & c : coeff)
        c *= -1.0;
      if(compute_residual_of_port_functions(residual, coeff, laplace_op) > tolerance)
      {
        VectorType delta;
        delta.reinit(pressure);
        n_iter += solve_ppe_without_ports(delta, residual, laplace_op, ppe_precond, tolerance);
        pressure.add(static_cast<Number>(1.0), delta);
      }
    }

    if(laplace_op.operator_is_singular())
      dealii::VectorTools::subtract_mean_value(pressure);

    return n_iter;
  }

private:
  /*
   * phi -= Psi * coeff with the port functions Psi. The equations for the pressures at
   * the ports are fulfilled exactly, also if Psi is not harmonic.
   */
  void
  apply_ppe_woodbury_correction_with_port_functions(VectorType &          phi,
                                                    std::vector<double> & coeff) const
  {
    unsigned int const m = n_ports();

    dealii::FullMatrix<double> schur(m, m);
    for(unsigned int i = 0; i < m; ++i)
    {
      schur(i, i) = 1.0;
      for(unsigned int j = 0; j < m; ++j)
      {
        double m_ij = M_WK_ppe(i, j);
        if(m_ij == 0.0)
          continue;
        for(unsigned int k = 0; k < m; ++k)
          schur(i, k) += m_ij * Cp_T_Psi_exact(j, k);
      }
    }
    schur.gauss_jordan();

    std::vector<double> cp_phi(m, 0.0);
    compute_cp_dot(phi, cp_phi);

    std::vector<double> m_cp_phi(m, 0.0);
    for(unsigned int i = 0; i < m; ++i)
      for(unsigned int j = 0; j < m; ++j)
        m_cp_phi[i] += M_WK_ppe(i, j) * cp_phi[j];

    coeff.assign(m, 0.0);
    for(unsigned int i = 0; i < m; ++i)
      for(unsigned int j = 0; j < m; ++j)
        coeff[i] += schur(i, j) * m_cp_phi[j];

    for(unsigned int k = 0; k < m; ++k)
      if(std::abs(coeff[k]) > 0.0)
        phi.add(static_cast<Number>(-coeff[k]), psi_exact_p[k]);
  }

  /*
   * residual = sum_k coeff[k] * (L_p * psi_k - ell_k), returns the norm.
   */
  double
  compute_residual_of_port_functions(
    VectorType &                                     residual,
    std::vector<double> const &                      coeff,
    Poisson::LaplaceOperator<dim, Number, 1> const & laplace_op) const
  {
    VectorType sum;
    sum.reinit(psi_exact_p[0]);
    residual.reinit(psi_exact_p[0]);
    for(unsigned int k = 0; k < n_ports(); ++k)
      sum.add(static_cast<Number>(coeff[k]), psi_exact_p[k]);
    laplace_op.vmult(residual, sum);
    for(unsigned int k = 0; k < n_ports(); ++k)
      residual.add(static_cast<Number>(-coeff[k]), ell_vectors_p[k]);
    return residual.l2_norm();
  }

  // L_p * dst = src, the tolerance is absolute
  unsigned int
  solve_ppe_without_ports(VectorType &                                     dst,
                          VectorType const &                               src,
                          Poisson::LaplaceOperator<dim, Number, 1> const & laplace_op,
                          PreconditionerBase<Number> *                     ppe_precond,
                          double const                                     tolerance) const
  {
    if(ppe_precond != nullptr and ppe_precond->needs_update())
      ppe_precond->update();

    dealii::SolverControl        control(1000, tolerance);
    dealii::SolverCG<VectorType> cg(control);
    try
    {
      if(ppe_precond != nullptr)
        cg.solve(laplace_op, dst, src, *ppe_precond);
      else
        cg.solve(laplace_op, dst, src, dealii::PreconditionIdentity());
    }
    catch(dealii::SolverControl::NoConvergence const & exc)
    {
      std::ostringstream message;
      message << "The pressure Poisson equation for the outlets with reduced-order models did not "
              << "converge: residual " << exc.last_residual << " after " << exc.last_step
              << " iterations, tolerance " << tolerance << ".";
      AssertThrow(false, dealii::ExcMessage(message.str()));
    }
    return control.last_step();
  }

public:
  /*
   * Adds `+L_bc * M_WK * (C_p^T src)` into `dst` (for Mode 1 Pres-Wall FGMRES
   * unreduced PPE operator evaluation, zero extra V-cycles).
   */
  void
  apply_monolithic_ppe_operator_add(VectorType & dst, VectorType const & src) const
  {
    unsigned int const m = n_ports();
    if(m == 0)
      return;

    std::vector<double> cp_src(m, 0.0);
    compute_cp_dot(src, cp_src);

    for(unsigned int j = 0; j < m; ++j)
    {
      double w_j = 0.0;
      for(unsigned int k = 0; k < m; ++k)
        w_j += M_WK_ppe(j, k) * cp_src[k];

      if(std::abs(w_j) > 0.0)
        dst.add(static_cast<Number>(w_j), ell_vectors_p[j]);
    }
  }

  /*
   * Applies rank-M Woodbury correction around an approximate inverse pressure
   * operator `apply_inv_lp` (e.g. 1 V-cycle in Mode 1 Pres-Wall or
   * AddedMassDtNOperator).
   */
  void
  apply_approximate_ppe_woodbury_correction(
    VectorType &                                                dst_after_inv_lp,
    Poisson::LaplaceOperator<dim, Number, 1> const &            laplace_op,
    std::function<void(VectorType &, VectorType const &)> const apply_inv_lp,
    dealii::FullMatrix<double> const &                          M_WK_matrix,
    std::vector<VectorType> &                                   psi_approx_cache,
    dealii::FullMatrix<double> &                                woodbury_core_cache,
    bool &                                                      basis_dirty_flag,
    bool &                                                      core_dirty_flag) const
  {
    unsigned int const m = n_ports();
    if(m == 0)
      return;

    ensure_ppe_geometry_vectors(laplace_op);

    if(basis_dirty_flag or psi_approx_cache.size() != m)
    {
      psi_approx_cache.resize(m);
      for(unsigned int k = 0; k < m; ++k)
      {
        matrix_free->initialize_dof_vector(psi_approx_cache[k], dof_index_p);
        apply_inv_lp(psi_approx_cache[k], ell_vectors_p[k]);
      }
      basis_dirty_flag = false;
      core_dirty_flag  = true;
    }

    if(core_dirty_flag or woodbury_core_cache.m() != m)
    {
      dealii::FullMatrix<double> cp_psi(m, m);
      for(unsigned int k = 0; k < m; ++k)
      {
        std::vector<double> col(m, 0.0);
        compute_cp_dot(psi_approx_cache[k], col);
        for(unsigned int j = 0; j < m; ++j)
          cp_psi(j, k) = col[j];
      }

      dealii::FullMatrix<double> schur(m, m);
      for(unsigned int i = 0; i < m; ++i)
      {
        schur(i, i) = 1.0;
        for(unsigned int j = 0; j < m; ++j)
          for(unsigned int k = 0; k < m; ++k)
            schur(i, k) += M_WK_matrix(i, j) * cp_psi(j, k);
      }
      schur.gauss_jordan();

      woodbury_core_cache.reinit(m, m);
      schur.mmult(woodbury_core_cache, M_WK_matrix);
      core_dirty_flag = false;
    }

    std::vector<double> cp_z(m, 0.0);
    compute_cp_dot(dst_after_inv_lp, cp_z);

    std::vector<double> coeff(m, 0.0);
    for(unsigned int i = 0; i < m; ++i)
      for(unsigned int j = 0; j < m; ++j)
        coeff[i] += woodbury_core_cache(i, j) * cp_z[j];

    for(unsigned int k = 0; k < m; ++k)
      if(std::abs(coeff[k]) > 0.0)
        dst_after_inv_lp.add(static_cast<Number>(-coeff[k]), psi_approx_cache[k]);

    if(laplace_op.operator_is_singular())
      dealii::VectorTools::subtract_mean_value(dst_after_inv_lp);
  }

  unsigned int
  apply_monolithic_ppe_preconditioner_correction(
    VectorType &                                     dst_after_vcycle,
    Poisson::LaplaceOperator<dim, Number, 1> const & laplace_op,
    PreconditionerBase<Number> *                     ppe_precond) const
  {
    unsigned int const m = n_ports();
    if(m == 0)
      return 0;

    // Use the exact cached harmonic port basis Psi = L_p^{-1} L_bc so that
    // L_{p,WK} * \tilde{L}_{p,WK}^{-1} = L_p * \tilde{L}_p^{-1} identically for
    // all port impedances and I_M + M_WK * C_p^T Psi stays strictly positive
    // without 1-V-cycle cancellation at high R_eff.
    unsigned int const n_lift = ensure_ppe_harmonic_basis(laplace_op, ppe_precond);

    if(ppe_precond_woodbury_dirty or ppe_precond_woodbury_core.m() != m)
    {
      dealii::FullMatrix<double> schur(m, m);
      for(unsigned int i = 0; i < m; ++i)
      {
        schur(i, i) = 1.0;
        for(unsigned int j = 0; j < m; ++j)
          for(unsigned int k = 0; k < m; ++k)
            schur(i, k) += M_WK_ppe(i, j) * Cp_T_Psi_exact(j, k);
      }
      schur.gauss_jordan();

      ppe_precond_woodbury_core.reinit(m, m);
      schur.mmult(ppe_precond_woodbury_core, M_WK_ppe);
      ppe_precond_woodbury_dirty = false;
    }

    std::vector<double> cp_z(m, 0.0);
    compute_cp_dot(dst_after_vcycle, cp_z);

    std::vector<double> coeff(m, 0.0);
    for(unsigned int i = 0; i < m; ++i)
      for(unsigned int j = 0; j < m; ++j)
        coeff[i] += ppe_precond_woodbury_core(i, j) * cp_z[j];

    for(unsigned int k = 0; k < m; ++k)
      if(std::abs(coeff[k]) > 0.0)
        dst_after_vcycle.add(static_cast<Number>(-coeff[k]), psi_exact_p[k]);

    if(laplace_op.operator_is_singular())
      dealii::VectorTools::subtract_mean_value(dst_after_vcycle);

    return n_lift;
  }

  void
  invalidate_ppe_preconditioner_cache() const
  {
    ppe_precond_woodbury_dirty = true;
  }

private:
  void
  assemble_velocity_flux_vectors()
  {
    unsigned int const m = n_ports();
    for(unsigned int k = 0; k < m; ++k)
      flux_vectors_u[k] = 0.0;

    FaceIntegratorMixed<dim, dim, Number> integrator_u_mixed(*matrix_free,
                                                             true,
                                                             dof_index_u,
                                                             quad_index_u_standard);

    unsigned int const first_bface = matrix_free->n_inner_face_batches();
    unsigned int const end_bface   = first_bface + matrix_free->n_boundary_face_batches();

    for(unsigned int face = first_bface; face < end_bface; ++face)
    {
      dealii::types::boundary_id const bid = matrix_free->get_boundary_id(face);
      auto const                       it  = port_index_map.find(bid);
      if(it == port_index_map.end())
        continue;

      unsigned int const k = it->second;
      integrator_u_mixed.reinit(face);
      FaceIntegrator<dim, dim, Number> & integrator_u = integrator_u_mixed.get();
      for(unsigned int q = 0; q < integrator_u.n_q_points; ++q)
        integrator_u.submit_value(integrator_u.normal_vector(q), q);

      integrator_u.integrate_scatter(dealii::EvaluationFlags::values, flux_vectors_u[k]);
    }

    for(unsigned int k = 0; k < m; ++k)
    {
      flux_vectors_u[k].compress(dealii::VectorOperation::add);
      constraint_u->set_zero(flux_vectors_u[k]);
    }
  }

  /*
   * Exact transpose dst_p = G_hom^T src_u of GradientOperator::apply.
   */
  void
  apply_gradient_homogeneous_transpose(VectorType & dst_p, VectorType const & src_u) const
  {
    matrix_free->initialize_dof_vector(dst_p, dof_index_p);
    dst_p = 0.0;

    bool const src_had_ghosts = src_u.has_ghost_elements();
    if(not src_had_ghosts)
      src_u.update_ghost_values();

    // 1. Cell integrals
    CellIntegratorMixed<dim, dim, Number> cell_u_mixed(*matrix_free,
                                                       dof_index_u,
                                                       gradient_data.quad_index);
    CellIntegratorMixed<dim, 1, Number>   cell_p_mixed(*matrix_free,
                                                     dof_index_p,
                                                     gradient_data.quad_index);

    for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
    {
      cell_u_mixed.reinit(cell);
      CellIntegrator<dim, dim, Number> & cell_u = cell_u_mixed.get();
      cell_p_mixed.reinit(cell);
      CellIntegrator<dim, 1, Number> & cell_p = cell_p_mixed.get();

      if(gradient_data.integration_by_parts and
         gradient_data.formulation == FormulationPressureGradientTerm::Weak)
      {
        cell_u.gather_evaluate(src_u, dealii::EvaluationFlags::gradients);
        for(unsigned int q = 0; q < cell_u.n_q_points; ++q)
          cell_p.submit_value(-cell_u.get_divergence(q), q);
        cell_p.integrate_scatter(dealii::EvaluationFlags::values, dst_p);
      }
      else
      {
        cell_u.gather_evaluate(src_u, dealii::EvaluationFlags::values);
        for(unsigned int q = 0; q < cell_u.n_q_points; ++q)
          cell_p.submit_gradient(cell_u.get_value(q), q);
        cell_p.integrate_scatter(dealii::EvaluationFlags::gradients, dst_p);
      }
    }

    if(gradient_data.integration_by_parts)
    {
      // 2. Interior face integrals
      FaceIntegratorMixed<dim, dim, Number> face_u_m_mixed(*matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           gradient_data.quad_index);
      FaceIntegratorMixed<dim, dim, Number> face_u_p_mixed(*matrix_free,
                                                           false,
                                                           dof_index_u,
                                                           gradient_data.quad_index);
      FaceIntegratorMixed<dim, 1, Number>   face_p_m_mixed(*matrix_free,
                                                         true,
                                                         dof_index_p,
                                                         gradient_data.quad_index);
      FaceIntegratorMixed<dim, 1, Number>   face_p_p_mixed(*matrix_free,
                                                         false,
                                                         dof_index_p,
                                                         gradient_data.quad_index);

      for(unsigned int face = 0; face < matrix_free->n_inner_face_batches(); ++face)
      {
        face_u_m_mixed.reinit(face);
        FaceIntegrator<dim, dim, Number> & face_u_m = face_u_m_mixed.get();
        face_u_p_mixed.reinit(face);
        FaceIntegrator<dim, dim, Number> & face_u_p = face_u_p_mixed.get();
        face_u_m.gather_evaluate(src_u, dealii::EvaluationFlags::values);
        face_u_p.gather_evaluate(src_u, dealii::EvaluationFlags::values);

        face_p_m_mixed.reinit(face);
        FaceIntegrator<dim, 1, Number> & face_p_m = face_p_m_mixed.get();
        face_p_p_mixed.reinit(face);
        FaceIntegrator<dim, 1, Number> & face_p_p = face_p_p_mixed.get();

        for(unsigned int q = 0; q < face_u_m.n_q_points; ++q)
        {
          vector const w_m = face_u_m.get_value(q);
          vector const w_p = face_u_p.get_value(q);
          vector const n_m = face_u_m.normal_vector(q);

          if(gradient_data.formulation == FormulationPressureGradientTerm::Weak)
          {
            scalar const jump_half = static_cast<Number>(0.5) * ((w_m - w_p) * n_m);
            face_p_m.submit_value(jump_half, q);
            face_p_p.submit_value(jump_half, q);
          }
          else
          {
            scalar const avg_half = static_cast<Number>(0.5) * ((w_m + w_p) * n_m);
            face_p_m.submit_value(-avg_half, q);
            face_p_p.submit_value(avg_half, q);
          }
        }

        face_p_m.integrate_scatter(dealii::EvaluationFlags::values, dst_p);
        face_p_p.integrate_scatter(dealii::EvaluationFlags::values, dst_p);
      }

      // 3. Homogeneous boundary face integrals
      unsigned int const first_bface = matrix_free->n_inner_face_batches();
      unsigned int const end_bface   = first_bface + matrix_free->n_boundary_face_batches();

      for(unsigned int face = first_bface; face < end_bface; ++face)
      {
        dealii::types::boundary_id const bid   = matrix_free->get_boundary_id(face);
        BoundaryTypeP const              btype = gradient_data.bc->get_boundary_type(bid);

        bool const mirror_zero =
          gradient_data.use_boundary_data and (btype == BoundaryTypeP::Dirichlet);

        if(gradient_data.formulation == FormulationPressureGradientTerm::Weak and not mirror_zero)
        {
          face_u_m_mixed.reinit(face);
          FaceIntegrator<dim, dim, Number> & face_u_m = face_u_m_mixed.get();
          face_u_m.gather_evaluate(src_u, dealii::EvaluationFlags::values);
          face_p_m_mixed.reinit(face);
          FaceIntegrator<dim, 1, Number> & face_p_m = face_p_m_mixed.get();
          for(unsigned int q = 0; q < face_u_m.n_q_points; ++q)
            face_p_m.submit_value(face_u_m.get_value(q) * face_u_m.normal_vector(q), q);
          face_p_m.integrate_scatter(dealii::EvaluationFlags::values, dst_p);
        }
        else if(gradient_data.formulation == FormulationPressureGradientTerm::Strong and
                mirror_zero)
        {
          face_u_m_mixed.reinit(face);
          FaceIntegrator<dim, dim, Number> & face_u_m = face_u_m_mixed.get();
          face_u_m.gather_evaluate(src_u, dealii::EvaluationFlags::values);
          face_p_m_mixed.reinit(face);
          FaceIntegrator<dim, 1, Number> & face_p_m = face_p_m_mixed.get();
          for(unsigned int q = 0; q < face_u_m.n_q_points; ++q)
            face_p_m.submit_value(-(face_u_m.get_value(q) * face_u_m.normal_vector(q)), q);
          face_p_m.integrate_scatter(dealii::EvaluationFlags::values, dst_p);
        }
      }
    }

    dst_p.compress(dealii::VectorOperation::add);
    constraint_p->set_zero(dst_p);

    if(not src_had_ghosts)
      src_u.zero_out_ghost_values();
  }

  void
  ensure_ppe_geometry_vectors(Poisson::LaplaceOperator<dim, Number, 1> const & laplace_op) const
  {
    if(not ppe_geometry_dirty)
      return;

    unsigned int const m = n_ports();
    ell_vectors_p.resize(m);
    cp_vectors_p.resize(m);
    D_mass_ports.reinit(m, m);

    std::vector<VectorType> inv_m_b(m);
    for(unsigned int k = 0; k < m; ++k)
    {
      matrix_free->initialize_dof_vector(inv_m_b[k], dof_index_u);
      inverse_mass_u->apply(inv_m_b[k], flux_vectors_u[k]);

      apply_gradient_homogeneous_transpose(cp_vectors_p[k], inv_m_b[k]);

      matrix_free->initialize_dof_vector(ell_vectors_p[k], dof_index_p);
      ell_vectors_p[k] = 0.0;

      dealii::types::boundary_id const target_bid = port_ids[k];
      auto const                       face_fn = [&](unsigned int const                                      face,
                               dealii::AlignedVector<dealii::Tensor<0, dim, scalar>> & values) {
        bool const   is_port = (matrix_free->get_boundary_id(face) == target_bid);
        scalar const val = dealii::make_vectorized_array<Number>(is_port ? 1.0 : 0.0);
        for(unsigned int q = 0; q < values.size(); ++q)
          values[q] = val;
      };
      laplace_op.rhs_add_dirichlet_bc_from_face_values(ell_vectors_p[k], face_fn);
      constraint_p->set_zero(ell_vectors_p[k]);
    }

    for(unsigned int k = 0; k < m; ++k)
    {
      std::vector<double> col(m, 0.0);
      compute_flow_rates(inv_m_b[k], col);
      for(unsigned int j = 0; j < m; ++j)
        D_mass_ports(j, k) = col[j];
    }

    ppe_geometry_dirty = false;
  }

  /*
   * Computes the port functions, L_p * psi_k = ell_k, i.e. psi_k is harmonic with the
   * value 1 at port k and 0 at the other ports. This requires one solve per port on the
   * initial mesh only. If the mesh moves, the nodal values are kept, and only the matrix
   * C_p^T Psi is computed again. psi_k then has the correct values at the ports and the
   * sum over all ports remains 1 if all pressure outlets are ports, but psi_k is not
   * harmonic, see apply_exact_ppe_woodbury_correction().
   */
  unsigned int
  ensure_ppe_harmonic_basis(Poisson::LaplaceOperator<dim, Number, 1> const & laplace_op,
                            PreconditionerBase<Number> *                     ppe_precond) const
  {
    ensure_ppe_geometry_vectors(laplace_op);
    if(not ppe_harmonic_dirty)
      return 0;

    unsigned int const m          = n_ports();
    unsigned int       total_iter = 0;

    // Port functions of an earlier mesh keep their nodal values
    psi_moved_with_mesh = (psi_exact_p.size() == m);
    if(not psi_moved_with_mesh)
    {
      psi_exact_p.resize(m);
      for(unsigned int k = 0; k < m; ++k)
      {
        matrix_free->initialize_dof_vector(psi_exact_p[k], dof_index_p);
        psi_exact_p[k] = 0.0;
      }
    }

    for(unsigned int k = 0; k < m and not psi_moved_with_mesh; ++k)
    {
      VectorType rhs_k(ell_vectors_p[k]);
      if(laplace_op.operator_is_singular())
        dealii::VectorTools::subtract_mean_value(rhs_k);

      double const rhs_norm = rhs_k.l2_norm();
      if(rhs_norm < 1.e-24)
      {
        psi_exact_p[k] = 0.0;
        continue;
      }

      total_iter += solve_ppe_without_ports(
        psi_exact_p[k], rhs_k, laplace_op, ppe_precond, std::max(1.e-22, 1.e-11 * rhs_norm));

      if(laplace_op.operator_is_singular())
        dealii::VectorTools::subtract_mean_value(psi_exact_p[k]);
    }

    Cp_T_Psi_exact.reinit(m, m);
    for(unsigned int k = 0; k < m; ++k)
    {
      std::vector<double> col(m, 0.0);
      compute_cp_dot(psi_exact_p[k], col);
      for(unsigned int j = 0; j < m; ++j)
        Cp_T_Psi_exact(j, k) = col[j];
    }

    ppe_harmonic_dirty         = false;
    ppe_precond_woodbury_dirty = true;
    return total_iter;
  }

  void
  compute_cp_dot(VectorType const & p_vec, std::vector<double> & out) const
  {
    unsigned int const m = n_ports();
    out.assign(m, 0.0);
    if(m == 0)
      return;

    std::vector<double> local_sums(m, 0.0);
    unsigned int const  n_local = p_vec.locally_owned_size();
    for(unsigned int k = 0; k < m; ++k)
    {
      double acc = 0.0;
      for(unsigned int i = 0; i < n_local; ++i)
        acc += static_cast<double>(cp_vectors_p[k].local_element(i)) *
               static_cast<double>(p_vec.local_element(i));
      local_sums[k] = acc;
    }

    dealii::Utilities::MPI::sum(local_sums, mpi_comm, out);
  }

  void
  compute_local_port_matrices(dealii::FullMatrix<double> const & R_eff,
                              double const                       dt_over_gamma0,
                              dealii::FullMatrix<double> &       W_loc_out,
                              dealii::FullMatrix<double> &       M_WK_out) const
  {
    unsigned int const m = n_ports();
    W_loc_out.reinit(m, m);
    for(unsigned int i = 0; i < m; ++i)
    {
      W_loc_out(i, i) = 1.0;
      for(unsigned int j = 0; j < m; ++j)
        for(unsigned int k = 0; k < m; ++k)
          W_loc_out(i, k) += dt_over_gamma0 * R_eff(i, j) * D_mass_ports(j, k);
    }
    W_loc_out.gauss_jordan();

    M_WK_out.reinit(m, m);
    W_loc_out.mmult(M_WK_out, R_eff);
    M_WK_out *= dt_over_gamma0;
  }

  dealii::MatrixFree<dim, Number> const *       matrix_free           = nullptr;
  dealii::AffineConstraints<Number> const *     constraint_u          = nullptr;
  dealii::AffineConstraints<Number> const *     constraint_p          = nullptr;
  unsigned int                                  dof_index_u           = 0;
  unsigned int                                  dof_index_p           = 0;
  unsigned int                                  quad_index_u_standard = 0;
  GradientOperatorData<dim>                     gradient_data;
  InverseMassOperator<dim, dim, Number> const * inverse_mass_u = nullptr;
  std::shared_ptr<ReducedOrderNetworkInterface> network;
  MPI_Comm                                      mpi_comm = MPI_COMM_SELF;

  std::vector<dealii::types::boundary_id>            port_ids;
  std::map<dealii::types::boundary_id, unsigned int> port_index_map;
  std::vector<VectorType>                            flux_vectors_u;
  bool                                               momentum_coupling_active = false;
  dealii::FullMatrix<double>                         R_eff_current;
  unsigned long long                                 geometry_generation  = 1;
  unsigned long long                                 impedance_generation = 1;

  // Lazy pressure-space port data
  mutable bool                       ppe_geometry_dirty         = true;
  mutable bool                       ppe_harmonic_dirty         = true;
  mutable bool                       ppe_precond_woodbury_dirty = true;
  mutable std::vector<VectorType>    ell_vectors_p;
  mutable std::vector<VectorType>    cp_vectors_p;
  mutable std::vector<VectorType>    psi_exact_p;
  mutable bool                       psi_moved_with_mesh = false;
  mutable dealii::FullMatrix<double> D_mass_ports;
  mutable dealii::FullMatrix<double> Cp_T_Psi_exact;
  mutable dealii::FullMatrix<double> W_loc_ppe;
  mutable dealii::FullMatrix<double> M_WK_ppe;
  mutable dealii::FullMatrix<double> ppe_precond_woodbury_core;
  mutable std::vector<double>        gp0_ppe;

  // Flow rates of the projected velocity for g_p = 0 and phi = 0, and for the solution
  // of the pressure step
  mutable std::vector<double> Q_base_ppe;
  mutable std::vector<double> Q_ppe;
  mutable double              dt_over_gamma0_ppe = 0.0;

  // see update_flow_rate_change(), remains valid if the mesh is adapted
  bool                        extrapolate_flow_rate_change = false;
  mutable std::vector<double> flow_rate_change;

  // see update_flow_rate_divergence()
  mutable std::vector<double> flow_rate_divergence;
};

/*
 * Rank-M Sherman-Morrison-Woodbury preconditioner wrapper for
 *   A_WK = A_0 + B_u * R_eff * B_u^T,
 *
 *   \tilde{A}_WK^{-1} = \tilde{A}_0^{-1}
 *                       - \tilde{Z} (I_M + R_eff * B_u^T \tilde{Z})^{-1} R_eff (B_u^T
 * \tilde{A}_0^{-1}),
 *
 * where \tilde{Z} = \tilde{A}_0^{-1} B_u is refreshed only when `update()` runs
 * or the mesh moves, while the tiny M x M Woodbury core refreshes at zero
 * V-cycle cost whenever R_eff (e.g. dt) changes.
 */
template<int dim, typename Number>
class WoodburyMomentumPreconditioner : public PreconditionerBase<Number>
{
public:
  using VectorType = typename PreconditionerBase<Number>::VectorType;

  WoodburyMomentumPreconditioner(
    std::shared_ptr<PreconditionerBase<Number>>    inner_preconditioner_in,
    ReducedOrderPortOperators<dim, Number> const & port_operators_in,
    std::function<double()>                        inner_scale_getter_in = nullptr)
    : inner_preconditioner(std::move(inner_preconditioner_in)),
      port_operators(port_operators_in),
      inner_scale_getter(std::move(inner_scale_getter_in))
  {
    this->update_needed =
      (inner_preconditioner != nullptr) ? inner_preconditioner->needs_update() : false;
  }

  bool
  needs_update() const override
  {
    return this->update_needed or
           (inner_preconditioner != nullptr and inner_preconditioner->needs_update());
  }

  void
  update() override
  {
    if(inner_preconditioner != nullptr)
    {
      inner_preconditioner->update();
      this->update_needed = inner_preconditioner->needs_update();
    }
    else
    {
      this->update_needed = false;
    }
    basis_dirty = true;
    core_dirty  = true;
  }

  std::shared_ptr<PreconditionerBase<Number>> const &
  get_inner_preconditioner() const
  {
    return inner_preconditioner;
  }

  void
  vmult(VectorType & dst, VectorType const & src) const override
  {
    apply_base(dst, src);

    if(not port_operators.is_momentum_coupling_active() or port_operators.n_ports() == 0)
      return;

    refresh_woodbury_cache_if_needed();

    unsigned int const  m = port_operators.n_ports();
    std::vector<double> b_dot_y(m, 0.0);
    port_operators.compute_flow_rates(dst, b_dot_y);

    std::vector<double> coeff(m, 0.0);
    for(unsigned int i = 0; i < m; ++i)
      for(unsigned int j = 0; j < m; ++j)
        coeff[i] += woodbury_core(i, j) * b_dot_y[j];

    for(unsigned int k = 0; k < m; ++k)
      if(std::abs(coeff[k]) > 0.0)
        dst.add(static_cast<Number>(-coeff[k]), z_tilde[k]);
  }

private:
  void
  apply_base(VectorType & dst, VectorType const & src) const
  {
    if(inner_preconditioner == nullptr)
    {
      dst = src;
      return;
    }

    if(inner_preconditioner->needs_update())
    {
      inner_preconditioner->update();
      basis_dirty = true;
      core_dirty  = true;
    }
    inner_preconditioner->vmult(dst, src);
    if(inner_scale_getter)
    {
      double const s = inner_scale_getter();
      if(s != 1.0)
        dst *= static_cast<Number>(s);
    }
  }

  void
  refresh_woodbury_cache_if_needed() const
  {
    unsigned int const       m        = port_operators.n_ports();
    unsigned long long const geom_gen = port_operators.get_geometry_generation();
    unsigned long long const imp_gen  = port_operators.get_impedance_generation();
    double const             cur_scl  = inner_scale_getter ? inner_scale_getter() : 1.0;

    if(geom_gen != cached_geom_gen or std::abs(cur_scl - cached_scale) > 1.e-15 * std::abs(cur_scl))
    {
      basis_dirty = true;
      core_dirty  = true;
    }
    if(imp_gen != cached_imp_gen)
    {
      core_dirty = true;
    }

    if(basis_dirty)
    {
      auto const & b_vecs = port_operators.get_velocity_flux_vectors();
      z_tilde.resize(m);
      B_T_Z.reinit(m, m);
      for(unsigned int k = 0; k < m; ++k)
      {
        z_tilde[k].reinit(b_vecs[k]);
        apply_base(z_tilde[k], b_vecs[k]);

        std::vector<double> col(m, 0.0);
        port_operators.compute_flow_rates(z_tilde[k], col);
        for(unsigned int j = 0; j < m; ++j)
          B_T_Z(j, k) = col[j];
      }
      cached_geom_gen = geom_gen;
      cached_scale    = cur_scl;
      basis_dirty     = false;
      core_dirty      = true;
    }

    if(core_dirty)
    {
      auto const &               R_eff = port_operators.get_effective_impedance_matrix();
      dealii::FullMatrix<double> schur(m, m);
      for(unsigned int i = 0; i < m; ++i)
      {
        schur(i, i) = 1.0;
        for(unsigned int j = 0; j < m; ++j)
          for(unsigned int k = 0; k < m; ++k)
            schur(i, k) += R_eff(i, j) * B_T_Z(j, k);
      }
      schur.gauss_jordan();

      woodbury_core.reinit(m, m);
      schur.mmult(woodbury_core, R_eff);
      cached_imp_gen = imp_gen;
      core_dirty     = false;
    }
  }

  std::shared_ptr<PreconditionerBase<Number>>    inner_preconditioner;
  ReducedOrderPortOperators<dim, Number> const & port_operators;
  std::function<double()>                        inner_scale_getter;

  mutable bool                       basis_dirty     = true;
  mutable bool                       core_dirty      = true;
  mutable unsigned long long         cached_geom_gen = 0;
  mutable unsigned long long         cached_imp_gen  = 0;
  mutable double                     cached_scale    = 1.0;
  mutable std::vector<VectorType>    z_tilde;
  mutable dealii::FullMatrix<double> B_T_Z;
  mutable dealii::FullMatrix<double> woodbury_core;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_REDUCED_ORDER_PORT_OPERATORS_H_ \
        */
