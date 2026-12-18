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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_FSI_OPERATOR_DIAGNOSTICS_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_FSI_OPERATOR_DIAGNOSTICS_H_

// C/C++
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <string>
#include <vector>

// deal.II
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/vector.h>

// ExaDG
#include <exadg/fluid_structure_interaction/driver.h>
#include <exadg/fluid_structure_interaction/monolithic/added_mass_dtn_operator.h>
#include <exadg/grid/mapping_deformation_structure.h>
#include <exadg/grid/marked_vertices.h>

namespace ExaDG
{
namespace FSI
{
struct OperatorVerificationReport
{
  // 1. Virtual work check on deformed interface
  double virtual_work_fluid                = 0.0;
  double virtual_work_solid_residual       = 0.0;
  double virtual_work_rel_err_residual     = 0.0;
  double virtual_work_solid_point_eval     = 0.0;
  double virtual_work_rel_err_point_eval   = 0.0;

  // 2. Schur complement identity check: -A10 * Lp^{-1} * A01 vs. M_A = c_AM * B^T \hat{L}_p^{-1} B
  bool   has_ppe_schur_check               = false;
  double schur_block_elim_norm             = 0.0;
  double schur_dtn_norm                    = 0.0;
  double schur_rel_diff_no_rot             = 0.0;
  double schur_rotational_term_rel_norm    = 0.0;
  double dtn_symmetry_rel_err              = 0.0;

  // 3. Finite-difference Jacobian Taylor check & Mode 2 omitted sensitivities
  std::vector<double> fd_epsilons;
  std::vector<double> fd_rel_err_mode1_ips;
  std::vector<double> fd_rel_err_mode2_fixed_geom;
  std::vector<double> fd_rel_err_mode2_full_ale;
  double              norm_A_ss_w                      = 0.0;
  double              norm_M_A_w                       = 0.0;
  double              norm_S_visc_w                    = 0.0;
  double              norm_omitted_visc_conv_fixed_w   = 0.0;
  double              norm_omitted_ale_shape_deriv_w   = 0.0;

  // 4. Generalized eigenvalue spectrum M_A v = lambda A_ss v and transient modal excitation
  unsigned int        n_free_structure_dofs = 0;
  std::vector<double> generalized_eigenvalues_desc;
  std::vector<double> modal_struct_energy_fraction;
  std::vector<double> modal_added_mass_energy_fraction;
  std::vector<double> modal_rhs_dual_energy_fraction;
  std::vector<double> modal_rhs_am_amplified_fraction;
};

namespace Internal
{
template<typename VectorType>
struct SimpleLinearOp
{
  std::function<void(VectorType &, VectorType const &)> vmult_fn;

  void
  vmult(VectorType & dst, VectorType const & src) const
  {
    vmult_fn(dst, src);
  }
};
} // namespace Internal

template<int dim, typename Number>
OperatorVerificationReport
run_operator_and_spectrum_diagnostics(Driver<dim, Number> const & driver,
                                      bool const                  compute_full_spectrum = true,
                                      unsigned int const          max_spectrum_dofs     = 1200)
{
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;

  OperatorVerificationReport report;

  auto       fluid              = driver.get_fluid();
  auto       structure          = driver.get_structure();
  auto       structure_to_fluid = driver.get_structure_to_fluid();
  auto       fluid_to_structure = driver.get_fluid_to_structure();
  auto const params             = driver.get_parameters();
  MPI_Comm   mpi_comm =
    fluid->pde_operator->get_matrix_free().get_dof_handler().get_mpi_communicator();

  auto const & constraints_s = structure->pde_operator->get_affine_constraints();
  unsigned int const q_idx_u = fluid->pde_operator->get_quad_index_velocity_standard();

  // Build a deterministic, smooth, unconstrained test vector w in W_h with non-zero interface trace.
  VectorType w_test;
  structure->pde_operator->initialize_dof_vector(w_test);
  {
    VectorType coords;
    structure->pde_operator->get_reference_coordinates(coords);
    for(unsigned int i = 0; i < w_test.locally_owned_size(); ++i)
    {
      double const c = static_cast<double>(coords.local_element(i));
      w_test.local_element(i) =
        static_cast<Number>(0.37 + 0.63 * std::cos(3.1 * c) + 0.29 * std::sin(7.3 * c));
    }
    constraints_s.set_zero(w_test);
    double const nrm = w_test.l2_norm();
    if(nrm > 0.0)
      w_test *= static_cast<Number>(1.0 / nrm);
  }

  // Save current fluid interface velocity data & structure FSI force/Robin state.
  VectorType const v_np_saved(structure->time_integrator->get_velocity_np());
  VectorType const d_np_saved(structure->time_integrator->get_displacement_np());
  structure_to_fluid->update_data(v_np_saved);

  // =========================================================================
  // 1. Discrete interface virtual-work identity on deformed interface
  // =========================================================================
  {
    VectorType v_virt(v_np_saved);
    constraints_s.set_zero(v_virt);
    if(v_virt.l2_norm() < 1.e-14)
      v_virt = w_test;

    // Evaluate discrete fluid momentum boundary fluxes at actual converged state (u_np, p_np, g_np).
    structure_to_fluid->update_data(v_np_saved);
    std::vector<dealii::Tensor<1, dim, double>> force_q;
    fluid->pde_operator->compute_interface_force(force_q,
                                                 fluid->time_integrator->get_velocity_np(),
                                                 fluid->time_integrator->get_pressure_np(),
                                                 true /* velocity_part */,
                                                 true /* pressure_part */,
                                                 params.interface_force_continuity_penalty);

    // Evaluate test velocity trace g_virt = T v_virt on fluid quadrature points.
    structure_to_fluid->update_data(v_virt);
    auto const & g_virt_q =
      fluid->pde_operator->get_container_interface_data()->get_array_solution(q_idx_u);

    double local_wf = 0.0;
    for(std::size_t q = 0; q < force_q.size(); ++q)
      local_wf += (g_virt_q[q] * force_q[q]);
    report.virtual_work_fluid = dealii::Utilities::MPI::sum(local_wf, mpi_comm);

    // Solid virtual work under Residual transfer: f_{s,Res} = T^T force_q.
    VectorType f_s_res;
    structure->pde_operator->initialize_dof_vector(f_s_res);
    structure_to_fluid->integrate_transposed(f_s_res, q_idx_u, force_q, constraints_s);
    report.virtual_work_solid_residual = static_cast<double>(v_virt * f_s_res);
    report.virtual_work_rel_err_residual =
      std::abs(report.virtual_work_solid_residual - report.virtual_work_fluid) /
      std::max(std::abs(report.virtual_work_fluid), 1.e-30);

    // Solid virtual work under PointEvaluation transfer (set up a local coupling if needed).
    std::shared_ptr<InterfaceCoupling<1, dim, Number>> f2s = fluid_to_structure;
    if(f2s.get() == nullptr and
       structure->pde_operator->get_container_interface_data_neumann().get() != nullptr)
    {
      dealii::Triangulation<dim> const & tria_f =
        fluid->pde_operator->get_dof_handler_u().get_triangulation();
      std::set<dealii::types::boundary_id> const bdry_ids =
        fluid->pde_operator->get_boundary_descriptor()->velocity->dirichlet_cached_bc;
      std::vector<bool> const marked_f = get_marked_vertices_via_boundary_ids(tria_f, bdry_ids);
      f2s                              = std::make_shared<InterfaceCoupling<1, dim, Number>>();
      f2s->setup(structure->pde_operator->get_container_interface_data_neumann(),
                 fluid->pde_operator->get_dof_handler_u(),
                 *fluid->mapping,
                 marked_f,
                 params.geometric_tolerance);
    }

    if(f2s.get() != nullptr)
    {
      VectorType d_mid_cur, const_vec;
      structure->time_integrator->compute_mid_displacement_from_np(d_mid_cur, d_np_saved);
      double const mid_time    = structure->time_integrator->get_step_mid_time();
      double const scaling_acc = structure->time_integrator->get_step_scaling_factor_acceleration();
      double const scaling_vel = structure->time_integrator->get_step_scaling_factor_velocity();
      structure->pde_operator->resolve_step_constraints(d_mid_cur, mid_time);
      structure->time_integrator->compute_step_const_vector(const_vec);

      VectorType zero_s;
      structure->pde_operator->initialize_dof_vector(zero_s);
      structure->pde_operator->set_fsi_interface_force(zero_s);

      VectorType zero_stress_f, stress_f;
      fluid->pde_operator->initialize_vector_velocity(zero_stress_f);
      fluid->pde_operator->initialize_vector_velocity(stress_f);
      fluid->pde_operator->interpolate_stress_bc(stress_f,
                                                 fluid->time_integrator->get_velocity_np(),
                                                 fluid->time_integrator->get_pressure_np());
      stress_f *= -1.0;

      VectorType res_zero(d_mid_cur), res_stress(d_mid_cur);
      f2s->update_data(zero_stress_f);
      structure->pde_operator->evaluate_step_residual(
        res_zero, d_mid_cur, const_vec, scaling_acc, scaling_vel, mid_time);

      f2s->update_data(stress_f);
      structure->pde_operator->evaluate_step_residual(
        res_stress, d_mid_cur, const_vec, scaling_acc, scaling_vel, mid_time);

      // evaluate_step_residual computes R_internal - f_ext, so f_{s,PtEval} = res_zero - res_stress.
      VectorType f_s_pt(res_zero);
      f_s_pt -= res_stress;
      f2s->update_data(zero_stress_f);

      report.virtual_work_solid_point_eval = static_cast<double>(v_virt * f_s_pt);
      report.virtual_work_rel_err_point_eval =
        std::abs(report.virtual_work_solid_point_eval - report.virtual_work_fluid) /
        std::max(std::abs(report.virtual_work_fluid), 1.e-30);
    }

    structure_to_fluid->update_data(v_np_saved);
  }

  // Prepare linearized structure tangent A_ss and exact-Poisson AddedMassDtNOperator.
  VectorType d_mid_base, structure_const_vec;
  structure->time_integrator->compute_mid_displacement_from_np(d_mid_base, d_np_saved);
  double const alpha_f     = structure->time_integrator->get_alpha_f();
  double const scaling_acc = structure->time_integrator->get_step_scaling_factor_acceleration();
  double const scaling_vel = structure->time_integrator->get_step_scaling_factor_velocity();
  double const mid_time    = structure->time_integrator->get_step_mid_time();
  double const dv_dd_mid =
    structure->time_integrator->get_velocity_derivative_wrt_mid_displacement();

  structure->pde_operator->resolve_step_constraints(d_mid_base, mid_time);
  structure->time_integrator->compute_step_const_vector(structure_const_vec);
  structure->pde_operator->linearize_for_step(
    d_mid_base, scaling_acc, scaling_vel, mid_time, true /* update_preconditioner */);

  Parameters exact_am_params                = params;
  exact_am_params.schur_preconditioner_type = SchurPreconditionerType::AddedMassDtN;
  exact_am_params.added_mass_variant        = AddedMassVariant::ExactPoisson;
  exact_am_params.added_mass_poisson_rel_tol = 1.e-13;

  AddedMassDtNOperator<dim, Number> exact_am_op(exact_am_params, mpi_comm);
  exact_am_op.setup(fluid, structure, structure_to_fluid);
  exact_am_op.update(1, true /* mesh_moved */);

  // Check discrete symmetry of M_A: <w1, M_A w2> vs. <w2, M_A w1>.
  {
    VectorType w2(w_test);
    for(unsigned int i = 0; i < w2.locally_owned_size(); ++i)
      w2.local_element(i) =
        static_cast<Number>(std::sin(1.7 * double(i + 1)) * double(w_test.local_element(i)) + 0.19);
    constraints_s.set_zero(w2);

    VectorType ma_w1(w_test), ma_w2(w2);
    ma_w1 = 0.0;
    ma_w2 = 0.0;
    exact_am_op.apply_added_mass_add(ma_w1, w_test);
    exact_am_op.apply_added_mass_add(ma_w2, w2);
    constraints_s.set_zero(ma_w1);
    constraints_s.set_zero(ma_w2);

    double const ip12 = static_cast<double>(w2 * ma_w1);
    double const ip21 = static_cast<double>(w_test * ma_w2);
    report.dtn_symmetry_rel_err =
      std::abs(ip12 - ip21) / std::max({std::abs(ip12), std::abs(ip21), 1.e-30});
  }

  // =========================================================================
  // 2. Exact PPE block elimination vs. B^T \hat{L}_p^{-1} B (for splitting solvers)
  // =========================================================================
  if(fluid->time_integrator->supports_monolithic_pressure_structure())
  {
    report.has_ppe_schur_check = true;

    double const rho_f   = fluid->pde_operator->get_parameters().density;
    double const dt      = fluid->time_integrator->get_time_step_size();
    double const gamma_0 = fluid->time_integrator->get_bdf_gamma0();
    double const beta    = structure->time_integrator->get_beta();
    double const gamma   = structure->time_integrator->get_gamma();
    double const c_sp    = (1.0 - alpha_f) * rho_f;
    double const c_ps    = (gamma_0 * gamma) / std::max((1.0 - alpha_f) * beta * dt * dt, 1.e-30);
    double const s_phi   = std::sqrt(std::max(c_sp, 1.e-30) / std::max(c_ps, 1.e-30));
    double const inv_s   = 1.0 / s_phi;

    // Sync PPE rhs base at v_np_saved
    structure_to_fluid->update_data(v_np_saved);
    VectorType ppe_rhs_base;
    fluid->time_integrator->evaluate_monolithic_pressure_poisson_rhs(ppe_rhs_base);

    // Compute \hat{A}_{01} * w_test and optional rotational pressure term
    VectorType delta_v(w_test);
    constraints_s.distribute(delta_v);
    delta_v *= static_cast<Number>(dv_dd_mid);

    VectorType v_pert(v_np_saved);
    v_pert += delta_v;
    structure_to_fluid->update_data(v_pert);

    VectorType delta_b_p, delta_p_rot;
    bool       has_rot_p = false;
    fluid->time_integrator->evaluate_monolithic_pressure_poisson_rhs_delta(delta_b_p,
                                                                           delta_p_rot,
                                                                           has_rot_p);
    structure_to_fluid->update_data(v_np_saved);

    VectorType a01_w(ppe_rhs_base);
    a01_w.equ(static_cast<Number>(-s_phi), delta_b_p);

    // Solve L_p * z_0 = \hat{A}_{01} * w_test to 1e-13 using FGMRES + PPE preconditioner.
    Internal::SimpleLinearOp<VectorType> lp_op{
      [&](VectorType & dst, VectorType const & src) {
        fluid->time_integrator->apply_monolithic_pressure_poisson_operator(dst, src);
      }};
    Internal::SimpleLinearOp<VectorType> lp_prec{
      [&](VectorType & dst, VectorType const & src) {
        fluid->time_integrator->apply_monolithic_pressure_poisson_preconditioner(dst, src);
      }};

    VectorType z_0(a01_w);
    z_0 = 0.0;
    if(a01_w.l2_norm() > 1.e-20)
    {
      double const             abs_tol = std::max(1.e-20, 1.e-14 * static_cast<double>(a01_w.l2_norm()));
      dealii::ReductionControl ctrl(500, abs_tol, 1.e-13);
      typename dealii::SolverFGMRES<VectorType>::AdditionalData data(100);
      dealii::SolverFGMRES<VectorType>                 solver(ctrl, data);
      solver.solve(lp_op, z_0, a01_w, lp_prec);
    }

    // Apply -\hat{A}_{10} * z_0 viaResidual transfer
    VectorType zero_u;
    fluid->pde_operator->initialize_vector_velocity(zero_u);

    auto const apply_neg_A10_unscaled_p = [&](VectorType & dst_s, VectorType const & dp) {
      std::vector<dealii::Tensor<1, dim, double>> df_p;
      fluid->pde_operator->compute_interface_force(
        df_p, zero_u, dp, false, true, params.interface_force_continuity_penalty);
      structure->pde_operator->initialize_dof_vector(dst_s);
      structure_to_fluid->integrate_transposed(dst_s, q_idx_u, df_p, constraints_s);
      // \hat{A}_{10} multiplies by -(1 - alpha_f), so -\hat{A}_{10} multiplies by +(1 - alpha_f).
      dst_s *= static_cast<Number>(1.0 - alpha_f);
    };

    VectorType dp_elim(z_0);
    dp_elim *= static_cast<Number>(inv_s);

    VectorType y_block_elim;
    apply_neg_A10_unscaled_p(y_block_elim, dp_elim);
    constraints_s.set_zero(y_block_elim);

    VectorType y_dtn(w_test);
    y_dtn = 0.0;
    exact_am_op.apply_added_mass_add(y_dtn, w_test);
    constraints_s.set_zero(y_dtn);

    report.schur_block_elim_norm = y_block_elim.l2_norm();
    report.schur_dtn_norm        = y_dtn.l2_norm();

    VectorType diff(y_block_elim);
    diff -= y_dtn;
    report.schur_rel_diff_no_rot =
      diff.l2_norm() / std::max(report.schur_block_elim_norm, 1.e-30);

    if(has_rot_p)
    {
      VectorType y_rot;
      // In Mode 1 row 1, rotational term is +apply_pressure_to_structure(delta_p_rot) = -(1-alpha_f)*T^T f(delta_p_rot)
      apply_neg_A10_unscaled_p(y_rot, delta_p_rot);
      y_rot *= static_cast<Number>(-1.0);
      constraints_s.set_zero(y_rot);
      report.schur_rotational_term_rel_norm =
        y_rot.l2_norm() / std::max(report.schur_block_elim_norm, 1.e-30);
    }

    // Mode 1 centered-FD Taylor sweep on the 2x2 block residual (\hat{phi}, d_mid)
    if(params.traction_transfer == TractionTransfer::Residual)
    {
      std::vector<dealii::Tensor<1, dim, double>> force_vel_fixed;
      fluid->pde_operator->compute_interface_force(force_vel_fixed,
                                                   fluid->time_integrator->get_velocity_np(),
                                                   fluid->time_integrator->get_pressure_np(),
                                                   true,
                                                   false,
                                                   params.interface_force_continuity_penalty);
      VectorType phi_base;
      fluid->time_integrator->get_monolithic_ppe_initial_guess(phi_base);
      VectorType phi_hat_base(phi_base);
      phi_hat_base *= static_cast<Number>(s_phi);

      VectorType d_phi_hat(phi_hat_base);
      for(unsigned int i = 0; i < d_phi_hat.locally_owned_size(); ++i)
        d_phi_hat.local_element(i) = static_cast<Number>(0.21 * std::cos(2.3 * double(i + 1)));
      fluid->pde_operator->get_constraint_p().set_zero(d_phi_hat);
      if(d_phi_hat.l2_norm() > 0.0)
        d_phi_hat *= static_cast<Number>(1.0 / d_phi_hat.l2_norm());

      auto const eval_ips_res = [&](VectorType &       r0,
                                    VectorType &       r1,
                                    VectorType const & ph_in,
                                    VectorType const & dm_in) {
        r0.reinit(ph_in);
        r1.reinit(dm_in);
        VectorType ph_unscaled(ph_in);
        ph_unscaled *= static_cast<Number>(inv_s);
        VectorType dm_res(dm_in);
        structure->pde_operator->resolve_step_constraints(dm_res, mid_time);
        VectorType v_eval;
        structure->time_integrator->compute_velocity_np_from_mid_displacement(v_eval, dm_res);
        structure_to_fluid->update_data(v_eval);

        VectorType b_p;
        fluid->time_integrator->evaluate_monolithic_pressure_poisson_rhs(b_p);
        fluid->time_integrator->apply_monolithic_pressure_poisson_operator(r0, ph_unscaled);
        r0 -= b_p;
        r0 *= static_cast<Number>(s_phi);

        fluid->time_integrator->set_monolithic_pressure_from_ppe_unknown(ph_unscaled);
        std::vector<dealii::Tensor<1, dim, double>> fp;
        fluid->pde_operator->compute_interface_force(fp,
                                                     fluid->time_integrator->get_velocity_np(),
                                                     fluid->time_integrator->get_pressure_np(),
                                                     false,
                                                     true,
                                                     params.interface_force_continuity_penalty);
        std::vector<dealii::Tensor<1, dim, double>> ftot = force_vel_fixed;
        for(std::size_t i = 0; i < ftot.size(); ++i)
          ftot[i] += fp[i];
        VectorType f_s;
        structure->pde_operator->initialize_dof_vector(f_s);
        structure_to_fluid->integrate_transposed(f_s, q_idx_u, ftot, constraints_s);
        f_s *= static_cast<Number>(1.0 - alpha_f);
        structure->pde_operator->set_fsi_interface_force(f_s);
        structure->pde_operator->evaluate_step_residual(
          r1, dm_res, structure_const_vec, scaling_acc, scaling_vel, mid_time);
      };

      // Analytical Mode 1 Jacobian action on (d_phi_hat, w_test)
      VectorType r0_b, r1_b;
      eval_ips_res(r0_b, r1_b, phi_hat_base, d_mid_base);
      structure->pde_operator->linearize_for_step(
        d_mid_base, scaling_acc, scaling_vel, mid_time, false);

      VectorType j0(r0_b), j1(r1_b);
      fluid->time_integrator->apply_monolithic_pressure_poisson_operator(j0, d_phi_hat);
      j0 += a01_w;

      structure->pde_operator->apply_step_tangent(j1, w_test);
      VectorType dp_dir(d_phi_hat);
      dp_dir *= static_cast<Number>(inv_s);
      VectorType a10_dphi;
      apply_neg_A10_unscaled_p(a10_dphi, dp_dir);
      j1 -= a10_dphi; // +\hat{A}_{10} * d_phi_hat
      if(has_rot_p)
      {
        VectorType rot_s;
        apply_neg_A10_unscaled_p(rot_s, delta_p_rot);
        j1 -= rot_s;
      }
      constraints_s.set_zero(j1);
      double const j_ips_norm = std::sqrt(j0.norm_sqr() + j1.norm_sqr());

      report.fd_epsilons = {1.e-2, 1.e-3, 1.e-4, 1.e-5, 1.e-6, 1.e-7};
      for(double const eps : report.fd_epsilons)
      {
        VectorType ph_p(phi_hat_base), ph_m(phi_hat_base);
        VectorType dm_p(d_mid_base), dm_m(d_mid_base);
        ph_p.add(static_cast<Number>(eps), d_phi_hat);
        ph_m.add(static_cast<Number>(-eps), d_phi_hat);
        dm_p.add(static_cast<Number>(eps), w_test);
        dm_m.add(static_cast<Number>(-eps), w_test);

        VectorType r0_p, r1_p, r0_m, r1_m;
        eval_ips_res(r0_p, r1_p, ph_p, dm_p);
        eval_ips_res(r0_m, r1_m, ph_m, dm_m);

        r0_p -= r0_m;
        r0_p *= static_cast<Number>(0.5 / eps);
        r0_p -= j0;

        r1_p -= r1_m;
        r1_p *= static_cast<Number>(0.5 / eps);
        constraints_s.set_zero(r1_p);
        r1_p -= j1;

        double const err = std::sqrt(r0_p.norm_sqr() + r1_p.norm_sqr()) / std::max(j_ips_norm, 1.e-30);
        report.fd_rel_err_mode1_ips.push_back(err);
      }

      // Restore base pressure
      eval_ips_res(r0_b, r1_b, phi_hat_base, d_mid_base);
    }
  }

  // =========================================================================
  // 3. Mode 2 Jacobian FD check & decomposition into A_ss, M_A, S_visc,
  //    remaining fixed-geom fluid sensitivity, and ALE shape derivative
  // =========================================================================
  {
    if(report.fd_epsilons.empty())
      report.fd_epsilons = {1.e-2, 1.e-3, 1.e-4, 1.e-5, 1.e-6, 1.e-7};

    auto const eval_full_residual = [&](VectorType &       res_out,
                                        VectorType const & dm_in,
                                        bool const         move_mesh_now) {
      VectorType dm_res(dm_in);
      structure->pde_operator->resolve_step_constraints(dm_res, mid_time);
      if(move_mesh_now)
      {
        VectorType d_np_now;
        structure->time_integrator->compute_displacement_np_from_mid(d_np_now, dm_res);
        driver.move_fluid_mesh(d_np_now);
      }
      VectorType v_now;
      structure->time_integrator->compute_velocity_np_from_mid_displacement(v_now, dm_res);
      structure_to_fluid->update_data(v_now);

      struct ScopedProbeTightGuard
      {
        IncNS::TimeIntBDF<dim, Number> & ti;
        explicit ScopedProbeTightGuard(IncNS::TimeIntBDF<dim, Number> & ti_in) : ti(ti_in)
        {
          ti.set_jfnk_probe_mode(true, 1.e-11, 1.e-13, RelTolReference::RightHandSide, false);
        }
        ~ScopedProbeTightGuard()
        {
          ti.set_jfnk_probe_mode(false, 1.0);
        }
      };

      {
        ScopedProbeTightGuard tight_guard(*fluid->time_integrator);
        fluid->time_integrator->advance_one_timestep_partitioned_solve(
          false /* first_coupling_iteration */,
          true /* update_velocity */,
          true /* update_pressure */,
          false /* store_solution */);
      }

      std::vector<dealii::Tensor<1, dim, double>> fq;
      fluid->pde_operator->compute_interface_force(fq,
                                                   fluid->time_integrator->get_velocity_np(),
                                                   fluid->time_integrator->get_pressure_np(),
                                                   true,
                                                   true,
                                                   params.interface_force_continuity_penalty);
      VectorType f_s;
      structure->pde_operator->initialize_dof_vector(f_s);
      structure_to_fluid->integrate_transposed(f_s, q_idx_u, fq, constraints_s);
      f_s *= static_cast<Number>(1.0 - alpha_f);
      if(driver.get_traction_fluid_n().size() == f_s.size())
        f_s.add(static_cast<Number>(alpha_f), driver.get_traction_fluid_n());
      structure->pde_operator->set_fsi_interface_force(f_s);
      structure->pde_operator->evaluate_step_residual(
        res_out, dm_res, structure_const_vec, scaling_acc, scaling_vel, mid_time);
      constraints_s.set_zero(res_out);
    };

    // Temporarily tighten elasticity-based ALE mesh movement so that O(eps) mesh
    // perturbations in Full-ALE Taylor verification are not masked by coarse (1e-4)
    // ALE linear solver tolerances.
    auto ale_struct =
      std::dynamic_pointer_cast<Structure::DeformedMapping<dim, Number>>(fluid->ale_mapping);
    struct ScopedALETightGuard
    {
      std::shared_ptr<Structure::DeformedMapping<dim, Number>> ale;
      explicit ScopedALETightGuard(std::shared_ptr<Structure::DeformedMapping<dim, Number>> ale_in)
        : ale(ale_in)
      {
        if(ale.get() != nullptr)
          ale->get_pde_operator()->set_inexact_solver_mode(true, 1.e-12, true);
      }
      ~ScopedALETightGuard()
      {
        if(ale.get() != nullptr)
          ale->get_pde_operator()->set_inexact_solver_mode(false, 1.0);
      }
    };
    ScopedALETightGuard ale_tight_guard(ale_struct);

    // Re-establish clean base mesh & base residual
    driver.move_fluid_mesh(d_np_saved);
    VectorType r_base_fixed(d_mid_base);
    eval_full_residual(r_base_fixed, d_mid_base, false);
    structure->pde_operator->linearize_for_step(
      d_mid_base, scaling_acc, scaling_vel, mid_time, false);

    // Second-order one-sided Richardson directional derivative along +w_test:
    //   D_+ R(d)[w] = (4 R(d + h w) - R(d + 2h w) - 3 R(d)) / (2 h),  h = 5e-7.
    // Staying in the positive cone s > 0 avoids non-smooth upwind/Lax-Friedrichs
    // flux sign flips |(u - w_ALE) . n| = 0 on symmetry faces when comparing
    // against forward-difference JFNK probes (R(d + eps w) - R(d)) / eps.
    double const h_ref = 5.e-7;
    VectorType   dm_h1(d_mid_base), dm_h2(d_mid_base);
    dm_h1.add(static_cast<Number>(h_ref), w_test);
    dm_h2.add(static_cast<Number>(2.0 * h_ref), w_test);

    VectorType r1_fix(d_mid_base), r2_fix(d_mid_base);
    eval_full_residual(r1_fix, dm_h1, false);
    eval_full_residual(r2_fix, dm_h2, false);
    VectorType j_ref_fixed(r1_fix);
    j_ref_fixed *= static_cast<Number>(4.0);
    j_ref_fixed.add(static_cast<Number>(-1.0), r2_fix);
    j_ref_fixed.add(static_cast<Number>(-3.0), r_base_fixed);
    j_ref_fixed *= static_cast<Number>(0.5 / h_ref);

    VectorType r1_ale(d_mid_base), r2_ale(d_mid_base);
    eval_full_residual(r1_ale, dm_h1, true);
    eval_full_residual(r2_ale, dm_h2, true);
    driver.move_fluid_mesh(d_np_saved);
    VectorType j_ref_ale(r1_ale);
    j_ref_ale *= static_cast<Number>(4.0);
    j_ref_ale.add(static_cast<Number>(-1.0), r2_ale);
    j_ref_ale.add(static_cast<Number>(-3.0), r_base_fixed);
    j_ref_ale *= static_cast<Number>(0.5 / h_ref);

    // Forward-difference JFNK sweep against centered-FD reference
    for(double const eps : report.fd_epsilons)
    {
      VectorType dm_p(d_mid_base);
      dm_p.add(static_cast<Number>(eps), w_test);

      VectorType r_p_fix(d_mid_base);
      eval_full_residual(r_p_fix, dm_p, false);
      r_p_fix -= r_base_fixed;
      r_p_fix *= static_cast<Number>(1.0 / eps);
      r_p_fix -= j_ref_fixed;
      report.fd_rel_err_mode2_fixed_geom.push_back(
        static_cast<double>(r_p_fix.l2_norm()) /
        std::max<double>(j_ref_fixed.l2_norm(), 1.e-30));

      VectorType r_p_ale(d_mid_base);
      eval_full_residual(r_p_ale, dm_p, true);
      driver.move_fluid_mesh(d_np_saved);
      r_p_ale -= r_base_fixed;
      r_p_ale *= static_cast<Number>(1.0 / eps);
      r_p_ale -= j_ref_ale;
      report.fd_rel_err_mode2_full_ale.push_back(
        static_cast<double>(r_p_ale.l2_norm()) /
        std::max<double>(j_ref_ale.l2_norm(), 1.e-30));
    }

    // Operator sensitivity decomposition on w_test
    structure->pde_operator->linearize_for_step(
      d_mid_base, scaling_acc, scaling_vel, mid_time, false);
    VectorType ass_w(w_test), ma_w(w_test), svisc_w(w_test);
    ass_w   = 0.0;
    ma_w    = 0.0;
    svisc_w = 0.0;
    structure->pde_operator->apply_step_tangent(ass_w, w_test);
    exact_am_op.apply_added_mass_add(ma_w, w_test);
    exact_am_op.apply_viscous_impedance_add(svisc_w, w_test);
    constraints_s.set_zero(ass_w);
    constraints_s.set_zero(ma_w);
    constraints_s.set_zero(svisc_w);

    VectorType omitted_fixed(j_ref_fixed);
    omitted_fixed -= ass_w;
    omitted_fixed -= ma_w;
    omitted_fixed -= svisc_w;

    VectorType omitted_ale(j_ref_ale);
    omitted_ale -= j_ref_fixed;

    report.norm_A_ss_w                    = ass_w.l2_norm();
    report.norm_M_A_w                     = ma_w.l2_norm();
    report.norm_S_visc_w                  = svisc_w.l2_norm();
    report.norm_omitted_visc_conv_fixed_w = omitted_fixed.l2_norm();
    report.norm_omitted_ale_shape_deriv_w = omitted_ale.l2_norm();

    // Restore base fluid state cleanly (ALE tolerances restore via ScopedALETightGuard)
    driver.move_fluid_mesh(d_np_saved);
    eval_full_residual(r_base_fixed, d_mid_base, false);
  }

  // =========================================================================
  // 4. Exact generalized eigenvalue spectrum M_A v = lambda A_ss v
  //    and transient modal excitation analysis
  // =========================================================================
  if(compute_full_spectrum)
  {
    dealii::types::global_dof_index const n_total_dofs =
      structure->pde_operator->get_number_of_dofs();

    if(n_total_dofs <= max_spectrum_dofs)
    {
      structure->pde_operator->linearize_for_step(
        d_mid_base, scaling_acc, scaling_vel, mid_time, false);
      exact_am_op.update(1, true);

      // Identify globally unconstrained solid DoF indices across MPI ranks.
      std::vector<unsigned int> local_is_free(n_total_dofs, 0u);
      auto const                owned = d_mid_base.locally_owned_elements();
      for(auto const idx : owned)
      {
        if(not constraints_s.is_constrained(idx))
          local_is_free[idx] = 1u;
      }

      std::vector<unsigned int> global_is_free(n_total_dofs, 0u);
      MPI_Allreduce(local_is_free.data(),
                    global_is_free.data(),
                    static_cast<int>(n_total_dofs),
                    MPI_UNSIGNED,
                    MPI_SUM,
                    mpi_comm);

      std::vector<dealii::types::global_dof_index> free_dofs;
      for(dealii::types::global_dof_index i = 0; i < n_total_dofs; ++i)
      {
        if(global_is_free[i] > 0u)
          free_dofs.push_back(i);
      }

      unsigned int const n_free = static_cast<unsigned int>(free_dofs.size());
      report.n_free_structure_dofs = n_free;

      if(n_free > 0)
      {
        // Evaluate initial Newton residual / Krylov right-hand side r_0 at the
        // start-of-step displacement prediction d_{init,n+1} of this time step.
        // Use the actual initial Newton/Krylov wall residual r_0 captured during the
        // physical time-step solve (before post_solve() shifts step history).
        VectorType r0_step;
        structure->pde_operator->initialize_dof_vector(r0_step);
        if(VectorType const * r0_ptr = driver.get_last_initial_wall_residual();
           r0_ptr != nullptr and r0_ptr->size() == r0_step.size())
        {
          r0_step = *r0_ptr;
          constraints_s.set_zero(r0_step);
        }

        dealii::FullMatrix<double> raw_MA(n_free, n_free);
        dealii::FullMatrix<double> raw_Ass(n_free, n_free);

        VectorType e_j, col_ass, col_ma;
        structure->pde_operator->initialize_dof_vector(e_j);
        structure->pde_operator->initialize_dof_vector(col_ass);
        structure->pde_operator->initialize_dof_vector(col_ma);

        std::vector<double> d_transient_free(n_free, 0.0);
        std::vector<double> r0_free(n_free, 0.0);
        for(unsigned int k = 0; k < n_free; ++k)
        {
          double local_val = 0.0;
          double local_r0  = 0.0;
          if(owned.is_element(free_dofs[k]))
          {
            local_val = static_cast<double>(d_np_saved[free_dofs[k]]);
            local_r0  = static_cast<double>(r0_step[free_dofs[k]]);
          }
          d_transient_free[k] = dealii::Utilities::MPI::sum(local_val, mpi_comm);
          r0_free[k]          = dealii::Utilities::MPI::sum(local_r0, mpi_comm);
        }

        for(unsigned int j = 0; j < n_free; ++j)
        {
          e_j = 0.0;
          if(owned.is_element(free_dofs[j]))
            e_j[free_dofs[j]] = static_cast<Number>(1.0);
          e_j.compress(dealii::VectorOperation::insert);
          constraints_s.distribute(e_j);

          col_ass = 0.0;
          structure->pde_operator->apply_step_tangent(col_ass, e_j);
          constraints_s.set_zero(col_ass);

          col_ma = 0.0;
          exact_am_op.apply_added_mass_add(col_ma, e_j);
          constraints_s.set_zero(col_ma);

          std::vector<double> loc_ass(n_free, 0.0), loc_ma(n_free, 0.0);
          std::vector<double> glb_ass(n_free, 0.0), glb_ma(n_free, 0.0);
          for(unsigned int i = 0; i < n_free; ++i)
          {
            if(owned.is_element(free_dofs[i]))
            {
              loc_ass[i] = static_cast<double>(col_ass[free_dofs[i]]);
              loc_ma[i]  = static_cast<double>(col_ma[free_dofs[i]]);
            }
          }
          MPI_Allreduce(loc_ass.data(), glb_ass.data(), int(n_free), MPI_DOUBLE, MPI_SUM, mpi_comm);
          MPI_Allreduce(loc_ma.data(), glb_ma.data(), int(n_free), MPI_DOUBLE, MPI_SUM, mpi_comm);

          for(unsigned int i = 0; i < n_free; ++i)
          {
            raw_Ass(i, j) = glb_ass[i];
            raw_MA(i, j)  = glb_ma[i];
          }
        }

        // Retain strictly active physical DoFs (excluding any MatrixFree-zeroed constrained DoFs).
        double max_diag = 0.0;
        for(unsigned int i = 0; i < n_free; ++i)
          max_diag = std::max(max_diag, raw_Ass(i, i));

        std::vector<unsigned int> active;
        for(unsigned int i = 0; i < n_free; ++i)
        {
          if(raw_Ass(i, i) > 1.e-13 * std::max(max_diag, 1.e-30))
            active.push_back(i);
        }

        unsigned int const n_act     = static_cast<unsigned int>(active.size());
        report.n_free_structure_dofs = n_act;

        if(n_act > 0)
        {
          auto const jacobi_sym = [](dealii::FullMatrix<double> & sym,
                                     dealii::FullMatrix<double> & evecs) {
            unsigned int const n = sym.m();
            evecs.reinit(n, n);
            for(unsigned int i = 0; i < n; ++i)
              evecs(i, i) = 1.0;

            double frob_sq = 0.0;
            for(unsigned int i = 0; i < n; ++i)
              for(unsigned int j = 0; j < n; ++j)
                frob_sq += sym(i, j) * sym(i, j);
            double const tol = 1.e-13 * std::max(std::sqrt(frob_sq), 1.e-30);

            for(unsigned int sweep = 0; sweep < 80; ++sweep)
            {
              double max_off = 0.0;
              for(unsigned int p = 0; p < n; ++p)
                for(unsigned int q = p + 1; q < n; ++q)
                  max_off = std::max(max_off, std::abs(sym(p, q)));
              if(max_off <= tol)
                break;

              double const thresh = (sweep < 4) ? (0.2 * max_off) : 0.0;
              for(unsigned int p = 0; p < n; ++p)
              {
                for(unsigned int q = p + 1; q < n; ++q)
                {
                  double const apq = sym(p, q);
                  if(std::abs(apq) <= std::max(thresh, tol))
                    continue;
                  double const app = sym(p, p);
                  double const aqq = sym(q, q);
                  double const tau = (aqq - app) / (2.0 * apq);
                  double const t =
                    (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau))) :
                                   (-1.0 / (-tau + std::hypot(1.0, tau)));
                  double const cs = 1.0 / std::hypot(1.0, t);
                  double const sn = t * cs;

                  sym(p, p) = app - t * apq;
                  sym(q, q) = aqq + t * apq;
                  sym(p, q) = 0.0;
                  sym(q, p) = 0.0;

                  for(unsigned int r = 0; r < n; ++r)
                  {
                    if(r != p and r != q)
                    {
                      double const srp = sym(r, p);
                      double const srq = sym(r, q);
                      sym(r, p)        = cs * srp - sn * srq;
                      sym(p, r)        = sym(r, p);
                      sym(r, q)        = sn * srp + cs * srq;
                      sym(q, r)        = sym(r, q);
                    }
                    double const vrp = evecs(r, p);
                    double const vrq = evecs(r, q);
                    evecs(r, p)      = cs * vrp - sn * vrq;
                    evecs(r, q)      = sn * vrp + cs * vrq;
                  }
                }
              }
            }
          };

          double const scale_A = std::max(max_diag, 1.e-30);

          dealii::FullMatrix<double> A_tilde(n_act, n_act);
          dealii::FullMatrix<double> M_tilde(n_act, n_act);
          for(unsigned int i = 0; i < n_act; ++i)
          {
            unsigned int const ri = active[i];
            for(unsigned int j = 0; j < n_act; ++j)
            {
              unsigned int const rj = active[j];
              double const       aij = 0.5 * (raw_Ass(ri, rj) + raw_Ass(rj, ri)) / scale_A;
              double const       mij = 0.5 * (raw_MA(ri, rj) + raw_MA(rj, ri)) / scale_A;
              A_tilde(i, j)          = std::isfinite(aij) ? aij : 0.0;
              M_tilde(i, j)          = std::isfinite(mij) ? mij : 0.0;
            }
          }

          // Diagonalize A_tilde = U_A * diag(mu_A) * U_A^T and retain strictly SPD subspace.
          dealii::FullMatrix<double> A_work(A_tilde), U_A;
          jacobi_sym(A_work, U_A);

          double max_mu = 0.0;
          for(unsigned int i = 0; i < n_act; ++i)
            max_mu = std::max(max_mu, A_work(i, i));

          std::vector<unsigned int> spd_cols;
          for(unsigned int i = 0; i < n_act; ++i)
            if(A_work(i, i) > 1.e-12 * std::max(max_mu, 1.e-30))
              spd_cols.push_back(i);

          unsigned int const n_spd     = static_cast<unsigned int>(spd_cols.size());
          report.n_free_structure_dofs = n_spd;

          if(n_spd > 0)
          {
            // B_mat(:, a) = U_A(:, spd_cols[a]) / sqrt(mu_a), so B_mat^T A_tilde B_mat = I.
            dealii::FullMatrix<double> B_mat(n_act, n_spd);
            dealii::FullMatrix<double> S_half(n_act, n_spd);
            for(unsigned int a = 0; a < n_spd; ++a)
            {
              unsigned int const col    = spd_cols[a];
              double const       rt_mu  = std::sqrt(A_work(col, col));
              double const       inv_rt = 1.0 / rt_mu;
              for(unsigned int r = 0; r < n_act; ++r)
              {
                B_mat(r, a)  = U_A(r, col) * inv_rt;
                S_half(r, a) = U_A(r, col) * rt_mu;
              }
            }

            // Form C = B_mat^T * M_tilde * B_mat (n_spd x n_spd symmetric).
            dealii::FullMatrix<double> MB(n_act, n_spd);
            for(unsigned int r = 0; r < n_act; ++r)
              for(unsigned int a = 0; a < n_spd; ++a)
              {
                double sum = 0.0;
                for(unsigned int k = 0; k < n_act; ++k)
                  sum += M_tilde(r, k) * B_mat(k, a);
                MB(r, a) = sum;
              }

            dealii::FullMatrix<double> C(n_spd, n_spd);
            for(unsigned int a = 0; a < n_spd; ++a)
              for(unsigned int b = a; b < n_spd; ++b)
              {
                double sum = 0.0;
                for(unsigned int r = 0; r < n_act; ++r)
                  sum += B_mat(r, a) * MB(r, b);
                C(a, b) = sum;
                C(b, a) = sum;
              }

            dealii::FullMatrix<double> Q;
            jacobi_sym(C, Q);

            // y_a = (S_half^T * d_act)_a so that A_ss-orthonormal mode amplitude is sqrt(scale_A) * (q_k . y).
            // z_a = (B_mat^T * r0_act)_a so that A_ss-orthonormal Krylov RHS dual projection is (q_k . z) / sqrt(scale_A).
            std::vector<double> y_vec(n_spd, 0.0);
            std::vector<double> z_vec(n_spd, 0.0);
            for(unsigned int a = 0; a < n_spd; ++a)
            {
              double sum_y = 0.0;
              double sum_z = 0.0;
              for(unsigned int r = 0; r < n_act; ++r)
              {
                sum_y += S_half(r, a) * d_transient_free[active[r]];
                sum_z += B_mat(r, a) * r0_free[active[r]];
              }
              y_vec[a] = sum_y;
              z_vec[a] = sum_z;
            }

            struct ModeInfo
            {
              double lambda;
              double e_struct;
              double e_am;
              double e_rhs_dual;
              double e_rhs_am;
            };
            std::vector<ModeInfo> modes(n_spd);
            double                total_e_struct   = 0.0;
            double                total_e_am       = 0.0;
            double                total_e_rhs_dual = 0.0;
            double                total_e_rhs_am   = 0.0;

            for(unsigned int k = 0; k < n_spd; ++k)
            {
              double const lam = (std::isfinite(C(k, k)) and C(k, k) > 0.0) ? C(k, k) : 0.0;
              double       qy  = 0.0;
              double       qz  = 0.0;
              for(unsigned int a = 0; a < n_spd; ++a)
              {
                qy += Q(a, k) * y_vec[a];
                qz += Q(a, k) * z_vec[a];
              }
              double const es  = 0.5 * scale_A * qy * qy;
              double const ea  = lam * es;
              double const erd = 0.5 * (qz * qz) / scale_A;
              double const era = lam * erd;
              modes[k]         = {lam, es, ea, erd, era};
              total_e_struct += es;
              total_e_am += ea;
              total_e_rhs_dual += erd;
              total_e_rhs_am += era;
            }

            std::sort(modes.begin(), modes.end(), [](ModeInfo const & a, ModeInfo const & b) {
              return a.lambda > b.lambda;
            });

            report.generalized_eigenvalues_desc.resize(n_spd);
            report.modal_struct_energy_fraction.resize(n_spd);
            report.modal_added_mass_energy_fraction.resize(n_spd);
            report.modal_rhs_dual_energy_fraction.resize(n_spd);
            report.modal_rhs_am_amplified_fraction.resize(n_spd);

            for(unsigned int k = 0; k < n_spd; ++k)
            {
              report.generalized_eigenvalues_desc[k] = modes[k].lambda;
              report.modal_struct_energy_fraction[k] =
                (total_e_struct > 1.e-30) ? (modes[k].e_struct / total_e_struct) : 0.0;
              report.modal_added_mass_energy_fraction[k] =
                (total_e_am > 1.e-30) ? (modes[k].e_am / total_e_am) : 0.0;
              report.modal_rhs_dual_energy_fraction[k] =
                (total_e_rhs_dual > 1.e-30) ? (modes[k].e_rhs_dual / total_e_rhs_dual) : 0.0;
              report.modal_rhs_am_amplified_fraction[k] =
                (total_e_rhs_am > 1.e-30) ? (modes[k].e_rhs_am / total_e_rhs_am) : 0.0;
            }
          }
        }
      }
    }
  }

  structure_to_fluid->update_data(v_np_saved);
  return report;
}

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_FSI_OPERATOR_DIAGNOSTICS_H_ */
