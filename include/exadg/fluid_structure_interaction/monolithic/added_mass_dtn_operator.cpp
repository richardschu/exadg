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

// C/C++
#include <algorithm>
#include <cmath>

// deal.II
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/numerics/vector_tools.h>

// ExaDG
#include <exadg/fluid_structure_interaction/monolithic/added_mass_dtn_operator.h>
#include <exadg/matrix_free/integrators_mixed.h>

namespace ExaDG
{
namespace FSI
{
template<int dim, typename Number>
AddedMassDtNOperator<dim, Number>::AddedMassDtNOperator(Parameters const & parameters_in,
                                                        MPI_Comm const &   comm_in)
  : parameters(parameters_in), mpi_comm(comm_in)
{
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::setup(
  std::shared_ptr<SolverFluid<dim, Number>>          fluid_in,
  std::shared_ptr<SolverStructure<dim, Number>>      structure_in,
  std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid_in)
{
  fluid              = fluid_in;
  structure          = structure_in;
  structure_to_fluid = structure_to_fluid_in;

  if(parameters.schur_preconditioner_type == SchurPreconditionerType::AddedMassDtN)
  {
    auto const & fluid_op    = *fluid->pde_operator;
    auto const & fluid_param = fluid_op.get_parameters();

    Poisson::LaplaceOperatorData<0, dim> laplace_data;
    laplace_data.dof_index                 = fluid_op.get_dof_index_pressure();
    laplace_data.quad_index                = fluid_op.get_quad_index_pressure();
    laplace_data.operator_is_singular      = fluid_op.is_pressure_level_undefined();
    laplace_data.bc                        = fluid_op.get_boundary_descriptor_laplace();
    laplace_data.use_cell_based_face_loops = fluid_param.use_cell_based_face_loops;
    laplace_data.implement_block_diagonal_preconditioner_matrix_free =
      fluid_param.implement_block_diagonal_preconditioner_matrix_free;
    laplace_data.kernel_data.IP_factor = fluid_param.IP_factor_pressure;

    laplace_operator.initialize(fluid_op.get_matrix_free(),
                                fluid_op.get_constraint_p(),
                                laplace_data,
                                true /* assemble_matrix */);

    MultigridData mg_data =
      (fluid_param.temporal_discretization == IncNS::TemporalDiscretization::BDFCoupledSolution) ?
        fluid_param.multigrid_data_pressure_block :
        fluid_param.multigrid_data_pressure_poisson;

    if(mg_data.involves_h_transfer() and not fluid_param.involves_h_multigrid())
    {
      if(mg_data.involves_c_transfer() and mg_data.involves_p_transfer())
        mg_data.type = MultigridType::cpMG;
      else if(mg_data.involves_c_transfer())
        mg_data.type = MultigridType::cMG;
      else
        mg_data.type = MultigridType::pMG;
    }

    multigrid_preconditioner =
      std::make_shared<Poisson::MultigridPreconditioner<dim, Number, 1>>(mpi_comm);

    std::map<dealii::types::boundary_id, std::shared_ptr<dealii::Function<dim>>>
      dirichlet_boundary_conditions = laplace_data.bc->dirichlet_bc;
    std::map<dealii::types::boundary_id, dealii::ComponentMask> dirichlet_bc_component_mask;

    multigrid_preconditioner->initialize(mg_data,
                                         fluid_op.get_grid(),
                                         fluid_op.get_multigrid_mappings(),
                                         fluid_op.get_dof_handler_p().get_fe(),
                                         laplace_data,
                                         fluid_param.ale_formulation,
                                         dirichlet_boundary_conditions,
                                         dirichlet_bc_component_mask);
  }

  is_initialized    = false;
  last_rebuild_step = 0;
}

template<int dim, typename Number>
bool
AddedMassDtNOperator<dim, Number>::update(unsigned int const time_step_number,
                                          bool const         mesh_moved)
{
  auto const & fluid_param = fluid->pde_operator->get_parameters();

  time_step_size     = fluid->time_integrator->get_time_step_size();
  bdf_gamma0         = fluid->time_integrator->get_bdf_gamma0();
  double const beta  = structure->time_integrator->get_beta();
  double const gamma = structure->time_integrator->get_gamma();
  double const rho_f = fluid_param.density;

  added_mass_scaling    = (rho_f * bdf_gamma0 * gamma) / (beta * time_step_size * time_step_size);
  velocity_time_scaling = gamma / (beta * time_step_size);

  bool rebuild_now = not is_initialized;

  if(parameters.schur_preconditioner_type == SchurPreconditionerType::AddedMassDtN)
  {
    if(parameters.added_mass_variant == AddedMassVariant::ExactPoisson or
       parameters.added_mass_variant == AddedMassVariant::MultigridVcycle)
    {
      rebuild_now = rebuild_now or mesh_moved;
    }
    else if(parameters.added_mass_variant == AddedMassVariant::FrozenMesh or
            parameters.added_mass_variant == AddedMassVariant::LowRankWoodbury)
    {
      bool const stride_trigger =
        (time_step_number != last_rebuild_step) and
        ((time_step_number == 0) or
         ((time_step_number - 1) % parameters.added_mass_update_every_time_steps == 0));
      rebuild_now = rebuild_now or stride_trigger;
    }
  }
  else if(parameters.schur_preconditioner_type == SchurPreconditionerType::LocalRobin)
  {
    rebuild_now = rebuild_now or mesh_moved;
  }

  if(rebuild_now)
  {
    if(parameters.schur_preconditioner_type == SchurPreconditionerType::AddedMassDtN)
    {
      laplace_operator.update_penalty_parameter();
      multigrid_preconditioner->update();
    }
    ++n_operator_rebuilds;

    interface_measure = compute_interface_measure();
    // When RobinParameterScale is left at 0, use the Badia-Nobile-Vergara
    // scaling ~ 0.02 * |Gamma_FSI|^{1/(dim-1)}.
    characteristic_length =
      (parameters.robin_parameter_scale > 0.0) ?
        parameters.robin_parameter_scale :
        0.02 * std::pow(std::max(interface_measure, 1.e-16), 1.0 / double(std::max(1, dim - 1)));

    is_initialized    = true;
    last_rebuild_step = time_step_number;
  }

  if(parameters.schur_preconditioner_type == SchurPreconditionerType::AddedMassDtN and
     parameters.include_outlet_impedance_in_preconditioner)
  {
    auto const & port_ops = fluid->pde_operator->get_reduced_order_port_operators();
    if(port_ops.has_implicit_coupling())
    {
      port_ops.prepare_homogeneous_ppe_impedance(
        laplace_operator, time_step_size / bdf_gamma0, M_WK_dtn);
      port_core_dirty_dtn = true;
      if(rebuild_now)
        port_basis_dirty_dtn = true;
    }
  }

  return rebuild_now;
}

template<int dim, typename Number>
typename AddedMassDtNOperator<dim, Number>::SavedInterfaceArrays
AddedMassDtNOperator<dim, Number>::save_fluid_interface_data() const
{
  SavedInterfaceArrays saved;
  auto                 container = fluid->pde_operator->get_container_interface_data();
  for(unsigned int const q_idx : container->get_quad_indices())
  {
    saved.emplace_back(q_idx, container->get_array_solution(q_idx));
  }
  return saved;
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::restore_fluid_interface_data(
  SavedInterfaceArrays const & saved) const
{
  auto container = fluid->pde_operator->get_container_interface_data();
  for(auto const & entry : saved)
  {
    container->get_array_solution(entry.first) = entry.second;
  }
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::evaluate_structure_on_fluid_interface(
  VectorType const & src) const
{
  VectorType src_constrained;
  structure->pde_operator->initialize_dof_vector(src_constrained);
  src_constrained.copy_locally_owned_data_from(src);
  structure->pde_operator->get_affine_constraints().distribute(src_constrained);
  structure_to_fluid->update_data(src_constrained);
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::apply_normal_projection_to_pressure(VectorType & dst_p) const
{
  auto const & fluid_op    = *fluid->pde_operator;
  auto const & matrix_free = fluid_op.get_matrix_free();
  auto         container   = fluid->pde_operator->get_container_interface_data();

  unsigned int const dof_index_p  = fluid_op.get_dof_index_pressure();
  unsigned int const quad_index_u = fluid_op.get_quad_index_velocity_standard();

  fluid_op.initialize_vector_pressure(dst_p);
  dst_p = 0.0;

  auto const & g_array = container->get_array_solution(quad_index_u);

  FaceIntegratorMixed<dim, 1, Number> integrator_p_mixed(matrix_free,
                                                         true,
                                                         dof_index_p,
                                                         quad_index_u);

  for(unsigned int face = matrix_free.n_inner_face_batches();
      face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
      ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    IncNS::BoundaryTypeU const       boundary_type =
      fluid_op.get_boundary_descriptor()->velocity->get_boundary_type(boundary_id);

    if(boundary_type != IncNS::BoundaryTypeU::DirichletCached)
      continue;

    integrator_p_mixed.reinit(face);
    FaceIntegrator<dim, 1, Number> & integrator_p = integrator_p_mixed.get();
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_p.n_q_points; ++q)
    {
      dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> g_q;
      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        dealii::types::global_dof_index const idx =
          container->get_vector_index(quad_index_u, face, q, v);
        for(unsigned int d = 0; d < dim; ++d)
          g_q[d][v] = static_cast<Number>(g_array[idx][d]);
      }

      dealii::VectorizedArray<Number> const g_dot_n = g_q * integrator_p.normal_vector(q);
      integrator_p.submit_value(g_dot_n, q);
    }

    integrator_p.integrate_scatter(dealii::EvaluationFlags::values, dst_p);
  }

  dst_p.compress(dealii::VectorOperation::add);
  fluid_op.get_constraint_p().set_zero(dst_p);

  if(laplace_operator.operator_is_singular())
    dealii::VectorTools::subtract_mean_value(dst_p);
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::apply_inverse_pressure_laplace(VectorType &       dst_p,
                                                                  VectorType const & src_p) const
{
  auto const apply_raw_inv_lp = [&](VectorType & out_p, VectorType const & in_p) {
    out_p.reinit(in_p);

    if(parameters.added_mass_variant == AddedMassVariant::ExactPoisson)
    {
      double const src_norm = in_p.l2_norm();
      if(src_norm < 1.e-20)
      {
        out_p = 0.0;
        return;
      }

      // Multigrid V-cycles run in single precision (FLT_MIN ~ 1.17e-38), so keep the
      // absolute tolerance safely above single-precision underflow while allowing 14
      // digits of relative reduction for physical vectors.
      double const             abs_tol = std::max(1.e-20, 1.e-14 * src_norm);
      dealii::ReductionControl solver_control(
        1000, abs_tol, parameters.added_mass_poisson_rel_tol);
      dealii::SolverCG<VectorType> solver(solver_control);
      try
      {
        solver.solve(laplace_operator, out_p, in_p, *multigrid_preconditioner);
      }
      catch(dealii::SolverControl::NoConvergence const &)
      {
        // Keep the current CG iterate as approximate DtN action.
      }
      n_pressure_vcycles += solver_control.last_step();
    }
    else
    {
      multigrid_preconditioner->vmult(out_p, in_p);
      if(parameters.added_mass_vcycles > 1)
      {
        VectorType residual_p(in_p);
        VectorType correction_p(in_p);
        for(unsigned int cycle = 1; cycle < parameters.added_mass_vcycles; ++cycle)
        {
          laplace_operator.vmult(residual_p, out_p);
          residual_p.sadd(-1.0, 1.0, in_p);
          multigrid_preconditioner->vmult(correction_p, residual_p);
          out_p += correction_p;
        }
      }
      n_pressure_vcycles += parameters.added_mass_vcycles;
    }

    if(laplace_operator.operator_is_singular())
      dealii::VectorTools::subtract_mean_value(out_p);
  };

  apply_raw_inv_lp(dst_p, src_p);

  auto const & port_ops = fluid->pde_operator->get_reduced_order_port_operators();
  if(parameters.include_outlet_impedance_in_preconditioner and port_ops.has_implicit_coupling())
  {
    // Solve the cached harmonic port basis Psi = L_p^{-1} L_bc with tight CG once
    // per DtN geometry rebuild (counting V-cycles in n_pressure_vcycles) so that
    // I_M + M_WK * C_p^T Psi stays strictly positive without 1-V-cycle cancellation
    // at high port impedance.
    auto const solve_exact_port_lift = [&](VectorType & out_p, VectorType const & in_p) {
      out_p.reinit(in_p);
      VectorType rhs_k(in_p);
      if(laplace_operator.operator_is_singular())
        dealii::VectorTools::subtract_mean_value(rhs_k);

      double const src_norm = rhs_k.l2_norm();
      if(src_norm < 1.e-24)
      {
        out_p = 0.0;
        return;
      }

      double const             abs_tol = std::max(1.e-22, 1.e-13 * src_norm);
      dealii::ReductionControl solver_control(1000, abs_tol, 1.e-11);
      dealii::SolverCG<VectorType> solver(solver_control);
      try
      {
        solver.solve(laplace_operator, out_p, rhs_k, *multigrid_preconditioner);
      }
      catch(dealii::SolverControl::NoConvergence const &)
      {
      }
      n_pressure_vcycles += solver_control.last_step();

      if(laplace_operator.operator_is_singular())
        dealii::VectorTools::subtract_mean_value(out_p);
    };

    port_ops.apply_approximate_ppe_woodbury_correction(dst_p,
                                                       laplace_operator,
                                                       solve_exact_port_lift,
                                                       M_WK_dtn,
                                                       psi_port_dtn,
                                                       port_woodbury_core_dtn,
                                                       port_basis_dirty_dtn,
                                                       port_core_dirty_dtn);
  }
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::apply_transposed_normal_projection_to_structure(
  VectorType &       dst_s,
  VectorType const & src_p) const
{
  auto const & fluid_op    = *fluid->pde_operator;
  auto const & matrix_free = fluid_op.get_matrix_free();
  auto         container   = fluid->pde_operator->get_container_interface_data();

  unsigned int const dof_index_p  = fluid_op.get_dof_index_pressure();
  unsigned int const quad_index_u = fluid_op.get_quad_index_velocity_standard();

  std::vector<dealii::Tensor<1, dim, double>> force_points(
    container->get_array_q_points(quad_index_u).size(), dealii::Tensor<1, dim, double>());

  src_p.update_ghost_values();

  FaceIntegratorMixed<dim, 1, Number> integrator_p_mixed(matrix_free,
                                                         true,
                                                         dof_index_p,
                                                         quad_index_u);

  for(unsigned int face = matrix_free.n_inner_face_batches();
      face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
      ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    IncNS::BoundaryTypeU const       boundary_type =
      fluid_op.get_boundary_descriptor()->velocity->get_boundary_type(boundary_id);

    if(boundary_type != IncNS::BoundaryTypeU::DirichletCached)
      continue;

    integrator_p_mixed.reinit(face);
    FaceIntegrator<dim, 1, Number> & integrator_p = integrator_p_mixed.get();
    integrator_p.gather_evaluate(src_p, dealii::EvaluationFlags::values);

    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_p.n_q_points; ++q)
    {
      auto const p_val  = integrator_p.get_value(q);
      auto const normal = integrator_p.normal_vector(q);
      auto const JxW    = integrator_p.JxW(q);

      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        dealii::types::global_dof_index const idx =
          container->get_vector_index(quad_index_u, face, q, v);
        double const weighted_p = static_cast<double>(p_val[v] * JxW[v]);
        for(unsigned int d = 0; d < dim; ++d)
          force_points[idx][d] = weighted_p * static_cast<double>(normal[d][v]);
      }
    }
  }

  src_p.zero_out_ghost_values();

  structure->pde_operator->initialize_dof_vector(dst_s);
  structure_to_fluid->integrate_transposed(dst_s,
                                           quad_index_u,
                                           force_points,
                                           structure->pde_operator->get_affine_constraints());
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::apply_unit_added_mass(VectorType &       dst,
                                                         VectorType const & src) const
{
  SavedInterfaceArrays const saved = save_fluid_interface_data();

  evaluate_structure_on_fluid_interface(src);

  VectorType rhs_p, sol_p;
  apply_normal_projection_to_pressure(rhs_p);
  apply_inverse_pressure_laplace(sol_p, rhs_p);
  apply_transposed_normal_projection_to_structure(dst, sol_p);

  restore_fluid_interface_data(saved);
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::apply_added_mass_add(VectorType &       dst,
                                                        VectorType const & src) const
{
  apply_added_mass_and_viscous_add(dst, src, false /* include_viscous */);
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::apply_added_mass_and_viscous_add(VectorType &       dst,
                                                                    VectorType const & src,
                                                                    bool const include_viscous) const
{
  auto const & fluid_op    = *fluid->pde_operator;
  auto const & fluid_param = fluid_op.get_parameters();
  bool const   has_viscous = include_viscous and fluid_param.viscous_problem();

  SavedInterfaceArrays const saved = save_fluid_interface_data();
  evaluate_structure_on_fluid_interface(src);

  VectorType rhs_p, sol_p, tmp_am;
  apply_normal_projection_to_pressure(rhs_p);
  apply_inverse_pressure_laplace(sol_p, rhs_p);
  apply_transposed_normal_projection_to_structure(tmp_am, sol_p);
  dst.add(static_cast<Number>(added_mass_scaling), tmp_am);

  if(has_viscous)
  {
    auto const &       matrix_free  = fluid_op.get_matrix_free();
    auto               container    = fluid->pde_operator->get_container_interface_data();
    unsigned int const dof_index_u  = fluid_op.get_dof_index_velocity();
    unsigned int const quad_index_u = fluid_op.get_quad_index_velocity_standard();
    auto const &       g_array      = container->get_array_solution(quad_index_u);

    std::vector<dealii::Tensor<1, dim, double>> force_points(
      container->get_array_q_points(quad_index_u).size(), dealii::Tensor<1, dim, double>());

    FaceIntegratorMixed<dim, dim, Number> integrator_u_mixed(matrix_free,
                                                             true,
                                                             dof_index_u,
                                                             quad_index_u);
    double const                     rho_f          = fluid_param.density;
    double const                     gamma0_over_dt = bdf_gamma0 / time_step_size;

    for(unsigned int face = matrix_free.n_inner_face_batches();
        face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
        ++face)
    {
      dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
      if(fluid_op.get_boundary_descriptor()->velocity->get_boundary_type(boundary_id) !=
         IncNS::BoundaryTypeU::DirichletCached)
        continue;

      integrator_u_mixed.reinit(face);
      FaceIntegrator<dim, dim, Number> & integrator_u = integrator_u_mixed.get();
      unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

      for(unsigned int q = 0; q < integrator_u.n_q_points; ++q)
      {
        auto const JxW       = integrator_u.JxW(q);
        auto const viscosity = fluid_op.get_viscosity_boundary_face(face, q);

        for(unsigned int v = 0; v < n_filled_lanes; ++v)
        {
          double const nu_qv   = std::max(0.0, static_cast<double>(viscosity[v]));
          double const alpha_q = rho_f * std::sqrt(nu_qv * gamma0_over_dt);
          double const weight  = velocity_time_scaling * alpha_q * static_cast<double>(JxW[v]);
          dealii::types::global_dof_index const idx =
            container->get_vector_index(quad_index_u, face, q, v);
          for(unsigned int d = 0; d < dim; ++d)
            force_points[idx][d] = weight * g_array[idx][d];
        }
      }
    }

    VectorType tmp_visc;
    structure->pde_operator->initialize_dof_vector(tmp_visc);
    structure_to_fluid->integrate_transposed(tmp_visc,
                                             quad_index_u,
                                             force_points,
                                             structure->pde_operator->get_affine_constraints());
    dst.add(1.0, tmp_visc);
  }

  restore_fluid_interface_data(saved);
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::apply_local_interface_mass_add(
  VectorType &       dst_s,
  VectorType const & src_s,
  double const       inertial_weight,
  bool const         add_viscous_weight) const
{
  auto const & fluid_op    = *fluid->pde_operator;
  auto const & fluid_param = fluid_op.get_parameters();
  auto const & matrix_free = fluid_op.get_matrix_free();
  auto         container   = fluid->pde_operator->get_container_interface_data();

  bool const has_viscous = add_viscous_weight and fluid_param.viscous_problem();
  if(inertial_weight == 0.0 and not has_viscous)
    return;

  SavedInterfaceArrays const saved = save_fluid_interface_data();
  evaluate_structure_on_fluid_interface(src_s);

  unsigned int const dof_index_u  = fluid_op.get_dof_index_velocity();
  unsigned int const quad_index_u = fluid_op.get_quad_index_velocity_standard();

  auto const & g_array = container->get_array_solution(quad_index_u);

  std::vector<dealii::Tensor<1, dim, double>> force_points(
    container->get_array_q_points(quad_index_u).size(), dealii::Tensor<1, dim, double>());

  FaceIntegratorMixed<dim, dim, Number> integrator_u_mixed(matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           quad_index_u);

  double const rho_f          = fluid_param.density;
  double const gamma0_over_dt = bdf_gamma0 / time_step_size;

  for(unsigned int face = matrix_free.n_inner_face_batches();
      face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
      ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    IncNS::BoundaryTypeU const       boundary_type =
      fluid_op.get_boundary_descriptor()->velocity->get_boundary_type(boundary_id);

    if(boundary_type != IncNS::BoundaryTypeU::DirichletCached)
      continue;

    integrator_u_mixed.reinit(face);
    FaceIntegrator<dim, dim, Number> & integrator_u = integrator_u_mixed.get();
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_u.n_q_points; ++q)
    {
      auto const JxW       = integrator_u.JxW(q);
      auto const viscosity = has_viscous ? fluid_op.get_viscosity_boundary_face(face, q) :
                                           dealii::make_vectorized_array<Number>(0.0);

      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        double alpha_q = inertial_weight;
        if(has_viscous)
        {
          double const nu_qv = std::max(0.0, static_cast<double>(viscosity[v]));
          alpha_q += rho_f * std::sqrt(nu_qv * gamma0_over_dt);
        }

        double const weight = velocity_time_scaling * alpha_q * static_cast<double>(JxW[v]);
        dealii::types::global_dof_index const idx =
          container->get_vector_index(quad_index_u, face, q, v);
        for(unsigned int d = 0; d < dim; ++d)
          force_points[idx][d] = weight * g_array[idx][d];
      }
    }
  }

  restore_fluid_interface_data(saved);

  VectorType tmp_s;
  structure->pde_operator->initialize_dof_vector(tmp_s);
  structure_to_fluid->integrate_transposed(tmp_s,
                                           quad_index_u,
                                           force_points,
                                           structure->pde_operator->get_affine_constraints());

  dst_s.add(1.0, tmp_s);
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::apply_viscous_impedance_add(VectorType &       dst,
                                                               VectorType const & src) const
{
  apply_local_interface_mass_add(dst, src, 0.0 /* inertial_weight */, true /* add_viscous */);
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::apply_local_robin_add(VectorType &       dst,
                                                         VectorType const & src,
                                                         bool const         include_viscous) const
{
  double const rho_f = fluid->pde_operator->get_parameters().density;
  double const alpha_inert =
    characteristic_length * rho_f * bdf_gamma0 / std::max(time_step_size, 1.e-30);
  apply_local_interface_mass_add(dst, src, alpha_inert, include_viscous);
}

template<int dim, typename Number>
double
AddedMassDtNOperator<dim, Number>::compute_interface_measure() const
{
  auto const & fluid_op    = *fluid->pde_operator;
  auto const & matrix_free = fluid_op.get_matrix_free();

  unsigned int const dof_index_u  = fluid_op.get_dof_index_velocity();
  unsigned int const quad_index_u = fluid_op.get_quad_index_velocity_standard();

  FaceIntegratorMixed<dim, dim, Number> integrator_u_mixed(matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           quad_index_u);

  double local_measure = 0.0;

  for(unsigned int face = matrix_free.n_inner_face_batches();
      face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
      ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    IncNS::BoundaryTypeU const       boundary_type =
      fluid_op.get_boundary_descriptor()->velocity->get_boundary_type(boundary_id);

    if(boundary_type != IncNS::BoundaryTypeU::DirichletCached)
      continue;

    integrator_u_mixed.reinit(face);
    FaceIntegrator<dim, dim, Number> & integrator_u = integrator_u_mixed.get();
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_u.n_q_points; ++q)
    {
      auto const JxW = integrator_u.JxW(q);
      for(unsigned int v = 0; v < n_filled_lanes; ++v)
        local_measure += static_cast<double>(JxW[v]);
    }
  }

  return dealii::Utilities::MPI::sum(local_measure, mpi_comm);
}

template<int dim, typename Number>
void
AddedMassDtNOperator<dim, Number>::build_low_rank_basis(
  std::vector<VectorType> &    basis_vectors,
  dealii::FullMatrix<double> & projected_matrix) const
{
  basis_vectors.clear();
  unsigned int const target_rank = parameters.added_mass_low_rank;
  if(target_rank == 0)
  {
    projected_matrix.reinit(0, 0);
    return;
  }

  // Build an initial seed supported directly on the FSI interface normal space
  // so Lanczos starts inside range(C_s^T T^T N^T).
  auto const &       fluid_op     = *fluid->pde_operator;
  auto const &       matrix_free  = fluid_op.get_matrix_free();
  auto               container    = fluid->pde_operator->get_container_interface_data();
  unsigned int const dof_index_p  = fluid_op.get_dof_index_pressure();
  unsigned int const quad_index_u = fluid_op.get_quad_index_velocity_standard();

  std::vector<dealii::Tensor<1, dim, double>> seed_points(
    container->get_array_q_points(quad_index_u).size(), dealii::Tensor<1, dim, double>());

  FaceIntegratorMixed<dim, 1, Number> integrator_p_mixed(matrix_free,
                                                         true,
                                                         dof_index_p,
                                                         quad_index_u);

  for(unsigned int face = matrix_free.n_inner_face_batches();
      face < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
      ++face)
  {
    dealii::types::boundary_id const boundary_id = matrix_free.get_boundary_id(face);
    IncNS::BoundaryTypeU const       boundary_type =
      fluid_op.get_boundary_descriptor()->velocity->get_boundary_type(boundary_id);

    if(boundary_type != IncNS::BoundaryTypeU::DirichletCached)
      continue;

    integrator_p_mixed.reinit(face);
    FaceIntegrator<dim, 1, Number> & integrator_p = integrator_p_mixed.get();
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    for(unsigned int q = 0; q < integrator_p.n_q_points; ++q)
    {
      auto const q_pts  = integrator_p.quadrature_point(q);
      auto const normal = integrator_p.normal_vector(q);
      auto const JxW    = integrator_p.JxW(q);
      double const inv_geom_scale =
        1.0 / std::max(1.e-12,
                       std::pow(std::max(interface_measure, 1.e-16),
                                1.0 / double(std::max(1, dim - 1))));
      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        double coord_hash = 1.0;
        for(unsigned int d = 0; d < dim; ++d)
        {
          double const xd = static_cast<double>(q_pts[d][v]) * inv_geom_scale;
          coord_hash += 0.37 * double(d + 1) * std::sin(3.1 * xd) +
                        0.29 * double(d + 1) * std::cos(2.7 * xd + 0.8 * double(d));
        }
        dealii::types::global_dof_index const idx =
          container->get_vector_index(quad_index_u, face, q, v);
        for(unsigned int d = 0; d < dim; ++d)
          seed_points[idx][d] =
            coord_hash * static_cast<double>(JxW[v]) * static_cast<double>(normal[d][v]);
      }
    }
  }

  VectorType v_curr;
  structure->pde_operator->initialize_dof_vector(v_curr);
  structure_to_fluid->integrate_transposed(v_curr,
                                           quad_index_u,
                                           seed_points,
                                           structure->pde_operator->get_affine_constraints());

  double norm_v = v_curr.l2_norm();
  if(norm_v == 0.0)
  {
    projected_matrix.reinit(0, 0);
    return;
  }
  v_curr *= static_cast<Number>(1.0 / norm_v);

  std::vector<VectorType> av_vectors;
  basis_vectors.reserve(target_rank);
  av_vectors.reserve(target_rank);
  double norm_av_0 = 0.0;

  for(unsigned int j = 0; j < target_rank; ++j)
  {
    double const pre_orth_norm = v_curr.l2_norm();
    if(pre_orth_norm == 0.0 or (j > 0 and pre_orth_norm <= 1.e-14 * norm_av_0))
      break;

    // Two-pass classical Gram-Schmidt re-orthogonalization against full Krylov basis.
    for(unsigned int pass = 0; pass < 2; ++pass)
    {
      for(unsigned int i = 0; i < basis_vectors.size(); ++i)
      {
        Number const proj = basis_vectors[i] * v_curr;
        v_curr.add(-proj, basis_vectors[i]);
      }
    }

    norm_v = v_curr.l2_norm();
    if(norm_v <= 1.e-11 * pre_orth_norm)
      break;

    v_curr *= static_cast<Number>(1.0 / norm_v);
    basis_vectors.push_back(v_curr);

    VectorType av;
    apply_unit_added_mass(av, basis_vectors.back());
    if(j == 0)
      norm_av_0 = std::max(static_cast<double>(av.l2_norm()), 1.e-30);
    av_vectors.push_back(av);

    if(j + 1 < target_rank)
      v_curr = av;
  }

  unsigned int const eff_rank = basis_vectors.size();
  projected_matrix.reinit(eff_rank, eff_rank);
  for(unsigned int i = 0; i < eff_rank; ++i)
  {
    for(unsigned int j = i; j < eff_rank; ++j)
    {
      double const val       = 0.5 * static_cast<double>(basis_vectors[i] * av_vectors[j] +
                                                   basis_vectors[j] * av_vectors[i]);
      projected_matrix(i, j) = val;
      projected_matrix(j, i) = val;
    }
  }
}

template class AddedMassDtNOperator<2, float>;
template class AddedMassDtNOperator<2, double>;

template class AddedMassDtNOperator<3, float>;
template class AddedMassDtNOperator<3, double>;

} // namespace FSI
} // namespace ExaDG
