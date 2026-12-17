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
#include <cmath>

// ExaDG
#include <exadg/structure/material/library/incompressible_neo_hookean.h>
#include <exadg/structure/spatial_discretization/operators/consistent_splitting_operators.h>
#include <exadg/structure/spatial_discretization/operators/continuum_mechanics.h>

namespace ExaDG
{
namespace Structure
{
double
get_robin_exterior_pressure(RobinParameters const & robin_parameters, double const time)
{
  double       exterior_pressure = robin_parameters.pressure_value;
  double const t_ramp            = robin_parameters.pressure_ramp_time;
  if(time < t_ramp)
    exterior_pressure *= 0.5 * (1.0 - std::cos(time * dealii::numbers::PI / t_ramp));
  return exterior_pressure;
}

template<int dim, typename Number>
dealii::AlignedVector<dealii::VectorizedArray<Number>>
compute_shear_modulus_at_cell_quadrature_points(dealii::MatrixFree<dim, Number> const & matrix_free,
                                                unsigned int const                      dof_index,
                                                unsigned int const                      quad_index,
                                                MaterialDescriptor const & material_descriptor)
{
  typedef dealii::VectorizedArray<Number> scalar;

  unsigned int const n_q = matrix_free.get_n_q_points(quad_index);

  dealii::AlignedVector<scalar> mu(matrix_free.n_cell_batches() * n_q);

  CellIntegrator<dim, dim, Number> integrator(matrix_free, dof_index, quad_index);

  for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
  {
    integrator.reinit(cell);
    unsigned int const n_lanes = matrix_free.n_active_entries_per_cell_batch(cell);

    for(unsigned int q = 0; q < n_q; ++q)
    {
      auto const Xq     = integrator.quadrature_point(q);
      scalar     mu_vec = dealii::make_vectorized_array<Number>(0.0);
      for(unsigned int v = 0; v < n_lanes; ++v)
      {
        auto const cell_it = matrix_free.get_cell_iterator(cell, v, dof_index);
        auto const mat_it  = material_descriptor.find(cell_it->material_id());
        AssertThrow(mat_it != material_descriptor.end(),
                    dealii::ExcMessage("Material ID not found in MaterialDescriptor."));
        AssertThrow(mat_it->second->type == MaterialType::IncompressibleNeoHookean,
                    dealii::ExcMessage("Consistent splitting currently requires "
                                       "MaterialType::IncompressibleNeoHookean."));
        auto const nh_data =
          std::static_pointer_cast<IncompressibleNeoHookeanData<dim>>(mat_it->second);

        if(nh_data->shear_modulus_function != nullptr)
        {
          dealii::Point<dim> pt;
          for(unsigned int d = 0; d < dim; ++d)
            pt[d] = Xq[d][v];
          mu_vec[v] = static_cast<Number>(nh_data->shear_modulus_function->value(pt));
        }
        else
        {
          mu_vec[v] = static_cast<Number>(nh_data->shear_modulus);
        }
      }
      if(n_lanes > 0)
      {
        for(unsigned int v = n_lanes; v < scalar::size(); ++v)
          mu_vec[v] = mu_vec[0];
      }
      mu[cell * n_q + q] = mu_vec;
    }
  }

  return mu;
}

template<int dim, typename Number>
SplittingMomentumOperator<dim, Number>::SplittingMomentumOperator()
  : mass_factor(0.0),
    velocity_factor(0.0),
    n_q_points_cell(0),
    n_q_points_face(0),
    current_cell(0),
    has_gV_lin(false)
{
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &   matrix_free_in,
  dealii::AffineConstraints<Number> const & constraints_in,
  SplittingOperatorData<dim> const &        data_in)
{
  operator_data = data_in;
  Base::reinit(matrix_free_in, constraints_in, data_in);

  this->integrator_flags.cell_evaluate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
  this->integrator_flags.cell_integrate =
    dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;

  if(has_robin_boundary())
  {
    this->integrator_flags.face_evaluate = dealii::EvaluationFlags::values;
    if(has_follower_pressure())
      this->integrator_flags.face_evaluate |= dealii::EvaluationFlags::gradients;
    this->integrator_flags.face_integrate = dealii::EvaluationFlags::values;
  }

  n_q_points_cell = matrix_free_in.get_n_q_points(operator_data.quad_index);
  n_q_points_face = matrix_free_in.get_n_q_points_face(operator_data.quad_index);

  mu_q = compute_shear_modulus_at_cell_quadrature_points<dim, Number>(
    matrix_free_in,
    operator_data.dof_index,
    operator_data.quad_index,
    *operator_data.material_descriptor);

  tensor identity;
  for(unsigned int d = 0; d < dim; ++d)
    identity[d][d] = static_cast<Number>(1.0);

  unsigned int const n_cell_q = matrix_free_in.n_cell_batches() * n_q_points_cell;
  F_lin_q.resize_fast(n_cell_q);
  H_lin_q.resize_fast(n_cell_q);
  J_lin_q.resize_fast(n_cell_q);
  H_mom_q.resize_fast(n_cell_q);
  J_mom_q.resize_fast(n_cell_q);
  gV_lin_q.resize_fast(n_cell_q);
  has_gV_lin = false;
  p_star_q.resize_fast(n_cell_q);
  for(unsigned int i = 0; i < n_cell_q; ++i)
  {
    F_lin_q[i]  = identity;
    H_lin_q[i]  = identity;
    J_lin_q[i]  = static_cast<Number>(1.0);
    H_mom_q[i]  = identity;
    J_mom_q[i]  = static_cast<Number>(1.0);
    gV_lin_q[i] = tensor();
    p_star_q[i] = static_cast<Number>(0.0);
  }

  F_lin_face_q.resize_fast(matrix_free_in.n_boundary_face_batches() * n_q_points_face);
  for(unsigned int i = 0; i < F_lin_face_q.size(); ++i)
    F_lin_face_q[i] = identity;
}

template<int dim, typename Number>
SplittingOperatorData<dim> const &
SplittingMomentumOperator<dim, Number>::get_data() const
{
  return operator_data;
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::set_step_factors(double const mass_factor_in,
                                                         double const velocity_factor_in)
{
  mass_factor     = mass_factor_in;
  velocity_factor = velocity_factor_in;
}

template<int dim, typename Number>
double
SplittingMomentumOperator<dim, Number>::get_mass_factor() const
{
  return mass_factor;
}

template<int dim, typename Number>
double
SplittingMomentumOperator<dim, Number>::get_velocity_factor() const
{
  return velocity_factor;
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::set_mass_and_support_only(bool const flag)
{
  mass_and_support_only = flag;
}

template<int dim, typename Number>
bool
SplittingMomentumOperator<dim, Number>::has_robin_boundary() const
{
  return operator_data.bc != nullptr and not operator_data.bc->robin_bc.empty();
}

template<int dim, typename Number>
bool
SplittingMomentumOperator<dim, Number>::has_follower_pressure() const
{
  if(not operator_data.pull_back_traction or not has_robin_boundary())
    return false;

  for(auto const & it : operator_data.bc->robin_bc)
    if(it.second.pressure_value != 0.0)
      return true;

  return false;
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::set_linearization(VectorType const & u_lin,
                                                          VectorType const & u_star,
                                                          VectorType const * u_hist_vel)
{
  dealii::MatrixFree<dim, Number> const & mf = *this->matrix_free;

  bool const extrap_cof = (operator_data.cofactor_treatment == CofactorTreatment::Extrapolated);
  has_gV_lin =
    (not extrap_cof) and (operator_data.grad_div_parameter > 0.0) and (u_hist_vel != nullptr);

  u_lin.update_ghost_values();
  if(extrap_cof)
    u_star.update_ghost_values();
  if(has_gV_lin)
    u_hist_vel->update_ghost_values();

  CellIntegrator<dim, dim, Number> int_u(mf,
                                         operator_data.dof_index_coefficients,
                                         operator_data.quad_index);
  CellIntegrator<dim, dim, Number> int_ustar(mf,
                                             operator_data.dof_index_coefficients,
                                             operator_data.quad_index);
  CellIntegrator<dim, dim, Number> int_uhist(mf,
                                             operator_data.dof_index_coefficients,
                                             operator_data.quad_index);

  scalar const J_min = dealii::make_vectorized_array<Number>(static_cast<Number>(1.e-3));
  Number const v_fac = static_cast<Number>(velocity_factor);

  for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u_lin, dealii::EvaluationFlags::gradients);

    if(extrap_cof)
    {
      int_ustar.reinit(cell);
      int_ustar.gather_evaluate(u_star, dealii::EvaluationFlags::gradients);
    }

    if(has_gV_lin)
    {
      int_uhist.reinit(cell);
      int_uhist.gather_evaluate(*u_hist_vel, dealii::EvaluationFlags::gradients);
    }

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      unsigned int const idx = cell * n_q_points_cell + q;
      tensor const       gu  = int_u.get_gradient(q);
      tensor const       F   = compute_F<dim, Number>(gu);
      tensor const       H   = compute_cofactor<dim, scalar>(F);
      scalar const       J   = determinant(F);

      F_lin_q[idx] = F;
      H_lin_q[idx] = H;
      J_lin_q[idx] = J;

      if(extrap_cof)
      {
        tensor const F_s = compute_F<dim, Number>(int_ustar.get_gradient(q));
        H_mom_q[idx]     = compute_cofactor<dim, scalar>(F_s);
        J_mom_q[idx]     = std::max(J_min, determinant(F_s));
      }
      else
      {
        H_mom_q[idx] = H;
        J_mom_q[idx] = std::max(J_min, J);
      }

      if(has_gV_lin)
        gV_lin_q[idx] = v_fac * gu + int_uhist.get_gradient(q);
    }
  }

  if(has_follower_pressure())
  {
    FaceIntegrator<dim, dim, Number> face_u(mf,
                                            true,
                                            operator_data.dof_index_coefficients,
                                            operator_data.quad_index);

    unsigned int const n_inner = mf.n_inner_face_batches();
    for(unsigned int b = 0; b < mf.n_boundary_face_batches(); ++b)
    {
      unsigned int const face = n_inner + b;
      if(operator_data.bc->robin_bc.find(mf.get_boundary_id(face)) ==
         operator_data.bc->robin_bc.end())
        continue;

      face_u.reinit(face);
      face_u.gather_evaluate(u_lin, dealii::EvaluationFlags::gradients);
      for(unsigned int q = 0; q < n_q_points_face; ++q)
        F_lin_face_q[b * n_q_points_face + q] = compute_F<dim, Number>(face_u.get_gradient(q));
    }
  }
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::set_pressure(VectorType const & p,
                                                     unsigned int const dof_index_p,
                                                     unsigned int const component)
{
  dealii::MatrixFree<dim, Number> const & mf = *this->matrix_free;

  p.update_ghost_values();

  CellIntegrator<dim, 1, Number> int_p(mf, dof_index_p, operator_data.quad_index, component);
  for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
  {
    int_p.reinit(cell);
    int_p.gather_evaluate(p, dealii::EvaluationFlags::values);
    for(unsigned int q = 0; q < n_q_points_cell; ++q)
      p_star_q[cell * n_q_points_cell + q] = int_p.get_value(q);
  }
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::reinit_cell_derived(IntegratorCell &   integrator,
                                                            unsigned int const cell) const
{
  (void)integrator;
  current_cell = cell;
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::do_cell_integral(IntegratorCell & integrator) const
{
  bool const   impl_cof  = (operator_data.cofactor_treatment == CofactorTreatment::Implicit);
  Number const alpha_aug = static_cast<Number>(operator_data.augmented_lagrangian_factor);
  Number const gamma_gd  = static_cast<Number>(operator_data.grad_div_parameter);
  Number const m_fac     = static_cast<Number>(mass_factor);
  Number const v_fac     = static_cast<Number>(velocity_factor);

  if(mass_and_support_only)
  {
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      integrator.submit_value(m_fac * integrator.get_value(q), q);
      integrator.submit_gradient(tensor(), q);
    }
    return;
  }

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    unsigned int const idx = current_cell * n_q_points_cell + q;

    vector const du  = integrator.get_value(q);
    tensor const gdu = integrator.get_gradient(q);

    scalar const mu   = mu_q[idx];
    scalar const beta = alpha_aug * mu;

    tensor dP = mu * gdu;

    if(impl_cof or alpha_aug > static_cast<Number>(0.0))
    {
      tensor const dH = compute_cofactor_directional_derivative<dim, scalar>(F_lin_q[idx], gdu);

      if(impl_cof)
        dP -= p_star_q[idx] * dH;

      if(alpha_aug > static_cast<Number>(0.0))
      {
        tensor const & H_lin = H_lin_q[idx];
        scalar const   H_gdu = scalar_product(H_lin, gdu);
        dP += beta * (H_gdu * H_lin + (J_lin_q[idx] - static_cast<Number>(1.0)) * dH);
      }
    }

    if(gamma_gd > static_cast<Number>(0.0))
    {
      tensor const & H_mom = H_mom_q[idx];
      scalar const   J_mom = J_mom_q[idx];
      scalar const   H_gdu = scalar_product(H_mom, gdu);
      dP += (gamma_gd * v_fac / J_mom) * H_gdu * H_mom;

      if(impl_cof and has_gV_lin)
      {
        tensor const   dH = compute_cofactor_directional_derivative<dim, scalar>(F_lin_q[idx], gdu);
        tensor const & gV = gV_lin_q[idx];
        scalar const   D_v  = scalar_product(H_mom, gV);
        scalar const   dJ_m = dealii::compare_and_apply_mask<dealii::SIMDComparison::greater_than>(
          J_lin_q[idx],
          dealii::make_vectorized_array<Number>(static_cast<Number>(1.e-3)),
          H_gdu,
          dealii::make_vectorized_array<Number>(static_cast<Number>(0.0)));
        dP +=
          (gamma_gd / J_mom) * ((scalar_product(dH, gV) - (D_v / J_mom) * dJ_m) * H_mom + D_v * dH);
      }
    }

    integrator.submit_value(m_fac * du, q);
    integrator.submit_gradient(dP, q);
  }
}

template<int dim, typename Number>
void
SplittingMomentumOperator<dim, Number>::do_boundary_integral_continuous(
  IntegratorFace &                   integrator,
  OperatorType const &               operator_type,
  unsigned int const                 face,
  dealii::types::boundary_id const & boundary_id) const
{
  bool active = (operator_type == OperatorType::homogeneous or operator_type == OperatorType::full);

  auto const it = operator_data.bc->robin_bc.find(boundary_id);
  if(it == operator_data.bc->robin_bc.end())
  {
    active = false;
  }
  else
  {
    BoundaryType const boundary_type = operator_data.bc->get_boundary_type(boundary_id);
    if(boundary_type != BoundaryType::NeumannCached and
       boundary_type != BoundaryType::RobinSpringDashpotPressure)
      active = false;
  }

  if(not active)
  {
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      integrator.submit_value(vector(), q);
    return;
  }

  RobinParameters const & robin = it->second;

  Number const k     = static_cast<Number>(robin.displacement_coefficient_k);
  Number const c_dt  = static_cast<Number>(robin.velocity_coefficient_c * velocity_factor);
  Number const p_ext = static_cast<Number>(get_robin_exterior_pressure(robin, this->time));

  bool const follower = operator_data.pull_back_traction and p_ext != static_cast<Number>(0.0) and
                        not mass_and_support_only;

  unsigned int const b = face - this->matrix_free->n_inner_face_batches();

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    vector const du = integrator.get_value(q);
    vector const N  = integrator.normal_vector(q);

    vector traction;
    if(robin.displacement_normal_projection)
      traction += N * (k * (N * du));
    else
      traction += k * du;

    if(robin.velocity_normal_projection)
      traction += N * (c_dt * (N * du));
    else
      traction += c_dt * du;

    // Follower exterior pressure p H N with derivative p D(cof F)[Grad du] N.
    if(follower)
    {
      tensor const dH =
        compute_cofactor_directional_derivative<dim, scalar>(F_lin_face_q[b * n_q_points_face + q],
                                                             integrator.get_gradient(q));
      traction += p_ext * (dH * N);
    }

    integrator.submit_value(traction, q);
  }
}

template<int dim, typename Number>
SplittingPressurePoissonOperator<dim, Number>::SplittingPressurePoissonOperator()
  : n_q_points_cell(0), current_cell(0), boundary_pressure(nullptr), boundary_dof_flags(nullptr)
{
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::initialize(
  dealii::MatrixFree<dim, Number> const &   matrix_free_in,
  dealii::AffineConstraints<Number> const & constraints_in,
  SplittingOperatorData<dim> const &        data_in)
{
  operator_data = data_in;
  Base::reinit(matrix_free_in, constraints_in, data_in);

  this->integrator_flags.cell_evaluate  = dealii::EvaluationFlags::gradients;
  this->integrator_flags.cell_integrate = dealii::EvaluationFlags::gradients;

  n_q_points_cell = matrix_free_in.get_n_q_points(operator_data.quad_index);

  tensor identity;
  for(unsigned int d = 0; d < dim; ++d)
    identity[d][d] = static_cast<Number>(1.0);

  H_q.resize_fast(matrix_free_in.n_cell_batches() * n_q_points_cell);
  for(unsigned int i = 0; i < H_q.size(); ++i)
    H_q[i] = identity;
}

template<int dim, typename Number>
SplittingOperatorData<dim> const &
SplittingPressurePoissonOperator<dim, Number>::get_data() const
{
  return operator_data;
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::set_configuration(VectorType const & u,
                                                                 unsigned int const dof_index_u)
{
  dealii::MatrixFree<dim, Number> const & mf = *this->matrix_free;

  u.update_ghost_values();

  CellIntegrator<dim, dim, Number> int_u(mf, dof_index_u, operator_data.quad_index);
  for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
  {
    int_u.reinit(cell);
    int_u.gather_evaluate(u, dealii::EvaluationFlags::gradients);
    for(unsigned int q = 0; q < n_q_points_cell; ++q)
      H_q[cell * n_q_points_cell + q] =
        compute_cofactor<dim, scalar>(compute_F<dim, Number>(int_u.get_gradient(q)));
  }
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::set_configuration_components(
  std::array<VectorType, dim> const & u_components)
{
  dealii::MatrixFree<dim, Number> const & mf = *this->matrix_free;

  std::vector<std::unique_ptr<CellIntegrator<dim, 1, Number>>> int_u(dim);
  for(unsigned int d = 0; d < dim; ++d)
  {
    u_components[d].update_ghost_values();
    int_u[d] =
      std::make_unique<CellIntegrator<dim, 1, Number>>(mf,
                                                       operator_data.dof_index_coefficients,
                                                       operator_data.quad_index);
  }

  for(unsigned int cell = 0; cell < mf.n_cell_batches(); ++cell)
  {
    for(unsigned int d = 0; d < dim; ++d)
    {
      int_u[d]->reinit(cell);
      int_u[d]->gather_evaluate(u_components[d], dealii::EvaluationFlags::gradients);
    }

    for(unsigned int q = 0; q < n_q_points_cell; ++q)
    {
      tensor grad_u;
      for(unsigned int d = 0; d < dim; ++d)
        grad_u[d] = int_u[d]->get_gradient(q);
      H_q[cell * n_q_points_cell + q] =
        compute_cofactor<dim, scalar>(compute_F<dim, Number>(grad_u));
    }
  }
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::set_boundary_pressure(
  VectorType const *                 boundary_pressure_in,
  std::vector<unsigned char> const * boundary_dof_flags_in)
{
  boundary_pressure  = boundary_pressure_in;
  boundary_dof_flags = boundary_dof_flags_in;
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::reinit_cell_derived(IntegratorCell &   integrator,
                                                                   unsigned int const cell) const
{
  (void)integrator;
  current_cell = cell;
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::do_cell_integral(IntegratorCell & integrator) const
{
  Number const inv_rho0 = static_cast<Number>(1.0 / operator_data.density);

  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
  {
    tensor const & H    = H_q[current_cell * n_q_points_cell + q];
    vector const   Hg_p = H * integrator.get_gradient(q);
    integrator.submit_gradient(inv_rho0 * (transpose(H) * Hg_p), q);
  }
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::set_robin_boundary(
  std::set<dealii::types::boundary_id> const & ids,
  dealii::AlignedVector<scalar> const *        alpha_face_q_in)
{
  robin_ids          = ids;
  robin_alpha_face_q = alpha_face_q_in;
  n_q_points_face    = this->matrix_free->get_n_q_points_face(operator_data.quad_index);
  if(not robin_ids.empty())
  {
    this->integrator_flags.face_evaluate  = dealii::EvaluationFlags::values;
    this->integrator_flags.face_integrate = dealii::EvaluationFlags::values;
  }
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::do_boundary_integral_continuous(
  IntegratorFace &                   integrator,
  OperatorType const &               operator_type,
  unsigned int const                 face,
  dealii::types::boundary_id const & boundary_id) const
{
  bool const active = (operator_type == OperatorType::homogeneous or
                       operator_type == OperatorType::full) and
                      robin_alpha_face_q != nullptr and robin_ids.count(boundary_id) > 0;
  if(not active)
  {
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      integrator.submit_value(dealii::make_vectorized_array<Number>(static_cast<Number>(0.0)), q);
    return;
  }

  unsigned int const b = face - this->matrix_free->n_inner_face_batches();
  for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    integrator.submit_value((*robin_alpha_face_q)[b * n_q_points_face + q] *
                              integrator.get_value(q),
                            q);
}

template<int dim, typename Number>
void
SplittingPressurePoissonOperator<dim, Number>::set_inhomogeneous_constrained_values(
  VectorType & solution) const
{
  if(boundary_pressure != nullptr and boundary_dof_flags != nullptr)
  {
    for(unsigned int i = 0; i < solution.locally_owned_size(); ++i)
    {
      if((*boundary_dof_flags)[i] != 0)
        solution.local_element(i) = boundary_pressure->local_element(i);
    }
  }

  dealii::AffineConstraints<Number> const & constraints =
    this->matrix_free->get_affine_constraints(this->get_dof_index_inhomogeneous());
  solution.zero_out_ghost_values();
  constraints.distribute(solution);
  solution.update_ghost_values();
}

template dealii::AlignedVector<dealii::VectorizedArray<float>>
compute_shear_modulus_at_cell_quadrature_points<2, float>(dealii::MatrixFree<2, float> const &,
                                                          unsigned int const,
                                                          unsigned int const,
                                                          MaterialDescriptor const &);
template dealii::AlignedVector<dealii::VectorizedArray<double>>
compute_shear_modulus_at_cell_quadrature_points<2, double>(dealii::MatrixFree<2, double> const &,
                                                           unsigned int const,
                                                           unsigned int const,
                                                           MaterialDescriptor const &);
template dealii::AlignedVector<dealii::VectorizedArray<float>>
compute_shear_modulus_at_cell_quadrature_points<3, float>(dealii::MatrixFree<3, float> const &,
                                                          unsigned int const,
                                                          unsigned int const,
                                                          MaterialDescriptor const &);
template dealii::AlignedVector<dealii::VectorizedArray<double>>
compute_shear_modulus_at_cell_quadrature_points<3, double>(dealii::MatrixFree<3, double> const &,
                                                           unsigned int const,
                                                           unsigned int const,
                                                           MaterialDescriptor const &);

template class SplittingMomentumOperator<2, float>;
template class SplittingMomentumOperator<2, double>;
template class SplittingMomentumOperator<3, float>;
template class SplittingMomentumOperator<3, double>;

template class SplittingPressurePoissonOperator<2, float>;
template class SplittingPressurePoissonOperator<2, double>;
template class SplittingPressurePoissonOperator<3, float>;
template class SplittingPressurePoissonOperator<3, double>;

} // namespace Structure
} // namespace ExaDG
