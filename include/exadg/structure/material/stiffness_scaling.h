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
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *  ______________________________________________________________________
 */

#ifndef EXADG_STRUCTURE_MATERIAL_STIFFNESS_SCALING_H_
#define EXADG_STRUCTURE_MATERIAL_STIFFNESS_SCALING_H_

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/reference_cell.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/vector.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/matrix_free/integrators.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/operators/variable_coefficients.h>

namespace ExaDG
{
namespace Structure
{
/**
 * Deformation-Jacobian stiffening factor c_J(J), see Schussnig (2022), Sec. 7.5,
 * Eqn. (7.82), normalized such that c_J(1) = 1:
 * - None:            c_J(J) = 1
 * - InversePower:    c_J(J) = max(J, J_min)^(-exponent_jacobian)
 * - CompressionOnly: c_J(J) = min(max(J, J_min), 1)^(-exponent_jacobian)
 * - Symmetric:       c_J(J) = (0.5 * (J_clamped + 1 / J_clamped))^exponent_jacobian
 */
enum class JacobianStiffeningType
{
  None,
  InversePower,
  CompressionOnly,
  Symmetric
};

/**
 * Parameters for combined element-volume, aspect-ratio/angle-distortion, and
 * deformation-Jacobian stiffness scaling of pseudo-solid mesh motion / smoothing,
 * following Schussnig (2022), Sec. 7.5, Eqns. (7.80)-(7.83).
 */
struct MeshStiffeningData
{
  // Lower and upper bounds and transition parameter c_0 of c_h in Eqns. (7.80)-(7.81).
  // Setting c_max <= c_min disables the geometric c_h scaling (c_h = c_min).
  double c_min = 1.0;
  double c_max = 1.0;
  double c_0   = 100.0;

  // Exponents in the combined geometric quality parameter
  //   h_tilde(xi_q) = V(xi_q)^exponent_volume / kappa_F(xi_q)^exponent_aspect_ratio,
  // where V = |det(A)| and kappa_F = (||A||_F ||A^(-1)||_F) / dim >= 1 are
  // computed from the mapped element Jacobian A = J_map * W^(-1) at every
  // quadrature point (with W mapping the reference simplex to a unit-edge
  // regular equilateral simplex, and W = I on hypercubes).
  double exponent_volume       = 1.0;
  double exponent_aspect_ratio = 1.0;

  // Deformation-Jacobian factor c_J(J) with J = det(I + Grad(d)).
  JacobianStiffeningType jacobian_stiffening = JacobianStiffeningType::None;
  double                 exponent_jacobian   = 1.0;
  double                 jacobian_min        = 1.0e-2;

  // If true, recompute V and kappa_F on the deformed mapped Jacobian A = F * A_0
  // whenever the displacement field is updated, in addition to multiplying by c_J(J).
  bool update_metric_with_deformation = false;

  // Optional relative shear-distortion stiffening factor
  //   c_kappa = max(1, kappa_F(F * A_0) / kappa_F(A_0))^exponent_distortion_change,
  // stiffening cells whose isometric shape distortion degrades under deformation
  // even when c_h has saturated at c_max (0 disables).
  double exponent_distortion_change = 0.0;

  bool
  is_active() const
  {
    return (c_max > c_min) or (jacobian_stiffening != JacobianStiffeningType::None) or
           (exponent_distortion_change > 0.0);
  }

  bool
  depends_on_deformation() const
  {
    return (jacobian_stiffening != JacobianStiffeningType::None) or
           (update_metric_with_deformation and c_max > c_min) or (exponent_distortion_change > 0.0);
  }
};

/**
 * Type-erased callback hook populating per-quadrature-point stiffness scaling
 * factors on a `dealii::MatrixFree` object for both `double` (fine operator)
 * and `float` (single-precision multigrid levels).
 */
template<int dim>
class StiffnessScalingHook
{
public:
  virtual ~StiffnessScalingHook() = default;

  virtual void
  evaluate(VariableCoefficients<dealii::VectorizedArray<double>> &          factors,
           dealii::MatrixFree<dim, double> const &                          matrix_free,
           unsigned int const                                               dof_index,
           unsigned int const                                               quad_index,
           dealii::LinearAlgebra::distributed::Vector<double> const * const displacement) const = 0;

  virtual void
  evaluate(VariableCoefficients<dealii::VectorizedArray<float>> &          factors,
           dealii::MatrixFree<dim, float> const &                          matrix_free,
           unsigned int const                                              dof_index,
           unsigned int const                                              quad_index,
           dealii::LinearAlgebra::distributed::Vector<float> const * const displacement) const = 0;
};

namespace Internal
{
template<int dim, typename Callable>
class LambdaStiffnessScalingHook final : public StiffnessScalingHook<dim>
{
public:
  explicit LambdaStiffnessScalingHook(Callable callable_in) : callable(std::move(callable_in))
  {
  }

  void
  evaluate(
    VariableCoefficients<dealii::VectorizedArray<double>> &          factors,
    dealii::MatrixFree<dim, double> const &                          matrix_free,
    unsigned int const                                               dof_index,
    unsigned int const                                               quad_index,
    dealii::LinearAlgebra::distributed::Vector<double> const * const displacement) const override
  {
    callable(factors, matrix_free, dof_index, quad_index, displacement);
  }

  void
  evaluate(
    VariableCoefficients<dealii::VectorizedArray<float>> &          factors,
    dealii::MatrixFree<dim, float> const &                          matrix_free,
    unsigned int const                                              dof_index,
    unsigned int const                                              quad_index,
    dealii::LinearAlgebra::distributed::Vector<float> const * const displacement) const override
  {
    callable(factors, matrix_free, dof_index, quad_index, displacement);
  }

private:
  Callable callable;
};
} // namespace Internal

/**
 * Wrap any generic lambda/functor
 *   `(auto & factors, auto const & mf, unsigned int dof_index,
 *     unsigned int quad_index, auto const * displacement)`
 * into a reusable `StiffnessScalingHook<dim>`.
 */
template<int dim, typename Callable>
std::shared_ptr<StiffnessScalingHook<dim> const>
make_stiffness_scaling_hook(Callable && callable)
{
  using Decayed = std::decay_t<Callable>;
  return std::make_shared<Internal::LambdaStiffnessScalingHook<dim, Decayed>>(
    std::forward<Callable>(callable));
}

/**
 * Jacobian matrix W mapping deal.II's unit corner reference simplex to a
 * unit-edge regular equilateral simplex, such that A = J_map * W^(-1) is an
 * orthogonal similarity transformation (kappa_F(A) = 1, det(A) = h^dim) for any
 * regular simplex of edge length h.
 */
template<int dim>
inline dealii::Tensor<2, dim, double>
equilateral_simplex_jacobian()
{
  dealii::Tensor<2, dim, double> W;
  if constexpr(dim == 1)
  {
    W[0][0] = 1.0;
  }
  else if constexpr(dim == 2)
  {
    W[0][0] = 1.0;
    W[0][1] = 0.5;
    W[1][0] = 0.0;
    W[1][1] = 0.5 * std::sqrt(3.0);
  }
  else if constexpr(dim == 3)
  {
    W[0][0] = 1.0;
    W[0][1] = 0.5;
    W[0][2] = 0.5;
    W[1][0] = 0.0;
    W[1][1] = 0.5 * std::sqrt(3.0);
    W[1][2] = std::sqrt(3.0) / 6.0;
    W[2][0] = 0.0;
    W[2][1] = 0.0;
    W[2][2] = std::sqrt(2.0 / 3.0);
  }
  return W;
}

/**
 * Jacobian matrix W mapping deal.II's reference cell to the corresponding cell
 * with unit edges and equilateral triangles as faces, where simplices are
 * described above and W = I on hypercubes.
 */
template<int dim>
inline dealii::Tensor<2, dim, double>
equilateral_jacobian(dealii::ReferenceCell<dim> const & reference_cell)
{
  dealii::Tensor<2, dim, double> W;
  for(unsigned int d = 0; d < dim; ++d)
    W[d][d] = 1.0;

  if(reference_cell.is_simplex())
  {
    W = equilateral_simplex_jacobian<dim>();
  }
  else if constexpr(dim == 3)
  {
    if(reference_cell == dealii::ReferenceCells::Wedge)
    {
      // triangle in the first two directions
      W[0][1] = 0.5;
      W[1][1] = 0.5 * std::sqrt(3.0);
    }
    else if(reference_cell == dealii::ReferenceCells::Pyramid)
    {
      // base [-1,1]^2 and height 1
      W[0][0] = 0.5;
      W[1][1] = 0.5;
      W[2][2] = std::sqrt(0.5);
    }
  }

  return W;
}

namespace Internal
{
/**
 * Lane `v` of a vectorized rank-2 tensor, in double precision.
 */
template<int dim, typename Number>
inline dealii::Tensor<2, dim, double>
get_lane(dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> const & tensor,
         unsigned int const                                              v)
{
  dealii::Tensor<2, dim, double> result;
  for(unsigned int i = 0; i < dim; ++i)
    for(unsigned int j = 0; j < dim; ++j)
      result[i][j] = static_cast<double>(tensor[i][j][v]);
  return result;
}

/**
 * F = I + Grad(d).
 */
template<int dim>
inline dealii::Tensor<2, dim, double>
add_identity(dealii::Tensor<2, dim, double> grad_d)
{
  for(unsigned int d = 0; d < dim; ++d)
    grad_d[d][d] += 1.0;
  return grad_d;
}

/**
 * Deformation gradient F = I + Grad(d) of lane `v`, in double precision.
 */
template<int dim, typename Number>
inline dealii::Tensor<2, dim, double>
deformation_gradient(dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> const & grad_d,
                     unsigned int const                                              v)
{
  return add_identity(get_lane(grad_d, v));
}

/**
 * Inverse A_0^(-1) = W * J_map^(-1) of the element Jacobian relative to the
 * equilateral cell, see equilateral_jacobian(), from the inverse
 * Jacobian J_map^(-1) of the mapping in lane `v` of quadrature point `q`.
 * Note that FEEvaluation::inverse_jacobian(q) returns J_map^(-T).
 */
template<int dim, typename Integrator>
inline dealii::Tensor<2, dim, double>
reference_metric_inverse(Integrator const &                     integrator,
                         unsigned int const                     q,
                         unsigned int const                     v,
                         dealii::Tensor<2, dim, double> const & W)
{
  return W * get_lane(dealii::transpose(integrator.inverse_jacobian(q)), v);
}

/**
 * Normalized Frobenius condition number kappa_F = ||A||_F ||A^(-1)||_F / dim >= 1.
 */
template<int dim>
inline double
frobenius_distortion(dealii::Tensor<2, dim, double> const & A,
                     dealii::Tensor<2, dim, double> const & A_inverse)
{
  return std::max(1.0, (A.norm() * A_inverse.norm()) / static_cast<double>(dim));
}
} // namespace Internal

/**
 * Bounded smooth element stiffness scaling c_h(h_tilde) in [c_min, c_max]
 * from Schussnig (2022), Sec. 7.5, Eqns. (7.80)-(7.81):
 *   c_1 = 1 + (c_0 - 1) * sin(pi/2 * (h_tilde - h_min) / (h_max - h_min)),
 *   c_h = c_min + (c_max - c_min) * (c_0 - c_1) / (c_1 * (c_0 - 1)).
 * Smaller h_tilde (small volume, large aspect ratio, or strong angle distortion)
 * maps to c_max; larger h_tilde maps to c_min.
 */
inline double
evaluate_bounded_stiffness_scaling(double const h_tilde,
                                   double const h_min,
                                   double const h_max,
                                   double const c_min,
                                   double const c_max,
                                   double const c_0)
{
  if(c_max <= c_min or not(h_max > h_min) or (h_max - h_min) <= 1.0e-14 * std::abs(h_max))
    return c_min;

  double const eta = std::clamp((h_tilde - h_min) / (h_max - h_min), 0.0, 1.0);
  double const s   = std::sin(0.5 * dealii::numbers::PI * eta);

  if(std::abs(c_0 - 1.0) <= 1.0e-12)
    return c_min + (c_max - c_min) * (1.0 - s);

  double const c_1 = 1.0 + (c_0 - 1.0) * s;
  return c_min + (c_max - c_min) * (c_0 - c_1) / (c_1 * (c_0 - 1.0));
}

/**
 * Deformation-Jacobian stiffening factor c_J(J) from Schussnig (2022), Eqn. (7.82),
 * normalized to c_J(1) = 1 and clamped at J >= jacobian_min > 0.
 */
inline double
evaluate_jacobian_stiffening(double const J_raw, MeshStiffeningData const & data)
{
  if(data.jacobian_stiffening == JacobianStiffeningType::None or data.exponent_jacobian == 0.0)
    return 1.0;

  double const J = std::max(J_raw, data.jacobian_min);
  if(data.jacobian_stiffening == JacobianStiffeningType::InversePower)
    return std::pow(J, -data.exponent_jacobian);
  else if(data.jacobian_stiffening == JacobianStiffeningType::CompressionOnly)
    return std::pow(std::min(J, 1.0), -data.exponent_jacobian);
  else if(data.jacobian_stiffening == JacobianStiffeningType::Symmetric)
    return std::pow(0.5 * (J + 1.0 / J), data.exponent_jacobian);

  return 1.0;
}

/**
 * Compute per-quadrature-point stiffness scaling factors c_m = c_J(J) * c_h(h_tilde)
 * using the finite element mapping stored in `matrix_free` (working for hypercubes
 * and simplices of arbitrary polynomial and mapping order).
 */
template<int dim, typename Number>
void
fill_mesh_stiffness_coefficients(
  VariableCoefficients<dealii::VectorizedArray<Number>> &          factors,
  dealii::MatrixFree<dim, Number> const &                          matrix_free,
  unsigned int const                                               dof_index,
  unsigned int const                                               quad_index,
  MeshStiffeningData const &                                       data,
  dealii::LinearAlgebra::distributed::Vector<Number> const * const displacement = nullptr)
{
  factors.set_coefficients(static_cast<Number>(data.c_min));
  if(not data.is_active())
    return;

  bool const has_disp      = (displacement != nullptr) and (displacement->size() > 0);
  bool const update_ghosts = has_disp and (not displacement->has_ghost_elements());
  if(update_ghosts)
    displacement->update_ghost_values();

  dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);
  MPI_Comm const                  mpi_comm    = dof_handler.get_mpi_communicator();

  CellIntegratorMixed<dim, dim, Number> integrator_mixed(matrix_free, dof_index, quad_index);

  double local_h_min = std::numeric_limits<double>::max();
  double local_h_max = 0.0;

  unsigned int const     n_cell_batches = matrix_free.n_cell_batches();
  unsigned int const     n_q_points_all = matrix_free.get_n_q_points(quad_index);
  constexpr unsigned int n_lanes_max    = dealii::VectorizedArray<Number>::size();
  std::vector<double>    h_tilde_storage;
  auto const             flat_idx =
    [=](unsigned int const c, unsigned int const q, unsigned int const v) -> std::size_t {
    return (static_cast<std::size_t>(c) * n_q_points_all + q) * n_lanes_max + v;
  };

  // Pass 1: evaluate combined volume / aspect-ratio / angle-distortion parameter h_tilde
  // at every active quadrature point in double precision (avoiding float underflow on SI meshes).
  if(data.c_max > data.c_min)
  {
    h_tilde_storage.assign(static_cast<std::size_t>(n_cell_batches) * n_q_points_all * n_lanes_max,
                           1.0);

    for(unsigned int cell = 0; cell < n_cell_batches; ++cell)
    {
      integrator_mixed.reinit(cell);
      CellIntegrator<dim, dim, Number> &   integrator = integrator_mixed.get();
      dealii::Tensor<2, dim, double> const W =
        equilateral_jacobian<dim>(matrix_free.get_cell_iterator(cell, 0)->reference_cell());

      if(has_disp and data.update_metric_with_deformation)
      {
        integrator.read_dof_values_plain(*displacement);
        integrator.evaluate(dealii::EvaluationFlags::gradients);
      }

      unsigned int const n_lanes = matrix_free.n_active_entries_per_cell_batch(cell);
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> grad_d;
        if(has_disp and data.update_metric_with_deformation)
          grad_d = integrator.get_gradient(q);

        for(unsigned int v = 0; v < n_lanes; ++v)
        {
          dealii::Tensor<2, dim, double> const A0_inv =
            Internal::reference_metric_inverse<dim>(integrator, q, v, W);
          double const det_inv = dealii::determinant(A0_inv);

          dealii::Tensor<2, dim, double> A_metric;
          dealii::Tensor<2, dim, double> A_metric_inv = A0_inv;
          if(std::abs(det_inv) > 1.0e-300)
          {
            A_metric = dealii::invert(A0_inv);
          }
          else
          {
            for(unsigned int d = 0; d < dim; ++d)
              A_metric[d][d] = 1.0;
          }

          if(has_disp and data.update_metric_with_deformation)
          {
            dealii::Tensor<2, dim, double> const F_v   = Internal::deformation_gradient(grad_d, v);
            double const                         det_F = dealii::determinant(F_v);
            if(det_F > data.jacobian_min)
            {
              A_metric     = F_v * A_metric;
              A_metric_inv = A0_inv * dealii::invert(F_v);
            }
            else
            {
              // Clamp extreme compression proportionally when evaluating deformed metric.
              double const scale = std::pow(data.jacobian_min, 1.0 / static_cast<double>(dim));
              A_metric *= scale;
              A_metric_inv *= (1.0 / scale);
            }
          }

          double const V_q     = std::max(std::abs(dealii::determinant(A_metric)), 1.0e-300);
          double const kappa_F = Internal::frobenius_distortion(A_metric, A_metric_inv);
          double const h_tilde =
            std::pow(V_q, data.exponent_volume) / std::pow(kappa_F, data.exponent_aspect_ratio);

          local_h_min                           = std::min(local_h_min, h_tilde);
          local_h_max                           = std::max(local_h_max, h_tilde);
          h_tilde_storage[flat_idx(cell, q, v)] = h_tilde;
        }
      }
    }
  }

  double const global_h_min = dealii::Utilities::MPI::min(local_h_min, mpi_comm);
  double const global_h_max = dealii::Utilities::MPI::max(local_h_max, mpi_comm);

  bool const eval_c_J = has_disp and (data.jacobian_stiffening != JacobianStiffeningType::None) and
                        (data.exponent_jacobian != 0.0);
  bool const eval_c_kappa = has_disp and (data.exponent_distortion_change > 0.0);

  // On higher-order or non-simplex elements, grad(d) varies across each cell and
  // attains its minimum Jacobian at corners/edges before interior Gauss points.
  // Sample J also at nodal support points (simplices) or Gauss-Lobatto points
  // (hypercubes) so vertex/edge compression triggers c_J stiffening immediately.
  // The data are set up once per type of cell and indexed by the FE index.
  struct NodalData
  {
    std::vector<dealii::Point<dim>>                          points;
    std::vector<std::vector<dealii::Tensor<1, dim, double>>> ref_grads;
    std::unique_ptr<dealii::FE_Nothing<dim>>                 fe_nothing;
    std::unique_ptr<dealii::FEValues<dim>>                   fe_map;
  };
  std::map<unsigned int, NodalData> nodal_data;

  auto const setup_nodal_data = [&](CellIntegrator<dim, dim, Number> const & integrator,
                                    unsigned int const                       fe_index) {
    NodalData & nodal = nodal_data[fe_index];

    dealii::FiniteElement<dim> const & fe            = dof_handler.get_fe(fe_index);
    dealii::FiniteElement<dim> const & fe_scalar     = fe.base_element(0);
    auto const &                       shape_info    = integrator.get_shape_info();
    unsigned int const                 n_scalar_dofs = shape_info.dofs_per_component_on_cell;
    AssertDimension(n_scalar_dofs, fe_scalar.n_dofs_per_cell());

    nodal.points = fe.reference_cell().is_hyper_cube() ?
                     dealii::QGaussLobatto<dim>(fe_scalar.degree + 1).get_points() :
                     fe_scalar.get_unit_support_points();

    // The gradients of the rational shape functions are not defined at the apex.
    if constexpr(dim == 3)
      if(fe.reference_cell() == dealii::ReferenceCells::Pyramid)
        nodal.points.erase(std::remove_if(nodal.points.begin(),
                                          nodal.points.end(),
                                          [](auto const & p) { return p[2] > 1.0 - 1.0e-10; }),
                           nodal.points.end());

    nodal.ref_grads.assign(nodal.points.size(),
                           std::vector<dealii::Tensor<1, dim, double>>(n_scalar_dofs));
    for(unsigned int p = 0; p < nodal.points.size(); ++p)
    {
      for(unsigned int a = 0; a < n_scalar_dofs; ++a)
      {
        unsigned int const scalar_idx =
          shape_info.lexicographic_numbering.empty() ?
            a :
            fe.system_to_component_index(shape_info.lexicographic_numbering[a]).second;
        nodal.ref_grads[p][a] = fe_scalar.shape_grad(scalar_idx, nodal.points[p]);
      }
    }

    auto const & mappings = *matrix_free.get_mapping_info().mapping_collection;
    nodal.fe_nothing      = std::make_unique<dealii::FE_Nothing<dim>>(fe.reference_cell());
    nodal.fe_map =
      std::make_unique<dealii::FEValues<dim>>(mappings[mappings.size() > 1 ? fe_index : 0],
                                              *nodal.fe_nothing,
                                              dealii::Quadrature<dim>(nodal.points),
                                              dealii::update_inverse_jacobians);
  };

  double constexpr max_safe_stiffness = std::is_same_v<Number, float> ? 1.0e5 : 1.0e8;

  // Pass 2: convert h_tilde to bounded c_h in [c_min, c_max] and multiply by c_J(J).
  for(unsigned int cell = 0; cell < n_cell_batches; ++cell)
  {
    unsigned int const              n_lanes = matrix_free.n_active_entries_per_cell_batch(cell);
    std::array<double, n_lanes_max> nodal_min_J;
    nodal_min_J.fill(std::numeric_limits<double>::max());

    integrator_mixed.reinit(cell);
    CellIntegrator<dim, dim, Number> & integrator = integrator_mixed.get();

    auto const                           cell_iterator  = matrix_free.get_cell_iterator(cell, 0);
    dealii::ReferenceCell<dim> const     reference_cell = cell_iterator->reference_cell();
    dealii::Tensor<2, dim, double> const W              = equilateral_jacobian<dim>(reference_cell);

    // grad(d) is constant on linear simplices
    bool const check_nodal_jacobians =
      eval_c_J and
      (not reference_cell.is_simplex() or dof_handler.get_fe_collection().max_degree() > 1);

    if(eval_c_J or eval_c_kappa)
    {
      integrator.read_dof_values_plain(*displacement);

      if(check_nodal_jacobians)
      {
        unsigned int const fe_index =
          matrix_free.get_cell_iterator(cell, 0, dof_index)->active_fe_index();
        if(nodal_data.find(fe_index) == nodal_data.end())
          setup_nodal_data(integrator, fe_index);
        NodalData &        nodal    = nodal_data[fe_index];
        unsigned int const n_points = nodal.points.size();

        bool const is_affine_cell = (matrix_free.get_mapping_info().cell_type[cell] <=
                                     dealii::internal::MatrixFreeFunctions::affine);
        // J_map^(-1), constant on affine cells (inverse_jacobian() returns J_map^(-T))
        auto const inverse_jacobian_affine =
          is_affine_cell ? dealii::transpose(integrator.inverse_jacobian(0)) :
                           dealii::Tensor<2, dim, dealii::VectorizedArray<Number>>();

        std::array<std::vector<dealii::Tensor<2, dim, double>>, n_lanes_max> curved_invJ;
        if(not is_affine_cell)
        {
          for(unsigned int v = 0; v < n_lanes; ++v)
          {
            nodal.fe_map->reinit(static_cast<typename dealii::Triangulation<dim>::cell_iterator>(
              matrix_free.get_cell_iterator(cell, v, dof_index)));
            curved_invJ[v].resize(n_points);
            for(unsigned int p = 0; p < n_points; ++p)
              curved_invJ[v][p] = dealii::Tensor<2, dim, double>(nodal.fe_map->inverse_jacobian(p));
          }
        }

        for(unsigned int p = 0; p < n_points; ++p)
        {
          dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> grad_d_ref;
          for(unsigned int a = 0; a < integrator.dofs_per_component; ++a)
          {
            auto const   dof_val = integrator.get_dof_value(a);
            auto const & g_ref   = nodal.ref_grads[p][a];
            for(unsigned int i = 0; i < dim; ++i)
              for(unsigned int k = 0; k < dim; ++k)
                grad_d_ref[i][k] += dof_val[i] * static_cast<Number>(g_ref[k]);
          }

          if(is_affine_cell)
          {
            auto const grad_d_phys = grad_d_ref * inverse_jacobian_affine;
            for(unsigned int v = 0; v < n_lanes; ++v)
              nodal_min_J[v] =
                std::min(nodal_min_J[v],
                         dealii::determinant(Internal::deformation_gradient(grad_d_phys, v)));
          }
          else
          {
            for(unsigned int v = 0; v < n_lanes; ++v)
              nodal_min_J[v] = std::min(nodal_min_J[v],
                                        dealii::determinant(Internal::add_identity(
                                          Internal::get_lane(grad_d_ref, v) * curved_invJ[v][p])));
          }
        }
      }

      integrator.evaluate(dealii::EvaluationFlags::gradients);
    }

    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> grad_d;
      if(eval_c_J or eval_c_kappa)
        grad_d = integrator.get_gradient(q);

      dealii::VectorizedArray<Number> c_m_vec =
        dealii::make_vectorized_array<Number>(static_cast<Number>(data.c_min));

      for(unsigned int v = 0; v < n_lanes; ++v)
      {
        double c_m = (data.c_max > data.c_min) ?
                       evaluate_bounded_stiffness_scaling(h_tilde_storage[flat_idx(cell, q, v)],
                                                          global_h_min,
                                                          global_h_max,
                                                          data.c_min,
                                                          data.c_max,
                                                          data.c_0) :
                       data.c_min;

        if(eval_c_J)
        {
          double const J_q   = dealii::determinant(Internal::deformation_gradient(grad_d, v));
          double const J_eff = check_nodal_jacobians ? std::min(J_q, nodal_min_J[v]) : J_q;
          c_m *= evaluate_jacobian_stiffening(J_eff, data);
        }

        if(eval_c_kappa)
        {
          dealii::Tensor<2, dim, double> const A0_inv =
            Internal::reference_metric_inverse<dim>(integrator, q, v, W);
          double const det_A0_inv = dealii::determinant(A0_inv);
          if(std::abs(det_A0_inv) > 1.0e-300)
          {
            dealii::Tensor<2, dim, double> const A0    = dealii::invert(A0_inv);
            double const kappa_ref                     = Internal::frobenius_distortion(A0, A0_inv);
            dealii::Tensor<2, dim, double> const F_v   = Internal::deformation_gradient(grad_d, v);
            double const                         det_F = dealii::determinant(F_v);
            if(det_F > data.jacobian_min)
            {
              double const kappa_def =
                Internal::frobenius_distortion(F_v * A0, A0_inv * dealii::invert(F_v));
              c_m *=
                std::pow(std::max(1.0, kappa_def / kappa_ref), data.exponent_distortion_change);
            }
            else
            {
              c_m *= std::pow(1.0 / data.jacobian_min, data.exponent_distortion_change);
            }
          }
        }

        c_m        = std::min(c_m, max_safe_stiffness);
        c_m_vec[v] = static_cast<Number>(c_m);
      }

      factors.set_coefficient_cell(cell, q, c_m_vec);
    }
  }

  if(update_ghosts)
    displacement->zero_out_ghost_values();
}

/**
 * Multiply the quadrature-point `coefficients` (e.g., the moduli of a material)
 * by the stiffness scaling factors `hook` computes for `displacement`.
 */
template<int dim, typename Number, typename... Coefficients>
void
apply_stiffness_scaling_hook(
  StiffnessScalingHook<dim> const &                                hook,
  dealii::MatrixFree<dim, Number> const &                          matrix_free,
  unsigned int const                                               dof_index,
  unsigned int const                                               quad_index,
  dealii::LinearAlgebra::distributed::Vector<Number> const * const displacement,
  Coefficients &... coefficients)
{
  VariableCoefficients<dealii::VectorizedArray<Number>> factors;
  factors.initialize(matrix_free, quad_index, false, false);
  hook.evaluate(factors, matrix_free, dof_index, quad_index, displacement);

  unsigned int const n_q_points = matrix_free.get_n_q_points(quad_index);
  for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
  {
    for(unsigned int q = 0; q < n_q_points; ++q)
    {
      dealii::VectorizedArray<Number> const factor = factors.get_coefficient_cell(cell, q);
      (coefficients.set_coefficient_cell(cell,
                                         q,
                                         factor * coefficients.get_coefficient_cell(cell, q)),
       ...);
    }
  }
}

/**
 * Convenience factory returning a reusable `StiffnessScalingHook<dim>` built
 * from `MeshStiffeningData`.
 */
template<int dim>
std::shared_ptr<StiffnessScalingHook<dim> const>
make_mesh_stiffening_hook(MeshStiffeningData const & data)
{
  return make_stiffness_scaling_hook<dim>([data](auto &       factors,
                                                 auto const & matrix_free,
                                                 unsigned int dof_index,
                                                 unsigned int quad_index,
                                                 auto const * displacement) {
    fill_mesh_stiffness_coefficients<dim>(
      factors, matrix_free, dof_index, quad_index, data, displacement);
  });
}

/**
 * Cell-wise diagnostic vectors (filled for locally owned active cells) for
 * ParaView inspection of the geometric distortion kappa_F and resulting
 * stiffness scaling factor c_m.
 */
struct MeshStiffeningDiagnostics
{
  dealii::Vector<float> distortion_per_cell;
  dealii::Vector<float> stiffness_per_cell;
};

template<int dim, typename Number>
MeshStiffeningDiagnostics
compute_mesh_stiffening_diagnostics(
  dealii::MatrixFree<dim, Number> const &                          matrix_free,
  unsigned int const                                               dof_index,
  unsigned int const                                               quad_index,
  MeshStiffeningData const &                                       data,
  dealii::LinearAlgebra::distributed::Vector<Number> const * const displacement = nullptr)
{
  dealii::Triangulation<dim> const & triangulation =
    matrix_free.get_dof_handler(dof_index).get_triangulation();

  VariableCoefficients<dealii::VectorizedArray<Number>> factors;
  factors.initialize(matrix_free, quad_index, false, false);
  fill_mesh_stiffness_coefficients<dim, Number>(
    factors, matrix_free, dof_index, quad_index, data, displacement);

  MeshStiffeningDiagnostics result;
  result.distortion_per_cell.reinit(triangulation.n_active_cells());
  result.stiffness_per_cell.reinit(triangulation.n_active_cells());

  CellIntegratorMixed<dim, dim, Number> integrator_mixed(matrix_free, dof_index, quad_index);
  for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
  {
    integrator_mixed.reinit(cell);
    CellIntegrator<dim, dim, Number> &   integrator = integrator_mixed.get();
    dealii::Tensor<2, dim, double> const W =
      equilateral_jacobian<dim>(matrix_free.get_cell_iterator(cell, 0)->reference_cell());
    unsigned int const n_lanes = matrix_free.n_active_entries_per_cell_batch(cell);

    for(unsigned int v = 0; v < n_lanes; ++v)
    {
      double max_kappa = 1.0;
      double max_stiff = 0.0;
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        dealii::Tensor<2, dim, double> const A0_inv =
          Internal::reference_metric_inverse<dim>(integrator, q, v, W);
        if(std::abs(dealii::determinant(A0_inv)) > 1.0e-300)
          max_kappa =
            std::max(max_kappa, Internal::frobenius_distortion(dealii::invert(A0_inv), A0_inv));
        max_stiff =
          std::max(max_stiff, static_cast<double>(factors.get_coefficient_cell(cell, q)[v]));
      }

      unsigned int const active_idx =
        matrix_free.get_cell_iterator(cell, v, dof_index)->active_cell_index();
      result.distortion_per_cell[active_idx] = static_cast<float>(max_kappa);
      result.stiffness_per_cell[active_idx]  = static_cast<float>(max_stiff);
    }
  }

  return result;
}

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_MATERIAL_STIFFNESS_SCALING_H_ */
