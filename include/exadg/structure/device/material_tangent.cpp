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

// ExaDG
#include <exadg/matrix_free/portable/cell_data.h>
#include <exadg/matrix_free/portable/cell_operator.h>
#include <exadg/matrix_free/portable/general_matrix_free.h>
#include <exadg/matrix_free/portable/matrix_free.h>
#include <exadg/matrix_free/portable/quadrature_point_maps.h>
#include <exadg/structure/device/material_tangent.h>

namespace ExaDG
{
namespace Structure
{
/**
 * Computes the maps between the gradients of the increment and of the test function in reference
 * coordinates,
 *
 *   JxW * Grad(v) : (Grad(d) * S + F * dS/dE : sym(F^T * Grad(d))) .
 *
 * All material laws have the form (with C^(-1) and the structure tensors H_i of the fibers)
 *
 *   S = s_0 * I + c_1 * C^(-1) + sum_i c_3i * E_i * H_i
 *
 * apart from the St. Venant-Kirchhoff material, S = lambda * tr(E) * I + 2 * mu * E. The maps are
 * stored in a factorized form unless this material is combined with other ones.
 *
 * The index of the quadrature point runs fastest with Kokkos::LayoutLeft, and the index of the cell
 * with Kokkos::LayoutRight.
 */
template<int dim, typename Number, typename Layout = Kokkos::LayoutLeft>
struct MaterialTangentKernel
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  typedef Portable::FactorizedQuadraturePointMap<dim> FactorizedMap;

  // quadrature point, entry, cell
  typedef Kokkos::View<Number ***, Layout, MemorySpace> QuadraturePointData;

  static constexpr unsigned int n_entries_symmetric = dim * (dim + 1) / 2;
  static constexpr unsigned int n_entries_geometry  = dim * dim + 1;
  static constexpr unsigned int n_entries_fiber     = dim + n_entries_symmetric;
  static constexpr unsigned int n_entries_cell      = 5;

  // The result of the exponential function is replaced by an upper bound for larger arguments, see
  // exp_limited().
  static constexpr Number max_argument_exponential = Internal::MAX_ABS_EXP_ARG_SINGLE;

  // gradients of the reference coordinates and JxW of the undeformed mesh
  QuadraturePointData geometry;
  // see Material::get_parameters_device()
  QuadraturePointData parameters;
  // mean direction and structure tensor of all fiber families
  QuadraturePointData fibers;
  // law and parameters of the fibers for each cell (only one quadrature point)
  QuadraturePointData cell_data;

  // factor of the mass operator
  Number density = 0.0;

  Portable::QuadraturePointMapForm form;

  // results
  QuadraturePointData                          gradient_maps;
  Kokkos::View<Number **, Layout, MemorySpace> value_factors;

  static DEAL_II_HOST_DEVICE Number
  multiply(Number const (&a)[dim], Number const (&b)[dim])
  {
    Number result = a[0] * b[0];
    for(unsigned int i = 1; i < dim; ++i)
      result += a[i] * b[i];
    return result;
  }

  /**
   * Computes the map from the gradients of the reference coordinates `g`, JxW, and the gradient of
   * the displacement `H`.
   */
  DEAL_II_HOST_DEVICE void
  compute(int const q,
          int const cell,
          Number const (&g)[dim][dim],
          Number const JxW,
          Number const (&H)[dim][dim]) const
  {
    Number F[dim][dim];
    for(unsigned int i = 0; i < dim; ++i)
      for(unsigned int j = 0; j < dim; ++j)
        F[i][j] = H[i][j] + (i == j ? Number(1.0) : Number(0.0));

    if(value_factors.extent(0) > 0)
      value_factors(q, cell) = density * JxW;

    // det(F) - 1 without cancellation, inverse of F
    Number Jm1, F_inv[dim][dim];
    if constexpr(dim == 2)
    {
      Jm1 = H[0][0] + H[1][1] + H[0][0] * H[1][1] - H[0][1] * H[1][0];

      F_inv[0][0] = F[1][1];
      F_inv[0][1] = -F[0][1];
      F_inv[1][0] = -F[1][0];
      F_inv[1][1] = F[0][0];
    }
    else
    {
      Jm1 = H[0][0] + H[1][1] + H[2][2];
      Jm1 += H[0][0] * H[1][1] - H[0][1] * H[1][0];
      Jm1 += H[0][0] * H[2][2] - H[0][2] * H[2][0];
      Jm1 += H[1][1] * H[2][2] - H[1][2] * H[2][1];
      Jm1 += H[0][0] * (H[1][1] * H[2][2] - H[1][2] * H[2][1]);
      Jm1 += H[0][1] * (H[1][2] * H[2][0] - H[1][0] * H[2][2]);
      Jm1 += H[0][2] * (H[1][0] * H[2][1] - H[1][1] * H[2][0]);

      for(unsigned int i = 0; i < dim; ++i)
        for(unsigned int j = 0; j < dim; ++j)
        {
          unsigned int const i1 = (i + 1) % dim, i2 = (i + 2) % dim;
          unsigned int const j1 = (j + 1) % dim, j2 = (j + 2) % dim;
          F_inv[i][j] = F[j1][i1] * F[j2][i2] - F[j1][i2] * F[j2][i1];
        }
    }
    for(unsigned int i = 0; i < dim; ++i)
      for(unsigned int j = 0; j < dim; ++j)
        F_inv[i][j] /= Number(1.0) + Jm1;

    Number trace_E = 0.0;
    for(unsigned int i = 0; i < dim; ++i)
      trace_E += H[i][i] + Number(0.5) * multiply(H[i], H[i]);

    // coefficients of the stress and its derivative, see below
    auto const law =
      static_cast<MaterialLawDevice>(static_cast<unsigned int>(cell_data(0, 0, cell)));
    Number const first = parameters(q, 0, cell);
    Number const mu    = parameters(q, 1, cell);
    Number       s_0 = 0.0, c_1 = 0.0, alpha = 0.0, beta = 0.0, lambda = 0.0, mu_svk = 0.0;
    if(law == MaterialLawDevice::StVenantKirchhoff)
    {
      // 2 * mu * E = mu * (F^T * F - I)
      s_0    = first * trace_E - mu;
      lambda = first;
      mu_svk = mu;
    }
    else if(law == MaterialLawDevice::CompressibleNeoHookean)
    {
      s_0   = mu;
      c_1   = Number(2.0) * first * Kokkos::log1p(Jm1) - mu;
      alpha = Number(2.0) * first;
    }
    else
    {
      Number const mu_J_pow = mu * Kokkos::exp(Number(-2.0 / 3.0) * Kokkos::log1p(Jm1));
      Number const J_J_m1   = Jm1 * (Jm1 + Number(2.0));
      Number const I_1      = Number(2.0) * trace_E + Number(3.0);

      s_0   = mu_J_pow;
      c_1   = Number(0.5) * first * J_J_m1 - Number(1.0 / 3.0) * mu_J_pow * I_1;
      alpha = first * (J_J_m1 + Number(1.0)) + Number(2.0 / 9.0) * mu_J_pow * I_1;
      beta  = Number(2.0 / 3.0) * mu_J_pow;
    }

    // Products with row c of F: p(c, a) = F_c * C^(-1) * g_a and t(c, a) = F_c * g_a
    Number p[dim * dim], t[dim * dim];
    for(unsigned int c = 0; c < dim; ++c)
      for(unsigned int a = 0; a < dim; ++a)
      {
        p[c * dim + a] = F_inv[0][c] * g[a][0];
        for(unsigned int i = 1; i < dim; ++i)
          p[c * dim + a] += F_inv[i][c] * g[a][i];
        t[c * dim + a] = multiply(F[c], g[a]);
      }

    // g_a * S * g_b without the part of C^(-1), which cancels out with a part of the derivative
    Number g_g[dim][dim], stress[dim][dim];
    for(unsigned int a = 0; a < dim; ++a)
      for(unsigned int b = 0; b <= a; ++b)
      {
        g_g[a][b] = g_g[b][a] = multiply(g[a], g[b]);

        stress[a][b] = s_0 * g_g[a][b];
        if(law == MaterialLawDevice::StVenantKirchhoff)
          for(unsigned int c = 0; c < dim; ++c)
            stress[a][b] += mu * t[c * dim + a] * t[c * dim + b];
      }

    bool const is_factorized = form.type != Portable::QuadraturePointMapType::Full;
    if(is_factorized)
    {
      bool const is_metric = form.type == Portable::QuadraturePointMapType::FactorizedMetric;

      for(unsigned int i = 0; i < dim * dim; ++i)
        gradient_maps(q, i, cell) = p[i];
      gradient_maps(q, FactorizedMap::first_alpha, cell) = JxW * (is_metric ? lambda : alpha);
      gradient_maps(q, FactorizedMap::first_gamma, cell) = JxW * (is_metric ? mu_svk : -c_1);

      // F * F^T
      if(form.n_tensors > 0)
      {
        Number const factor = is_metric ? Number(1.0) : -JxW * beta;
        for(unsigned int c = 0, entry = FactorizedMap::first_B; c < dim; ++c)
          for(unsigned int k = 0; k <= c; ++k, ++entry)
            gradient_maps(q, entry, cell) = factor * multiply(F[c], F[k]);
      }
    }

    Number map[dim * dim * (dim * dim + 1) / 2];
    if(not(is_factorized))
    {
      unsigned int entry = 0;
      for(unsigned int i = 0; i < dim * dim; ++i)
        for(unsigned int j = 0; j <= i; ++j, ++entry)
        {
          unsigned int const c = i / dim, a = i % dim, k = j / dim, b = j % dim;

          map[entry] = alpha * p[i] * p[j] - beta * (t[i] * p[j] + p[i] * t[j]) -
                       c_1 * p[c * dim + b] * p[k * dim + a];

          if(law == MaterialLawDevice::StVenantKirchhoff)
            map[entry] += lambda * t[i] * t[j] + mu_svk * (g_g[a][b] * multiply(F[c], F[k]) +
                                                           t[c * dim + b] * t[k * dim + a]);
        }
    }

    unsigned int const n_families = static_cast<unsigned int>(cell_data(0, 1, cell));
    for(unsigned int family = 0; family < n_families; ++family)
    {
      Number const k_2          = cell_data(0, 2, cell);
      Number const switch_limit = cell_data(0, 3, cell);
      Number const upper_bound  = cell_data(0, 4, cell);

      unsigned int const first_entry = family * n_entries_fiber;

      Number M_1[dim], H_i[dim][dim];
      for(unsigned int i = 0; i < dim; ++i)
        M_1[i] = fibers(q, first_entry + i, cell);
      for(unsigned int i = 0, entry = first_entry + dim; i < dim; ++i)
        for(unsigned int j = 0; j <= i; ++j, ++entry)
          H_i[i][j] = H_i[j][i] = fibers(q, entry, cell);

      // no contribution of compressed fibers
      Number squared_stretch = 0.0;
      for(unsigned int i = 0; i < dim; ++i)
      {
        Number const F_M_1 = multiply(F[i], M_1);
        squared_stretch += F_M_1 * F_M_1;
      }
      if(squared_stretch < switch_limit)
      {
        if(is_factorized)
          set_tensor_to_zero(q, cell, family);
        continue;
      }

      // E_i = H_i : (C - I) = H_i : (H + H^T + H^T * H)
      Number E_i = 0.0;
      for(unsigned int i = 0; i < dim; ++i)
        for(unsigned int j = 0; j < dim; ++j)
        {
          Number C_minus_I = H[i][j] + H[j][i];
          for(unsigned int k = 0; k < dim; ++k)
            C_minus_I += H[k][i] * H[k][j];
          E_i += H_i[i][j] * C_minus_I;
        }

      Number const argument = k_2 * E_i * E_i;
      Number const c_3 =
        Number(2.0) * parameters(q, 2, cell) *
        (argument < max_argument_exponential ? Kokkos::exp(argument) : upper_bound);
      Number const derivative = Number(2.0) * c_3 * (Number(2.0) * argument + Number(1.0));

      // H_i * g_a
      Number H_g[dim][dim];
      for(unsigned int a = 0; a < dim; ++a)
        for(unsigned int i = 0; i < dim; ++i)
          H_g[a][i] = multiply(H_i[i], g[a]);

      for(unsigned int a = 0; a < dim; ++a)
        for(unsigned int b = 0; b <= a; ++b)
          stress[a][b] += c_3 * E_i * multiply(g[a], H_g[b]);

      if(is_factorized)
      {
        // F * H_i * F^T, where the derivative is not negative
        Number const factor = Kokkos::sqrt(JxW * derivative);

        unsigned int entry = get_first_entry_of_tensor(family);
        for(unsigned int c = 0; c < dim; ++c)
        {
          Number H_F[dim];
          for(unsigned int i = 0; i < dim; ++i)
            H_F[i] = multiply(H_i[i], F[c]);
          for(unsigned int k = 0; k <= c; ++k, ++entry)
            gradient_maps(q, entry, cell) = factor * multiply(F[k], H_F);
        }
      }
      else
      {
        // F_c * H_i * g_a
        Number h[dim * dim];
        for(unsigned int c = 0; c < dim; ++c)
          for(unsigned int a = 0; a < dim; ++a)
            h[c * dim + a] = multiply(F[c], H_g[a]);

        unsigned int entry = 0;
        for(unsigned int i = 0; i < dim * dim; ++i)
          for(unsigned int j = 0; j <= i; ++j, ++entry)
            map[entry] += derivative * h[i] * h[j];
      }
    }

    if(is_factorized)
    {
      for(unsigned int a = 0, entry = FactorizedMap::first_K; a < dim; ++a)
        for(unsigned int b = 0; b <= a; ++b, ++entry)
          gradient_maps(q, entry, cell) = JxW * stress[a][b];

      // cells with less fibers
      for(unsigned int family = n_families; family + 1 < form.n_tensors; ++family)
        set_tensor_to_zero(q, cell, family);
    }
    else
    {
      // the stress couples equal components only
      for(unsigned int c = 0; c < dim; ++c)
        for(unsigned int a = 0; a < dim; ++a)
          for(unsigned int b = 0; b <= a; ++b)
          {
            unsigned int const i = c * dim + a;
            map[i * (i + 1) / 2 + c * dim + b] += stress[a][b];
          }

      for(unsigned int entry = 0; entry < dim * dim * (dim * dim + 1) / 2; ++entry)
        gradient_maps(q, entry, cell) = JxW * map[entry];
    }
  }

private:
  // The first tensor belongs to the isochoric part of the material law.
  static DEAL_II_HOST_DEVICE unsigned int
  get_first_entry_of_tensor(unsigned int const family)
  {
    return FactorizedMap::first_B + (family + 1) * FactorizedMap::n_symmetric;
  }

  DEAL_II_HOST_DEVICE void
  set_tensor_to_zero(int const q, int const cell, unsigned int const family) const
  {
    for(unsigned int i = 0; i < FactorizedMap::n_symmetric; ++i)
      gradient_maps(q, get_first_entry_of_tensor(family) + i, cell) = 0.0;
  }
};

/**
 * Computes the maps for a batch of hypercubes from the displacement, see
 * Portable::Batched::cell_loop(). Does not write to the destination vector.
 */
template<int dim, int degree, typename Number>
struct MaterialTangentCellOperation
{
  static constexpr unsigned int n_q_points = dealii::Utilities::pow(degree + 1, dim);

  typedef Portable::Batched::FEEvaluation<dim, degree, degree + 1, dim, Number> Integrator;

  DEAL_II_HOST_DEVICE void
  operator()(Portable::Batched::BatchedData<dim, Number> const * data,
             dealii::Portable::DeviceVector<Number> const &      displacement,
             dealii::Portable::DeviceVector<Number> &) const
  {
    Integrator integrator(data);

    integrator.read_dof_values(displacement);
    integrator.evaluate(dealii::EvaluationFlags::gradients);

    auto const & shared_data = data->shared_data[0];

    data->for_each_quad_point([&](int const & index) {
      Portable::QuadraturePoint const point = Portable::get_quadrature_point(integrator, index);

      // gradients of the reference coordinates
      Number g[dim][dim];
      for(unsigned int a = 0; a < dim; ++a)
        for(unsigned int i = 0; i < dim; ++i)
          g[a][i] = kernel.geometry(point.q, a * dim + i, point.cell);

      Number H[dim][dim];
      for(unsigned int c = 0; c < dim; ++c)
        for(unsigned int i = 0; i < dim; ++i)
        {
          H[c][i] = shared_data.gradients(index, 0, c) * g[0][i];
          for(unsigned int a = 1; a < dim; ++a)
            H[c][i] += shared_data.gradients(index, a, c) * g[a][i];
        }

      kernel.compute(point.q, point.cell, g, kernel.geometry(point.q, dim * dim, point.cell), H);
    });
  }

  MaterialTangentKernel<dim, Number> kernel;
};

/**
 * Computes the maps for general types of cells from the displacement, see
 * Portable::GeneralMatrixFree::evaluate_cells().
 */
template<int dim, typename Number>
struct MaterialTangentKernelGeneral
{
  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    dealii::EvaluationFlags::gradients;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate =
    dealii::EvaluationFlags::nothing;

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, unsigned int const q) const
  {
    if(q >= n_stored)
      return;

    auto const gradient         = integrator.get_gradient(q);
    auto const inverse_jacobian = integrator.inverse_jacobian(q);

    Number g[dim][dim], H[dim][dim];
    for(unsigned int i = 0; i < dim; ++i)
      for(unsigned int j = 0; j < dim; ++j)
      {
        g[i][j] = inverse_jacobian[j][i];
        H[i][j] = gradient[i][j];
      }

    kernel.compute(q, integrator.get_current_cell_index() - first_cell, g, integrator.JxW(q), H);
  }

  MaterialTangentKernel<dim, Number, Kokkos::LayoutRight> kernel;

  // first cell with this finite element
  unsigned int first_cell = 0;

  // number of quadrature points for which the maps are stored
  unsigned int n_stored = 0;
};

template<int dim, typename Number>
class MaterialTangentEvaluator : public Portable::QuadraturePointMapEvaluator<dim, Number>
{
public:
  typedef Portable::QuadraturePointMapEvaluator<dim, Number> Base;
  typedef typename Base::GradientMaps                        GradientMaps;
  typedef typename Base::ValueFactors                        ValueFactors;

  typedef MaterialTangentKernel<dim, Number> Kernel;

  typedef dealii::AlignedVector<dealii::VectorizedArray<Number>> LocalVector;

  MaterialTangentEvaluator(NonLinearOperator<dim, Number> const & operator_host)
    : operator_host(operator_host)
  {
    dealii::MatrixFree<dim, Number> const & matrix_free = operator_host.get_matrix_free();

    bool has_st_venant_kirchhoff = false, has_other_law = false, has_isochoric_part = false;
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    {
      auto const & material = operator_host.get_material_in_cell(matrix_free, batch);
      auto const   law      = material.get_law_device();

      if(law == MaterialLawDevice::StVenantKirchhoff)
        has_st_venant_kirchhoff = true;
      else
        has_other_law = true;
      if(law == MaterialLawDevice::IncompressibleNeoHookean)
        has_isochoric_part = true;

      n_families = std::max(n_families, material.get_fiber_parameters_device().n_families);
      parameters_may_change = parameters_may_change or material.parameters_may_change();
    }

    // All ranks have to do the same.
    auto const max = [&](unsigned int const value) {
      return dealii::Utilities::MPI::max(value,
                                         matrix_free.get_dof_handler().get_mpi_communicator());
    };
    n_families              = max(n_families);
    parameters_may_change   = max(parameters_may_change) == 1;
    has_st_venant_kirchhoff = max(has_st_venant_kirchhoff) == 1;
    has_other_law           = max(has_other_law) == 1;
    has_isochoric_part      = max(has_isochoric_part) == 1;

    if(not(has_st_venant_kirchhoff))
    {
      kernel.form.type      = Portable::QuadraturePointMapType::FactorizedIdentity;
      kernel.form.n_tensors = (has_isochoric_part or n_families > 0) ? 1 + n_families : 0;
    }
    else if(not(has_other_law))
    {
      kernel.form.type      = Portable::QuadraturePointMapType::FactorizedMetric;
      kernel.form.n_tensors = 1;
    }
  }

  Portable::QuadraturePointMapForm
  get_form() const final
  {
    return kernel.form;
  }

  static bool
  is_implemented(NonLinearOperator<dim, Number> const & operator_host)
  {
    // the reference configuration must not change
    bool implemented = operator_host.get_data().problem_type != ProblemType::InverseAnalysis;

    if(implemented)
    {
      dealii::MatrixFree<dim, Number> const & matrix_free = operator_host.get_matrix_free();
      for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
        if(operator_host.get_material_in_cell(matrix_free, batch).get_law_device() ==
           MaterialLawDevice::NotImplemented)
          implemented = false;
    }

    return dealii::Utilities::MPI::min(
             static_cast<unsigned int>(implemented),
             operator_host.get_matrix_free().get_dof_handler().get_mpi_communicator()) == 1;
  }

  void
  evaluate(GradientMaps const &                      gradient_maps,
           ValueFactors const &                      value_factors,
           Portable::MatrixFree<dim, Number> const & matrix_free) final
  {
    dealii::MatrixFree<dim, Number> const & matrix_free_host = operator_host.get_matrix_free();

    unsigned int const dof_index  = operator_host.get_data().dof_index_inhomogeneous;
    unsigned int const quad_index = operator_host.get_data().quad_index;
    unsigned int const n_q_points = matrix_free_host.get_n_q_points(quad_index);

    auto const copy = [&](auto & view, unsigned int const n_entries, auto const & fill) {
      copy_data(view, n_q_points, n_entries, matrix_free, fill);
    };

    if(not(initialized))
    {
      copy_geometry(copy);
      copy_data(kernel.cell_data, 1, Kernel::n_entries_cell, matrix_free, FillCellData{*this});
      copy(kernel.fibers, n_families * Kernel::n_entries_fiber, FillFibers{*this, n_q_points});

      // The constraints of the displacement do not contain the Dirichlet boundary conditions. The
      // cells are numbered as in `matrix_free`.
      matrix_free_displacement.reinit(matrix_free_host,
                                      matrix_free_host.get_affine_constraints(dof_index),
                                      dof_index,
                                      quad_index,
                                      dealii::EvaluationFlags::gradients,
                                      false /* copy_geometry */);
      matrix_free_displacement.initialize_dof_vector(displacement);
    }
    if(not(initialized) or parameters_may_change)
      copy(kernel.parameters, get_n_parameters(), FillParameters{*this, n_q_points});
    initialized = true;

    kernel.density       = get_density();
    kernel.gradient_maps = gradient_maps;
    kernel.value_factors = value_factors;

    evaluate_for_degree<1>(matrix_free_host.get_dof_handler(dof_index).get_fe().degree);

    // the maps belong to the operator
    kernel.gradient_maps = GradientMaps();
    kernel.value_factors = ValueFactors();
  }

  void
  evaluate(std::vector<Portable::QuadraturePointMapCells<Number> *> const & cells) final
  {
    dealii::MatrixFree<dim, Number> const & matrix_free = operator_host.get_matrix_free();

    unsigned int const dof_index = operator_host.get_data().dof_index_inhomogeneous;

    if(matrix_free_general == nullptr)
    {
      typedef Portable::GeneralMatrixFree<dim, dim, Number> GeneralMatrixFree;

      typename GeneralMatrixFree::AdditionalData additional_data;
      additional_data.inner_faces    = false;
      additional_data.boundary_faces = false;

      matrix_free_general = std::make_shared<GeneralMatrixFree>();
      matrix_free_general->initialize(matrix_free,
                                      matrix_free.get_affine_constraints(dof_index),
                                      dof_index,
                                      operator_host.get_data().quad_index,
                                      additional_data);

      kernels_general.resize(cells.size());
    }

    Portable::RankGroup const & group = matrix_free_general->get_group();

    std::vector<MaterialTangentKernelGeneral<dim, Number>> kernels;

    unsigned int first_cell = 0;
    for(unsigned int i = 0; i < cells.size(); ++i)
    {
      Portable::QuadraturePointMapCells<Number> & cell_data = *cells[i];
      KernelData &                                data      = kernels_general[i];

      unsigned int const n_q_points = cell_data.n_q_points;

      if(not(data.initialized))
      {
        bool is_constant = cell_data.shape_gradients_are_constant;
        for(unsigned int const batch : cell_data.batches)
          if(matrix_free.get_mapping_info().get_cell_type(batch) >
             dealii::internal::MatrixFreeFunctions::affine)
            is_constant = false;

        copy_data(
          data.kernel.cell_data, 1, Kernel::n_entries_cell, cell_data, group, FillCellData{*this});
        if(not(copy_data(data.kernel.fibers,
                         n_q_points,
                         n_families * Kernel::n_entries_fiber,
                         cell_data,
                         group,
                         FillFibers{*this, n_q_points})))
          is_constant = false;

        data.is_constant_without_parameters = is_constant;
      }
      if(not(data.initialized) or parameters_may_change)
      {
        bool const is_constant = copy_data(data.kernel.parameters,
                                           n_q_points,
                                           get_n_parameters(),
                                           cell_data,
                                           group,
                                           FillParameters{*this, n_q_points});

        cell_data.is_constant = not(dealii::Utilities::MPI::logical_or(
          not(is_constant and data.is_constant_without_parameters), group.get_communicator()));
      }
      data.initialized = true;

      unsigned int const n_stored = cell_data.is_constant ? 1 : n_q_points;

      if(group.is_owner() and (cell_data.gradient_maps.extent(0) != cell_data.n_cells or
                               cell_data.gradient_maps.extent(2) != n_stored))
        allocate_maps(cell_data, n_stored);

      kernels.push_back({data.kernel, first_cell, n_stored});

      auto & kernel_i        = kernels.back().kernel;
      kernel_i.form          = kernel.form;
      kernel_i.density       = get_density();
      kernel_i.gradient_maps = decltype(kernel_i.gradient_maps)(cell_data.gradient_maps.data(),
                                                                cell_data.gradient_maps.extent(2),
                                                                cell_data.gradient_maps.extent(1),
                                                                cell_data.gradient_maps.extent(0));
      kernel_i.value_factors = decltype(kernel_i.value_factors)(cell_data.value_factors.data(),
                                                                cell_data.value_factors.extent(1),
                                                                cell_data.value_factors.extent(0));

      first_cell += cell_data.n_cells;
    }

    AssertThrow(first_cell == matrix_free_general->n_cells(), dealii::ExcInternalError());

    matrix_free_general->evaluate_cells(kernels, operator_host.get_solution_linearization());
  }

private:
  /**
   * Computes the maps of all hypercubes from the displacement.
   */
  template<int degree>
  void
  evaluate_for_degree(unsigned int const degree_runtime)
  {
    if(degree_runtime == degree)
    {
      matrix_free_displacement.get_group_partitioner()->copy_to_device(
        displacement, operator_host.get_solution_linearization());
      matrix_free_displacement.set_coupled_values(displacement);
      displacement.update_ghost_values();

      // cell loop without communication
      auto cell_loop_data        = matrix_free_displacement.get_cell_loop_data();
      cell_loop_data.partitioner = nullptr;

      Portable::Batched::cell_loop(cell_loop_data,
                                   MaterialTangentCellOperation<dim, degree, Number>{kernel},
                                   displacement,
                                   displacement,
                                   Portable::Batched::default_batch_size(
                                     dealii::Utilities::pow(degree + 1, dim - 1)));
    }
    else if constexpr(degree < Portable::max_degree_quadrature_point_operator)
      evaluate_for_degree<degree + 1>(degree_runtime);
    else
      AssertThrow(false, dealii::ExcMessage("Polynomial degree is not implemented on the device."));
  }

  /**
   * The following functors compute data of a cell batch on the CPU, where entry i in quadrature
   * point q has the index i * n_q_points + q.
   */
  struct FillCellData
  {
    void
    operator()(unsigned int const batch, LocalVector & data) const
    {
      auto const & material =
        evaluator.operator_host.get_material_in_cell(evaluator.operator_host.get_matrix_free(),
                                                     batch);
      auto const parameters = material.get_fiber_parameters_device();

      data[0] = static_cast<Number>(static_cast<unsigned int>(material.get_law_device()));
      data[1] = static_cast<Number>(parameters.n_families);
      data[2] = static_cast<Number>(parameters.k_2);
      data[3] = static_cast<Number>(parameters.switch_limit);
      data[4] = static_cast<Number>(parameters.upper_bound_exponential);
    }

    MaterialTangentEvaluator const & evaluator;
  };

  struct FillFibers
  {
    void
    operator()(unsigned int const batch, LocalVector & data) const
    {
      auto const & material =
        evaluator.operator_host.get_material_in_cell(evaluator.operator_host.get_matrix_free(),
                                                     batch);

      for(unsigned int family = 0; family < evaluator.n_families; ++family)
      {
        auto * const values = data.data() + family * Kernel::n_entries_fiber * n_q_points;

        for(unsigned int q = 0; q < n_q_points; ++q)
          if(family < material.get_fiber_parameters_device().n_families)
          {
            auto const [M_1, H_i] = material.get_fiber_data_device(family, batch, q);

            unsigned int entry = 0;
            for(unsigned int i = 0; i < dim; ++i, ++entry)
              values[entry * n_q_points + q] = M_1[i];
            for(unsigned int i = 0; i < dim; ++i)
              for(unsigned int j = 0; j <= i; ++j, ++entry)
                values[entry * n_q_points + q] = H_i[i][j];
          }
          else
          {
            for(unsigned int entry = 0; entry < Kernel::n_entries_fiber; ++entry)
              values[entry * n_q_points + q] = Number(0.0);
          }
      }
    }

    MaterialTangentEvaluator const & evaluator;
    unsigned int const               n_q_points;
  };

  struct FillParameters
  {
    void
    operator()(unsigned int const batch, LocalVector & data) const
    {
      auto const & material =
        evaluator.operator_host.get_material_in_cell(evaluator.operator_host.get_matrix_free(),
                                                     batch);

      for(unsigned int q = 0; q < n_q_points; ++q)
      {
        auto const parameters = material.get_parameters_device(batch, q);
        for(unsigned int i = 0; i < evaluator.get_n_parameters(); ++i)
          data[i * n_q_points + q] = parameters[i];
      }
    }

    MaterialTangentEvaluator const & evaluator;
    unsigned int const               n_q_points;
  };

  unsigned int
  get_n_parameters() const
  {
    // the last parameter is only needed for fibers
    return n_families > 0 ? 3 : 2;
  }

  Number
  get_density() const
  {
    return operator_host.get_scaling_factor_mass_operator() * operator_host.get_data().density;
  }

  /**
   * Allocates the view if necessary and copies the data of all cells computed by `fill`.
   */
  template<typename Fill>
  void
  copy_data(typename Kernel::QuadraturePointData &    view,
            unsigned int const                        n_q_points,
            unsigned int const                        n_entries,
            Portable::MatrixFree<dim, Number> const & matrix_free,
            Fill const &                              fill) const
  {
    if(matrix_free.get_group_partitioner()->get_group().is_owner() and
       (view.extent(0) != n_q_points or view.extent(1) != n_entries or
        view.extent(2) != matrix_free.n_cells()))
      view = typename Kernel::QuadraturePointData(Kokkos::view_alloc("MaterialTangentEvaluator",
                                                                     Kokkos::WithoutInitializing),
                                                  n_q_points,
                                                  n_entries,
                                                  matrix_free.n_cells());

    Portable::copy_cell_data_to_device<dim, Number>({{view.data(), n_q_points * n_entries}},
                                                    operator_host.get_matrix_free(),
                                                    matrix_free,
                                                    fill);
  }

  /**
   * Same for general types of cells. Returns whether the data is the same in all quadrature points
   * of every cell of this rank.
   */
  template<typename View, typename Fill>
  bool
  copy_data(View &                                            view,
            unsigned int const                                n_q_points,
            unsigned int const                                n_entries,
            Portable::QuadraturePointMapCells<Number> const & cells,
            Portable::RankGroup const &                       group,
            Fill const &                                      fill) const
  {
    if(n_entries == 0)
      return true;

    auto const view_host = Portable::create_shared_view(
      group, view, "MaterialTangentEvaluator", n_q_points, n_entries, cells.n_cells);

    LocalVector data(n_q_points * n_entries);

    bool         is_constant = true;
    unsigned int cell        = cells.first_cell;
    for(unsigned int const batch : cells.batches)
    {
      fill(batch, data);

      unsigned int const n_filled =
        operator_host.get_matrix_free().n_active_entries_per_cell_batch(batch);
      for(unsigned int q = 0; q < n_q_points; ++q)
        for(unsigned int i = 0; i < n_entries; ++i)
          for(unsigned int v = 0; v < n_filled; ++v)
          {
            Number const value        = data[i * n_q_points + q][v];
            view_host(q, i, cell + v) = value;
            if(value != data[i * n_q_points][v])
              is_constant = false;
          }

      cell += n_filled;
    }
    view_host.copy_to_device(view);

    return is_constant;
  }

  void
  allocate_maps(Portable::QuadraturePointMapCells<Number> & cells,
                unsigned int const                          n_stored) const
  {
    typedef Portable::QuadraturePointMap<dim, dim>      Map;
    typedef Portable::FactorizedQuadraturePointMap<dim> FactorizedMap;

    // free the memory first
    cells.gradient_maps = {};
    cells.value_factors = {};

    unsigned int const n_entries = kernel.form.type == Portable::QuadraturePointMapType::Full ?
                                     Map::n_entries :
                                     FactorizedMap::get_n_entries(kernel.form.n_tensors);

    cells.gradient_maps = decltype(
      cells.gradient_maps)(Kokkos::view_alloc("gradient_maps", Kokkos::WithoutInitializing),
                           cells.n_cells,
                           n_entries,
                           n_stored);
    if(cells.with_values)
      cells.value_factors = decltype(cells.value_factors)(
        Kokkos::view_alloc("value_factors", Kokkos::WithoutInitializing), cells.n_cells, n_stored);
  }

  template<typename Copy>
  void
  copy_geometry(Copy const & copy)
  {
    CellIntegrator<dim, dim, Number> integrator(operator_host.get_matrix_free(),
                                                operator_host.get_data().dof_index_inhomogeneous,
                                                operator_host.get_data().quad_index);

    unsigned int const n_q_points = integrator.n_q_points;

    copy(kernel.geometry,
         Kernel::n_entries_geometry,
         [&](unsigned int const batch, LocalVector & data) {
           integrator.reinit(batch);
           for(unsigned int q = 0; q < n_q_points; ++q)
           {
             auto const inverse_jacobian = integrator.inverse_jacobian(q);
             for(unsigned int a = 0; a < dim; ++a)
               for(unsigned int i = 0; i < dim; ++i)
                 data[(a * dim + i) * n_q_points + q] = inverse_jacobian[i][a];
             data[dim * dim * n_q_points + q] = integrator.JxW(q);
           }
         });
  }

  NonLinearOperator<dim, Number> const & operator_host;

  bool initialized = false, parameters_may_change = false;

  // maximum number of fiber families of all materials
  unsigned int n_families = 0;

  Kernel kernel;

  // hypercubes: evaluation of the displacement, where the vector is kept since the allocation of
  // memory on the device takes longer than the evaluation
  Portable::MatrixFree<dim, Number>                      matrix_free_displacement;
  typename Portable::MatrixFree<dim, Number>::VectorType displacement;

  // general types of cells: evaluation of the displacement, and data for each finite element
  struct KernelData
  {
    bool initialized = false;

    // whether everything except for the parameters is the same in all quadrature points
    bool is_constant_without_parameters = false;

    MaterialTangentKernel<dim, Number, Kokkos::LayoutRight> kernel;
  };

  std::shared_ptr<Portable::GeneralMatrixFree<dim, dim, Number>> matrix_free_general;

  std::vector<KernelData> kernels_general;
};

template<int dim, typename Number>
std::shared_ptr<Portable::QuadraturePointMapEvaluator<dim, Number>>
create_material_tangent_evaluator(NonLinearOperator<dim, Number> const & operator_host)
{
  if(MaterialTangentEvaluator<dim, Number>::is_implemented(operator_host))
    return std::make_shared<MaterialTangentEvaluator<dim, Number>>(operator_host);
  else
    return nullptr;
}

template std::shared_ptr<Portable::QuadraturePointMapEvaluator<2, float>>
create_material_tangent_evaluator(NonLinearOperator<2, float> const &);
template std::shared_ptr<Portable::QuadraturePointMapEvaluator<2, double>>
create_material_tangent_evaluator(NonLinearOperator<2, double> const &);
template std::shared_ptr<Portable::QuadraturePointMapEvaluator<3, float>>
create_material_tangent_evaluator(NonLinearOperator<3, float> const &);
template std::shared_ptr<Portable::QuadraturePointMapEvaluator<3, double>>
create_material_tangent_evaluator(NonLinearOperator<3, double> const &);

} // namespace Structure
} // namespace ExaDG
