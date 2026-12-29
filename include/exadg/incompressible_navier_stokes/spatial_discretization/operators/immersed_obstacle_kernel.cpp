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

// deal.II
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/grid/grid_tools.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_kernel.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/matrix_free/n_q_points.h>

namespace ExaDG
{
namespace IncNS
{
namespace Operators
{
template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::reinit(
  dealii::MatrixFree<dim, Number> const &      matrix_free_in,
  unsigned int const                           dof_index_in,
  unsigned int const                           quad_index_in,
  std::shared_ptr<ImmersedObstacle<dim> const> obstacle_in)
{
  matrix_free = &matrix_free_in;
  dof_index   = dof_index_in;
  quad_index  = quad_index_in;
  obstacle    = obstacle_in;

  AssertThrow(obstacle != nullptr, dealii::ExcMessage("Obstacle is not specified."));

  n_q_points_max = get_max_n_q_points(*matrix_free, quad_index);
  values.resize(n_q_points_max);
  flux.resize(n_q_points_max);

  if(obstacle->get_type() == ImmersedObstacleType::SeedPoints)
  {
    AssertThrow(matrix_free->get_mg_level() == dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage(
                  "Seed points are only located in active cells. Set the parameter "
                  "GridData::create_coarse_triangulations = true to use h-multigrid."));

    auto const & fe_collection = matrix_free->get_dof_handler(dof_index).get_fe_collection();
    quadrature_to_dofs.resize(fe_collection.size());
    scalar_fe.resize(fe_collection.size());
    for(unsigned int i = 0; i < fe_collection.size(); ++i)
    {
      auto const & fe = fe_collection[i];
      if(fe.reference_cell().is_hyper_cube())
        continue;

      if(fe.base_element(0).n_components() == 1)
        scalar_fe[i] = fe.base_element(0).clone();
      else
        scalar_fe[i] = std::make_shared<dealii::FE_SimplexDGP<dim>>(fe.degree);

      // pseudo-inverse of the values of the shape functions in the quadrature points
      auto const &               quadrature = matrix_free->get_quadrature(quad_index, i);
      unsigned int const         n_dofs     = scalar_fe[i]->n_dofs_per_cell();
      dealii::FullMatrix<double> shape_values(quadrature.size(), n_dofs);
      for(unsigned int q = 0; q < quadrature.size(); ++q)
        for(unsigned int j = 0; j < n_dofs; ++j)
          shape_values(q, j) = scalar_fe[i]->shape_value(j, quadrature.point(q));

      AssertThrow(quadrature.size() >= n_dofs,
                  dealii::ExcMessage("The quadrature points do not determine the velocity."));

      dealii::FullMatrix<double> normal_matrix(n_dofs, n_dofs);
      shape_values.Tmmult(normal_matrix, shape_values);
      normal_matrix.gauss_jordan();
      quadrature_to_dofs[i].reinit(n_dofs, quadrature.size());
      normal_matrix.mTmult(quadrature_to_dofs[i], shape_values);
    }
  }

  update();
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::set_time(double const time_in)
{
  if(time != time_in)
  {
    time = time_in;
    if(obstacle->is_time_dependent())
      update();
  }
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::update_after_grid_motion()
{
  update();
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::update()
{
  ++version;

  index_covered.assign(matrix_free->n_cell_batches() + matrix_free->n_ghost_cell_batches(),
                       dealii::numbers::invalid_unsigned_int);
  covered_batches.clear();
  covered_cells.assign(matrix_free->get_dof_handler(dof_index).get_triangulation().n_active_cells(),
                       false);

  if(obstacle->get_type() == ImmersedObstacleType::Mask)
    update_mask();
  else
    update_seed_points();
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::update_mask()
{
  average_coefficient.clear();
  coefficient.clear();
  flux_obstacle_velocity.clear();

  bool const active_cells = matrix_free->get_mg_level() == dealii::numbers::invalid_unsigned_int;

  std::vector<scalar> sigma(n_q_points_max);

  // The coefficients are also needed in ghost cells, e.g., for face terms of other operators.
  CellIntegratorMixed<dim, dim, Number> integrator_mixed(*matrix_free, dof_index, quad_index);
  for(unsigned int cell = 0; cell < index_covered.size(); ++cell)
  {
    integrator_mixed.reinit(cell);
    IntegratorCell & integrator = integrator_mixed.get();

    unsigned int const n_lanes = matrix_free->n_active_entries_per_cell_batch(cell);

    bool   covered  = false;
    scalar volume   = Number(0.0);
    scalar integral = Number(0.0);
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      sigma[q]                                 = Number(0.0);
      dealii::Point<dim, scalar> const point_q = integrator.quadrature_point(q);
      for(unsigned int v = 0; v < n_lanes; ++v)
      {
        dealii::Point<dim> point;
        for(unsigned int d = 0; d < dim; ++d)
          point[d] = point_q[d][v];
        sigma[q][v] = obstacle->get_coefficient(point, time);
        if(sigma[q][v] > Number(0.0))
        {
          covered = true;
          if(active_cells and cell < matrix_free->n_cell_batches())
            covered_cells[matrix_free->get_cell_iterator(cell, v)->active_cell_index()] = true;
        }
      }
      volume += integrator.JxW(q);
      integral += sigma[q] * integrator.JxW(q);
    }

    if(not covered)
      continue;

    index_covered[cell] = covered_batches.size();
    covered_batches.push_back(cell);

    for(unsigned int v = n_lanes; v < scalar::size(); ++v)
      volume[v] = Number(1.0);
    average_coefficient.push_back(integral / volume);

    for(unsigned int q = 0; q < n_q_points_max; ++q)
    {
      vector velocity;
      if(q < integrator.n_q_points)
      {
        dealii::Point<dim, scalar> const point_q = integrator.quadrature_point(q);
        for(unsigned int v = 0; v < n_lanes; ++v)
        {
          dealii::Point<dim> point;
          for(unsigned int d = 0; d < dim; ++d)
            point[d] = point_q[d][v];
          dealii::Tensor<1, dim> const u = obstacle->get_velocity(point, time);
          for(unsigned int d = 0; d < dim; ++d)
            velocity[d][v] = sigma[q][v] * u[d];
        }
      }
      coefficient.push_back(q < integrator.n_q_points ? sigma[q] : scalar(Number(0.0)));
      flux_obstacle_velocity.push_back(velocity);
    }
  }
}

template<int dim, typename Number>
ImmersedObstaclePoints<dim>
ImmersedObstacleKernel<dim, Number>::get_points_of_mask() const
{
  AssertThrow(obstacle->get_type() == ImmersedObstacleType::Mask,
              dealii::ExcMessage("This function is only implemented for the mask."));

  ImmersedObstaclePoints<dim> points;

  CellIntegratorMixed<dim, dim, Number> integrator_mixed(*matrix_free, dof_index, quad_index);
  for(unsigned int i = 0; i < covered_batches.size(); ++i)
  {
    unsigned int const cell = covered_batches[i];
    if(cell >= matrix_free->n_cell_batches())
      continue;

    integrator_mixed.reinit(cell);
    IntegratorCell & integrator = integrator_mixed.get();

    for(unsigned int v = 0; v < matrix_free->n_active_entries_per_cell_batch(cell); ++v)
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        double const sigma = coefficient[i * n_q_points_max + q][v];
        if(sigma <= 0.0)
          continue;

        dealii::Point<dim, scalar> const point_q = integrator.quadrature_point(q);
        dealii::Point<dim>               point;
        for(unsigned int d = 0; d < dim; ++d)
          point[d] = point_q[d][v];

        double const volume = integrator.JxW(q)[v];
        points.positions.push_back(point);
        points.coefficients.push_back(sigma * volume);
        points.volumes.push_back(volume);
        points.velocities.push_back(dealii::Tensor<1, dim>());
      }
  }

  return points;
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::compute_basis(std::vector<double> &      basis_point,
                                                   dealii::Point<dim> const & unit_point,
                                                   unsigned int const         fe_index) const
{
  if(scalar_fe[fe_index] == nullptr)
  {
    dealii::Quadrature<1> const & quadrature =
      matrix_free->get_mapping_info().cell_data[quad_index].descriptor[fe_index].quadrature_1d;
    unsigned int const n = quadrature.size();
    basis_point.resize(dim * n);
    for(unsigned int d = 0; d < dim; ++d)
      for(unsigned int i = 0; i < n; ++i)
      {
        double value = 1.0;
        for(unsigned int j = 0; j < n; ++j)
          if(j != i)
            value *= (unit_point[d] - quadrature.point(j)[0]) /
                     (quadrature.point(i)[0] - quadrature.point(j)[0]);
        basis_point[d * n + i] = value;
      }
  }
  else
  {
    auto const & matrix = quadrature_to_dofs[fe_index];
    basis_point.assign(matrix.n(), 0.0);
    for(unsigned int i = 0; i < matrix.m(); ++i)
    {
      double const shape_value = scalar_fe[fe_index]->shape_value(i, unit_point);
      for(unsigned int q = 0; q < matrix.n(); ++q)
        basis_point[q] += shape_value * matrix(i, q);
    }
  }
}

namespace
{
// values of L_q in all quadrature points from the values of the one-dimensional polynomials
template<int dim, typename T>
void
expand_basis(std::vector<T> & full, T const * basis, unsigned int const n)
{
  if(n == 0)
    return;

  unsigned int const n_z = dim == 3 ? n : 1;
  for(unsigned int k = 0, q = 0; k < n_z; ++k)
    for(unsigned int j = 0; j < n; ++j)
    {
      T const factor = dim == 3 ? basis[2 * n + k] * basis[n + j] : basis[n + j];
      for(unsigned int i = 0; i < n; ++i, ++q)
        full[q] = basis[i] * factor;
    }
}
} // namespace

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::update_seed_points()
{
  average_coefficient.clear();
  inverse_JxW.clear();
  flux_obstacle_velocity.clear();
  batch_data.clear();
  coefficients.clear();
  basis.clear();

  ImmersedObstaclePoints<dim> const points = obstacle->get_points(time);
  AssertThrow(points.positions.size() == points.coefficients.size() and
                points.positions.size() == points.velocities.size(),
              dealii::ExcMessage("Sizes of positions, coefficients, and velocities differ."));

  auto const & tria = matrix_free->get_dof_handler(dof_index).get_triangulation();

  remote_point_evaluation.reinit(points.positions, tria, *matrix_free->get_mapping_info().mapping);

  // cell batch and lane of the active cells
  std::vector<std::pair<unsigned int, unsigned int>> cell_to_batch(
    tria.n_active_cells(), {dealii::numbers::invalid_unsigned_int, 0});
  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
    for(unsigned int v = 0; v < matrix_free->n_active_entries_per_cell_batch(cell); ++v)
      cell_to_batch[matrix_free->get_cell_iterator(cell, v)->active_cell_index()] = {cell, v};

  struct PointData
  {
    dealii::Point<dim>     unit_point;
    double                 coefficient;
    dealii::Tensor<1, dim> velocity;
  };
  std::vector<std::array<std::vector<PointData>, scalar::size()>> batch_points(
    matrix_free->n_cell_batches());

  // Points on faces are found in several cells, which share the coefficient.
  std::vector<unsigned int> const &       point_ptrs = remote_point_evaluation.get_point_ptrs();
  std::vector<dealii::Tensor<1, dim + 1>> input(points.positions.size());
  for(unsigned int p = 0; p < points.positions.size(); ++p)
  {
    unsigned int const n_cells = point_ptrs[p + 1] - point_ptrs[p];
    input[p][0]                = n_cells > 0 ? points.coefficients[p] / n_cells : 0.0;
    for(unsigned int d = 0; d < dim; ++d)
      input[p][1 + d] = points.velocities[p][d];
  }

  remote_point_evaluation.template process_and_evaluate<dealii::Tensor<1, dim + 1>>(
    input,
    [&](dealii::ArrayView<dealii::Tensor<1, dim + 1> const> const & data, auto const & cell_data) {
      for(unsigned int const i : cell_data.cell_indices())
      {
        auto const cell          = cell_data.get_active_cell_iterator(i);
        auto const [batch, lane] = cell_to_batch[cell->active_cell_index()];
        AssertThrow(batch != dealii::numbers::invalid_unsigned_int, dealii::ExcInternalError());

        auto const unit_points = cell_data.get_unit_points(i);
        auto const cell_values = cell_data.get_data_view(i, data);
        for(unsigned int p = 0; p < unit_points.size(); ++p)
        {
          PointData point;
          point.unit_point  = unit_points[p];
          point.coefficient = cell_values[p][0];
          for(unsigned int d = 0; d < dim; ++d)
            point.velocity[d] = cell_values[p][1 + d];
          batch_points[batch][lane].push_back(point);
        }
        covered_cells[cell->active_cell_index()] = true;
      }
    });

  CellIntegratorMixed<dim, dim, Number> integrator_mixed(*matrix_free, dof_index, quad_index);

  std::vector<double> basis_point;
  std::vector<double> full_point(n_q_points_max);

  for(unsigned int cell = 0; cell < matrix_free->n_cell_batches(); ++cell)
  {
    unsigned int n_entries = 0;
    for(auto const & lane_points : batch_points[cell])
      n_entries = std::max(n_entries, static_cast<unsigned int>(lane_points.size()));
    if(n_entries == 0)
      continue;

    index_covered[cell] = covered_batches.size();
    covered_batches.push_back(cell);

    integrator_mixed.reinit(cell);
    IntegratorCell &   integrator = integrator_mixed.get();
    unsigned int const n_lanes    = matrix_free->n_active_entries_per_cell_batch(cell);
    unsigned int const fe_index =
      matrix_free->get_cell_active_fe_index({cell, cell + 1}, dof_index);

    scalar volume = Number(0.0);
    for(unsigned int q = 0; q < n_q_points_max; ++q)
    {
      scalar inverse = Number(0.0);
      if(q < integrator.n_q_points)
      {
        scalar const JxW = integrator.JxW(q);
        volume += JxW;
        for(unsigned int v = 0; v < n_lanes; ++v)
          inverse[v] = Number(1.0) / JxW[v];
      }
      inverse_JxW.push_back(inverse);
    }

    BatchData data;
    data.n_q_points          = integrator.n_q_points;
    data.n_entries           = n_entries;
    data.use_matrix          = 2 * n_entries > data.n_q_points;
    data.offset_coefficients = coefficients.size();
    data.offset_basis        = basis.size();
    if(scalar_fe[fe_index] == nullptr)
      data.n_q_points_1d = matrix_free->get_mapping_info()
                             .cell_data[quad_index]
                             .descriptor[fe_index]
                             .quadrature_1d.size();

    scalar              integral = Number(0.0);
    std::vector<vector> flux_velocity(n_q_points_max);

    unsigned int const                              n_q = data.n_q_points;
    std::vector<std::array<double, scalar::size()>> matrix(data.use_matrix ? n_q * n_q : 0);
    for(auto & entry : matrix)
      entry.fill(0.0);

    for(unsigned int e = 0; e < n_entries; ++e)
    {
      scalar              c = Number(0.0);
      std::vector<scalar> basis_batch;
      for(unsigned int v = 0; v < scalar::size(); ++v)
      {
        if(e >= batch_points[cell][v].size())
          continue;

        PointData const & point = batch_points[cell][v][e];
        compute_basis(basis_point, point.unit_point, fe_index);
        if(basis_batch.empty())
          basis_batch.assign(basis_point.size(), scalar(Number(0.0)));

        c[v] = point.coefficient;
        for(unsigned int i = 0; i < basis_point.size(); ++i)
          basis_batch[i][v] = basis_point[i];

        if(data.n_q_points_1d > 0)
          expand_basis<dim>(full_point, basis_point.data(), data.n_q_points_1d);
        else
          std::copy(basis_point.begin(), basis_point.end(), full_point.begin());

        for(unsigned int q = 0; q < n_q; ++q)
          for(unsigned int d = 0; d < dim; ++d)
            flux_velocity[q][d][v] += point.coefficient * full_point[q] * point.velocity[d];

        if(data.use_matrix)
          for(unsigned int q = 0; q < n_q; ++q)
            for(unsigned int r = 0; r < n_q; ++r)
              matrix[q * n_q + r][v] += point.coefficient * full_point[q] * full_point[r];
      }

      integral += c;
      if(not data.use_matrix)
      {
        coefficients.push_back(c);
        for(scalar const & value : basis_batch)
          basis.push_back(value);
      }
    }

    for(auto const & entry : matrix)
    {
      scalar value;
      for(unsigned int v = 0; v < scalar::size(); ++v)
        value[v] = entry[v];
      basis.push_back(value);
    }

    for(unsigned int v = n_lanes; v < scalar::size(); ++v)
      volume[v] = Number(1.0);
    average_coefficient.push_back(integral / volume);

    std::size_t const offset = index_covered[cell] * std::size_t(n_q_points_max);
    for(unsigned int q = 0; q < n_q_points_max; ++q)
      flux_obstacle_velocity.push_back(flux_velocity[q] * inverse_JxW[offset + q]);

    batch_data.push_back(data);
  }
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::compute_volume_flux(IntegratorCell const & integrator,
                                                         unsigned int const     cell) const
{
  unsigned int const index  = index_covered[cell];
  std::size_t const  offset = index * std::size_t(n_q_points_max);

  if(obstacle->get_type() == ImmersedObstacleType::Mask)
  {
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      flux[q] = coefficient[offset + q] * integrator.get_value(q);
    return;
  }

  BatchData const &  data = batch_data[index];
  unsigned int const n_q  = data.n_q_points;

  for(unsigned int q = 0; q < n_q; ++q)
  {
    values[q] = integrator.get_value(q);
    flux[q]   = vector();
  }

  scalar const * DEAL_II_RESTRICT b = basis.data() + data.offset_basis;
  if(data.use_matrix)
  {
    for(unsigned int q = 0; q < n_q; ++q, b += n_q)
      for(unsigned int r = 0; r < n_q; ++r)
        flux[q] += b[r] * values[r];
  }
  else if(data.n_q_points_1d > 0)
  {
    unsigned int const n   = data.n_q_points_1d;
    unsigned int const n_z = dim == 3 ? n : 1;
    for(unsigned int e = 0; e < data.n_entries; ++e, b += dim * n)
    {
      vector value_point;
      for(unsigned int k = 0, q = 0; k < n_z; ++k)
        for(unsigned int j = 0; j < n; ++j)
        {
          vector sum;
          for(unsigned int i = 0; i < n; ++i, ++q)
            sum += b[i] * values[q];
          value_point += (dim == 3 ? b[2 * n + k] * b[n + j] : b[n + j]) * sum;
        }

      value_point *= coefficients[data.offset_coefficients + e];
      for(unsigned int k = 0, q = 0; k < n_z; ++k)
        for(unsigned int j = 0; j < n; ++j)
        {
          vector const value = (dim == 3 ? b[2 * n + k] * b[n + j] : b[n + j]) * value_point;
          for(unsigned int i = 0; i < n; ++i, ++q)
            flux[q] += b[i] * value;
        }
    }
  }
  else
  {
    for(unsigned int e = 0; e < data.n_entries; ++e, b += n_q)
    {
      vector value_point;
      for(unsigned int q = 0; q < n_q; ++q)
        value_point += b[q] * values[q];
      value_point *= coefficients[data.offset_coefficients + e];
      for(unsigned int q = 0; q < n_q; ++q)
        flux[q] += b[q] * value_point;
    }
  }

  for(unsigned int q = 0; q < n_q; ++q)
    flux[q] *= inverse_JxW[offset + q];
}

template<int dim, typename Number>
dealii::FullMatrix<double>
ImmersedObstacleKernel<dim, Number>::get_matrix(unsigned int const cell,
                                                unsigned int const lane) const
{
  AssertThrow(is_covered(cell), dealii::ExcMessage("Cell does not contain the obstacle."));

  unsigned int const n_q = get_n_q_points(*matrix_free, dof_index, quad_index, cell);

  dealii::FullMatrix<double> matrix(n_q, n_q);
  if(obstacle->get_type() == ImmersedObstacleType::Mask)
  {
    CellIntegratorMixed<dim, dim, Number> integrator_mixed(*matrix_free, dof_index, quad_index);
    integrator_mixed.reinit(cell);
    std::size_t const offset = index_covered[cell] * std::size_t(n_q_points_max);
    for(unsigned int q = 0; q < n_q; ++q)
      matrix(q, q) = coefficient[offset + q][lane] * integrator_mixed.get().JxW(q)[lane];
    return matrix;
  }

  BatchData const & data = batch_data[index_covered[cell]];
  scalar const *    b    = basis.data() + data.offset_basis;
  if(data.use_matrix)
  {
    for(unsigned int q = 0; q < n_q; ++q)
      for(unsigned int r = 0; r < n_q; ++r)
        matrix(q, r) = b[q * n_q + r][lane];
  }
  else
  {
    unsigned int const  n = data.n_q_points_1d > 0 ? dim * data.n_q_points_1d : n_q;
    std::vector<double> basis_point(n), full(n_q);
    for(unsigned int e = 0; e < data.n_entries; ++e, b += n)
    {
      for(unsigned int i = 0; i < n; ++i)
        basis_point[i] = b[i][lane];
      if(data.n_q_points_1d > 0)
        expand_basis<dim>(full, basis_point.data(), data.n_q_points_1d);
      else
        full = basis_point;
      double const c = coefficients[data.offset_coefficients + e][lane];
      for(unsigned int q = 0; q < n_q; ++q)
        for(unsigned int r = 0; r < n_q; ++r)
          matrix(q, r) += c * full[q] * full[r];
    }
  }
  return matrix;
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::apply_add(VectorType &       dst,
                                               VectorType const & src,
                                               double const       factor) const
{
  scaling_factor = factor;
  matrix_free->cell_loop(&This::cell_loop_apply, this, dst, src);
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::cell_loop_apply(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorCell integrator(matrix_free, range, dof_index, quad_index);
  for(unsigned int cell = range.first; cell < range.second; ++cell)
  {
    if(not is_covered(cell))
      continue;

    integrator.reinit(cell);
    integrator.gather_evaluate(src, dealii::EvaluationFlags::values);
    compute_volume_flux(integrator, cell);
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      integrator.submit_value(Number(scaling_factor) * flux[q], q);
    integrator.integrate_scatter(dealii::EvaluationFlags::values, dst);
  }
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::add_diagonal(VectorType & diagonal, double const factor) const
{
  scaling_factor = factor;
  VectorType src;
  matrix_free->cell_loop(&This::cell_loop_diagonal, this, diagonal, src);
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::cell_loop_diagonal(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const & /* src */,
  Range const & range) const
{
  IntegratorCell integrator(matrix_free, range, dof_index, quad_index);

  dealii::AlignedVector<scalar> local_diagonal(integrator.dofs_per_cell);
  for(unsigned int cell = range.first; cell < range.second; ++cell)
  {
    if(not is_covered(cell))
      continue;

    integrator.reinit(cell);
    for(unsigned int j = 0; j < integrator.dofs_per_cell; ++j)
    {
      for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
        integrator.begin_dof_values()[i] = Number(i == j ? 1.0 : 0.0);
      integrator.evaluate(dealii::EvaluationFlags::values);
      compute_volume_flux(integrator, cell);
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
        integrator.submit_value(Number(scaling_factor) * flux[q], q);
      integrator.integrate(dealii::EvaluationFlags::values);
      local_diagonal[j] = integrator.begin_dof_values()[j];
    }
    for(unsigned int j = 0; j < integrator.dofs_per_cell; ++j)
      integrator.begin_dof_values()[j] = local_diagonal[j];
    integrator.distribute_local_to_global(dst);
  }
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::rhs_add(VectorType & dst, double const factor) const
{
  scaling_factor = factor;
  VectorType src;
  matrix_free->cell_loop(&This::cell_loop_rhs, this, dst, src);
}

template<int dim, typename Number>
void
ImmersedObstacleKernel<dim, Number>::cell_loop_rhs(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const & /* src */,
  Range const & range) const
{
  IntegratorCell integrator(matrix_free, range, dof_index, quad_index);
  for(unsigned int cell = range.first; cell < range.second; ++cell)
  {
    if(not is_covered(cell))
      continue;

    integrator.reinit(cell);
    std::size_t const offset = index_covered[cell] * std::size_t(n_q_points_max);
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      integrator.submit_value(Number(scaling_factor) * flux_obstacle_velocity[offset + q], q);
    integrator.integrate_scatter(dealii::EvaluationFlags::values, dst);
  }
}

template<int dim, typename Number>
dealii::Tensor<1, dim>
ImmersedObstacleKernel<dim, Number>::calculate_force(VectorType const & velocity) const
{
  CellIntegratorMixed<dim, dim, Number> integrator_mixed(*matrix_free, dof_index, quad_index);

  bool const update_ghosts = not velocity.has_ghost_elements();
  if(update_ghosts)
    velocity.update_ghost_values();

  dealii::Tensor<1, dim> force;
  for(unsigned int const cell : covered_batches)
  {
    if(cell >= matrix_free->n_cell_batches())
      continue;

    integrator_mixed.reinit(cell);
    IntegratorCell & integrator = integrator_mixed.get();
    integrator.gather_evaluate(velocity, dealii::EvaluationFlags::values);
    compute_volume_flux(integrator, cell);
    std::size_t const offset = index_covered[cell] * std::size_t(n_q_points_max);
    for(unsigned int q = 0; q < integrator.n_q_points; ++q)
    {
      vector const f = (flux[q] - flux_obstacle_velocity[offset + q]) * integrator.JxW(q);
      for(unsigned int d = 0; d < dim; ++d)
        for(unsigned int v = 0; v < matrix_free->n_active_entries_per_cell_batch(cell); ++v)
          force[d] += f[d][v];
    }
  }

  if(update_ghosts)
    velocity.zero_out_ghost_values();

  return dealii::Utilities::MPI::sum(
    force, matrix_free->get_dof_handler(dof_index).get_mpi_communicator());
}

template class ImmersedObstacleKernel<2, float>;
template class ImmersedObstacleKernel<2, double>;

template class ImmersedObstacleKernel<3, float>;
template class ImmersedObstacleKernel<3, double>;

} // namespace Operators
} // namespace IncNS
} // namespace ExaDG
