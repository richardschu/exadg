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
#include <deal.II/base/mpi_remote_point_evaluation.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_coefficient.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim>
ImmersedObstacleCoefficient<dim>::ImmersedObstacleCoefficient(
  std::shared_ptr<ImmersedObstacle<dim> const> obstacle,
  dealii::hp::FECollection<dim> const &        fe_velocity)
  : obstacle(obstacle)
{
  for(unsigned int i = 0; i < fe_velocity.size(); ++i)
  {
    auto const reference_cell = fe_velocity[i].reference_cell();

    ScalarElement element;
    if(fe_velocity[i].base_element(0).n_components() == 1)
      element.fe = fe_velocity[i].base_element(0).clone();
    else if(reference_cell.is_hyper_cube())
      element.fe = std::make_shared<dealii::FE_DGQ<dim>>(fe_velocity[i].degree);
    else
      element.fe = std::make_shared<dealii::FE_SimplexDGP<dim>>(fe_velocity[i].degree);

    unsigned int const n_dofs = element.fe->n_dofs_per_cell();
    auto const quadrature     = reference_cell.get_gauss_type_quadrature(element.fe->degree + 1);
    double     volume         = 0.0;
    element.mass_matrix.reinit(n_dofs, n_dofs);
    for(unsigned int q = 0; q < quadrature.size(); ++q)
    {
      volume += quadrature.weight(q);
      for(unsigned int j = 0; j < n_dofs; ++j)
        for(unsigned int k = 0; k < n_dofs; ++k)
          element.mass_matrix(j, k) += element.fe->shape_value(j, quadrature.point(q)) *
                                       element.fe->shape_value(k, quadrature.point(q)) *
                                       quadrature.weight(q);
    }
    element.mass_matrix /= volume;

    scalar_elements[reference_cell.n_vertices()] = element;
  }
}

template<int dim>
bool
ImmersedObstacleCoefficient<dim>::update(double const time_in, double const scaling_factor_mass)
{
  AssertThrow(scaling_factor_mass > 0.0,
              dealii::ExcMessage("The coefficient is only defined for unsteady problems."));

  bool const has_changed = (time != time_in and obstacle->is_time_dependent()) or
                           alpha != scaling_factor_mass or mesh_has_moved;

  time           = time_in;
  alpha          = scaling_factor_mass;
  mesh_has_moved = false;

  if(has_changed)
    cache.clear();

  return has_changed;
}

template<int dim>
void
ImmersedObstacleCoefficient<dim>::update_after_grid_motion()
{
  mesh_has_moved = true;
}

template<int dim>
void
ImmersedObstacleCoefficient<dim>::evaluate(std::vector<double> &              coefficients,
                                           dealii::Triangulation<dim> const & triangulation,
                                           dealii::Mapping<dim> const &       mapping,
                                           unsigned int const                 level) const
{
  auto const [it, is_new] = cache.insert({{&triangulation, level}, {}});
  if(is_new)
  {
    if(alpha == 0.0)
    {
      // not initialized yet
      it->second.assign(level == dealii::numbers::invalid_unsigned_int ?
                          triangulation.n_active_cells() :
                          triangulation.n_raw_cells(level),
                        1.0);
    }
    else if(obstacle->get_type() == ImmersedObstacleType::Mask)
      evaluate_mask(it->second, triangulation, mapping, level);
    else
    {
      AssertThrow(level == dealii::numbers::invalid_unsigned_int,
                  dealii::ExcMessage(
                    "Seed points are only located in active cells. Set the parameter "
                    "GridData::create_coarse_triangulations = true to use h-multigrid."));
      evaluate_seed_points(it->second, triangulation, mapping);
    }
  }
  coefficients = it->second;
}

template<int dim>
void
ImmersedObstacleCoefficient<dim>::evaluate_mask(std::vector<double> &              coefficients,
                                                dealii::Triangulation<dim> const & triangulation,
                                                dealii::Mapping<dim> const &       mapping,
                                                unsigned int const                 level) const
{
  bool const active_cells = level == dealii::numbers::invalid_unsigned_int;
  coefficients.assign(active_cells ? triangulation.n_active_cells() :
                                     triangulation.n_raw_cells(level),
                      1.0);

  // one object for each type of cell, identified by the number of vertices
  std::map<unsigned int, dealii::FE_Nothing<dim>>                fe;
  std::map<unsigned int, std::unique_ptr<dealii::FEValues<dim>>> fe_values;

  auto const compute_average = [&](auto const & cell) {
    auto & fe_values_cell = fe_values[cell->n_vertices()];
    if(fe_values_cell == nullptr)
    {
      auto const it = fe.emplace(cell->n_vertices(), cell->reference_cell()).first;

      fe_values_cell =
        std::make_unique<dealii::FEValues<dim>>(mapping,
                                                it->second,
                                                cell->reference_cell().get_gauss_type_quadrature(4),
                                                dealii::update_quadrature_points |
                                                  dealii::update_JxW_values);
    }

    fe_values_cell->reinit(typename dealii::Triangulation<dim>::cell_iterator(cell));
    double volume = 0.0, integral = 0.0;
    for(unsigned int const q : fe_values_cell->quadrature_point_indices())
    {
      double const sigma = obstacle->get_coefficient(fe_values_cell->quadrature_point(q), time);
      volume += fe_values_cell->JxW(q);
      integral += fe_values_cell->JxW(q) * alpha / (alpha + sigma);
    }
    return integral / volume;
  };

  if(active_cells)
  {
    for(auto const & cell : triangulation.active_cell_iterators())
      if(not cell->is_artificial())
        coefficients[cell->active_cell_index()] = compute_average(cell);
  }
  else
  {
    for(auto const & cell : triangulation.cell_iterators_on_level(level))
      if(cell->level_subdomain_id() != dealii::numbers::artificial_subdomain_id)
        coefficients[cell->index()] = compute_average(cell);
  }
}

template<int dim>
void
ImmersedObstacleCoefficient<dim>::evaluate_seed_points(
  std::vector<double> &              coefficients,
  dealii::Triangulation<dim> const & triangulation,
  dealii::Mapping<dim> const &       mapping) const
{
  ImmersedObstaclePoints<dim> const points = obstacle->get_points(time);
  AssertThrow(points.positions.size() == points.volumes.size(),
              dealii::ExcMessage("The volumes of the points are not given."));

  dealii::Utilities::MPI::RemotePointEvaluation<dim> remote_point_evaluation;
  remote_point_evaluation.reinit(points.positions, triangulation, mapping);

  // volume, volume times beta, coefficient of the penalty term
  std::vector<unsigned int> const & point_ptrs = remote_point_evaluation.get_point_ptrs();
  std::vector<dealii::Tensor<1, 3>> input(points.positions.size());
  for(unsigned int p = 0; p < points.positions.size(); ++p)
  {
    unsigned int const n_cells = point_ptrs[p + 1] - point_ptrs[p];
    if(n_cells > 0)
    {
      double const volume = points.volumes[p] / n_cells;
      double const sigma  = points.coefficients[p] / points.volumes[p];
      input[p][0]         = volume;
      input[p][1]         = volume * alpha / (alpha + sigma);
      input[p][2]         = points.coefficients[p] / n_cells;
    }
  }

  dealii::LinearAlgebra::distributed::Vector<double> beta(
    triangulation.global_active_cell_index_partitioner().lock());
  beta = 1.0;

  remote_point_evaluation.template process_and_evaluate<dealii::Tensor<1, 3>>(
    input, [&](dealii::ArrayView<dealii::Tensor<1, 3> const> const & data, auto const & cell_data) {
      for(unsigned int const i : cell_data.cell_indices())
      {
        auto const cell = cell_data.get_active_cell_iterator(i);

        dealii::FE_Nothing<dim> const fe(cell->reference_cell());
        dealii::FEValues<dim>         fe_values(mapping,
                                        fe,
                                        cell->reference_cell().get_gauss_type_quadrature(2),
                                        dealii::update_JxW_values);
        fe_values.reinit(cell);
        double volume_cell = 0.0;
        for(unsigned int const q : fe_values.quadrature_point_indices())
          volume_cell += fe_values.JxW(q);

        auto const           values = cell_data.get_data_view(i, data);
        dealii::Tensor<1, 3> sum;
        for(auto const & value : values)
          sum += value;

        ScalarElement const & element = scalar_elements.at(cell->n_vertices());
        unsigned int const    n_dofs  = element.fe->n_dofs_per_cell();
        if(values.size() < 2 * n_dofs)
        {
          auto const unit_points = cell_data.get_unit_points(i);

          dealii::FullMatrix<double> inverse(element.mass_matrix);
          inverse *= volume_cell;
          std::vector<double> shape_values(n_dofs);
          for(unsigned int p = 0; p < values.size(); ++p)
          {
            for(unsigned int j = 0; j < n_dofs; ++j)
              shape_values[j] = element.fe->shape_value(j, unit_points[p]);
            for(unsigned int j = 0; j < n_dofs; ++j)
              for(unsigned int k = 0; k < n_dofs; ++k)
                inverse(j, k) += values[p][2] / alpha * shape_values[j] * shape_values[k];
          }
          inverse.gauss_jordan();

          double trace = 0.0;
          for(unsigned int j = 0; j < n_dofs; ++j)
            for(unsigned int k = 0; k < n_dofs; ++k)
              trace += inverse(j, k) * element.mass_matrix(k, j) * volume_cell;

          beta(cell->global_active_cell_index()) = trace / n_dofs;
          continue;
        }

        // The volumes of the points only approximate the volume of the obstacle in the cell.
        double const fraction = std::min(1.0, sum[0] / volume_cell);

        beta(cell->global_active_cell_index()) = (1.0 - fraction) + fraction * sum[1] / sum[0];
      }
    });

  beta.update_ghost_values();
  coefficients.assign(triangulation.n_active_cells(), 1.0);
  for(auto const & cell : triangulation.active_cell_iterators())
    if(not cell->is_artificial())
      coefficients[cell->active_cell_index()] = beta(cell->global_active_cell_index());
}

template class ImmersedObstacleCoefficient<2>;
template class ImmersedObstacleCoefficient<3>;

} // namespace IncNS
} // namespace ExaDG
