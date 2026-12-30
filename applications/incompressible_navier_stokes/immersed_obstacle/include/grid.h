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

#ifndef APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_GRID_H_
#define APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_GRID_H_

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// deal.II
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria.h>

// ExaDG
#include <exadg/grid/grid_data.h>

namespace ExaDG
{
namespace IncNS
{
namespace ImmersedObstacleApplication
{
/*
 * Channel [0, length_upstream + width + length_downstream] x [0, height] with a block of size
 * width x block_height on the lower wall. In 3d, the channel is extruded by `depth`.
 *
 * With ball_diameter > 0, there is a ball (2d: disk) in the center of the cross section instead of
 * the block. The curved cells around the ball fill a box with the edge length `width`.
 */
struct ChannelGeometry
{
  double height            = 0.02;
  double length_upstream   = 0.04;
  double length_downstream = 0.2;
  double block_width       = 0.005;
  double block_height      = 0.01;
  double depth             = 0.02;

  // size of the first cell at the walls and at the block, growth factor and largest cell size
  double cell_size_wall = 4.e-4;
  double growth         = 1.5;
  double cell_size_max  = 5.e-3;

  // The mesh lines follow the surface of the block.
  unsigned int n_cells_depth = 4;

  // number of cells per edge of the box around the ball
  double       ball_diameter = 0.0;
  unsigned int n_cells_ball  = 4;

  bool
  is_ball() const
  {
    return ball_diameter > 0.0;
  }

  double
  width() const
  {
    return is_ball() ? 1.5 * ball_diameter : block_width;
  }

  template<int dim>
  dealii::Point<dim>
  ball_center() const
  {
    dealii::Point<dim> center;
    center[0] = length_upstream + 0.5 * width();
    center[1] = 0.5 * height;
    if constexpr(dim == 3)
      center[2] = 0.5 * depth;
    return center;
  }

  double
  x_block_begin() const
  {
    return length_upstream;
  }

  double
  x_block_end() const
  {
    return length_upstream + width();
  }

  double
  length() const
  {
    return length_upstream + width() + length_downstream;
  }

  template<int dim>
  bool
  is_in_block(dealii::Point<dim> const & p) const
  {
    if(is_ball())
      return p.distance(ball_center<dim>()) < 0.5 * ball_diameter;
    return p[0] > x_block_begin() and p[0] < x_block_end() and p[1] < block_height;
  }
};

/*
 * Cell sizes along a line of length L that starts with `size` and grows by the factor `growth` up
 * to `size_max`. The sizes are scaled such that their sum is L.
 */
inline std::vector<double>
graded_cell_sizes(double const L, double const size, double const growth, double const size_max)
{
  std::vector<double> sizes;
  double              sum = 0.0, h = std::min(size, L);
  while(sum + 0.5 * h < L or sizes.empty())
  {
    sizes.push_back(h);
    sum += h;
    h = std::min(h * growth, size_max);
  }
  for(double & s : sizes)
    s *= L / sum;
  return sizes;
}

// graded towards both ends
inline std::vector<double>
graded_cell_sizes_symmetric(double const L,
                            double const size,
                            double const growth,
                            double const size_max)
{
  std::vector<double> sizes = graded_cell_sizes(0.5 * L, size, growth, size_max);
  std::vector<double> all(sizes);
  all.insert(all.end(), sizes.rbegin(), sizes.rend());
  return all;
}

/*
 * Split the cells of a mesh of hypercubes, which are products of a cell in the x-y plane and an
 * interval in z-direction. Simplex: triangles or tetrahedra, Mixed: triangles or wedges for y <
 * `height_split`, the other cells are not changed.
 */
template<int dim>
void
split_cells(dealii::Triangulation<dim> &       tria,
            dealii::Triangulation<dim> const & tria_hypercube,
            ElementType const                  element_type,
            double const                       height_split)
{
  if(element_type == ElementType::Simplex and dim == 3)
  {
    dealii::GridGenerator::convert_hypercube_to_simplex_mesh(tria_hypercube, tria);
    return;
  }

  std::vector<dealii::CellData<dim>> cells;
  for(auto const & cell : tria_hypercube.active_cell_iterators())
  {
    if(element_type == ElementType::Simplex or cell->center()[1] < height_split)
    {
      // vertices of two triangles in the x-y plane
      for(auto const & triangle :
          {std::array<unsigned int, 3>{{0, 1, 2}}, std::array<unsigned int, 3>{{3, 2, 1}}})
      {
        dealii::CellData<dim> data(dim == 2 ? 3 : 6);
        for(unsigned int i = 0; i < data.vertices.size(); ++i)
          data.vertices[i] = cell->vertex_index(triangle[i % 3] + 4 * (i / 3));
        cells.push_back(data);
      }
    }
    else
    {
      dealii::CellData<dim> data(cell->n_vertices());
      for(unsigned int i = 0; i < data.vertices.size(); ++i)
        data.vertices[i] = cell->vertex_index(i);
      cells.push_back(data);
    }
  }
  tria.create_triangulation(tria_hypercube.get_vertices(), cells, dealii::SubCellData());
}

/*
 * Box around the ball, optionally with the interior of the ball. All cells except for the core of
 * the ball belong to six (2d: four) blocks between two concentric surfaces.
 */
template<int dim>
void
create_box_around_ball(dealii::Triangulation<dim> & tria,
                       ChannelGeometry const &      geometry,
                       bool const                   remove_ball)
{
  dealii::Point<dim> const center = geometry.ball_center<dim>();
  double const radius = 0.5 * geometry.ball_diameter, half_width = 0.5 * geometry.width(),
               half_width_core = 0.45 * radius;
  unsigned int const n         = geometry.n_cells_ball;

  // position of the layers: -1 = surface of the core, 0 = surface of the ball, 1 = surface of the
  // box
  std::vector<double> layers(1, 0.0);
  auto const          sizes = [&](double const length) {
    return graded_cell_sizes(length,
                             geometry.cell_size_wall,
                             geometry.growth,
                             geometry.width() / n);
  };
  for(double const size : sizes(half_width - radius))
    layers.push_back(layers.back() + size / (half_width - radius));
  if(not remove_ball)
    for(double const size : sizes(radius - half_width_core))
      layers.insert(layers.begin(), layers.front() - size / (radius - half_width_core));

  // x lies on the surface of the cube [-1,1]^dim
  auto const position = [&](dealii::Tensor<1, dim> const & x, double const layer) {
    dealii::Tensor<1, dim> const x_ball = x * (radius / x.norm());
    return center + (layer > 0.0 ? (1.0 - layer) * x_ball + layer * half_width * x :
                                   (1.0 + layer) * x_ball - layer * half_width_core * x);
  };

  std::vector<dealii::Point<dim>>    vertices;
  std::vector<dealii::CellData<dim>> cells;

  unsigned int const n_cells_face = dealii::Utilities::pow(n, dim - 1);
  for(unsigned int face = 0; face < 2 * dim; ++face)
    for(unsigned int i = 0; i < n_cells_face; ++i)
      for(unsigned int layer = 0; layer + 1 < layers.size(); ++layer)
      {
        dealii::CellData<dim> cell;
        for(unsigned int v = 0; v < cell.vertices.size(); ++v)
        {
          dealii::Tensor<1, dim> x;
          x[face / 2] = face % 2 == 0 ? -1.0 : 1.0;
          for(unsigned int d = 1; d < dim; ++d)
          {
            unsigned int const index = (d == 1 ? i % n : i / n) + ((v >> d) & 1);
            x[(face / 2 + d) % dim]  = -1.0 + 2.0 * index / n;
          }
          cell.vertices[v] = vertices.size();
          vertices.push_back(position(x, layers[layer + (v & 1)]));
        }
        cells.push_back(cell);
      }

  dealii::SubCellData       subcell_data;
  std::vector<unsigned int> considered_vertices;
  dealii::GridTools::delete_duplicated_vertices(
    vertices, cells, subcell_data, considered_vertices, 1.e-8 * radius);
  dealii::GridTools::invert_cells_with_negative_measure(vertices, cells);

  dealii::Triangulation<dim> tria_blocks;
  tria_blocks.create_triangulation(vertices, cells, subcell_data);

  if(remove_ball)
  {
    tria.copy_triangulation(tria_blocks);
  }
  else
  {
    dealii::Point<dim> p1 = center, p2 = center;
    for(unsigned int d = 0; d < dim; ++d)
    {
      p1[d] -= half_width_core;
      p2[d] += half_width_core;
    }
    dealii::Triangulation<dim> tria_core;
    dealii::GridGenerator::subdivided_hyper_rectangle(tria_core,
                                                      std::vector<unsigned int>(dim, n),
                                                      p1,
                                                      p2);
    dealii::GridGenerator::merge_triangulations(tria_blocks, tria_core, tria, 1.e-8 * radius);
  }
}

/*
 * Curved cells between the core of the ball and the surface of the box.
 */
template<int dim>
void
set_manifolds_ball(dealii::Triangulation<dim> & tria, ChannelGeometry const & geometry)
{
  dealii::Point<dim> const center = geometry.ball_center<dim>();
  double const             radius = 0.5 * geometry.ball_diameter, tol = 1.e-8 * radius;

  auto const is_on_ball = [&](auto const & object) {
    for(unsigned int const v : object->vertex_indices())
      if(std::abs(object->vertex(v).distance(center) - radius) > tol)
        return false;
    return true;
  };

  // The cells next to the ball have curved edges.
  for(auto const & cell : tria.cell_iterators())
    for(auto const & face : cell->face_iterators())
      if(is_on_ball(face))
      {
        cell->set_manifold_id(2);
        face->set_all_manifold_ids(1);
      }

  // Triangulation::copy_triangulation() copies the manifolds in the order of their ids, and the
  // transfinite interpolation needs the manifold of the surface.
  tria.set_manifold(1, dealii::SphericalManifold<dim>(center));
  dealii::TransfiniteInterpolationManifold<dim> transfinite;
  transfinite.initialize(tria);
  tria.set_manifold(2, transfinite);
}

/*
 * Boundary IDs: 0 = inlet, 1 = outlet, 2 = walls of the channel, 3 = surface of the
 * block or ball.
 */
template<int dim>
void
create_channel(dealii::Triangulation<dim> & tria,
               ChannelGeometry const &      geometry,
               bool const                   remove_block,
               ElementType const            element_type)
{
  bool const                 hypercube = element_type == ElementType::Hypercube;
  dealii::Triangulation<dim> tria_hypercube;

  std::vector<std::vector<double>> step_sizes(dim);

  auto const append = [](std::vector<double> & v, std::vector<double> const & w) {
    v.insert(v.end(), w.begin(), w.end());
  };

  double const h = geometry.cell_size_wall, r = geometry.growth, h_max = geometry.cell_size_max;

  // x-direction
  std::vector<double> upstream = graded_cell_sizes(geometry.length_upstream, h, r, h_max);
  std::reverse(upstream.begin(), upstream.end());
  append(step_sizes[0], upstream);
  // without curved cells, the cells in the box have the size of the cells at the wall
  unsigned int const        n_cells_box = geometry.n_cells_ball > 0 ?
                                            geometry.n_cells_ball :
                                            std::ceil(geometry.width() / geometry.cell_size_wall - 1.e-8);
  std::vector<double> const box(n_cells_box, geometry.width() / n_cells_box);
  if(geometry.is_ball())
    append(step_sizes[0], box);
  else
    append(step_sizes[0], graded_cell_sizes_symmetric(geometry.block_width, h, r, h_max));
  append(step_sizes[0], graded_cell_sizes(geometry.length_downstream, h, r, h_max));

  // y-direction
  // cells between two walls and the box around the ball
  auto const append_ball = [&](std::vector<double> & v, double const length) {
    std::vector<double> gap = graded_cell_sizes(0.5 * (length - geometry.width()), h, r, h_max);
    append(v, gap);
    append(v, box);
    std::reverse(gap.begin(), gap.end());
    append(v, gap);
  };

  if(geometry.is_ball())
  {
    append_ball(step_sizes[1], geometry.height);
  }
  else
  {
    append(step_sizes[1], graded_cell_sizes_symmetric(geometry.block_height, h, r, h_max));
    if(geometry.height > geometry.block_height * (1.0 + 1.e-10))
      append(step_sizes[1],
             graded_cell_sizes_symmetric(geometry.height - geometry.block_height, h, r, h_max));
  }

  // z-direction
  if constexpr(dim == 3)
  {
    if(geometry.is_ball())
      append_ball(step_sizes[2], geometry.depth);
    else
      step_sizes[2].assign(geometry.n_cells_depth, geometry.depth / geometry.n_cells_depth);
  }

  dealii::Point<dim> p1, p2;
  p2[0] = geometry.length();
  p2[1] = geometry.height;
  if constexpr(dim == 3)
    p2[2] = geometry.depth;

  AssertThrow(not(geometry.is_ball() and geometry.n_cells_ball == 0 and remove_block),
              dealii::ExcMessage("The fitted mesh needs cells around the ball."));

  if(geometry.is_ball() and geometry.n_cells_ball > 0)
  {
    AssertThrow(hypercube, dealii::ExcMessage("Not implemented."));
    AssertThrow(geometry.width() < geometry.height and
                  (dim == 2 or geometry.width() < geometry.depth),
                dealii::ExcMessage("The ball is too large for the channel."));

    dealii::Triangulation<dim> tria_full, tria_channel, tria_box;
    dealii::GridGenerator::subdivided_hyper_rectangle(tria_full, step_sizes, p1, p2);

    dealii::Point<dim> const center = geometry.ball_center<dim>();
    std::set<typename dealii::Triangulation<dim>::active_cell_iterator> cells_to_remove;
    for(auto const & cell : tria_full.active_cell_iterators())
    {
      dealii::Tensor<1, dim> const x         = cell->center() - center;
      bool                         is_in_box = true;
      for(unsigned int d = 0; d < dim; ++d)
        is_in_box = is_in_box and std::abs(x[d]) < 0.5 * geometry.width();
      if(is_in_box)
        cells_to_remove.insert(cell);
    }
    dealii::GridGenerator::create_triangulation_with_removed_cells(tria_full,
                                                                   cells_to_remove,
                                                                   tria_channel);

    create_box_around_ball(tria_box, geometry, remove_block);
    dealii::GridGenerator::merge_triangulations(tria_channel,
                                                tria_box,
                                                tria,
                                                1.e-8 * geometry.ball_diameter);
    set_manifolds_ball(tria, geometry);
  }
  else if(remove_block)
  {
    dealii::Triangulation<dim> tria_full;
    dealii::GridGenerator::subdivided_hyper_rectangle(tria_full, step_sizes, p1, p2);

    std::set<typename dealii::Triangulation<dim>::active_cell_iterator> cells_to_remove;
    for(auto const & cell : tria_full.active_cell_iterators())
      if(geometry.is_in_block(cell->center()))
        cells_to_remove.insert(cell);

    dealii::GridGenerator::create_triangulation_with_removed_cells(
      tria_full, cells_to_remove, hypercube ? tria : tria_hypercube);
  }
  else
  {
    dealii::GridGenerator::subdivided_hyper_rectangle(hypercube ? tria : tria_hypercube,
                                                      step_sizes,
                                                      p1,
                                                      p2);
  }

  if(not hypercube)
    split_cells(tria, tria_hypercube, element_type, geometry.block_height);

  double const tol = 1.e-8 * geometry.height;
  for(auto const & cell : tria.cell_iterators())
    for(auto const & face : cell->face_iterators())
      if(face->at_boundary())
      {
        dealii::Point<dim> const c = face->center();
        if(std::abs(c[0]) < tol)
          face->set_boundary_id(0);
        else if(std::abs(c[0] - geometry.length()) < tol)
          face->set_boundary_id(1);
        else if(geometry.is_ball() and
                c.distance(geometry.ball_center<dim>()) < 0.5 * geometry.width())
          face->set_boundary_id(3);
        else if(not geometry.is_ball() and c[0] > geometry.x_block_begin() - tol and
                c[0] < geometry.x_block_end() + tol and c[1] < geometry.block_height + tol and
                (remove_block and c[1] > tol))
          face->set_boundary_id(3);
        else
          face->set_boundary_id(2);
      }
}

} // namespace ImmersedObstacleApplication
} // namespace IncNS
} // namespace ExaDG

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_GRID_H_ */
