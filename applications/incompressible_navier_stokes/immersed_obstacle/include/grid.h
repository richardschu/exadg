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
#include <cmath>
#include <array>
#include <vector>

// deal.II
#include <deal.II/grid/grid_generator.h>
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

  double
  x_block_begin() const
  {
    return length_upstream;
  }

  double
  x_block_end() const
  {
    return length_upstream + block_width;
  }

  double
  length() const
  {
    return length_upstream + block_width + length_downstream;
  }

  template<int dim>
  bool
  is_in_block(dealii::Point<dim> const & p) const
  {
    return p[0] > x_block_begin() and p[0] < x_block_end() and p[1] < block_height;
  }
};

/*
 * Cell sizes along a line of length L that starts with `size` and grows by the factor `growth` up to
 * `size_max`. The sizes are scaled such that their sum is L.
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
      for(auto const & triangle : {std::array<unsigned int, 3>{{0, 1, 2}},
                                   std::array<unsigned int, 3>{{3, 2, 1}}})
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
 * Boundary IDs: 0 = inlet, 1 = outlet, 2 = walls of the channel, 3 = surface of the block.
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
  append(step_sizes[0], graded_cell_sizes_symmetric(geometry.block_width, h, r, h_max));
  append(step_sizes[0], graded_cell_sizes(geometry.length_downstream, h, r, h_max));

  // y-direction
  append(step_sizes[1], graded_cell_sizes_symmetric(geometry.block_height, h, r, h_max));
  if(geometry.height > geometry.block_height * (1.0 + 1.e-10))
    append(step_sizes[1],
           graded_cell_sizes_symmetric(geometry.height - geometry.block_height, h, r, h_max));

  if constexpr(dim == 3)
    step_sizes[2].assign(geometry.n_cells_depth, geometry.depth / geometry.n_cells_depth);

  dealii::Point<dim> p1, p2;
  p2[0] = geometry.length();
  p2[1] = geometry.height;
  if constexpr(dim == 3)
    p2[2] = geometry.depth;

  if(remove_block)
  {
    dealii::Triangulation<dim> tria_full;
    dealii::GridGenerator::subdivided_hyper_rectangle(tria_full, step_sizes, p1, p2);

    std::set<typename dealii::Triangulation<dim>::active_cell_iterator> cells_to_remove;
    for(auto const & cell : tria_full.active_cell_iterators())
      if(geometry.is_in_block(cell->center()))
        cells_to_remove.insert(cell);

    dealii::GridGenerator::create_triangulation_with_removed_cells(tria_full,
                                                                   cells_to_remove,
                                                                   hypercube ? tria :
                                                                               tria_hypercube);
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
        else if(c[0] > geometry.x_block_begin() - tol and c[0] < geometry.x_block_end() + tol and
                c[1] < geometry.block_height + tol and (remove_block and c[1] > tol))
          face->set_boundary_id(3);
        else
          face->set_boundary_id(2);
      }
}

} // namespace ImmersedObstacleApplication
} // namespace IncNS
} // namespace ExaDG

#endif /* APPLICATIONS_INCOMPRESSIBLE_NAVIER_STOKES_IMMERSED_OBSTACLE_INCLUDE_GRID_H_ */
