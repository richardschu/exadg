/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2023 by the ExaDG authors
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

#ifndef EXADG_GRID_HYPER_RECTANGLE_H_
#define EXADG_GRID_HYPER_RECTANGLE_H_

// deal.II
#include <deal.II/distributed/tria.h>
#include <deal.II/grid/grid_generator.h>

// ExaDG
#include <exadg/grid/grid_data.h>

namespace ExaDG
{
/**
 * This function creates a hyper rectangle with several types of cells sharing
 * full faces, starting from a mesh with `repetitions` hypercube cells.
 *
 * In 2d, every second cell is split into two triangles. In 3d, the layers in
 * z-direction repeatedly consist of
 *  - hexahedra,
 *  - pyramids and tetrahedra around the center of each hexahedron, with
 *    quadrilaterals at the bottom and triangles at the top,
 *  - wedges, which are triangles extruded in z-direction,
 *  - pyramids and tetrahedra around the center of each hexahedron, with
 *    triangles at the bottom and quadrilaterals at the top,
 * such that at least three layers are needed to obtain all types of cells.
 *
 * With `colorize`, the boundary IDs are 2 * d and 2 * d + 1 for the lower and
 * upper boundary in direction d.
 */
template<int dim>
void
create_subdivided_hyper_rectangle_mixed(dealii::Triangulation<dim> &      tria,
                                        std::vector<unsigned int> const & repetitions,
                                        dealii::Point<dim> const &        p1,
                                        dealii::Point<dim> const &        p2,
                                        bool const                        colorize = false)
{
  AssertThrow(repetitions.size() == dim, dealii::ExcDimensionMismatch(repetitions.size(), dim));
  AssertThrow(repetitions[dim - 1] >= 2,
              dealii::ExcMessage("At least two cells are needed in the last direction in order to "
                                 "obtain several types of cells."));

  std::vector<dealii::Point<dim>>    vertices;
  std::vector<dealii::CellData<dim>> cells;

  auto const add_cell = [&](std::vector<unsigned int> const & indices) {
    cells.emplace_back(indices.size());
    std::copy(indices.begin(), indices.end(), cells.back().vertices.begin());
  };

  // position in the grid of hypercube cells
  auto const get_point = [&](dealii::Point<dim> const & indices) {
    dealii::Point<dim> point;
    for(unsigned int d = 0; d < dim; ++d)
      point[d] = p1[d] + (p2[d] - p1[d]) * indices[d] / repetitions[d];
    return point;
  };

  unsigned int const nx = repetitions[0];
  unsigned int const ny = repetitions[1];

  if constexpr(dim == 2)
  {
    for(unsigned int j = 0; j <= ny; ++j)
      for(unsigned int i = 0; i <= nx; ++i)
        vertices.push_back(get_point(dealii::Point<dim>(i, j)));

    for(unsigned int j = 0; j < ny; ++j)
    {
      for(unsigned int i = 0; i < nx; ++i)
      {
        unsigned int const v0 = j * (nx + 1) + i;
        unsigned int const v2 = v0 + nx + 1;
        if((i + j) % 2 == 0)
          add_cell({v0, v0 + 1, v2, v2 + 1});
        else
        {
          add_cell({v0, v0 + 1, v2});
          add_cell({v2 + 1, v2, v0 + 1});
        }
      }
    }
  }
  else if constexpr(dim == 3)
  {
    unsigned int const nz = repetitions[2];

    for(unsigned int k = 0; k <= nz; ++k)
      for(unsigned int j = 0; j <= ny; ++j)
        for(unsigned int i = 0; i <= nx; ++i)
          vertices.push_back(get_point(dealii::Point<dim>(i, j, k)));

    for(unsigned int k = 0; k < nz; ++k)
    {
      for(unsigned int j = 0; j < ny; ++j)
      {
        for(unsigned int i = 0; i < nx; ++i)
        {
          std::vector<unsigned int> v(8);
          for(unsigned int c = 0; c < 8; ++c)
            v[c] = (k + c / 4) * (nx + 1) * (ny + 1) + (j + (c / 2) % 2) * (nx + 1) + i + c % 2;

          if(k % 4 == 0)
          {
            add_cell(v);
          }
          else if(k % 4 == 2)
          {
            add_cell({v[0], v[1], v[2], v[4], v[5], v[6]});
            add_cell({v[3], v[2], v[1], v[7], v[6], v[5]});
          }
          else
          {
            unsigned int const c = vertices.size();
            vertices.push_back(get_point(dealii::Point<dim>(i + 0.5, j + 0.5, k + 0.5)));

            add_cell({v[0], v[2], v[4], v[6], c});
            add_cell({v[1], v[5], v[3], v[7], c});
            add_cell({v[0], v[4], v[1], v[5], c});
            add_cell({v[2], v[3], v[6], v[7], c});

            if(k % 4 == 1)
            {
              add_cell({v[0], v[1], v[2], v[3], c});
              add_cell({v[4], v[6], v[5], c});
              add_cell({v[7], v[5], v[6], c});
            }
            else
            {
              add_cell({v[0], v[1], v[2], c});
              add_cell({v[3], v[2], v[1], c});
              add_cell({v[4], v[6], v[5], v[7], c});
            }
          }
        }
      }
    }
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Only dim = 2, 3 implemented."));
  }

  tria.create_triangulation(vertices, cells, dealii::SubCellData());

  if(colorize)
  {
    for(auto const & cell : tria.active_cell_iterators())
    {
      for(unsigned int const f : cell->face_indices())
      {
        if(cell->at_boundary(f))
        {
          dealii::Point<dim> const center = cell->face(f)->center();
          for(unsigned int d = 0; d < dim; ++d)
          {
            double const tolerance = 1.e-8 * std::abs(p2[d] - p1[d]);
            if(std::abs(center[d] - p1[d]) < tolerance)
              cell->face(f)->set_all_boundary_ids(2 * d);
            else if(std::abs(center[d] - p2[d]) < tolerance)
              cell->face(f)->set_all_boundary_ids(2 * d + 1);
          }
        }
      }
    }
  }
}

/**
 * This function wraps around dealii::GridGenerator::subdivided_hyper_rectangle() taking an
 * additional argument ElementType.
 */
template<int dim>
void
create_subdivided_hyper_rectangle(dealii::Triangulation<dim> &      tria,
                                  std::vector<unsigned int> const & repetitions,
                                  dealii::Point<dim> const &        p1,
                                  dealii::Point<dim> const &        p2,
                                  ElementType const &               element_type,
                                  bool const                        colorize = false)
{
  if(element_type == ElementType::Hypercube)
  {
    dealii::GridGenerator::subdivided_hyper_rectangle(tria, repetitions, p1, p2, colorize);
  }
  else if(element_type == ElementType::Simplex)
  {
    dealii::GridGenerator::subdivided_hyper_rectangle_with_simplices(
      tria, repetitions, p1, p2, colorize);
  }
  else if(element_type == ElementType::Mixed)
  {
    create_subdivided_hyper_rectangle_mixed(tria, repetitions, p1, p2, colorize);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Invalid parameter element_type."));
  }
}
} // namespace ExaDG

#endif /* EXADG_GRID_HYPER_RECTANGLE_H_ */
