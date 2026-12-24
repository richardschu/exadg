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

// Mesh with periodic boundaries for the tests on the GPU.

#ifndef EXADG_TESTS_GPU_PERIODIC_MESH_H_
#define EXADG_TESTS_GPU_PERIODIC_MESH_H_

// deal.II
#include <deal.II/base/numbers.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>

// ExaDG
#include <exadg/grid/grid_utilities.h>

namespace ExaDG
{
enum class LocalRefinement
{
  None,
  // the hanging nodes touch the periodic boundaries, the refinement is the same on both sides
  Symmetric,
  // different refinement on the two sides of a periodic boundary
  Asymmetric
};

/**
 * Creates a mesh of [-1,1]^dim with curved cells that is periodic in all directions except for the
 * last one, where the boundary IDs are 2*(dim-1) and 2*(dim-1)+1.
 */
template<int dim>
void
create_periodic_mesh(dealii::Triangulation<dim> &            triangulation,
                     GridUtilities::PeriodicFacePairs<dim> & periodic_face_pairs,
                     unsigned int const                      n_subdivisions,
                     unsigned int const                      n_refine_global,
                     LocalRefinement const                   local_refinement)
{
  double constexpr pi = dealii::numbers::PI;

  dealii::GridGenerator::subdivided_hyper_cube(
    triangulation, n_subdivisions, -1.0, 1.0, true /* colorize */);

  for(unsigned int d = 0; d < dim - 1; ++d)
    dealii::GridTools::collect_periodic_faces(
      triangulation, 2 * d, 2 * d + 1, d, periodic_face_pairs);
  triangulation.add_periodicity(periodic_face_pairs);

  triangulation.refine_global(n_refine_global);

  if(local_refinement != LocalRefinement::None)
  {
    for(auto const & cell : triangulation.active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        dealii::Point<dim> const center = cell->center();
        if(center[dim - 1] > 0.0 and
           (local_refinement == LocalRefinement::Symmetric or center[0] > 0.0))
          cell->set_refine_flag();
      }
    }
    triangulation.execute_coarsening_and_refinement();
  }

  // The displacement is periodic, vanishes at the other boundaries, and moves the vertices on the
  // periodic boundaries.
  dealii::GridTools::transform(
    [](dealii::Point<dim> const & p) {
      dealii::Point<dim> q = p;
      for(unsigned int d = 0; d < dim; ++d)
        q[d] += 0.05 * std::sin(pi * p[0] + 1.0 + d) * std::cos(0.5 * pi * p[dim - 1]);
      return q;
    },
    triangulation);
}
} // namespace ExaDG

#endif /* EXADG_TESTS_GPU_PERIODIC_MESH_H_ */
