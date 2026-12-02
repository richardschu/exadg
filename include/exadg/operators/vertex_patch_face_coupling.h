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

#ifndef EXADG_OPERATORS_VERTEX_PATCH_FACE_COUPLING_H_
#define EXADG_OPERATORS_VERTEX_PATCH_FACE_COUPLING_H_

// C/C++
#include <array>
#include <vector>

namespace ExaDG
{
/*
 * Vertex patch operators store one copy of the degrees of freedom of each
 * cell per cell vertex, i.e., copy i of a cell belongs to the patch around
 * the cell's vertex i. Across an interior face, copy i of the interior cell
 * is coupled to copy j of the exterior cell if both denote the same vertex,
 * i.e., a vertex of the face. All other copies only see their own side of
 * the face, as the patch operator has zero values outside the patch.
 *
 * This struct describes these couplings for one batch of interior faces.
 */
struct VertexPatchFaceCoupling
{
  // pairs (vertex index in interior cell, vertex index in exterior cell)
  std::vector<std::array<unsigned int, 2>> coupled;

  // vertex indices of the interior cell that are not on the face
  std::vector<unsigned int> uncoupled_interior;

  // vertex indices of the exterior cell that are not on the face
  std::vector<unsigned int> uncoupled_exterior;
};

} // namespace ExaDG

#endif /* EXADG_OPERATORS_VERTEX_PATCH_FACE_COUPLING_H_ */
