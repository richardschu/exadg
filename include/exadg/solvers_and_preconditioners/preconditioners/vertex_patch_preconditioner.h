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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PRECONDITIONER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PRECONDITIONER_H_

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz_preconditioner.h>

namespace ExaDG
{
/*
 * Schwarz preconditioner on vertex patches, i.e., on the patches of all cells
 * that share a vertex (vertex stars), see SchwarzPreconditioner. For the
 * additive combination and discontinuous elements, W = diag(1/sqrt(n_v)) with
 * the number n_v of vertices of the reference cell (hypercubes or simplices).
 *
 * In contrast to cell patches (block Jacobi), vertex patches contain a basis
 * of the discretely divergence-free functions supported around a vertex, which
 * is required for smoothers that are robust for grad-div (augmented
 * Lagrangian) terms, see Schöberl (1999) and Arnold, Falk, and Winther (2000),
 * and for high polynomial degrees, see Pavarino (1993).
 */
template<typename Operator, typename LUNumber = typename Operator::value_type>
class VertexPatchPreconditioner : public SchwarzPreconditioner<Operator, LUNumber>
{
public:
  VertexPatchPreconditioner(Operator const &        underlying_operator,
                            bool const              initialize,
                            VertexPatchData const & data = VertexPatchData())
    : SchwarzPreconditioner<Operator, LUNumber>(underlying_operator,
                                                initialize,
                                                Schwarz::PatchType::Vertex,
                                                data,
                                                "Vertex patch solver")
  {
  }
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_VERTEX_PATCH_PRECONDITIONER_H_ */
