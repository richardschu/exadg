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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_PATCH_PRECONDITIONER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_PATCH_PRECONDITIONER_H_

// deal.II
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/matrix_free/portable/vector.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>

// C/C++
#include <memory>

namespace ExaDG
{
namespace Portable
{
/**
 * Interface of the preconditioners used by the smoothers on the device.
 */
template<typename Number>
class SmootherPreconditionerBase
{
public:
  typedef VectorDevice<Number> VectorType;

  virtual ~SmootherPreconditionerBase() = default;

  /**
   * Has to be called after the operator has changed.
   */
  virtual void
  update() = 0;

  virtual void
  vmult(VectorType & dst, VectorType const & src) const = 0;
};

/**
 * Creates a Schwarz preconditioner on the device for discontinuous elements that is equivalent to
 * the one on the CPU with VertexPatchSolver::Direct or VertexPatchSolver::Woodbury, see
 * SchwarzPreconditioner. The patches are the cells (PreconditionerSmoother::BlockJacobi,
 * PreconditionerSmoother::AdditiveSchwarz, all types of cells) or all cells around a vertex
 * (PreconditionerSmoother::VertexPatch, meshes with one type of cells).
 *
 * For VertexPatchSolver::Direct, the matrices of the patches consist of dense blocks for every cell
 * and every pair of cells with a common face. They are computed by applying the matrix-free
 * operator to unit vectors, for many cells at once, i.e. no sparse matrix is needed and all types
 * of operators can be used.
 *
 * In a patch with the matrix A, a set I of cells without common faces is eliminated, e.g. four of
 * the eight cells around a vertex of a hexahedral mesh. With the remaining cells R, the solution is
 *
 *   x_R = S^{-1} (b_R - A_RI A_II^{-1} b_I),     S = A_RR - A_RI A_II^{-1} A_IR,
 *   x_I = A_II^{-1} (b_I - A_IR x_R),
 *
 * where only the matrix S^{-1} belongs to the patch. A_II is block diagonal, i.e. the matrices of
 * the first and the last step are blocks of cells and faces that are shared by all patches. For the
 * additive method, these steps are also done only once for all patches. In comparison to the
 * inverse of A, this needs less memory (2.8 times for hexahedra) and memory transfer, and the
 * inversion is cheaper (8 times).
 *
 * VertexPatchSolver::Woodbury (without inner iterations) needs an AugmentedOperator A + gamma B^T
 * M^{-1} B, and uses the block diagonal D of A for the patches. With the Woodbury formula, the
 * solution is
 *
 *   x = D^{-1} (b - B^T y),  (1 / gamma M + B D^{-1} B^T) y = B D^{-1} b.
 *
 * All steps except the solution for y are done once per cell for all patches, and the matrix of a
 * patch is the sum of the matrices B_c D_c^{-1} B_c^T of its cells c.
 *
 * For H(div) elements, only vertex patches with VertexPatchSolver::Direct are available. The cells
 * share degrees of freedom, and the inverse of the whole matrix is stored for every patch, see
 * LocalMatrixPatchPreconditioner.
 *
 * `matrix_free` and `dof_index` are the ones of the operator on the CPU.
 */
template<int dim, typename Number>
std::shared_ptr<SmootherPreconditionerBase<Number>>
create_patch_preconditioner(std::shared_ptr<OperatorBase<Number>>   underlying_operator,
                            dealii::MatrixFree<dim, Number> const & matrix_free,
                            unsigned int const                      dof_index,
                            PreconditionerSmoother const            type,
                            VertexPatchData const &                 data);

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_PATCH_PRECONDITIONER_H_ */
