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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_POLYNOMIAL_TRANSFER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_POLYNOMIAL_TRANSFER_H_

// deal.II
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/affine_constraints.h>

// ExaDG
#include <exadg/matrix_free/portable/constrained_dof_indices.h>
#include <exadg/matrix_free/portable/vector.h>

// C/C++
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Multigrid transfer on the device between two finite element spaces of different polynomial degree
 * on the active cells of the same mesh, e.g. from continuous to discontinuous elements, or between
 * H(div) elements.
 *
 * The interpolation matrix from the coarse to the fine element is applied as a dense matrix to
 * every cell. This is not restricted to tensor-product elements, and the coarse space is small. For
 * H(div) elements, it is the same for all cells, since the Piola transformation of both elements is
 * the same, except for the signs of the shape functions.
 *
 * The vectors have to be initialized with the partitioners passed to `reinit()`.
 */
template<int dim, typename Number>
class PolynomialTransfer
{
public:
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;
  typedef VectorDevice<Number>                       VectorType;

  void
  reinit(dealii::DoFHandler<dim> const &           dof_handler_fine,
         dealii::DoFHandler<dim> const &           dof_handler_coarse,
         dealii::AffineConstraints<Number> const & constraints_fine,
         dealii::AffineConstraints<Number> const & constraints_coarse,
         GroupPartitioner const &                  partitioner_fine,
         GroupPartitioner const &                  partitioner_coarse);

  void
  prolongate_and_add(VectorType & dst, VectorType const & src) const;

  void
  restrict_and_add(VectorType & dst, VectorType const & src) const;

private:
  // Cells with the same finite elements.
  struct CellGroup
  {
    // zero if this rank is not the owner of the device
    unsigned int n_cells;
    // per component
    unsigned int n_dofs_fine;
    unsigned int n_dofs_coarse;

    // interpolation matrix, fine times coarse
    Kokkos::View<Number **, MemorySpace> matrix;

    // Indices of the degrees of freedom (all components, cell). Constrained degrees of freedom on
    // the fine level are marked by an invalid index, see ConstrainedDoFs for the coarse level.
    Kokkos::View<unsigned int **, MemorySpace> dof_indices_fine;
    Kokkos::View<unsigned int **, MemorySpace> dof_indices_coarse;

    // factors +1 or -1 of the shape functions for H(div) elements, or empty
    Kokkos::View<Number **, MemorySpace> signs_fine;
    Kokkos::View<Number **, MemorySpace> signs_coarse;
  };

  template<bool prolongate>
  void
  loop(VectorType & dst, VectorType const & src) const;

  unsigned int n_components;

  std::vector<CellGroup> groups;

  // inverse number of cells that contribute to a degree of freedom on the fine level
  VectorType weights;

  // constraints on the coarse level
  ConstrainedDoFs<Number> coarse_dofs;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_POLYNOMIAL_TRANSFER_H_ */
