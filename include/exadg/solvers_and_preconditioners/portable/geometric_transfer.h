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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_GEOMETRIC_TRANSFER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_GEOMETRIC_TRANSFER_H_

// deal.II
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/multigrid/mg_transfer_matrix_free.h>

// ExaDG
#include <exadg/matrix_free/portable/constrained_dof_indices.h>
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/matrix_free/portable/vector.h>

// C/C++
#include <memory>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Multigrid transfer on the device between a mesh and the mesh obtained by coarsening its cells
 * once (global coarsening), for the same continuous tensor-product elements on both meshes. The
 * cells of the two meshes may be distributed differently among the MPI ranks.
 *
 * In contrast to dealii::Portable::MGTwoLevelTransfer, the ranks may share a device, see RankGroup.
 *
 * The vectors have to be initialized with the partitioners passed to `reinit()`.
 */
template<int dim, typename Number>
class GeometricTransfer : public dealii::MGTwoLevelTransferBase<dim, VectorDevice<Number>>
{
public:
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;
  typedef VectorDevice<Number>                       VectorType;

  /**
   * Has to be called by all ranks, while the functions for the transfer must only be called by the
   * owner of a group of ranks.
   */
  void
  reinit(dealii::DoFHandler<dim> const &                 dof_handler_fine,
         dealii::DoFHandler<dim> const &                 dof_handler_coarse,
         dealii::AffineConstraints<Number> const &       constraints_fine,
         dealii::AffineConstraints<Number> const &       constraints_coarse,
         std::shared_ptr<GroupPartitioner const> const & partitioner_fine,
         std::shared_ptr<GroupPartitioner const> const & partitioner_coarse);

  void
  prolongate_and_add(VectorType & dst, VectorType const & src) const final;

  void
  restrict_and_add(VectorType & dst, VectorType const & src) const final;

  void
  interpolate(VectorType & dst, VectorType const & src) const final;

  std::pair<bool, bool>
  enable_inplace_operations_if_possible(
    std::shared_ptr<dealii::Utilities::MPI::Partitioner const> const & partitioner_coarse,
    std::shared_ptr<dealii::Utilities::MPI::Partitioner const> const & partitioner_fine) final;

  std::size_t
  memory_consumption() const final;

  std::pair<dealii::DoFHandler<dim> const *, unsigned int>
  get_dof_handler_fine() const final;

private:
  template<bool prolongate>
  void
  loop(VectorType & dst, VectorType const & src) const;

  dealii::DoFHandler<dim> const * dof_handler_fine = nullptr;

  unsigned int n_components = 0;
  unsigned int n_dofs_1d    = 0;

  // One-dimensional interpolation matrices (matrix, fine, coarse) to the left and right half of a
  // coarse cell and to the same cell.
  Kokkos::View<Number ***, MemorySpace> matrices;

  // For each cell on the fine level: index of the coarse cell, and the numbers of the matrices for
  // the directions (as digits of a number with base 3).
  Kokkos::View<unsigned int *, MemorySpace> coarse_cells;
  Kokkos::View<unsigned int *, MemorySpace> matrix_numbers;

  // Indices of the degrees of freedom (all components, cell) in lexicographic order. Constrained
  // degrees of freedom on the fine level are marked by an invalid index, see ConstrainedDoFs for
  // the coarse level.
  Kokkos::View<unsigned int **, MemorySpace> dof_indices_fine;
  Kokkos::View<unsigned int **, MemorySpace> dof_indices_coarse;

  // constraints on the coarse level
  ConstrainedDoFs<Number> coarse_dofs;

  // inverse number of cells that contribute to a degree of freedom on the fine level
  VectorType weights;

  // Vector on the coarse level with the ghost entries needed by the transfer. It is not used if no
  // ghost entries are needed.
  bool               use_vector_coarse = false;
  mutable VectorType vector_coarse;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_GEOMETRIC_TRANSFER_H_ */
