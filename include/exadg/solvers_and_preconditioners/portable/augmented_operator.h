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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_AUGMENTED_OPERATOR_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_AUGMENTED_OPERATOR_H_

// deal.II
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/full_matrix.h>

// ExaDG
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/matrix_free/portable/vector.h>
#include <exadg/solvers_and_preconditioners/portable/batched_linear_algebra.h>

// C/C++
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Operator A + gamma B^T M^{-1} B on the device for discontinuous elements.
 * The operator A is another operator on the device with face integrals. M consists of one block per
 * cell, and the rows of B that belong to a cell Q only depend on the degrees of freedom of Q and
 * the cells c with a common face, e.g. B is the divergence operator and M the mass matrix of the
 * pressure.
 *
 * The blocks B_Qc are computed on the CPU, and again only if the mesh is moved. They are small,
 * e.g. 4 x 30 entries for tetrahedra with quadratic velocities, and are also needed by the patches
 * of VertexPatchSolver::Woodbury, see create_patch_preconditioner().
 */
template<int dim, typename Number>
class AugmentedOperator : public OperatorBase<Number>
{
public:
  typedef typename OperatorBase<Number>::VectorType VectorType;

  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  /**
   * Global index of an active cell
   */
  typedef dealii::types::global_cell_index CellIndex;

  /**
   * Block B_Qc, where the columns have the order of the degrees of freedom of deal.II
   */
  struct Block
  {
    CellIndex                                              row_cell;
    typename dealii::DoFHandler<dim>::active_cell_iterator column_cell;
    dealii::FullMatrix<double>                             matrix;
  };

  /**
   * Position of a block, where `index` is the global number of the block and `n_rows` its number
   * of rows.
   */
  struct BlockIndex
  {
    CellIndex     row_cell;
    std::uint64_t index;
    unsigned int  n_rows;
  };

  /**
   * Returns the blocks B_Qc for all locally owned cells Q.
   */
  typedef std::function<std::vector<Block>()> BlocksFunction;

  /**
   * Returns a number that changes if the mesh is moved.
   */
  typedef std::function<unsigned int()> GeometryVersionFunction;

  /**
   * Returns the blocks of M^{-1} for the locally owned cells.
   */
  typedef std::function<std::map<CellIndex, dealii::FullMatrix<double>>()> InverseMassFunction;

  /**
   * The functions `compute_blocks` and `get_inverse_mass` are called again if the number returned by
   * `get_geometry_version` has changed, and `get_inverse_mass` also in every update if
   * `inverse_mass_is_variable`.
   */
  AugmentedOperator(std::shared_ptr<OperatorBase<Number>> base_operator,
                    dealii::DoFHandler<dim> const &       dof_handler,
                    double const                          gamma,
                    BlocksFunction const &                compute_blocks,
                    InverseMassFunction const &           get_inverse_mass,
                    GeometryVersionFunction const &       get_geometry_version,
                    bool const                            inverse_mass_is_variable);

  GroupPartitioner const &
  get_group_partitioner() const final
  {
    return base_operator->get_group_partitioner();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final;

  /**
   * dst = gamma B^T M^{-1} B src
   */
  void
  vmult_augmentation(VectorType & dst, VectorType const & src) const
  {
    dst = Number(0.0);
    add_augmentation(dst, src);
  }

  dealii::types::global_dof_index
  m() const final
  {
    return base_operator->m();
  }

  void
  update() final;

  void
  update_coefficients() final;

  void
  calculate_inverse_diagonal() final
  {
    AssertThrow(false,
                dealii::ExcMessage("The diagonal of the augmented operator is not implemented. "
                                   "Use VertexPatchSolver::Woodbury."));
  }

  /**
   * Operator A
   */
  std::shared_ptr<OperatorBase<Number>>
  get_base_operator() const
  {
    return base_operator;
  }

  double
  get_gamma() const
  {
    return gamma;
  }

  /**
   * Returns the blocks of the column that belongs to a locally owned or ghost cell c, sorted by
   * the cells Q. This includes cells Q that do not belong to the ghost cells of this rank.
   */
  std::vector<BlockIndex> const &
  get_blocks_of_column(CellIndex const column_cell) const
  {
    return blocks_of_columns.at(column_cell);
  }

  /**
   * Number of a block of get_blocks_of_column() on the device
   */
  unsigned int
  get_block_number(BlockIndex const & block) const
  {
    return block_partitioner->get_index(block.index);
  }

  /**
   * Number of a cell Q of get_blocks_of_column() on the device
   */
  unsigned int
  get_row_number(CellIndex const row_cell) const
  {
    return row_partitioner->get_index(row_cell);
  }

  /**
   * Blocks B_Qc, see get_block_number()
   */
  DenseMatrices<Number> const &
  get_blocks() const
  {
    return blocks_device;
  }

  /**
   * Blocks of M^{-1}, see get_row_number()
   */
  DenseMatrices<Number> const &
  get_inverse_mass_matrices() const
  {
    return inverse_mass_matrices;
  }

private:
  typedef Kokkos::View<unsigned int *, MemorySpace> Indices;

  void
  setup_blocks_of_columns(dealii::DoFHandler<dim> const & dof_handler,
                          std::vector<Block> const &      blocks);

  /**
   * Allocates the blocks, and the matrices M^{-1}, on the device.
   */
  void
  allocate_blocks(dealii::DoFHandler<dim> const & dof_handler, std::vector<Block> const & blocks);

  /**
   * Sorts the blocks by the cells Q and c.
   */
  static void
  sort_blocks(std::vector<Block> & blocks);

  void
  copy_blocks_to_device(std::vector<Block> const & blocks);

  /**
   * Sizes of a matrix on the device
   */
  struct MatrixSize
  {
    unsigned int index, n_rows, n_columns;
  };

  /**
   * Allocates matrices on the device. `sizes` contains the matrices known by this rank. Returns the
   * position of the first entry of all matrices.
   */
  static std::vector<std::size_t>
  allocate_matrices(RankGroup const &               group,
                    std::string const &             name,
                    unsigned int const              n_matrices,
                    std::vector<MatrixSize> const & sizes,
                    DenseMatrices<Number> &         matrices);

  /**
   * dst += gamma B^T M^{-1} B src
   */
  void
  add_augmentation(VectorType & dst, VectorType const & src) const;

  void
  update_inverse_mass(bool const geometry_has_changed);

public:
  // public since lambda functions executed on the device can not be part of private functions

  /**
   * dst += gamma B^T M^{-1} B src with ghost values
   */
  void
  apply_augmentation(Number * const dst, Number const * const src) const;

  static void
  add(VectorType & dst, VectorType const & src);

private:
  std::shared_ptr<OperatorBase<Number>> base_operator;

  double const gamma;

  BlocksFunction const          compute_blocks;
  InverseMassFunction const     get_inverse_mass;
  GeometryVersionFunction const get_geometry_version;
  unsigned int                  geometry_version;

  bool const inverse_mass_is_variable;
  bool       inverse_mass_is_initialized = false;

  MPI_Comm const mpi_comm;

  // maximum number of rows of the blocks
  unsigned int max_n_rows = 0;

  // first global number of the blocks of all ranks
  std::vector<std::uint64_t>                   first_block_of_rank;
  std::map<CellIndex, std::vector<BlockIndex>> blocks_of_columns;

  // global numbers of the blocks that are sent to other ranks and received from them
  std::map<unsigned int, std::vector<std::uint64_t>> blocks_to_send, blocks_to_receive;

  // number of locally owned cells Q, and the ones used by other ranks
  unsigned int                                   n_owned_rows = 0;
  std::map<unsigned int, std::vector<CellIndex>> rows_to_send;

  // numbering of the blocks and of the cells Q, and of the degrees of freedom of the columns
  std::shared_ptr<GroupPartitioner> block_partitioner, row_partitioner, dof_partitioner;

  DenseMatrices<Number> blocks_device, inverse_mass_matrices;

  // first entry of every matrix of blocks_device and inverse_mass_matrices
  std::vector<std::size_t> first_entries_blocks, first_entries_mass;

  // blocks of every locally owned cell Q, and first degree of freedom of the cell c of every block
  Indices block_offsets, first_dofs;

  mutable VectorType src_extended, dst_extended;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_AUGMENTED_OPERATOR_H_ */
