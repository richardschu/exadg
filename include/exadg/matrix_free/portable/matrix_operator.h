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

#ifndef EXADG_MATRIX_FREE_PORTABLE_MATRIX_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_MATRIX_OPERATOR_H_

// deal.II
#include <deal.II/dofs/dof_tools.h>
#ifdef DEAL_II_WITH_TRILINOS
#  include <deal.II/lac/trilinos_sparse_matrix.h>
#endif

// ExaDG
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/matrix_free/portable/operator_base.h>

// C/C++
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
#ifdef DEAL_II_WITH_TRILINOS
/**
 * Operator on the device (GPU, or CPU if deal.II is not compiled for a GPU) that is equivalent to
 * the homogeneous operator `operator_host` on the CPU, which is assembled on the CPU and stored as
 * a sparse matrix on the device.
 *
 * This works for all elements (e.g. discontinuous elements on simplices, H(div) elements) and all
 * linear operators, and does not need any kernels. The number of nonzero entries per row, i.e. the
 * memory and the time per unknown, increases with the degree, and is much larger than for the
 * matrix-free operators. Hence, it is only recommended for low degrees. `update()` is expensive,
 * i.e. the operator should not change in every time step.
 *
 * The rows of `identity_rows` (locally owned degrees of freedom) are replaced by identity rows, see
 * OperatorWithIdentityRows.
 *
 * OperatorHost is a class derived from ExaDG::OperatorBase. `operator_host` and `identity_rows`
 * have to exist as long as this object is used.
 */
template<typename OperatorHost, typename Number>
class MatrixOperator : public OperatorBase<Number>
{
public:
  typedef typename OperatorBase<Number>::VectorType   VectorType;
  typedef typename OperatorBase<Number>::DiagonalType DiagonalType;

  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;

  MatrixOperator(OperatorHost const &                                 operator_host,
                 std::vector<dealii::types::global_dof_index> const * identity_rows = nullptr)
    : operator_host(operator_host), identity_rows(identity_rows)
  {
    auto const & dof_handler =
      operator_host.get_matrix_free().get_dof_handler(operator_host.get_dof_index());
    AssertThrow(operator_host.get_matrix_free().get_mg_level() ==
                  dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("Not implemented for the levels of a triangulation."));

    MPI_Comm const mpi_comm = dof_handler.get_mpi_communicator();

    operator_host.init_system_matrix(matrix_host, mpi_comm);

    dealii::IndexSet const & owned  = dof_handler.locally_owned_dofs();
    dealii::IndexSet         ghosts = dealii::DoFTools::extract_locally_active_dofs(dof_handler);

    for(auto const row : owned)
      for(auto entry = matrix_host.begin(row); entry != matrix_host.end(row);
          ++entry, ++n_entries_rank)
        if(not(owned.is_element(entry->column())))
          ghosts.add_index(entry->column());

    partitioner = std::make_shared<GroupPartitioner const>(mpi_comm, owned, ghosts);

    RankGroup const & group        = partitioner->get_group();
    auto const [offset, n_entries] = group.get_offset_and_sum(n_entries_rank);
    first_entry                    = offset;
    AssertThrow(n_entries < std::numeric_limits<unsigned int>::max(),
                dealii::ExcMessage("Too many entries for one device."));

    std::vector<unsigned int> offsets_rank, columns_rank;
    columns_rank.reserve(n_entries_rank);
    for(auto const row : owned)
    {
      offsets_rank.push_back(first_entry + columns_rank.size());
      for(auto entry = matrix_host.begin(row); entry != matrix_host.end(row); ++entry)
        columns_rank.push_back(partitioner->get_index(entry->column()));
    }
    if(group.is_last_rank())
      offsets_rank.push_back(first_entry + columns_rank.size());

    gather_values_on_device(group, offsets, "offsets", offsets_rank);
    gather_values_on_device(group, columns, "columns", columns_rank);
    n_entries_group = n_entries;
  }

  GroupPartitioner const &
  get_group_partitioner() const final
  {
    return *partitioner;
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    src.update_ghost_values();

    Number const * src_ptr = src.get_values();
    Number *       dst_ptr = dst.get_values();

    auto const offsets = this->offsets, columns = this->columns;
    auto const values = this->values;
    Kokkos::parallel_for(
      "ExaDG::Portable::MatrixOperator::vmult",
      Kokkos::RangePolicy<ExecutionSpace>(0, dst.locally_owned_size()),
      KOKKOS_LAMBDA(int const row) {
        Number sum = 0.0;
        for(unsigned int i = offsets(row); i < offsets(row + 1); ++i)
          sum += values(i) * src_ptr[columns(i)];
        dst_ptr[row] = sum;
      });
    Kokkos::fence();

    src.zero_out_ghost_values();
  }

  dealii::types::global_dof_index
  m() const final
  {
    return matrix_host.m();
  }

  void
  update() final
  {
    matrix_host = 0.0;
    operator_host.calculate_system_matrix(matrix_host);

    auto const values_host =
      create_shared_view(partitioner->get_group(), values, "values", n_entries_group);

    dealii::IndexSet identity(matrix_host.m());
    if(identity_rows != nullptr)
      identity.add_indices(identity_rows->begin(), identity_rows->end());

    std::size_t i = first_entry;
    for(auto const row : matrix_host.locally_owned_range_indices())
    {
      bool const is_identity = identity.is_element(row);
      for(auto entry = matrix_host.begin(row); entry != matrix_host.end(row); ++entry)
      {
        AssertThrow(i < first_entry + n_entries_rank,
                    dealii::ExcMessage("The sparsity pattern of the matrix has changed."));
        values_host(i++) =
          is_identity ? Number(entry->column() == row ? 1.0 : 0.0) : Number(entry->value());
      }
    }
    values_host.copy_to_device(values);
  }

  void
  calculate_inverse_diagonal() final
  {
    // keep the object, since solvers may refer to it
    if(this->inverse_diagonal == nullptr)
      this->inverse_diagonal = std::make_shared<DiagonalType>();
    VectorType & dst = this->inverse_diagonal->get_vector();
    this->initialize_dof_vector(dst);

    Number * dst_ptr = dst.get_values();

    auto const offsets = this->offsets, columns = this->columns;
    auto const values = this->values;
    Kokkos::parallel_for(
      "ExaDG::Portable::MatrixOperator::calculate_inverse_diagonal",
      Kokkos::RangePolicy<ExecutionSpace>(0, dst.locally_owned_size()),
      KOKKOS_LAMBDA(int const row) {
        for(unsigned int i = offsets(row); i < offsets(row + 1); ++i)
          if(columns(i) == static_cast<unsigned int>(row))
            dst_ptr[row] = Number(1.0) / values(i);
      });
    Kokkos::fence();
  }

private:
  OperatorHost const & operator_host;

  std::vector<dealii::types::global_dof_index> const * identity_rows;

  // The matrix is kept, since the setup of the sparsity pattern is expensive.
  dealii::TrilinosWrappers::SparseMatrix matrix_host;

  std::shared_ptr<GroupPartitioner const> partitioner;

  // entries of this rank and number of entries of all ranks of the group
  std::size_t first_entry = 0, n_entries_rank = 0, n_entries_group = 0;

  Kokkos::View<unsigned int *, MemorySpace> offsets, columns;
  Kokkos::View<Number *, MemorySpace>       values;
};
#endif

/**
 * See MatrixOperator. The matrix is calculated by the first call of `update()` or
 * `update_if_needed()`.
 */
template<typename Number, typename OperatorHost>
std::shared_ptr<OperatorBase<Number>>
create_matrix_operator(
  [[maybe_unused]] OperatorHost const &                                 operator_host,
  [[maybe_unused]] std::vector<dealii::types::global_dof_index> const * identity_rows = nullptr)
{
#ifdef DEAL_II_WITH_TRILINOS
  return std::make_shared<MatrixOperator<OperatorHost, Number>>(operator_host, identity_rows);
#else
  AssertThrow(false,
              dealii::ExcMessage("This operator is only implemented on the device if deal.II is "
                                 "compiled with Trilinos."));
  return nullptr;
#endif
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_MATRIX_OPERATOR_H_ */
