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
#include <exadg/matrix_free/portable/operator_base.h>

// C/C++
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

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
 * OperatorHost is a class derived from ExaDG::OperatorBase. `operator_host` has to exist as long as
 * this object is used.
 */
template<typename OperatorHost, typename Number>
class MatrixOperator : public OperatorBase<Number>
{
public:
  typedef typename OperatorBase<Number>::VectorType   VectorType;
  typedef typename OperatorBase<Number>::DiagonalType DiagonalType;

  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;

  MatrixOperator(OperatorHost const & operator_host) : operator_host(operator_host)
  {
    auto const & dof_handler =
      operator_host.get_matrix_free().get_dof_handler(operator_host.get_dof_index());
    AssertThrow(operator_host.get_matrix_free().get_mg_level() ==
                  dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("Not implemented for the levels of a triangulation."));

    MPI_Comm const mpi_comm = dof_handler.get_mpi_communicator();

    operator_host.init_system_matrix(matrix_host, mpi_comm);

    n_rows  = matrix_host.locally_owned_range_indices().n_elements();
    offsets = Kokkos::View<unsigned int *, MemorySpace>("offsets", n_rows + 1);

    dealii::IndexSet const & owned  = dof_handler.locally_owned_dofs();
    dealii::IndexSet         ghosts = dealii::DoFTools::extract_locally_active_dofs(dof_handler);

    std::size_t n_entries = 0;
    for(auto const row : owned)
      for(auto entry = matrix_host.begin(row); entry != matrix_host.end(row); ++entry, ++n_entries)
        if(not(owned.is_element(entry->column())))
          ghosts.add_index(entry->column());
    AssertThrow(n_entries < std::numeric_limits<unsigned int>::max(),
                dealii::ExcMessage("Too many entries for one device."));

    partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner const>(owned, ghosts, mpi_comm);

    columns = Kokkos::View<unsigned int *, MemorySpace>("columns", n_entries);
    values  = Kokkos::View<Number *, MemorySpace>("values", n_entries);

    auto const offsets_host = Kokkos::create_mirror_view(offsets);
    auto const columns_host = Kokkos::create_mirror_view(columns);

    unsigned int i = 0, row_local = 0;
    for(auto const row : owned)
    {
      offsets_host(row_local++) = i;
      for(auto entry = matrix_host.begin(row); entry != matrix_host.end(row); ++entry)
        columns_host(i++) = partitioner->global_to_local(entry->column());
    }
    offsets_host(row_local) = i;

    Kokkos::deep_copy(offsets, offsets_host);
    Kokkos::deep_copy(columns, columns_host);
  }

  void
  initialize_dof_vector(VectorType & vector) const final
  {
    vector.reinit(partitioner);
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
      Kokkos::RangePolicy<ExecutionSpace>(0, n_rows),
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
    return partitioner->size();
  }

  void
  update() final
  {
    matrix_host = 0.0;
    operator_host.calculate_system_matrix(matrix_host);

    auto const values_host = Kokkos::create_mirror_view(values);

    unsigned int i = 0;
    for(auto const row : partitioner->locally_owned_range())
      for(auto entry = matrix_host.begin(row); entry != matrix_host.end(row); ++entry)
        values_host(i++) = entry->value();
    AssertThrow(i == values.extent(0),
                dealii::ExcMessage("The sparsity pattern of the matrix has changed."));

    Kokkos::deep_copy(values, values_host);
  }

  void
  calculate_inverse_diagonal() final
  {
    // keep the object, since solvers may refer to it
    if(this->inverse_diagonal == nullptr)
      this->inverse_diagonal = std::make_shared<DiagonalType>();
    initialize_dof_vector(this->inverse_diagonal->get_vector());

    Number * dst_ptr = this->inverse_diagonal->get_vector().get_values();

    auto const offsets = this->offsets, columns = this->columns;
    auto const values = this->values;
    Kokkos::parallel_for(
      "ExaDG::Portable::MatrixOperator::calculate_inverse_diagonal",
      Kokkos::RangePolicy<ExecutionSpace>(0, n_rows),
      KOKKOS_LAMBDA(int const row) {
        for(unsigned int i = offsets(row); i < offsets(row + 1); ++i)
          if(columns(i) == static_cast<unsigned int>(row))
            dst_ptr[row] = Number(1.0) / values(i);
      });
    Kokkos::fence();
  }

private:
  OperatorHost const & operator_host;

  // The matrix is kept, since the setup of the sparsity pattern is expensive.
  dealii::TrilinosWrappers::SparseMatrix matrix_host;

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;

  unsigned int n_rows = 0;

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
create_matrix_operator([[maybe_unused]] OperatorHost const & operator_host)
{
#ifdef DEAL_II_WITH_TRILINOS
  return std::make_shared<MatrixOperator<OperatorHost, Number>>(operator_host);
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
