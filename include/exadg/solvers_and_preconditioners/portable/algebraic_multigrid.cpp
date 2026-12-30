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

// ExaDG
#include <exadg/solvers_and_preconditioners/portable/algebraic_multigrid.h>

#ifdef EXADG_WITH_PORTABLE_ALGEBRAIC_MULTIGRID

// deal.II
#  include <deal.II/lac/solver_cg.h>
#  include <deal.II/lac/solver_control.h>
#  include <deal.II/lac/solver_gmres.h>
#  include <deal.II/lac/trilinos_tpetra_types.h>

// Trilinos
DEAL_II_DISABLE_EXTRA_DIAGNOSTICS
#  include <MueLu_CreateTpetraPreconditioner.hpp>
#  include <Teuchos_DefaultMpiComm.hpp>
#  include <Tpetra_CrsMatrix.hpp>
DEAL_II_ENABLE_EXTRA_DIAGNOSTICS

// C/C++
#  include <algorithm>
#  include <numeric>

namespace ExaDG
{
namespace Portable
{
struct AlgebraicMultigrid::Implementation
{
  typedef dealii::LinearAlgebra::TpetraWrappers::TpetraTypes::LO LO;
  typedef dealii::LinearAlgebra::TpetraWrappers::TpetraTypes::GO GO;
  typedef dealii::LinearAlgebra::TpetraWrappers::TpetraTypes::NodeType<dealii::MemorySpace::Default>
    Node;

  typedef Tpetra::Map<LO, GO, Node>                   Map;
  typedef Tpetra::CrsMatrix<double, LO, GO, Node>     Matrix;
  typedef Tpetra::MultiVector<double, LO, GO, Node>   MultiVector;
  typedef Tpetra::Operator<double, LO, GO, Node>      Operator;
  typedef MueLu::TpetraOperator<double, LO, GO, Node> Preconditioner;
  typedef dealii::MemorySpace::Default::kokkos_space  MemorySpace;
  typedef typename MemorySpace::execution_space       ExecutionSpace;
  typedef VectorDevice<double>                        VectorType;

  /**
   * The matrix and the preconditioner with the interface required by the solvers of deal.II.
   */
  struct MatrixWrapper
  {
    void
    vmult(VectorType & dst, VectorType const & src) const
    {
      implementation.apply_operator(implementation.matrix, dst, src);
    }

    Implementation const & implementation;
  };

  struct PreconditionerWrapper
  {
    void
    vmult(VectorType & dst, VectorType const & src) const
    {
      implementation.apply_cycles(dst, src);
    }

    Implementation const & implementation;
  };

  /**
   * The vectors of Tpetra have the same layout as the locally owned entries of the vectors of
   * deal.II. Copying them on the device takes a negligible time compared to a matrix-vector
   * product.
   */
  template<typename Number>
  static void
  copy(MultiVector & dst, VectorDevice<Number> const & src)
  {
    Number const * src_ptr  = src.get_values();
    auto const     dst_view = dst.getLocalViewDevice(Tpetra::Access::OverwriteAll);
    AssertDimension(dst_view.extent(0), src.locally_owned_size());
    Kokkos::parallel_for(
      "ExaDG::Portable::AlgebraicMultigrid::copy_to_tpetra",
      Kokkos::RangePolicy<ExecutionSpace>(0, src.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { dst_view(i, 0) = src_ptr[i]; });
    Kokkos::fence();
  }

  template<typename Number>
  static void
  copy(VectorDevice<Number> & dst, MultiVector const & src)
  {
    Number *   dst_ptr  = dst.get_values();
    auto const src_view = src.getLocalViewDevice(Tpetra::Access::ReadOnly);
    AssertDimension(src_view.extent(0), dst.locally_owned_size());
    Kokkos::parallel_for(
      "ExaDG::Portable::AlgebraicMultigrid::copy_from_tpetra",
      Kokkos::RangePolicy<ExecutionSpace>(0, dst.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { dst_ptr[i] = static_cast<Number>(src_view(i, 0)); });
    Kokkos::fence();
  }

  /**
   * Copies a vector to the numbering of the matrix.
   */
  template<typename Number>
  void
  copy_to_matrix_numbering(VectorType & dst, VectorDevice<Number> const & src) const
  {
    if(not is_renumbered)
    {
      copy_on_device(dst, src);
      return;
    }

    double *       dst_ptr = dst.get_values();
    Number const * src_ptr = src.get_values();
    auto const     indices = new_indices;
    Kokkos::parallel_for(
      "ExaDG::Portable::AlgebraicMultigrid::copy_to_matrix_numbering",
      Kokkos::RangePolicy<ExecutionSpace>(0, src.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { dst_ptr[indices(i)] = src_ptr[i]; });
    Kokkos::fence();
  }

  template<typename Number>
  void
  copy_from_matrix_numbering(VectorDevice<Number> & dst, VectorType const & src) const
  {
    if(not is_renumbered)
    {
      copy_on_device(dst, src);
      return;
    }

    Number *       dst_ptr = dst.get_values();
    double const * src_ptr = src.get_values();
    auto const     indices = new_indices;
    Kokkos::parallel_for(
      "ExaDG::Portable::AlgebraicMultigrid::copy_from_matrix_numbering",
      Kokkos::RangePolicy<ExecutionSpace>(0, dst.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { dst_ptr[i] = static_cast<Number>(src_ptr[indices(i)]); });
    Kokkos::fence();
  }

  void
  initialize_numbering(std::vector<unsigned int> const & new_indices_rank, MPI_Comm const comm)
  {
    is_renumbered = dealii::Utilities::MPI::logical_or(not new_indices_rank.empty(), comm);
    if(not is_renumbered)
      return;

    RankGroup const & group        = partitioner->get_group();
    auto const [first_row, n_rows] = group.get_offset_and_sum(new_indices_rank.size());

    auto const indices_host = create_shared_view(group, new_indices, "new_indices", n_rows);
    for(std::size_t i = 0; i < new_indices_rank.size(); ++i)
      indices_host(first_row + i) = first_row + new_indices_rank[i];
    indices_host.copy_to_device(new_indices);
  }

  void
  initialize_structure(dealii::TrilinosWrappers::SparseMatrix const & matrix_dealii)
  {
    auto const & matrix_host = matrix_dealii.trilinos_matrix();
    auto const   graph_host  = matrix_host.getLocalMatrixHost().graph;
    auto const   column_map  = matrix_host.getColMap()->getLocalElementList();

    dealii::IndexSet const owned = matrix_dealii.locally_owned_range_indices();
    dealii::IndexSet       relevant(owned.size());
    {
      std::vector<dealii::types::global_dof_index> indices(column_map.begin(), column_map.end());
      std::sort(indices.begin(), indices.end());
      relevant.add_indices(indices.begin(), indices.end());
    }

    // As in Tpetra, the columns start with the ones owned by the process.
    partitioner = std::make_shared<GroupPartitioner const>(matrix_dealii.get_mpi_communicator(),
                                                           owned,
                                                           relevant);
    for(VectorType * const vector : {&solution, &right_hand_side, &residual, &update})
      vector->reinit(partitioner->get_partitioner());

    RankGroup const & group = partitioner->get_group();

    std::size_t const n_rows_rank         = graph_host.numRows();
    auto const [first_row, n_rows]        = group.get_offset_and_sum(n_rows_rank);
    auto const [first_entry_, n_entries_] = group.get_offset_and_sum(graph_host.entries.extent(0));
    first_entry                           = first_entry_;
    n_entries                             = n_entries_;

    typedef typename Matrix::local_matrix_device_type LocalMatrix;

    typename LocalMatrix::row_map_type::non_const_type offsets;
    typename LocalMatrix::index_type::non_const_type   indices;

    auto const offsets_host = create_shared_view(group, offsets, "offsets", n_rows + 1);
    auto const indices_host = create_shared_view(group, indices, "indices", n_entries);

    // The entries of a row are sorted by the new index of the column.
    permutation.resize(graph_host.entries.extent(0));
    std::iota(permutation.begin(), permutation.end(), std::size_t(0));
    std::vector<LO> new_indices(permutation.size());
    for(std::size_t i = 0; i < new_indices.size(); ++i)
      new_indices[i] = partitioner->get_index(column_map[graph_host.entries(i)]);

    for(std::size_t row = 0; row < n_rows_rank; ++row)
    {
      std::size_t const begin = graph_host.row_map(row), end = graph_host.row_map(row + 1);
      std::sort(permutation.begin() + begin,
                permutation.begin() + end,
                [&](std::size_t const i, std::size_t const j) {
                  return new_indices[i] < new_indices[j];
                });
      offsets_host(first_row + row) = first_entry + begin;
      for(std::size_t i = begin; i < end; ++i)
        indices_host(first_entry + i) = new_indices[permutation[i]];
    }
    if(group.is_last_rank())
      offsets_host(n_rows) = n_entries;

    offsets_host.copy_to_device(offsets);
    indices_host.copy_to_device(indices);

    if(not(group.is_owner()))
      return;

    Teuchos::RCP<Teuchos::Comm<int> const> const comm =
      Teuchos::rcp(new Teuchos::MpiComm<int>(group.get_owner_communicator()));

    auto const rows = Teuchos::rcp(new Map(matrix_dealii.m(), n_rows, 0, comm));

    std::vector<GO> column_indices(n_rows);
    std::iota(column_indices.begin(),
              column_indices.end(),
              static_cast<GO>(partitioner->get_owned_range().first));
    for(auto const index : partitioner->get_ghosts())
      column_indices.push_back(index);
    // the entries of this map are owned by several processes
    auto const columns =
      Teuchos::rcp(new Map(Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(),
                           Teuchos::ArrayView<GO const>(column_indices),
                           0,
                           comm));

    auto const new_graph = Teuchos::rcp(
      new typename Matrix::crs_graph_type(rows, columns, offsets, indices, Teuchos::null));
    new_graph->fillComplete(rows, rows);
    graph = new_graph;

    src_tpetra = std::make_unique<MultiVector>(rows, 1);
    dst_tpetra = std::make_unique<MultiVector>(rows, 1);
  }

  /**
   * Must only be called by the ranks that work with the device. The view with the values is reset,
   * since smoothers like ILU access the matrix on the host, which is only possible in Trilinos if
   * there are no other references to the data on the device.
   */
  template<typename Values, typename Modes>
  void
  initialize_preconditioner(Values &                       values,
                            Modes const &                  modes_host,
                            Teuchos::ParameterList const & parameters)
  {
    matrix = Teuchos::rcp(new Matrix(graph, values));
    values = Values();
    if(not matrix->isFillComplete())
      matrix->fillComplete(graph->getDomainMap(), graph->getRangeMap());

    Teuchos::ParameterList parameter_list(parameters);

    // For systems, MueLu drops entries differently on the GPU than on the CPU, which leads to up to
    // twice as many iterations.
    if(parameter_list.get<int>("number of equations", 1) > 1)
      parameter_list.set("aggregation: drop tol", 0.0);

    // The default algorithm for (I - omega D^{-1} A) P calculates wrong values on the GPU if the
    // rows have more than about 32 entries (Trilinos 17.3), i.e. AMG converges slowly. Use separate
    // products instead, which are equally fast.
    parameter_list.sublist("matrixmatrix: kernel params").set("cuda: jacobi algorithm", "MSAK");

    auto const modes = Teuchos::rcp(new MultiVector(graph->getDomainMap(), modes_host.extent(1)));
    {
      auto const view = modes->getLocalViewHost(Tpetra::Access::OverwriteAll);
      AssertThrow(view.extent(0) == modes_host.extent(0), dealii::ExcInternalError());
      for(unsigned int mode = 0; mode < view.extent(1); ++mode)
        for(std::size_t i = 0; i < view.extent(0); ++i)
          view(i, mode) = modes_host(i, mode);
    }
    parameter_list.sublist("user data").set("Nullspace", modes);

    Teuchos::RCP<Operator> const matrix_operator = matrix;
    preconditioner = MueLu::CreateTpetraPreconditioner(matrix_operator, parameter_list);
  }

  /**
   * Does nothing if this rank has no data on the device.
   */
  template<typename OperatorType>
  void
  apply_operator(Teuchos::RCP<OperatorType> const & op,
                 VectorType &                       dst,
                 VectorType const &                 src) const
  {
    if(op.is_null())
      return;

    copy(*src_tpetra, src);
    op->apply(*src_tpetra, *dst_tpetra);
    copy(dst, *dst_tpetra);
  }

  void
  apply_cycles(VectorType & dst, VectorType const & src) const
  {
    apply_operator(preconditioner, dst, src);

    // further cycles are applied to the residual
    for(unsigned int cycle = 1; cycle < n_cycles; ++cycle)
    {
      apply_operator(matrix, residual, dst);
      residual.sadd(-1.0, 1.0, src);
      apply_operator(preconditioner, update, residual);
      dst += update;
    }
  }

  // Destroyed after the objects of Trilinos, which use the communicator of the group.
  std::shared_ptr<GroupPartitioner const> partitioner;

  // Entries of the matrix: first entry of this rank, number of entries of all ranks that share the
  // device, and original position of every entry of this rank
  std::size_t              first_entry = 0, n_entries = 0;
  std::vector<std::size_t> permutation;

  // row of the matrix for every entry of a vector, for all ranks that share the device
  bool                                      is_renumbered = false;
  Kokkos::View<unsigned int *, MemorySpace> new_indices;

  // The objects of Trilinos only exist on the ranks that work with the device.
  Teuchos::RCP<typename Matrix::crs_graph_type const> graph;
  Teuchos::RCP<Matrix>                                matrix;
  Teuchos::RCP<Preconditioner>                        preconditioner;

  unsigned int n_cycles = 1;

  // avoid memory allocations in every application
  mutable std::unique_ptr<MultiVector> src_tpetra, dst_tpetra;

  mutable VectorType solution, right_hand_side, residual, update;
};

AlgebraicMultigrid::AlgebraicMultigrid() : implementation(std::make_unique<Implementation>())
{
}

AlgebraicMultigrid::~AlgebraicMultigrid() = default;

void
AlgebraicMultigrid::initialize(dealii::TrilinosWrappers::SparseMatrix const & matrix,
                               Teuchos::ParameterList const &                 parameters,
                               std::vector<std::vector<double>> const &       near_null_space,
                               unsigned int const                             n_cycles,
                               std::vector<unsigned int> const &              new_indices)
{
  typedef typename Implementation::Matrix Matrix;

  if(implementation->partitioner == nullptr)
  {
    implementation->initialize_structure(matrix);
    implementation->initialize_numbering(new_indices, matrix.get_mpi_communicator());
  }

  implementation->n_cycles = n_cycles;

  // release the memory on the device before the new levels are set up
  implementation->preconditioner = Teuchos::null;
  implementation->matrix         = Teuchos::null;

  RankGroup const & group = implementation->partitioner->get_group();

  typename Matrix::local_matrix_device_type::values_type::non_const_type values;
  {
    auto const values_host = matrix.trilinos_matrix().getLocalMatrixHost().values;
    AssertDimension(values_host.extent(0), implementation->permutation.size());

    auto const values_group =
      create_shared_view(group, values, "values", implementation->n_entries);
    for(std::size_t i = 0; i < implementation->permutation.size(); ++i)
      values_group(implementation->first_entry + i) = values_host(implementation->permutation[i]);
    values_group.copy_to_device(values);
  }

  unsigned int const n_rows = implementation->partitioner->get_owned_range().second;
  typedef Kokkos::View<double **, Kokkos::LayoutLeft, Kokkos::HostSpace> Modes;
  SharedView<Modes> const                                                modes_group(group,
                                      false /* pinned */,
                                      std::size_t(n_rows),
                                      near_null_space.size());
  std::size_t const                                                      first_row =
    group.get_offset_and_sum(matrix.locally_owned_range_indices().n_elements()).first;
  for(unsigned int mode = 0; mode < near_null_space.size(); ++mode)
    for(std::size_t i = 0; i < near_null_space[mode].size(); ++i)
      modes_group(first_row + i, mode) = near_null_space[mode][i];
  modes_group.synchronize();

  if(group.is_owner())
  {
    try
    {
      implementation->initialize_preconditioner(values, modes_group.get_view(), parameters);
    }
    catch(std::exception const & exception)
    {
      // The other ranks of the group would wait forever.
      if(group.size() > 1)
      {
        std::cerr << "Setup of algebraic multigrid on the GPU failed:" << std::endl
                  << exception.what() << std::endl;
        MPI_Abort(matrix.get_mpi_communicator(), 1);
      }
      throw;
    }
  }

  // wait until the memory can be used again
  modes_group.synchronize();
  group.release_unused_memory();
}

GroupPartitioner const &
AlgebraicMultigrid::get_group_partitioner() const
{
  AssertThrow(implementation->partitioner != nullptr, dealii::ExcNotInitialized());
  return *implementation->partitioner;
}

template<typename Number>
void
AlgebraicMultigrid::vmult(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const
{
  if constexpr(std::is_same_v<Number, double>)
  {
    if(not implementation->is_renumbered)
    {
      implementation->apply_cycles(dst, src);
      return;
    }
  }

  implementation->copy_to_matrix_numbering(implementation->right_hand_side, src);
  implementation->apply_cycles(implementation->solution, implementation->right_hand_side);
  implementation->copy_from_matrix_numbering(dst, implementation->solution);
}

template<typename Number>
unsigned int
AlgebraicMultigrid::solve(VectorDevice<Number> &            dst,
                          VectorDevice<Number> const &      src,
                          MultigridCoarseGridSolver const & solver_type,
                          SolverData const &                solver_data) const
{
  typedef typename Implementation::VectorType VectorType;

  VectorType & solution        = implementation->solution;
  VectorType & right_hand_side = implementation->right_hand_side;

  implementation->copy_to_matrix_numbering(solution, dst);
  implementation->copy_to_matrix_numbering(right_hand_side, src);

  typename Implementation::MatrixWrapper const         matrix{*implementation};
  typename Implementation::PreconditionerWrapper const preconditioner{*implementation};

  dealii::ReductionControl solver_control = create_solver_control(solver_data.max_iter,
                                                                  solver_data.abs_tol,
                                                                  solver_data.rel_tol,
                                                                  solver_data.rel_tol_reference,
                                                                  right_hand_side);

  if(solver_type == MultigridCoarseGridSolver::CG)
  {
    dealii::SolverCG<VectorType> solver(solver_control);
    solver.solve(matrix, solution, right_hand_side, preconditioner);
  }
  else if(solver_type == MultigridCoarseGridSolver::GMRES)
  {
    typename dealii::SolverGMRES<VectorType>::AdditionalData gmres_data;
    gmres_data.max_n_tmp_vectors     = solver_data.max_krylov_size;
    gmres_data.right_preconditioning = true;

    dealii::SolverGMRES<VectorType> solver(solver_control, gmres_data);
    solver.solve(matrix, solution, right_hand_side, preconditioner);
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented."));
  }

  implementation->copy_from_matrix_numbering(dst, solution);

  return solver_control.last_step();
}

#  define EXADG_INSTANTIATE_ALGEBRAIC_MULTIGRID(Number)                                           \
    template void AlgebraicMultigrid::vmult(VectorDevice<Number> &, VectorDevice<Number> const &) \
      const;                                                                                      \
    template unsigned int AlgebraicMultigrid::solve(VectorDevice<Number> &,                       \
                                                    VectorDevice<Number> const &,                 \
                                                    MultigridCoarseGridSolver const &,            \
                                                    SolverData const &) const;

EXADG_INSTANTIATE_ALGEBRAIC_MULTIGRID(float)
EXADG_INSTANTIATE_ALGEBRAIC_MULTIGRID(double)

} // namespace Portable
} // namespace ExaDG

#endif
