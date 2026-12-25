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
#  include <Tpetra_CrsMatrix.hpp>
DEAL_II_ENABLE_EXTRA_DIAGNOSTICS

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
      implementation.apply_operator(*implementation.matrix, dst, src);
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

  void
  initialize_structure(dealii::TrilinosWrappers::SparseMatrix const & matrix_dealii)
  {
    auto const & matrix_host = matrix_dealii.trilinos_matrix();

    auto const copy_map = [&](auto const & map) {
      return Teuchos::rcp(
        new Map(map.getGlobalNumElements(), map.getLocalElementList(), 0, matrix_host.getComm()));
    };
    auto const rows   = copy_map(*matrix_host.getRowMap());
    auto const domain = copy_map(*matrix_host.getDomainMap());
    auto const range  = copy_map(*matrix_host.getRangeMap());
    // the entries of this map are owned by several processes
    auto const columns =
      Teuchos::rcp(new Map(Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(),
                           matrix_host.getColMap()->getLocalElementList(),
                           0,
                           matrix_host.getComm()));

    auto const graph_host = matrix_host.getLocalMatrixHost().graph;

    typedef typename Matrix::local_matrix_device_type LocalMatrix;

    typename LocalMatrix::row_map_type::non_const_type offsets("offsets",
                                                               graph_host.row_map.extent(0));
    typename LocalMatrix::index_type::non_const_type   indices("indices",
                                                             graph_host.entries.extent(0));

    auto const offsets_host = Kokkos::create_mirror_view(offsets);
    for(std::size_t i = 0; i < offsets_host.extent(0); ++i)
      offsets_host(i) = graph_host.row_map(i);
    Kokkos::deep_copy(offsets, offsets_host);

    auto const indices_host = Kokkos::create_mirror_view(indices);
    for(std::size_t i = 0; i < indices_host.extent(0); ++i)
      indices_host(i) = graph_host.entries(i);
    Kokkos::deep_copy(indices, indices_host);

    auto const new_graph = Teuchos::rcp(
      new typename Matrix::crs_graph_type(rows, columns, offsets, indices, Teuchos::null));
    new_graph->fillComplete(domain, range);
    graph = new_graph;

    src_tpetra = std::make_unique<MultiVector>(domain, 1);
    dst_tpetra = std::make_unique<MultiVector>(range, 1);

    auto const partitioner = std::make_shared<dealii::Utilities::MPI::Partitioner>(
      matrix_dealii.locally_owned_range_indices(), matrix_dealii.get_mpi_communicator());
    for(VectorType * const vector : {&solution, &right_hand_side, &residual, &update})
      vector->reinit(partitioner);
  }

  void
  apply_operator(Operator const & op, VectorType & dst, VectorType const & src) const
  {
    copy(*src_tpetra, src);
    op.apply(*src_tpetra, *dst_tpetra);
    copy(dst, *dst_tpetra);
  }

  void
  apply_cycles(VectorType & dst, VectorType const & src) const
  {
    apply_operator(*preconditioner, dst, src);

    // further cycles are applied to the residual
    for(unsigned int cycle = 1; cycle < n_cycles; ++cycle)
    {
      apply_operator(*matrix, residual, dst);
      residual.sadd(-1.0, 1.0, src);
      apply_operator(*preconditioner, update, residual);
      dst += update;
    }
  }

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
                               unsigned int const                             n_cycles)
{
  typedef typename Implementation::Matrix      Matrix;
  typedef typename Implementation::MultiVector MultiVector;

  if(implementation->graph.is_null())
    implementation->initialize_structure(matrix);

  implementation->n_cycles = n_cycles;

  // release the memory on the device before the new levels are set up
  implementation->preconditioner = Teuchos::null;
  implementation->matrix         = Teuchos::null;

  {
    auto const values_host = matrix.trilinos_matrix().getLocalMatrixHost().values;

    typename Matrix::local_matrix_device_type::values_type::non_const_type values(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "values"), values_host.extent(0));
    Kokkos::deep_copy(values, values_host);

    implementation->matrix = Teuchos::rcp(new Matrix(implementation->graph, values));
    if(not implementation->matrix->isFillComplete())
      implementation->matrix->fillComplete(implementation->graph->getDomainMap(),
                                           implementation->graph->getRangeMap());
  }

  Teuchos::ParameterList parameter_list(parameters);

  // For systems, MueLu drops entries differently on the GPU than on the CPU, which leads to up to
  // twice as many iterations.
  if(parameter_list.get<int>("number of equations", 1) > 1)
    parameter_list.set("aggregation: drop tol", 0.0);

  // The default algorithm for (I - omega D^{-1} A) P calculates wrong values on the GPU if the rows
  // have more than about 32 entries (Trilinos 17.3), i.e. AMG converges slowly. Use separate
  // products instead, which are equally fast.
  parameter_list.sublist("matrixmatrix: kernel params").set("cuda: jacobi algorithm", "MSAK");

  auto const domain = implementation->graph->getDomainMap();
  auto const modes  = Teuchos::rcp(new MultiVector(domain, near_null_space.size()));
  {
    auto const view = modes->getLocalViewHost(Tpetra::Access::OverwriteAll);
    for(unsigned int mode = 0; mode < near_null_space.size(); ++mode)
    {
      AssertThrow(near_null_space[mode].size() == view.extent(0), dealii::ExcInternalError());
      for(unsigned int i = 0; i < view.extent(0); ++i)
        view(i, mode) = near_null_space[mode][i];
    }
  }
  parameter_list.sublist("user data").set("Nullspace", modes);

  Teuchos::RCP<typename Implementation::Operator> const matrix_operator = implementation->matrix;
  implementation->preconditioner =
    MueLu::CreateTpetraPreconditioner(matrix_operator, parameter_list);
}

template<typename Number>
void
AlgebraicMultigrid::vmult(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const
{
  if constexpr(std::is_same_v<Number, double>)
    implementation->apply_cycles(dst, src);
  else
  {
    copy_on_device(implementation->right_hand_side, src);
    implementation->apply_cycles(implementation->solution, implementation->right_hand_side);
    copy_on_device(dst, implementation->solution);
  }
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

  copy_on_device(solution, dst);
  copy_on_device(right_hand_side, src);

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

  copy_on_device(dst, solution);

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
