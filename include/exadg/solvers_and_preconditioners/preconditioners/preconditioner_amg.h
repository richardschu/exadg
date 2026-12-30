/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_PRECONDITIONER_AMG_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_PRECONDITIONER_AMG_H_

// deal.II
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/petsc_precondition.h>
#include <deal.II/lac/petsc_solver.h>
#include <deal.II/lac/petsc_sparse_matrix.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>

// Trilinos
#ifdef DEAL_II_WITH_TRILINOS
DEAL_II_DISABLE_EXTRA_DIAGNOSTICS
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
#    include <ml_MultiLevelPreconditioner.h>
#  endif
DEAL_II_ENABLE_EXTRA_DIAGNOSTICS
#endif

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/portable/algebraic_multigrid.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/solvers/iterative_solvers_dealii_wrapper.h>
#include <exadg/solvers_and_preconditioners/utilities/linear_algebra_utilities.h>
#include <exadg/utilities/device.h>
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
template<int dim, int spacedim>
std::unique_ptr<MPI_Comm, void (*)(MPI_Comm *)>
create_subcommunicator(dealii::DoFHandler<dim, spacedim> const & dof_handler,
                       unsigned int const mg_level = dealii::numbers::invalid_unsigned_int)
{
  dealii::types::global_dof_index const n_locally_owned =
    (mg_level != dealii::numbers::invalid_unsigned_int) ?
      dof_handler.locally_owned_mg_dofs(mg_level).n_elements() :
      dof_handler.locally_owned_dofs().n_elements();

  MPI_Comm const mpi_comm = dof_handler.get_mpi_communicator();

  // In case some of the MPI ranks do not own degrees of freedom on this level,
  // create a sub-communicator to exclude those processes from matrix-based
  // operations. The custom deleter frees the split communicator on destruction.
  if(dealii::Utilities::MPI::min(n_locally_owned, mpi_comm) == 0)
  {
    std::unique_ptr<MPI_Comm, void (*)(MPI_Comm *)> subcommunicator(new MPI_Comm,
                                                                    [](MPI_Comm * comm) {
                                                                      MPI_Comm_free(comm);
                                                                      delete comm;
                                                                    });
    MPI_Comm_split(mpi_comm,
                   n_locally_owned > 0,
                   dealii::Utilities::MPI::this_mpi_process(mpi_comm),
                   subcommunicator.get());

    return subcommunicator;
  }
  else
  {
    std::unique_ptr<MPI_Comm, void (*)(MPI_Comm *)> communicator(new MPI_Comm, [](MPI_Comm * comm) {
      delete comm;
    });
    *communicator = mpi_comm;

    return communicator;
  }
}

#if defined(DEAL_II_WITH_TRILINOS) && defined(DEAL_II_TRILINOS_WITH_EPETRA)
inline Teuchos::ParameterList
get_ML_parameter_list(dealii::TrilinosWrappers::PreconditionAMG::AdditionalData const & ml_data,
                      int const                                                         dimension)
{
  Teuchos::ParameterList parameter_list;

  // Slightly modified from deal::PreconditionAMG::AdditionalData::set_parameters().
  if(ml_data.elliptic == true)
  {
    ML_Epetra::SetDefaults("SA", parameter_list);
  }
  else
  {
    ML_Epetra::SetDefaults("NSSA", parameter_list);
    parameter_list.set("aggregation: block scaling", true);
  }
  parameter_list.set("aggregation: type", "Uncoupled");
  parameter_list.set("smoother: type", ml_data.smoother_type);
  parameter_list.set("coarse: type", ml_data.coarse_type);

// Force re-initialization of the random seed to make ML deterministic
// (only supported in trilinos >12.2):
#  if DEAL_II_TRILINOS_VERSION_GTE(12, 4, 0)
  parameter_list.set("initialize random seed", true);
#  endif

  parameter_list.set("smoother: sweeps", static_cast<int>(ml_data.smoother_sweeps));
  parameter_list.set("cycle applications", static_cast<int>(ml_data.n_cycles));
  if(ml_data.w_cycle == true)
  {
    parameter_list.set("prec type", "MGW");
  }
  else
  {
    parameter_list.set("prec type", "MGV");
  }

  parameter_list.set("smoother: Chebyshev alpha", 10.);
  parameter_list.set("smoother: ifpack overlap", static_cast<int>(ml_data.smoother_overlap));
  parameter_list.set("aggregation: threshold", ml_data.aggregation_threshold);

  // Minimum size of the coarse problem, i.e. no coarser problems
  // smaller than `coarse: max size` are constructed.
  parameter_list.set("coarse: max size", 2000);

  // This extends the settings in `dealii::PreconditionAMG::AdditionalData::set_parameters()`.
  parameter_list.set("repartition: enable", 1);
  parameter_list.set("repartition: max min ratio", 1.3);
  parameter_list.set("repartition: min per proc", 300);
  parameter_list.set("repartition: partitioner", "Zoltan");
  parameter_list.set("repartition: Zoltan dimensions", dimension);

  if(ml_data.output_details)
  {
    parameter_list.set("ML output", 10);
  }
  else
  {
    parameter_list.set("ML output", 0);
  }

  return parameter_list;
}
#endif

#if defined(DEAL_II_WITH_TRILINOS) && !defined(DEAL_II_TRILINOS_WITH_EPETRA)
// `new_indices` contains the local index in `dst` for every entry of `src`, or is empty if the
// numbering is the same.
inline void
copy_to_tpetra(dealii::TrilinosWrappers::MPI::Vector &                    dst,
               dealii::LinearAlgebra::distributed::Vector<double> const & src,
               std::vector<unsigned int> const &                          new_indices = {})
{
  auto view = dst.trilinos_vector().getLocalViewHost(Tpetra::Access::OverwriteAll);
  for(unsigned int i = 0; i < src.locally_owned_size(); ++i)
    view(new_indices.empty() ? i : new_indices[i], 0) = src.local_element(i);
}

inline void
copy_from_tpetra(dealii::LinearAlgebra::distributed::Vector<double> & dst,
                 dealii::TrilinosWrappers::MPI::Vector const &        src,
                 std::vector<unsigned int> const &                    new_indices = {})
{
  auto view = src.trilinos_vector().getLocalViewHost(Tpetra::Access::ReadOnly);
  for(unsigned int i = 0; i < dst.locally_owned_size(); ++i)
    dst.local_element(i) = view(new_indices.empty() ? i : new_indices[i], 0);
}

/**
 * MueLu aggregates blocks of consecutive unknowns, and each aggregate has to contain unknowns of
 * all components. With one unknown per component and block, this requires that the components
 * alternate. If the unknowns of a cell are sorted by components instead (discontinuous elements),
 * all unknowns of a cell form one block. Returns 0 if there is no constant block size, e.g. for
 * discontinuous elements on meshes with different types of cells.
 */
inline unsigned int
get_block_size_aggregation(std::vector<std::vector<bool>> const & constant_modes,
                           unsigned int const                     n_components,
                           MPI_Comm const &                       mpi_comm)
{
  unsigned int const n_dofs = constant_modes.empty() ? 0 : constant_modes[0].size();

  auto const has_period = [&](unsigned int const block_size) {
    for(auto const & mode : constant_modes)
      for(unsigned int i = block_size; i < n_dofs; ++i)
        if(mode[i] != mode[i - block_size])
          return false;
    return n_dofs % block_size == 0;
  };

  // the second block starts where the first component follows the last one
  unsigned int block_size = std::min(n_dofs, 1U);
  while(block_size < n_dofs and
        not(constant_modes[0][block_size] and constant_modes[n_components - 1][block_size - 1]))
    ++block_size;

  unsigned int const max_block_size = dealii::Utilities::MPI::max(block_size, mpi_comm);
  bool const         is_valid =
    n_dofs == 0 or (block_size == max_block_size and has_period(max_block_size));

  return dealii::Utilities::MPI::logical_and(is_valid, mpi_comm) ? max_block_size : 0;
}

/**
 * Local numbering with alternating components, which keeps the order of the unknowns of every
 * component. Returns false if this is not possible, i.e. if an unknown does not belong to exactly
 * one component, or if a process does not own the same number of unknowns of all components.
 */
inline bool
compute_numbering_with_alternating_components(std::vector<unsigned int> &            new_indices,
                                              std::vector<std::vector<bool>> const & constant_modes,
                                              unsigned int const                     n_components,
                                              MPI_Comm const &                       mpi_comm)
{
  unsigned int const n_dofs = constant_modes.empty() ? 0 : constant_modes[0].size();

  new_indices.resize(n_dofs);

  bool                      is_valid = true;
  std::vector<unsigned int> n_dofs_per_component(n_components, 0);
  for(unsigned int i = 0; i < n_dofs; ++i)
  {
    unsigned int component = 0, n_modes = 0;
    for(unsigned int c = 0; c < n_components; ++c)
    {
      if(constant_modes[c][i])
      {
        component = c;
        ++n_modes;
      }
    }
    is_valid       = is_valid and n_modes == 1;
    new_indices[i] = n_components * (n_dofs_per_component[component]++) + component;
  }
  for(unsigned int const n : n_dofs_per_component)
    is_valid = is_valid and n * n_components == n_dofs;

  return dealii::Utilities::MPI::logical_and(is_valid, mpi_comm);
}

/**
 * Copies `src` to `dst` with the numbering `new_indices` of the locally owned rows and columns.
 * The structure of `dst` is only set up if `dst` is empty.
 */
inline void
renumber_matrix(dealii::TrilinosWrappers::SparseMatrix &       dst,
                dealii::TrilinosWrappers::SparseMatrix const & src,
                std::vector<unsigned int> const &              new_indices)
{
  typedef dealii::types::global_dof_index Index;

  auto const &   matrix     = src.trilinos_matrix();
  auto const     local      = matrix.getLocalMatrixHost();
  auto const     column_map = matrix.getColMap()->getLocalElementList();
  MPI_Comm const mpi_comm   = src.get_mpi_communicator();

  dealii::IndexSet const owned = src.locally_owned_range_indices();
  Index const            begin = owned.n_elements() > 0 ? *owned.begin() : 0;

  AssertThrow(owned.n_elements() == new_indices.size() and owned.is_contiguous(),
              dealii::ExcInternalError());

  // new indices of all columns, including the ones owned by other processes
  std::vector<Index> columns(column_map.begin(), column_map.end());
  {
    dealii::IndexSet   relevant(owned.size());
    std::vector<Index> sorted_columns(columns);
    std::sort(sorted_columns.begin(), sorted_columns.end());
    relevant.add_indices(sorted_columns.begin(), sorted_columns.end());

    // integers up to 2^53 are represented exactly
    dealii::LinearAlgebra::distributed::Vector<double> indices(owned, relevant, mpi_comm);
    for(unsigned int i = 0; i < new_indices.size(); ++i)
      indices.local_element(i) = static_cast<double>(begin + new_indices[i]);
    indices.update_ghost_values();
    for(Index & column : columns)
      column = static_cast<Index>(indices(column));
  }

  std::vector<Index> row_columns;
  auto const         get_columns = [&](unsigned int const row) {
    row_columns.clear();
    for(std::size_t i = local.graph.row_map(row); i < local.graph.row_map(row + 1); ++i)
      row_columns.push_back(columns[local.graph.entries(i)]);
  };

  if(dst.m() == 0)
  {
    dealii::DynamicSparsityPattern sparsity_pattern(src.m(), src.n(), owned);
    for(unsigned int row = 0; row < new_indices.size(); ++row)
    {
      get_columns(row);
      std::sort(row_columns.begin(), row_columns.end());
      sparsity_pattern.add_entries(begin + new_indices[row],
                                   row_columns.begin(),
                                   row_columns.end(),
                                   true /* sorted */);
    }
    dst.reinit(owned, sparsity_pattern, mpi_comm);
  }

  std::vector<double> values;
  for(unsigned int row = 0; row < new_indices.size(); ++row)
  {
    get_columns(row);
    values.clear();
    for(std::size_t i = local.graph.row_map(row); i < local.graph.row_map(row + 1); ++i)
      values.push_back(local.values(i));
    dst.set(begin + new_indices[row], row_columns.size(), row_columns.data(), values.data());
  }
  dst.compress(dealii::VectorOperation::insert);
}

// MueLu counterpart of get_ML_parameter_list()
inline Teuchos::ParameterList
get_MueLu_parameter_list(TrilinosAMGData const & data)
{
  Teuchos::ParameterList list;
  list.set("verbosity", data.output_details ? "high" : "none");
  list.set("multigrid algorithm", data.elliptic ? "sa" : "unsmoothed");
  list.set("problem: symmetric", data.elliptic);
  list.set("cycle type", data.w_cycle ? "W" : "V");
  list.set("aggregation: type", "uncoupled");
  list.set("aggregation: drop tol", data.aggregation_threshold);
  list.set("coarse: max size", 2000);
  list.set("smoother: overlap", static_cast<int>(data.smoother_overlap));

  std::string const        smoother = data.smoother_type;
  Teuchos::ParameterList & params   = list.sublist("smoother: params");
  if(smoother == "Chebyshev")
  {
    list.set("smoother: type", "CHEBYSHEV");
    params.set("chebyshev: degree", static_cast<int>(data.smoother_sweeps));
    params.set("chebyshev: ratio eigenvalue", 10.0);
  }
  else if(smoother == "ILU")
  {
    list.set("smoother: type", "RILUK");
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Smoother type not implemented for MueLu."));
  }

  // "Amesos-KLU" is the name of the direct solver in ML
  std::string const coarse = data.coarse_type;
  AssertThrow(coarse == "Amesos-KLU" or coarse == "KLU2",
              dealii::ExcMessage("Coarse solver type not implemented for MueLu."));
  list.set("coarse: type", "KLU2");
  return list;
}
#endif

#ifdef DEAL_II_WITH_TRILINOS
template<typename Operator>
class PreconditionerML : public PreconditionerBase<double>
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<double> VectorType;

  typedef TrilinosAMGData MLData;

public:
  // distributed sparse system matrix
  dealii::TrilinosWrappers::SparseMatrix system_matrix;

private:
  dealii::TrilinosWrappers::PreconditionAMG amg;

public:
  /**
   * The matrix is assembled on the CPU. With `Device::GPU`, the setup and the application of AMG
   * run on the GPU.
   */
  PreconditionerML(Operator const & op,
                   bool const       initialize,
                   MLData           ml_data = MLData(),
                   Device const     device  = Device::CPU)
    : pde_operator(op), ml_data(ml_data), device(device)
  {
#  ifdef EXADG_WITH_PORTABLE_ALGEBRAIC_MULTIGRID
    if(device == Device::GPU)
      amg_device = std::make_unique<Portable::AlgebraicMultigrid>();
#  else
    AssertThrow(device == Device::CPU,
                dealii::ExcMessage("AMG on the GPU requires Trilinos with MueLu for Tpetra."));
#  endif

    // initialize system matrix
    pde_operator.init_system_matrix(system_matrix,
                                    op.get_matrix_free().get_dof_handler().get_mpi_communicator());

    if(initialize)
    {
      this->update();
    }
  }

  void
  vmult(VectorType & dst, VectorType const & src) const override
  {
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
    amg.vmult(dst, src);
#  else
    AssertThrow(device == Device::CPU,
                dealii::ExcMessage("AMG is set up for the GPU, use vmult_device()."));

    copy_to_tpetra(tpetra_src, src, new_indices);
    amg.vmult(tpetra_dst, tpetra_src);
    // further cycles are applied to the residual
    for(unsigned int cycle = 1; cycle < ml_data.n_cycles; ++cycle)
    {
      get_matrix_amg().vmult(tpetra_residual, tpetra_dst);
      tpetra_residual.sadd(-1.0, 1.0, tpetra_src);
      amg.vmult(tpetra_update, tpetra_residual);
      tpetra_dst += tpetra_update;
    }
    copy_from_tpetra(dst, tpetra_dst, new_indices);
#  endif
  }

  /**
   * Same as `vmult()` and `apply_krylov_solver_with_amg_preconditioner()` for vectors on the GPU.
   */
  template<typename Number>
  void
  vmult_device(Portable::VectorDevice<Number> &       dst,
               Portable::VectorDevice<Number> const & src) const
  {
    AssertThrow(device == Device::GPU, dealii::ExcMessage("AMG is set up for the CPU."));
#  ifdef EXADG_WITH_PORTABLE_ALGEBRAIC_MULTIGRID
    amg_device->vmult(dst, src);
#  else
    (void)dst;
    (void)src;
#  endif
  }

  /**
   * Same as `vmult_device()`, but the vectors are copied from and to the CPU.
   */
  template<typename Number>
  void
  vmult_device(Portable::VectorHost<Number> & dst, Portable::VectorHost<Number> const & src) const
  {
    AssertThrow(device == Device::GPU, dealii::ExcMessage("AMG is set up for the CPU."));
#  ifdef EXADG_WITH_PORTABLE_ALGEBRAIC_MULTIGRID
    Portable::GroupPartitioner const & partitioner = amg_device->get_group_partitioner();

    Portable::VectorDevice<Number> dst_device(partitioner.get_partitioner()),
      src_device(partitioner.get_partitioner());
    partitioner.copy_to_device(src_device, src);
    amg_device->vmult(dst_device, src_device);
    partitioner.copy_to_host(dst, dst_device);
#  else
    (void)dst;
    (void)src;
#  endif
  }

  template<typename Number>
  unsigned int
  solve_device(Portable::VectorDevice<Number> &       dst,
               Portable::VectorDevice<Number> const & src,
               MultigridCoarseGridSolver const &      solver_type,
               SolverData const &                     solver_data) const
  {
    AssertThrow(device == Device::GPU, dealii::ExcMessage("AMG is set up for the CPU."));
#  ifdef EXADG_WITH_PORTABLE_ALGEBRAIC_MULTIGRID
    return amg_device->solve(dst, src, solver_type, solver_data);
#  else
    (void)dst;
    (void)src;
    (void)solver_type;
    (void)solver_data;
    return 0;
#  endif
  }

  unsigned int
  apply_krylov_solver_with_amg_preconditioner(VectorType &                      dst,
                                              VectorType const &                src,
                                              MultigridCoarseGridSolver const & solver_type,
                                              SolverData const &                solver_data) const
  {
    dealii::ReductionControl solver_control = create_solver_control(solver_data.max_iter,
                                                                    solver_data.abs_tol,
                                                                    solver_data.rel_tol,
                                                                    solver_data.rel_tol_reference,
                                                                    src);

    if(solver_type == MultigridCoarseGridSolver::CG)
    {
      dealii::SolverCG<VectorType> solver(solver_control);
      solver.solve(system_matrix, dst, src, *this);
    }
    else if(solver_type == MultigridCoarseGridSolver::GMRES)
    {
      typename dealii::SolverGMRES<VectorType>::AdditionalData gmres_data;
      gmres_data.max_n_tmp_vectors     = solver_data.max_krylov_size;
      gmres_data.right_preconditioning = true;

      dealii::SolverGMRES<VectorType> solver(solver_control, gmres_data);
      solver.solve(system_matrix, dst, src, *this);
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Not implemented."));
    }

    return solver_control.last_step();
  }

  void
  update() override
  {
    // Clear content of matrix since calculate_system_matrix() adds the result.
    system_matrix *= 0.0;

    // Re-calculate the system matrix.
    pde_operator.calculate_system_matrix(system_matrix);

    // Construct AMG preconditioner based on `Teuchos::ParameterList`.
    unsigned int const dimension = pde_operator.get_matrix_free().dimension;
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
    Teuchos::ParameterList parameter_list = get_ML_parameter_list(ml_data, dimension);
#  else
    Teuchos::ParameterList parameter_list = get_MueLu_parameter_list(ml_data);
#  endif

    // Add near null space basis vectors to `Teuchos::ParameterList`.
    // If the `std::vector<std::vector<double>> constant_modes_values`
    // were filled, use these, otherwise use `std::vector<std::vector<bool>> constant_modes`.
    std::vector<std::vector<bool>>   constant_modes;
    std::vector<std::vector<double>> constant_modes_values;
    pde_operator.get_constant_modes(constant_modes, constant_modes_values);
    MPI_Comm const & mpi_comm = system_matrix.get_mpi_communicator();
    bool const       some_constant_mode_set =
      dealii::Utilities::MPI::logical_or(constant_modes.size() > 0, mpi_comm);
    if(not some_constant_mode_set)
    {
      bool const some_constant_mode_values_set =
        dealii::Utilities::MPI::logical_or(constant_modes_values.size() > 0, mpi_comm);
      AssertThrow(some_constant_mode_values_set > 0,
                  dealii::ExcMessage(
                    "Neither `constant_modes` nor `constant_modes_values` were provided. "
                    "AMG setup requires near null space basis vectors."));

      // Attach constant modes only if they have contributions on this processor subdomain.
      if(constant_modes_values.size() > 0 and constant_modes_values[0].size() > 0)
      {
        ml_data.constant_modes_values = constant_modes_values;
      }
    }
    else
    {
      // Attach constant modes only if they have contributions on this processor subdomain.
      if(constant_modes.size() > 0 and constant_modes[0].size() > 0)
      {
        ml_data.constant_modes = constant_modes;
      }
    }

    // Add near null space basis vectors to `Teuchos::ParameterList`.
    // `ptr_distributed_modes` must stay alive for amg.initialize()
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
    std::unique_ptr<Epetra_MultiVector> ptr_operator_modes;
    ml_data.set_operator_null_space(parameter_list,
                                    ptr_operator_modes,
                                    system_matrix.trilinos_matrix());
#  else
    auto const             domain_map     = system_matrix.trilinos_rcp()->getDomainMap();
    unsigned int const     n_modes =
      dealii::Utilities::MPI::max(static_cast<unsigned int>(
                                    std::max(ml_data.constant_modes.size(),
                                             ml_data.constant_modes_values.size())),
                                  mpi_comm);
    // translations only, or translations and rotations (3 modes in 2D, 6 in 3D)
    unsigned int const n_rigid_body_modes = dimension * (dimension + 1) / 2;
    unsigned int       n_equations =
      (not some_constant_mode_set and n_modes == n_rigid_body_modes) ? dimension : n_modes;
    if(some_constant_mode_set)
    {
      n_equations = get_block_size_aggregation(ml_data.constant_modes, n_modes, mpi_comm);
      if(n_equations == 0)
      {
        n_equations   = n_modes;
        is_renumbered = compute_numbering_with_alternating_components(new_indices,
                                                                      ml_data.constant_modes,
                                                                      n_modes,
                                                                      mpi_comm);
        if(is_renumbered)
          renumber_matrix(renumbered_matrix, system_matrix, new_indices);
        else
          new_indices.clear();
      }
    }
    parameter_list.set("number of equations", static_cast<int>(n_equations));

    auto const get_mode = [&](unsigned int const mode, unsigned int const i) -> double {
      return some_constant_mode_set ? double(ml_data.constant_modes[mode][i]) :
                                      ml_data.constant_modes_values[mode][i];
    };

#    ifdef EXADG_WITH_PORTABLE_ALGEBRAIC_MULTIGRID
    if(device == Device::GPU)
    {
      std::vector<std::vector<double>> modes(
        n_modes, std::vector<double>(domain_map->getLocalNumElements()));
      for(unsigned int mode = 0; mode < n_modes; ++mode)
        for(unsigned int i = 0; i < modes[mode].size(); ++i)
          modes[mode][is_renumbered ? new_indices[i] : i] = get_mode(mode, i);

      amg_device->initialize(
        get_matrix_amg(), parameter_list, modes, ml_data.n_cycles, new_indices);

      this->update_needed = false;
      return;
    }
#    endif

    auto null_space = Teuchos::rcp(
      new Tpetra::MultiVector<
        double,
        dealii::LinearAlgebra::TpetraWrappers::TpetraTypes::LO,
        dealii::LinearAlgebra::TpetraWrappers::TpetraTypes::GO,
        dealii::LinearAlgebra::TpetraWrappers::TpetraTypes::NodeType<dealii::MemorySpace::Host>>(
        domain_map, n_modes));
    {
      auto view = null_space->getLocalViewHost(Tpetra::Access::OverwriteAll);
      for(unsigned int d = 0; d < n_modes; ++d)
        for(unsigned int i = 0; i < domain_map->getLocalNumElements(); ++i)
          view(is_renumbered ? new_indices[i] : i, d) = get_mode(d, i);
    }
    parameter_list.sublist("user data").set("Nullspace", null_space);

    // size() == 0 is not a collective decision, reinit() is collective
    if(not tpetra_vectors_initialized)
    {
      tpetra_vectors_initialized   = true;
      dealii::IndexSet const owned = system_matrix.locally_owned_domain_indices();
      tpetra_src.reinit(owned, mpi_comm);
      tpetra_dst.reinit(owned, mpi_comm);
      tpetra_residual.reinit(owned, mpi_comm);
      tpetra_update.reinit(owned, mpi_comm);
    }
#  endif

    // Initialize with the `Teuchos::ParameterList`.
#  ifdef DEAL_II_TRILINOS_WITH_EPETRA
    amg.initialize(system_matrix, parameter_list);
#  else
    amg.initialize(get_matrix_amg(), parameter_list);
#  endif

    this->update_needed = false;
  }

private:
  // reference to matrix-free operator
  Operator const & pde_operator;

  MLData ml_data;

  Device const device;

#  ifdef EXADG_WITH_PORTABLE_ALGEBRAIC_MULTIGRID
  std::unique_ptr<Portable::AlgebraicMultigrid> amg_device;
#  endif

#  ifndef DEAL_II_TRILINOS_WITH_EPETRA
  mutable dealii::TrilinosWrappers::MPI::Vector tpetra_src, tpetra_dst, tpetra_residual,
    tpetra_update;
  bool tpetra_vectors_initialized = false;

  // The matrix with the numbering used by AMG, see get_block_size_aggregation().
  dealii::TrilinosWrappers::SparseMatrix const &
  get_matrix_amg() const
  {
    return is_renumbered ? renumbered_matrix : system_matrix;
  }

  // local indices used by AMG, empty if AMG uses the numbering of the system matrix
  std::vector<unsigned int>              new_indices;
  bool                                   is_renumbered = false;
  dealii::TrilinosWrappers::SparseMatrix renumbered_matrix;
#  endif
};
#endif

#ifdef DEAL_II_WITH_PETSC
/*
 * Wrapper class for BoomerAMG from Hypre
 */
template<typename Operator, typename Number>
class PreconditionerBoomerAMG : public PreconditionerBase<Number>
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef dealii::PETScWrappers::PreconditionBoomerAMG::AdditionalData BoomerData;

  // subcommunicator; declared before the matrix to ensure that it gets
  // deleted after the matrix and preconditioner depending on it
  std::unique_ptr<MPI_Comm, void (*)(MPI_Comm *)> subcommunicator;

public:
  // distributed sparse system matrix
  dealii::PETScWrappers::MPI::SparseMatrix system_matrix;

  // amg preconditioner for access by PETSc solver
  dealii::PETScWrappers::PreconditionBoomerAMG amg;

  PreconditionerBoomerAMG(Operator const & op,
                          bool const       initialize,
                          BoomerData       boomer_data = BoomerData())
    : subcommunicator(
        create_subcommunicator(op.get_matrix_free().get_dof_handler(op.get_dof_index()),
                               op.get_matrix_free().get_mg_level())),
      pde_operator(op),
      boomer_data(boomer_data),
      petsc_vector_src(nullptr),
      petsc_vector_dst(nullptr)
  {
    // initialize system matrix
    pde_operator.init_system_matrix(system_matrix, *subcommunicator);

    if(initialize)
    {
      this->update();
    }
  }

  ~PreconditionerBoomerAMG()
  {
    if(petsc_vector_dst != nullptr)
    {
      PetscErrorCode ierr = VecDestroy(&petsc_vector_dst);
      AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
    }
    if(petsc_vector_src != nullptr)
    {
      PetscErrorCode ierr = VecDestroy(&petsc_vector_src);
      AssertThrow(ierr == 0, dealii::ExcPETScError(ierr));
    }
  }

  void
  vmult(VectorType & dst, VectorType const & src) const override
  {
    if(system_matrix.m() > 0)
      apply_petsc_operation(dst,
                            src,
                            petsc_vector_dst,
                            petsc_vector_src,
                            [&](dealii::PETScWrappers::VectorBase &       petsc_dst,
                                dealii::PETScWrappers::VectorBase const & petsc_src) {
                              amg.vmult(petsc_dst, petsc_src);
                            });
  }

  unsigned int
  apply_krylov_solver_with_amg_preconditioner(VectorType &                      dst,
                                              VectorType const &                src,
                                              MultigridCoarseGridSolver const & solver_type,
                                              SolverData const &                solver_data) const
  {
    // PETSc monitors the preconditioned residual by default, which is not comparable to |b|
    AssertThrow(solver_data.rel_tol_reference == RelTolReference::InitialResidual,
                dealii::ExcNotImplemented("Only RelTolReference::InitialResidual is "
                                          "implemented for PETSc solvers."));

    unsigned int n_iter = 0;
    if(system_matrix.m() > 0)
    {
      apply_petsc_operation(dst,
                            src,
                            petsc_vector_dst,
                            petsc_vector_src,
                            [&](dealii::PETScWrappers::VectorBase &       petsc_dst,
                                dealii::PETScWrappers::VectorBase const & petsc_src) {
                              dealii::ReductionControl solver_control(solver_data.max_iter,
                                                                      solver_data.abs_tol,
                                                                      solver_data.rel_tol);

                              if(solver_type == MultigridCoarseGridSolver::CG)
                              {
                                dealii::PETScWrappers::SolverCG solver(solver_control);
                                solver.solve(system_matrix, petsc_dst, petsc_src, amg);
                              }
                              else if(solver_type == MultigridCoarseGridSolver::GMRES)
                              {
                                dealii::PETScWrappers::SolverGMRES solver(solver_control);
                                solver.solve(system_matrix, petsc_dst, petsc_src, amg);
                              }
                              else
                              {
                                AssertThrow(false, dealii::ExcMessage("Not implemented."));
                              }
                              n_iter = solver_control.last_step();
                            });
    }
    return n_iter;
  }

  void
  update() override
  {
    // clear content of matrix since the next calculate_system_matrix calls
    // add their result; since we might run this on a sub-communicator, we
    // skip the processes that do not participate in the matrix and have size
    // zero
    if(system_matrix.m() > 0)
      system_matrix = 0.0;

    calculate_preconditioner();

    this->update_needed = false;
  }

private:
  void
  calculate_preconditioner()
  {
    // calculate_matrix in case the current MPI rank participates in the PETSc communicator
    if(system_matrix.m() > 0)
    {
      pde_operator.calculate_system_matrix(system_matrix);

      amg.initialize(system_matrix, boomer_data);

      if(petsc_vector_dst == nullptr)
      {
        dealii::LinearAlgebra::distributed::Vector<typename Operator::value_type> vector;
        pde_operator.initialize_dof_vector(vector);
        VecCreateMPI(system_matrix.get_mpi_communicator(),
                     vector.get_partitioner()->locally_owned_size(),
                     PETSC_DETERMINE,
                     &petsc_vector_dst);
        VecCreateMPI(system_matrix.get_mpi_communicator(),
                     vector.get_partitioner()->locally_owned_size(),
                     PETSC_DETERMINE,
                     &petsc_vector_src);
      }
    }
  }

  // reference to MultigridOperator
  Operator const & pde_operator;

  BoomerData boomer_data;

  // PETSc vector objects to avoid re-allocation in every vmult() operation
  mutable Vec petsc_vector_src;
  mutable Vec petsc_vector_dst;
};
#endif

/**
 * Implementation of AMG preconditioner unifying PreconditionerML and PreconditionerBoomerAMG.
 */
template<typename Operator, typename Number>
class PreconditionerAMG : public PreconditionerBase<Number>
{
private:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

public:
  PreconditionerAMG(Operator const & pde_operator,
                    bool const       initialize,
                    AMGData const &  data,
                    Device const     device = Device::CPU)
    : device(device)
  {
    AssertThrow(device == Device::CPU or data.amg_type == AMGType::ML,
                dealii::ExcMessage("AMG on the GPU is only implemented for AMGType::ML."));

    (void)pde_operator;
    (void)initialize;
    this->data = data;

    if(data.amg_type == AMGType::BoomerAMG)
    {
#ifdef DEAL_II_WITH_PETSC
      preconditioner_boomer =
        std::make_shared<PreconditionerBoomerAMG<Operator, Number>>(pde_operator,
                                                                    initialize,
                                                                    data.boomer_data);
#else
      AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with PETSc!"));
#endif
    }
    else if(data.amg_type == AMGType::ML)
    {
#ifdef DEAL_II_WITH_TRILINOS
      preconditioner_ml = std::make_shared<PreconditionerML<Operator>>(pde_operator,
                                                                       initialize,
                                                                       data.ml_data,
                                                                       device);
#else
      AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with Trilinos!"));
#endif
    }
    else
    {
      AssertThrow(false, dealii::ExcNotImplemented());
    }
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    if(data.amg_type == AMGType::BoomerAMG)
    {
#ifdef DEAL_II_WITH_PETSC
      preconditioner_boomer->vmult(dst, src);
#else
      AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with PETSc!"));
#endif
    }
    else if(data.amg_type == AMGType::ML)
    {
#ifdef DEAL_II_WITH_TRILINOS
      if(device == Device::GPU)
      {
        get_preconditioner_ml().vmult_device(dst, src);
        return;
      }

      apply_function_in_double_precision(
        dst,
        src,
        [&](dealii::LinearAlgebra::distributed::Vector<double> &       dst_double,
            dealii::LinearAlgebra::distributed::Vector<double> const & src_double) {
          preconditioner_ml->vmult(dst_double, src_double);
        });
#else
      AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with Trilinos!"));
#endif
    }
    else
    {
      AssertThrow(false, dealii::ExcNotImplemented());
    }
  }

  bool
  is_implemented_on_device() const final
  {
    return device == Device::GPU;
  }

  void
  vmult_device(Portable::VectorDevice<Number> &       dst,
               Portable::VectorDevice<Number> const & src) const final
  {
#ifdef DEAL_II_WITH_TRILINOS
    get_preconditioner_ml().vmult_device(dst, src);
#else
    (void)dst;
    (void)src;
    AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with Trilinos!"));
#endif
  }

  /**
   * Same as `apply_krylov_solver_with_amg_preconditioner()` for vectors on the GPU.
   */
  unsigned int
  solve_device(Portable::VectorDevice<Number> &       dst,
               Portable::VectorDevice<Number> const & src,
               MultigridCoarseGridSolver const &      solver_type,
               SolverData const &                     solver_data) const
  {
#ifdef DEAL_II_WITH_TRILINOS
    return get_preconditioner_ml().solve_device(dst, src, solver_type, solver_data);
#else
    (void)dst;
    (void)src;
    (void)solver_type;
    (void)solver_data;
    AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with Trilinos!"));
    return 0;
#endif
  }

  unsigned int
  apply_krylov_solver_with_amg_preconditioner(VectorType &                      dst,
                                              VectorType const &                src,
                                              MultigridCoarseGridSolver const & solver_type,
                                              SolverData const &                solver_data) const
  {
    unsigned int n_iter = 0;
    if(data.amg_type == AMGType::BoomerAMG)
    {
#ifdef DEAL_II_WITH_PETSC
      std::shared_ptr<PreconditionerBoomerAMG<Operator, Number>> preconditioner =
        std::dynamic_pointer_cast<PreconditionerBoomerAMG<Operator, Number>>(preconditioner_boomer);

      n_iter = preconditioner->apply_krylov_solver_with_amg_preconditioner(dst,
                                                                           src,
                                                                           solver_type,
                                                                           solver_data);
#else
      AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with PETSc!"));
#endif
    }
    else if(data.amg_type == AMGType::ML)
    {
#ifdef DEAL_II_WITH_TRILINOS
      std::shared_ptr<PreconditionerML<Operator>> preconditioner =
        std::dynamic_pointer_cast<PreconditionerML<Operator>>(preconditioner_ml);

      apply_function_in_double_precision(
        dst,
        src,
        [&](dealii::LinearAlgebra::distributed::Vector<double> &       dst_double,
            dealii::LinearAlgebra::distributed::Vector<double> const & src_double) {
          n_iter = preconditioner->apply_krylov_solver_with_amg_preconditioner(dst_double,
                                                                               src_double,
                                                                               solver_type,
                                                                               solver_data);
        });
#else
      AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with Trilinos!"));
#endif
    }
    else
    {
      AssertThrow(false, dealii::ExcNotImplemented());
    }
    return n_iter;
  }

  void
  update() final
  {
    if(data.amg_type == AMGType::BoomerAMG)
    {
#ifdef DEAL_II_WITH_PETSC
      preconditioner_boomer->update();
#else
      AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with PETSc!"));
#endif
    }
    else if(data.amg_type == AMGType::ML)
    {
#ifdef DEAL_II_WITH_TRILINOS
      preconditioner_ml->update();
#else
      AssertThrow(false, dealii::ExcMessage("deal.II is not compiled with Trilinos!"));
#endif
    }
    else
    {
      AssertThrow(false, dealii::ExcNotImplemented());
    }

    this->update_needed = false;
  }

private:
#ifdef DEAL_II_WITH_TRILINOS
  PreconditionerML<Operator> const &
  get_preconditioner_ml() const
  {
    AssertThrow(data.amg_type == AMGType::ML, dealii::ExcNotImplemented());
    return static_cast<PreconditionerML<Operator> const &>(*preconditioner_ml);
  }
#endif

  AMGData data;

  Device const device;

  std::shared_ptr<PreconditionerBase<Number>> preconditioner_boomer;

  std::shared_ptr<PreconditionerBase<double>> preconditioner_ml;
};

} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PRECONDITIONERS_PRECONDITIONER_AMG_H_ */
