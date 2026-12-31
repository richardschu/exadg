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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_MULTIGRID_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_MULTIGRID_H_

// deal.II
#include <deal.II/base/mg_level_object.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/multigrid/mg_base.h>

// ExaDG
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_parameters.h>
#include <exadg/solvers_and_preconditioners/portable/coarse_grid_solver.h>

// C/C++
#include <functional>
#include <memory>

namespace ExaDG
{
template<typename VectorType, typename MatrixType, typename SmootherType>
class MultigridAlgorithm;

template<typename VectorType>
class MultigridTransferBase;

template<typename VectorType>
class SmootherBase;

namespace Portable
{
/**
 * Multigrid V-cycle on the device. The levels are defined by the multigrid
 * preconditioner on the CPU (MultigridPreconditionerBase), i.e. all combinations of h- and p-levels
 * are possible with global coarsening. The operators, the smoothers, and the transfer run on the
 * device. The coarse grid solver runs on the CPU unless it is implemented on the device (algebraic
 * multigrid), so that all solvers available there can be used for the (small) problem on the
 * coarsest level.
 *
 * All smoothers of MultigridSmoother are implemented. See MultigridData::check_device() for the
 * preconditioners.
 */
template<int dim, typename Number>
class Multigrid
{
public:
  typedef VectorDevice<Number>              VectorType;
  typedef OperatorBase<Number>              Operator;
  typedef SmootherBase<VectorType>          Smoother;
  typedef CoarseGridSolverInterface<Number> CoarseGridSolverHost;

  /**
   * Returns a modified version of the transfer for given operators and smoothers of all levels, or
   * a null pointer.
   */
  typedef std::function<std::shared_ptr<MultigridTransferBase<VectorType>>(
    std::shared_ptr<MultigridTransferBase<VectorType>> const &,
    dealii::MGLevelObject<std::shared_ptr<Operator>> const &,
    dealii::MGLevelObject<std::shared_ptr<Smoother>> const &)>
    CreateCorrectedTransfer;

  Multigrid(
    dealii::MGLevelObject<std::shared_ptr<Operator>> const &                          operators,
    dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>> const &     dof_handlers,
    dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<Number>>> const & constraints,
    dealii::MGLevelObject<std::shared_ptr<dealii::MatrixFree<dim, Number>>> const &
                                    matrix_free_objects,
    unsigned int const              dof_index,
    CoarseGridSolverHost const &    coarse_grid_solver,
    VectorHost<Number> const &      vector_coarse_grid,
    SmootherData const &            smoother_data,
    CreateCorrectedTransfer const & create_corrected_transfer,
    MPI_Comm const &                mpi_comm);

  /**
   * Updates the operators and the smoothers after the operators on the CPU have changed. The
   * geometry is only copied again if it has changed.
   */
  void
  update(bool const geometry_has_changed = true);

  /**
   * Call this function if the constraints have changed, see OperatorBase::reinit_constraints().
   * `update()` has to be called afterwards.
   */
  void
  reinit_constraints(
    dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>> const &     dof_handlers,
    dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<Number>>> const & constraints);

  /**
   * The Krylov solver may use another number type.
   */
  template<typename NumberKrylov>
  void
  vmult(VectorDevice<NumberKrylov> & dst, VectorDevice<NumberKrylov> const & src) const;

  template<typename NumberKrylov>
  void
  vmult(VectorHost<NumberKrylov> & dst, VectorHost<NumberKrylov> const & src) const;

private:
  dealii::MGLevelObject<std::shared_ptr<Operator>> operators;

  std::shared_ptr<MultigridTransferBase<VectorType>> transfer, corrected_transfer;

  dealii::MGLevelObject<std::shared_ptr<Smoother>> smoothers;

  std::shared_ptr<dealii::MGCoarseGridBase<VectorType>> coarse_grid_solver;

  // whether update() has been called
  bool is_initialized = false;

  std::shared_ptr<MultigridAlgorithm<VectorType, Operator, Smoother>> multigrid_algorithm;

  mutable VectorType src_device, dst_device;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_MULTIGRID_H_ */
