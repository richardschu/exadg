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

#ifndef EXADG_MATRIX_FREE_PORTABLE_OPERATOR_BASE_H_
#define EXADG_MATRIX_FREE_PORTABLE_OPERATOR_BASE_H_

// deal.II
#include <deal.II/base/enable_observer_pointer.h>
#include <deal.II/lac/diagonal_matrix.h>

// ExaDG
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/matrix_free/portable/local_matrices.h>
#include <exadg/matrix_free/portable/vector.h>
#include <exadg/utilities/profiler.h>

// C/C++
#include <memory>

namespace ExaDG
{
namespace Portable
{
/**
 * Interface of the symmetric operators on the device (GPU, or CPU if deal.II is not compiled for a
 * GPU) used by the solvers and preconditioners on the device.
 */
template<typename Number>
class OperatorBase : public dealii::EnableObserverPointer
{
public:
  typedef Number                             value_type;
  typedef VectorDevice<Number>               VectorType;
  typedef dealii::DiagonalMatrix<VectorType> DiagonalType;

  virtual ~OperatorBase() = default;

  /**
   * Numbering of the vectors, which copies them between the CPU and the device.
   */
  virtual GroupPartitioner const &
  get_group_partitioner() const = 0;

  void
  initialize_dof_vector(VectorType & vector) const
  {
    vector.reinit(get_group_partitioner().get_partitioner());
  }

  virtual void
  vmult(VectorType & dst, VectorType const & src) const = 0;

  void
  Tvmult(VectorType & dst, VectorType const & src) const
  {
    vmult(dst, src);
  }

  void
  vmult_interface_down(VectorType & dst, VectorType const & src) const
  {
    vmult(dst, src);
  }

  virtual dealii::types::global_dof_index
  m() const = 0;

  dealii::types::global_dof_index
  n() const
  {
    return m();
  }

  // Required by the interfaces of deal.II only.
  Number
  el(unsigned int const, unsigned int const) const
  {
    AssertThrow(false, dealii::ExcMessage("Matrix-free does not allow for entry access."));
    return Number();
  }

  /**
   * Copies the coefficients and the geometry again if the operator on the CPU has changed. The
   * inverse diagonal has to be calculated again.
   */
  virtual void
  update()
  {
    AssertThrow(false, dealii::ExcMessage("This operator can not be updated."));
  }

  /**
   * Call this function if the constraints of the operator on the CPU have changed, but not the
   * degrees of freedom. `update()` has to be called before the operator is used again.
   */
  virtual void
  reinit_constraints()
  {
    AssertThrow(false, dealii::ExcMessage("The constraints of this operator can not be changed."));
  }

  /**
   * Same as update() if the geometry has not changed.
   */
  virtual void
  update_coefficients()
  {
    update();
  }

  /**
   * Call this function whenever the operator on the CPU has changed. The operator on the device is
   * then updated by the next call of `update_if_needed()`, i.e. only if it is used again.
   */
  void
  set_update_needed(bool const geometry_has_changed = true)
  {
    update_needed          = true;
    geometry_update_needed = geometry_update_needed or geometry_has_changed;

    if(single_precision_operator != nullptr)
      single_precision_operator->set_update_needed(geometry_has_changed);
  }

  /**
   * The memory shared by the ranks for the geometry is released by default after the first update,
   * since it is only needed again if the mesh is moved. In this case, i.e. if the geometry is
   * updated once more, it is kept for the next time steps.
   */
  void
  update_if_needed(bool const release_memory = true)
  {
    if(not(update_needed or geometry_update_needed))
      return;

    ProfilerScope const scope("Update operator (GPU)");

    if(geometry_update_needed)
    {
      update();
      if(release_memory and is_first_geometry_update)
        get_group_partitioner().get_group().release_unused_memory();
      is_first_geometry_update = false;
    }
    else
      update_coefficients();
    set_updated();
  }

  /**
   * Same operator in single precision, which is used by the solvers with mixed precision (if
   * available, see KrylovSolver). It is updated together with this operator.
   */
  void
  set_single_precision_operator(std::shared_ptr<OperatorBase<float>> operator_in)
  {
    single_precision_operator = operator_in;
  }

  std::shared_ptr<OperatorBase<float>>
  get_single_precision_operator() const
  {
    return single_precision_operator;
  }

  virtual void
  calculate_inverse_diagonal() = 0;

  std::shared_ptr<DiagonalType>
  get_inverse_diagonal() const
  {
    AssertThrow(inverse_diagonal != nullptr,
                dealii::ExcMessage("The inverse diagonal has not been calculated."));
    return inverse_diagonal;
  }

  /**
   * Cells and faces of add_local_matrices().
   */
  virtual LocalMatrixLayout
  get_local_matrix_layout() const
  {
    AssertThrow(false, dealii::ExcMessage("Local matrices are not implemented."));
    return LocalMatrixLayout();
  }

  /**
   * Computes the matrices of the integrals over all cells and faces for the shape functions of the
   * cells, and adds them to the matrices of patches.
   */
  virtual void
  add_local_matrices(PatchMatrixReceiver<Number> const &) const
  {
    AssertThrow(false, dealii::ExcMessage("Local matrices are not implemented."));
  }

protected:
  void
  set_updated()
  {
    update_needed          = false;
    geometry_update_needed = false;
  }

  void
  set_geometry_updated()
  {
    geometry_update_needed = false;
  }

  std::shared_ptr<DiagonalType> inverse_diagonal;

private:
  std::shared_ptr<OperatorBase<float>> single_precision_operator;

  bool update_needed = true, geometry_update_needed = true;

  bool is_first_geometry_update = true;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_OPERATOR_BASE_H_ */
