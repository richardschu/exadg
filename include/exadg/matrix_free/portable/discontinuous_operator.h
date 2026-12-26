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

#ifndef EXADG_MATRIX_FREE_PORTABLE_DISCONTINUOUS_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_DISCONTINUOUS_OPERATOR_H_

// ExaDG
#include <exadg/matrix_free/portable/boundary_face_operator.h>
#include <exadg/matrix_free/portable/cell_operator.h>
#include <exadg/matrix_free/portable/face_operator.h>
#include <exadg/matrix_free/portable/operator_base.h>

// C/C++
#include <memory>
#include <type_traits>
#include <utility>

namespace ExaDG
{
namespace Portable
{
/**
 * Operator with cell and face integrals for discontinuous tensor-product elements on hypercubes on
 * the device (GPU, or CPU if deal.II is not compiled for a GPU) that is equivalent to the
 * homogeneous operator `operator_host` on the CPU. The Kernel has to fulfill the requirements of
 * CellOperator and FaceOperator, and has to provide the function
 *
 *   // copies the coefficients from the operator on the CPU
 *   template<typename MatrixFreeDevice, typename FaceOperator>
 *   void
 *   update(OperatorHost const &     operator_host,
 *          MatrixFreeDevice const & matrix_free_device,
 *          FaceOperator const &     face_operator);
 *
 * OperatorHost is a class derived from ExaDG::OperatorBase, which may use another number type.
 */
template<typename OperatorHost,
         int dim,
         int degree,
         int n_components,
         typename Number,
         typename Kernel,
         int n_q_points_1d = degree + 1>
class DiscontinuousOperator : public OperatorBase<Number>
{
public:
  typedef typename OperatorBase<Number>::VectorType   VectorType;
  typedef typename OperatorBase<Number>::DiagonalType DiagonalType;

  // number type on the CPU
  typedef typename std::remove_cvref_t<decltype(
    std::declval<OperatorHost const &>().get_matrix_free())>::value_type NumberHost;

  DiscontinuousOperator(OperatorHost const & operator_host) : operator_host(operator_host)
  {
    dealii::AffineConstraints<Number> constraints;
    constraints.close();

    cell_operator.initialize(operator_host.get_matrix_free(),
                             constraints,
                             operator_host.get_dof_index(),
                             operator_host.get_quad_index());

    face_operator = std::make_shared<FaceOperatorType>();
    face_operator->reinit(operator_host.get_matrix_free(),
                          operator_host.get_dof_index(),
                          operator_host.get_quad_index(),
                          get_group_partitioner());

    cell_operator.set_additional_operator(face_operator);

    // The coefficients are computed when the operator is used for the first time, since the
    // boundary conditions might not be available yet.
    this->set_geometry_updated();
  }

  GroupPartitioner const &
  get_group_partitioner() const final
  {
    return cell_operator.get_group_partitioner();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    cell_operator.vmult(dst, src);
  }

  dealii::types::global_dof_index
  m() const final
  {
    return cell_operator.m();
  }

  void
  update() final
  {
    cell_operator.update_geometry(operator_host.get_matrix_free());
    face_operator->update_geometry(operator_host.get_matrix_free());

    update_coefficients();
  }

  void
  update_coefficients() final
  {
    kernel.update(operator_host, cell_operator.get_matrix_free(), *face_operator);

    cell_operator.set_kernel(kernel);
    face_operator->set_kernel(kernel);
  }

  /**
   * The diagonal is computed on the CPU.
   */
  void
  calculate_inverse_diagonal() final
  {
    // The ghost entries on the device may be different from the ones of dealii::MatrixFree.
    VectorHost<NumberHost> diagonal;
    operator_host.initialize_dof_vector(diagonal);
    operator_host.calculate_inverse_diagonal(diagonal);

    // keep the object, since solvers may refer to it
    if(this->inverse_diagonal == nullptr)
      this->inverse_diagonal = std::make_shared<DiagonalType>();
    this->initialize_dof_vector(this->inverse_diagonal->get_vector());
    get_group_partitioner().copy_to_device(this->inverse_diagonal->get_vector(), diagonal);
  }

private:
  typedef FaceOperator<dim, degree, n_components, Number, Kernel, n_q_points_1d> FaceOperatorType;

  OperatorHost const & operator_host;

  Kernel kernel;

  CellOperator<dim, degree, n_components, Number, Kernel, n_q_points_1d> cell_operator;

  std::shared_ptr<FaceOperatorType> face_operator;
};

/**
 * Same as DiscontinuousOperator for continuous elements, where the operator has no integrals over
 * interior faces. Homogeneous integrals over boundary faces are applied by BoundaryFaceOperator.
 * This is used on the levels of multigrid. The Kernel has to provide the function
 *
 *   template<typename MatrixFreeDevice>
 *   void
 *   update_cells(OperatorHost const &     operator_host,
 *                MatrixFreeDevice const & matrix_free_device,
 *                RankGroup const &        group);
 */
template<typename OperatorHost,
         int dim,
         int degree,
         int n_components,
         typename Number,
         typename Kernel,
         int n_q_points_1d = degree + 1>
class ContinuousOperator
  : public CellOperator<dim, degree, n_components, Number, Kernel, n_q_points_1d>
{
public:
  typedef CellOperator<dim, degree, n_components, Number, Kernel, n_q_points_1d> Base;

  ContinuousOperator(OperatorHost const & operator_host)
    : operator_host(operator_host),
      boundary_face_operator(std::make_shared<BoundaryFaceOperator<dim, n_components, Number>>())
  {
    Base::initialize(operator_host.get_matrix_free(),
                     operator_host.get_affine_constraints(),
                     operator_host.get_dof_index(),
                     operator_host.get_quad_index());
  }

  void
  update() final
  {
    this->update_geometry(operator_host.get_matrix_free());

    update_coefficients();
  }

  void
  update_coefficients() final
  {
    kernel.update_cells(operator_host,
                        this->get_matrix_free(),
                        this->get_group_partitioner().get_group());
    this->set_kernel(kernel);

    boundary_face_operator->update(operator_host, this->get_group_partitioner());
    this->set_additional_operator(boundary_face_operator->empty() ? nullptr :
                                                                    boundary_face_operator);
  }

private:
  OperatorHost const & operator_host;

  std::shared_ptr<BoundaryFaceOperator<dim, n_components, Number>> boundary_face_operator;

  Kernel kernel;
};

/**
 * Calls `function(batch, v, face)` for the faces of the batches [begin, end) of
 * dealii::MatrixFree, where `face` is the index of the face on the device for entry `v` of the
 * batch.
 */
template<int dim, typename Number, typename FaceOperator, typename Function>
void
for_each_face(dealii::MatrixFree<dim, Number> const & matrix_free,
              FaceOperator const &                    face_operator,
              unsigned int const                      begin,
              unsigned int const                      end,
              Function const &                        function)
{
  for(unsigned int batch = begin; batch < end; ++batch)
    for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(batch); ++v)
      function(batch, v, face_operator.get_face_index(batch, v));
}

/**
 * Calls `function(batch, v, cell)` for all locally owned cells, where `cell` is the index of the
 * cell on the device, see get_quadrature_point().
 */
template<int dim, typename Number, typename MatrixFreeDevice, typename Function>
void
for_each_cell(dealii::MatrixFree<dim, Number> const & matrix_free,
              MatrixFreeDevice const &                matrix_free_device,
              Function const &                        function)
{
  for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
    for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v)
      function(batch, v, matrix_free_device.get_cell_index(batch, v));
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_DISCONTINUOUS_OPERATOR_H_ */
