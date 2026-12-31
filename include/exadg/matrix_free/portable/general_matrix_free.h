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

#ifndef EXADG_MATRIX_FREE_PORTABLE_GENERAL_MATRIX_FREE_H_
#define EXADG_MATRIX_FREE_PORTABLE_GENERAL_MATRIX_FREE_H_

// deal.II
#include <deal.II/matrix_free/portable_general_matrix_free.h>

// ExaDG
#include <exadg/matrix_free/portable/cell_operator.h>
#include <exadg/matrix_free/portable/constrained_dof_indices.h>
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/matrix_free/portable/vector.h>

// C/C++
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Lets all ranks of a RankGroup fill the data of dealii::Portable::GeneralMatrixFree.
 */
class GeneralStorage
{
public:
  GeneralStorage(std::shared_ptr<RankGroup const> group) : group(group)
  {
  }

  MPI_Comm
  get_communicator() const
  {
    return group->get_communicator();
  }

  bool
  is_owner() const
  {
    return group->is_owner();
  }

  template<typename View, typename... Sizes>
  SharedView<View>
  create_view(View & view, std::string const & name, Sizes const... sizes) const
  {
    return create_shared_view(*group, view, name, sizes...);
  }

private:
  std::shared_ptr<RankGroup const> group;
};

/**
 * Evaluator in one quadrature point of a cell with the interface of the integrators used by the
 * kernels, see CellOperator.
 */
template<typename Evaluation>
class GeneralCellIntegrator
{
public:
  DEAL_II_HOST_DEVICE
  GeneralCellIntegrator(Evaluation & evaluation) : evaluation(evaluation)
  {
  }

  DEAL_II_HOST_DEVICE unsigned int
  get_current_cell_index() const
  {
    return evaluation.get_current_cell_index();
  }

  DEAL_II_HOST_DEVICE auto
  JxW(int const) const
  {
    return evaluation.JxW();
  }

  DEAL_II_HOST_DEVICE auto
  inverse_jacobian(int const) const
  {
    return evaluation.inverse_jacobian();
  }

  DEAL_II_HOST_DEVICE auto
  get_value(int const) const
  {
    return evaluation.get_value();
  }

  DEAL_II_HOST_DEVICE auto
  get_gradient(int const) const
  {
    return evaluation.get_gradient();
  }

  DEAL_II_HOST_DEVICE auto
  get_symmetric_gradient(int const) const
  {
    return evaluation.get_symmetric_gradient();
  }

  DEAL_II_HOST_DEVICE auto
  get_divergence(int const) const
  {
    return evaluation.get_divergence();
  }

  template<typename Value>
  DEAL_II_HOST_DEVICE void
  submit_value(Value const & value, int const) const
  {
    evaluation.submit_value(value);
  }

  template<typename Gradient>
  DEAL_II_HOST_DEVICE void
  submit_gradient(Gradient const & gradient, int const) const
  {
    evaluation.submit_gradient(gradient);
  }

  template<typename Gradient>
  DEAL_II_HOST_DEVICE void
  submit_symmetric_gradient(Gradient const & gradient, int const) const
  {
    evaluation.submit_symmetric_gradient(gradient);
  }

  template<typename Divergence>
  DEAL_II_HOST_DEVICE void
  submit_divergence(Divergence const & divergence, int const) const
  {
    evaluation.submit_divergence(divergence);
  }

private:
  Evaluation & evaluation;
};

/**
 * Evaluator in one quadrature point of one side of a face, see FaceOperator.
 */
template<typename Evaluation>
class GeneralFacePoint
{
public:
  DEAL_II_HOST_DEVICE
  GeneralFacePoint(Evaluation & evaluation) : evaluation(evaluation)
  {
  }

  DEAL_II_HOST_DEVICE unsigned int
  get_face() const
  {
    return evaluation.get_current_cell_index();
  }

  DEAL_II_HOST_DEVICE unsigned int
  get_q() const
  {
    return evaluation.get_current_q_point();
  }

  DEAL_II_HOST_DEVICE auto
  normal_vector() const
  {
    return evaluation.normal_vector();
  }

  DEAL_II_HOST_DEVICE auto
  get_value() const
  {
    return evaluation.get_value();
  }

  DEAL_II_HOST_DEVICE auto
  get_gradient() const
  {
    return evaluation.get_gradient();
  }

  DEAL_II_HOST_DEVICE auto
  get_normal_derivative() const
  {
    return evaluation.get_normal_derivative();
  }

  template<typename Value>
  DEAL_II_HOST_DEVICE void
  submit_value(Value const & value) const
  {
    evaluation.submit_value(value);
  }

  template<typename Gradient>
  DEAL_II_HOST_DEVICE void
  submit_gradient(Gradient const & gradient) const
  {
    evaluation.submit_gradient(gradient);
  }

  template<typename Derivative>
  DEAL_II_HOST_DEVICE void
  submit_normal_derivative(Derivative const & derivative) const
  {
    evaluation.submit_normal_derivative(derivative);
  }

private:
  Evaluation & evaluation;
};

/**
 * Calls a kernel written for CellOperator and FaceOperator in the loops of
 * dealii::Portable::GeneralMatrixFree.
 */
template<typename Kernel>
struct GeneralKernel
{
  typedef dealii::EvaluationFlags::EvaluationFlags Flags;

  static constexpr bool has_faces = requires
  {
    Kernel::face_evaluate;
  };

  static constexpr Flags evaluate  = Kernel::evaluate;
  static constexpr Flags integrate = Kernel::integrate;

  static constexpr Flags face_evaluate = []() {
    if constexpr(has_faces)
      return Kernel::face_evaluate;
    else
      return dealii::EvaluationFlags::nothing;
  }();
  static constexpr Flags face_integrate = []() {
    if constexpr(has_faces)
      return Kernel::face_integrate;
    else
      return dealii::EvaluationFlags::nothing;
  }();

  template<typename Evaluation>
  DEAL_II_HOST_DEVICE void
  cell(Evaluation & evaluation) const
  {
    GeneralCellIntegrator<Evaluation> integrator(evaluation);
    kernel(integrator, evaluation.get_current_q_point());
  }

  template<typename Evaluation>
  DEAL_II_HOST_DEVICE void
  inner_face(Evaluation & evaluation_m, Evaluation & evaluation_p) const
  {
    kernel.inner_face(GeneralFacePoint<Evaluation>(evaluation_m),
                      GeneralFacePoint<Evaluation>(evaluation_p));
  }

  template<typename Evaluation>
  DEAL_II_HOST_DEVICE void
  boundary_face(Evaluation & evaluation) const
  {
    kernel.boundary_face(GeneralFacePoint<Evaluation>(evaluation));
  }

  Kernel kernel;
};

/**
 * Cell and face integrals on the device for all types of cells and elements, including vectors,
 * constraints, and the exchange of ghost entries, see dealii::Portable::GeneralMatrixFree.
 */
template<int dim, int n_components, typename Number, bool is_vector_valued = false>
class GeneralMatrixFree
  : public dealii::Portable::
      GeneralMatrixFree<dim, n_components, Number, is_vector_valued, GeneralStorage>
{
public:
  typedef dealii::Portable::
    GeneralMatrixFree<dim, n_components, Number, is_vector_valued, GeneralStorage>
      Base;

  typedef typename Base::AdditionalData AdditionalData;
  typedef VectorDevice<Number>          VectorType;

  template<typename NumberHost>
  void
  initialize(dealii::MatrixFree<dim, NumberHost> const &   matrix_free,
             dealii::AffineConstraints<NumberHost> const & constraints,
             unsigned int const                            dof_index,
             unsigned int const                            quad_index,
             AdditionalData const &                        additional_data)
  {
    AssertThrow(matrix_free.get_mg_level() == dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("Not implemented for the levels of a triangulation."));

    dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);

    dealii::IndexSet relevant_dofs = dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);

    // The constraints may refer to degrees of freedom that do not belong to a ghost cell.
    std::vector<dealii::types::global_dof_index> additional_dofs;
    for(auto const index : relevant_dofs)
      if(constraints.is_constrained(index))
        for(auto const & entry : *constraints.get_constraint_entries(index))
          if(not(relevant_dofs.is_element(entry.first)))
            additional_dofs.push_back(entry.first);
    std::sort(additional_dofs.begin(), additional_dofs.end());
    relevant_dofs.add_indices(additional_dofs.begin(), additional_dofs.end());

    partitioner = std::make_shared<GroupPartitioner const>(dof_handler.get_mpi_communicator(),
                                                           dof_handler.locally_owned_dofs(),
                                                           relevant_dofs);

    ConstrainedDoFsBuilder<Number, NumberHost> builder(constraints, *partitioner);
    for(auto const index : dealii::DoFTools::extract_locally_relevant_dofs(dof_handler))
      builder.add(index);
    constrained_dofs = builder.finalize();

    Base::reinit(
      matrix_free,
      [&](dealii::types::global_dof_index const index) { return builder.get_index(index); },
      dof_index,
      quad_index,
      additional_data,
      GeneralStorage(partitioner->get_group_pointer()));
  }

  GroupPartitioner const &
  get_group_partitioner() const
  {
    return *partitioner;
  }

  RankGroup const &
  get_group() const
  {
    return partitioner->get_group();
  }

  /**
   * dst = integrals over cells and faces
   */
  template<typename Kernel>
  void
  apply(Kernel const & kernel_in, VectorType & dst, VectorType const & src) const
  {
    GeneralKernel<Kernel> const kernel{kernel_in};

    dst = Number(0.0);
    src.update_ghost_values();

    Base::cell_loop(kernel, dst.get_values(), src.get_values(), constrained_dofs);
    if constexpr(GeneralKernel<Kernel>::has_faces)
      Base::face_loop(kernel, dst.get_values(), src.get_values(), constrained_dofs);

    compress_add(dst);
    src.zero_out_ghost_values();
  }

  /**
   * Evaluates `kernel` for a vector on the CPU, i.e. the kernel must not submit anything. This is
   * used to compute coefficients in the quadrature points.
   */
  template<typename Kernel, typename NumberHost>
  void
  evaluate(Kernel const & kernel_in, VectorHost<NumberHost> const & src) const
  {
    GeneralKernel<Kernel> const kernel{kernel_in};

    static_assert(GeneralKernel<Kernel>::integrate == dealii::EvaluationFlags::nothing and
                  GeneralKernel<Kernel>::face_integrate == dealii::EvaluationFlags::nothing);

    VectorType vector(partitioner->get_partitioner());
    partitioner->copy_to_device(vector, src);
    vector.update_ghost_values();

    Base::cell_loop(kernel, nullptr, vector.get_values(), constrained_dofs);
    if constexpr(GeneralKernel<Kernel>::has_faces)
      Base::face_loop(kernel, nullptr, vector.get_values(), constrained_dofs);
  }

  /**
   * Same as above for the cells only with a different kernel (object) for each category of cells.
   */
  template<typename Kernel, typename NumberHost>
  void
  evaluate_cells(std::vector<Kernel> const & kernels, VectorHost<NumberHost> const & src) const
  {
    static_assert(GeneralKernel<Kernel>::integrate == dealii::EvaluationFlags::nothing);

    AssertThrow(kernels.size() == this->n_cell_categories(), dealii::ExcInternalError());

    if(vector_cells.get_partitioner() != partitioner->get_partitioner())
      vector_cells.reinit(partitioner->get_partitioner());
    partitioner->copy_to_device(vector_cells, src);
    vector_cells.update_ghost_values();

    for(unsigned int category = 0; category < kernels.size(); ++category)
      Base::cell_loop_category(category,
                               GeneralKernel<Kernel>{kernels[category]},
                               nullptr,
                               vector_cells.get_values(),
                               constrained_dofs);
  }

  /**
   * diagonal = diagonal of the operator, where the entries of constrained degrees of freedom are
   * zero.
   */
  template<typename Kernel>
  void
  calculate_diagonal(Kernel const & kernel_in, VectorType & diagonal) const
  {
    GeneralKernel<Kernel> const kernel{kernel_in};

    diagonal = Number(0.0);
    Base::add_diagonal_cells(kernel, diagonal.get_values(), constrained_dofs);
    if constexpr(GeneralKernel<Kernel>::has_faces)
      Base::add_diagonal_faces(kernel, diagonal.get_values(), constrained_dofs);
    compress_add(diagonal);
  }

  /**
   * Calls `receiver` for all entries of the matrices of the cells and faces.
   */
  template<typename Kernel, typename Receiver>
  void
  compute_local_matrices(Kernel const & kernel_in, Receiver const & receiver) const
  {
    GeneralKernel<Kernel> const kernel{kernel_in};

    Base::compute_cell_matrices(kernel, receiver);
    if constexpr(GeneralKernel<Kernel>::has_faces)
      Base::compute_face_matrices(kernel, receiver);
  }

private:
  std::shared_ptr<GroupPartitioner const> partitioner;

  ConstrainedDoFs<Number> constrained_dofs;

  // The vector of evaluate_cells() is kept, since the allocation of memory on the device is slow.
  mutable VectorType vector_cells;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_GENERAL_MATRIX_FREE_H_ */
