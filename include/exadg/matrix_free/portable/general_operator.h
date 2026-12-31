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

#ifndef EXADG_MATRIX_FREE_PORTABLE_GENERAL_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_GENERAL_OPERATOR_H_

// ExaDG
#include <exadg/matrix_free/portable/general_matrix_free.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/utilities/profiler.h>

// C/C++
#include <array>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Returns whether the elements are discontinuous or H(div) elements, i.e. have integrals over inner
 * faces.
 */
template<int dim, typename OperatorHost>
bool
has_inner_face_integrals(OperatorHost const & operator_host)
{
  return operator_host.get_matrix_free()
           .get_dof_handler(operator_host.get_dof_index())
           .get_fe(0)
           .n_dofs_per_vertex() == 0;
}

/**
 * Returns whether the shape functions are vector-valued, i.e. for H(div) elements.
 */
template<int dim>
bool
has_vector_valued_shape_functions(dealii::FiniteElement<dim> const & fe)
{
  return fe.n_base_elements() == 1 and fe.base_element(0).n_components() > 1;
}

/**
 * Same as DiscontinuousOperator, i.e. a matrix-free operator with cell and face integrals that uses
 * the same kernels, but for all types of cells (simplices, wedges, pyramids, hypercubes, and meshes
 * with several types of cells), curved cells, H(div) elements, and continuous elements with all
 * types of constraints. The shape functions are applied as dense matrices, so this is only
 * efficient for elements of low degree and elements without a tensor-product structure.
 *
 * Continuous elements only have cell integrals. In this case, the Kernel has to provide the
 * function `update_cells()`, see ContinuousOperator, unless it has no coefficients.
 *
 * The rows of constrained degrees of freedom and of `identity_rows` (locally owned degrees of
 * freedom) are identity rows, see OperatorWithIdentityRows.
 *
 * `operator_host` has to exist as long as this object is used.
 */
template<typename OperatorHost,
         int dim,
         int n_components,
         typename Number,
         typename Kernel,
         bool is_vector_valued = false>
class GeneralOperator : public OperatorBase<Number>
{
public:
  typedef OperatorBase<Number>        Base;
  typedef typename Base::VectorType   VectorType;
  typedef typename Base::DiagonalType DiagonalType;

  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;

  typedef GeneralMatrixFree<dim, n_components, Number, is_vector_valued> MatrixFreeDevice;

  GeneralOperator(OperatorHost const &                                 operator_host,
                  std::vector<dealii::types::global_dof_index> const * identity_rows = nullptr)
    : operator_host(operator_host),
      has_faces(GeneralKernel<Kernel>::has_faces and has_inner_face_integrals<dim>(operator_host))
  {
    auto const & matrix_free = operator_host.get_matrix_free();
    auto const & constraints = operator_host.get_affine_constraints();

    typedef typename MatrixFreeDevice::AdditionalData AdditionalData;
    AdditionalData                                    additional_data;
    additional_data.inner_faces    = has_faces;
    additional_data.boundary_faces = has_faces;
    additional_data.cell_gradients =
      (Kernel::evaluate | Kernel::integrate) & dealii::EvaluationFlags::gradients;
    if constexpr(GeneralKernel<Kernel>::has_faces)
    {
      typedef typename AdditionalData::FaceGradients FaceGradients;

      if constexpr(Kernel::face_needs_full_gradients)
        additional_data.face_gradients = FaceGradients::full;
      else if constexpr((Kernel::face_evaluate | Kernel::face_integrate) &
                        dealii::EvaluationFlags::gradients)
        additional_data.face_gradients = FaceGradients::normal;
      else
        additional_data.face_gradients = FaceGradients::none;
    }

    matrix_free_device.initialize(matrix_free,
                                  constraints,
                                  operator_host.get_dof_index(),
                                  operator_host.get_quad_index(),
                                  additional_data);

    // rows that are not part of the integrals
    std::vector<unsigned int> rows;
    for(auto const index :
        matrix_free.get_dof_handler(operator_host.get_dof_index()).locally_owned_dofs())
      if(constraints.is_constrained(index))
        rows.push_back(get_group_partitioner().get_index(index));
    if(identity_rows != nullptr)
      for(auto const index : *identity_rows)
        if(not(constraints.is_constrained(index)))
          rows.push_back(get_group_partitioner().get_index(index));
    gather_values_on_device(matrix_free_device.get_group(),
                            identity_rows_device,
                            "identity_rows",
                            rows);
  }

  GroupPartitioner const &
  get_group_partitioner() const final
  {
    return matrix_free_device.get_group_partitioner();
  }

  dealii::types::global_dof_index
  m() const final
  {
    return operator_host.get_matrix_free().get_dof_handler(operator_host.get_dof_index()).n_dofs();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    ProfilerScope const scope("Operator (GPU)");

    matrix_free_device.apply(kernel, dst, src);

    Number const * src_ptr = src.get_values();
    Number *       dst_ptr = dst.get_values();
    for_each_identity_row(KOKKOS_LAMBDA(unsigned int const i) { dst_ptr[i] = src_ptr[i]; });
  }

  void
  update() final
  {
    matrix_free_device.update_geometry(operator_host.get_matrix_free());

    update_coefficients();
  }

  void
  update_coefficients() final
  {
    if(has_faces)
    {
      if constexpr(requires {
                     kernel.update(operator_host, matrix_free_device, matrix_free_device);
                   })
        kernel.update(operator_host, matrix_free_device, matrix_free_device);
    }
    else if constexpr(requires {
                        kernel.update_cells(operator_host,
                                            matrix_free_device,
                                            matrix_free_device.get_group());
                      })
      kernel.update_cells(operator_host, matrix_free_device, matrix_free_device.get_group());
  }

  void
  calculate_inverse_diagonal() final
  {
    // keep the object, since solvers may refer to it
    if(this->inverse_diagonal == nullptr)
      this->inverse_diagonal = std::make_shared<DiagonalType>();
    VectorType & diagonal = this->inverse_diagonal->get_vector();
    this->initialize_dof_vector(diagonal);

    matrix_free_device.calculate_diagonal(kernel, diagonal);

    Number * values = diagonal.get_values();
    for_each_identity_row(KOKKOS_LAMBDA(unsigned int const i) { values[i] = Number(1.0); });
    Kokkos::parallel_for(
      "ExaDG::Portable::GeneralOperator::invert",
      Kokkos::RangePolicy<ExecutionSpace>(0, diagonal.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { values[i] = Number(1.0) / values[i]; });
    Kokkos::fence();
  }

  LocalMatrixLayout
  get_local_matrix_layout() const final
  {
    if constexpr(is_vector_valued)
    {
      typedef LocalMatrixLayout::CellIndex CellIndex;

      auto const &       matrix_free = operator_host.get_matrix_free();
      unsigned int const dof_index   = operator_host.get_dof_index();

      auto const get_index = [&](unsigned int const cell) {
        unsigned int const n_lanes =
          std::decay_t<decltype(matrix_free)>::vectorized_value_type::size();
        return matrix_free.get_cell_iterator(cell / n_lanes, cell % n_lanes, dof_index)
          ->global_active_cell_index();
      };

      LocalMatrixLayout layout;
      for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
        for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v)
          layout.cells.emplace_back(
            matrix_free_device.get_cell_index(batch, v),
            matrix_free.get_cell_iterator(batch, v, dof_index)->global_active_cell_index());

      if(has_faces)
        for(unsigned int batch = 0;
            batch < matrix_free.n_inner_face_batches() + matrix_free.n_boundary_face_batches();
            ++batch)
        {
          bool const   is_inner = batch < matrix_free.n_inner_face_batches();
          auto const & info     = matrix_free.get_face_info(batch);
          for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(batch); ++v)
            layout.faces.emplace_back(matrix_free_device.get_face_index(batch, v),
                                      std::array<CellIndex, 2>{
                                        {get_index(info.cells_interior[v]),
                                         is_inner ? get_index(info.cells_exterior[v]) :
                                                    dealii::numbers::invalid_coarse_cell_id}});
        }

      RankGroup const & group = matrix_free_device.get_group();
      layout.n_cells          = group.get_offset_and_sum(layout.cells.size()).second;
      layout.n_faces          = group.get_offset_and_sum(layout.faces.size()).second;
      layout.dof_numbering = matrix_free.get_shape_info(dof_index, operator_host.get_quad_index())
                               .lexicographic_numbering;
      return layout;
    }
    else
      return Base::get_local_matrix_layout();
  }

  void
  add_local_matrices(PatchMatrixReceiver<Number> const & receiver) const final
  {
    if constexpr(is_vector_valued)
      matrix_free_device.compute_local_matrices(kernel, receiver);
    else
      Base::add_local_matrices(receiver);
  }

  // public since lambda functions executed on the device can not be part of private functions
  template<typename Function>
  void
  for_each_identity_row(Function const & function) const
  {
    auto const rows = identity_rows_device;
    Kokkos::parallel_for(
      "ExaDG::Portable::GeneralOperator::identity_rows",
      Kokkos::RangePolicy<ExecutionSpace>(0, rows.extent(0)),
      KOKKOS_LAMBDA(int const i) { function(rows(i)); });
    Kokkos::fence();
  }

private:
  OperatorHost const & operator_host;

  bool const has_faces;

  MatrixFreeDevice matrix_free_device;

  Kernel kernel;

  Kokkos::View<unsigned int *, MemorySpace> identity_rows_device;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_GENERAL_OPERATOR_H_ */
