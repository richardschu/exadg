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

#ifndef EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_INVERSE_MASS_PRECONDITIONER_H_
#define EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_INVERSE_MASS_PRECONDITIONER_H_

// ExaDG
#include <exadg/matrix_free/portable/inverse_mass_operator.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/utilities/profiler.h>

// C/C++
#include <memory>
#include <type_traits>

namespace ExaDG
{
namespace Portable
{
/**
 * Inverse mass preconditioner on the device for discontinuous elements on hypercubes, or on all
 * types of cells if `degree = 0`. The number type on the CPU (NumberHost) may be different.
 */
template<int dim, int degree, int n_components, typename Number, typename NumberHost = Number>
class InverseMassPreconditioner : public PreconditionerBase<Number>
{
public:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

  /**
   * `matrix_free` has to exist as long as this object is used. The preconditioner is also provided
   * in single precision if `with_single_precision`.
   */
  InverseMassPreconditioner(dealii::MatrixFree<dim, NumberHost> const & matrix_free,
                            unsigned int const                          dof_index,
                            unsigned int const                          quad_index,
                            bool const                                  with_single_precision)
    : matrix_free(matrix_free), partitioner(matrix_free.get_dof_handler(dof_index))
  {
    inverse_mass_operator.initialize(matrix_free, dof_index, quad_index, partitioner);

    if constexpr(not(std::is_same_v<Number, float>))
      if(with_single_precision)
        single_precision = std::make_shared<SinglePrecision>(matrix_free,
                                                             dof_index,
                                                             quad_index,
                                                             false /* with_single_precision */);

    this->update_needed = false;
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    VectorDevice<Number> vector(partitioner.get_partitioner());
    partitioner.copy_to_device(vector, src);
    inverse_mass_operator.apply(vector, vector);
    partitioner.copy_to_host(dst, vector);
  }

  bool
  is_implemented_on_device() const final
  {
    return true;
  }

  void
  vmult_device(VectorDevice<Number> & dst, VectorDevice<Number> const & src) const final
  {
    ProfilerScope const scope("Inverse mass");

    inverse_mass_operator.apply(dst, src);
  }

  PreconditionerBase<float> const *
  get_single_precision_preconditioner() const final
  {
    return single_precision.get();
  }

  void
  update() final
  {
    inverse_mass_operator.update(matrix_free);

    if(single_precision != nullptr)
      single_precision->update();

    this->update_needed = false;
  }

private:
  typedef InverseMassPreconditioner<dim, degree, n_components, float, NumberHost> SinglePrecision;

  dealii::MatrixFree<dim, NumberHost> const & matrix_free;

  GroupPartitioner const partitioner;

  std::conditional_t<degree == 0,
                     GeneralInverseMassOperator<dim, n_components, Number>,
                     InverseMassOperator<dim, std::max(degree, 1), n_components, Number>>
    inverse_mass_operator;

  std::shared_ptr<PreconditionerBase<float>> single_precision;
};

/**
 * Creates the preconditioner for the degree of the finite element and the type of the cells.
 */
template<int dim, int n_components, typename Number, int max_degree, int degree = 1>
std::shared_ptr<PreconditionerBase<Number>>
create_inverse_mass_preconditioner(dealii::MatrixFree<dim, Number> const & matrix_free,
                                   unsigned int const                      dof_index,
                                   unsigned int const                      quad_index,
                                   bool const with_single_precision = false)
{
  dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);

  if constexpr(degree == 1)
    if(dof_handler.get_fe_collection().size() > 1 or
       not(dof_handler.get_fe(0).reference_cell().is_hyper_cube()))
      return std::make_shared<InverseMassPreconditioner<dim, 0, n_components, Number>>(
        matrix_free, dof_index, quad_index, with_single_precision);

  if(dof_handler.get_fe().degree == degree)
    return std::make_shared<InverseMassPreconditioner<dim, degree, n_components, Number>>(
      matrix_free, dof_index, quad_index, with_single_precision);

  if constexpr(degree < max_degree)
    return create_inverse_mass_preconditioner<dim, n_components, Number, max_degree, degree + 1>(
      matrix_free, dof_index, quad_index, with_single_precision);

  AssertThrow(false, dealii::ExcMessage("Polynomial degree is not implemented on the device."));
  return nullptr;
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_SOLVERS_AND_PRECONDITIONERS_PORTABLE_INVERSE_MASS_PRECONDITIONER_H_ */
