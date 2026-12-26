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

#ifndef EXADG_COMPRESSIBLE_NAVIER_STOKES_DEVICE_OPERATOR_DEVICE_H_
#define EXADG_COMPRESSIBLE_NAVIER_STOKES_DEVICE_OPERATOR_DEVICE_H_

// deal.II
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/compressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/compressible_navier_stokes/user_interface/field_functions.h>
#include <exadg/compressible_navier_stokes/user_interface/parameters.h>
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/matrix_free/portable/vector.h>

namespace ExaDG
{
namespace CompNS
{
/**
 * Interface of the spatial discretization on the device (GPU) used by explicit time integrators,
 * i.e. the vectors are stored on the device.
 */
template<typename Number>
class OperatorDevice
{
public:
  typedef Portable::VectorDevice<Number> VectorType;

  virtual ~OperatorDevice() = default;

  /**
   * Numbering of the vectors, which copies them between the CPU and the device.
   */
  virtual Portable::GroupPartitioner const &
  get_group_partitioner() const = 0;

  void
  initialize_dof_vector(VectorType & vector) const
  {
    vector.reinit(get_group_partitioner().get_partitioner());
  }

  /**
   * Same as Operator::evaluate().
   */
  virtual void
  evaluate(VectorType & dst, VectorType const & src, Number const time) const = 0;
};

/**
 * Data needed to create the spatial discretization on the device. The objects have to exist as long
 * as the operator on the device is used.
 */
template<int dim, typename Number>
struct OperatorDeviceData
{
  dealii::MatrixFree<dim, Number> const * matrix_free = nullptr;

  unsigned int       dof_index             = 0;
  unsigned int       quad_index_standard   = 0;
  unsigned int       quad_index_convective = 0;
  unsigned int       quad_index_viscous    = 0;
  bool               evaluate_viscous_term = false;
  Parameters const * param                 = nullptr;

  std::shared_ptr<BoundaryDescriptor<dim> const> boundary_descriptor;
  std::shared_ptr<FieldFunctions<dim> const>     field_functions;

  // penalty parameter of the viscous term for all batches of interior and boundary faces
  dealii::AlignedVector<dealii::VectorizedArray<Number>> penalty_parameter;
};

/**
 * Creates the spatial discretization on the device for discontinuous elements on hypercubes up to
 * degree Parameters::max_degree_device. All terms are evaluated on the device. The functions
 * describing boundary conditions and right-hand side are evaluated on the CPU in every call of
 * `evaluate()`, and the results are copied to the device.
 */
template<int dim, typename Number>
std::shared_ptr<OperatorDevice<Number>>
create_operator_device(OperatorDeviceData<dim, Number> const & data);

} // namespace CompNS
} // namespace ExaDG

#endif /* EXADG_COMPRESSIBLE_NAVIER_STOKES_DEVICE_OPERATOR_DEVICE_H_ */
