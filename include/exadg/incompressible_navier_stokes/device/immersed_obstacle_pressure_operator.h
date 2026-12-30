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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_IMMERSED_OBSTACLE_PRESSURE_OPERATOR_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_IMMERSED_OBSTACLE_PRESSURE_OPERATOR_H_

// deal.II
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_inverse_mass.h>
#include <exadg/incompressible_navier_stokes/user_interface/boundary_descriptor.h>
#include <exadg/matrix_free/portable/constrained_dof_indices.h>
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/matrix_free/portable/local_operator.h>

namespace ExaDG
{
namespace IncNS
{
namespace DeviceImplementation
{
/**
 * Additional term of the pressure Poisson operator in cells that are partly covered by an immersed
 * obstacle,
 *
 *   - D [(M + R/alpha)^-1 - beta M^-1] G ,
 *
 * see ImmersedObstacleInverseMass::apply_difference(). G and D are the weak forms of the pressure
 * gradient and velocity divergence terms with central fluxes and homogeneous boundary conditions.
 *
 * The matrix in square brackets is zero in all other cells, i.e. the kernel only visits the partly
 * covered cells and the traces of the pressure of their neighbors. The operator is matrix-free: the
 * memory per cell consists of the metric terms in the quadrature points and the matrix in square
 * brackets for one velocity component. The values of the shape functions are stored once for all
 * cells and faces of the same type.
 */
template<int dim, typename Number>
class ImmersedObstaclePressureOperator : public Portable::LocalOperator<Number>
{
public:
  typedef Portable::VectorDevice<Number> VectorType;

  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;
  typedef typename MemorySpace::execution_space      ExecutionSpace;

  struct Data
  {
    unsigned int dof_index_velocity = 0;
    unsigned int dof_index_pressure = 1;
    unsigned int quad_index         = 0;

    // number of quadrature points per direction
    unsigned int n_q_points_1d = 1;

    bool gradient_uses_boundary_data   = true;
    bool divergence_uses_boundary_data = true;

    std::shared_ptr<BoundaryDescriptor<dim> const> boundary_descriptor;
  };

  ImmersedObstaclePressureOperator(dealii::MatrixFree<dim, Number> const &   matrix_free,
                                   dealii::AffineConstraints<Number> const & constraints_pressure,
                                   ImmersedObstacleInverseMass<dim, Number> const & inverse_mass,
                                   Portable::GroupPartitioner const &               partitioner,
                                   Data const &                                     data);

  /**
   * Computes the data of the partly covered cells if the obstacle, the mesh, or the time step size
   * have changed. Has to be called by all ranks.
   */
  void
  update();

  void
  vmult_add(VectorType & dst, VectorType const & src) const final;

private:
  dealii::MatrixFree<dim, Number> const &          matrix_free;
  dealii::AffineConstraints<Number> const &        constraints_pressure;
  ImmersedObstacleInverseMass<dim, Number> const & inverse_mass;
  Portable::GroupPartitioner const &               partitioner;
  Data const                                       data;

  // version of the matrices at the last update
  unsigned int version = 0;

  Portable::ConstrainedDoFs<Number> constrained_dofs;

  typedef Kokkos::LayoutLeft Layout;

  // cell: number of velocity shape functions of one component, pressure shape functions, quadrature
  // points, and faces. Faces with hanging nodes count as several faces.
  Kokkos::View<unsigned int **, Layout, MemorySpace> sizes_cell;

  // cell, face: number of quadrature points, and of pressure shape functions of the neighbor (zero
  // at the boundary)
  Kokkos::View<unsigned int ***, Layout, MemorySpace> sizes_face;

  // cell, face: weights of the interior trace in the gradient and divergence terms
  Kokkos::View<Number ***, Layout, MemorySpace> weights_face;

  // cell, 0 = cell or 1 + face = neighbor, degree of freedom of the pressure
  Kokkos::View<unsigned int ***, Layout, MemorySpace> indices;

  // cell, row, column
  Kokkos::View<Number ***, Layout, MemorySpace> matrices;

  // cell, quadrature point, reference direction, direction: J^{-1} multiplied by JxW
  Kokkos::View<Number ****, Layout, MemorySpace> inverse_jacobians;

  // cell, face, quadrature point, direction: normal vector multiplied by JxW
  Kokkos::View<Number ****, Layout, MemorySpace> normals;

  // Tables of shape functions: quadrature point, shape function, 0 = value or 1 + reference
  // direction = derivative (cells only), table
  typedef Kokkos::View<Number ****, Layout, MemorySpace> Table;

  Table shapes_cell_velocity, shapes_cell_pressure, shapes_face_velocity, shapes_face_pressure;

  // cell: table of the velocity and pressure; cell, face: table of the velocity, pressure, and
  // pressure of the neighbor
  Kokkos::View<unsigned int **, Layout, MemorySpace>  tables_cell;
  Kokkos::View<unsigned int ***, Layout, MemorySpace> tables_face;
};

} // namespace DeviceImplementation
} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_DEVICE_IMMERSED_OBSTACLE_PRESSURE_OPERATOR_H_ */
