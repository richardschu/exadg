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


#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_IMMERSED_OBSTACLE_INVERSE_MASS_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_IMMERSED_OBSTACLE_INVERSE_MASS_H_

// C/C++
#include <memory>
#include <vector>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_kernel.h>
#include <exadg/operators/inverse_mass_operator.h>
#include <exadg/operators/mass_operator.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_base.h>
#include <exadg/solvers_and_preconditioners/solvers/iterative_solvers_dealii_wrapper.h>

namespace ExaDG
{
namespace IncNS
{
/*
 * Inverse of the matrix M + 1/alpha R with the mass matrix M of the velocity, the penalty term R of
 * an ImmersedObstacle, and the scaling factor alpha of the time derivative term.
 *
 * The matrix is block-diagonal for L2-conforming spaces. The inverse is computed for the cells that
 * contain the obstacle, and is the inverse mass operator in all other cells. A global linear system
 * of equations is solved for other spaces.
 */
template<int dim, typename Number>
class ImmersedObstacleInverseMass : public PreconditionerBase<Number>
{
public:
  typedef typename PreconditionerBase<Number>::VectorType VectorType;

  typedef Operators::ImmersedObstacleKernel<dim, Number> Kernel;

  struct Data
  {
    unsigned int dof_index  = 0;
    unsigned int quad_index = 0;

    bool space_is_l2_conforming = true;

    // solver of the global system of equations
    SolverData solver_data;

    // rows of the global system of equations that are replaced by the identity
    std::vector<dealii::types::global_dof_index> const * identity_rows = nullptr;
  };

  ImmersedObstacleInverseMass(dealii::MatrixFree<dim, Number> const &       matrix_free,
                              MassOperator<dim, dim, Number> const &        mass_operator,
                              InverseMassOperator<dim, dim, Number> const & inverse_mass_operator,
                              std::shared_ptr<Kernel const>                 kernel,
                              Data const &                                  data);

  void
  set_scaling_factor_mass(double const scaling_factor_mass);

  double
  get_scaling_factor_mass() const
  {
    return scaling_factor_mass;
  }

  /*
   * Coefficients beta of the pressure Poisson operator for all cell batches, see
   * ImmersedObstacleCoefficient. They are needed for apply_difference() and have to be set before
   * update() is called.
   */
  void
  set_coefficients(dealii::AlignedVector<dealii::VectorizedArray<Number>> const & coefficients);

  /*
   * Update after a change of the obstacle, the mesh, or the scaling factor of the time derivative
   * term. Nothing is computed if there is no change.
   */
  void
  update() final;

  using PreconditionerBase<Number>::vmult;

  // dst = (M + 1/alpha R)^{-1} src
  void
  vmult(VectorType & dst, VectorType const & src) const final;

  // The same with the number of iterations of the global solver as return value.
  unsigned int
  apply(VectorType & dst, VectorType const & src) const;

  /*
   * Returns whether apply_difference() is not zero. The matrices differ in cells that are partly
   * covered by the obstacle.
   */
  bool
  has_difference() const
  {
    return difference_is_nonzero;
  }

  // dst = ((M + 1/alpha R)^{-1} - beta M^{-1}) src for L2-conforming spaces
  void
  apply_difference(VectorType & dst, VectorType const & src) const;

  /*
   * Matrices of apply_difference() for one component of the velocity and the cell batches that
   * contain partly covered cells, stored row by row.
   */
  std::vector<std::pair<unsigned int, dealii::VectorizedArray<Number> const *>>
  get_matrices_difference() const;

  // Changes whenever the matrices are computed.
  unsigned int
  get_version() const
  {
    return version;
  }

private:
  typedef dealii::VectorizedArray<Number> scalar;

  typedef CellIntegrator<dim, dim, Number> IntegratorCell;

  // operator and preconditioner of the global system of equations
  struct GlobalOperator
  {
    void
    vmult(VectorType & dst, VectorType const & src) const;

    ImmersedObstacleInverseMass<dim, Number> const * inverse_mass = nullptr;
  };

  struct GlobalPreconditioner : public PreconditionerBase<Number>
  {
    using PreconditionerBase<Number>::vmult;

    void
    vmult(VectorType & dst, VectorType const & src) const final;

    void
    update() final
    {
    }

    VectorType inverse_diagonal;
  };

  void
  compute_cell_matrices();

  /*
   * Multiply by the matrices of the covered cells that begin at `offsets_matrices`. The invalid
   * offset stands for the zero matrix.
   */
  void
  apply_cell_matrices(VectorType &                          dst,
                      VectorType const &                    src,
                      std::vector<std::size_t> const &      offsets_matrices,
                      dealii::AlignedVector<scalar> const & matrices) const;

  void
  compute_inverse_diagonal();

  dealii::MatrixFree<dim, Number> const &       matrix_free;
  MassOperator<dim, dim, Number> const &        mass_operator;
  InverseMassOperator<dim, dim, Number> const & inverse_mass_operator;

  std::shared_ptr<Kernel const> kernel;

  Data const data;

  double scaling_factor_mass = 0.0;

  // state of the last update
  double       scaling_factor_mass_last = 0.0;
  unsigned int kernel_version           = 0;

  unsigned int version = 0;

  // Inverse matrices of the batches with obstacle for one component of the velocity.
  std::vector<std::size_t>      offsets;
  dealii::AlignedVector<scalar> matrices;

  dealii::AlignedVector<scalar> coefficients;

  // the same for the difference of the inverse matrices, only for partly covered cells
  bool                          difference_is_nonzero = false;
  std::vector<std::size_t>      offsets_difference;
  dealii::AlignedVector<scalar> matrices_difference;

  mutable dealii::AlignedVector<scalar> dof_values;

  GlobalOperator                                  global_operator;
  GlobalPreconditioner                            global_preconditioner;
  std::shared_ptr<Krylov::SolverBase<VectorType>> global_solver;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_IMMERSED_OBSTACLE_INVERSE_MASS_H_ \
        */
