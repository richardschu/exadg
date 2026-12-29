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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_IMMERSED_OBSTACLE_KERNEL_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_IMMERSED_OBSTACLE_KERNEL_H_

// C/C++
#include <array>
#include <memory>
#include <vector>

// deal.II
#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/mpi_remote_point_evaluation.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/user_interface/immersed_obstacle.h>
#include <exadg/matrix_free/integrators.h>
#include <exadg/operators/integrator_flags.h>
#include <exadg/operators/mapping_flags.h>

namespace ExaDG
{
namespace IncNS
{
namespace Operators
{
/*
 * Penalty term of an ImmersedObstacle. The bilinear form is
 *
 *   Mask:        r(u,v) = sum_q sigma(x_q) u(x_q) . v(x_q) JxW_q
 *   Seed points: r(u,v) = sum_p c_p u(x_p) . v(x_p)
 *
 * and the obstacle velocity leads to the right-hand side r(u_s,v).
 *
 * The seed points are expressed in terms of the values in the quadrature points of the cell. The
 * velocity is a polynomial that is determined by these values, i.e., there are functions L_q with
 *
 *   u(x_p) = sum_q L_q(x_p) u(x_q)   and   v(x_p) = sum_q L_q(x_p) v(x_q) ,
 *
 * such that the seed points of a cell are equivalent to the cell integral of the value flux
 *
 *   f(x_q) = 1/JxW_q sum_p c_p L_q(x_p) u(x_p) .
 *
 * There is no approximation if the mapping is affine or the velocity space is defined by functions
 * composed with the inverse mapping (L2-conforming spaces). The term is hence part of all functions
 * of an operator that are based on cell integrals, e.g., the diagonal, the matrices of the cells,
 * and the sparse matrix.
 *
 * L_q are products of one-dimensional Lagrange polynomials for hypercube cells. Cells with many
 * seed points, e.g., on coarse multigrid levels, use the matrix S_qr = sum_p c_p L_q(x_p) L_r(x_p)
 * instead, i.e., the costs per cell are bounded.
 */
template<int dim, typename Number>
class ImmersedObstacleKernel
{
private:
  typedef ImmersedObstacleKernel<dim, Number> This;

  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef CellIntegrator<dim, dim, Number> IntegratorCell;

  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;

  typedef std::pair<unsigned int, unsigned int> Range;

public:
  void
  reinit(dealii::MatrixFree<dim, Number> const &      matrix_free,
         unsigned int const                           dof_index,
         unsigned int const                           quad_index,
         std::shared_ptr<ImmersedObstacle<dim> const> obstacle);

  static IntegratorFlags
  get_integrator_flags()
  {
    IntegratorFlags flags;

    flags.cell_evaluate  = dealii::EvaluationFlags::values;
    flags.cell_integrate = dealii::EvaluationFlags::values;

    return flags;
  }

  static MappingFlags
  get_mapping_flags()
  {
    MappingFlags flags;

    flags.cells = dealii::update_JxW_values | dealii::update_quadrature_points;

    return flags;
  }

  /*
   * Set the time at which the state of the obstacle is evaluated. This function has to be called by
   * all processes.
   */
  void
  set_time(double const time);

  /*
   * Update after the mesh has been moved. This function has to be called by all processes.
   */
  void
  update_after_grid_motion();

  double
  get_time() const
  {
    return time;
  }

  bool
  is_covered(unsigned int const cell) const
  {
    return index_covered[cell] != dealii::numbers::invalid_unsigned_int;
  }

  unsigned int
  get_quad_index() const
  {
    return quad_index;
  }

  /*
   * This number changes whenever the penalty term changes.
   */
  unsigned int
  get_version() const
  {
    return version;
  }

  std::vector<unsigned int> const &
  get_covered_batches() const
  {
    return covered_batches;
  }

  /*
   * Average of the penalty coefficient over a cell, i.e., r(1,1)/|K|.
   */
  scalar
  get_average_coefficient(unsigned int const cell) const
  {
    return is_covered(cell) ? average_coefficient[index_covered[cell]] : scalar(Number(0.0));
  }

  /*
   * Compute the fluxes in all quadrature points of a cell from the values of the integrator. The
   * function get_volume_flux() returns the flux afterwards, also if values have been submitted to
   * the integrator in the meantime.
   */
  void
  compute_volume_flux(IntegratorCell const & integrator, unsigned int const cell) const;

  inline DEAL_II_ALWAYS_INLINE //
    vector
    get_volume_flux(unsigned int const q) const
  {
    return flux[q];
  }

  // dst += factor * r(src, .)
  void
  apply_add(VectorType & dst, VectorType const & src, double const factor = 1.0) const;

  // diagonal += factor * diagonal of the matrix of r
  void
  add_diagonal(VectorType & diagonal, double const factor = 1.0) const;

  // dst += factor * r(u_s, .)
  void
  rhs_add(VectorType & dst, double const factor = 1.0) const;

  /*
   * Force per density that the fluid exerts on the obstacle, r(u - u_s, e_d) with the unit vectors
   * e_d. This is the force due to the stresses plus the inertia of the fluid in the obstacle.
   */
  dealii::Tensor<1, dim>
  calculate_force(VectorType const & velocity) const;

  /*
   * Matrix S with r(u,v) = sum_{q,r} u(x_q) S_qr v(x_r) for one component of the velocity in a
   * cell.
   */
  dealii::FullMatrix<double>
  get_matrix(unsigned int const cell, unsigned int const lane) const;

  /*
   * Quadrature points of the locally owned cells in which the coefficient of the mask is not zero.
   * The bilinear form of the mask is the one of seed points with these positions and coefficients.
   */
  ImmersedObstaclePoints<dim>
  get_points_of_mask() const;

  /*
   * Mark locally owned cells that contain parts of the obstacle.
   */
  std::vector<bool> const &
  get_covered_cells() const
  {
    return covered_cells;
  }

private:
  void
  update();

  void
  update_mask();

  void
  update_seed_points();

  void
  compute_basis(std::vector<double> &      basis,
                dealii::Point<dim> const & unit_point,
                unsigned int const         fe_index) const;

  void
  cell_loop_apply(dealii::MatrixFree<dim, Number> const & matrix_free,
                  VectorType &                            dst,
                  VectorType const &                      src,
                  Range const &                           range) const;

  void
  cell_loop_diagonal(dealii::MatrixFree<dim, Number> const & matrix_free,
                     VectorType &                            dst,
                     VectorType const &                      src,
                     Range const &                           range) const;

  void
  cell_loop_rhs(dealii::MatrixFree<dim, Number> const & matrix_free,
                VectorType &                            dst,
                VectorType const &                      src,
                Range const &                           range) const;

  dealii::MatrixFree<dim, Number> const * matrix_free = nullptr;

  unsigned int dof_index  = 0;
  unsigned int quad_index = 0;

  std::shared_ptr<ImmersedObstacle<dim> const> obstacle;

  double time = 0.0;

  unsigned int version = 0;

  dealii::Utilities::MPI::RemotePointEvaluation<dim> remote_point_evaluation;

  // index of a cell batch in the arrays below, invalid if the batch does not contain the obstacle
  std::vector<unsigned int> index_covered;
  std::vector<unsigned int> covered_batches;
  std::vector<bool>         covered_cells;

  dealii::AlignedVector<scalar> average_coefficient;

  // The entries [covered batch * n_q_points_max + q] are the inverse of JxW, the coefficient of the
  // mask, and the flux due to the velocity of the obstacle.
  unsigned int                  n_q_points_max = 0;
  dealii::AlignedVector<scalar> inverse_JxW;
  dealii::AlignedVector<scalar> coefficient;
  dealii::AlignedVector<vector> flux_obstacle_velocity;

  /*
   * Seed points of a batch. One entry contains one point per lane, and the coefficient of the lanes
   * without point is zero.
   */
  struct BatchData
  {
    unsigned int n_q_points = 0;
    unsigned int n_entries  = 0;

    // S is stored instead of the points
    bool use_matrix = false;

    // number of values per entry of the basis: dim * n_q_points_1d for the tensor product, else
    // n_q_points
    unsigned int n_q_points_1d = 0;

    std::size_t offset_coefficients = 0;
    std::size_t offset_basis        = 0;
  };

  std::vector<BatchData>        batch_data;
  dealii::AlignedVector<scalar> coefficients;
  dealii::AlignedVector<scalar> basis;

  // Projection from the quadrature points to the coefficients of the shape functions for each type
  // of cell that is not a hypercube.
  std::vector<dealii::FullMatrix<double>>                  quadrature_to_dofs;
  std::vector<std::shared_ptr<dealii::FiniteElement<dim>>> scalar_fe;

  mutable dealii::AlignedVector<vector> values;
  mutable dealii::AlignedVector<vector> flux;

  mutable double scaling_factor = 1.0;
};

/*
 * Mask in terms of the quadrature points of another operator, e.g., on a finer mesh. The operators
 * on coarser meshes with these seed points are Galerkin projections of that operator.
 */
template<int dim, typename Number>
class ImmersedObstacleMaskPoints : public ImmersedObstacle<dim>
{
public:
  ImmersedObstacleMaskPoints(std::shared_ptr<ImmersedObstacle<dim> const>               mask,
                             std::shared_ptr<ImmersedObstacleKernel<dim, Number> const> kernel)
    : mask(mask), kernel(kernel)
  {
  }

  ImmersedObstacleType
  get_type() const final
  {
    return ImmersedObstacleType::SeedPoints;
  }

  bool
  is_time_dependent() const final
  {
    return mask->is_time_dependent();
  }

  ImmersedObstaclePoints<dim>
  get_points(double const /* time */) const final
  {
    return kernel->get_points_of_mask();
  }

private:
  std::shared_ptr<ImmersedObstacle<dim> const>               mask;
  std::shared_ptr<ImmersedObstacleKernel<dim, Number> const> kernel;
};

} // namespace Operators
} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_IMMERSED_OBSTACLE_KERNEL_H_ \
        */
