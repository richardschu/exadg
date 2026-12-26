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

#ifndef EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_H_

// ExaDG
#include <exadg/matrix_free/portable/matrix_free.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/matrix_free/portable/quadrature_point_maps.h>
#include <exadg/operators/operator_base.h>

// C/C++
#include <memory>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Maximum polynomial degree of create_quadrature_point_operator() on hypercubes.
 */
unsigned int constexpr max_degree_quadrature_point_operator = 4;

/**
 * Cells with the same finite element, for which an operator on general types of cells stores maps
 * (see QuadraturePointOperatorGeneral). The cells of all ranks that share the device are numbered
 * in the order of the ranks, and the cells of a rank in the order of `batches`.
 */
template<typename Number>
struct QuadraturePointMapCells
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  // cell batches of this rank
  std::vector<unsigned int> batches;

  // number of cells of all ranks, first cell of this rank
  unsigned int n_cells    = 0;
  unsigned int first_cell = 0;

  unsigned int n_q_points = 0;

  // whether the gradients of the shape functions are the same in all quadrature points
  bool shape_gradients_are_constant = false;

  // whether the operator needs `value_factors`
  bool with_values = false;

  // Whether the maps and factors are the same in all quadrature points except for the quadrature
  // weight. Only the ones of the first quadrature point are stored in this case.
  bool is_constant = false;

  // cell, entry (see QuadraturePointMap and FactorizedQuadraturePointMap), quadrature point
  Kokkos::View<Number ***, Kokkos::LayoutLeft, MemorySpace> gradient_maps;
  // cell, quadrature point
  Kokkos::View<Number **, Kokkos::LayoutLeft, MemorySpace> value_factors;
};

/**
 * Computes the maps and factors stored by the operator returned by
 * create_quadrature_point_operator() on the device. This is optional and faster than copying the
 * maps, since they have many more entries than the data they depend on.
 */
template<int dim, typename Number>
class QuadraturePointMapEvaluator
{
public:
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  // quadrature point, entry (see QuadraturePointMap and FactorizedQuadraturePointMap), cell
  typedef Kokkos::View<Number ***, Kokkos::LayoutLeft, MemorySpace> GradientMaps;
  // quadrature point, cell
  typedef Kokkos::View<Number **, Kokkos::LayoutLeft, MemorySpace> ValueFactors;

  virtual ~QuadraturePointMapEvaluator() = default;

  /**
   * Returns the form in which the evaluator computes the maps, which must not change.
   */
  virtual QuadraturePointMapForm
  get_form() const
  {
    return {};
  }

  /**
   * Fills the views, which are allocated on the owner of the device only. `value_factors` is empty
   * if the operator does not depend on the values of the solution. The cells are numbered as in
   * `matrix_free`.
   */
  virtual void
  evaluate(GradientMaps const &            gradient_maps,
           ValueFactors const &            value_factors,
           MatrixFree<dim, Number> const & matrix_free) = 0;

  /**
   * Same for general types of cells with one entry of `cells` for each finite element, in the order
   * of the index of the finite element. Allocates the views and sets `is_constant`.
   */
  virtual void
  evaluate(std::vector<QuadraturePointMapCells<Number> *> const & cells) = 0;
};

/**
 * Creates an operator on the device that is equivalent to the homogeneous operator `operator_host`
 * on the CPU for continuous elements. Sum factorization is used on hypercubes with `degree + 1`
 * quadrature points per direction (QuadraturePointOperator), and dense shape matrices on meshes
 * with other types of cells (QuadraturePointOperatorGeneral).
 *
 * No kernel has to be written for the device: The linear map between the gradients (and values) of
 * the solution and of the test functions is computed by `operator_host` in every quadrature point,
 * including the geometry and all coefficients, and is stored on the device. This works for every
 * operator of the form
 *
 *   (grad(v), D : grad(u)) + (v, c u),
 *
 * with symmetric D, e.g. for all linearized material models of elasticity, at the cost of the
 * memory for D. The same is done for homogeneous boundary face integrals (e.g. Robin boundary
 * conditions), see BoundaryFaceOperator.
 *
 * `operator_host` has to exist as long as the operator on the device is used. Call `update()` (and
 * `calculate_inverse_diagonal()`) of the returned object before it is used for the first time and
 * whenever `operator_host` has changed.
 *
 * The maps are computed by `evaluator` instead of `operator_host` if it is given, which may use a
 * form with less entries that is faster to apply, see FactorizedQuadraturePointMap.
 */
template<int dim, int n_components, typename Number>
std::shared_ptr<OperatorBase<Number>>
create_quadrature_point_operator(
  ExaDG::OperatorBase<dim, Number, n_components> const &    operator_host,
  std::shared_ptr<QuadraturePointMapEvaluator<dim, Number>> evaluator = nullptr);

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_H_ */
