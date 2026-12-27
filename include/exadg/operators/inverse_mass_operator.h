/*  ______________________________________________________________________
 *
 *  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
 *
 *  Copyright (C) 2021 by the ExaDG authors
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

#ifndef EXADG_OPERATORS_INVERSE_MASS_OPERATOR_H_
#define EXADG_OPERATORS_INVERSE_MASS_OPERATOR_H_

// C/C++
#include <functional>

// deal.II
#include <deal.II/fe/fe_data.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/operators.h>

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/matrix_free/integrators.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/operators/inverse_mass_parameters.h>
#include <exadg/operators/mass_operator.h>
#include <exadg/operators/variable_coefficients.h>
#include <exadg/solvers_and_preconditioners/preconditioners/block_jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/preconditioner_amg.h>

namespace ExaDG
{
template<typename Number>
struct InverseMassOperatorData
{
  InverseMassOperatorData()
    : dof_index(0),
      quad_index(0),
      coefficient_is_variable(false),
      consider_inverse_coefficient(false),
      variable_coefficients(nullptr)
  {
  }

  // Get optimal in the sense of (most likely) fastest implementation type of the inverse mass
  // operator depending on the approximation space.
  // For L2-conforming elements on non-hypercube cells with a non-affine
  // mapping, where the matrix-free inverse is not available, the cell-wise
  // inverse is `cellwise_type`, by default the exact
  // `InverseMassType::BlockMatrices`. The alternative
  // `InverseMassType::ElementwiseKrylovSolver` needs no matrices, but its
  // result depends on the solver tolerances.
  template<int dim>
  static InverseMassType
  get_optimal_inverse_mass_type(
    dealii::hp::FECollection<dim> const & fe,
    bool const                            use_affine_mapping,
    InverseMassType const                 cellwise_type = InverseMassType::BlockMatrices)
  {
    AssertThrow(cellwise_type == InverseMassType::BlockMatrices or
                  cellwise_type == InverseMassType::ElementwiseKrylovSolver,
                dealii::ExcMessage("The cell-wise inverse mass type has to be "
                                   "InverseMassType::BlockMatrices or "
                                   "InverseMassType::ElementwiseKrylovSolver."));

    if(fe[0].conforms(dealii::FiniteElementData<dim>::L2))
    {
      if((fe.size() == 1 and fe[0].reference_cell().is_hyper_cube()) || use_affine_mapping)
      {
        return InverseMassType::MatrixfreeOperator;
      }
      else
      {
        return cellwise_type;
      }
    }
    else
    {
      return InverseMassType::GlobalKrylovSolver;
    }
  }

  // Parameters referring to dealii::MatrixFree
  unsigned int dof_index;
  unsigned int quad_index;

  InverseMassParameters parameters;

  // Enable variable coefficients.
  bool coefficient_is_variable;

  // Consider the regular form of the coefficient (1) or its inverse (2):
  // (1) : (u_h , v_h * c)_Omega
  // (2) : (u_h , v_h / c)_Omega
  bool consider_inverse_coefficient;

  VariableCoefficients<dealii::VectorizedArray<Number>> const * variable_coefficients;
};

template<int dim, int n_components, typename Number>
class InverseMassOperator
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef InverseMassOperator<dim, n_components, Number> This;

  typedef CellIntegrator<dim, n_components, Number> Integrator;

  // use a template parameter of -1 to select the precompiled version of this operator
  typedef dealii::MatrixFreeOperators::CellwiseInverseMassMatrix<dim, -1, n_components, Number>
    InverseMassAsMatrixFreeOperator;

  typedef std::pair<unsigned int, unsigned int> Range;

public:
  InverseMassOperator();

  unsigned int
  get_n_iter_global_last() const;

  void
  initialize(dealii::MatrixFree<dim, Number> const &   matrix_free_in,
             InverseMassOperatorData<Number> const     inverse_mass_operator_data,
             dealii::AffineConstraints<Number> const * constraints = nullptr);

  /**
   * Updates the inverse mass operator. This function recomputes the preconditioners in case
   * the geometry has changed (e.g. the mesh has been deformed).
   */
  void
  update();

  // dst = M^-1 * src
  void
  apply(VectorType & dst, VectorType const & src) const;

  // Same as apply(), but executes `before` and `after` on ranges of vector entries within the loop
  // over the cells, see OperatorBase::vmult(). Only available if supports_fused_operations().
  void
  apply(VectorType &                                                        dst,
        VectorType const &                                                  src,
        std::function<void(const unsigned int, const unsigned int)> const & before,
        std::function<void(const unsigned int, const unsigned int)> const & after) const;

  bool
  supports_fused_operations() const;

  // dst = scaling_factor * (M^-1 * src)
  void
  apply_scale(VectorType & dst, double const scaling_factor, VectorType const & src) const;


private:
  void
  cell_loop_matrix_free_operator(dealii::MatrixFree<dim, Number> const &,
                                 VectorType &       dst,
                                 VectorType const & src,
                                 Range const &      cell_range) const;

  /**
   * Variant of cell_loop_matrix_free_operator() for non-hypercube elements.
   */
  void
  cell_loop_matrix_free_operator_reference_matrix(VectorType &       dst,
                                                  VectorType const & src,
                                                  Range const &      cell_range) const;

  /**
   * Computes the inverse mass matrix on the reference cell of the finite element with index
   * `fe_index`.
   */
  void
  initialize_inverse_mass_matrix(unsigned int const fe_index);

  /**
   * The matrix-free cell-wise inverse mass operator on non-hypercube elements is based on the
   * mass matrix of the reference cell and therefore requires affine cells.
   */
  void
  check_affine_mapping() const;

  dealii::MatrixFree<dim, Number> const * matrix_free;

  unsigned int dof_index, quad_index;

  // Inverse mass matrix on the reference cell for each finite element, empty for hypercubes, where
  // the tensor-product structure is used.
  std::vector<std::vector<Number>> inverse_mass_matrices;

  InverseMassParameters data;

  // Variable coefficients not managed by this class.
  bool coefficient_is_variable;
  bool consider_inverse_coefficient;

  VariableCoefficients<dealii::VectorizedArray<Number>> const * variable_coefficients;

  // Solver and preconditioner for solving a global linear system of equations for all degrees of
  // freedom.
  std::shared_ptr<PreconditionerBase<Number>>     global_preconditioner;
  std::shared_ptr<Krylov::SolverBase<VectorType>> global_solver;

  // Mass operator on the device (GPU), only used for a global solver with Device::GPU.
  std::shared_ptr<Portable::OperatorBase<Number>> mass_operator_device;

  // Iterations needed in global Krylov solver at last inverse application.
  mutable unsigned int n_iter_global_last = dealii::numbers::invalid_unsigned_int;

  // Block-Jacobi preconditioner used as cell-wise inverse for L2-conforming spaces. In this case,
  // the mass matrix is block-diagonal and a block-Jacobi preconditioner inverts the mass operator
  // exactly (up to solver tolerances). The implementation of the block-Jacobi preconditioner can be
  // matrix-based or matrix-free, depending on the parameters specified.
  std::shared_ptr<BlockJacobiPreconditioner<MassOperator<dim, n_components, Number>>>
    block_jacobi_preconditioner;

  // MassOperator as underlying operator for the cell-wise or global iterative solves.
  MassOperator<dim, n_components, Number> mass_operator;
};

} // namespace ExaDG

#endif /* EXADG_OPERATORS_INVERSE_MASS_OPERATOR_H_ */
