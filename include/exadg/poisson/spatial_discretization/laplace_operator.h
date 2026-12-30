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

#ifndef EXADG_POISSON_SPATIAL_DISCRETIZATION_LAPLACE_OPERATOR_H_
#define EXADG_POISSON_SPATIAL_DISCRETIZATION_LAPLACE_OPERATOR_H_

// C/C++
#include <array>
#include <functional>

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/matrix_free/portable/group_partitioner.h>
#include <exadg/operators/cell_coefficient.h>
#include <exadg/operators/finite_element.h>
#include <exadg/operators/interior_penalty_parameter.h>
#include <exadg/operators/operator_base.h>
#include <exadg/operators/operator_type.h>
#include <exadg/poisson/user_interface/boundary_descriptor.h>

namespace ExaDG
{
namespace Poisson
{
namespace Operators
{
struct LaplaceKernelData
{
  LaplaceKernelData() : IP_factor(1.0)
  {
  }

  double IP_factor;
};

template<int dim, typename Number, int n_components = 1>
class LaplaceKernel
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  typedef dealii::VectorizedArray<Number> scalar;

  typedef FaceIntegrator<dim, n_components, Number> IntegratorFace;

public:
  LaplaceKernel()
    : degree(1),
      tau(dealii::make_vectorized_array<Number>(0.0)),
      coefficient_m(dealii::make_vectorized_array<Number>(1.0)),
      coefficient_p(dealii::make_vectorized_array<Number>(1.0)),
      coefficient_penalty(dealii::make_vectorized_array<Number>(1.0))
  {
  }

  void
  reinit(dealii::MatrixFree<dim, Number> const & matrix_free,
         LaplaceKernelData const &               data_in,
         unsigned int const                      dof_index)
  {
    data = data_in;

    dealii::hp::FECollection<dim> const & fe =
      matrix_free.get_dof_handler(dof_index).get_fe_collection();

    degree = fe[0].degree;
    penalty_factor =
      IP::get_penalty_factor<dim, Number>(degree, get_element_type(fe), data.IP_factor);

    calculate_penalty_parameter(matrix_free, dof_index);
  }

  void
  calculate_penalty_parameter(dealii::MatrixFree<dim, Number> const & matrix_free,
                              unsigned int const                      dof_index)
  {
    // The penalty parameter is only needed for the face integrals of discontinuous elements, and
    // it is expensive to compute.
    if(matrix_free.get_dof_handler(dof_index).get_fe_collection()[0].n_dofs_per_vertex() > 0)
    {
      array_penalty_parameter.resize(0);
      array_penalty_parameter.resize(matrix_free.n_cell_batches() +
                                       matrix_free.n_ghost_cell_batches(),
                                     dealii::make_vectorized_array<Number>(0.0));
      return;
    }

    IP::calculate_penalty_parameter<dim, Number>(array_penalty_parameter, matrix_free, dof_index);
  }

  /*
   * Coefficients of the cells including ghost cells. The coefficient is one if the array is empty.
   */
  void
  set_coefficients(dealii::AlignedVector<scalar> const & coefficients)
  {
    array_coefficient = coefficients;
  }

  dealii::AlignedVector<scalar> const &
  get_coefficients() const
  {
    return array_coefficient;
  }

  void
  reinit_cell(CellIntegrator<dim, n_components, Number> & integrator) const
  {
    if(array_coefficient.size() > 0)
      coefficient_m = integrator.read_cell_data(array_coefficient);
  }

  template<typename T>
  inline DEAL_II_ALWAYS_INLINE //
    T
    calculate_volume_flux(T const & gradient) const
  {
    return coefficient_m * gradient;
  }

  IntegratorFlags
  get_integrator_flags(bool const is_dg) const
  {
    IntegratorFlags flags;

    flags.cell_evaluate  = dealii::EvaluationFlags::gradients;
    flags.cell_integrate = dealii::EvaluationFlags::gradients;

    if(is_dg)
    {
      flags.face_evaluate  = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
      flags.face_integrate = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
    }
    else
    {
      // evaluation of Neumann BCs for continuous elements
      flags.face_evaluate  = dealii::EvaluationFlags::nothing;
      flags.face_integrate = dealii::EvaluationFlags::values;
    }

    return flags;
  }

  static MappingFlags
  get_mapping_flags(bool const compute_interior_face_integrals,
                    bool const compute_boundary_face_integrals)
  {
    MappingFlags flags;

    flags.cells = dealii::update_gradients | dealii::update_JxW_values;

    if(compute_interior_face_integrals)
    {
      flags.inner_faces =
        dealii::update_gradients | dealii::update_JxW_values | dealii::update_normal_vectors;
    }

    if(compute_boundary_face_integrals)
    {
      flags.boundary_faces = dealii::update_gradients | dealii::update_JxW_values |
                             dealii::update_normal_vectors | dealii::update_quadrature_points;
    }

    return flags;
  }

  void
  reinit_face(IntegratorFace & integrator_m,
              IntegratorFace & integrator_p,
              unsigned int const /*dof_index*/) const
  {
    tau = std::max(integrator_m.read_cell_data(array_penalty_parameter),
                   integrator_p.read_cell_data(array_penalty_parameter)) *
          penalty_factor;

    set_coefficient_face(integrator_m, integrator_p);
  }

  void
  reinit_boundary_face(IntegratorFace & integrator_m, unsigned int const /*dof_index*/) const
  {
    tau = integrator_m.read_cell_data(array_penalty_parameter) * penalty_factor;

    if(array_coefficient.size() > 0)
      coefficient_penalty = coefficient_m = coefficient_p =
        integrator_m.read_cell_data(array_coefficient);
  }

  void
  reinit_face_cell_based(dealii::types::boundary_id const boundary_id,
                         IntegratorFace &                 integrator_m,
                         IntegratorFace &                 integrator_p,
                         unsigned int const /*dof_index*/) const
  {
    if(boundary_id == dealii::numbers::internal_face_boundary_id) // internal face
    {
      tau = std::max(integrator_m.read_cell_data(array_penalty_parameter),
                     integrator_p.read_cell_data(array_penalty_parameter)) *
            penalty_factor;

      set_coefficient_face(integrator_m, integrator_p);
    }
    else // boundary face
    {
      tau = integrator_m.read_cell_data(array_penalty_parameter) * penalty_factor;

      if(array_coefficient.size() > 0)
        coefficient_penalty = coefficient_m = coefficient_p =
          integrator_m.read_cell_data(array_coefficient);
    }
  }

  // Penalty parameter of the face set by reinit_face() or reinit_boundary_face(). The coefficient
  // is not included.
  scalar
  get_penalty_parameter() const
  {
    return tau;
  }

  // The flux has to be multiplied by the coefficient of the cell in which it is submitted.
  template<typename T>
  inline DEAL_II_ALWAYS_INLINE //
    T
    calculate_gradient_flux(T const & value_m, T const & value_p) const
  {
    return -0.5 * (value_m - value_p);
  }

  scalar
  get_coefficient_m() const
  {
    return coefficient_m;
  }

  scalar
  get_coefficient_p() const
  {
    return coefficient_p;
  }

  template<typename T>
  inline DEAL_II_ALWAYS_INLINE //
    T
    calculate_value_flux(T const & normal_gradient_m,
                         T const & normal_gradient_p,
                         T const & value_m,
                         T const & value_p) const
  {
    return 0.5 * (coefficient_m * normal_gradient_m + coefficient_p * normal_gradient_p) -
           coefficient_penalty * tau * (value_m - value_p);
  }

private:
  /*
   * Each cell contributes to the averages with its own coefficient as in the product of the
   * divergence and gradient operators with central fluxes, D M^{-1} G. The penalty term uses the
   * arithmetic mean. Smaller values, e.g., the harmonic mean, do not control the jumps between
   * cells with different coefficients, for which projection methods become unstable.
   */
  void
  set_coefficient_face(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const
  {
    if(array_coefficient.size() > 0)
    {
      coefficient_m       = integrator_m.read_cell_data(array_coefficient);
      coefficient_p       = integrator_p.read_cell_data(array_coefficient);
      coefficient_penalty = Number(0.5) * (coefficient_m + coefficient_p);
    }
  }

  LaplaceKernelData data;

  unsigned int degree;

  Number penalty_factor;

  dealii::AlignedVector<scalar> array_penalty_parameter;

  mutable scalar tau;

  dealii::AlignedVector<scalar> array_coefficient;

  mutable scalar coefficient_m;
  mutable scalar coefficient_p;
  mutable scalar coefficient_penalty;
};

} // namespace Operators

template<int rank, int dim>
struct LaplaceOperatorData : public OperatorBaseData
{
  LaplaceOperatorData() : OperatorBaseData(), quad_index_support_points(0)
  {
  }

  Operators::LaplaceKernelData kernel_data;

  // Optional coefficient of the operator, nullptr = 1. LaplaceOperator::update_coefficient() has to
  // be called after the coefficient has changed.
  std::shared_ptr<CellCoefficient<dim> const> cell_coefficient;

  // continuous FE:
  // for DirichletCached boundary conditions, another quadrature rule
  // is needed to set the constrained DoFs.
  unsigned int quad_index_support_points;

  std::shared_ptr<BoundaryDescriptor<rank, dim> const> bc;
};

template<int dim, typename Number, int n_components>
class LaplaceOperator : public OperatorBase<dim, Number, n_components>
{
private:
  static unsigned int const rank =
    (n_components == 1) ? 0 : ((n_components == dim) ? 1 : dealii::numbers::invalid_unsigned_int);

  typedef OperatorBase<dim, Number, n_components>    Base;
  typedef LaplaceOperator<dim, Number, n_components> This;

  typedef typename Base::IntegratorCell IntegratorCell;
  typedef typename Base::IntegratorFace IntegratorFace;

  typedef typename Base::Range Range;

  typedef dealii::Tensor<rank, dim, dealii::VectorizedArray<Number>> value;

  typedef typename Base::VectorType VectorType;

public:
  typedef Number value_type;

  // dst += A src for vectors on the device with the given partitioner
  typedef std::function<void(Portable::VectorDevice<Number> &,
                             Portable::VectorDevice<Number> const &,
                             Portable::GroupPartitioner const &)>
    FunctionDevice;

  void
  initialize(dealii::MatrixFree<dim, Number> const &   matrix_free,
             dealii::AffineConstraints<Number> const & affine_constraints,
             LaplaceOperatorData<rank, dim> const &    data,
             bool const                                assemble_matrix);

  LaplaceOperatorData<rank, dim> const &
  get_data() const
  {
    return operator_data;
  }

  void
  calculate_penalty_parameter(dealii::MatrixFree<dim, Number> const & matrix_free,
                              unsigned int const                      dof_index);

  void
  update_penalty_parameter();

  void
  update_coefficient();

  /*
   * Function dst += A src with a symmetric, positive semi-definite operator A that is added to this
   * operator. It is part of vmult(), but not of the diagonal and other functions used for
   * preconditioning. `function_device` is the same function for vectors on the device and is
   * optional. It must not communicate, i.e. the ghost values of `src` are updated before and `dst`
   * is compressed afterwards.
   */
  void
  set_additional_operator(std::function<void(VectorType &, VectorType const &)> const & function,
                          std::function<bool()> const &                                 is_nonzero,
                          FunctionDevice const & function_device = nullptr)
  {
    additional_operator            = function;
    additional_operator_is_nonzero = is_nonzero;
    additional_operator_device     = function_device;
  }

  // Function on the device, nullptr if it is not available.
  FunctionDevice const &
  get_additional_operator_device() const
  {
    return additional_operator_device;
  }

  // Whether set_additional_operator() has been called.
  bool
  may_have_additional_operator() const
  {
    return additional_operator != nullptr;
  }

  // Whether the additional operator is currently different from zero.
  bool
  has_additional_operator() const
  {
    return may_have_additional_operator() and additional_operator_is_nonzero();
  }

  void
  apply_additional_operator_add(VectorType & dst, VectorType const & src) const
  {
    additional_operator(dst, src);
  }

  void
  vmult(VectorType & dst, VectorType const & src) const;

  void
  vmult(VectorType &                                                        dst,
        VectorType const &                                                  src,
        std::function<void(const unsigned int, const unsigned int)> const & before,
        std::function<void(const unsigned int, const unsigned int)> const & after) const;

  // only relevant for discontinuous Galerkin discretization (DG):
  // Returns the penalty parameter of all batches of interior and boundary faces.
  dealii::AlignedVector<dealii::VectorizedArray<Number>>
  get_penalty_parameter_of_faces() const;

  // Returns the coefficients of the interior and exterior cells for all batches of interior and
  // boundary faces, empty if the operator has no coefficient.
  std::array<dealii::AlignedVector<dealii::VectorizedArray<Number>>, 2>
  get_coefficients_of_faces() const;

  // Returns the coefficients of all cell batches, empty if the operator has no coefficient.
  dealii::AlignedVector<dealii::VectorizedArray<Number>> const &
  get_coefficients_of_cells() const
  {
    return kernel.get_coefficients();
  }

  // continuous FE: This function sets the inhomogeneous Dirichlet boundary values for Dirichlet
  // degrees of freedom and optionally enforces hanging node and periodicity constraints.
  void
  set_inhomogeneous_constrained_values(VectorType & solution) const final;

  // only relevant for discontinuous Galerkin discretization (DG):
  // Some more functionality on top of what is provided by the base class.
  // This function evaluates the inhomogeneous boundary face integrals in DG where the
  // Dirichlet boundary condition is extracted from a dof vector instead of a dealii::Function<dim>.
  void
  rhs_add_dirichlet_bc_from_dof_vector(VectorType & dst, VectorType const & src) const;

  // Function filling the Dirichlet boundary values at the quadrature points of
  // a boundary face, given the face index.
  typedef std::function<
    void(unsigned int const,
         dealii::AlignedVector<dealii::Tensor<rank, dim, dealii::VectorizedArray<Number>>> &)>
    FaceValuesFunction;

  // only relevant for discontinuous Galerkin discretization (DG):
  // This function evaluates the inhomogeneous boundary face integrals in DG for
  // Dirichlet boundary values given at the quadrature points of the boundary
  // faces. The values are only used on Dirichlet boundaries.
  void
  rhs_add_dirichlet_bc_from_face_values(VectorType &               dst,
                                        FaceValuesFunction const & face_values) const;

private:
  void
  reinit_cell_derived(IntegratorCell & integrator, unsigned int const cell) const final;

  void
  reinit_face_derived(IntegratorFace &   integrator_m,
                      IntegratorFace &   integrator_p,
                      unsigned int const face) const final;

  void
  reinit_boundary_face_derived(IntegratorFace & integrator_m, unsigned int const face) const final;

  void
  reinit_face_cell_based_derived(IntegratorFace &                 integrator_m,
                                 IntegratorFace &                 integrator_p,
                                 unsigned int const               cell,
                                 unsigned int const               face,
                                 dealii::types::boundary_id const boundary_id) const final;

  void
  do_cell_integral(IntegratorCell & integrator) const final;

  void
  do_face_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const final;

  void
  do_face_int_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const final;

  void
  do_face_ext_integral(IntegratorFace & integrator_m, IntegratorFace & integrator_p) const final;

  void
  do_boundary_integral(IntegratorFace &                   integrator_m,
                       OperatorType const &               operator_type,
                       dealii::types::boundary_id const & boundary_id) const final;

  void
  cell_loop_empty(dealii::MatrixFree<dim, Number> const & matrix_free,
                  VectorType &                            dst,
                  VectorType const &                      src,
                  Range const &                           range) const;

  void
  face_loop_empty(dealii::MatrixFree<dim, Number> const & matrix_free,
                  VectorType &                            dst,
                  VectorType const &                      src,
                  Range const &                           range) const;

  // only relevant for discontinuous Galerkin discretization (DG)
  void
  boundary_face_loop_inhom_operator_dirichlet_bc_from_dof_vector(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           range) const;

  // only relevant for discontinuous Galerkin discretization (DG): inhomogeneous
  // boundary integral with the Dirichlet values given at the quadrature points
  // of the face
  void
  do_boundary_integral_dirichlet_bc_from_values(
    IntegratorFace &                     integrator_m,
    dealii::types::boundary_id const &   boundary_id,
    dealii::AlignedVector<value> const & boundary_values) const;

  // continuous FE: calculates Neumann boundary integral
  void
  do_boundary_integral_continuous(IntegratorFace &                   integrator_m,
                                  OperatorType const &               operator_type,
                                  unsigned int const                 face,
                                  dealii::types::boundary_id const & boundary_id) const final;

  LaplaceOperatorData<rank, dim> operator_data;

  Operators::LaplaceKernel<dim, Number, n_components> kernel;

  std::function<void(VectorType &, VectorType const &)> additional_operator;
  std::function<bool()>                                 additional_operator_is_nonzero;
  FunctionDevice                                        additional_operator_device;
};

} // namespace Poisson
} // namespace ExaDG

#endif /* EXADG_POISSON_SPATIAL_DISCRETIZATION_LAPLACE_OPERATOR_H_ */
