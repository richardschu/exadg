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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_VISCOUS_OPERATOR_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_VISCOUS_OPERATOR_H_

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/weak_boundary_conditions.h>
#include <exadg/incompressible_navier_stokes/user_interface/parameters.h>
#include <exadg/matrix_free/integrators.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/operators/interior_penalty_parameter.h>
#include <exadg/operators/operator_base.h>
#include <exadg/operators/variable_coefficients.h>

namespace ExaDG
{
namespace IncNS
{
namespace Operators
{
struct ViscousKernelData
{
  ViscousKernelData()
    : IP_factor(1.0),
      viscosity(1.0),
      formulation_viscous_term(FormulationViscousTerm::DivergenceFormulation),
      penalty_term_div_formulation(PenaltyTermDivergenceFormulation::Symmetrized),
      IP_formulation(InteriorPenaltyFormulation::SIPG),
      viscosity_is_variable(false),
      variable_normal_vector(false)
  {
  }

  double                           IP_factor;
  double                           viscosity;
  FormulationViscousTerm           formulation_viscous_term;
  PenaltyTermDivergenceFormulation penalty_term_div_formulation;
  InteriorPenaltyFormulation       IP_formulation;
  bool                             viscosity_is_variable;
  bool                             variable_normal_vector;
};

template<int dim, typename Number>
class ViscousKernel
{
private:
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> tensor;

  typedef CellIntegrator<dim, dim, Number> IntegratorCell;
  typedef FaceIntegrator<dim, dim, Number> IntegratorFace;

public:
  ViscousKernel() : quad_index(0), degree(1), tau(dealii::make_vectorized_array<Number>(0.0))
  {
  }

  void
  reinit(dealii::MatrixFree<dim, Number> const & matrix_free,
         ViscousKernelData const &               data,
         unsigned int const                      dof_index,
         unsigned int const                      quad_index,
         bool const                              use_velocity_own_storage)
  {
    this->data                     = data;
    this->quad_index               = quad_index;
    this->use_velocity_own_storage = use_velocity_own_storage;

    dealii::FiniteElement<dim> const & fe = matrix_free.get_dof_handler(dof_index).get_fe();
    this->degree                          = fe.degree;

    calculate_penalty_parameter(matrix_free, dof_index);

    AssertThrow(data.viscosity >= 0.0, dealii::ExcMessage("Viscosity is not set!"));

    if(data.viscosity_is_variable)
    {
      // allocate vectors for variable coefficients and initialize with constant viscosity
      viscosity_coefficients.initialize(matrix_free, quad_index, true, false);
      viscosity_coefficients.set_coefficients(data.viscosity);
    }

    // initialize vector holding the velocity
    if(this->use_velocity_own_storage)
    {
      matrix_free.initialize_dof_vector(velocity, dof_index);
    }
  }

  void
  calculate_penalty_parameter(dealii::MatrixFree<dim, Number> const & matrix_free,
                              unsigned int const                      dof_index)
  {
    IP::calculate_penalty_parameter<dim, Number>(array_penalty_parameter, matrix_free, dof_index);
  }

  ViscousKernelData const &
  get_data() const
  {
    return this->data;
  }

  bool
  get_use_velocity_own_storage() const
  {
    return this->use_velocity_own_storage;
  }

  VectorType const &
  get_velocity() const
  {
    AssertThrow(this->use_velocity_own_storage,
                dealii::ExcMessage("Velocity vector not stored in the viscous kernel."));

    return velocity;
  }

  void
  set_velocity_copy(VectorType const & src)
  {
    AssertThrow(this->use_velocity_own_storage,
                dealii::ExcMessage("Velocity vector not stored in the viscous kernel."));

    this->velocity = src;
  }

  VariableCoefficients<dealii::VectorizedArray<Number>> const *
  get_viscosity_coefficients() const
  {
    return &viscosity_coefficients;
  }

  unsigned int
  get_quad_index() const
  {
    return this->quad_index;
  }

  unsigned int
  get_degree() const
  {
    return this->degree;
  }

  void
  set_constant_coefficient(Number const & constant_coefficient)
  {
    viscosity_coefficients.set_coefficients(constant_coefficient);
  }

  void
  set_coefficient_cell(unsigned int const cell, unsigned int const q, scalar const & value)
  {
    viscosity_coefficients.set_coefficient_cell(cell, q, value);
  }

  scalar
  get_coefficient_face(unsigned int const face, unsigned int const q)
  {
    return viscosity_coefficients.get_coefficient_face(face, q);
  }

  void
  set_coefficient_face(unsigned int const face, unsigned int const q, scalar const & value)
  {
    viscosity_coefficients.set_coefficient_face(face, q, value);
  }

  scalar
  get_coefficient_face_neighbor(unsigned int const face, unsigned int const q)
  {
    return viscosity_coefficients.get_coefficient_face_neighbor(face, q);
  }

  void
  set_coefficient_face_neighbor(unsigned int const face, unsigned int const q, scalar const & value)
  {
    viscosity_coefficients.set_coefficient_face_neighbor(face, q, value);
  }

  IntegratorFlags
  get_integrator_flags() const
  {
    IntegratorFlags flags;

    flags.cell_evaluate  = dealii::EvaluationFlags::gradients;
    flags.cell_integrate = dealii::EvaluationFlags::gradients;

    flags.face_evaluate  = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;
    flags.face_integrate = dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients;

    return flags;
  }

  static MappingFlags
  get_mapping_flags(bool const compute_interior_face_integrals,
                    bool const compute_boundary_face_integrals)
  {
    MappingFlags flags;

    flags.cells = dealii::update_JxW_values | dealii::update_gradients;
    if(compute_interior_face_integrals)
      flags.inner_faces =
        dealii::update_JxW_values | dealii::update_gradients | dealii::update_normal_vectors;
    if(compute_boundary_face_integrals)
      flags.boundary_faces = dealii::update_JxW_values | dealii::update_gradients |
                             dealii::update_normal_vectors | dealii::update_quadrature_points;

    return flags;
  }

  void
  reinit_face(IntegratorFace &   integrator_m,
              IntegratorFace &   integrator_p,
              unsigned int const dof_index) const
  {
    tau = std::max(integrator_m.read_cell_data(array_penalty_parameter),
                   integrator_p.read_cell_data(array_penalty_parameter)) *
          IP::get_penalty_factor<dim, Number>(
            degree,
            get_element_type(
              integrator_m.get_matrix_free().get_dof_handler(dof_index).get_triangulation()),
            data.IP_factor);
  }

  void
  reinit_boundary_face(IntegratorFace & integrator_m, unsigned int const dof_index) const
  {
    tau = integrator_m.read_cell_data(array_penalty_parameter) *
          IP::get_penalty_factor<dim, Number>(
            degree,
            get_element_type(
              integrator_m.get_matrix_free().get_dof_handler(dof_index).get_triangulation()),
            data.IP_factor);
  }

  void
  reinit_face_cell_based(dealii::types::boundary_id const boundary_id,
                         IntegratorFace &                 integrator_m,
                         IntegratorFace &                 integrator_p,
                         unsigned int const               dof_index) const
  {
    if(boundary_id == dealii::numbers::internal_face_boundary_id) // internal face
    {
      tau = std::max(integrator_m.read_cell_data(array_penalty_parameter),
                     integrator_p.read_cell_data(array_penalty_parameter)) *
            IP::get_penalty_factor<dim, Number>(
              degree,
              get_element_type(
                integrator_m.get_matrix_free().get_dof_handler(dof_index).get_triangulation()),
              data.IP_factor);
    }
    else // boundary face
    {
      tau = integrator_m.read_cell_data(array_penalty_parameter) *
            IP::get_penalty_factor<dim, Number>(
              degree,
              get_element_type(
                integrator_m.get_matrix_free().get_dof_handler(dof_index).get_triangulation()),
              data.IP_factor);
    }
  }

  // Returns the penalty parameter of the current face, see reinit_face(), reinit_boundary_face().
  scalar
  get_penalty_parameter() const
  {
    return tau;
  }

  /*
   * This functions return the viscosity for a given cell in a given quadrature point
   */
  inline DEAL_II_ALWAYS_INLINE //
    scalar
    get_viscosity_cell(unsigned int const cell, unsigned int const q) const
  {
    scalar viscosity = dealii::make_vectorized_array<Number>(data.viscosity);

    if(data.viscosity_is_variable)
    {
      viscosity = viscosity_coefficients.get_coefficient_cell(cell, q);
    }

    return viscosity;
  }

  /*
   *  This function calculates the average viscosity for interior faces.
   */
  inline DEAL_II_ALWAYS_INLINE //
    scalar
    calculate_average_viscosity(unsigned int const face, unsigned int const q) const
  {
    scalar average_viscosity = dealii::make_vectorized_array<Number>(0.0);

    scalar coefficient_face = viscosity_coefficients.get_coefficient_face(face, q);
    scalar coefficient_face_neighbor =
      viscosity_coefficients.get_coefficient_face_neighbor(face, q);

    // harmonic mean (harmonic weighting according to Schott and Rasthofer et al. (2015))
    average_viscosity = 2.0 * coefficient_face * coefficient_face_neighbor /
                        (coefficient_face + coefficient_face_neighbor);

    // arithmetic mean
    // average_viscosity = 0.5 * (coefficient_face + coefficient_face_neighbor);

    // maximum value
    // average_viscosity = std::max(coefficient_face, coefficient_face_neighbor);

    return average_viscosity;
  }

  /*
   *  This function returns the viscosity for interior faces.
   */
  inline DEAL_II_ALWAYS_INLINE //
    scalar
    get_viscosity_interior_face(unsigned int const face, unsigned int const q) const
  {
    scalar viscosity = dealii::make_vectorized_array<Number>(data.viscosity);

    if(data.viscosity_is_variable)
    {
      viscosity = calculate_average_viscosity(face, q);
    }

    return viscosity;
  }

  /*
   *  This function returns the viscosity for boundary faces.
   */
  inline DEAL_II_ALWAYS_INLINE //
    scalar
    get_viscosity_boundary_face(unsigned int const face, unsigned int const q) const
  {
    scalar viscosity = dealii::make_vectorized_array<Number>(data.viscosity);

    if(data.viscosity_is_variable)
    {
      viscosity = viscosity_coefficients.get_coefficient_face(face, q);
    }

    return viscosity;
  }

  /*
   * Volume flux, i.e., the term occurring in the volume integral
   */
  inline DEAL_II_ALWAYS_INLINE //
    tensor
    get_volume_flux(tensor const & gradient, scalar const & viscosity) const
  {
    if(data.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation)
    {
      return viscosity * (gradient + transpose(gradient));
    }
    else if(data.formulation_viscous_term == FormulationViscousTerm::LaplaceFormulation)
    {
      return viscosity * gradient;
    }
    else
    {
      AssertThrow(data.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation or
                    data.formulation_viscous_term == FormulationViscousTerm::LaplaceFormulation,
                  dealii::ExcMessage("Specified formulation of viscous term is not implemented."));

      return tensor();
    }
  }

  /**
   * Calculates the `gradient flux`, i.e. the numerical flux that is tested with the shape function
   * gradients.
   */
  inline DEAL_II_ALWAYS_INLINE //
    tensor
    calculate_gradient_flux(vector const & value_m,
                            vector const & value_p,
                            vector const & normal,
                            scalar const & viscosity) const
  {
    tensor flux;

    vector jump_value  = value_m - value_p;
    tensor jump_tensor = outer_product(jump_value, normal);

    if(data.formulation_viscous_term == FormulationViscousTerm::LaplaceFormulation)
    {
      if(data.IP_formulation == InteriorPenaltyFormulation::NIPG)
      {
        flux = 0.5 * viscosity * jump_tensor;
      }
      else if(data.IP_formulation == InteriorPenaltyFormulation::SIPG)
      {
        flux = -0.5 * viscosity * jump_tensor;
      }
      else
      {
        AssertThrow(
          false, dealii::ExcMessage("Specified interior penalty formulation is not implemented."));
      }
    }
    else if(data.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation)
    {
      if(data.IP_formulation == InteriorPenaltyFormulation::NIPG)
      {
        flux = 0.5 * viscosity * (jump_tensor + transpose(jump_tensor));
      }
      else if(data.IP_formulation == InteriorPenaltyFormulation::SIPG)
      {
        flux = -0.5 * viscosity * (jump_tensor + transpose(jump_tensor));
      }
      else
      {
        AssertThrow(
          false, dealii::ExcMessage("Specified interior penalty formulation is not implemented."));
      }
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage("Specified formulation of viscous term is not implemented."));
    }

    return flux;
  }

  /*
   *  This function calculates the gradient in normal direction on element e
   *  depending on the formulation of the viscous term.
   */
  template<typename Integrator>
  inline DEAL_II_ALWAYS_INLINE //
    vector
    calculate_normal_gradient(unsigned int const q, Integrator & integrator) const
  {
    tensor gradient;

    if(data.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation)
    {
      /*
       * F = 2 * nu * symmetric_gradient
       *   = 2.0 * nu * 1/2 (grad(u) + grad(u)^T)
       */
      gradient = dealii::make_vectorized_array<Number>(2.0) * integrator.get_symmetric_gradient(q);
    }
    else if(data.formulation_viscous_term == FormulationViscousTerm::LaplaceFormulation)
    {
      /*
       *  F = nu * grad(u)
       */
      gradient = integrator.get_gradient(q);
    }
    else
    {
      AssertThrow(data.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation or
                    data.formulation_viscous_term == FormulationViscousTerm::LaplaceFormulation,
                  dealii::ExcMessage("Specified formulation of viscous term is not implemented."));
    }

    vector normal_gradient = gradient * integrator.normal_vector(q);

    return normal_gradient;
  }


  /**
   * Calculates the `value flux`, i.e. the flux that is tested with the shape function values.
   * Strictly speaking, this is not a numerical flux, but the right-hand side of the L2 product
   * notation of the integral. In this case it is the inner product of the numerical flux and the
   * the normal vector of element e⁻.
   */
  inline DEAL_II_ALWAYS_INLINE //
    vector
    calculate_value_flux(vector const & normal_gradient_m,
                         vector const & normal_gradient_p,
                         vector const & value_m,
                         vector const & value_p,
                         vector const & normal,
                         scalar const & viscosity) const
  {
    vector flux;

    vector jump_value              = value_m - value_p;
    vector average_normal_gradient = 0.5 * (normal_gradient_m + normal_gradient_p);

    if(data.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation)
    {
      if(data.penalty_term_div_formulation == PenaltyTermDivergenceFormulation::Symmetrized)
      {
        flux = viscosity * average_normal_gradient -
               viscosity * tau * (jump_value + (jump_value * normal) * normal);
      }
      else if(data.penalty_term_div_formulation == PenaltyTermDivergenceFormulation::NotSymmetrized)
      {
        flux = viscosity * average_normal_gradient - viscosity * tau * jump_value;
      }
      else
      {
        AssertThrow(
          data.penalty_term_div_formulation == PenaltyTermDivergenceFormulation::Symmetrized or
            data.penalty_term_div_formulation == PenaltyTermDivergenceFormulation::NotSymmetrized,
          dealii::ExcMessage("Specified formulation of viscous term is not implemented."));
      }
    }
    else if(data.formulation_viscous_term == FormulationViscousTerm::LaplaceFormulation)
    {
      flux = viscosity * average_normal_gradient - viscosity * tau * jump_value;
    }
    else
    {
      AssertThrow(data.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation or
                    data.formulation_viscous_term == FormulationViscousTerm::LaplaceFormulation,
                  dealii::ExcMessage("Specified formulation of viscous term is not implemented."));
    }

    return flux;
  }

  // clang-format off
  /*
   *  This function calculates the interior velocity gradient in normal
   *  direction depending on the operator type.
   *
   *  The variable normal_gradient_m has the meaning of F(u⁻)*n with
   *
   *  Divergence formulation: F(u) = F_nu(u) / nu = nu * ( grad(u) + grad(u)^T )
   *  Laplace formulation:    F(u) = F_nu(u) / nu = nu * grad(u)
   *
   */
  // clang-format on
  template<typename Integrator>
  inline DEAL_II_ALWAYS_INLINE //
    vector
    calculate_interior_normal_gradient(unsigned int const   q,
                                       Integrator const &   integrator,
                                       OperatorType const & operator_type) const
  {
    vector normal_gradient_m;

    if(operator_type == OperatorType::full or operator_type == OperatorType::homogeneous)
    {
      normal_gradient_m = calculate_normal_gradient(q, integrator);
    }
    else if(operator_type == OperatorType::inhomogeneous)
    {
      // do nothing, normal_gradient_m is already initialized with 0
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("Specified OperatorType is not implemented!"));
    }

    return normal_gradient_m;
  }

private:
  ViscousKernelData data;

  unsigned int quad_index;

  unsigned int degree;

  dealii::AlignedVector<scalar> array_penalty_parameter;

  mutable scalar tau;

  bool       use_velocity_own_storage;
  VectorType velocity;

  VariableCoefficients<dealii::VectorizedArray<Number>> viscosity_coefficients;
};

/*
 * Evaluates a spatially varying viscosity function on cells, interior faces
 * (including ghost interior faces), and boundary faces. On faces, the function
 * is evaluated at points shifted slightly along the inward/outward face normal
 * so face-aligned viscosity discontinuities receive exact side values while
 * smooth viscosity fields are unaffected.
 */
template<int dim, typename Number>
void
evaluate_prescribed_viscosity(dealii::MatrixFree<dim, Number> const & matrix_free,
                              ViscousKernel<dim, Number> &            viscous_kernel,
                              unsigned int const                      dof_index_u,
                              dealii::Function<dim> const &           viscosity_function)
{
  typedef dealii::VectorizedArray<Number>  scalar;
  typedef CellIntegrator<dim, dim, Number> IntegratorCell;
  typedef FaceIntegrator<dim, dim, Number> IntegratorFace;

  unsigned int const quad_index = viscous_kernel.get_quad_index();
  double const       eps        = std::is_same<Number, float>::value ? 1.e-5 : 1.e-10;

  // Cells
  {
    CellIntegratorMixed<dim, dim, Number> integrator_mixed(matrix_free, dof_index_u, quad_index);
    for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
    {
      integrator_mixed.reinit(cell);
      IntegratorCell &   integrator = integrator_mixed.get();
      unsigned int const n_filled   = matrix_free.n_active_entries_per_cell_batch(cell);
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        auto const qp = integrator.quadrature_point(q);
        scalar     nu = dealii::make_vectorized_array<Number>(viscous_kernel.get_data().viscosity);
        for(unsigned int v = 0; v < n_filled; ++v)
        {
          dealii::Point<dim> pt;
          for(unsigned int d = 0; d < dim; ++d)
            pt[d] = qp[d][v];
          nu[v] = static_cast<Number>(viscosity_function.value(pt));
        }
        if(n_filled > 0)
        {
          for(unsigned int v = n_filled; v < scalar::size(); ++v)
            nu[v] = nu[0];
        }
        viscous_kernel.set_coefficient_cell(cell, q, nu);
      }
    }
  }

  unsigned int const n_inner       = matrix_free.n_inner_face_batches();
  unsigned int const n_boundary    = matrix_free.n_boundary_face_batches();
  unsigned int const n_ghost_inner = matrix_free.n_ghost_inner_face_batches();

  // Interior faces and ghost interior faces
  auto process_inner_faces = [&](unsigned int const begin_face, unsigned int const end_face) {
    FaceIntegratorMixed<dim, dim, Number> integrator_mixed(matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           quad_index);
    for(unsigned int face = begin_face; face < end_face; ++face)
    {
      integrator_mixed.reinit(face);
      IntegratorFace &   integrator_m = integrator_mixed.get();
      unsigned int const n_filled     = matrix_free.n_active_entries_per_face_batch(face);
      for(unsigned int q = 0; q < integrator_m.n_q_points; ++q)
      {
        auto const qp     = integrator_m.quadrature_point(q);
        auto const normal = integrator_m.normal_vector(q);
        scalar nu_m = dealii::make_vectorized_array<Number>(viscous_kernel.get_data().viscosity);
        scalar nu_p = dealii::make_vectorized_array<Number>(viscous_kernel.get_data().viscosity);
        for(unsigned int v = 0; v < n_filled; ++v)
        {
          dealii::Point<dim> pt_m, pt_p;
          for(unsigned int d = 0; d < dim; ++d)
          {
            double const coord = static_cast<double>(qp[d][v]);
            double const n_d   = static_cast<double>(normal[d][v]);
            pt_m[d]            = coord - eps * n_d;
            pt_p[d]            = coord + eps * n_d;
          }
          nu_m[v] = static_cast<Number>(viscosity_function.value(pt_m));
          nu_p[v] = static_cast<Number>(viscosity_function.value(pt_p));
        }
        if(n_filled > 0)
        {
          for(unsigned int v = n_filled; v < scalar::size(); ++v)
          {
            nu_m[v] = nu_m[0];
            nu_p[v] = nu_p[0];
          }
        }
        viscous_kernel.set_coefficient_face(face, q, nu_m);
        viscous_kernel.set_coefficient_face_neighbor(face, q, nu_p);
      }
    }
  };

  process_inner_faces(0, n_inner);
  process_inner_faces(n_inner + n_boundary, n_inner + n_boundary + n_ghost_inner);

  // Boundary faces
  {
    FaceIntegratorMixed<dim, dim, Number> integrator_mixed(matrix_free,
                                                           true,
                                                           dof_index_u,
                                                           quad_index);
    for(unsigned int face = n_inner; face < n_inner + n_boundary; ++face)
    {
      integrator_mixed.reinit(face);
      IntegratorFace &   integrator = integrator_mixed.get();
      unsigned int const n_filled   = matrix_free.n_active_entries_per_face_batch(face);
      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        auto const qp     = integrator.quadrature_point(q);
        auto const normal = integrator.normal_vector(q);
        scalar nu_m = dealii::make_vectorized_array<Number>(viscous_kernel.get_data().viscosity);
        for(unsigned int v = 0; v < n_filled; ++v)
        {
          dealii::Point<dim> pt_m;
          for(unsigned int d = 0; d < dim; ++d)
          {
            double const coord = static_cast<double>(qp[d][v]);
            double const n_d   = static_cast<double>(normal[d][v]);
            pt_m[d]            = coord - eps * n_d;
          }
          nu_m[v] = static_cast<Number>(viscosity_function.value(pt_m));
        }
        if(n_filled > 0)
        {
          for(unsigned int v = n_filled; v < scalar::size(); ++v)
            nu_m[v] = nu_m[0];
        }
        viscous_kernel.set_coefficient_face(face, q, nu_m);
      }
    }
  }
}

/*
 * Evaluates piecewise-constant viscosity by cell material_id on cells, interior
 * faces (including ghost interior faces), and boundary faces. Avoids any
 * geometric misclassification on curved high-order interface-fitted meshes.
 */
template<int dim, typename Number>
void
evaluate_material_viscosity(
  dealii::MatrixFree<dim, Number> const &              matrix_free,
  ViscousKernel<dim, Number> &                         viscous_kernel,
  unsigned int const                                   dof_index_u,
  std::map<dealii::types::material_id, double> const & material_viscosities)
{
  typedef dealii::VectorizedArray<Number> scalar;
  constexpr unsigned int                  n_lanes    = scalar::size();
  unsigned int const                      quad_index = viscous_kernel.get_quad_index();

  // the number of quadrature points depends on the type of the cell or face
  CellIntegratorMixed<dim, dim, Number> integrator_cell(matrix_free, dof_index_u, quad_index);
  FaceIntegratorMixed<dim, dim, Number> integrator_face(matrix_free, true, dof_index_u, quad_index);

  auto lookup_cell_slot = [&](unsigned int const slot) -> Number {
    auto const cell_it = matrix_free.get_cell_iterator(slot / n_lanes, slot % n_lanes, dof_index_u);
    auto const it      = material_viscosities.find(cell_it->material_id());
    if(it != material_viscosities.end())
      return static_cast<Number>(it->second);
    return static_cast<Number>(viscous_kernel.get_data().viscosity);
  };

  // Cells
  for(unsigned int cell = 0; cell < matrix_free.n_cell_batches(); ++cell)
  {
    unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(cell);
    scalar nu = dealii::make_vectorized_array<Number>(viscous_kernel.get_data().viscosity);
    for(unsigned int v = 0; v < n_filled; ++v)
      nu[v] = lookup_cell_slot(cell * n_lanes + v);
    if(n_filled > 0)
      for(unsigned int v = n_filled; v < n_lanes; ++v)
        nu[v] = nu[0];
    integrator_cell.reinit(cell);
    for(unsigned int q = 0; q < integrator_cell.get().n_q_points; ++q)
      viscous_kernel.set_coefficient_cell(cell, q, nu);
  }

  unsigned int const n_inner       = matrix_free.n_inner_face_batches();
  unsigned int const n_boundary    = matrix_free.n_boundary_face_batches();
  unsigned int const n_ghost_inner = matrix_free.n_ghost_inner_face_batches();

  // Interior faces and ghost interior faces
  auto process_inner_faces = [&](unsigned int const begin_face, unsigned int const end_face) {
    for(unsigned int face = begin_face; face < end_face; ++face)
    {
      unsigned int const n_filled  = matrix_free.n_active_entries_per_face_batch(face);
      auto const &       face_info = matrix_free.get_face_info(face);
      scalar nu_m = dealii::make_vectorized_array<Number>(viscous_kernel.get_data().viscosity);
      scalar nu_p = dealii::make_vectorized_array<Number>(viscous_kernel.get_data().viscosity);
      for(unsigned int v = 0; v < n_filled; ++v)
      {
        nu_m[v] = lookup_cell_slot(face_info.cells_interior[v]);
        nu_p[v] = lookup_cell_slot(face_info.cells_exterior[v]);
      }
      if(n_filled > 0)
        for(unsigned int v = n_filled; v < n_lanes; ++v)
        {
          nu_m[v] = nu_m[0];
          nu_p[v] = nu_p[0];
        }
      integrator_face.reinit(face);
      for(unsigned int q = 0; q < integrator_face.get().n_q_points; ++q)
      {
        viscous_kernel.set_coefficient_face(face, q, nu_m);
        viscous_kernel.set_coefficient_face_neighbor(face, q, nu_p);
      }
    }
  };

  process_inner_faces(0, n_inner);
  process_inner_faces(n_inner + n_boundary, n_inner + n_boundary + n_ghost_inner);

  // Boundary faces
  for(unsigned int face = n_inner; face < n_inner + n_boundary; ++face)
  {
    unsigned int const n_filled  = matrix_free.n_active_entries_per_face_batch(face);
    auto const &       face_info = matrix_free.get_face_info(face);
    scalar nu_m = dealii::make_vectorized_array<Number>(viscous_kernel.get_data().viscosity);
    for(unsigned int v = 0; v < n_filled; ++v)
      nu_m[v] = lookup_cell_slot(face_info.cells_interior[v]);
    if(n_filled > 0)
      for(unsigned int v = n_filled; v < n_lanes; ++v)
        nu_m[v] = nu_m[0];
    integrator_face.reinit(face);
    for(unsigned int q = 0; q < integrator_face.get().n_q_points; ++q)
      viscous_kernel.set_coefficient_face(face, q, nu_m);
  }
}

} // namespace Operators

template<int dim>
struct ViscousOperatorData : public OperatorBaseData
{
  ViscousOperatorData() : OperatorBaseData()
  {
  }

  Operators::ViscousKernelData kernel_data;

  std::shared_ptr<BoundaryDescriptorU<dim> const> bc;
};

template<int dim, typename Number>
class ViscousOperator : public OperatorBase<dim, Number, dim>
{
public:
  typedef dealii::VectorizedArray<Number>                         scalar;
  typedef dealii::Tensor<1, dim, dealii::VectorizedArray<Number>> vector;
  typedef dealii::Tensor<2, dim, dealii::VectorizedArray<Number>> tensor;

  typedef OperatorBase<dim, Number, dim> Base;

  typedef typename Base::VectorType     VectorType;
  typedef typename Base::Range          Range;
  typedef typename Base::IntegratorCell IntegratorCell;
  typedef typename Base::IntegratorFace IntegratorFace;

  void
  initialize(dealii::MatrixFree<dim, Number> const &                matrix_free,
             dealii::AffineConstraints<Number> const &              affine_constraints,
             ViscousOperatorData<dim> const &                       data,
             std::shared_ptr<Operators::ViscousKernel<dim, Number>> viscous_kernel);

  void
  update();

private:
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
  do_boundary_integral(IntegratorFace &                   integrator,
                       OperatorType const &               operator_type,
                       dealii::types::boundary_id const & boundary_id) const final;

  ViscousOperatorData<dim> operator_data;

  std::shared_ptr<Operators::ViscousKernel<dim, Number>> kernel;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_VISCOUS_OPERATOR_H_ \
        */
