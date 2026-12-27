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

#include <exadg/incompressible_navier_stokes/preconditioners/multigrid_preconditioner_momentum.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_dual_splitting.h>
#include <exadg/solvers_and_preconditioners/preconditioners/block_jacobi_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/inverse_mass_preconditioner.h>
#include <exadg/solvers_and_preconditioners/preconditioners/jacobi_preconditioner.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
OperatorDualSplitting<dim, Number>::OperatorDualSplitting(
  std::shared_ptr<Grid<dim> const>                      grid_in,
  std::shared_ptr<dealii::Mapping<dim> const>           mapping_in,
  std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings_in,
  std::shared_ptr<BoundaryDescriptor<dim> const>        boundary_descriptor_in,
  std::shared_ptr<FieldFunctions<dim> const>            field_functions_in,
  Parameters const &                                    parameters_in,
  std::string const &                                   field_in,
  MPI_Comm const &                                      mpi_comm_in)
  : ProjectionBase(grid_in,
                   mapping_in,
                   multigrid_mappings_in,
                   boundary_descriptor_in,
                   field_functions_in,
                   parameters_in,
                   field_in,
                   mpi_comm_in)
{
}

template<int dim, typename Number>
OperatorDualSplitting<dim, Number>::~OperatorDualSplitting()
{
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::apply_velocity_divergence_term(VectorType &       dst,
                                                                   VectorType const & src) const
{
  this->divergence_operator.apply(dst, src);
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::rhs_ppe_div_term_body_forces_add(VectorType &   dst,
                                                                     double const & time) const
{
  this->evaluation_time = time;

  VectorType src_dummy;
  this->get_matrix_free().loop(&This::cell_loop_empty,
                               &This::face_loop_empty,
                               &This::local_rhs_ppe_div_term_body_forces_boundary_face,
                               this,
                               dst,
                               src_dummy,
                               false /* zero_dst_vector */,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::local_rhs_ppe_div_term_body_forces_boundary_face(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &,
  Range const & face_range) const
{
  unsigned int dof_index_pressure  = this->get_dof_index_pressure();
  unsigned int quad_index_pressure = this->get_quad_index_pressure();

  FaceIntegratorP integrator(
    matrix_free, face_range, true, dof_index_pressure, quad_index_pressure);

  for(unsigned int face = face_range.first; face < face_range.second; face++)
  {
    BoundaryTypeU boundary_type =
      this->boundary_descriptor->velocity->get_boundary_type(matrix_free.get_boundary_id(face));

    if(boundary_type == BoundaryTypeU::Dirichlet or boundary_type == BoundaryTypeU::DirichletCached)
    {
      integrator.reinit(face);

      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        dealii::Point<dim, scalar> q_points = integrator.quadrature_point(q);

        // evaluate right-hand side
        vector rhs =
          FunctionEvaluator<1, dim, Number>::value(*(this->field_functions->right_hand_side),
                                                   q_points,
                                                   this->evaluation_time);

        scalar flux_times_normal = rhs * integrator.normal_vector(q);
        // minus sign is introduced here which allows to call a function of type ...add()
        // and avoids a scaling of the resulting vector by the factor -1.0
        integrator.submit_value(-flux_times_normal, q);
      }

      integrator.integrate_scatter(dealii::EvaluationFlags::values, dst);
    }
    else if(boundary_type == BoundaryTypeU::Neumann or boundary_type == BoundaryTypeU::Symmetry)
    {
      // Do nothing on Neumann and symmetry boundaries.
      // Remark: On symmetry boundaries it follows from g_u * n = 0 that also g_{u_hat} * n = 0.
      // Hence, a symmetry boundary for u is also a symmetry boundary for u_hat. Hence, there
      // are no inhomogeneous contributions on symmetry boundaries.
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage("Boundary type of face is invalid or not implemented."));
    }
  }
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::rhs_velocity_divergence_term_dirichlet_bc_from_dof_vector(
  VectorType &       dst,
  VectorType const & velocity) const
{
  this->divergence_operator.rhs_bc_from_dof_vector(dst, velocity);
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::rhs_ppe_div_term_convective_term_add(
  VectorType &       dst,
  VectorType const & src) const
{
  this->get_matrix_free().loop(&This::cell_loop_empty,
                               &This::face_loop_empty,
                               &This::local_rhs_ppe_div_term_convective_term_boundary_face,
                               this,
                               dst,
                               src,
                               false /* zero_dst_vector */,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::local_rhs_ppe_div_term_convective_term_boundary_face(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           face_range) const
{
  unsigned int const dof_index_velocity = this->get_dof_index_velocity();
  unsigned int const dof_index_pressure = this->get_dof_index_pressure();
  unsigned int const quad_index         = this->get_quad_index_velocity_overintegration();

  FaceIntegratorU velocity(matrix_free, face_range, true, dof_index_velocity, quad_index);
  FaceIntegratorP pressure(matrix_free, face_range, true, dof_index_pressure, quad_index);

  FaceIntegratorU grid_velocity(matrix_free, face_range, true, dof_index_velocity, quad_index);

  for(unsigned int face = face_range.first; face < face_range.second; face++)
  {
    BoundaryTypeU boundary_type =
      this->boundary_descriptor->velocity->get_boundary_type(matrix_free.get_boundary_id(face));

    if(boundary_type == BoundaryTypeU::Dirichlet or boundary_type == BoundaryTypeU::DirichletCached)
    {
      velocity.reinit(face);
      velocity.gather_evaluate(src,
                               dealii::EvaluationFlags::values |
                                 dealii::EvaluationFlags::gradients);

      if(this->param.ale_formulation)
      {
        grid_velocity.reinit(face);
        grid_velocity.gather_evaluate(this->convective_kernel->get_grid_velocity(),
                                      dealii::EvaluationFlags::values);
      }

      pressure.reinit(face);

      for(unsigned int q = 0; q < pressure.n_q_points; ++q)
      {
        vector normal = pressure.normal_vector(q);

        vector u      = velocity.get_value(q);
        tensor grad_u = velocity.get_gradient(q);

        vector flux;
        if(this->param.formulation_convective_term_bc ==
           FormulationConvectiveTerm::DivergenceFormulation)
        {
          scalar div_u = velocity.get_divergence(q);
          flux         = grad_u * u + div_u * u;
        }
        else if(this->param.formulation_convective_term_bc ==
                FormulationConvectiveTerm::ConvectiveFormulation)
        {
          flux = grad_u * u;
        }
        else
        {
          AssertThrow(false, dealii::ExcMessage("Not implemented."));
        }

        if(this->param.ale_formulation)
        {
          flux -= grad_u * grid_velocity.get_value(q);
        }

        scalar flux_times_normal = flux * normal;

        pressure.submit_value(flux_times_normal, q);
      }

      pressure.integrate_scatter(dealii::EvaluationFlags::values, dst);
    }
    else if(boundary_type == BoundaryTypeU::Neumann or boundary_type == BoundaryTypeU::Symmetry)
    {
      // Do nothing on Neumann and symmetry boundaries.
      // Remark: On symmetry boundaries it follows from g_u * n = 0 that also g_{u_hat} * n = 0.
      // Hence, a symmetry boundary for u is also a symmetry boundary for u_hat. Hence, there
      // are no inhomogeneous contributions on symmetry boundaries.
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage("Boundary type of face is invalid or not implemented."));
    }
  }
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::rhs_ppe_nbc_body_force_term_add(VectorType &   dst,
                                                                    double const & time) const
{
  this->evaluation_time = time;

  VectorType src_dummy;
  this->get_matrix_free().loop(&This::cell_loop_empty,
                               &This::face_loop_empty,
                               &This::local_rhs_ppe_nbc_body_force_term_add_boundary_face,
                               this,
                               dst,
                               src_dummy,
                               false /* zero_dst_vector */,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::local_rhs_ppe_nbc_body_force_term_add_boundary_face(
  dealii::MatrixFree<dim, Number> const & data,
  VectorType &                            dst,
  VectorType const &,
  Range const & face_range) const
{
  unsigned int dof_index_pressure  = this->get_dof_index_pressure();
  unsigned int quad_index_pressure = this->get_quad_index_pressure();

  FaceIntegratorP integrator(data, face_range, true, dof_index_pressure, quad_index_pressure);

  for(unsigned int face = face_range.first; face < face_range.second; face++)
  {
    dealii::types::boundary_id boundary_id = data.get_boundary_id(face);
    BoundaryTypeP              boundary_type =
      this->boundary_descriptor->pressure->get_boundary_type(boundary_id);

    if(boundary_type == BoundaryTypeP::Neumann)
    {
      integrator.reinit(face);

      for(unsigned int q = 0; q < integrator.n_q_points; ++q)
      {
        dealii::Point<dim, scalar> q_points = integrator.quadrature_point(q);

        // evaluate right-hand side
        vector rhs =
          FunctionEvaluator<1, dim, Number>::value(*(this->field_functions->right_hand_side),
                                                   q_points,
                                                   this->evaluation_time);

        vector normal = integrator.normal_vector(q);

        scalar h = normal * rhs;

        integrator.submit_value(h, q);
      }

      integrator.integrate_scatter(dealii::EvaluationFlags::values, dst);
    }
    else if(boundary_type == BoundaryTypeP::Dirichlet)
    {
      // Nothing to do.
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage("Boundary type of face is invalid or not implemented."));
    }
  }
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::rhs_ppe_nbc_convective_add(VectorType &       dst,
                                                               VectorType const & src) const
{
  this->get_matrix_free().loop(&This::cell_loop_empty,
                               &This::face_loop_empty,
                               &This::local_rhs_ppe_nbc_convective_add_boundary_face,
                               this,
                               dst,
                               src,
                               false /* zero_dst_vector */,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::local_rhs_ppe_nbc_convective_add_boundary_face(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           face_range) const
{
  unsigned int const dof_index_velocity = this->get_dof_index_velocity();
  unsigned int const dof_index_pressure = this->get_dof_index_pressure();
  unsigned int const quad_index         = this->get_quad_index_velocity_overintegration();

  FaceIntegratorU velocity(matrix_free, face_range, true, dof_index_velocity, quad_index);
  FaceIntegratorP pressure(matrix_free, face_range, true, dof_index_pressure, quad_index);
  FaceIntegratorU grid_velocity(matrix_free, face_range, true, dof_index_velocity, quad_index);

  for(unsigned int face = face_range.first; face < face_range.second; face++)
  {
    BoundaryTypeP boundary_type =
      this->boundary_descriptor->pressure->get_boundary_type(matrix_free.get_boundary_id(face));

    if(boundary_type == BoundaryTypeP::Neumann)
    {
      velocity.reinit(face);
      velocity.gather_evaluate(src,
                               dealii::EvaluationFlags::values |
                                 dealii::EvaluationFlags::gradients);

      if(this->param.ale_formulation)
      {
        grid_velocity.reinit(face);
        grid_velocity.gather_evaluate(this->convective_kernel->get_grid_velocity(),
                                      dealii::EvaluationFlags::values);
      }

      pressure.reinit(face);

      for(unsigned int q = 0; q < pressure.n_q_points; ++q)
      {
        vector normal = pressure.normal_vector(q);

        vector u      = velocity.get_value(q);
        tensor grad_u = velocity.get_gradient(q);

        vector flux;
        if(this->param.formulation_convective_term_bc ==
           FormulationConvectiveTerm::DivergenceFormulation)
        {
          scalar div_u = velocity.get_divergence(q);
          flux         = grad_u * u + div_u * u;
        }
        else if(this->param.formulation_convective_term_bc ==
                FormulationConvectiveTerm::ConvectiveFormulation)
        {
          flux = grad_u * u;
        }
        else
        {
          AssertThrow(false, dealii::ExcMessage("Not implemented."));
        }

        if(this->param.ale_formulation)
        {
          flux -= grad_u * grid_velocity.get_value(q);
        }

        pressure.submit_value(-normal * flux, q);
      }

      pressure.integrate_scatter(dealii::EvaluationFlags::values, dst);
    }
    else if(boundary_type == BoundaryTypeP::Dirichlet)
    {
      // Nothing to do.
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage("Boundary type of face is invalid or not implemented."));
    }
  }
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::rhs_ppe_nbc_viscous_add(VectorType &       dst,
                                                            VectorType const & src) const
{
  this->get_matrix_free().loop(&This::cell_loop_empty,
                               &This::face_loop_empty,
                               &This::local_rhs_ppe_nbc_viscous_add_boundary_face,
                               this,
                               dst,
                               src,
                               false /* zero_dst_vector */,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                               dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::local_rhs_ppe_nbc_viscous_add_boundary_face(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           face_range) const
{
  unsigned int const dof_index_velocity = this->get_dof_index_velocity();
  unsigned int const dof_index_pressure = this->get_dof_index_pressure();
  unsigned int const quad_index         = this->get_quad_index_velocity_standard();

  FaceIntegratorU omega(matrix_free, face_range, true, dof_index_velocity, quad_index);

  FaceIntegratorP pressure(matrix_free, face_range, true, dof_index_pressure, quad_index);

  for(unsigned int face = face_range.first; face < face_range.second; face++)
  {
    BoundaryTypeP boundary_type =
      this->boundary_descriptor->pressure->get_boundary_type(matrix_free.get_boundary_id(face));

    if(boundary_type == BoundaryTypeP::Neumann)
    {
      pressure.reinit(face);

      omega.reinit(face);
      omega.gather_evaluate(src, dealii::EvaluationFlags::gradients);

      for(unsigned int q = 0; q < pressure.n_q_points; ++q)
      {
        scalar const viscosity = this->get_viscosity_boundary_face(face, q);

        vector const normal = pressure.normal_vector(q);

        vector const curl_omega = CurlCompute<dim, FaceIntegratorU>::compute(omega, q);

        scalar const h = -normal * (viscosity * curl_omega);

        pressure.submit_value(h, q);
      }

      pressure.integrate_scatter(dealii::EvaluationFlags::values, dst);
    }
    else if(boundary_type == BoundaryTypeP::Dirichlet)
    {
      // Nothing to do.
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage("Boundary type of face is invalid or not implemented."));
    }
  }
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::rhs_ppe_variable_viscosity_add(VectorType &       rhs_ppe,
                                                                   VectorType const & velocity,
                                                                   VectorType const & vorticity,
                                                                   VectorType const & viscosity)
{
  this->viscosity = &viscosity;
  this->vorticity = &vorticity;

  // the face integrals and the shared DoFs of H(div) elements need ghost values
  viscosity.update_ghost_values();
  vorticity.update_ghost_values();

  this->get_matrix_free().loop(&This::local_rhs_ppe_variable_viscosity_add_cell,
                               &This::local_rhs_ppe_variable_viscosity_add_face,
                               &This::local_rhs_ppe_variable_viscosity_add_boundary_face,
                               this,
                               rhs_ppe,
                               velocity);

  viscosity.zero_out_ghost_values();
  vorticity.zero_out_ghost_values();

  this->viscosity = nullptr;
  this->vorticity = nullptr;
}

template<int dim, typename Number>
typename OperatorDualSplitting<dim, Number>::vector
OperatorDualSplitting<dim, Number>::variable_viscosity_flux(tensor const & grad_u,
                                                            vector const & grad_nu) const
{
  if(this->param.formulation_viscous_term == FormulationViscousTerm::DivergenceFormulation)
    return (grad_u + transpose(grad_u)) * grad_nu;
  else
    return grad_u * grad_nu;
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::local_rhs_ppe_variable_viscosity_add_cell(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            rhs_ppe,
  VectorType const &                      velocity,
  Range const &                           cell_range) const
{
  unsigned int const dof_index_velocity        = this->get_dof_index_velocity();
  unsigned int const dof_index_velocity_scalar = this->get_dof_index_velocity_scalar();
  unsigned int const dof_index_pressure        = this->get_dof_index_pressure();
  unsigned int const quad_index                = this->get_quad_index_velocity_standard();

  CellIntegrator<dim, dim, Number> integrator_velocity(matrix_free,
                                                       cell_range,
                                                       dof_index_velocity,
                                                       quad_index);
  CellIntegrator<dim, dim, Number> integrator_vorticity(matrix_free,
                                                        cell_range,
                                                        dof_index_velocity,
                                                        quad_index);
  CellIntegrator<dim, 1, Number>   integrator_viscosity(matrix_free,
                                                      cell_range,
                                                      dof_index_velocity_scalar,
                                                      quad_index);
  CellIntegrator<dim, 1, Number>   integrator_pressure(matrix_free,
                                                     cell_range,
                                                     dof_index_pressure,
                                                     quad_index);

  for(unsigned int cell = cell_range.first; cell < cell_range.second; ++cell)
  {
    integrator_velocity.reinit(cell);
    integrator_velocity.gather_evaluate(velocity, dealii::EvaluationFlags::gradients);

    integrator_vorticity.reinit(cell);
    integrator_vorticity.gather_evaluate(*this->vorticity, dealii::EvaluationFlags::gradients);

    integrator_viscosity.reinit(cell);
    integrator_viscosity.gather_evaluate(*this->viscosity, dealii::EvaluationFlags::gradients);

    integrator_pressure.reinit(cell);

    for(unsigned int q = 0; q < integrator_pressure.n_q_points; ++q)
    {
      vector const grad_nu = integrator_viscosity.get_gradient(q);

      vector const curl_omega =
        CurlCompute<dim, CellIntegrator<dim, dim, Number>>::compute(integrator_vorticity, q);

      integrator_pressure.submit_value(grad_nu * curl_omega, q);
      integrator_pressure.submit_gradient(
        variable_viscosity_flux(integrator_velocity.get_gradient(q), grad_nu), q);
    }

    integrator_pressure.integrate_scatter(dealii::EvaluationFlags::values |
                                            dealii::EvaluationFlags::gradients,
                                          rhs_ppe);
  }
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::local_rhs_ppe_variable_viscosity_add_face(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            rhs_ppe,
  VectorType const &                      velocity,
  Range const &                           face_range) const
{
  unsigned int const dof_index_velocity        = this->get_dof_index_velocity();
  unsigned int const dof_index_velocity_scalar = this->get_dof_index_velocity_scalar();
  unsigned int const dof_index_pressure        = this->get_dof_index_pressure();
  unsigned int const quad_index                = this->get_quad_index_velocity_standard();

  FaceIntegratorU velocity_m(matrix_free, face_range, true, dof_index_velocity, quad_index);
  FaceIntegratorU velocity_p(matrix_free, face_range, false, dof_index_velocity, quad_index);
  FaceIntegratorP viscosity_m(matrix_free, face_range, true, dof_index_velocity_scalar, quad_index);
  FaceIntegratorP viscosity_p(
    matrix_free, face_range, false, dof_index_velocity_scalar, quad_index);
  FaceIntegratorP pressure_m(matrix_free, face_range, true, dof_index_pressure, quad_index);
  FaceIntegratorP pressure_p(matrix_free, face_range, false, dof_index_pressure, quad_index);

  for(unsigned int face = face_range.first; face < face_range.second; ++face)
  {
    velocity_m.reinit(face);
    velocity_m.gather_evaluate(velocity, dealii::EvaluationFlags::gradients);
    velocity_p.reinit(face);
    velocity_p.gather_evaluate(velocity, dealii::EvaluationFlags::gradients);

    viscosity_m.reinit(face);
    viscosity_m.gather_evaluate(*this->viscosity, dealii::EvaluationFlags::gradients);
    viscosity_p.reinit(face);
    viscosity_p.gather_evaluate(*this->viscosity, dealii::EvaluationFlags::gradients);

    pressure_m.reinit(face);
    pressure_p.reinit(face);

    for(unsigned int q = 0; q < pressure_m.n_q_points; ++q)
    {
      vector const G_m =
        variable_viscosity_flux(velocity_m.get_gradient(q), viscosity_m.get_gradient(q));
      vector const G_p =
        variable_viscosity_flux(velocity_p.get_gradient(q), viscosity_p.get_gradient(q));

      scalar const flux =
        dealii::make_vectorized_array<Number>(0.5) * ((G_m + G_p) * pressure_m.normal_vector(q));

      pressure_m.submit_value(-flux, q);
      pressure_p.submit_value(flux, q);
    }

    pressure_m.integrate_scatter(dealii::EvaluationFlags::values, rhs_ppe);
    pressure_p.integrate_scatter(dealii::EvaluationFlags::values, rhs_ppe);
  }
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::local_rhs_ppe_variable_viscosity_add_boundary_face(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            rhs_ppe,
  VectorType const &                      velocity,
  Range const &                           face_range) const
{
  unsigned int const dof_index_velocity        = this->get_dof_index_velocity();
  unsigned int const dof_index_velocity_scalar = this->get_dof_index_velocity_scalar();
  unsigned int const dof_index_pressure        = this->get_dof_index_pressure();
  unsigned int const quad_index                = this->get_quad_index_velocity_standard();

  FaceIntegratorU integrator_velocity(
    matrix_free, face_range, true, dof_index_velocity, quad_index);
  FaceIntegratorP integrator_viscosity(
    matrix_free, face_range, true, dof_index_velocity_scalar, quad_index);
  FaceIntegratorP integrator_pressure(
    matrix_free, face_range, true, dof_index_pressure, quad_index);

  for(unsigned int face = face_range.first; face < face_range.second; face++)
  {
    BoundaryTypeP boundary_type =
      this->boundary_descriptor->pressure->get_boundary_type(matrix_free.get_boundary_id(face));

    if(boundary_type == BoundaryTypeP::Dirichlet)
    {
      integrator_pressure.reinit(face);

      integrator_viscosity.reinit(face);
      integrator_viscosity.gather_evaluate(*this->viscosity, dealii::EvaluationFlags::gradients);

      integrator_velocity.reinit(face);
      integrator_velocity.gather_evaluate(velocity, dealii::EvaluationFlags::gradients);

      for(unsigned int q = 0; q < integrator_pressure.n_q_points; ++q)
      {
        vector const G = variable_viscosity_flux(integrator_velocity.get_gradient(q),
                                                 integrator_viscosity.get_gradient(q));

        integrator_pressure.submit_value(-(G * integrator_pressure.normal_vector(q)), q);
      }

      integrator_pressure.integrate_scatter(dealii::EvaluationFlags::values, rhs_ppe);
    }
    else if(boundary_type == BoundaryTypeP::Neumann)
    {
      // Nothing to do.
    }
    else
    {
      AssertThrow(false,
                  dealii::ExcMessage("Boundary type of face is invalid or not implemented."));
    }
  }
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::rhs_ppe_laplace_add(VectorType &   dst,
                                                        double const & evaluation_time) const
{
  ProjectionBase::do_rhs_ppe_laplace_add(dst, evaluation_time);
}

template<int dim, typename Number>
unsigned int
OperatorDualSplitting<dim, Number>::solve_pressure(VectorType &       dst,
                                                   VectorType const & src,
                                                   bool const         update_preconditioner) const
{
  return ProjectionBase::do_solve_pressure(dst, src, update_preconditioner);
}

template<int dim, typename Number>
void
OperatorDualSplitting<dim, Number>::apply_helmholtz_operator(VectorType &       dst,
                                                             VectorType const & src) const
{
  this->momentum_operator.vmult(dst, src);
}

template class OperatorDualSplitting<2, float>;
template class OperatorDualSplitting<2, double>;

template class OperatorDualSplitting<3, float>;
template class OperatorDualSplitting<3, double>;

} // namespace IncNS
} // namespace ExaDG
