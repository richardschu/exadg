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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATOR_DUAL_SPLITTING_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATOR_DUAL_SPLITTING_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/curl_compute.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operator_projection_methods.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number = double>
class OperatorDualSplitting : public OperatorProjectionMethods<dim, Number>
{
private:
  typedef SpatialOperatorBase<dim, Number>       Base;
  typedef OperatorProjectionMethods<dim, Number> ProjectionBase;
  typedef OperatorDualSplitting<dim, Number>     This;

  typedef typename Base::VectorType VectorType;

  typedef typename Base::scalar scalar;
  typedef typename Base::vector vector;
  typedef typename Base::tensor tensor;

  typedef typename Base::Range Range;

  typedef typename Base::FaceIntegratorU FaceIntegratorU;
  typedef typename Base::FaceIntegratorP FaceIntegratorP;

public:
  /*
   * Constructor.
   */
  OperatorDualSplitting(std::shared_ptr<Grid<dim> const>                      grid,
                        std::shared_ptr<dealii::Mapping<dim> const>           mapping,
                        std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
                        std::shared_ptr<BoundaryDescriptor<dim> const>        boundary_descriptor,
                        std::shared_ptr<FieldFunctions<dim> const>            field_functions,
                        Parameters const &                                    parameters,
                        std::string const &                                   field,
                        MPI_Comm const &                                      mpi_comm);

  /*
   * Destructor.
   */
  virtual ~OperatorDualSplitting();

  /*
   * Pressure Poisson equation.
   */

  // rhs pressure: velocity divergence
  void
  apply_velocity_divergence_term(VectorType & dst, VectorType const & src) const;

  void
  rhs_velocity_divergence_term_dirichlet_bc_from_dof_vector(VectorType &       dst,
                                                            VectorType const & velocity) const;

  // rhs pressure Poisson equation: velocity divergence term: body force term
  void
  rhs_ppe_div_term_body_forces_add(VectorType & dst, double const & time) const;

  // rhs pressure Poisson equation: velocity divergence term: convective term
  void
  rhs_ppe_div_term_convective_term_add(VectorType & dst, VectorType const & src) const;

  // rhs pressure Poisson equation: Neumann BC body force term
  void
  rhs_ppe_nbc_body_force_term_add(VectorType & dst, double const & time) const;

  // rhs pressure Poisson equation: Neumann BC convective term
  void
  rhs_ppe_nbc_convective_add(VectorType & dst, VectorType const & src) const;

  // rhs pressure Poisson equation: Neumann BC viscous term
  void
  rhs_ppe_nbc_viscous_add(VectorType & dst, VectorType const & src) const;

  // rhs pressure Poisson equation: variable viscosity terms. The viscous step
  // follows the projection, so the divergence of the viscous term enters the
  // final velocity unless the pressure accounts for it. With the viscous term
  // in rotational form, W = - nu curl(omega) + G, where G = 2 eps(u) grad(nu)
  // (divergence formulation) or G = grad(u) grad(nu) (Laplace formulation),
  // this function adds - (q, div(W)) in the form
  //   (q, grad(nu) . curl(omega)) + (grad(q), G) - <[q], {G} . n>
  // with the boundary integral - <q, G . n> on pressure Dirichlet boundaries
  // only: on pressure Neumann boundaries, it cancels with the Neumann data
  // n . G, which is therefore omitted. The term - nu curl(omega) of the Neumann
  // data is added by rhs_ppe_nbc_viscous_add().
  void
  rhs_ppe_variable_viscosity_add(VectorType &       rhs_ppe,
                                 VectorType const & velocity,
                                 VectorType const & vorticity,
                                 VectorType const & viscosity);

  void
  rhs_ppe_laplace_add(VectorType & dst, double const & time) const;

  unsigned int
  solve_pressure(VectorType & dst, VectorType const & src, bool const update_preconditioner) const;

  /*
   * Viscous step.
   */

  void
  apply_helmholtz_operator(VectorType & dst, VectorType const & src) const;

private:
  /*
   * rhs pressure Poisson equation
   */

  void
  cell_loop_empty(dealii::MatrixFree<dim, Number> const &,
                  VectorType &,
                  VectorType const &,
                  Range const &) const
  {
  }

  void
  face_loop_empty(dealii::MatrixFree<dim, Number> const &,
                  VectorType &,
                  VectorType const &,
                  Range const &) const
  {
  }

  // rhs PPE: velocity divergence term

  // convective term
  void
  local_rhs_ppe_div_term_convective_term_boundary_face(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           face_range) const;

  // body force term
  void
  local_rhs_ppe_div_term_body_forces_boundary_face(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           face_range) const;

  // Neumann boundary condition term

  // body force term
  void
  local_rhs_ppe_nbc_body_force_term_add_boundary_face(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           face_range) const;

  // convective term
  void
  local_rhs_ppe_nbc_convective_add_boundary_face(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           face_range) const;

  // viscous term
  void
  local_rhs_ppe_nbc_viscous_add_boundary_face(dealii::MatrixFree<dim, Number> const & matrix_free,
                                              VectorType &                            dst,
                                              VectorType const &                      src,
                                              Range const & face_range) const;

  // variable viscosity terms
  void
  local_rhs_ppe_variable_viscosity_add_cell(dealii::MatrixFree<dim, Number> const & matrix_free,
                                            VectorType &                            dst,
                                            VectorType const &                      src,
                                            Range const & cell_range) const;

  void
  local_rhs_ppe_variable_viscosity_add_face(dealii::MatrixFree<dim, Number> const & matrix_free,
                                            VectorType &                            dst,
                                            VectorType const &                      src,
                                            Range const & face_range) const;

  void
  local_rhs_ppe_variable_viscosity_add_boundary_face(
    dealii::MatrixFree<dim, Number> const & matrix_free,
    VectorType &                            dst,
    VectorType const &                      src,
    Range const &                           face_range) const;

  // G = 2 eps(u) grad(nu) or G = grad(u) grad(nu), see
  // rhs_ppe_variable_viscosity_add()
  vector
  variable_viscosity_flux(tensor const & grad_u, vector const & grad_nu) const;

  // Pointers to vectors holding the viscosity in the velocity scalar field and
  // the vorticity in the velocity field.
  VectorType const * viscosity = nullptr;
  VectorType const * vorticity = nullptr;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATOR_DUAL_SPLITTING_H_ \
        */
