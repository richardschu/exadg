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

#ifndef EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_ADDED_MASS_DTN_OPERATOR_H_
#define EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_ADDED_MASS_DTN_OPERATOR_H_

// C/C++
#include <memory>
#include <vector>

// deal.II
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>

// ExaDG
#include <exadg/fluid_structure_interaction/acceleration_schemes/parameters.h>
#include <exadg/fluid_structure_interaction/single_field_solvers/fluid.h>
#include <exadg/fluid_structure_interaction/single_field_solvers/structure.h>
#include <exadg/functions_and_boundary_conditions/interface_coupling.h>
#include <exadg/poisson/preconditioners/multigrid_preconditioner.h>
#include <exadg/poisson/spatial_discretization/laplace_operator.h>

namespace ExaDG
{
namespace FSI
{
/*
 * Matrix-free fluid-to-structure interface impedance and Dirichlet-to-Neumann
 * added-mass operators acting on structure displacement vectors d_{n+1-alpha_f}.
 *
 * Built exclusively from public getters on IncNS::SpatialOperatorBase,
 * ExaDG's Poisson LaplaceOperator / MultigridPreconditioner on the fluid
 * pressure space, and InterfaceCoupling, so it works identically across all
 * fluid solvers (BDFCoupledSolution, BDFDualSplitting, BDFPressureCorrection,
 * BDFConsistentSplitting) without modifying single-field physics kernels.
 */
template<int dim, typename Number>
class AddedMassDtNOperator
{
public:
  typedef dealii::LinearAlgebra::distributed::Vector<Number> VectorType;

  AddedMassDtNOperator(Parameters const & parameters_in, MPI_Comm const & comm_in);

  void
  setup(std::shared_ptr<SolverFluid<dim, Number>>          fluid_in,
        std::shared_ptr<SolverStructure<dim, Number>>      structure_in,
        std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid_in);

  /*
   * Updates time-integration scaling factors and (according to
   * AddedMassVariant) rebuilds the fluid pressure-Laplace SIPG penalty and
   * multigrid hierarchy. Returns true when a geometric/operator rebuild took
   * place in this call.
   */
  bool
  update(unsigned int const time_step_number, bool const mesh_moved);

  /*
   * Adds the inviscid added-mass DtN operator
   *   M_A * src = c_AM * C_s^T T^T N^T \hat{L}_p^{-1} N T C_s * src
   * to `dst`, where c_AM = (rho_f * gamma_0 * gamma) / (beta * dt^2).
   */
  void
  apply_added_mass_add(VectorType & dst, VectorType const & src) const;

  /*
   * Adds M_A * src and (when include_viscous == true) S_visc * src to `dst`
   * using a single structure-to-fluid interface trace evaluation.
   */
  void
  apply_added_mass_and_viscous_add(VectorType &       dst,
                                   VectorType const & src,
                                   bool const         include_viscous) const;

  /*
   * Applies the unscaled geometric DtN operator
   *   \tilde{M}_A * src = C_s^T T^T N^T \hat{L}_p^{-1} N T C_s * src
   * into `dst` (overwriting `dst`), used to construct the low-rank Lanczos
   * approximation M_A \approx c_AM * V_r T_r V_r^T.
   */
  void
  apply_unit_added_mass(VectorType & dst, VectorType const & src) const;

  /*
   * Adds the transient Stokes boundary-layer viscous impedance
   *   S_visc * src = (gamma / (beta * dt)) * C_s^T T^T M_Gamma(alpha_visc) T C_s * src
   * with alpha_visc(x_q) = rho_f * sqrt(nu(x_q) * gamma_0 / dt).
   */
  void
  apply_viscous_impedance_add(VectorType & dst, VectorType const & src) const;

  /*
   * Adds the local Robin interface impedance (Badia, Nobile, Vergara 2008)
   *   S_Robin * src = (gamma / (beta * dt))
   *                   * C_s^T T^T M_Gamma(alpha_inert + alpha_visc) T C_s * src
   * with alpha_inert = l_Robin * rho_f * gamma_0 / dt.
   */
  void
  apply_local_robin_add(VectorType & dst, VectorType const & src, bool const include_viscous) const;

  /*
   * Constructs an orthonormal rank-r Lanczos basis V_r and symmetric projected
   * matrix T_r = V_r^T \tilde{M}_A V_r for AddedMassVariant::LowRankWoodbury.
   */
  void
  build_low_rank_basis(std::vector<VectorType> &    basis_vectors,
                       dealii::FullMatrix<double> & projected_matrix) const;

  double
  get_added_mass_scaling() const
  {
    return added_mass_scaling;
  }

  unsigned long long
  get_pressure_vcycles() const
  {
    return n_pressure_vcycles;
  }

  unsigned long long
  get_operator_rebuilds() const
  {
    return n_operator_rebuilds;
  }

  Poisson::LaplaceOperator<dim, Number, 1> const &
  get_laplace_operator() const
  {
    return laplace_operator;
  }

private:
  using SavedInterfaceArrays =
    std::vector<std::pair<unsigned int, std::vector<dealii::Tensor<1, dim, double>>>>;

  SavedInterfaceArrays
  save_fluid_interface_data() const;

  void
  restore_fluid_interface_data(SavedInterfaceArrays const & saved) const;

  void
  evaluate_structure_on_fluid_interface(VectorType const & src) const;

  void
  apply_normal_projection_to_pressure(VectorType & dst_p) const;

  void
  apply_inverse_pressure_laplace(VectorType & dst_p, VectorType const & src_p) const;

  void
  apply_transposed_normal_projection_to_structure(VectorType &       dst_s,
                                                  VectorType const & src_p) const;

  void
  apply_local_interface_mass_add(VectorType &       dst_s,
                                 VectorType const & src_s,
                                 double const       inertial_weight,
                                 bool const         add_viscous_weight) const;

  double
  compute_interface_measure() const;

  Parameters const parameters;
  MPI_Comm const   mpi_comm;

  std::shared_ptr<SolverFluid<dim, Number>>          fluid;
  std::shared_ptr<SolverStructure<dim, Number>>      structure;
  std::shared_ptr<InterfaceCoupling<1, dim, Number>> structure_to_fluid;

  Poisson::LaplaceOperator<dim, Number, 1>                          laplace_operator;
  std::shared_ptr<Poisson::MultigridPreconditioner<dim, Number, 1>> multigrid_preconditioner;

  bool         is_initialized        = false;
  unsigned int last_rebuild_step     = 0;
  double       interface_measure     = 1.0;
  double       characteristic_length = 1.0;
  double       added_mass_scaling    = 0.0;
  double       velocity_time_scaling = 0.0;
  double       bdf_gamma0            = 1.0;
  double       time_step_size        = 1.0;

  mutable std::vector<VectorType>    psi_port_dtn;
  mutable dealii::FullMatrix<double> M_WK_dtn;
  mutable dealii::FullMatrix<double> port_woodbury_core_dtn;
  mutable bool                       port_basis_dirty_dtn = true;
  mutable bool                       port_core_dirty_dtn  = true;

  mutable unsigned long long n_pressure_vcycles  = 0;
  mutable unsigned long long n_operator_rebuilds = 0;
};

} // namespace FSI
} // namespace ExaDG

#endif /* EXADG_FLUID_STRUCTURE_INTERACTION_MONOLITHIC_ADDED_MASS_DTN_OPERATOR_H_ */
