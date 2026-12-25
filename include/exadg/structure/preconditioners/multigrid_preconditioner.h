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

#ifndef EXADG_STRUCTURE_PRECONDITIONERS_MULTIGRID_PRECONDITIONER_H_
#define EXADG_STRUCTURE_PRECONDITIONERS_MULTIGRID_PRECONDITIONER_H_

// ExaDG
#include <exadg/operators/multigrid_operator.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_preconditioner_base.h>
#include <exadg/structure/spatial_discretization/operators/elasticity_operator_base.h>
#include <exadg/structure/spatial_discretization/operators/linear_operator.h>
#include <exadg/structure/spatial_discretization/operators/nonlinear_operator.h>

namespace ExaDG
{
namespace Structure
{
template<int dim, typename Number>
class MultigridPreconditioner : public MultigridPreconditionerBase<dim, Number>
{
private:
  typedef MultigridPreconditionerBase<dim, Number> Base;

public:
  typedef typename Base::MultigridNumber MultigridNumber;

public:
  typedef LinearOperator<dim, Number>          PDEOperatorLinear;
  typedef LinearOperator<dim, MultigridNumber> PDEOperatorLinearMG;

  typedef NonLinearOperator<dim, Number>          PDEOperatorNonlinear;
  typedef NonLinearOperator<dim, MultigridNumber> PDEOperatorNonlinearMG;

  typedef MultigridOperatorBase<dim, MultigridNumber>                     MGOperatorBase;
  typedef MultigridOperator<dim, MultigridNumber, PDEOperatorLinearMG>    MGOperatorLinear;
  typedef MultigridOperator<dim, MultigridNumber, PDEOperatorNonlinearMG> MGOperatorNonlinear;

  typedef typename Base::Map_DBC               Map_DBC;
  typedef typename Base::Map_DBC_ComponentMask Map_DBC_ComponentMask;
  typedef typename Base::PeriodicFacePairs     PeriodicFacePairs;
  typedef typename Base::VectorType            VectorType;
  typedef typename Base::VectorTypeMG          VectorTypeMG;

  struct LevelLinearizationReport
  {
    unsigned int level                   = 0;
    unsigned int degree                  = 1;
    double       min_J_raw               = 1.0;
    double       min_J_after_safeguard   = 1.0;
    unsigned int damping_steps           = 0;
    bool         zeroed                  = false;
    bool         retained_previous_state = false;
  };

  MultigridPreconditioner(MPI_Comm const & mpi_comm);

  void
  initialize(MultigridData const &                                 mg_data,
             std::shared_ptr<Grid<dim> const>                      grid,
             std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
             dealii::FiniteElement<dim> const &                    fe,
             ElasticityOperatorBase<dim, Number> const &           pde_operator,
             bool const                                            nonlinear_operator,
             Map_DBC const &                                       dirichlet_bc,
             Map_DBC_ComponentMask const &                         dirichlet_bc_component_mask,
             double const                                          coarse_level_min_jacobian = 0.0,
             MultigridLevelInvalidJacobianTreatment const level_invalid_jacobian_treatment =
               MultigridLevelInvalidJacobianTreatment::SameAsFine,
             bool const print_level_info = false);

  /*
   * This function updates the multigrid preconditioner.
   */
  void
  update() final;

  /*
   * This function shifts the reference configuration of the multigrid operators by interpolating
   * `vector` and calling `NonLinearOperator::shift_reference_configuration()`. Hence, this is only
   * relevant for finite deformations, i.e., `large_deformation == true`.
   */
  void
  shift_reference_configuration(VectorType const & vector);

  /*
   * Interpolate `displacement` to all multigrid levels via the safeguarded
   * restriction routine and update the quadrature-point material stiffness
   * scaling on every level.
   */
  void
  update_material_stiffness_scaling(VectorType const & displacement);

  /*
   * Interpolate `displacement` to all multigrid levels as in
   * update_material_stiffness_scaling() and pull back the fiber directions of
   * the materials on every level, see
   * `NonLinearOperator::update_material_fiber_directions()`.
   */
  void
  update_material_fiber_directions(VectorType const & displacement);

  std::vector<LevelLinearizationReport> const &
  get_last_level_reports() const;

private:
  /*
   * Restricts `fine_vector` to all multigrid levels, applying the coarse-level
   * integration-point Jacobian safeguard and per-level GlobalQuasiNewton state
   * retention, and stores the resulting admissible level vectors in
   * `level_linearization_vectors` alongside `last_level_reports`.
   */
  void
  restrict_linearization_to_levels(VectorType const & fine_vector);

  void
  print_aggregated_level_report() const;

  void
  initialize_dof_handler_and_constraints(
    bool const                    operator_is_singular,
    unsigned int const            n_components,
    Map_DBC const &               dirichlet_bc,
    Map_DBC_ComponentMask const & dirichlet_bc_component_mask) final;

  void
  fill_matrix_free_data(MatrixFreeData<dim, MultigridNumber> & matrix_free_data,
                        unsigned int const                     level,
                        unsigned int const                     dealii_tria_level) final;

  std::shared_ptr<MGOperatorBase>
  initialize_operator(unsigned int const level,
                      bool const         use_matrix_based_operator_level,
                      bool const         assemble_matrix) final;

  std::shared_ptr<Portable::OperatorBase<MultigridNumber>>
  initialize_operator_device(unsigned int const level) final;

  /*
   * This function updates the multigrid operators for all levels
   */
  void
  update_operators();

  std::shared_ptr<PDEOperatorNonlinearMG>
  get_operator_nonlinear(unsigned int level);

  std::shared_ptr<PDEOperatorLinearMG>
  get_operator_linear(unsigned int level);

private:
  OperatorData<dim> data;

  ElasticityOperatorBase<dim, Number> const * pde_operator;

  // additional constraints without Dirichlet degrees of freedom
  dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<MultigridNumber>>>
    constraints_inhomogeneous;

  bool nonlinear;

  // see Parameters::multigrid_coarse_level_min_jacobian
  double coarse_level_min_jacobian;

  MultigridLevelInvalidJacobianTreatment level_invalid_jacobian_treatment;

  bool                       print_level_info;
  dealii::ConditionalOStream pcout;

  dealii::MGLevelObject<VectorTypeMG>   level_linearization_vectors;
  std::vector<LevelLinearizationReport> last_level_reports;

  // Dirichlet boundary conditions to rebuild the constraints in
  // shift_reference_configuration().
  Map_DBC               dirichlet_bc;
  Map_DBC_ComponentMask dirichlet_bc_component_mask;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_PRECONDITIONERS_MULTIGRID_PRECONDITIONER_H_ */
