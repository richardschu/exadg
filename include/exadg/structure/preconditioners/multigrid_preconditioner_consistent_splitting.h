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

#ifndef EXADG_STRUCTURE_PRECONDITIONERS_MULTIGRID_PRECONDITIONER_CONSISTENT_SPLITTING_H_
#define EXADG_STRUCTURE_PRECONDITIONERS_MULTIGRID_PRECONDITIONER_CONSISTENT_SPLITTING_H_

// C/C++
#include <array>

// ExaDG
#include <exadg/operators/multigrid_operator.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_preconditioner_base.h>
#include <exadg/structure/spatial_discretization/operators/consistent_splitting_operators.h>

namespace ExaDG
{
namespace Structure
{
/*
 * Geometric/polynomial multigrid preconditioner for the linearized momentum
 * step of the consistent splitting scheme. The level operators are the
 * matrix-free momentum tangents with coefficients evaluated from the point of
 * linearization u_lin, the extrapolated displacement u_star, and the
 * extrapolated pressure p^*, all restricted from the fine level by the
 * multigrid transfer. The pressure is carried as the first component of a
 * vector in the displacement space (exact on the fine level since
 * k_p <= k_u).
 */
template<int dim, typename Number>
class SplittingMomentumMultigrid : public MultigridPreconditionerBase<dim, Number>
{
private:
  typedef MultigridPreconditionerBase<dim, Number> Base;

public:
  typedef typename Base::MultigridNumber MultigridNumber;

  typedef SplittingMomentumOperator<dim, Number>                 PDEOperator;
  typedef SplittingMomentumOperator<dim, MultigridNumber>        PDEOperatorMG;
  typedef MultigridOperatorBase<dim, MultigridNumber>            MGOperatorBase;
  typedef MultigridOperator<dim, MultigridNumber, PDEOperatorMG> MGOperator;
  typedef typename Base::Map_DBC                                 Map_DBC;
  typedef typename Base::Map_DBC_ComponentMask                   Map_DBC_ComponentMask;
  typedef typename Base::VectorType                              VectorType;
  typedef typename Base::VectorTypeMG                            VectorTypeMG;

  SplittingMomentumMultigrid(MPI_Comm const & mpi_comm);

  void
  initialize(MultigridData const &                                 mg_data,
             std::shared_ptr<Grid<dim> const>                      grid,
             std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
             dealii::FiniteElement<dim> const &                    fe,
             PDEOperator const &                                   pde_operator,
             Map_DBC const &                                       dirichlet_bc,
             Map_DBC_ComponentMask const &                         dirichlet_bc_component_mask,
             std::set<dealii::types::boundary_id> const &          dirichlet_normal_bc);

  /*
   * Fine-level coefficient vectors in the numbering of the fine displacement
   * DoFHandler, read in update(). The vectors must stay alive.
   */
  void
  set_coefficient_vectors(VectorType const * u_lin,
                          VectorType const * u_star,
                          VectorType const * p_star_carrier);

  void
  update() final;

private:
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

  std::shared_ptr<PDEOperatorMG>
  get_operator(unsigned int const level);

  void
  restrict_to_levels(VectorType const & fine_vector, dealii::MGLevelObject<VectorTypeMG> & vectors);

  SplittingOperatorData<dim> data;

  PDEOperator const * pde_operator;

  dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<MultigridNumber>>>
    constraints_coefficients;

  VectorType const * u_lin;
  VectorType const * u_star;
  VectorType const * p_star_carrier;

  dealii::MGLevelObject<VectorTypeMG> level_u_lin;
  dealii::MGLevelObject<VectorTypeMG> level_u_star;
  dealii::MGLevelObject<VectorTypeMG> level_p_star;
};

/*
 * Geometric/polynomial multigrid preconditioner for the variable-metric
 * pressure Poisson operator. The configuration enters the level operators
 * through the displacement components, interpolated into the scalar pressure
 * space on the fine level and restricted by the multigrid transfer.
 */
template<int dim, typename Number>
class SplittingPressureMultigrid : public MultigridPreconditionerBase<dim, Number>
{
private:
  typedef MultigridPreconditionerBase<dim, Number> Base;

public:
  typedef typename Base::MultigridNumber MultigridNumber;

  typedef SplittingPressurePoissonOperator<dim, Number>          PDEOperator;
  typedef SplittingPressurePoissonOperator<dim, MultigridNumber> PDEOperatorMG;
  typedef MultigridOperatorBase<dim, MultigridNumber>            MGOperatorBase;
  typedef MultigridOperator<dim, MultigridNumber, PDEOperatorMG> MGOperator;
  typedef typename Base::Map_DBC                                 Map_DBC;
  typedef typename Base::Map_DBC_ComponentMask                   Map_DBC_ComponentMask;
  typedef typename Base::VectorType                              VectorType;
  typedef typename Base::VectorTypeMG                            VectorTypeMG;

  SplittingPressureMultigrid(MPI_Comm const & mpi_comm);

  void
  initialize(MultigridData const &                                 mg_data,
             std::shared_ptr<Grid<dim> const>                      grid,
             std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
             dealii::FiniteElement<dim> const &                    fe,
             PDEOperator const &                                   pde_operator,
             bool const                                            operator_is_singular,
             Map_DBC const &                                       dirichlet_bc);

  /*
   * Displacement components interpolated into the fine pressure space, in
   * the numbering of the fine pressure DoFHandler, read in update().
   */
  void
  set_coefficient_vectors(std::array<VectorType, dim> const * u_components);

  void
  update() final;

private:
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

  std::shared_ptr<PDEOperatorMG>
  get_operator(unsigned int const level);

  SplittingOperatorData<dim> data;

  PDEOperator const * pde_operator;

  dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<MultigridNumber>>>
    constraints_coefficients;

  std::array<VectorType, dim> const *                  u_components;
  std::array<dealii::MGLevelObject<VectorTypeMG>, dim> level_u_components;
};

} // namespace Structure
} // namespace ExaDG

#endif /* EXADG_STRUCTURE_PRECONDITIONERS_MULTIGRID_PRECONDITIONER_CONSISTENT_SPLITTING_H_ */
