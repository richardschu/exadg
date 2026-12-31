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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_PRECONDITIONERS_MULTIGRID_PRECONDITIONER_MOMENTUM_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_PRECONDITIONERS_MULTIGRID_PRECONDITIONER_MOMENTUM_H_

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/augmented_momentum_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/operators/multigrid_operator.h>
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_preconditioner_base.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim>
struct MomentumMultigridAugmentationData
{
  MomentumMultigridAugmentationData()
    : is_active(false),
      dof_handler_p(nullptr),
      n_q_points_1d_velocity(0),
      n_q_points_1d_pressure(0),
      gamma(0.0),
      use_variable_viscosity_weighting(false),
      transfer_correction(GradDivTransferCorrection::None),
      transfer_correction_iterations(2)
  {
  }

  bool                            is_active;
  dealii::DoFHandler<dim> const * dof_handler_p;
  unsigned int                    n_q_points_1d_velocity;
  unsigned int                    n_q_points_1d_pressure;
  double                          gamma;
  bool                            use_variable_viscosity_weighting;
  GradDivTransferCorrection       transfer_correction;
  unsigned int                    transfer_correction_iterations;

  InverseMassParameters       inverse_mass_parameters;
  DivergenceOperatorData<dim> divergence_data;
  GradientOperatorData<dim>   gradient_data;
};

template<int dim>
struct MomentumMultigridPenaltyData
{
  MomentumMultigridPenaltyData()
    : use_divergence_penalty(false),
      use_continuity_penalty(false),
      continuity_penalty_use_boundary_data(false)
  {
  }

  bool                                   use_divergence_penalty;
  bool                                   use_continuity_penalty;
  bool                                   continuity_penalty_use_boundary_data;
  Operators::DivergencePenaltyKernelData divergence_penalty_kernel_data;
  Operators::ContinuityPenaltyKernelData continuity_penalty_kernel_data;
};

/*
 * Multigrid preconditioner for momentum operator of the incompressible Navier-Stokes equations.
 */
template<int dim, typename Number>
class MultigridPreconditioner : public MultigridPreconditionerBase<dim, Number>
{
private:
  typedef MultigridPreconditionerBase<dim, Number> Base;

public:
  typedef typename Base::MultigridNumber MultigridNumber;

private:
  typedef MomentumOperator<dim, Number>                          PDEOperator;
  typedef MomentumOperator<dim, MultigridNumber>                 PDEOperatorMG;
  typedef MultigridOperatorBase<dim, MultigridNumber>            MGOperatorBase;
  typedef MultigridOperator<dim, MultigridNumber, PDEOperatorMG> MGOperator;

  typedef typename Base::Map_DBC               Map_DBC;
  typedef typename Base::Map_DBC_ComponentMask Map_DBC_ComponentMask;
  typedef typename Base::PeriodicFacePairs     PeriodicFacePairs;
  typedef typename Base::VectorType            VectorType;
  typedef typename Base::VectorTypeMG          VectorTypeMG;
  typedef typename Base::VectorTypeDevice      VectorTypeDevice;

public:
  MultigridPreconditioner(MPI_Comm const & comm);

  /*
   * grad_div_problem: grad-div term in the multigrid operators, independently
   * of the operator pde_operator.
   */
  void
  initialize(
    MultigridData const &                                 mg_data,
    std::shared_ptr<Grid<dim> const>                      grid,
    std::shared_ptr<MultigridMappings<dim, Number>> const multigrid_mappings,
    dealii::FiniteElement<dim> const &                    fe,
    PDEOperator const &                                   pde_operator,
    MultigridOperatorType const &                         mg_operator_type,
    bool const                                            grad_div_problem,
    bool const                                            mesh_is_moving,
    Map_DBC const &                                       dirichlet_bc,
    Map_DBC_ComponentMask const &                         dirichlet_bc_component_mask,
    MomentumMultigridAugmentationData<dim> const &        augmentation_data =
      MomentumMultigridAugmentationData<dim>(),
    MomentumMultigridPenaltyData<dim> const & penalty_data = MomentumMultigridPenaltyData<dim>());

  /*
   * Sets the velocity field used to evaluate the divergence and continuity
   * penalty parameters in update().
   */
  void
  set_penalty_velocity(VectorType const & velocity);

  /*
   * This function updates the multigrid preconditioner.
   */
  void
  update() final;

  /*
   * Prolongates a coarse vector from the (h_max - 1, coarse_degree) level to
   * the finest velocity level using the active multigrid transfer operator.
   */
  bool
  prolongate_from_2h_to_fine(VectorType & dst_fine, VectorType const & src_2h) const;

private:
  MultigridTransferBase<VectorTypeMG> const &
  get_multigrid_transfer() const final;

  void
  initialize_multigrid_algorithm() final;

  std::shared_ptr<MultigridTransferBase<VectorTypeDevice>>
  create_corrected_transfer_device(
    std::shared_ptr<MultigridTransferBase<VectorTypeDevice>> const & transfer,
    dealii::MGLevelObject<std::shared_ptr<Portable::OperatorBase<MultigridNumber>>> const &
                                                                                   operators,
    dealii::MGLevelObject<std::shared_ptr<SmootherBase<VectorTypeDevice>>> const & smoothers)
    const final;

  /*
   * Returns `transfer` with the correction of GradDivTransferCorrection, or a
   * null pointer if no level is corrected. `get_augmentation(level)` returns a
   * function that applies the augmentation, or an empty function if the level
   * has no augmentation.
   */
  template<typename Vector, typename Operators, typename Smoothers, typename GetAugmentation>
  std::shared_ptr<MultigridTransferBase<Vector>>
  create_corrected_transfer(std::shared_ptr<MultigridTransferBase<Vector>> const & transfer,
                            Operators const &                                      operators,
                            Smoothers const &                                      smoothers,
                            GetAugmentation const & get_augmentation) const;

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

  std::shared_ptr<PDEOperatorMG>
  get_operator(unsigned int level);

  MomentumOperatorData<dim> data;

  PDEOperator const * pde_operator;

  MultigridOperatorType mg_operator_type;

  bool mesh_is_moving;

  // scaling factor of the mass operator in the last update of the smoothers
  double scaling_factor_mass;

  MomentumMultigridAugmentationData<dim>                                augmentation_data;
  bool                                                                  use_reduced_coarse_pressure;
  dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>> dof_handlers_p;
  dealii::AffineConstraints<MultigridNumber>                            constraint_p_empty;

  bool       has_penalty_velocity;
  VectorType penalty_velocity;

  std::shared_ptr<MultigridTransferBase<VectorTypeMG>> corrected_transfer;
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_PRECONDITIONERS_MULTIGRID_PRECONDITIONER_MOMENTUM_H_ \
        */
