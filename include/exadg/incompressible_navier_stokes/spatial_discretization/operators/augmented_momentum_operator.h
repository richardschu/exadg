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

#ifndef EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_AUGMENTED_MOMENTUM_OPERATOR_H_
#define EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_AUGMENTED_MOMENTUM_OPERATOR_H_

// deal.II
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/divergence_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/gradient_operator.h>
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/momentum_operator.h>
#include <exadg/operators/inverse_mass_operator.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim>
struct AugmentedMomentumOperatorData
{
  AugmentedMomentumOperatorData()
    : dof_index_pressure(1),
      quad_index_velocity(0),
      quad_index_pressure(0),
      gamma(0.0),
      use_variable_viscosity_weighting(false)
  {
  }

  unsigned int dof_index_pressure;
  unsigned int quad_index_velocity;
  unsigned int quad_index_pressure;

  double gamma;
  bool   use_variable_viscosity_weighting;

  InverseMassParameters       inverse_mass_parameters;
  DivergenceOperatorData<dim> divergence_data;
  GradientOperatorData<dim>   gradient_data;
};

/*
 * Momentum operator augmented by the exact augmented Lagrangian grad-div term
 *
 *   K_l = A_l + gamma B(V_l, Q_L)^T M_{p,L}^{-1} B(V_l, Q_L)
 *
 * on a p-multigrid level l (active fine mesh, discontinuous velocity V_l and
 * finest discontinuous pressure Q_L). For sparse matrix assembly (coarse direct
 * solver and assembled vertex patch matrices), the linearization-independent
 * augmented part B^T M_p^{-1} B is assembled once per locally owned pressure
 * cell Q as the local triple product B_Q^T M_Q^{-1} B_Q in the extended
 * two-face-hop sparsity pattern and cached without gamma.
 */
template<int dim, typename Number>
class AugmentedMomentumOperator : public MomentumOperator<dim, Number>
{
private:
  typedef MomentumOperator<dim, Number>              Base;
  typedef OperatorBase<dim, Number, dim>             OperatorBaseType;
  typedef typename OperatorBaseType::VectorType      VectorType;
  typedef typename OperatorBaseType::BlockVectorType BlockVectorType;
  typedef typename OperatorBaseType::LocalVector     LocalVector;

public:
  typedef Number value_type;

  AugmentedMomentumOperator();

  void
  initialize(dealii::MatrixFree<dim, Number> const &    matrix_free,
             dealii::AffineConstraints<Number> const &  affine_constraints,
             MomentumOperatorData<dim> const &          momentum_data,
             AugmentedMomentumOperatorData<dim> const & augmentation_data_in,
             dealii::Mapping<dim> const &               mapping);

  void
  update_after_grid_motion() final;

  void
  update_viscosity(VectorType const & velocity) const final;

  unsigned int
  get_patch_conflict_hops() const final
  {
    return 2;
  }

  void
  setup_woodbury_patch_data(Schwarz::PatchLayout<dim, Number> const & layout,
                            Schwarz::WoodburyPatchSystem<dim> &       system,
                            bool const need_off_diagonal_faces) const final;

  void
  update_woodbury_patch_data(Schwarz::PatchLayout<dim, Number> const & layout,
                             Schwarz::WoodburyPatchSystem<dim> &       system,
                             bool const need_off_diagonal_faces) const final;

  /*
   * Data of the augmentation used by the operator on the device
   */
  AugmentedMomentumOperatorData<dim> const &
  get_augmentation_data() const
  {
    return augmentation_data;
  }

  /*
   * Number of mesh movements, to detect that the blocks of B have changed
   */
  unsigned int
  get_geometry_version() const
  {
    return geometry_version;
  }

  /*
   * Calls function(Q, c, B_Qc) for all blocks of B that belong to the pressure
   * of a locally owned cell Q and the velocity of a cell c, where the columns
   * have the order of the degrees of freedom of the finite element.
   */
  void
  for_each_divergence_block(
    std::function<void(typename dealii::DoFHandler<dim>::active_cell_iterator const &,
                       typename dealii::DoFHandler<dim>::active_cell_iterator const &,
                       dealii::FullMatrix<double> const &)> const & function) const;

  /*
   * Calls function(Q, M_Q^{-1}) for all locally owned cells Q.
   */
  void
  for_each_inverse_mass_matrix(
    std::function<void(typename dealii::DoFHandler<dim>::active_cell_iterator const &,
                       dealii::FullMatrix<double> const &)> const & function) const;

  void
  apply(VectorType & dst, VectorType const & src) const final;

  void
  apply_add(VectorType & dst, VectorType const & src) const final;

  void
  apply_augmentation(VectorType &       dst,
                     VectorType const & src,
                     Number const       scale = Number(1.0)) const;

  void
  apply_before_after(
    VectorType &                                                        dst,
    VectorType const &                                                  src,
    std::function<void(const unsigned int, const unsigned int)> const & before,
    std::function<void(const unsigned int, const unsigned int)> const & after) const final;

  void
  add_diagonal(VectorType & diagonal) const final;

  void
  initialize_block_diagonal_preconditioner(bool const initialize) const final;

  void
  update_block_diagonal_preconditioner() const final;

  void
  apply_inverse_block_diagonal(VectorType & dst, VectorType const & src) const final;

  void
  apply_patch_operator(BlockVectorType &                         dst,
                       BlockVectorType const &                   src,
                       Schwarz::PatchLayout<dim, Number> const & layout) const final;

  void
  compute_cell_quadratic_forms(unsigned int const               cell,
                               std::vector<LocalVector> const & vectors,
                               LocalVector &                    forms) const final;

  void
  compute_inner_face_quadratic_forms(unsigned int const               face,
                                     std::vector<LocalVector> const & vectors_m,
                                     std::vector<LocalVector> const & vectors_p,
                                     LocalVector &                    forms) const final;

  void
  compute_boundary_face_quadratic_forms(unsigned int const               face,
                                        std::vector<LocalVector> const & vectors,
                                        LocalVector &                    forms) const final;

#ifdef DEAL_II_WITH_TRILINOS
  void
  init_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix,
                     MPI_Comm const &                         mpi_comm) const final;

  void
  calculate_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix) const final;
#endif

#ifdef DEAL_II_WITH_PETSC
  void
  init_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix,
                     MPI_Comm const &                           mpi_comm) const final;

  void
  calculate_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const final;
#endif

  void
  compute_patch_matrices(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<float>> &                          patch_matrices) const final;

  void
  compute_patch_matrices(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<double>> &                         patch_matrices) const final;

protected:
  void
  add_additional_sparsity(dealii::DynamicSparsityPattern & dsp) const final;

private:
  void
  add_augmentation(VectorType & dst, VectorType const & src) const;

  void
  compute_local_inverse_mass_only(std::vector<bool> &                       cell_valid,
                                  std::vector<dealii::FullMatrix<double>> & M_inv) const;

  void
  compute_local_divergence_only(
    std::vector<bool> &                                                             cell_valid,
    std::vector<std::vector<std::pair<unsigned int, dealii::FullMatrix<double>>>> & B_Q) const;

  void
  compute_local_divergence_and_inverse_mass(
    std::vector<bool> &                                                             cell_valid,
    std::vector<dealii::FullMatrix<double>> &                                       M_inv,
    std::vector<std::vector<std::pair<unsigned int, dealii::FullMatrix<double>>>> & B_Q) const;

  void
  refresh_woodbury_b_hat_from_cache(Schwarz::WoodburyPatchSystem<dim> &             system,
                                    std::vector<bool> const &                       cell_valid,
                                    std::vector<dealii::FullMatrix<double>> const & M_inv) const;

  template<typename SparseMatrix>
  void
  assemble_augmented_matrix(SparseMatrix &                   matrix,
                            dealii::DynamicSparsityPattern & dsp,
                            MPI_Comm const &                 mpi_comm) const;

#ifdef DEAL_II_WITH_TRILINOS
  void
  ensure_augmented_matrix_initialized() const;

  template<typename PatchNumber>
  void
  compute_patch_matrices_cached(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<PatchNumber>> &                    patch_matrices) const;
#endif

#ifdef DEAL_II_WITH_PETSC
  void
  ensure_petsc_augmented_matrix_initialized() const;
#endif

  AugmentedMomentumOperatorData<dim> augmentation_data;

  unsigned int geometry_version = 0;

  DivergenceOperator<dim, Number>             divergence_operator;
  GradientOperator<dim, Number>               gradient_operator;
  mutable InverseMassOperator<dim, 1, Number> inverse_mass_pressure;

  mutable VectorType tmp_pressure, tmp_pressure_2, tmp_velocity;

#ifdef DEAL_II_WITH_TRILINOS
  mutable bool                                   augmented_matrix_initialized;
  mutable dealii::DynamicSparsityPattern         augmented_dsp;
  mutable dealii::TrilinosWrappers::SparseMatrix augmented_matrix;
#endif

#ifdef DEAL_II_WITH_PETSC
  mutable bool                                     petsc_augmented_matrix_initialized;
  mutable dealii::DynamicSparsityPattern           petsc_augmented_dsp;
  mutable dealii::PETScWrappers::MPI::SparseMatrix petsc_augmented_matrix;
#endif
};

} // namespace IncNS
} // namespace ExaDG

#endif /* EXADG_INCOMPRESSIBLE_NAVIER_STOKES_SPATIAL_DISCRETIZATION_OPERATORS_AUGMENTED_MOMENTUM_OPERATOR_H_ \
        */
