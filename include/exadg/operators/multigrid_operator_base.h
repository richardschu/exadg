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

#ifndef EXADG_OPERATORS_MULTIGRID_OPERATOR_BASE_H_
#define EXADG_OPERATORS_MULTIGRID_OPERATOR_BASE_H_

// deal.II
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_block_vector.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/petsc_sparse_matrix.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/matrix_free/matrix_free.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_layout.h>
#include <exadg/solvers_and_preconditioners/preconditioners/schwarz/patch_woodbury_data.h>

namespace ExaDG
{
namespace Schwarz
{
template<int dim>
struct HDivCondensedOperatorData;
}

template<int dim, typename Number>
class MultigridOperatorBase : public dealii::EnableObserverPointer
{
public:
  typedef Number                                                  value_type;
  typedef dealii::LinearAlgebra::distributed::Vector<Number>      VectorType;
  typedef dealii::LinearAlgebra::distributed::BlockVector<Number> BlockVectorType;
  typedef dealii::AlignedVector<dealii::VectorizedArray<Number>>  LocalVector;

  static unsigned int const dimension = dim;

  MultigridOperatorBase() : dealii::EnableObserverPointer()
  {
  }

  virtual ~MultigridOperatorBase()
  {
  }

  virtual dealii::AffineConstraints<Number> const &
  get_affine_constraints() const = 0;

  virtual dealii::MatrixFree<dim, Number> const &
  get_matrix_free() const = 0;

  virtual unsigned int
  get_dof_index() const = 0;

  virtual dealii::types::global_dof_index
  m() const = 0;

  virtual dealii::types::global_dof_index
  n() const = 0;

  virtual Number
  el(unsigned int const, unsigned int const) const = 0;

  virtual void
  initialize_dof_vector(VectorType & vector) const = 0;

  virtual void
  vmult(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  vmult(VectorType &       dst,
        VectorType const & src,
        std::function<void(const unsigned int, const unsigned int)> const &,
        std::function<void(const unsigned int, const unsigned int)> const &) const = 0;

  virtual void
  vmult_add(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  vmult_interface_down(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  vmult_add_interface_up(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  calculate_inverse_diagonal(VectorType & inverse_diagonal_entries) const = 0;

  virtual void
  initialize_block_diagonal_preconditioner(bool const initialize) const = 0;

  virtual void
  update_block_diagonal_preconditioner() const = 0;

  virtual void
  apply_inverse_block_diagonal(VectorType & dst, VectorType const & src) const = 0;

  virtual void
  compute_patch_matrices(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<float>> &                          patch_matrices) const = 0;

  virtual void
  compute_patch_matrices(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<double>> &                         patch_matrices) const = 0;

  virtual void
  apply_patch_operator(BlockVectorType &                         dst,
                       BlockVectorType const &                   src,
                       Schwarz::PatchLayout<dim, Number> const & layout) const = 0;

  virtual std::vector<dealii::Tensor<1, dim>>
  get_transport_velocity_at_vertices() const = 0;

  virtual unsigned int
  get_patch_conflict_hops() const = 0;

  virtual void
  setup_woodbury_patch_data(Schwarz::PatchLayout<dim, Number> const & layout,
                            Schwarz::WoodburyPatchSystem<dim> &       system,
                            bool const need_off_diagonal_faces) const = 0;

  virtual void
  update_woodbury_patch_data(Schwarz::PatchLayout<dim, Number> const & layout,
                             Schwarz::WoodburyPatchSystem<dim> &       system,
                             bool const need_off_diagonal_faces) const = 0;

  virtual void
  compute_hdiv_condensed_data(Schwarz::HDivCondensedOperatorData<dim> & data) const = 0;

  virtual void
  compute_cell_quadratic_forms(unsigned int const               cell,
                               std::vector<LocalVector> const & vectors,
                               LocalVector &                    forms) const = 0;

  virtual void
  compute_inner_face_quadratic_forms(unsigned int const               face,
                                     std::vector<LocalVector> const & vectors_m,
                                     std::vector<LocalVector> const & vectors_p,
                                     LocalVector &                    forms) const = 0;

  virtual void
  compute_boundary_face_quadratic_forms(unsigned int const               face,
                                        std::vector<LocalVector> const & vectors,
                                        LocalVector &                    forms) const = 0;

#ifdef DEAL_II_WITH_TRILINOS
  virtual void
  init_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix,
                     MPI_Comm const &                         mpi_comm) const = 0;

  virtual void
  calculate_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix) const = 0;
#endif

#ifdef DEAL_II_WITH_PETSC
  virtual void
  init_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix,
                     MPI_Comm const &                           mpi_comm) const = 0;

  virtual void
  calculate_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const = 0;
#endif

  virtual void
  get_constant_modes(std::vector<std::vector<bool>> &   constant_modes,
                     std::vector<std::vector<double>> & constant_modes_values) const = 0;
};

} // namespace ExaDG

#endif /* EXADG_OPERATORS_MULTIGRID_OPERATOR_BASE_H_ */
