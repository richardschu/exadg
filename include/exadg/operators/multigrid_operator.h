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

#ifndef EXADG_OPERATORS_MULTIGRID_OPERATOR_H_
#define EXADG_OPERATORS_MULTIGRID_OPERATOR_H_

// ExaDG
#include <exadg/operators/multigrid_operator_base.h>

namespace ExaDG
{
template<int dim, typename Number, typename Operator>
class MultigridOperator : public MultigridOperatorBase<dim, Number>
{
public:
  typedef MultigridOperatorBase<dim, Number> Base;
  typedef typename Base::value_type          value_type;
  typedef typename Base::VectorType          VectorType;
  typedef typename Base::BlockVectorType     BlockVectorType;
  typedef typename Base::LocalVector         LocalVector;

  MultigridOperator(std::shared_ptr<Operator> op) : pde_operator(op)
  {
  }

  virtual ~MultigridOperator()
  {
  }

  std::shared_ptr<Operator>
  get_pde_operator() const
  {
    AssertThrow(pde_operator.get() != 0, dealii::ExcMessage("Invalid pointer"));

    return pde_operator;
  }

  dealii::AffineConstraints<typename Operator::value_type> const &
  get_affine_constraints() const final
  {
    return pde_operator->get_affine_constraints();
  }

  dealii::MatrixFree<dim, Number> const &
  get_matrix_free() const final
  {
    return pde_operator->get_matrix_free();
  }

  unsigned int
  get_dof_index() const final
  {
    return pde_operator->get_dof_index();
  }

  dealii::types::global_dof_index
  m() const final
  {
    return pde_operator->m();
  }

  dealii::types::global_dof_index
  n() const final
  {
    return pde_operator->n();
  }

  Number
  el(unsigned int const i, unsigned int const j) const final
  {
    return pde_operator->el(i, j);
  }

  void
  initialize_dof_vector(VectorType & vector) const final
  {
    pde_operator->initialize_dof_vector(vector);
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    pde_operator->vmult(dst, src);
  }

  void
  vmult(VectorType &                                                        dst,
        VectorType const &                                                  src,
        std::function<void(const unsigned int, const unsigned int)> const & before,
        std::function<void(const unsigned int, const unsigned int)> const & after) const final
  {
    pde_operator->vmult(dst, src, before, after);
  }

  void
  vmult_add(VectorType & dst, VectorType const & src) const final
  {
    pde_operator->vmult_add(dst, src);
  }

  void
  vmult_interface_down(VectorType & dst, VectorType const & src) const final
  {
    pde_operator->vmult_interface_down(dst, src);
  }

  void
  vmult_add_interface_up(VectorType & dst, VectorType const & src) const final
  {
    pde_operator->vmult_add_interface_up(dst, src);
  }

  void
  calculate_inverse_diagonal(VectorType & inverse_diagonal_entries) const final
  {
    pde_operator->calculate_inverse_diagonal(inverse_diagonal_entries);
  }

  void
  initialize_block_diagonal_preconditioner(bool const initialize) const final
  {
    pde_operator->initialize_block_diagonal_preconditioner(initialize);
  }

  void
  update_block_diagonal_preconditioner() const final
  {
    pde_operator->update_block_diagonal_preconditioner();
  }

  void
  apply_inverse_block_diagonal(VectorType & dst, VectorType const & src) const final
  {
    pde_operator->apply_inverse_block_diagonal(dst, src);
  }

  void
  compute_patch_matrices(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<float>> &                          patch_matrices) const final
  {
    pde_operator->compute_patch_matrices(patch_dof_indices, patch_matrices);
  }

  void
  compute_patch_matrices(
    std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
    std::vector<dealii::FullMatrix<double>> &                         patch_matrices) const final
  {
    pde_operator->compute_patch_matrices(patch_dof_indices, patch_matrices);
  }

  void
  apply_patch_operator(BlockVectorType &                         dst,
                       BlockVectorType const &                   src,
                       Schwarz::PatchLayout<dim, Number> const & layout) const final
  {
    pde_operator->apply_patch_operator(dst, src, layout);
  }

  std::vector<dealii::Tensor<1, dim>>
  get_transport_velocity_at_vertices() const final
  {
    return pde_operator->get_transport_velocity_at_vertices();
  }

  unsigned int
  get_patch_conflict_hops() const final
  {
    return pde_operator->get_patch_conflict_hops();
  }

  void
  setup_woodbury_patch_data(Schwarz::PatchLayout<dim, Number> const & layout,
                            Schwarz::WoodburyPatchSystem<dim> &       system,
                            bool const need_off_diagonal_faces) const final
  {
    pde_operator->setup_woodbury_patch_data(layout, system, need_off_diagonal_faces);
  }

  void
  update_woodbury_patch_data(Schwarz::PatchLayout<dim, Number> const & layout,
                             Schwarz::WoodburyPatchSystem<dim> &       system,
                             bool const need_off_diagonal_faces) const final
  {
    pde_operator->update_woodbury_patch_data(layout, system, need_off_diagonal_faces);
  }

  void
  compute_hdiv_condensed_data(Schwarz::HDivCondensedOperatorData<dim> & data) const final
  {
    pde_operator->compute_hdiv_condensed_data(data);
  }

  void
  compute_cell_quadratic_forms(unsigned int const               cell,
                               std::vector<LocalVector> const & vectors,
                               LocalVector &                    forms) const final
  {
    pde_operator->compute_cell_quadratic_forms(cell, vectors, forms);
  }

  void
  compute_inner_face_quadratic_forms(unsigned int const               face,
                                     std::vector<LocalVector> const & vectors_m,
                                     std::vector<LocalVector> const & vectors_p,
                                     LocalVector &                    forms) const final
  {
    pde_operator->compute_inner_face_quadratic_forms(face, vectors_m, vectors_p, forms);
  }

  void
  compute_boundary_face_quadratic_forms(unsigned int const               face,
                                        std::vector<LocalVector> const & vectors,
                                        LocalVector &                    forms) const final
  {
    pde_operator->compute_boundary_face_quadratic_forms(face, vectors, forms);
  }

#ifdef DEAL_II_WITH_TRILINOS
  void
  init_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix,
                     MPI_Comm const &                         mpi_comm) const final
  {
    pde_operator->init_system_matrix(system_matrix, mpi_comm);
  }

  void
  calculate_system_matrix(dealii::TrilinosWrappers::SparseMatrix & system_matrix) const final
  {
    pde_operator->calculate_system_matrix(system_matrix);
  }
#endif

#ifdef DEAL_II_WITH_PETSC
  void
  init_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix,
                     MPI_Comm const &                           mpi_comm) const final
  {
    pde_operator->init_system_matrix(system_matrix, mpi_comm);
  }

  void
  calculate_system_matrix(dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const final
  {
    pde_operator->calculate_system_matrix(system_matrix);
  }
#endif

  void
  get_constant_modes(std::vector<std::vector<bool>> &   constant_modes,
                     std::vector<std::vector<double>> & constant_modes_values) const final
  {
    pde_operator->get_constant_modes(constant_modes, constant_modes_values);
  }

private:
  std::shared_ptr<Operator> pde_operator;
};

} // namespace ExaDG

#endif /* EXADG_OPERATORS_MULTIGRID_OPERATOR_H_ */
