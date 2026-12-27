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

#ifndef EXADG_OPERATORS_OPERATOR_BASE_TEMPLATES_H_
#define EXADG_OPERATORS_OPERATOR_BASE_TEMPLATES_H_

// C/C++
#include <boost/serialization/array.hpp>
#include <boost/serialization/utility.hpp>
#include <boost/serialization/vector.hpp>

// deal.II
#include <deal.II/base/mpi.h>
#include <deal.II/base/mpi.templates.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_poly_tensor.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/grid/cell_id.h>
#include <deal.II/lac/sparse_matrix_tools.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/matrix_free/tools.h>
#include <deal.II/multigrid/mg_tools.h>

// ExaDG
#include <exadg/matrix_free/cell_diagonal.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/operators/operator_base.h>
#include <exadg/solvers_and_preconditioners/utilities/block_jacobi_matrices.h>
#include <exadg/solvers_and_preconditioners/utilities/invert_diagonal.h>
#include <exadg/solvers_and_preconditioners/utilities/linear_algebra_utilities.h>
#include <exadg/solvers_and_preconditioners/utilities/verify_calculation_of_diagonal.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
template<int dim, typename Number, int n_components>
OperatorBase<dim, Number, n_components>::OperatorBase()
  : dealii::EnableObserverPointer(),
    matrix_free(),
    time(0.0),
    is_mg(false),
    is_dg(true),
    data(OperatorBaseData()),
    level(dealii::numbers::invalid_unsigned_int),
    n_mpi_processes(0),
    system_matrix_based_been_initialized(false)
{
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::reinit(
  dealii::MatrixFree<dim, Number> const &   matrix_free,
  dealii::AffineConstraints<Number> const & constraints,
  OperatorBaseData const &                  data)
{
  // Release any cached elementwise solvers/integrators and matrix-based state
  // before rebinding `matrix_free`.
  elementwise_solver.reset();
  elementwise_preconditioner.reset();
  elementwise_operator.reset();
  matrices.clear();
  system_matrix_based_been_initialized = false;

  // reinit data structures
  this->matrix_free.reset(matrix_free);
  this->constraint.reset(constraints);
  this->constraint_double.copy_from(*constraint);
  this->data = data;

  // check if DG or CG
  // An approximation can have degrees of freedom on vertices, edges, quads and
  // hexes. A vertex degree of freedom means that the degree of freedom is
  // the same on all cells that are adjacent to this vertex. A face degree of
  // freedom means that the two cells adjacent to that face see the same degree
  // of freedom. A DG element does not share any degrees of freedom over a
  // vertex but has all of them in the last item, i.e., quads in 2D and hexes
  // in 3D, and thus necessarily has dofs_per_vertex=0
  is_dg = (this->matrix_free->get_dof_handler(this->data.dof_index).get_fe().dofs_per_vertex == 0);

  // set multigrid level
  this->level = this->matrix_free->get_mg_level();

  // The default value is is_mg = false and this variable is set to true in case
  // the operator is applied in multigrid algorithm. By convention, the default
  // argument dealii::numbers::invalid_unsigned_int corresponds to the default
  // value is_mg = false
  this->is_mg = (this->level != dealii::numbers::invalid_unsigned_int);

  // initialize n_mpi_proceses
  dealii::DoFHandler<dim> const & dof_handler =
    this->matrix_free->get_dof_handler(this->data.dof_index);

  n_mpi_processes = dealii::Utilities::MPI::n_mpi_processes(dof_handler.get_mpi_communicator());
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::set_time(double const t) const
{
  this->time = t;
}

template<int dim, typename Number, int n_components>
double
OperatorBase<dim, Number, n_components>::get_time() const
{
  return time;
}

template<int dim, typename Number, int n_components>
unsigned int
OperatorBase<dim, Number, n_components>::get_level() const
{
  return level;
}

template<int dim, typename Number, int n_components>
dealii::AffineConstraints<Number> const &
OperatorBase<dim, Number, n_components>::get_affine_constraints() const
{
  return *constraint;
}

template<int dim, typename Number, int n_components>
dealii::MatrixFree<dim, Number> const &
OperatorBase<dim, Number, n_components>::get_matrix_free() const
{
  return *this->matrix_free;
}

template<int dim, typename Number, int n_components>
unsigned int
OperatorBase<dim, Number, n_components>::get_dof_index() const
{
  return this->data.dof_index;
}

template<int dim, typename Number, int n_components>
unsigned int
OperatorBase<dim, Number, n_components>::get_dof_index_inhomogeneous() const
{
  AssertThrow(data.dof_index_inhomogeneous != dealii::numbers::invalid_unsigned_int,
              dealii::ExcMessage("dof_index_inhomogeneous is uninitialized."));
  return this->data.dof_index_inhomogeneous;
}

template<int dim, typename Number, int n_components>
unsigned int
OperatorBase<dim, Number, n_components>::get_quad_index() const
{
  return this->data.quad_index;
}

template<int dim, typename Number, int n_components>
bool
OperatorBase<dim, Number, n_components>::operator_is_singular() const
{
  return this->data.operator_is_singular;
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::vmult(VectorType & dst, VectorType const & src) const
{
  ProfilerScope const scope("Operator (CPU)");

  if(this->data.use_matrix_based_operator_level)
  {
    this->apply_matrix_based(dst, src);
  }
  else
  {
    this->apply(dst, src);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::vmult(
  VectorType &                                                        dst,
  VectorType const &                                                  src,
  std::function<void(const unsigned int, const unsigned int)> const & before,
  std::function<void(const unsigned int, const unsigned int)> const & after) const
{
  ProfilerScope const scope("Operator (CPU)");

  if(not this->data.use_matrix_based_operator_level)
  {
    this->apply_before_after(dst, src, before, after);
  }
  else
  {
    // Execute `before` and `after` on all locally owned indices around the
    // matrix-based operator evaluation.
    dealii::DoFHandler<dim> const & dof_handler =
      this->matrix_free->get_dof_handler(this->data.dof_index);
    dealii::IndexSet const & owned_dofs =
      is_mg ? dof_handler.locally_owned_mg_dofs(this->level) : dof_handler.locally_owned_dofs();
    unsigned int n_elements = owned_dofs.n_elements();
    if(n_elements > 0)
    {
      before(0, n_elements);
    }

    this->apply_matrix_based(dst, src);

    if(n_elements > 0)
    {
      after(0, n_elements);
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::vmult_add(VectorType & dst, VectorType const & src) const
{
  if(this->data.use_matrix_based_operator_level)
  {
    this->apply_matrix_based_add(dst, src);
  }
  else
  {
    this->apply_add(dst, src);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::vmult_interface_down(VectorType &       dst,
                                                              VectorType const & src) const
{
  vmult(dst, src);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::vmult_add_interface_up(VectorType &       dst,
                                                                VectorType const & src) const
{
  vmult_add(dst, src);
}

template<int dim, typename Number, int n_components>
dealii::types::global_dof_index
OperatorBase<dim, Number, n_components>::m() const
{
  return n();
}

template<int dim, typename Number, int n_components>
dealii::types::global_dof_index
OperatorBase<dim, Number, n_components>::n() const
{
  unsigned int dof_index = get_dof_index();

  return this->matrix_free->get_vector_partitioner(dof_index)->size();
}

template<int dim, typename Number, int n_components>
Number
OperatorBase<dim, Number, n_components>::el(unsigned int const, unsigned int const) const
{
  AssertThrow(false, dealii::ExcMessage("Matrix-free does not allow for entry access"));
  return Number();
}

template<int dim, typename Number, int n_components>
bool
OperatorBase<dim, Number, n_components>::is_empty_locally() const
{
  return (this->matrix_free->n_cell_batches() == 0);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::initialize_dof_vector(VectorType & vector) const
{
  this->matrix_free->initialize_dof_vector(vector, this->data.dof_index);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::set_constrained_dofs_to_zero(VectorType & vector) const
{
  for(unsigned int const constrained_index :
      matrix_free->get_constrained_dofs(this->data.dof_index))
  {
    vector.local_element(constrained_index) = 0.0;
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::calculate_inverse_diagonal(VectorType & diagonal) const
{
  this->calculate_diagonal(diagonal);

  if constexpr(false)
  {
    verify_calculation_of_diagonal(
      *this, diagonal, matrix_free->get_dof_handler(this->data.dof_index).get_mpi_communicator());
  }

  invert_diagonal(diagonal);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::apply(VectorType & dst, VectorType const & src) const
{
  if(evaluate_face_integrals())
  {
    if(is_dg)
    {
      matrix_free->loop(&This::cell_loop,
                        &This::face_loop,
                        &This::boundary_face_loop_hom_operator,
                        this,
                        dst,
                        src,
                        true /* zero_dst_vector */,
                        this->get_data_access_on_faces(integrator_flags.face_integrate),
                        this->get_data_access_on_faces(integrator_flags.face_evaluate));
    }
    else
    {
      // Compute matrix-vector product. Constrained degrees of freedom in the src-vector will not be
      // used. The function `read_dof_values()` (or `gather_evaluate()`) uses the homogeneous
      // boundary data passed to `MatrixFree` via `AffineConstraints` with the standard `dof_index`.
      matrix_free->loop(&This::cell_loop,
                        &This::face_loop_empty,
                        &This::boundary_face_loop_hom_operator,
                        this,
                        dst,
                        src,
                        true /* zero_dst_vector */,
                        dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                        dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
    }
  }
  else
  {
    matrix_free->cell_loop(&This::cell_loop, this, dst, src, true /* zero_dst_vector */);
  }

  if(not is_dg)
  {
    // Constrained degrees of freedom are not removed from the system of equations. Instead, we set
    // the diagonal entries of the matrix to 1 for these constrained degrees of freedom. This means
    // that we need to copy the constrained values to the `dst` vector.
    for(unsigned int const constrained_index :
        matrix_free->get_constrained_dofs(this->data.dof_index))
    {
      dst.local_element(constrained_index) = src.local_element(constrained_index);
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::apply_before_after(
  VectorType &                                                        dst,
  VectorType const &                                                  src,
  std::function<void(const unsigned int, const unsigned int)> const & before,
  std::function<void(const unsigned int, const unsigned int)> const & after) const
{
  // Constrained degrees of freedom are treated as in apply().
  auto const copy_constrained_and_after = copy_constrained_entries_before(
    after, matrix_free->get_constrained_dofs(this->data.dof_index), dst, src);

  if(evaluate_face_integrals())
  {
    matrix_free->loop(&This::cell_loop,
                      is_dg ? &This::face_loop : &This::face_loop_empty,
                      &This::boundary_face_loop_hom_operator,
                      this,
                      dst,
                      src,
                      before,
                      copy_constrained_and_after,
                      this->data.dof_index,
                      this->get_data_access_on_faces(integrator_flags.face_integrate),
                      this->get_data_access_on_faces(integrator_flags.face_evaluate));
  }
  else
  {
    matrix_free->cell_loop(&This::cell_loop,
                           this,
                           dst,
                           src,
                           before,
                           copy_constrained_and_after,
                           this->data.dof_index);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::apply_add(VectorType & dst, VectorType const & src) const
{
  if(evaluate_face_integrals())
  {
    if(is_dg)
    {
      matrix_free->loop(&This::cell_loop,
                        &This::face_loop,
                        &This::boundary_face_loop_hom_operator,
                        this,
                        dst,
                        src,
                        false /* zero_dst_vector */,
                        this->get_data_access_on_faces(integrator_flags.face_integrate),
                        this->get_data_access_on_faces(integrator_flags.face_evaluate));
    }
    else
    {
      // Compute matrix-vector product. Constrained degrees of freedom in the `src`-vector will not
      // be used. The function `read_dof_values()` (or `gather_evaluate()`) uses the homogeneous
      // boundary data passed to `MatrixFree` via `AffineConstraints` with the standard `dof_index`.
      matrix_free->loop(&This::cell_loop,
                        &This::face_loop_empty,
                        &This::boundary_face_loop_hom_operator,
                        this,
                        dst,
                        src,
                        false /* zero_dst_vector */,
                        dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                        dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
    }
  }
  else
  {
    // See function `apply()` for additional comments. Note that `dealii::MatrixFree` will not touch
    // constrained degrees of freedom in the `dst` vector.
    matrix_free->cell_loop(&This::cell_loop, this, dst, src);
  }

  if(not is_dg)
  {
    // Constrained degrees of freedom are not removed from the system of equations. Instead, we set
    // the diagonal entries of the matrix to 1 for these constrained degrees of freedom. This means
    // that we need to copy the constrained values to the `dst` vector.
    for(unsigned int const constrained_index :
        matrix_free->get_constrained_dofs(this->data.dof_index))
    {
      dst.local_element(constrained_index) += src.local_element(constrained_index);
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::assemble_matrix_if_matrix_based() const
{
  if(this->data.use_matrix_based_operator_level)
  {
    // initialize matrix
    if(not(system_matrix_based_been_initialized))
    {
      dealii::DoFHandler<dim> const & dof_handler =
        this->matrix_free->get_dof_handler(this->data.dof_index);

      if(this->data.sparse_matrix_type == SparseMatrixType::Trilinos)
      {
#ifdef DEAL_II_WITH_TRILINOS
        init_system_matrix(system_matrix_trilinos, dof_handler.get_mpi_communicator());
#else
        AssertThrow(
          false,
          dealii::ExcMessage(
            "Make sure that DEAL_II_WITH_TRILINOS is activated if you want to use SparseMatrixType::Trilinos."));
#endif
      }
      else if(this->data.sparse_matrix_type == SparseMatrixType::PETSc)
      {
#ifdef DEAL_II_WITH_PETSC
        init_system_matrix(system_matrix_petsc, dof_handler.get_mpi_communicator());
#else
        AssertThrow(
          false,
          dealii::ExcMessage(
            "Make sure that DEAL_II_WITH_PETSC is activated if you want to use SparseMatrixType::PETSc."));
#endif
      }
      else
      {
        AssertThrow(false, dealii::ExcMessage("not implemented."));
      }

      system_matrix_based_been_initialized = true;
    }

    // calculate matrix
    if(this->data.sparse_matrix_type == SparseMatrixType::Trilinos)
    {
#ifdef DEAL_II_WITH_TRILINOS
      system_matrix_trilinos *= 0.0;
      calculate_system_matrix(system_matrix_trilinos);
#else
      AssertThrow(
        false,
        dealii::ExcMessage(
          "Make sure that DEAL_II_WITH_TRILINOS is activated if you want to use SparseMatrixType::Trilinos."));
#endif
    }
    else if(this->data.sparse_matrix_type == SparseMatrixType::PETSc)
    {
#ifdef DEAL_II_WITH_PETSC
      system_matrix_petsc *= 0.0;
      calculate_system_matrix(system_matrix_petsc);

      if(system_matrix_petsc.m() > 0)
      {
        // get vector partitioner
        dealii::LinearAlgebra::distributed::Vector<Number> vector;
        initialize_dof_vector(vector);
        VecCreateMPI(system_matrix_petsc.get_mpi_communicator(),
                     vector.get_partitioner()->locally_owned_size(),
                     PETSC_DETERMINE,
                     &petsc_vector_dst);
        VecCreateMPI(system_matrix_petsc.get_mpi_communicator(),
                     vector.get_partitioner()->locally_owned_size(),
                     PETSC_DETERMINE,
                     &petsc_vector_src);
      }
#else
      AssertThrow(
        false,
        dealii::ExcMessage(
          "Make sure that DEAL_II_WITH_PETSC is activated if you want to use SparseMatrixType::PETSc."));
#endif
    }
    else
    {
      AssertThrow(false, dealii::ExcMessage("not implemented."));
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::apply_matrix_based(VectorType &       dst,
                                                            VectorType const & src) const
{
  if(this->data.sparse_matrix_type == SparseMatrixType::Trilinos)
  {
#ifdef DEAL_II_WITH_TRILINOS
    apply_function_in_double_precision(
      dst,
      src,
      [&](dealii::LinearAlgebra::distributed::Vector<double> &       dst_double,
          dealii::LinearAlgebra::distributed::Vector<double> const & src_double) {
        system_matrix_trilinos.vmult(dst_double, src_double);
      });
#else
    AssertThrow(
      false,
      dealii::ExcMessage(
        "Make sure that DEAL_II_WITH_TRILINOS is activated if you want to use SparseMatrixType::Trilinos."));
#endif
  }
  else if(this->data.sparse_matrix_type == SparseMatrixType::PETSc)
  {
#ifdef DEAL_II_WITH_PETSC
    if(system_matrix_petsc.m() > 0)
    {
      apply_petsc_operation(dst,
                            src,
                            petsc_vector_dst,
                            petsc_vector_src,
                            [&](dealii::PETScWrappers::VectorBase &       petsc_dst,
                                dealii::PETScWrappers::VectorBase const & petsc_src) {
                              system_matrix_petsc.vmult(petsc_dst, petsc_src);
                            });
    }
#else
    AssertThrow(
      false,
      dealii::ExcMessage(
        "Make sure that DEAL_II_WITH_PETSC is activated if you want to use SparseMatrixType::PETSc."));
#endif
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("not implemented."));
  }

  if(not is_dg)
  {
    // Constrained degree of freedom are not removed from the system of equations.
    // Instead, we set the diagonal entries of the matrix to 1 for these constrained
    // degrees of freedom. This means that we simply copy the constrained values to the
    // dst vector.
    for(unsigned int const constrained_index :
        matrix_free->get_constrained_dofs(this->data.dof_index))
    {
      dst.local_element(constrained_index) = src.local_element(constrained_index);
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::apply_matrix_based_add(VectorType &       dst,
                                                                VectorType const & src) const
{
  VectorType tmp;
  tmp.reinit(dst, false);

  apply_matrix_based(tmp, src);

  dst += tmp;
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::rhs(VectorType & rhs) const
{
  rhs = 0;
  this->rhs_add(rhs);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::rhs_add(VectorType & rhs) const
{
  if(is_dg)
  {
    if(evaluate_face_integrals())
    {
      VectorType tmp;
      tmp.reinit(rhs, false);

      matrix_free->loop(&This::cell_loop_empty,
                        &This::face_loop_empty,
                        &This::boundary_face_loop_inhom_operator,
                        this,
                        tmp,
                        tmp,
                        false /* zero_dst_vector */,
                        dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                        dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);

      // multiply by -1.0 since the boundary face integrals have to be shifted to the right-hand
      // side
      rhs.add(-1.0, tmp);
    }
  }
  else
  {
    VectorType src_tmp, dst_tmp;
    src_tmp.reinit(rhs, false);
    dst_tmp.reinit(rhs, false);

    // Set constrained degrees of freedom according to inhomogeneous Dirichlet boundary conditions,
    // hanging node and periodicity constraints. The rest of the vector remains unchanged.
    set_inhomogeneous_constrained_values(src_tmp);

    // Since src_tmp = 0 apart from inhomogeneous boundary data, the function evaluate_add() only
    // computes the inhomogeneous part of the operator.
    this->evaluate_add(dst_tmp, src_tmp);
    // Minus sign since we compute the contribution to the right-hand side.
    rhs -= dst_tmp;
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::evaluate(VectorType & dst, VectorType const & src) const
{
  ProfilerScope const scope("Operator (CPU)");

  dst = 0;
  evaluate_add(dst, src);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::evaluate_add(VectorType &       dst,
                                                      VectorType const & src) const
{
  if(is_dg)
  {
    if(evaluate_face_integrals())
    {
      matrix_free->loop(&This::cell_loop,
                        &This::face_loop,
                        &This::boundary_face_loop_full_operator,
                        this,
                        dst,
                        src,
                        false /* zero_dst_vector */,
                        this->get_data_access_on_faces(integrator_flags.face_integrate),
                        this->get_data_access_on_faces(integrator_flags.face_evaluate));
    }
    else
    {
      matrix_free->cell_loop(&This::cell_loop, this, dst, src);
    }
  }
  else
  {
    AssertThrow(data.dof_index_inhomogeneous != dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("dof_index_inhomogeneous is uninitialized."));

    // Perform matrix-vector product using a src-vector which contains inhomogeneous Dirichlet
    // values to obtain the hom+inhom action of the operator.
    if(evaluate_face_integrals())
    {
      matrix_free->loop(&This::cell_loop_full_operator,
                        &This::face_loop_empty,
                        &This::boundary_face_loop_inhom_operator,
                        this,
                        dst,
                        src,
                        false /* zero_dst_vector */,
                        dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none,
                        dealii::MatrixFree<dim, Number>::DataAccessOnFaces::none);
    }
    else
    {
      matrix_free->cell_loop(&This::cell_loop_full_operator, this, dst, src);
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::calculate_diagonal(VectorType & diagonal) const
{
  if(diagonal.size() == 0)
    this->initialize_dof_vector(diagonal);
  diagonal = 0;
  add_diagonal(diagonal);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::add_diagonal(VectorType & diagonal) const
{
  // compute diagonal
  if(not is_dg)
  {
    add_diagonal_continuous(*matrix_free, diagonal);
  }
  else if(evaluate_face_integrals())
  {
    if(data.use_cell_based_face_loops)
    {
      matrix_free->cell_loop(&This::cell_based_loop_diagonal, this, diagonal, diagonal);
    }
    else
    {
      dealii::MatrixFreeTools::compute_diagonal(*matrix_free,
                                                diagonal,
                                                &This::cell_compute_matrix,
                                                &This::face_compute_matrix,
                                                &This::boundary_face_compute_matrix,
                                                this,
                                                data.dof_index,
                                                data.quad_index);
    }
  }
  else
  {
    dealii::MatrixFreeTools::compute_diagonal(
      *matrix_free, diagonal, &This::cell_compute_matrix, this, data.dof_index, data.quad_index);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::add_diagonal_continuous(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            diagonal) const
{
  // Constraints with entries, e.g., of hanging nodes, couple the degrees of freedom of a cell.
  auto const & lines = constraint->get_lines();
  bool const   use_sum_factorization =
    not matrix_free.get_dof_handler(data.dof_index).has_hp_capabilities() and
    CellDiagonal<dim, n_components, Number>::is_supported(
      matrix_free.get_shape_info(data.dof_index, data.quad_index),
      integrator_flags.cell_evaluate,
      integrator_flags.cell_integrate) and
    std::none_of(lines.begin(), lines.end(), [](auto const & line) {
      return not line.entries.empty();
    });

  // All processes have to use the same loops.
  std::function<void(IntegratorCell &)> cell_operation;
  if(dealii::Utilities::MPI::min(static_cast<unsigned int>(use_sum_factorization),
                                 diagonal.get_mpi_communicator()) == 1)
  {
    VectorType src_dummy;
    matrix_free.cell_loop(&This::cell_loop_diagonal, this, diagonal, src_dummy);

    if(not evaluate_face_integrals())
      return;
  }
  else
  {
    cell_operation = [&](IntegratorCell & integrator) { cell_compute_matrix(integrator); };
  }

  std::function<void(IntegratorFace &)> boundary_face_operation;
  if(evaluate_face_integrals())
    boundary_face_operation = [&](IntegratorFace & integrator) {
      boundary_face_compute_matrix(integrator);
    };

  dealii::MatrixFreeTools::
    compute_diagonal<dim, -1, 0, n_components, Number, dealii::VectorizedArray<Number>>(
      matrix_free,
      diagonal,
      cell_operation,
      {} /* no integrals over interior faces */,
      boundary_face_operation,
      data.dof_index,
      data.quad_index);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::cell_loop_diagonal(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &,
  Range const & range) const
{
  IntegratorCell integrator(matrix_free, range, data.dof_index, data.quad_index);

  CellDiagonal<dim, n_components, Number> cell_diagonal(integrator.get_shape_info(),
                                                        integrator_flags.cell_evaluate);

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    this->reinit_cell(integrator, cell);

    cell_diagonal.compute(integrator, [&](IntegratorCell & phi) { this->do_cell_integral(phi); });

    integrator.distribute_local_to_global(dst);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::resize_block_diagonal_matrices(
  std::vector<LAPACKMatrix> & matrices,
  unsigned int const          n_cell_batches) const
{
  matrices.reserve(n_cell_batches * vectorization_length);
  for(unsigned int c = matrices.size(); c < n_cell_batches * vectorization_length; ++c)
  {
    unsigned int const batch = c / vectorization_length;
    unsigned int const fe_index =
      matrix_free->get_cell_active_fe_index(Range(batch, batch + 1), this->data.dof_index);
    unsigned int const dofs =
      matrix_free->get_shape_info(this->data.dof_index, 0, 0, fe_index).dofs_per_component_on_cell *
      n_components;
    matrices.emplace_back(dofs, dofs);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::add_block_diagonal_matrices(
  std::vector<LAPACKMatrix> & matrices) const
{
  AssertThrow(is_dg, dealii::ExcMessage("Block Jacobi only implemented for DG!"));

  if(evaluate_face_integrals())
  {
    if(data.use_cell_based_face_loops)
    {
      matrix_free->cell_loop(&This::cell_based_loop_block_diagonal, this, matrices, matrices);
    }
    else
    {
      unsigned int const n_owned_padded = matrix_free->n_cell_batches() * vectorization_length;
      unsigned int const n_total_padded =
        (matrix_free->n_cell_batches() + matrix_free->n_ghost_cell_batches()) *
        vectorization_length;

      // the matrices of owned cells are already initialized
      resize_block_diagonal_matrices(matrices, n_total_padded / vectorization_length);
      for(unsigned int c = n_owned_padded; c < n_total_padded; ++c)
        matrices[c] = 0;

      matrix_free->loop(&This::cell_loop_block_diagonal,
                        &This::face_loop_block_diagonal,
                        &This::boundary_face_loop_block_diagonal,
                        this,
                        matrices,
                        matrices);

      MPI_Comm const comm =
        matrix_free->get_dof_handler(this->data.dof_index).get_mpi_communicator();
      if(dealii::Utilities::MPI::n_mpi_processes(comm) > 1)
      {
        using BinaryCellId = typename dealii::CellId::binary_type;
        using GhostBlock   = std::pair<BinaryCellId, std::vector<Number>>;

        std::map<unsigned int, std::vector<GhostBlock>> to_send;
        std::vector<unsigned char>                      packed(
          n_total_padded > n_owned_padded ? n_total_padded - n_owned_padded : 0, 0);

        auto const pack_if_ghost =
          [&](unsigned int const face, unsigned int const lane, bool const interior) {
            unsigned int const cell = interior ?
                                        matrix_free->get_face_info(face).cells_interior[lane] :
                                        matrix_free->get_face_info(face).cells_exterior[lane];
            if(cell == dealii::numbers::invalid_unsigned_int or cell < n_owned_padded)
              return;
            unsigned int const ghost_offset = cell - n_owned_padded;
            if(packed[ghost_offset] != 0)
              return;
            packed[ghost_offset] = 1;

            auto const cell_it =
              matrix_free->get_face_iterator(face, lane, interior, this->data.dof_index).first;
            unsigned int const owner =
              (matrix_free->get_mg_level() == dealii::numbers::invalid_unsigned_int) ?
                cell_it->subdomain_id() :
                cell_it->level_subdomain_id();

            unsigned int const  dofs = matrices[cell].m();
            std::vector<Number> flat(dofs * dofs);
            for(unsigned int i = 0; i < dofs; ++i)
              for(unsigned int j = 0; j < dofs; ++j)
                flat[i * dofs + j] = matrices[cell](i, j);

            to_send[owner].emplace_back(cell_it->id().template to_binary<dim>(), std::move(flat));
          };

        for(unsigned int face = 0; face < matrix_free->n_inner_face_batches(); ++face)
        {
          unsigned int const n_filled = matrix_free->n_active_entries_per_face_batch(face);
          for(unsigned int v = 0; v < n_filled; ++v)
          {
            pack_if_ghost(face, v, true);
            pack_if_ghost(face, v, false);
          }
        }

        matrices.resize(n_owned_padded);

        auto const received = dealii::Utilities::MPI::some_to_some(comm, to_send);
        if(not received.empty())
        {
          std::map<BinaryCellId, unsigned int> owned_cell_map;
          for(unsigned int batch = 0; batch < matrix_free->n_cell_batches(); ++batch)
          {
            unsigned int const n_filled = matrix_free->n_active_entries_per_cell_batch(batch);
            for(unsigned int v = 0; v < n_filled; ++v)
            {
              auto const cell_it = matrix_free->get_cell_iterator(batch, v, this->data.dof_index);
              owned_cell_map.emplace(cell_it->id().template to_binary<dim>(),
                                     batch * vectorization_length + v);
            }
          }

          for(auto const & [sender, blocks] : received)
          {
            (void)sender;
            for(auto const & [binary_id, flat] : blocks)
            {
              auto const it = owned_cell_map.find(binary_id);
              AssertThrow(it != owned_cell_map.end(),
                          dealii::ExcMessage("Received block-diagonal contribution for non-local "
                                             "cell in OperatorBase::add_block_diagonal_matrices."));
              unsigned int const local_cell = it->second;
              unsigned int const dofs       = matrices[local_cell].m();
              for(unsigned int i = 0; i < dofs; ++i)
                for(unsigned int j = 0; j < dofs; ++j)
                  matrices[local_cell](i, j) += flat[i * dofs + j];
            }
          }
        }
      }
      else
      {
        matrices.resize(n_owned_padded);
      }
    }
  }
  else
  {
    matrix_free->cell_loop(&This::cell_loop_block_diagonal, this, matrices, matrices);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::apply_inverse_block_diagonal(VectorType &       dst,
                                                                      VectorType const & src) const
{
  // matrix-free
  if(this->data.implement_block_diagonal_preconditioner_matrix_free)
  {
    if(evaluate_face_integrals())
    {
      AssertThrow(data.use_cell_based_face_loops,
                  dealii::ExcMessage("Cell based face loops have to be activated for matrix-free "
                                     "implementation of block diagonal preconditioner, if face "
                                     "integrals need to be evaluated.\n"
                                     "Set use_cell_based_face_loops = true in the parameters. Cell "
                                     "based loops require a mesh with a single cell type and "
                                     "without hanging nodes."));
      AssertThrow(matrix_free->get_dof_handler(data.dof_index)
                    .get_triangulation()
                    .all_reference_cells_are_hyper_cube(),
                  dealii::ExcMessage("Can't do cell based loop over faces for simplices."));
    }

    // Solve elementwise block Jacobi problems iteratively using an elementwise solver vectorized
    // over several elements.
    elementwise_solver->solve(dst, src);
  }
  else // matrix-based
  {
    // Simply apply inverse of block matrices (using the LU factorization that has been computed
    // before).
    apply_inverse_block_diagonal_matrix_based(dst, src);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::apply_inverse_block_diagonal_matrix_based(
  VectorType &       dst,
  VectorType const & src) const
{
  AssertThrow(is_dg, dealii::ExcMessage("Block Jacobi only implemented for DG!"));

  matrix_free->cell_loop(&This::cell_loop_apply_inverse_block_diagonal_matrix_based,
                         this,
                         dst,
                         src);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::initialize_block_diagonal_preconditioner_matrix_free(
  bool const initialize) const
{
  elementwise_operator = std::make_shared<ElementwiseOperator>(*this);

  if(data.preconditioner_block_diagonal == Elementwise::Preconditioner::None)
  {
    typedef Elementwise::PreconditionerIdentity<dealii::VectorizedArray<Number>>
      ElementwiseIdentityPreconditioner;

    elementwise_preconditioner =
      std::make_shared<ElementwiseIdentityPreconditioner>([this](unsigned int const cell) {
        unsigned int const fe_index =
          matrix_free->get_cell_active_fe_index(Range(cell, cell + 1), this->data.dof_index);
        return matrix_free->get_shape_info(this->data.dof_index, 0, 0, fe_index)
                 .dofs_per_component_on_cell *
               n_components;
      });
  }
  else if(data.preconditioner_block_diagonal == Elementwise::Preconditioner::PointJacobi)
  {
    typedef Elementwise::JacobiPreconditioner<dim, n_components, Number, This>
      ElementwiseJacobiPreconditioner;

    elementwise_preconditioner = std::make_shared<ElementwiseJacobiPreconditioner>(
      get_matrix_free(), get_dof_index(), get_quad_index(), *this, initialize);
  }
  else if(data.preconditioner_block_diagonal == Elementwise::Preconditioner::InverseMassMatrix)
  {
    typedef Elementwise::InverseMassPreconditioner<dim, n_components, Number>
      ElementwiseInverseMassPreconditioner;

    elementwise_preconditioner =
      std::make_shared<ElementwiseInverseMassPreconditioner>(get_matrix_free(),
                                                             get_dof_index(),
                                                             get_quad_index());
  }
  else
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented."));
  }

  Elementwise::IterativeSolverData iterative_solver_data;
  iterative_solver_data.solver_type            = data.solver_block_diagonal;
  iterative_solver_data.solver_data            = data.solver_data_block_diagonal;
  iterative_solver_data.throw_if_not_converged = data.throw_if_block_diagonal_solver_not_converged;

  elementwise_solver = std::make_shared<ElementwiseSolver>(
    *std::dynamic_pointer_cast<ElementwiseOperator>(elementwise_operator),
    *std::dynamic_pointer_cast<ElementwisePreconditionerBase>(elementwise_preconditioner),
    iterative_solver_data);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::update_block_diagonal_preconditioner_matrix_free() const
{
  elementwise_preconditioner->update();
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::initialize_block_diagonal_preconditioner_matrix_based(
  bool const initialize) const
{
  // allocate memory
  resize_block_diagonal_matrices(matrices, matrix_free->n_cell_batches());

  // compute and factorize matrices
  if(initialize)
    update_block_diagonal_preconditioner_matrix_based();
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::update_block_diagonal_preconditioner_matrix_based() const
{
  // clear matrices
  initialize_block_jacobi_matrices_with_zero(matrices);

  // compute block matrices and add
  add_block_diagonal_matrices(matrices);

  calculate_lu_factorization_block_jacobi(matrices);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::apply_add_block_diagonal_elementwise(
  unsigned int const                            cell,
  dealii::VectorizedArray<Number> * const       dst,
  dealii::VectorizedArray<Number> const * const src,
  unsigned int const                            problem_size) const
{
  (void)problem_size;

  AssertThrow(is_dg, dealii::ExcMessage("Block Jacobi only implemented for DG!"));

  IntegratorCell integrator = IntegratorCell(*this->matrix_free,
                                             Range(cell, cell + 1),
                                             this->data.dof_index,
                                             this->data.quad_index);

  this->reinit_cell(integrator, cell);

  for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
    integrator.begin_dof_values()[i] = src[i];

  integrator.evaluate(integrator_flags.cell_evaluate);

  this->do_cell_integral(integrator);

  integrator.integrate(integrator_flags.cell_integrate);

  for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
    dst[i] += integrator.begin_dof_values()[i];

  if(is_dg and evaluate_face_integrals())
  {
    IntegratorFace integrator_m =
      IntegratorFace(*this->matrix_free, true, this->data.dof_index, this->data.quad_index);
    IntegratorFace integrator_p =
      IntegratorFace(*this->matrix_free, false, this->data.dof_index, this->data.quad_index);

    // face integrals
    unsigned int const n_faces = dealii::ReferenceCells::template get_hypercube<dim>().n_faces();
    for(unsigned int face = 0; face < n_faces; ++face)
    {
      auto bids = (*matrix_free).get_faces_by_cells_boundary_id(cell, face);
      auto bid  = bids[0];

      this->reinit_face_cell_based(integrator_m, integrator_p, cell, face, bid);

      for(unsigned int i = 0; i < integrator_m.dofs_per_cell; ++i)
        integrator_m.begin_dof_values()[i] = src[i];

      // no need to read dof values for integrator_p (already initialized with 0)

      integrator_m.evaluate(integrator_flags.face_evaluate);

      if(bid == dealii::numbers::internal_face_boundary_id) // internal face
      {
        this->do_face_int_integral_cell_based(integrator_m, integrator_p);
      }
      else // boundary face
      {
        this->do_boundary_integral(integrator_m, OperatorType::homogeneous, bid);
      }

      integrator_m.integrate(integrator_flags.face_integrate);

      for(unsigned int i = 0; i < integrator_m.dofs_per_cell; ++i)
        dst[i] += integrator_m.begin_dof_values()[i];
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::initialize_block_diagonal_preconditioner(
  bool const initialize) const
{
  AssertThrow(is_dg, dealii::ExcMessage("Block Jacobi only implemented for DG!"));

  if(data.implement_block_diagonal_preconditioner_matrix_free)
  {
    initialize_block_diagonal_preconditioner_matrix_free(initialize);
  }
  else // matrix-based variant
  {
    initialize_block_diagonal_preconditioner_matrix_based(initialize);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::update_block_diagonal_preconditioner() const
{
  AssertThrow(is_dg, dealii::ExcMessage("Block Jacobi only implemented for DG!"));

  if(data.implement_block_diagonal_preconditioner_matrix_free)
  {
    // For the matrix-free variant we have to update the elementwise preconditioner.
    update_block_diagonal_preconditioner_matrix_free();
  }
  else // matrix-based variant
  {
    // For the matrix-based variant we have to recompute the block matrices.
    update_block_diagonal_preconditioner_matrix_based();
  }
}

#ifdef DEAL_II_WITH_TRILINOS
template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::init_system_matrix(
  dealii::TrilinosWrappers::SparseMatrix & system_matrix,
  MPI_Comm const &                         mpi_comm) const
{
  dealii::DynamicSparsityPattern dsp;
  internal_init_system_matrix(system_matrix, dsp, mpi_comm);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::calculate_system_matrix(
  dealii::TrilinosWrappers::SparseMatrix & system_matrix) const
{
  internal_calculate_system_matrix(system_matrix);
}
#endif

#ifdef DEAL_II_WITH_PETSC
template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::init_system_matrix(
  dealii::PETScWrappers::MPI::SparseMatrix & system_matrix,
  MPI_Comm const &                           mpi_comm) const
{
  dealii::DynamicSparsityPattern dsp;
  internal_init_system_matrix(system_matrix, dsp, mpi_comm);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::calculate_system_matrix(
  dealii::PETScWrappers::MPI::SparseMatrix & system_matrix) const
{
  internal_calculate_system_matrix(system_matrix);
}
#endif

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::add_additional_sparsity(
  dealii::DynamicSparsityPattern & dsp) const
{
  (void)dsp;
}

template<int dim, typename Number, int n_components>
template<typename SparseMatrix>
void
OperatorBase<dim, Number, n_components>::internal_init_system_matrix(
  SparseMatrix &                   system_matrix,
  dealii::DynamicSparsityPattern & dsp,
  MPI_Comm const &                 mpi_comm) const
{
  dealii::DoFHandler<dim> const & dof_handler =
    this->matrix_free->get_dof_handler(this->data.dof_index);

  dealii::IndexSet const & owned_dofs =
    is_mg ? dof_handler.locally_owned_mg_dofs(this->level) : dof_handler.locally_owned_dofs();

  // check for a valid subcommunicator by asserting that the sum of the dofs
  // owned by all participating processes is equal to the sum of global dofs -
  // the second check is needed on the MPI processes not participating in the
  // actual communication, i.e., which are left out from sub-communication
  dealii::types::global_dof_index const sum_of_locally_owned_dofs =
    dealii::Utilities::MPI::sum(owned_dofs.n_elements(), mpi_comm);
  bool const my_rank_is_part_of_subcommunicator = sum_of_locally_owned_dofs == owned_dofs.size();
  AssertThrow(my_rank_is_part_of_subcommunicator or owned_dofs.n_elements() == 0,
              dealii::ExcMessage(
                "The given communicator mpi_comm in init_system_matrix does not span "
                "all MPI processes needed to cover the index space of all dofs: " +
                std::to_string(sum_of_locally_owned_dofs) + " vs " +
                std::to_string(owned_dofs.size())));

  dealii::IndexSet const relevant_dofs =
    is_mg ? dealii::DoFTools::extract_locally_relevant_level_dofs(dof_handler, level) :
            dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);

  dsp.reinit(relevant_dofs.size(), relevant_dofs.size(), relevant_dofs);

  if(is_dg and is_mg)
    dealii::MGTools::make_flux_sparsity_pattern(dof_handler, dsp, this->level, *this->constraint);
  else if(is_dg and not is_mg)
    dealii::DoFTools::make_flux_sparsity_pattern(dof_handler, dsp, *this->constraint);
  else if(/*not(is_dg) and*/ is_mg)
    dealii::MGTools::make_sparsity_pattern(dof_handler, dsp, this->level, *this->constraint);
  else /* if (not(is_dg) and not(is_mg))*/
    dealii::DoFTools::make_sparsity_pattern(dof_handler, dsp, *this->constraint);

  this->add_additional_sparsity(dsp);

  if(my_rank_is_part_of_subcommunicator)
  {
    dealii::SparsityTools::distribute_sparsity_pattern(dsp, owned_dofs, mpi_comm, relevant_dofs);
    system_matrix.reinit(owned_dofs, owned_dofs, dsp, mpi_comm);
  }
}

template<int dim, typename Number, int n_components>
template<typename SparseMatrix>
void
OperatorBase<dim, Number, n_components>::internal_calculate_system_matrix(
  SparseMatrix & system_matrix) const
{
  // assemble matrix locally on each process
  if(evaluate_face_integrals())
  {
    dealii::MatrixFreeTools::compute_matrix(*matrix_free,
                                            *constraint,
                                            system_matrix,
                                            &This::cell_compute_matrix,
                                            &This::face_compute_matrix,
                                            &This::boundary_face_compute_matrix,
                                            this,
                                            data.dof_index,
                                            data.quad_index);
  }
  else
  {
    dealii::MatrixFreeTools::compute_matrix(*matrix_free,
                                            *constraint,
                                            system_matrix,
                                            &This::cell_compute_matrix,
                                            this,
                                            data.dof_index,
                                            data.quad_index);
  }

  // set diagonal entries of constrained DoFs to 1.0
  dealii::DoFHandler<dim> const & dof_handler =
    this->matrix_free->get_dof_handler(this->data.dof_index);
  for(auto const & line : this->constraint->get_lines())
  {
    if(dof_handler.locally_owned_dofs().is_element(line.index))
    {
      system_matrix.set(line.index, line.index, 1.0);
    }
  }
  system_matrix.compress(dealii::VectorOperation::insert);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::get_constant_modes(
  std::vector<std::vector<bool>> &   constant_modes,
  std::vector<std::vector<double>> & constant_modes_values) const
{
  (void)constant_modes_values;

  dealii::DoFHandler<dim> const & dof_handler =
    this->matrix_free->get_dof_handler(this->data.dof_index);

  if(dof_handler.has_level_dofs())
  {
    // Extract coarse level constant modes.
    constant_modes =
      dealii::DoFTools::extract_level_constant_modes(this->matrix_free->get_mg_level(),
                                                     dof_handler,
                                                     dealii::ComponentMask(n_components, true));
  }
  else
  {
    // Extract finest level constant modes.
    constant_modes =
      dealii::DoFTools::extract_constant_modes(dof_handler,
                                               dealii::ComponentMask(n_components, true));
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::reinit_cell(IntegratorCell &   integrator,
                                                     unsigned int const cell) const
{
  integrator.reinit(cell);

  reinit_cell_derived(integrator, cell);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::reinit_cell_derived(IntegratorCell &   integrator,
                                                             unsigned int const cell) const
{
  (void)integrator;
  (void)cell;

  // override this function in derived classes if additional initialization is necessary
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::reinit_face(IntegratorFace &   integrator_m,
                                                     IntegratorFace &   integrator_p,
                                                     unsigned int const face) const
{
  integrator_m.reinit(face);
  integrator_p.reinit(face);

  reinit_face_derived(integrator_m, integrator_p, face);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::reinit_face_derived(IntegratorFace &   integrator_m,
                                                             IntegratorFace &   integrator_p,
                                                             unsigned int const face) const
{
  (void)integrator_m;
  (void)integrator_p;
  (void)face;
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::reinit_boundary_face(IntegratorFace &   integrator_m,
                                                              unsigned int const face) const
{
  integrator_m.reinit(face);

  reinit_boundary_face_derived(integrator_m, face);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::reinit_boundary_face_derived(IntegratorFace & integrator_m,
                                                                      unsigned int const face) const
{
  (void)integrator_m;
  (void)face;
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::do_cell_integral(IntegratorCell & integrator) const
{
  (void)integrator;

  AssertThrow(false,
              dealii::ExcMessage("OperatorBase::do_cell_integral() has not been implemented!"));
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::do_face_integral(IntegratorFace & integrator_m,
                                                          IntegratorFace & integrator_p) const
{
  (void)integrator_m;
  (void)integrator_p;

  AssertThrow(false,
              dealii::ExcMessage("OperatorBase::do_face_integral() has not been implemented!"));
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::do_boundary_integral(
  IntegratorFace &                   integrator,
  OperatorType const &               operator_type,
  dealii::types::boundary_id const & boundary_id) const
{
  (void)integrator;
  (void)operator_type;
  (void)boundary_id;

  AssertThrow(false,
              dealii::ExcMessage("OperatorBase::do_boundary_integral() has not been implemented!"));
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::do_boundary_integral_continuous(
  IntegratorFace &                   integrator,
  OperatorType const &               operator_type,
  unsigned int const                 face,
  dealii::types::boundary_id const & boundary_id) const
{
  (void)integrator;
  (void)operator_type;
  (void)face;
  (void)boundary_id;

  AssertThrow(
    false,
    dealii::ExcMessage(
      "OperatorBase::do_boundary_integral_continuous() has to be overridden by derived class!"));
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::set_inhomogeneous_constrained_values(
  VectorType & solution) const
{
  (void)solution;

  AssertThrow(
    false,
    dealii::ExcMessage(
      "OperatorBase::set_inhomogeneous_constrained_values() has to be overridden by derived class!"));
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::do_face_int_integral(IntegratorFace & integrator_m,
                                                              IntegratorFace & integrator_p) const
{
  (void)integrator_m;
  (void)integrator_p;

  AssertThrow(false,
              dealii::ExcMessage("OperatorBase::do_face_int_integral() has not been implemented!"));
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::do_face_ext_integral(IntegratorFace & integrator_m,
                                                              IntegratorFace & integrator_p) const
{
  (void)integrator_m;
  (void)integrator_p;

  AssertThrow(false,
              dealii::ExcMessage("OperatorBase::do_face_ext_integral() has not been implemented!"));
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::reinit_face_cell_based(
  IntegratorFace &                 integrator_m,
  IntegratorFace &                 integrator_p,
  unsigned int const               cell,
  unsigned int const               face,
  dealii::types::boundary_id const boundary_id) const
{
  integrator_m.reinit(cell, face);

  if(boundary_id == dealii::numbers::internal_face_boundary_id) // internal face
  {
    integrator_p.reinit(cell, face);
  }

  reinit_face_cell_based_derived(integrator_m, integrator_p, cell, face, boundary_id);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::reinit_face_cell_based_derived(
  IntegratorFace &                 integrator_m,
  IntegratorFace &                 integrator_p,
  unsigned int const               cell,
  unsigned int const               face,
  dealii::types::boundary_id const boundary_id) const
{
  (void)integrator_m;
  (void)integrator_p;
  (void)cell;
  (void)face;
  (void)boundary_id;
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::do_face_int_integral_cell_based(
  IntegratorFace & integrator_m,
  IntegratorFace & integrator_p) const
{
  this->do_face_int_integral(integrator_m, integrator_p);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::create_standard_basis(unsigned int     j,
                                                               IntegratorCell & integrator) const
{
  // create a standard basis in the dof values of FEEvalution
  for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
    integrator.begin_dof_values()[i] = dealii::make_vectorized_array<Number>(0.);
  integrator.begin_dof_values()[j] = dealii::make_vectorized_array<Number>(1.);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::create_standard_basis(unsigned int     j,
                                                               IntegratorFace & integrator) const
{
  // create a standard basis in the dof values of FEEvalution
  for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
    integrator.begin_dof_values()[i] = dealii::make_vectorized_array<Number>(0.);
  integrator.begin_dof_values()[j] = dealii::make_vectorized_array<Number>(1.);
}


template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::create_standard_basis(unsigned int     j,
                                                               IntegratorFace & integrator_1,
                                                               IntegratorFace & integrator_2) const
{
  // create a standard basis in the dof values of the first FEFaceEvalution
  for(unsigned int i = 0; i < integrator_1.dofs_per_cell; ++i)
    integrator_1.begin_dof_values()[i] = dealii::make_vectorized_array<Number>(0.);
  integrator_1.begin_dof_values()[j] = dealii::make_vectorized_array<Number>(1.);

  // clear dof values of the second FEFaceEvalution
  for(unsigned int i = 0; i < integrator_2.dofs_per_cell; ++i)
    integrator_2.begin_dof_values()[i] = dealii::make_vectorized_array<Number>(0.);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::cell_loop_full_operator(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  AssertThrow(not is_dg,
              dealii::ExcMessage("This function should not be called for is_dg = true."));

  IntegratorCell integrator_inhom =
    IntegratorCell(matrix_free, range, this->data.dof_index_inhomogeneous, this->data.quad_index);

  IntegratorCell integrator =
    IntegratorCell(matrix_free, range, this->data.dof_index, this->data.quad_index);

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    this->reinit_cell(integrator_inhom, cell);
    integrator.reinit(cell);

    integrator_inhom.gather_evaluate(src, integrator_flags.cell_evaluate);

    this->do_cell_integral(integrator_inhom);

    // make sure that we do not write into Dirichlet degrees of freedom
    integrator_inhom.integrate(integrator_flags.cell_integrate, integrator.begin_dof_values());
    integrator.distribute_local_to_global(dst);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::cell_loop(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorCell integrator =
    IntegratorCell(matrix_free, range, this->data.dof_index, this->data.quad_index);

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    this->reinit_cell(integrator, cell);

    integrator.gather_evaluate(src, integrator_flags.cell_evaluate);

    this->do_cell_integral(integrator);

    integrator.integrate_scatter(integrator_flags.cell_integrate, dst);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::face_loop(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  IntegratorFace integrator_m =
    IntegratorFace(matrix_free, range, true, this->data.dof_index, this->data.quad_index);
  IntegratorFace integrator_p =
    IntegratorFace(matrix_free, range, false, this->data.dof_index, this->data.quad_index);

  for(auto face = range.first; face < range.second; ++face)
  {
    this->reinit_face(integrator_m, integrator_p, face);

    integrator_m.gather_evaluate(src, integrator_flags.face_evaluate);
    integrator_p.gather_evaluate(src, integrator_flags.face_evaluate);

    this->do_face_integral(integrator_m, integrator_p);

    integrator_m.integrate_scatter(integrator_flags.face_integrate, dst);
    integrator_p.integrate_scatter(integrator_flags.face_integrate, dst);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::boundary_face_loop_hom_operator(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  if(evaluate_face_integrals())
  {
    IntegratorFace integrator_m =
      IntegratorFace(matrix_free, range, true, this->data.dof_index, this->data.quad_index);

    for(unsigned int face = range.first; face < range.second; face++)
    {
      this->reinit_boundary_face(integrator_m, face);

      integrator_m.gather_evaluate(src, integrator_flags.face_evaluate);

      if(is_dg)
      {
        do_boundary_integral(integrator_m,
                             OperatorType::homogeneous,
                             matrix_free.get_boundary_id(face));
      }
      else
      {
        do_boundary_integral_continuous(integrator_m,
                                        OperatorType::homogeneous,
                                        face,
                                        matrix_free.get_boundary_id(face));
      }

      integrator_m.integrate_scatter(integrator_flags.face_integrate, dst);
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::boundary_face_loop_inhom_operator(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)src;

  if(is_dg)
  {
    IntegratorFace integrator_m =
      IntegratorFace(matrix_free, range, true, this->data.dof_index, this->data.quad_index);

    for(unsigned int face = range.first; face < range.second; face++)
    {
      this->reinit_boundary_face(integrator_m, face);

      // note: no gathering/evaluation is necessary when calculating the
      //       inhomogeneous part of boundary face integrals

      do_boundary_integral(integrator_m,
                           OperatorType::inhomogeneous,
                           matrix_free.get_boundary_id(face));

      integrator_m.integrate_scatter(integrator_flags.face_integrate, dst);
    }
  }
  else // continuous FE discretization (e.g., apply Neumann BCs)
  {
    IntegratorFace integrator_m_inhom = IntegratorFace(
      matrix_free, range, true, this->data.dof_index_inhomogeneous, this->data.quad_index);

    IntegratorFace integrator_m =
      IntegratorFace(matrix_free, range, true, this->data.dof_index, this->data.quad_index);

    for(unsigned int face = range.first; face < range.second; face++)
    {
      this->reinit_boundary_face(integrator_m_inhom, face);
      integrator_m.reinit(face);

      // note: no gathering/evaluation is necessary when calculating the
      //       inhomogeneous part of boundary face integrals

      do_boundary_integral_continuous(integrator_m_inhom,
                                      OperatorType::inhomogeneous,
                                      face,
                                      matrix_free.get_boundary_id(face));

      // make sure that we do not write into Dirichlet degrees of freedom
      integrator_m_inhom.integrate(integrator_flags.face_integrate,
                                   integrator_m.begin_dof_values());
      integrator_m.distribute_local_to_global(dst);
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::boundary_face_loop_full_operator(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  AssertThrow(is_dg,
              dealii::ExcMessage("OperatorBase::boundary_face_loop_full_operator() "
                                 "should only be called in case of is_dg == true."));

  IntegratorFace integrator_m =
    IntegratorFace(matrix_free, range, true, this->data.dof_index, this->data.quad_index);

  for(unsigned int face = range.first; face < range.second; face++)
  {
    this->reinit_boundary_face(integrator_m, face);

    integrator_m.gather_evaluate(src, integrator_flags.face_evaluate);

    do_boundary_integral(integrator_m, OperatorType::full, matrix_free.get_boundary_id(face));

    integrator_m.integrate_scatter(integrator_flags.face_integrate, dst);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::cell_loop_empty(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;

  // do nothing
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::face_loop_empty(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)matrix_free;
  (void)dst;
  (void)src;
  (void)range;

  // do nothing
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::cell_compute_matrix(IntegratorCell & integrator) const
{
  // TODO: this is currently done for every column, but would only be necessary once per cell.

  this->reinit_cell_derived(integrator, integrator.get_current_cell_index());

  integrator.evaluate(integrator_flags.cell_evaluate);

  this->do_cell_integral(integrator);

  integrator.integrate(integrator_flags.cell_integrate);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::face_compute_matrix(IntegratorFace & integrator_m,
                                                             IntegratorFace & integrator_p) const
{
  if(is_dg)
  {
    unsigned int const face = integrator_m.get_current_cell_index();

    // TODO: this is currently done for every column, but would only be necessary once per cell
    this->reinit_face_derived(integrator_m, integrator_p, face);

    integrator_m.evaluate(integrator_flags.face_evaluate);
    integrator_p.evaluate(integrator_flags.face_evaluate);

    this->do_face_integral(integrator_m, integrator_p);

    integrator_m.integrate(integrator_flags.face_integrate);
    integrator_p.integrate(integrator_flags.face_integrate);
  }
  else
  {
    // No inner face contributions in the CG case.
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::boundary_face_compute_matrix(
  IntegratorFace & integrator_m) const
{
  unsigned int const face = integrator_m.get_current_cell_index();

  // TODO: this is currently done for every column, but would only be necessary once per cell
  this->reinit_boundary_face_derived(integrator_m, face);

  integrator_m.evaluate(integrator_flags.face_evaluate);

  this->do_homogeneous_boundary_integral(integrator_m, face);

  integrator_m.integrate(integrator_flags.face_integrate);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::do_homogeneous_boundary_integral(
  IntegratorFace &   integrator_m,
  unsigned int const face) const
{
  auto const bid = matrix_free->get_boundary_id(face);
  if(is_dg)
  {
    this->do_boundary_integral(integrator_m, OperatorType::homogeneous, bid);
  }
  else
  {
    this->do_boundary_integral_continuous(integrator_m, OperatorType::homogeneous, face, bid);
  }
}

/*
 * Applies `integral`, i.e. the operation in the quadrature points, to all unit vectors. See
 * OperatorBase::compute_quadrature_point_matrices() for the format of the result.
 */
template<int dim, int n_components, typename Integrator, typename LocalVector, typename Integral>
void
apply_integral_to_unit_vectors(Integrator &                                   integrator,
                               dealii::EvaluationFlags::EvaluationFlags const evaluate,
                               dealii::EvaluationFlags::EvaluationFlags const integrate,
                               Integral const &                               integral,
                               LocalVector &                                  matrices)
{
  typedef typename LocalVector::value_type VectorizedArrayType;

  unsigned int const n_q_points = integrator.n_q_points;
  unsigned int const n          = n_components * (dim + 1);

  matrices.resize_fast(n_q_points * n * n);
  matrices.fill(VectorizedArrayType(0.0));

  bool const evaluate_values  = evaluate & dealii::EvaluationFlags::values;
  bool const evaluate_grads   = evaluate & dealii::EvaluationFlags::gradients;
  bool const integrate_values = integrate & dealii::EvaluationFlags::values;
  bool const integrate_grads  = integrate & dealii::EvaluationFlags::gradients;

  unsigned int const n_values    = n_components * n_q_points;
  unsigned int const n_gradients = n_values * dim;

  for(unsigned int j = 0; j < n; ++j)
  {
    bool const is_value = j < n_components;
    if(not(is_value ? evaluate_values : evaluate_grads))
      continue;

    // unit vector in all quadrature points
    if(evaluate_values or integrate_values)
      std::fill_n(integrator.begin_values(), n_values, VectorizedArrayType(0.0));
    if(evaluate_grads or integrate_grads)
      std::fill_n(integrator.begin_gradients(), n_gradients, VectorizedArrayType(0.0));
    for(unsigned int q = 0; q < n_q_points; ++q)
    {
      if(is_value)
        integrator.begin_values()[j * n_q_points + q] = 1.0;
      else
      {
        unsigned int const c = (j - n_components) / dim;
        unsigned int const d = (j - n_components) % dim;

        integrator.begin_gradients()[(c * n_q_points + q) * dim + d] = 1.0;
      }
    }

    integral();

    for(unsigned int c = 0; c < n_components; ++c)
    {
      for(unsigned int q = 0; q < n_q_points; ++q)
      {
        if(integrate_values)
          matrices[(q * n + c) * n + j] = integrator.begin_values()[c * n_q_points + q];
        if(integrate_grads)
          for(unsigned int d = 0; d < dim; ++d)
            matrices[(q * n + n_components + c * dim + d) * n + j] =
              integrator.begin_gradients()[(c * n_q_points + q) * dim + d];
      }
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::compute_quadrature_point_matrices(
  IntegratorCell &   integrator,
  unsigned int const cell,
  LocalVector &      matrices) const
{
  this->reinit_cell(integrator, cell);

  apply_integral_to_unit_vectors<dim, n_components>(
    integrator,
    integrator_flags.cell_evaluate,
    integrator_flags.cell_integrate,
    [&]() { this->do_cell_integral(integrator); },
    matrices);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::loop_over_boundary_face_quadrature_point_matrices(
  std::function<void(unsigned int const, unsigned int const, LocalVector const &)> const & function)
  const
{
  if(not(evaluate_face_integrals()))
    return;

  dealii::MatrixFree<dim, Number> const & matrix_free = get_matrix_free_homogeneous();

  unsigned int const begin = matrix_free.n_inner_face_batches();
  unsigned int const end   = begin + matrix_free.n_boundary_face_batches();

  if(begin == end)
    return;

  AssertThrow(not(integrator_flags.face_integrate & dealii::EvaluationFlags::gradients),
              dealii::ExcMessage("Boundary face integrals tested with gradients are not "
                                 "implemented."));

  FaceIntegratorMixed<dim, n_components, Number> integrator_mixed(matrix_free,
                                                                  true,
                                                                  this->data.dof_index,
                                                                  this->data.quad_index);

  LocalVector matrices;

  for(unsigned int face = begin; face < end; ++face)
  {
    integrator_mixed.reinit(face);
    IntegratorFace & integrator = integrator_mixed.get();
    this->reinit_boundary_face_derived(integrator, face);

    apply_integral_to_unit_vectors<dim, n_components>(
      integrator,
      integrator_flags.face_evaluate,
      integrator_flags.face_integrate,
      [&]() { this->do_homogeneous_boundary_integral(integrator, face); },
      matrices);

    // a value that is not a number is a contribution as well
    bool has_contribution = false;
    for(auto const & entry : matrices)
      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_face_batch(face); ++v)
        has_contribution |= entry[v] != Number(0.0);

    if(has_contribution)
      function(face, integrator.n_q_points, matrices);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::cell_based_loop_diagonal(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           range) const
{
  (void)src;

  IntegratorCell integrator =
    IntegratorCell(matrix_free, range, this->data.dof_index, this->data.quad_index);
  IntegratorFace integrator_m =
    IntegratorFace(matrix_free, true, this->data.dof_index, this->data.quad_index);
  IntegratorFace integrator_p =
    IntegratorFace(matrix_free, false, this->data.dof_index, this->data.quad_index);

  // create temporal array for local diagonal
  unsigned int const                                     dofs_per_cell = integrator.dofs_per_cell;
  dealii::AlignedVector<dealii::VectorizedArray<Number>> local_diag(dofs_per_cell);

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    this->reinit_cell(integrator, cell);

    for(unsigned int j = 0; j < dofs_per_cell; ++j)
    {
      this->create_standard_basis(j, integrator);

      integrator.evaluate(integrator_flags.cell_evaluate);

      this->do_cell_integral(integrator);

      integrator.integrate(integrator_flags.cell_integrate);

      local_diag[j] = integrator.begin_dof_values()[j];
    }

    // loop over all faces and gather results into local diagonal local_diag
    if(evaluate_face_integrals())
    {
      unsigned int const n_faces = dealii::ReferenceCells::template get_hypercube<dim>().n_faces();
      for(unsigned int face = 0; face < n_faces; ++face)
      {
        auto bids = matrix_free.get_faces_by_cells_boundary_id(cell, face);
        auto bid  = bids[0];

        this->reinit_face_cell_based(integrator_m, integrator_p, cell, face, bid);

#ifdef DEBUG
        unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_cell_batch(cell);
        for(unsigned int v = 0; v < n_filled_lanes; v++)
          Assert(bid == bids[v],
                 dealii::ExcMessage(
                   "Cell-based face loop encountered face batch with different bids."));
#endif

        for(unsigned int j = 0; j < dofs_per_cell; ++j)
        {
          this->create_standard_basis(j, integrator_m);

          integrator_m.evaluate(integrator_flags.face_evaluate);

          if(bid == dealii::numbers::internal_face_boundary_id) // internal face
          {
            this->do_face_int_integral_cell_based(integrator_m, integrator_p);
          }
          else // boundary face
          {
            this->do_boundary_integral(integrator_m, OperatorType::homogeneous, bid);
          }

          integrator_m.integrate(integrator_flags.face_integrate);

          // note: += for accumulation of all contributions of this (macro) cell
          //          including: cell-, face-, boundary-stiffness matrix
          local_diag[j] += integrator_m.begin_dof_values()[j];
        }
      }
    }

    for(unsigned int j = 0; j < dofs_per_cell; ++j)
      integrator.begin_dof_values()[j] = local_diag[j];

    integrator.distribute_local_to_global(dst);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::cell_loop_apply_inverse_block_diagonal_matrix_based(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  VectorType &                            dst,
  VectorType const &                      src,
  Range const &                           cell_range) const
{
  IntegratorCell integrator =
    IntegratorCell(matrix_free, cell_range, this->data.dof_index, this->data.quad_index);

  unsigned int const dofs_per_cell = integrator.dofs_per_cell;

  for(unsigned int cell = cell_range.first; cell < cell_range.second; ++cell)
  {
    this->reinit_cell(integrator, cell);

    integrator.read_dof_values(src);

    for(unsigned int v = 0; v < vectorization_length; ++v)
    {
      dealii::Vector<Number> src_vector(dofs_per_cell);
      for(unsigned int j = 0; j < dofs_per_cell; ++j)
        src_vector(j) = integrator.begin_dof_values()[j][v];

      // apply inverse matrix
      matrices[cell * vectorization_length + v].solve(src_vector, false);

      for(unsigned int j = 0; j < dofs_per_cell; ++j)
        integrator.begin_dof_values()[j][v] = src_vector(j);
    }

    integrator.set_dof_values(dst);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::cell_loop_block_diagonal(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  std::vector<LAPACKMatrix> &             matrices,
  std::vector<LAPACKMatrix> const &,
  Range const & range) const
{
  IntegratorCell integrator =
    IntegratorCell(matrix_free, range, this->data.dof_index, this->data.quad_index);

  unsigned int const dofs_per_cell = integrator.dofs_per_cell;

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_cell_batch(cell);

    this->reinit_cell(integrator, cell);

    for(unsigned int j = 0; j < dofs_per_cell; ++j)
    {
      this->create_standard_basis(j, integrator);

      integrator.evaluate(integrator_flags.cell_evaluate);

      this->do_cell_integral(integrator);

      integrator.integrate(integrator_flags.cell_integrate);

      for(unsigned int i = 0; i < dofs_per_cell; ++i)
        for(unsigned int v = 0; v < n_filled_lanes; ++v)
          matrices[cell * vectorization_length + v](i, j) += integrator.begin_dof_values()[i][v];
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::face_loop_block_diagonal(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  std::vector<LAPACKMatrix> &             matrices,
  std::vector<LAPACKMatrix> const &,
  Range const & range) const
{
  IntegratorFace integrator_m =
    IntegratorFace(matrix_free, range, true, this->data.dof_index, this->data.quad_index);
  IntegratorFace integrator_p =
    IntegratorFace(matrix_free, range, false, this->data.dof_index, this->data.quad_index);

  for(auto face = range.first; face < range.second; ++face)
  {
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    this->reinit_face(integrator_m, integrator_p, face);

    // interior face
    for(unsigned int j = 0; j < integrator_m.dofs_per_cell; ++j)
    {
      this->create_standard_basis(j, integrator_m);

      integrator_m.evaluate(integrator_flags.face_evaluate);

      this->do_face_int_integral(integrator_m, integrator_p);

      integrator_m.integrate(integrator_flags.face_integrate);

      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        unsigned int const cell = matrix_free.get_face_info(face).cells_interior[v];
        for(unsigned int i = 0; i < integrator_m.dofs_per_cell; ++i)
          matrices[cell](i, j) += integrator_m.begin_dof_values()[i][v];
      }
    }

    // exterior face
    for(unsigned int j = 0; j < integrator_p.dofs_per_cell; ++j)
    {
      this->create_standard_basis(j, integrator_p);

      integrator_p.evaluate(integrator_flags.face_evaluate);

      this->do_face_ext_integral(integrator_m, integrator_p);

      integrator_p.integrate(integrator_flags.face_integrate);

      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        unsigned int const cell = matrix_free.get_face_info(face).cells_exterior[v];
        for(unsigned int i = 0; i < integrator_p.dofs_per_cell; ++i)
          matrices[cell](i, j) += integrator_p.begin_dof_values()[i][v];
      }
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::boundary_face_loop_block_diagonal(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  std::vector<LAPACKMatrix> &             matrices,
  std::vector<LAPACKMatrix> const &,
  Range const & range) const
{
  IntegratorFace integrator_m =
    IntegratorFace(matrix_free, range, true, this->data.dof_index, this->data.quad_index);

  unsigned int const dofs_per_cell = integrator_m.dofs_per_cell;

  for(auto face = range.first; face < range.second; ++face)
  {
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_face_batch(face);

    this->reinit_boundary_face(integrator_m, face);

    auto bid = matrix_free.get_boundary_id(face);

    for(unsigned int j = 0; j < dofs_per_cell; ++j)
    {
      this->create_standard_basis(j, integrator_m);

      integrator_m.evaluate(integrator_flags.face_evaluate);

      this->do_boundary_integral(integrator_m, OperatorType::homogeneous, bid);

      integrator_m.integrate(integrator_flags.face_integrate);

      for(unsigned int v = 0; v < n_filled_lanes; ++v)
      {
        unsigned int const cell = matrix_free.get_face_info(face).cells_interior[v];
        for(unsigned int i = 0; i < dofs_per_cell; ++i)
          matrices[cell](i, j) += integrator_m.begin_dof_values()[i][v];
      }
    }
  }
}


template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::cell_based_loop_block_diagonal(
  dealii::MatrixFree<dim, Number> const & matrix_free,
  std::vector<LAPACKMatrix> &             matrices,
  std::vector<LAPACKMatrix> const &,
  Range const & range) const
{
  IntegratorCell integrator =
    IntegratorCell(matrix_free, range, this->data.dof_index, this->data.quad_index);
  IntegratorFace integrator_m =
    IntegratorFace(matrix_free, true, this->data.dof_index, this->data.quad_index);
  IntegratorFace integrator_p =
    IntegratorFace(matrix_free, false, this->data.dof_index, this->data.quad_index);

  unsigned int const dofs_per_cell = integrator.dofs_per_cell;

  for(auto cell = range.first; cell < range.second; ++cell)
  {
    unsigned int const n_filled_lanes = matrix_free.n_active_entries_per_cell_batch(cell);

    this->reinit_cell(integrator, cell);

    for(unsigned int j = 0; j < dofs_per_cell; ++j)
    {
      this->create_standard_basis(j, integrator);

      integrator.evaluate(integrator_flags.cell_evaluate);

      this->do_cell_integral(integrator);

      integrator.integrate(integrator_flags.cell_integrate);

      for(unsigned int i = 0; i < dofs_per_cell; ++i)
        for(unsigned int v = 0; v < n_filled_lanes; ++v)
          matrices[cell * vectorization_length + v](i, j) += integrator.begin_dof_values()[i][v];
    }

    if(evaluate_face_integrals())
    {
      // loop over all faces
      unsigned int const n_faces = dealii::ReferenceCells::template get_hypercube<dim>().n_faces();
      for(unsigned int face = 0; face < n_faces; ++face)
      {
        auto bids = matrix_free.get_faces_by_cells_boundary_id(cell, face);
        auto bid  = bids[0];

        this->reinit_face_cell_based(integrator_m, integrator_p, cell, face, bid);

#ifdef DEBUG
        for(unsigned int v = 0; v < n_filled_lanes; v++)
          Assert(bid == bids[v],
                 dealii::ExcMessage(
                   "Cell-based face loop encountered face batch with different bids."));
#endif

        for(unsigned int j = 0; j < dofs_per_cell; ++j)
        {
          this->create_standard_basis(j, integrator_m);

          integrator_m.evaluate(integrator_flags.face_evaluate);

          if(bid == dealii::numbers::internal_face_boundary_id) // internal face
          {
            this->do_face_int_integral_cell_based(integrator_m, integrator_p);
          }
          else // boundary face
          {
            this->do_boundary_integral(integrator_m, OperatorType::homogeneous, bid);
          }

          integrator_m.integrate(integrator_flags.face_integrate);

          for(unsigned int i = 0; i < dofs_per_cell; ++i)
            for(unsigned int v = 0; v < n_filled_lanes; ++v)
              matrices[cell * vectorization_length + v](i, j) +=
                integrator_m.begin_dof_values()[i][v];
        }
      }
    }
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::set_constrained_dofs_to_one(VectorType & vector) const
{
  // set (diagonal) entries to 1.0 for constrained dofs
  for(auto i : matrix_free->get_constrained_dofs(this->data.dof_index))
    vector.local_element(i) = 1.0;
}

template<int dim, typename Number, int n_components>
typename dealii::MatrixFree<dim, Number>::DataAccessOnFaces
OperatorBase<dim, Number, n_components>::get_data_access_on_faces(
  dealii::EvaluationFlags::EvaluationFlags const flags) const
{
  typedef typename dealii::MatrixFree<dim, Number>::DataAccessOnFaces DataAccessOnFaces;

  if(not is_dg)
    return DataAccessOnFaces::none;
  else if(flags & dealii::EvaluationFlags::hessians)
    return DataAccessOnFaces::unspecified;
  else if(flags & dealii::EvaluationFlags::gradients)
    return DataAccessOnFaces::gradients;
  else
    return DataAccessOnFaces::values;
}

template<int dim, typename Number, int n_components>
bool
OperatorBase<dim, Number, n_components>::evaluate_face_integrals() const
{
  return (integrator_flags.face_evaluate != dealii::EvaluationFlags::nothing) or
         (integrator_flags.face_integrate != dealii::EvaluationFlags::nothing);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::compute_patch_matrices(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<float>> &                          patch_matrices) const
{
  compute_patch_matrices_impl(patch_dof_indices, patch_matrices);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::compute_patch_matrices(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<double>> &                         patch_matrices) const
{
  compute_patch_matrices_impl(patch_dof_indices, patch_matrices);
}

template<int dim, typename Number, int n_components>
template<typename PatchNumber>
void
OperatorBase<dim, Number, n_components>::compute_patch_matrices_impl(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<PatchNumber>> &                    patch_matrices) const
{
#ifdef DEAL_II_WITH_TRILINOS
  internal_compute_patch_matrices<dealii::TrilinosWrappers::SparseMatrix, PatchNumber>(
    patch_dof_indices, patch_matrices);
#elif defined(DEAL_II_WITH_PETSC)
  internal_compute_patch_matrices<dealii::PETScWrappers::MPI::SparseMatrix, PatchNumber>(
    patch_dof_indices, patch_matrices);
#else
  (void)patch_dof_indices;
  (void)patch_matrices;
  AssertThrow(false,
              dealii::ExcMessage(
                "The patch matrices are extracted from a distributed sparse matrix. "
                "Compile deal.II with Trilinos or PETSc to use this function."));
#endif
}

template<int dim, typename Number, int n_components>
template<typename SparseMatrix, typename PatchNumber>
void
OperatorBase<dim, Number, n_components>::internal_compute_patch_matrices(
  std::vector<std::vector<dealii::types::global_dof_index>> const & patch_dof_indices,
  std::vector<dealii::FullMatrix<PatchNumber>> &                    patch_matrices) const
{
  dealii::DoFHandler<dim> const & dof_handler =
    this->matrix_free->get_dof_handler(this->data.dof_index);

  SparseMatrix                   system_matrix;
  dealii::DynamicSparsityPattern dsp;
  internal_init_system_matrix(system_matrix, dsp, dof_handler.get_mpi_communicator());
  internal_calculate_system_matrix(system_matrix);

  dealii::SparseMatrixTools::restrict_to_full_matrices<SparseMatrix,
                                                       dealii::DynamicSparsityPattern,
                                                       PatchNumber>(system_matrix,
                                                                    dsp,
                                                                    patch_dof_indices,
                                                                    patch_matrices);
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::compute_hdiv_condensed_data(
  Schwarz::HDivCondensedOperatorData<dim> & out) const
{
  using CellBinId = typename dealii::CellId::binary_type;

  dealii::DoFHandler<dim> const & dof_handler =
    this->matrix_free->get_dof_handler(this->data.dof_index);
  auto const &   fe       = dof_handler.get_fe();
  auto const &   tria     = dof_handler.get_triangulation();
  MPI_Comm const mpi_comm = dof_handler.get_mpi_communicator();

  unsigned int const n_batches       = this->matrix_free->n_cell_batches();
  unsigned int const n_cells         = n_batches * vectorization_length;
  unsigned int const n_dofs          = fe.n_dofs_per_cell();
  unsigned int const n_dofs_per_face = fe.n_dofs_per_face();
  unsigned int const n_F             = fe.reference_cell().n_faces() * n_dofs_per_face;
  AssertThrow(n_F <= n_dofs, dealii::ExcInternalError());
  unsigned int const n_I = n_dofs - n_F;

  auto const & shape_info =
    this->matrix_free->get_shape_info(this->data.dof_index, this->data.quad_index);
  std::vector<unsigned int> const & lex = shape_info.lexicographic_numbering;
  AssertDimension(lex.size(), n_dofs);

  bool dof_signs_needed = false;
  for(unsigned int base = 0; base < fe.n_base_elements(); ++base)
    if(dynamic_cast<dealii::FE_PolyTensor<dim> const *>(&fe.base_element(base)) != nullptr)
      dof_signs_needed = true;

  std::vector<bool>                       owned_active(n_cells, false);
  std::vector<CellBinId>                  owned_bin_ids(n_cells);
  std::map<CellBinId, unsigned int>       owned_bin_to_slot;
  std::vector<std::vector<double>>        owned_signs(n_cells);
  std::vector<dealii::FullMatrix<double>> M_1side(n_cells);
  std::vector<dealii::FullMatrix<double>> owned_W(n_cells);
  std::vector<dealii::FullMatrix<double>> owned_V(n_cells);

  // 1) Volume integrals on locally owned cells, face-orientation signs on
  //    owned cells (avoiding FEValues sign queries on simplex ghost cells),
  //    and volume-harmonic interior bubble extensions W_c and V_c.
  {
    std::vector<dealii::FullMatrix<double>> raw_vol(n_cells);
    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      unsigned int const n_filled = this->matrix_free->n_active_entries_per_cell_batch(batch);
      for(unsigned int v = 0; v < n_filled; ++v)
      {
        unsigned int const c = batch * vectorization_length + v;
        auto const cell_it   = this->matrix_free->get_cell_iterator(batch, v, this->data.dof_index);
        owned_active[c]      = true;
        owned_bin_ids[c]     = cell_it->id().template to_binary<dim>();
        if(this->n_mpi_processes > 1)
          owned_bin_to_slot[owned_bin_ids[c]] = c;
        if(dof_signs_needed)
        {
          dealii::FETools::get_dof_sign_changes(
            fe, typename dealii::Triangulation<dim>::cell_iterator(cell_it), owned_signs[c]);
        }
        else
        {
          owned_signs[c].assign(n_dofs, 1.0);
        }
        raw_vol[c].reinit(n_dofs, n_dofs);
      }
    }

    IntegratorCell integrator(*this->matrix_free, this->data.dof_index, this->data.quad_index);
    for(unsigned int batch = 0; batch < n_batches; ++batch)
    {
      unsigned int const n_filled = this->matrix_free->n_active_entries_per_cell_batch(batch);
      this->reinit_cell(integrator, batch);

      for(unsigned int j = 0; j < n_dofs; ++j)
      {
        this->create_standard_basis(j, integrator);
        integrator.evaluate(this->integrator_flags.cell_evaluate);
        this->do_cell_integral(integrator);
        integrator.integrate(this->integrator_flags.cell_integrate);

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const c = batch * vectorization_length + v;
          for(unsigned int i = 0; i < n_dofs; ++i)
            raw_vol[c](i, j) += static_cast<double>(integrator.begin_dof_values()[i][v]);
        }
      }
    }

    dealii::FullMatrix<double>       M_vol_II(n_I, n_I);
    Schwarz::CondensedFlatLU<double> lu_vol, lu_vol_T;
    std::vector<double>              col_buf(n_I);

    for(unsigned int c = 0; c < n_cells; ++c)
    {
      if(not owned_active[c])
        continue;

      auto const & signs = owned_signs[c];
      auto &       M_c   = M_1side[c];
      M_c.reinit(n_dofs, n_dofs);
      for(unsigned int i = 0; i < n_dofs; ++i)
      {
        unsigned int const fi = lex[i];
        double const       si = signs[fi];
        for(unsigned int j = 0; j < n_dofs; ++j)
        {
          unsigned int const fj = lex[j];
          M_c(fi, fj)           = si * signs[fj] * raw_vol[c](i, j);
        }
      }
      raw_vol[c].reinit(0, 0);

      owned_W[c].reinit(n_I, n_F);
      owned_V[c].reinit(n_I, n_F);
      if(n_I > 0)
      {
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int j = 0; j < n_I; ++j)
            M_vol_II(i, j) = M_c(n_F + i, n_F + j);

        lu_vol.factor(M_vol_II, false);
        lu_vol_T.factor(M_vol_II, true);

        for(unsigned int b = 0; b < n_F; ++b)
        {
          for(unsigned int i = 0; i < n_I; ++i)
            col_buf[i] = M_c(n_F + i, b);
          lu_vol.solve(col_buf.data());
          for(unsigned int i = 0; i < n_I; ++i)
            owned_W[c](i, b) = col_buf[i];

          for(unsigned int i = 0; i < n_I; ++i)
            col_buf[i] = M_c(b, n_F + i);
          lu_vol_T.solve(col_buf.data());
          for(unsigned int i = 0; i < n_I; ++i)
            owned_V[c](i, b) = col_buf[i];
        }
      }
    }
  }

  // Exchange owned signs and volume-harmonic extensions W_c, V_c for ghost
  // exterior cells of MatrixFree inner face batches.
  std::map<unsigned int, CellBinId>                  ghost_bin_ids;
  std::map<unsigned int, unsigned int>               ghost_owners;
  std::map<unsigned int, std::vector<double>>        ghost_signs;
  std::map<unsigned int, dealii::FullMatrix<double>> ghost_W;
  std::map<unsigned int, dealii::FullMatrix<double>> ghost_V;
  std::map<unsigned int, dealii::FullMatrix<double>> ghost_M_1side;

  if(this->n_mpi_processes > 1 and this->evaluate_face_integrals() and this->is_dg)
  {
    unsigned int const n_inner = this->matrix_free->n_inner_face_batches();
    std::map<unsigned int, std::vector<CellBinId>>    req_ids;
    std::map<unsigned int, std::vector<unsigned int>> req_slots;

    for(unsigned int face = 0; face < n_inner; ++face)
    {
      unsigned int const n_filled  = this->matrix_free->n_active_entries_per_face_batch(face);
      auto const &       face_info = this->matrix_free->get_face_info(face);
      for(unsigned int v = 0; v < n_filled; ++v)
      {
        unsigned int const c_p = face_info.cells_exterior[v];
        if(c_p >= n_cells and ghost_bin_ids.find(c_p) == ghost_bin_ids.end())
        {
          auto const         it_p = this->matrix_free->get_cell_iterator(c_p / vectorization_length,
                                                                 c_p % vectorization_length,
                                                                 this->data.dof_index);
          unsigned int const owner =
            this->is_mg ? it_p->level_subdomain_id() : it_p->subdomain_id();
          CellBinId const bin_p = it_p->id().template to_binary<dim>();
          ghost_bin_ids[c_p]    = bin_p;
          ghost_owners[c_p]     = owner;
          req_ids[owner].push_back(bin_p);
          req_slots[owner].push_back(c_p);
        }
      }
    }

    auto const         recv_reqs = dealii::Utilities::MPI::some_to_some(mpi_comm, req_ids);
    unsigned int const stride    = n_dofs + 2 * n_I * n_F;
    std::map<unsigned int, std::vector<double>> reply_buf;
    for(auto const & [dest_rank, ids] : recv_reqs)
    {
      auto & buf = reply_buf[dest_rank];
      buf.resize(ids.size() * stride);
      for(unsigned int k = 0; k < ids.size(); ++k)
      {
        unsigned int const slot   = owned_bin_to_slot.at(ids[k]);
        double *           cursor = buf.data() + k * stride;
        for(unsigned int i = 0; i < n_dofs; ++i)
          cursor[i] = owned_signs[slot][i];
        cursor += n_dofs;
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int b = 0; b < n_F; ++b)
            cursor[i * n_F + b] = owned_W[slot](i, b);
        cursor += n_I * n_F;
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int b = 0; b < n_F; ++b)
            cursor[i * n_F + b] = owned_V[slot](i, b);
      }
    }

    auto const recv_replies = dealii::Utilities::MPI::some_to_some(mpi_comm, reply_buf);
    for(auto const & [src_rank, buf] : recv_replies)
    {
      auto const & slots = req_slots.at(src_rank);
      AssertDimension(buf.size(), slots.size() * stride);
      for(unsigned int k = 0; k < slots.size(); ++k)
      {
        unsigned int const c_p    = slots[k];
        double const *     cursor = buf.data() + k * stride;
        ghost_signs[c_p].assign(cursor, cursor + n_dofs);
        cursor += n_dofs;
        auto & gW = ghost_W[c_p];
        gW.reinit(n_I, n_F);
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int b = 0; b < n_F; ++b)
            gW(i, b) = cursor[i * n_F + b];
        cursor += n_I * n_F;
        auto & gV = ghost_V[c_p];
        gV.reinit(n_I, n_F);
        for(unsigned int i = 0; i < n_I; ++i)
          for(unsigned int b = 0; b < n_F; ++b)
            gV(i, b) = cursor[i * n_F + b];
      }
    }
  }

  auto get_bin_id = [&](unsigned int const c) -> CellBinId const & {
    return (c < n_cells) ? owned_bin_ids[c] : ghost_bin_ids.at(c);
  };
  auto get_signs = [&](unsigned int const c) -> std::vector<double> const & {
    return (c < n_cells) ? owned_signs[c] : ghost_signs.at(c);
  };
  auto get_W = [&](unsigned int const c) -> dealii::FullMatrix<double> const & {
    return (c < n_cells) ? owned_W[c] : ghost_W.at(c);
  };
  auto get_V = [&](unsigned int const c) -> dealii::FullMatrix<double> const & {
    return (c < n_cells) ? owned_V[c] : ghost_V.at(c);
  };
  auto get_M_1side = [&](unsigned int const c) -> dealii::FullMatrix<double> & {
    if(c < n_cells)
      return M_1side[c];
    auto & m = ghost_M_1side[c];
    if(m.m() == 0)
      m.reinit(n_dofs, n_dofs);
    return m;
  };

  dealii::FullMatrix<double> temp_B_E(n_dofs, n_F);
  auto compress_skeleton_block = [&](dealii::FullMatrix<double> const & V_left,
                                     dealii::FullMatrix<double> const & B,
                                     dealii::FullMatrix<double> const & W_right,
                                     dealii::FullMatrix<double> &       S_out) {
    S_out.reinit(n_F, n_F);
    if(n_I == 0)
    {
      for(unsigned int a = 0; a < n_F; ++a)
        for(unsigned int b = 0; b < n_F; ++b)
          S_out(a, b) = B(a, b);
      return;
    }

    for(unsigned int r = 0; r < n_dofs; ++r)
      for(unsigned int b = 0; b < n_F; ++b)
      {
        double sum = B(r, b);
        for(unsigned int j = 0; j < n_I; ++j)
          sum -= B(r, n_F + j) * W_right(j, b);
        temp_B_E(r, b) = sum;
      }

    for(unsigned int a = 0; a < n_F; ++a)
      for(unsigned int b = 0; b < n_F; ++b)
      {
        double sum = temp_B_E(a, b);
        for(unsigned int i = 0; i < n_I; ++i)
          sum -= V_left(i, a) * temp_B_E(n_F + i, b);
        S_out(a, b) = sum;
      }
  };

  // 2) Interior and homogeneous boundary face integrals, compressing the four
  //    two-sided SIPG face blocks onto the harmonic face-skeleton space.
  out.face_blocks.clear();
  out.has_face_integrals = this->evaluate_face_integrals();
  if(this->evaluate_face_integrals())
  {
    unsigned int const n_inner    = this->matrix_free->n_inner_face_batches();
    unsigned int const n_boundary = this->matrix_free->n_boundary_face_batches();

    IntegratorFace integrator_m(*this->matrix_free,
                                true,
                                this->data.dof_index,
                                this->data.quad_index);
    IntegratorFace integrator_p(*this->matrix_free,
                                false,
                                this->data.dof_index,
                                this->data.quad_index);

    if(this->is_dg)
    {
      out.face_blocks.reserve(n_inner * vectorization_length);
      std::array<dealii::FullMatrix<double>, vectorization_length> B_mm;
      std::array<dealii::FullMatrix<double>, vectorization_length> B_pm;
      std::array<dealii::FullMatrix<double>, vectorization_length> B_mp;
      std::array<dealii::FullMatrix<double>, vectorization_length> B_pp;

      for(unsigned int face = 0; face < n_inner; ++face)
      {
        unsigned int const n_filled  = this->matrix_free->n_active_entries_per_face_batch(face);
        auto const &       face_info = this->matrix_free->get_face_info(face);

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          B_mm[v].reinit(n_dofs, n_dofs);
          B_pm[v].reinit(n_dofs, n_dofs);
          B_mp[v].reinit(n_dofs, n_dofs);
          B_pp[v].reinit(n_dofs, n_dofs);
        }

        this->reinit_face(integrator_m, integrator_p, face);

        for(unsigned int j = 0; j < n_dofs; ++j)
        {
          unsigned int const fj = lex[j];
          this->create_standard_basis(j, integrator_m, integrator_p);
          integrator_m.evaluate(this->integrator_flags.face_evaluate);
          integrator_p.evaluate(this->integrator_flags.face_evaluate);
          this->do_face_integral(integrator_m, integrator_p);
          integrator_m.integrate(this->integrator_flags.face_integrate);
          integrator_p.integrate(this->integrator_flags.face_integrate);

          for(unsigned int v = 0; v < n_filled; ++v)
          {
            unsigned int const c_m     = face_info.cells_interior[v];
            unsigned int const c_p     = face_info.cells_exterior[v];
            auto const &       signs_m = get_signs(c_m);
            auto const &       signs_p = get_signs(c_p);
            double const       sj_m    = signs_m[fj];
            for(unsigned int i = 0; i < n_dofs; ++i)
            {
              unsigned int const fi = lex[i];
              B_mm[v](fi, fj) +=
                signs_m[fi] * sj_m * static_cast<double>(integrator_m.begin_dof_values()[i][v]);
              B_pm[v](fi, fj) +=
                signs_p[fi] * sj_m * static_cast<double>(integrator_p.begin_dof_values()[i][v]);
            }
          }
        }

        for(unsigned int j = 0; j < n_dofs; ++j)
        {
          unsigned int const fj = lex[j];
          this->create_standard_basis(j, integrator_p, integrator_m);
          integrator_m.evaluate(this->integrator_flags.face_evaluate);
          integrator_p.evaluate(this->integrator_flags.face_evaluate);
          this->do_face_integral(integrator_m, integrator_p);
          integrator_m.integrate(this->integrator_flags.face_integrate);
          integrator_p.integrate(this->integrator_flags.face_integrate);

          for(unsigned int v = 0; v < n_filled; ++v)
          {
            unsigned int const c_m     = face_info.cells_interior[v];
            unsigned int const c_p     = face_info.cells_exterior[v];
            auto const &       signs_m = get_signs(c_m);
            auto const &       signs_p = get_signs(c_p);
            double const       sj_p    = signs_p[fj];
            for(unsigned int i = 0; i < n_dofs; ++i)
            {
              unsigned int const fi = lex[i];
              B_pp[v](fi, fj) +=
                signs_p[fi] * sj_p * static_cast<double>(integrator_p.begin_dof_values()[i][v]);
              B_mp[v](fi, fj) +=
                signs_m[fi] * sj_p * static_cast<double>(integrator_m.begin_dof_values()[i][v]);
            }
          }
        }

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const c_m = face_info.cells_interior[v];
          unsigned int const c_p = face_info.cells_exterior[v];
          get_M_1side(c_m).add(1.0, B_mm[v]);
          get_M_1side(c_p).add(1.0, B_pp[v]);

          dealii::FullMatrix<double> S_mp, S_pm;
          compress_skeleton_block(get_V(c_m), B_mp[v], get_W(c_p), S_mp);
          compress_skeleton_block(get_V(c_p), B_pm[v], get_W(c_m), S_pm);

          CellBinId const & bin_m = get_bin_id(c_m);
          CellBinId const & bin_p = get_bin_id(c_p);
          typename Schwarz::HDivCondensedOperatorData<dim>::InteriorFaceBlock fb;
          if(bin_m < bin_p)
          {
            fb.cell_lo = bin_m;
            fb.cell_hi = bin_p;
            fb.S_lo_hi = std::move(S_mp);
            fb.S_hi_lo = std::move(S_pm);
          }
          else
          {
            fb.cell_lo = bin_p;
            fb.cell_hi = bin_m;
            fb.S_lo_hi = std::move(S_pm);
            fb.S_hi_lo = std::move(S_mp);
          }
          out.face_blocks.push_back(std::move(fb));
        }
      }
    }

    for(unsigned int face = n_inner; face < n_inner + n_boundary; ++face)
    {
      unsigned int const n_filled  = this->matrix_free->n_active_entries_per_face_batch(face);
      auto const &       face_info = this->matrix_free->get_face_info(face);
      auto const         bid       = this->matrix_free->get_boundary_id(face);

      this->reinit_boundary_face(integrator_m, face);

      for(unsigned int j = 0; j < n_dofs; ++j)
      {
        unsigned int const fj = lex[j];
        this->create_standard_basis(j, integrator_m);
        integrator_m.evaluate(this->integrator_flags.face_evaluate);
        if(this->is_dg)
          this->do_boundary_integral(integrator_m, OperatorType::homogeneous, bid);
        else
          this->do_boundary_integral_continuous(integrator_m, OperatorType::homogeneous, face, bid);
        integrator_m.integrate(this->integrator_flags.face_integrate);

        for(unsigned int v = 0; v < n_filled; ++v)
        {
          unsigned int const c_m = face_info.cells_interior[v];
          if(c_m < n_cells)
          {
            auto const & signs_m = owned_signs[c_m];
            double const sj_m    = signs_m[fj];
            for(unsigned int i = 0; i < n_dofs; ++i)
            {
              unsigned int const fi = lex[i];
              M_1side[c_m](fi, fj) +=
                signs_m[fi] * sj_m * static_cast<double>(integrator_m.begin_dof_values()[i][v]);
            }
          }
        }
      }
    }
  }

  // 3) Return exterior rank-boundary face diagonal contributions to their
  //    owning ranks and finalize compressed skeleton and bubble blocks.
  if(this->n_mpi_processes > 1)
  {
    using GhostPacket = std::pair<CellBinId, std::vector<double>>;
    std::map<unsigned int, std::vector<GhostPacket>> send_packets;
    for(auto & [c_ghost, gmat] : ghost_M_1side)
    {
      std::vector<double> flat(n_dofs * n_dofs);
      for(unsigned int fi = 0; fi < n_dofs; ++fi)
        for(unsigned int fj = 0; fj < n_dofs; ++fj)
          flat[fi * n_dofs + fj] = gmat(fi, fj);
      gmat.reinit(0, 0);
      send_packets[ghost_owners.at(c_ghost)].emplace_back(ghost_bin_ids.at(c_ghost),
                                                          std::move(flat));
    }

    auto const recv_packets = dealii::Utilities::MPI::some_to_some(mpi_comm, send_packets);
    for(auto const & [src_rank, packets] : recv_packets)
    {
      (void)src_rank;
      for(auto const & [bin_id, flat] : packets)
      {
        (void)tria;
        unsigned int const slot = owned_bin_to_slot.at(bin_id);
        auto &             dst  = M_1side[slot];
        for(unsigned int fi = 0; fi < n_dofs; ++fi)
          for(unsigned int fj = 0; fj < n_dofs; ++fj)
            dst(fi, fj) += flat[fi * n_dofs + fj];
      }
    }
  }

  out.cell_S_diag.assign(n_cells, dealii::FullMatrix<double>());
  out.cell_M_II.assign(n_cells, dealii::FullMatrix<double>());
  for(unsigned int c = 0; c < n_cells; ++c)
  {
    if(not owned_active[c])
      continue;

    out.cell_M_II[c].reinit(n_I, n_I);
    for(unsigned int i = 0; i < n_I; ++i)
      for(unsigned int j = 0; j < n_I; ++j)
        out.cell_M_II[c](i, j) = M_1side[c](n_F + i, n_F + j);

    compress_skeleton_block(owned_V[c], M_1side[c], owned_W[c], out.cell_S_diag[c]);
    M_1side[c].reinit(0, 0);
  }
  out.cell_W = std::move(owned_W);
  out.cell_V = std::move(owned_V);
}

template<int dim, typename Number, int n_components>
std::vector<dealii::Tensor<1, dim>>
OperatorBase<dim, Number, n_components>::get_transport_velocity_at_vertices() const
{
  AssertThrow(false, dealii::ExcMessage("This operator does not provide a transport velocity."));

  return {};
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::apply_patch_operator(
  BlockVectorType &                         dst,
  BlockVectorType const &                   src,
  Schwarz::PatchLayout<dim, Number> const & layout) const
{
  AssertThrow(is_dg and layout.has_copies(),
              dealii::ExcMessage("Matrix-free patch operators are only implemented for DG."));

  unsigned int const n_copies = layout.n_copies;
  AssertDimension(src.n_blocks(), n_copies);
  AssertDimension(dst.n_blocks(), n_copies);

  auto const cell_operation = [&](dealii::MatrixFree<dim, Number> const & matrix_free,
                                  BlockVectorType &                       dst,
                                  BlockVectorType const &                 src,
                                  Range const &                           range) {
    IntegratorCell integrator(matrix_free, range, this->data.dof_index, this->data.quad_index);

    for(unsigned int cell = range.first; cell < range.second; ++cell)
    {
      this->reinit_cell(integrator, cell);

      for(unsigned int i = 0; i < n_copies; ++i)
      {
        integrator.gather_evaluate(src.block(i), integrator_flags.cell_evaluate);
        this->do_cell_integral(integrator);
        integrator.integrate_scatter(integrator_flags.cell_integrate, dst.block(i));
      }
    }
  };

  auto const face_operation = [&](dealii::MatrixFree<dim, Number> const & matrix_free,
                                  BlockVectorType &                       dst,
                                  BlockVectorType const &                 src,
                                  Range const &                           range) {
    IntegratorFace integrator_m(
      matrix_free, range, true, this->data.dof_index, this->data.quad_index);
    IntegratorFace integrator_p(
      matrix_free, range, false, this->data.dof_index, this->data.quad_index);

    std::vector<LocalVector> src_m, src_p, dst_m, dst_p;

    for(unsigned int face = range.first; face < range.second; ++face)
    {
      this->reinit_face(integrator_m, integrator_p, face);

      if(layout.face_coupling_is_uniform[face])
      {
        Schwarz::PatchFaceCoupling const & coupling = layout.face_couplings[face];

        // copies of the same patch on both sides of the face
        for(auto const & [i, j] : coupling.coupled)
        {
          integrator_m.gather_evaluate(src.block(i), integrator_flags.face_evaluate);
          integrator_p.gather_evaluate(src.block(j), integrator_flags.face_evaluate);

          this->do_face_integral(integrator_m, integrator_p);

          integrator_m.integrate_scatter(integrator_flags.face_integrate, dst.block(i));
          integrator_p.integrate_scatter(integrator_flags.face_integrate, dst.block(j));
        }

        // copies whose patch ends at the face: zero values on the other side
        for(unsigned int const i : coupling.uncoupled_interior)
        {
          integrator_m.gather_evaluate(src.block(i), integrator_flags.face_evaluate);
          this->do_face_int_integral(integrator_m, integrator_p);
          integrator_m.integrate_scatter(integrator_flags.face_integrate, dst.block(i));
        }

        for(unsigned int const j : coupling.uncoupled_exterior)
        {
          integrator_p.gather_evaluate(src.block(j), integrator_flags.face_evaluate);
          this->do_face_ext_integral(integrator_m, integrator_p);
          integrator_p.integrate_scatter(integrator_flags.face_integrate, dst.block(j));
        }
        continue;
      }

      // Mixed / hanging-subface SIMD batch: gather per-copy cell values once,
      // route active SIMD lanes through their per-lane couplings, and scatter.
      unsigned int const dpc      = integrator_m.dofs_per_cell;
      unsigned int const n_active = matrix_free.n_active_entries_per_face_batch(face);
      auto const &       lanes    = layout.face_couplings_lanes[face];

      if(src_m.empty())
      {
        src_m.resize(n_copies, LocalVector(dpc));
        src_p.resize(n_copies, LocalVector(dpc));
        dst_m.resize(n_copies, LocalVector(dpc));
        dst_p.resize(n_copies, LocalVector(dpc));
      }

      for(unsigned int i = 0; i < n_copies; ++i)
      {
        integrator_m.read_dof_values(src.block(i));
        for(unsigned int d = 0; d < dpc; ++d)
        {
          src_m[i][d] = integrator_m.begin_dof_values()[d];
          dst_m[i][d] = dealii::VectorizedArray<Number>();
        }

        integrator_p.read_dof_values(src.block(i));
        for(unsigned int d = 0; d < dpc; ++d)
        {
          src_p[i][d] = integrator_p.begin_dof_values()[d];
          dst_p[i][d] = dealii::VectorizedArray<Number>();
        }
      }

      unsigned int max_coupled     = 0;
      unsigned int max_uncoupled_m = 0;
      unsigned int max_uncoupled_p = 0;
      for(unsigned int v = 0; v < n_active; ++v)
      {
        max_coupled = std::max<unsigned int>(max_coupled, lanes[v].coupled.size());
        max_uncoupled_m =
          std::max<unsigned int>(max_uncoupled_m, lanes[v].uncoupled_interior.size());
        max_uncoupled_p =
          std::max<unsigned int>(max_uncoupled_p, lanes[v].uncoupled_exterior.size());
      }

      for(unsigned int k = 0; k < max_coupled; ++k)
      {
        for(unsigned int d = 0; d < dpc; ++d)
        {
          integrator_m.begin_dof_values()[d] = dealii::VectorizedArray<Number>();
          integrator_p.begin_dof_values()[d] = dealii::VectorizedArray<Number>();
        }
        for(unsigned int v = 0; v < n_active; ++v)
        {
          if(k < lanes[v].coupled.size())
          {
            auto const [im, ip] = lanes[v].coupled[k];
            for(unsigned int d = 0; d < dpc; ++d)
            {
              integrator_m.begin_dof_values()[d][v] = src_m[im][d][v];
              integrator_p.begin_dof_values()[d][v] = src_p[ip][d][v];
            }
          }
        }

        integrator_m.evaluate(integrator_flags.face_evaluate);
        integrator_p.evaluate(integrator_flags.face_evaluate);
        this->do_face_integral(integrator_m, integrator_p);
        integrator_m.integrate(integrator_flags.face_integrate);
        integrator_p.integrate(integrator_flags.face_integrate);

        for(unsigned int v = 0; v < n_active; ++v)
        {
          if(k < lanes[v].coupled.size())
          {
            auto const [im, ip] = lanes[v].coupled[k];
            for(unsigned int d = 0; d < dpc; ++d)
            {
              dst_m[im][d][v] += integrator_m.begin_dof_values()[d][v];
              dst_p[ip][d][v] += integrator_p.begin_dof_values()[d][v];
            }
          }
        }
      }

      for(unsigned int k = 0; k < max_uncoupled_m; ++k)
      {
        for(unsigned int d = 0; d < dpc; ++d)
          integrator_m.begin_dof_values()[d] = dealii::VectorizedArray<Number>();
        for(unsigned int v = 0; v < n_active; ++v)
        {
          if(k < lanes[v].uncoupled_interior.size())
          {
            unsigned int const im = lanes[v].uncoupled_interior[k];
            for(unsigned int d = 0; d < dpc; ++d)
              integrator_m.begin_dof_values()[d][v] = src_m[im][d][v];
          }
        }

        integrator_m.evaluate(integrator_flags.face_evaluate);
        this->do_face_int_integral(integrator_m, integrator_p);
        integrator_m.integrate(integrator_flags.face_integrate);

        for(unsigned int v = 0; v < n_active; ++v)
        {
          if(k < lanes[v].uncoupled_interior.size())
          {
            unsigned int const im = lanes[v].uncoupled_interior[k];
            for(unsigned int d = 0; d < dpc; ++d)
              dst_m[im][d][v] += integrator_m.begin_dof_values()[d][v];
          }
        }
      }

      for(unsigned int k = 0; k < max_uncoupled_p; ++k)
      {
        for(unsigned int d = 0; d < dpc; ++d)
          integrator_p.begin_dof_values()[d] = dealii::VectorizedArray<Number>();
        for(unsigned int v = 0; v < n_active; ++v)
        {
          if(k < lanes[v].uncoupled_exterior.size())
          {
            unsigned int const ip = lanes[v].uncoupled_exterior[k];
            for(unsigned int d = 0; d < dpc; ++d)
              integrator_p.begin_dof_values()[d][v] = src_p[ip][d][v];
          }
        }

        integrator_p.evaluate(integrator_flags.face_evaluate);
        this->do_face_ext_integral(integrator_m, integrator_p);
        integrator_p.integrate(integrator_flags.face_integrate);

        for(unsigned int v = 0; v < n_active; ++v)
        {
          if(k < lanes[v].uncoupled_exterior.size())
          {
            unsigned int const ip = lanes[v].uncoupled_exterior[k];
            for(unsigned int d = 0; d < dpc; ++d)
              dst_p[ip][d][v] += integrator_p.begin_dof_values()[d][v];
          }
        }
      }

      for(unsigned int i = 0; i < n_copies; ++i)
      {
        for(unsigned int d = 0; d < dpc; ++d)
          integrator_m.begin_dof_values()[d] = dst_m[i][d];
        integrator_m.distribute_local_to_global(dst.block(i));

        for(unsigned int d = 0; d < dpc; ++d)
          integrator_p.begin_dof_values()[d] = dst_p[i][d];
        integrator_p.distribute_local_to_global(dst.block(i));
      }
    }
  };

  auto const boundary_operation = [&](dealii::MatrixFree<dim, Number> const & matrix_free,
                                      BlockVectorType &                       dst,
                                      BlockVectorType const &                 src,
                                      Range const &                           range) {
    IntegratorFace integrator_m(
      matrix_free, range, true, this->data.dof_index, this->data.quad_index);

    for(unsigned int face = range.first; face < range.second; ++face)
    {
      this->reinit_boundary_face(integrator_m, face);

      for(unsigned int i = 0; i < n_copies; ++i)
      {
        integrator_m.gather_evaluate(src.block(i), integrator_flags.face_evaluate);
        do_boundary_integral(integrator_m,
                             OperatorType::homogeneous,
                             matrix_free.get_boundary_id(face));
        integrator_m.integrate_scatter(integrator_flags.face_integrate, dst.block(i));
      }
    }
  };

  if(evaluate_face_integrals())
  {
    AssertThrow(layout.face_couplings.size() == matrix_free->n_inner_face_batches(),
                dealii::ExcMessage("Face couplings do not match the interior faces."));

    matrix_free->template loop<BlockVectorType, BlockVectorType>(
      cell_operation, face_operation, boundary_operation, dst, src, true /* zero_dst_vector */);
  }
  else
  {
    matrix_free->template cell_loop<BlockVectorType, BlockVectorType>(cell_operation,
                                                                      dst,
                                                                      src,
                                                                      true /* zero_dst_vector */);
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::compute_cell_quadratic_forms(
  unsigned int const               cell,
  std::vector<LocalVector> const & vectors,
  LocalVector &                    forms) const
{
  IntegratorCell integrator(*matrix_free, this->data.dof_index, this->data.quad_index);

  this->reinit_cell(integrator, cell);

  forms.resize_fast(vectors.size());
  for(unsigned int b = 0; b < vectors.size(); ++b)
  {
    AssertDimension(vectors[b].size(), integrator.dofs_per_cell);

    for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
      integrator.begin_dof_values()[i] = vectors[b][i];

    integrator.evaluate(integrator_flags.cell_evaluate);
    this->do_cell_integral(integrator);
    integrator.integrate(integrator_flags.cell_integrate);

    dealii::VectorizedArray<Number> form = 0.0;
    for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
      form += vectors[b][i] * integrator.begin_dof_values()[i];
    forms[b] = form;
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::compute_inner_face_quadratic_forms(
  unsigned int const               face,
  std::vector<LocalVector> const & vectors_m,
  std::vector<LocalVector> const & vectors_p,
  LocalVector &                    forms) const
{
  AssertDimension(vectors_m.size(), vectors_p.size());

  IntegratorFace integrator_m(*matrix_free, true, this->data.dof_index, this->data.quad_index);
  IntegratorFace integrator_p(*matrix_free, false, this->data.dof_index, this->data.quad_index);

  this->reinit_face(integrator_m, integrator_p, face);

  forms.resize_fast(vectors_m.size());
  for(unsigned int b = 0; b < vectors_m.size(); ++b)
  {
    for(unsigned int i = 0; i < integrator_m.dofs_per_cell; ++i)
      integrator_m.begin_dof_values()[i] = vectors_m[b][i];
    for(unsigned int i = 0; i < integrator_p.dofs_per_cell; ++i)
      integrator_p.begin_dof_values()[i] = vectors_p[b][i];

    integrator_m.evaluate(integrator_flags.face_evaluate);
    integrator_p.evaluate(integrator_flags.face_evaluate);

    this->do_face_integral(integrator_m, integrator_p);

    integrator_m.integrate(integrator_flags.face_integrate);
    integrator_p.integrate(integrator_flags.face_integrate);

    dealii::VectorizedArray<Number> form = 0.0;
    for(unsigned int i = 0; i < integrator_m.dofs_per_cell; ++i)
      form += vectors_m[b][i] * integrator_m.begin_dof_values()[i];
    for(unsigned int i = 0; i < integrator_p.dofs_per_cell; ++i)
      form += vectors_p[b][i] * integrator_p.begin_dof_values()[i];
    forms[b] = form;
  }
}

template<int dim, typename Number, int n_components>
void
OperatorBase<dim, Number, n_components>::compute_boundary_face_quadratic_forms(
  unsigned int const               face,
  std::vector<LocalVector> const & vectors,
  LocalVector &                    forms) const
{
  IntegratorFace integrator_m(*matrix_free, true, this->data.dof_index, this->data.quad_index);

  this->reinit_boundary_face(integrator_m, face);

  forms.resize_fast(vectors.size());
  for(unsigned int b = 0; b < vectors.size(); ++b)
  {
    for(unsigned int i = 0; i < integrator_m.dofs_per_cell; ++i)
      integrator_m.begin_dof_values()[i] = vectors[b][i];

    integrator_m.evaluate(integrator_flags.face_evaluate);
    do_boundary_integral(integrator_m,
                         OperatorType::homogeneous,
                         matrix_free->get_boundary_id(face));
    integrator_m.integrate(integrator_flags.face_integrate);

    dealii::VectorizedArray<Number> form = 0.0;
    for(unsigned int i = 0; i < integrator_m.dofs_per_cell; ++i)
      form += vectors[b][i] * integrator_m.begin_dof_values()[i];
    forms[b] = form;
  }
}

} // namespace ExaDG

#endif /* EXADG_OPERATORS_OPERATOR_BASE_TEMPLATES_H_ */
