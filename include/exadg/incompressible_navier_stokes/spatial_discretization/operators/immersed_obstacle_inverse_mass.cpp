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

// C/C++
#include <limits>

// ExaDG
#include <exadg/incompressible_navier_stokes/spatial_discretization/operators/immersed_obstacle_inverse_mass.h>
#include <exadg/matrix_free/integrators_mixed.h>
#include <exadg/solvers_and_preconditioners/utilities/identity_rows.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
namespace IncNS
{
template<int dim, typename Number>
ImmersedObstacleInverseMass<dim, Number>::ImmersedObstacleInverseMass(
  dealii::MatrixFree<dim, Number> const &       matrix_free,
  MassOperator<dim, dim, Number> const &        mass_operator,
  InverseMassOperator<dim, dim, Number> const & inverse_mass_operator,
  std::shared_ptr<Kernel const>                 kernel,
  Data const &                                  data)
  : matrix_free(matrix_free),
    mass_operator(mass_operator),
    inverse_mass_operator(inverse_mass_operator),
    kernel(kernel),
    data(data)
{
  if(not data.space_is_l2_conforming)
  {
    global_operator.inverse_mass = this;
    matrix_free.initialize_dof_vector(global_preconditioner.inverse_diagonal, data.dof_index);

    global_solver = std::make_shared<
      Krylov::KrylovSolver<GlobalOperator, PreconditionerBase<Number>, VectorType>>(
      global_operator, global_preconditioner, data.solver_data, true /* use_preconditioner */);
  }
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::set_scaling_factor_mass(double const factor)
{
  AssertThrow(factor > 0.0,
              dealii::ExcMessage(
                "The scaling factor of the time derivative term is not positive."));

  scaling_factor_mass = factor;
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::set_coefficients(
  dealii::AlignedVector<dealii::VectorizedArray<Number>> const & coefficients_in)
{
  coefficients = coefficients_in;
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::update()
{
  // The scaling factor is unknown before the first time step.
  if(scaling_factor_mass > 0.0 and
     (scaling_factor_mass != scaling_factor_mass_last or kernel->get_version() != kernel_version))
  {
    scaling_factor_mass_last = scaling_factor_mass;
    kernel_version           = kernel->get_version();
    ++version;

    if(data.space_is_l2_conforming)
      compute_cell_matrices();
    else
      compute_inverse_diagonal();
  }

  this->update_needed = false;
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::compute_cell_matrices()
{
  offsets.clear();
  matrices.clear();
  offsets_difference.clear();
  matrices_difference.clear();

  // values of the shape functions in the quadrature points, the same in all cells of a batch
  auto const get_shape_values = [](IntegratorCell & integrator) {
    dealii::FullMatrix<double> shape_values(integrator.n_q_points, integrator.dofs_per_component);
    for(unsigned int i = 0; i < shape_values.n(); ++i)
    {
      for(unsigned int j = 0; j < integrator.dofs_per_cell; ++j)
        integrator.begin_dof_values()[j] = Number(i == j ? 1.0 : 0.0);
      integrator.evaluate(dealii::EvaluationFlags::values);
      for(unsigned int q = 0; q < shape_values.m(); ++q)
        shape_values(q, i) = integrator.get_value(q)[0][0];
    }
    return shape_values;
  };

  CellIntegratorMixed<dim, dim, Number> integrator_mass(matrix_free,
                                                        data.dof_index,
                                                        data.quad_index);
  CellIntegratorMixed<dim, dim, Number> integrator_obstacle(matrix_free,
                                                            data.dof_index,
                                                            kernel->get_quad_index());

  for(unsigned int const cell : kernel->get_covered_batches())
  {
    if(cell >= matrix_free.n_cell_batches())
      continue;

    integrator_mass.reinit(cell);
    integrator_obstacle.reinit(cell);

    dealii::FullMatrix<double> const shape_mass     = get_shape_values(integrator_mass.get());
    dealii::FullMatrix<double> const shape_obstacle = get_shape_values(integrator_obstacle.get());
    unsigned int const               n_dofs         = shape_mass.n();

    offsets.push_back(matrices.size());
    matrices.resize(matrices.size() + n_dofs * n_dofs);

    dealii::FullMatrix<double>    matrix(n_dofs, n_dofs), inverse_mass(n_dofs, n_dofs);
    dealii::AlignedVector<scalar> difference(n_dofs * n_dofs);
    bool                          is_partly_covered = false;
    for(unsigned int v = 0; v < scalar::size(); ++v)
    {
      if(v < matrix_free.n_active_entries_per_cell_batch(cell))
      {
        dealii::FullMatrix<double> tmp(shape_obstacle.m(), n_dofs);
        kernel->get_matrix(cell, v).mmult(tmp, shape_obstacle);
        tmp /= scaling_factor_mass;
        shape_obstacle.Tmmult(matrix, tmp);

        tmp = shape_mass;
        for(unsigned int q = 0; q < tmp.m(); ++q)
          for(unsigned int i = 0; i < n_dofs; ++i)
            tmp(q, i) *= integrator_mass.get().JxW(q)[v];
        shape_mass.Tmmult(inverse_mass, tmp);
        matrix.add(1.0, inverse_mass);

        matrix.gauss_jordan();

        if(coefficients.size() > 0)
        {
          inverse_mass.gauss_jordan();
          double const tolerance = 1.e-6 * inverse_mass.linfty_norm();

          inverse_mass *= -coefficients[cell][v];
          inverse_mass.add(1.0, matrix);
          if(inverse_mass.linfty_norm() > tolerance)
          {
            is_partly_covered = true;
            for(unsigned int i = 0; i < n_dofs; ++i)
              for(unsigned int j = 0; j < n_dofs; ++j)
                difference[i * n_dofs + j][v] = inverse_mass(i, j);
          }
        }
      }
      else
      {
        matrix = 0.0;
      }

      for(unsigned int i = 0; i < n_dofs; ++i)
        for(unsigned int j = 0; j < n_dofs; ++j)
          matrices[offsets.back() + i * n_dofs + j][v] = matrix(i, j);
    }

    offsets_difference.push_back(is_partly_covered ? matrices_difference.size() :
                                                     std::numeric_limits<std::size_t>::max());
    if(is_partly_covered)
      for(auto const & entry : difference)
        matrices_difference.push_back(entry);
  }

  difference_is_nonzero =
    dealii::Utilities::MPI::max(static_cast<unsigned int>(matrices_difference.size() > 0),
                                matrix_free.get_dof_handler().get_mpi_communicator()) > 0;
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::compute_inverse_diagonal()
{
  VectorType & diagonal = global_preconditioner.inverse_diagonal;

  mass_operator.calculate_diagonal(diagonal);
  kernel->add_diagonal(diagonal, 1.0 / scaling_factor_mass);
  for(unsigned int i = 0; i < diagonal.locally_owned_size(); ++i)
    diagonal.local_element(i) = diagonal.local_element(i) > Number(0.0) ?
                                  Number(1.0) / diagonal.local_element(i) :
                                  Number(1.0);
  if(data.identity_rows != nullptr)
    for(auto const row : *data.identity_rows)
      diagonal(row) = Number(1.0);
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::vmult(VectorType & dst, VectorType const & src) const
{
  apply(dst, src);
}

template<int dim, typename Number>
unsigned int
ImmersedObstacleInverseMass<dim, Number>::apply(VectorType & dst, VectorType const & src) const
{
  ProfilerScope const scope("Inverse mass");

  if(&dst == &src)
  {
    VectorType const src_copy(src);
    return apply(dst, src_copy);
  }

  AssertThrow(scaling_factor_mass > 0.0,
              dealii::ExcMessage("The scaling factor of the time derivative term is not set."));

  if(not data.space_is_l2_conforming)
  {
    // The initial guess has to contain the values of the identity rows.
    dst = 0.0;
    if(data.identity_rows != nullptr)
      copy_identity_rows(dst, src, *data.identity_rows);
    return global_solver->solve(dst, src);
  }

  inverse_mass_operator.apply(dst, src);

  apply_cell_matrices(dst, src, offsets, matrices);

  return 0;
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::apply_difference(VectorType &       dst,
                                                           VectorType const & src) const
{
  dst = 0.0;
  apply_cell_matrices(dst, src, offsets_difference, matrices_difference);
}

template<int dim, typename Number>
std::vector<std::pair<unsigned int, dealii::VectorizedArray<Number> const *>>
ImmersedObstacleInverseMass<dim, Number>::get_matrices_difference() const
{
  std::vector<std::pair<unsigned int, scalar const *>> result;

  unsigned int index = 0;
  for(unsigned int const cell : kernel->get_covered_batches())
  {
    if(cell >= matrix_free.n_cell_batches() or index >= offsets_difference.size())
      continue;

    std::size_t const offset = offsets_difference[index++];
    if(offset != std::numeric_limits<std::size_t>::max())
      result.push_back({cell, matrices_difference.data() + offset});
  }

  return result;
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::apply_cell_matrices(
  VectorType &                          dst,
  VectorType const &                    src,
  std::vector<std::size_t> const &      offsets_matrices,
  dealii::AlignedVector<scalar> const & matrices) const
{
  CellIntegratorMixed<dim, dim, Number> integrator_mixed(matrix_free,
                                                         data.dof_index,
                                                         data.quad_index);
  unsigned int                          index = 0;
  for(unsigned int const cell : kernel->get_covered_batches())
  {
    if(cell >= matrix_free.n_cell_batches())
      continue;

    std::size_t const offset = offsets_matrices[index++];
    if(offset == std::numeric_limits<std::size_t>::max())
      continue;

    integrator_mixed.reinit(cell);
    IntegratorCell &   integrator = integrator_mixed.get();
    unsigned int const n_dofs     = integrator.dofs_per_component;

    integrator.read_dof_values(src);
    dof_values.resize_fast(integrator.dofs_per_cell);
    for(unsigned int i = 0; i < integrator.dofs_per_cell; ++i)
      dof_values[i] = integrator.begin_dof_values()[i];

    scalar const * matrix = matrices.data() + offset;
    for(unsigned int d = 0; d < dim; ++d)
      for(unsigned int i = 0; i < n_dofs; ++i)
      {
        scalar sum = Number(0.0);
        for(unsigned int j = 0; j < n_dofs; ++j)
          sum += matrix[i * n_dofs + j] * dof_values[d * n_dofs + j];
        integrator.begin_dof_values()[d * n_dofs + i] = sum;
      }

    integrator.set_dof_values(dst);
  }
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::GlobalOperator::vmult(VectorType &       dst,
                                                                VectorType const & src) const
{
  inverse_mass->mass_operator.vmult(dst, src);
  inverse_mass->kernel->apply_add(dst, src, 1.0 / inverse_mass->scaling_factor_mass);
  if(inverse_mass->data.identity_rows != nullptr)
    copy_identity_rows(dst, src, *inverse_mass->data.identity_rows);
}

template<int dim, typename Number>
void
ImmersedObstacleInverseMass<dim, Number>::GlobalPreconditioner::vmult(VectorType &       dst,
                                                                      VectorType const & src) const
{
  dst = src;
  dst.scale(inverse_diagonal);
}

template class ImmersedObstacleInverseMass<2, float>;
template class ImmersedObstacleInverseMass<2, double>;

template class ImmersedObstacleInverseMass<3, float>;
template class ImmersedObstacleInverseMass<3, double>;

} // namespace IncNS
} // namespace ExaDG
