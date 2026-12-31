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

// deal.II
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/multigrid/mg_transfer_global_coarsening.h>

// ExaDG
#include <exadg/solvers_and_preconditioners/multigrid/multigrid_algorithm.h>
#include <exadg/solvers_and_preconditioners/multigrid/smoothers/smoother_base.h>
#include <exadg/solvers_and_preconditioners/multigrid/transfer_base.h>
#include <exadg/solvers_and_preconditioners/portable/geometric_transfer.h>
#include <exadg/solvers_and_preconditioners/portable/multigrid.h>
#include <exadg/solvers_and_preconditioners/portable/patch_preconditioner.h>
#include <exadg/solvers_and_preconditioners/portable/polynomial_transfer.h>

namespace ExaDG
{
namespace Portable
{
namespace
{
/**
 * Transfer between two meshes for elements without tensor-product structure (e.g. simplices) and
 * for discontinuous elements. It is computed on the CPU, i.e. the vectors are copied. With
 * ph-multigrid (and a transfer to continuous elements first), this only concerns the levels of low
 * degree.
 */
template<int dim, typename Number>
class GeometricTransferHost
{
public:
  typedef VectorDevice<Number> VectorType;

  GeometricTransferHost(dealii::DoFHandler<dim> const &           dof_handler_fine,
                        dealii::DoFHandler<dim> const &           dof_handler_coarse,
                        dealii::AffineConstraints<Number> const & constraints_fine,
                        dealii::AffineConstraints<Number> const & constraints_coarse,
                        GroupPartitioner const &                  partitioner_fine,
                        GroupPartitioner const &                  partitioner_coarse)
    : partitioner_fine(partitioner_fine), partitioner_coarse(partitioner_coarse)
  {
    initialize_vector(fine, dof_handler_fine);
    initialize_vector(coarse, dof_handler_coarse);

    transfer.reinit_geometric_transfer(dof_handler_fine,
                                       dof_handler_coarse,
                                       constraints_fine,
                                       constraints_coarse);
  }

  void
  restrict_and_add(VectorType & dst, VectorType const & src) const
  {
    partitioner_fine.copy_to_host(fine, src);
    partitioner_coarse.copy_to_host(coarse, dst);
    transfer.restrict_and_add(coarse, fine);
    partitioner_coarse.copy_to_device(dst, coarse);
  }

  void
  prolongate_and_add(VectorType & dst, VectorType const & src) const
  {
    partitioner_coarse.copy_to_host(coarse, src);
    partitioner_fine.copy_to_host(fine, dst);
    transfer.prolongate_and_add(fine, coarse);
    partitioner_fine.copy_to_device(dst, fine);
  }

private:
  static void
  initialize_vector(VectorHost<Number> & vector, dealii::DoFHandler<dim> const & dof_handler)
  {
    vector.reinit(dof_handler.locally_owned_dofs(),
                  dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                  dof_handler.get_mpi_communicator());
  }

  GroupPartitioner const & partitioner_fine;
  GroupPartitioner const & partitioner_coarse;

  dealii::MGTwoLevelTransfer<dim, VectorHost<Number>> transfer;

  mutable VectorHost<Number> fine, coarse;
};

/**
 * Transfer between the levels: change of the mesh, of the degree, and from discontinuous to
 * continuous elements.
 */
template<int dim, typename Number>
class MultigridTransfer : public MultigridTransferBase<VectorDevice<Number>>
{
public:
  typedef VectorDevice<Number> VectorType;

  MultigridTransfer(
    dealii::MGLevelObject<std::shared_ptr<OperatorBase<Number>>> const &              operators,
    dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>> const &     dof_handlers,
    dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<Number>>> const & constraints)
  {
    reinit(operators, dof_handlers, constraints);
  }

  void
  reinit(
    dealii::MGLevelObject<std::shared_ptr<OperatorBase<Number>>> const &              operators,
    dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>> const &     dof_handlers,
    dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<Number>>> const & constraints)
  {
    unsigned int const min_level = operators.min_level();
    unsigned int const max_level = operators.max_level();

    geometric.resize(min_level, max_level);
    geometric_host.resize(min_level, max_level);
    polynomial.resize(min_level, max_level);

    for(unsigned int level = min_level + 1; level <= max_level; ++level)
    {
      dealii::DoFHandler<dim> const & fine   = *dof_handlers[level];
      dealii::DoFHandler<dim> const & coarse = *dof_handlers[level - 1];

      GroupPartitioner const & partitioner_fine   = operators[level]->get_group_partitioner();
      GroupPartitioner const & partitioner_coarse = operators[level - 1]->get_group_partitioner();

      bool const is_geometric = &fine.get_triangulation() != &coarse.get_triangulation();
      bool const is_continuous_tensor_product = fine.get_fe_collection().size() == 1 and
                                                fine.get_fe(0).reference_cell().is_hyper_cube() and
                                                fine.get_fe(0).n_dofs_per_vertex() > 0;

      if(is_geometric and not(is_continuous_tensor_product))
      {
        geometric_host[level] =
          std::make_shared<GeometricTransferHost<dim, Number>>(fine,
                                                               coarse,
                                                               *constraints[level],
                                                               *constraints[level - 1],
                                                               partitioner_fine,
                                                               partitioner_coarse);
      }
      else if(is_geometric)
      {
        geometric[level] = std::make_shared<GeometricTransfer<dim, Number>>();
        geometric[level]->reinit(fine,
                                 coarse,
                                 *constraints[level],
                                 *constraints[level - 1],
                                 partitioner_fine,
                                 partitioner_coarse);
      }
      else
      {
        polynomial[level] = std::make_shared<PolynomialTransfer<dim, Number>>();
        polynomial[level]->reinit(fine,
                                  coarse,
                                  *constraints[level],
                                  *constraints[level - 1],
                                  partitioner_fine,
                                  partitioner_coarse);
      }
    }
  }

  void
  interpolate(unsigned int const, VectorType &, VectorType const &) const final
  {
    AssertThrow(false, dealii::ExcMessage("Not implemented on the device."));
  }

  void
  restrict_and_add(unsigned int const level, VectorType & dst, VectorType const & src) const final
  {
    if(geometric[level] != nullptr)
      geometric[level]->restrict_and_add(dst, src);
    else if(geometric_host[level] != nullptr)
      geometric_host[level]->restrict_and_add(dst, src);
    else
      polynomial[level]->restrict_and_add(dst, src);
  }

  void
  prolongate_and_add(unsigned int const level, VectorType & dst, VectorType const & src) const final
  {
    if(geometric[level] != nullptr)
      geometric[level]->prolongate_and_add(dst, src);
    else if(geometric_host[level] != nullptr)
      geometric_host[level]->prolongate_and_add(dst, src);
    else
      polynomial[level]->prolongate_and_add(dst, src);
  }

private:
  dealii::MGLevelObject<std::shared_ptr<GeometricTransfer<dim, Number>>>     geometric;
  dealii::MGLevelObject<std::shared_ptr<GeometricTransferHost<dim, Number>>> geometric_host;
  dealii::MGLevelObject<std::shared_ptr<PolynomialTransfer<dim, Number>>>    polynomial;
};

/**
 * Inverse diagonal of the operator.
 */
template<typename Number>
class PointJacobi : public SmootherPreconditionerBase<Number>
{
public:
  typedef VectorDevice<Number> VectorType;

  PointJacobi(std::shared_ptr<OperatorBase<Number>> underlying_operator)
    : underlying_operator(underlying_operator)
  {
  }

  void
  update() final
  {
    underlying_operator->calculate_inverse_diagonal();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    underlying_operator->get_inverse_diagonal()->vmult(dst, src);
  }

private:
  std::shared_ptr<OperatorBase<Number>> underlying_operator;
};

/**
 * Chebyshev iteration. PreconditionerType is OperatorBase::DiagonalType for point Jacobi, where the
 * vector updates and the preconditioner are combined, or SmootherPreconditionerBase.
 */
template<typename Number, typename PreconditionerType>
class ChebyshevSmoother : public SmootherBase<VectorDevice<Number>>
{
public:
  typedef VectorDevice<Number>                                                    VectorType;
  typedef OperatorBase<Number>                                                    Operator;
  typedef dealii::PreconditionChebyshev<Operator, VectorType, PreconditionerType> Chebyshev;

  ChebyshevSmoother(std::shared_ptr<Operator>                           underlying_operator,
                    std::shared_ptr<SmootherPreconditionerBase<Number>> preconditioner,
                    SmootherData const &                                data)
    : underlying_operator(underlying_operator), preconditioner(preconditioner), data(data)
  {
  }

  void
  update() final
  {
    preconditioner->update();

    typename Chebyshev::AdditionalData additional_data;
    if constexpr(std::is_same_v<PreconditionerType, typename Operator::DiagonalType>)
      additional_data.preconditioner = underlying_operator->get_inverse_diagonal();
    else
      additional_data.preconditioner = preconditioner;
    additional_data.smoothing_range     = data.smoothing_range;
    additional_data.degree              = data.iterations;
    additional_data.eig_cg_n_iterations = data.iterations_eigenvalue_estimation;
    chebyshev.initialize(*underlying_operator, additional_data);
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    chebyshev.vmult(dst, src);
  }

  void
  step(VectorType & dst, VectorType const & src) const final
  {
    chebyshev.step(dst, src);
  }

private:
  std::shared_ptr<Operator>                           underlying_operator;
  std::shared_ptr<SmootherPreconditionerBase<Number>> preconditioner;
  SmootherData const                                  data;

  Chebyshev chebyshev;
};

/**
 * Damped Jacobi iteration, see JacobiSmoother for the CPU.
 */
template<typename Number>
class JacobiSmoother : public SmootherBase<VectorDevice<Number>>
{
public:
  typedef VectorDevice<Number> VectorType;
  typedef OperatorBase<Number> Operator;

  JacobiSmoother(std::shared_ptr<Operator>                           underlying_operator,
                 std::shared_ptr<SmootherPreconditionerBase<Number>> preconditioner,
                 SmootherData const &                                data)
    : underlying_operator(underlying_operator), preconditioner(preconditioner), data(data)
  {
    underlying_operator->initialize_dof_vector(residual);
    underlying_operator->initialize_dof_vector(correction);
  }

  void
  update() final
  {
    preconditioner->update();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    vmult_n(dst, src, data.iterations);
  }

  void
  vmult_n(VectorType & dst, VectorType const & src, unsigned int const n_iterations) const final
  {
    if(n_iterations == 0)
    {
      dst = 0;
      return;
    }

    // first iteration with dst = 0
    preconditioner->vmult(dst, src);
    dst *= static_cast<Number>(data.relaxation_factor);

    iterate(dst, src, n_iterations - 1);
  }

  void
  step(VectorType & dst, VectorType const & src) const final
  {
    iterate(dst, src, data.iterations);
  }

private:
  void
  iterate(VectorType & dst, VectorType const & src, unsigned int const n_iterations) const
  {
    for(unsigned int k = 0; k < n_iterations; ++k)
    {
      underlying_operator->vmult(residual, dst);
      residual.sadd(-1.0, 1.0, src);
      preconditioner->vmult(correction, residual);
      dst.add(static_cast<Number>(data.relaxation_factor), correction);
    }
  }

  std::shared_ptr<Operator>                           underlying_operator;
  std::shared_ptr<SmootherPreconditionerBase<Number>> preconditioner;
  SmootherData const                                  data;

  mutable VectorType residual, correction;
};

/**
 * Fixed number of iterations of a Krylov method, see GMRESSmoother and CGSmoother for the CPU.
 */
template<typename Number>
class KrylovSmoother : public SmootherBase<VectorDevice<Number>>
{
public:
  typedef VectorDevice<Number> VectorType;
  typedef OperatorBase<Number> Operator;

  /**
   * `preconditioner` may be a null pointer.
   */
  KrylovSmoother(std::shared_ptr<Operator>                           underlying_operator,
                 std::shared_ptr<SmootherPreconditionerBase<Number>> preconditioner,
                 SmootherData const &                                data)
    : underlying_operator(underlying_operator), preconditioner(preconditioner), data(data)
  {
  }

  void
  update() final
  {
    if(preconditioner != nullptr)
      preconditioner->update();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    vmult_n(dst, src, data.iterations);
  }

  void
  vmult_n(VectorType & dst, VectorType const & src, unsigned int const n_iterations) const final
  {
    dst = Number(0.0);
    step_n(dst, src, n_iterations);
  }

  void
  step(VectorType & dst, VectorType const & src) const final
  {
    step_n(dst, src, data.iterations);
  }

private:
  void
  step_n(VectorType & dst, VectorType const & src, unsigned int const n_iterations) const
  {
    if(preconditioner != nullptr)
      solve(dst, src, n_iterations, *preconditioner);
    else
      solve(dst, src, n_iterations, dealii::PreconditionIdentity());
  }

  template<typename PreconditionerType>
  void
  solve(VectorType &               dst,
        VectorType const &         src,
        unsigned int const         n_iterations,
        PreconditionerType const & preconditioner_) const
  {
    dealii::IterationNumberControl control(n_iterations, 1.e-20);

    if(data.smoother == MultigridSmoother::CG)
    {
      dealii::SolverCG<VectorType> solver(control);
      solver.solve(*underlying_operator, dst, src, preconditioner_);
    }
    else if(data.preconditioner == PreconditionerSmoother::VertexPatch)
    {
      // applies the preconditioner once less than GMRES
      dealii::SolverFGMRES<VectorType> solver(control);
      solver.solve(*underlying_operator, dst, src, preconditioner_);
    }
    else
    {
      typename dealii::SolverGMRES<VectorType>::AdditionalData additional_data;
      additional_data.right_preconditioning = true;
      dealii::SolverGMRES<VectorType> solver(control, additional_data);
      solver.solve(*underlying_operator, dst, src, preconditioner_);
    }
  }

  std::shared_ptr<Operator>                           underlying_operator;
  std::shared_ptr<SmootherPreconditionerBase<Number>> preconditioner;
  SmootherData const                                  data;
};

template<int dim, typename Number>
std::shared_ptr<SmootherBase<VectorDevice<Number>>>
create_smoother(std::shared_ptr<OperatorBase<Number>>   underlying_operator,
                dealii::MatrixFree<dim, Number> const & matrix_free,
                unsigned int const                      dof_index,
                SmootherData const &                    data)
{
  std::shared_ptr<SmootherPreconditionerBase<Number>> preconditioner;
  if(data.preconditioner == PreconditionerSmoother::PointJacobi)
    preconditioner = std::make_shared<PointJacobi<Number>>(underlying_operator);
  else if(data.preconditioner != PreconditionerSmoother::None)
    preconditioner = create_patch_preconditioner<dim, Number>(
      underlying_operator, matrix_free, dof_index, data.preconditioner, data.vertex_patch);

  if(data.smoother == MultigridSmoother::GMRES or data.smoother == MultigridSmoother::CG)
    return std::make_shared<KrylovSmoother<Number>>(underlying_operator, preconditioner, data);

  AssertThrow(preconditioner != nullptr,
              dealii::ExcMessage("The Chebyshev and Jacobi smoothers need a preconditioner."));

  if(data.smoother == MultigridSmoother::Jacobi)
    return std::make_shared<JacobiSmoother<Number>>(underlying_operator, preconditioner, data);
  else if(data.preconditioner == PreconditionerSmoother::PointJacobi)
    return std::make_shared<ChebyshevSmoother<Number, typename OperatorBase<Number>::DiagonalType>>(
      underlying_operator, preconditioner, data);
  else
    return std::make_shared<ChebyshevSmoother<Number, SmootherPreconditionerBase<Number>>>(
      underlying_operator, preconditioner, data);
}

template<typename Number>
class CoarseGridSolver : public dealii::MGCoarseGridBase<VectorDevice<Number>>
{
public:
  CoarseGridSolver(CoarseGridSolverInterface<Number> const & solver_host,
                   VectorHost<Number> const &                vector,
                   GroupPartitioner const &                  partitioner)
    : solver_host(solver_host), partitioner(partitioner), src_host(vector), dst_host(vector)
  {
  }

  void
  operator()(unsigned int const           level,
             VectorDevice<Number> &       dst,
             VectorDevice<Number> const & src) const final
  {
    if(solver_host.is_implemented_on_device())
    {
      solver_host.solve_device(dst, src);
      return;
    }

    partitioner.copy_to_host(src_host, src);
    solver_host(level, dst_host, src_host);
    partitioner.copy_to_device(dst, dst_host);
  }

private:
  CoarseGridSolverInterface<Number> const & solver_host;

  GroupPartitioner const & partitioner;

  mutable VectorHost<Number> src_host, dst_host;
};
} // namespace

template<int dim, typename Number>
Multigrid<dim, Number>::Multigrid(
  dealii::MGLevelObject<std::shared_ptr<Operator>> const &                          operators,
  dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>> const &     dof_handlers,
  dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<Number>>> const & constraints,
  dealii::MGLevelObject<std::shared_ptr<dealii::MatrixFree<dim, Number>>> const &
                                  matrix_free_objects,
  unsigned int const              dof_index,
  CoarseGridSolverHost const &    solver_host,
  VectorHost<Number> const &      vector_coarse_grid,
  SmootherData const &            smoother_data,
  CreateCorrectedTransfer const & create_corrected_transfer,
  MPI_Comm const &                mpi_comm)
  : operators(operators)
{
  transfer = std::make_shared<MultigridTransfer<dim, Number>>(operators, dof_handlers, constraints);

  smoothers.resize(operators.min_level(), operators.max_level());
  for(unsigned int level = operators.min_level() + 1; level <= operators.max_level(); ++level)
    smoothers[level] = create_smoother<dim, Number>(operators[level],
                                                    *matrix_free_objects[level],
                                                    dof_index,
                                                    smoother_data);

  coarse_grid_solver = std::make_shared<CoarseGridSolver<Number>>(
    solver_host, vector_coarse_grid, operators[operators.min_level()]->get_group_partitioner());

  corrected_transfer = create_corrected_transfer(transfer, this->operators, smoothers);

  multigrid_algorithm = std::make_shared<MultigridAlgorithm<VectorType, Operator, Smoother>>(
    this->operators,
    *coarse_grid_solver,
    corrected_transfer != nullptr ? *corrected_transfer : *transfer,
    smoothers,
    mpi_comm);

  operators[operators.max_level()]->initialize_dof_vector(src_device);
  operators[operators.max_level()]->initialize_dof_vector(dst_device);
}

template<int dim, typename Number>
void
Multigrid<dim, Number>::update(bool const geometry_has_changed)
{
  // the operator on the coarsest level is not used on the device
  for(unsigned int level = operators.min_level() + 1; level <= operators.max_level(); ++level)
  {
    operators[level]->set_update_needed(geometry_has_changed);
    operators[level]->update_if_needed(false /* release_memory */);
    smoothers[level]->update();
  }

  // This memory is not needed all the time, see OperatorBase::update_if_needed().
  if(not(is_initialized))
    operators[operators.min_level()]->get_group_partitioner().get_group().release_unused_memory();
  is_initialized = true;
}

template<int dim, typename Number>
void
Multigrid<dim, Number>::reinit_constraints(
  dealii::MGLevelObject<std::shared_ptr<dealii::DoFHandler<dim> const>> const &     dof_handlers,
  dealii::MGLevelObject<std::shared_ptr<dealii::AffineConstraints<Number>>> const & constraints)
{
  for(unsigned int level = operators.min_level(); level <= operators.max_level(); ++level)
    operators[level]->reinit_constraints();

  // The multigrid algorithm refers to this object.
  static_cast<MultigridTransfer<dim, Number> &>(*transfer).reinit(operators,
                                                                  dof_handlers,
                                                                  constraints);
}

template<int dim, typename Number>
template<typename NumberKrylov>
void
Multigrid<dim, Number>::vmult(VectorDevice<NumberKrylov> &       dst,
                              VectorDevice<NumberKrylov> const & src) const
{
  if constexpr(std::is_same_v<Number, NumberKrylov>)
    multigrid_algorithm->vmult(dst, src);
  else
  {
    copy_on_device(src_device, src);
    multigrid_algorithm->vmult(dst_device, src_device);
    copy_on_device(dst, dst_device);
  }
}

template<int dim, typename Number>
template<typename NumberKrylov>
void
Multigrid<dim, Number>::vmult(VectorHost<NumberKrylov> &       dst,
                              VectorHost<NumberKrylov> const & src) const
{
  GroupPartitioner const & partitioner = operators[operators.max_level()]->get_group_partitioner();

  partitioner.copy_to_device(src_device, src);
  multigrid_algorithm->vmult(dst_device, src_device);
  partitioner.copy_to_host(dst, dst_device);
}

#define EXADG_INSTANTIATE_PORTABLE_MULTIGRID(dim, Number, NumberKrylov)                  \
  template void Multigrid<dim, Number>::vmult(VectorDevice<NumberKrylov> &,              \
                                              VectorDevice<NumberKrylov> const &) const; \
  template void Multigrid<dim, Number>::vmult(VectorHost<NumberKrylov> &,                \
                                              VectorHost<NumberKrylov> const &) const;

template class Multigrid<2, float>;
template class Multigrid<2, double>;
template class Multigrid<3, float>;
template class Multigrid<3, double>;

EXADG_INSTANTIATE_PORTABLE_MULTIGRID(2, float, float)
EXADG_INSTANTIATE_PORTABLE_MULTIGRID(2, float, double)
EXADG_INSTANTIATE_PORTABLE_MULTIGRID(2, double, double)
EXADG_INSTANTIATE_PORTABLE_MULTIGRID(3, float, float)
EXADG_INSTANTIATE_PORTABLE_MULTIGRID(3, float, double)
EXADG_INSTANTIATE_PORTABLE_MULTIGRID(3, double, double)

} // namespace Portable
} // namespace ExaDG
