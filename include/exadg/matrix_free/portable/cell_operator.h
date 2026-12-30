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

#ifndef EXADG_MATRIX_FREE_PORTABLE_CELL_OPERATOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_CELL_OPERATOR_H_

// deal.II
#include <deal.II/base/quadrature.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/matrix_free/portable_fe_evaluation.h>
#include <deal.II/matrix_free/tools.h>

// portable multigrid
#include <portable_multigrid/matrix_free_dealii/portable_batched_fe_evaluation.h>

// ExaDG
#include <exadg/matrix_free/portable/local_operator.h>
#include <exadg/matrix_free/portable/matrix_free.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/matrix_free/portable/vector.h>
#include <exadg/utilities/profiler.h>

// C/C++
#include <memory>
#include <type_traits>

namespace ExaDG
{
namespace Portable
{
/**
 * Cell and quadrature point in this cell that belong to the index q passed to a kernel, e.g. to
 * access coefficients. The index q itself runs over the points of several cells in vmult(), but
 * over the points of one cell in the computation of the diagonal.
 */
struct QuadraturePoint
{
  unsigned int cell;
  unsigned int q;
};

template<typename Integrator>
DEAL_II_HOST_DEVICE QuadraturePoint
get_quadrature_point(Integrator & integrator, int const q)
{
  if constexpr(requires { integrator.get_current_cell_index(q); })
    return {static_cast<unsigned int>(integrator.get_current_cell_index(q)),
            q % static_cast<unsigned int>(Integrator::n_q_points_per_cell)};
  else
    return {static_cast<unsigned int>(integrator.get_current_cell_index()),
            static_cast<unsigned int>(q)};
}

/**
 * Matrix-free operator with cell integrals for tensor-product elements on hypercubes, evaluated on
 * the device (GPU, or CPU if deal.II is not compiled for a GPU). The differential operator is
 * defined by the Kernel only, which needs to provide
 *
 *   // data computed by the integrator before / tested by the integrator after the kernel
 *   static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate  = ...;
 *   static constexpr dealii::EvaluationFlags::EvaluationFlags integrate = ...;
 *
 *   // operation in quadrature point q
 *   template<typename Integrator>
 *   DEAL_II_HOST_DEVICE void
 *   operator()(Integrator & integrator, int const q) const;
 *
 * If a kernel contains several variants, it should provide a function
 * `call_with_specialized_kernel(function)` that calls `function` with a kernel that only contains
 * the variant in use, since the unused ones make the loop slower on GPUs (more registers).
 *
 * The integrator has the interface of dealii::Portable::FEEvaluation. A kernel is copied to the
 * device and may own data there (Kokkos::View), see get_quadrature_point().
 *
 * Constraints (homogeneous Dirichlet boundary conditions, also for the normal component only,
 * hanging nodes, periodicity) are treated as in OperatorBase::vmult(), i.e. the diagonal entries of
 * constrained degrees of freedom are one. Different refinement on the two sides of a periodic
 * boundary is not implemented.
 */
template<int dim,
         int degree,
         int n_components,
         typename Number,
         typename Kernel,
         int n_q_points_1d = degree + 1>
class CellOperator : public OperatorBase<Number>
{
public:
  typedef typename OperatorBase<Number>::VectorType   VectorType;
  typedef typename OperatorBase<Number>::DiagonalType DiagonalType;

  static constexpr unsigned int n_q_points = dealii::Utilities::pow(n_q_points_1d, dim);

  static constexpr dealii::EvaluationFlags::EvaluationFlags flags =
    Kernel::evaluate | Kernel::integrate;

  void
  initialize(dealii::Mapping<dim> const &              mapping,
             dealii::DoFHandler<dim> const &           dof_handler,
             dealii::AffineConstraints<Number> const & affine_constraints,
             dealii::Quadrature<1> const &             quadrature,
             Kernel const &                            kernel_in = Kernel())
  {
    dealii::MatrixFree<dim, Number>                          matrix_free_host;
    typename dealii::MatrixFree<dim, Number>::AdditionalData additional_data;
    additional_data.tasks_parallel_scheme = dealii::MatrixFree<dim, Number>::AdditionalData::none;
    additional_data.mapping_update_flags  = dealii::update_JxW_values;
    if(flags & dealii::EvaluationFlags::gradients)
      additional_data.mapping_update_flags |= dealii::update_gradients;
    matrix_free_host.reinit(mapping, dof_handler, affine_constraints, quadrature, additional_data);

    initialize(matrix_free_host, affine_constraints, 0, 0, kernel_in);
  }

  /**
   * Copies the geometry from `matrix_free_host`, which may use another number type. This is not
   * necessary (`copy_geometry = false`) if the kernel works in reference coordinates.
   */
  template<typename NumberHost>
  void
  initialize(dealii::MatrixFree<dim, NumberHost> const & matrix_free_host,
             dealii::AffineConstraints<Number> const &   affine_constraints,
             unsigned int const                          dof_index,
             unsigned int const                          quad_index,
             Kernel const &                              kernel_in     = Kernel(),
             bool const                                  copy_geometry = true)
  {
    auto const & fe = matrix_free_host.get_dof_handler(dof_index).get_fe();
    AssertThrow(matrix_free_host.get_n_q_points(quad_index) == n_q_points,
                dealii::ExcMessage("Number of quadrature points does not match."));
    AssertThrow(fe.degree == degree and fe.n_components() == n_components,
                dealii::ExcMessage("Finite element does not match."));

    kernel = kernel_in;

    matrix_free.reinit(
      matrix_free_host, affine_constraints, dof_index, quad_index, flags, copy_geometry);
  }

  /**
   * Call this function after the mesh has been moved. The diagonal has to be calculated again.
   */
  template<typename NumberHost>
  void
  update_geometry(dealii::MatrixFree<dim, NumberHost> const & matrix_free_host)
  {
    matrix_free.update_geometry(matrix_free_host);
  }

  /**
   * Call this function if the constraints have changed, but not the degrees of freedom. The
   * diagonal has to be calculated again.
   */
  template<typename NumberHost>
  void
  reinit_constraints(dealii::MatrixFree<dim, NumberHost> const & matrix_free_host,
                     dealii::AffineConstraints<Number> const &   affine_constraints)
  {
    matrix_free.reinit_constraints(matrix_free_host, affine_constraints);
  }

  void
  set_kernel(Kernel const & kernel_in)
  {
    kernel = kernel_in;
  }

  /**
   * Adds further integrals to the operator, e.g. face integrals.
   */
  void
  set_additional_operator(std::shared_ptr<LocalOperator<Number> const> additional_operator_in)
  {
    additional_operator = additional_operator_in;
  }

  MatrixFree<dim, Number> const &
  get_matrix_free() const
  {
    return matrix_free;
  }

  GroupPartitioner const &
  get_group_partitioner() const final
  {
    return *matrix_free.get_group_partitioner();
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    ProfilerScope const scope("Operator (GPU)");

    dst = Number(0.0);

    // The source vector is only changed temporarily.
    VectorType & src_mutable = const_cast<VectorType &>(src);
    matrix_free.set_coupled_values(src_mutable);

    if constexpr(requires { kernel.call_with_specialized_kernel([](auto const &) {}); })
      kernel.call_with_specialized_kernel(
        [&](auto const & specialized_kernel) { apply_kernel(specialized_kernel, dst, src); });
    else
      apply_kernel(kernel, dst, src);

    matrix_free.distribute_coupled_values(dst);
    matrix_free.restore_coupled_values(src_mutable);

    matrix_free.copy_constrained_values(src, dst);
  }

  dealii::types::global_dof_index
  m() const final
  {
    return matrix_free.get_n_dofs();
  }

  void
  calculate_inverse_diagonal() final
  {
    // keep the object, since solvers may refer to it
    if(this->inverse_diagonal == nullptr)
      this->inverse_diagonal = std::make_shared<DiagonalType>();

    VectorType & diagonal = this->inverse_diagonal->get_vector();
    this->initialize_dof_vector(diagonal);

    if(not(add_diagonal_of_cell_integrals(diagonal)))
      add_diagonal_general(diagonal);
    add_diagonal_of_coupled_components(diagonal);

    if(additional_operator != nullptr)
      additional_operator->add_diagonal(diagonal);
    compress_add(diagonal);

    matrix_free.set_constrained_values(diagonal, Number(1.0));

    invert(diagonal);
  }

protected:
  /**
   * May be overridden if the diagonal can be computed faster than by add_diagonal_general().
   * Returns false if this is not implemented.
   */
  virtual bool
  add_diagonal_of_cell_integrals(VectorType &) const
  {
    return false;
  }

private:
  /**
   * Adds all integrals to `dst`.
   */
  template<typename KernelType>
  void
  apply_kernel(KernelType const & kernel_in, VectorType & dst, VectorType const & src) const
  {
    // kernels with one component have little work per thread and need larger teams
    unsigned int const n_threads_per_cell = dealii::Utilities::pow(n_q_points_1d, dim - 1);
    unsigned int const batch_size =
      Batched::default_batch_size(n_threads_per_cell, n_components == 1 ? 64 : 1);

    if(additional_operator == nullptr)
    {
      Batched::cell_loop(matrix_free.get_cell_loop_data(),
                         CellOperation<KernelType>{kernel_in},
                         src,
                         dst,
                         batch_size);
    }
    else
    {
      // cell loop without communication
      auto cell_loop_data        = matrix_free.get_cell_loop_data();
      cell_loop_data.partitioner = nullptr;

      src.update_ghost_values();
      Batched::cell_loop(
        cell_loop_data, CellOperation<KernelType>{kernel_in}, src, dst, batch_size);
      additional_operator->vmult_add(dst, src);
      compress_add(dst);
      src.zero_out_ghost_values();
    }
  }

  /**
   * Applies the operator to all unit vectors of a cell.
   */
  void
  add_diagonal_general(VectorType & diagonal) const
  {
    typedef dealii::MatrixFreeTools::internal::
      ComputeDiagonalCellAction<dim, degree, n_q_points_1d, n_components, Number, DiagonalOperation>
        Action;

    loop_over_cells(Action(0, DiagonalOperation{kernel}, Kernel::evaluate, Kernel::integrate),
                    diagonal);
  }

  /**
   * Adds the terms of the diagonal that stem from the coupling to other components in the same
   * node, see MatrixFree::has_coupled_components().
   */
  void
  add_diagonal_of_coupled_components(VectorType & diagonal) const
  {
    if(matrix_free.get_coupled_unknowns().node_and_component.extent(0) > 0)
      loop_over_cells(CoupledDiagonalAction{matrix_free.get_coupled_unknowns(),
                                            DiagonalOperation{kernel}},
                      diagonal);
  }

  /**
   * Calls `action` for every cell, which adds its results to the vector.
   */
  template<typename Action>
  void
  loop_over_cells(Action const & action, VectorType & vector) const
  {
    Kokkos::Array<typename dealii::Portable::MatrixFree<dim, Number>::PrecomputedData,
                  dealii::Portable::n_max_dof_handlers>
      data;
    data[0] = matrix_free.get_data();

    if(data[0].n_cells > 0)
    {
      dealii::Portable::internal::ApplyKernel<dim, Number, Action, false> const apply_kernel(
        action, 1, data, vector, vector);

      typedef Kokkos::TeamPolicy<dealii::MemorySpace::Default::kokkos_space::execution_space>
        TeamPolicy;

      // The team size chosen automatically by Kokkos is several times slower on NVIDIA GPUs.
      bool constexpr is_device =
        not(std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>);
      Kokkos::parallel_for("ExaDG::Portable::CellOperator::calculate_inverse_diagonal",
                           is_device ?
                             TeamPolicy(data[0].n_cells, std::is_same_v<Number, float> ? 16 : 32) :
                             TeamPolicy(data[0].n_cells, Kokkos::AUTO),
                           apply_kernel);
      Kokkos::fence();
    }
  }

  template<typename KernelType>
  struct CellOperation
  {
    static constexpr unsigned int n_q_points = CellOperator::n_q_points;

    typedef Batched::FEEvaluation<dim, degree, n_q_points_1d, n_components, Number> Integrator;

    DEAL_II_HOST_DEVICE void
    operator()(Batched::BatchedData<dim, Number> const *      data,
               dealii::Portable::DeviceVector<Number> const & src,
               dealii::Portable::DeviceVector<Number> &       dst) const
    {
      Integrator integrator(data);

      integrator.read_dof_values(src);
      integrator.evaluate(Kernel::evaluate);
      data->for_each_quad_point([&](int const & q) { kernel(integrator, q); });
      integrator.integrate(Kernel::integrate);
      integrator.distribute_local_to_global(dst);
    }

    KernelType kernel;
  };

  struct DiagonalOperation
  {
    typedef dealii::Portable::FEEvaluation<dim, degree, n_q_points_1d, n_components, Number>
      Integrator;

    DEAL_II_HOST_DEVICE void
    operator()(Integrator * integrator, int const q) const
    {
      kernel(*integrator, q);
    }

    Kernel kernel;
  };

  /**
   * If the unknown u_k also occurs in the other components of the node with the factors w_c, the
   * diagonal entry is (e_k + w)^T A (e_k + w), where e_k^T A e_k is part of the diagonal without
   * coupling. The remaining terms 2 e_k^T A w + w^T A w are computed by one application of the
   * operator A of the cell, which is symmetric.
   */
  struct CoupledDiagonalAction
  {
    static constexpr unsigned int n_q_points = CellOperator::n_q_points;

    typedef typename MatrixFree<dim, Number>::CoupledUnknowns CoupledUnknowns;
    typedef typename DiagonalOperation::Integrator            Integrator;

    DEAL_II_HOST_DEVICE void
    operator()(typename dealii::Portable::MatrixFree<dim, Number>::Data const * data,
               dealii::Portable::DeviceVector<Number> const &,
               dealii::Portable::DeviceVector<Number> & dst) const
    {
      auto const &       precomputed_data = data->precomputed_data[0];
      unsigned int const cell             = data->cell_index - precomputed_data.first_cell;

      if(unknowns.first(cell) == unknowns.first(cell + 1))
        return;

      Integrator integrator(data, 0);

      int constexpr n_nodes = Integrator::tensor_dofs_per_cell / n_components;

      for(unsigned int i = unknowns.first(cell); i < unknowns.first(cell + 1); ++i)
      {
        int const node      = unknowns.node_and_component(i) % n_nodes;
        int const component = unknowns.node_and_component(i) / n_nodes;

        Kokkos::parallel_for(Kokkos::TeamThreadRange(data->team_member, n_nodes), [&](int const j) {
          for(unsigned int c = 0; c < n_components; ++c)
            data->shared_data[0].values(j, c) =
              j == node ? unknowns.weights(i * n_components + c) : Number(0.0);
        });
        data->team_member.team_barrier();

        resolve_hanging_nodes<false>(data, cell);

        integrator.evaluate(Kernel::evaluate);
        data->for_each_quad_point([&](int const & q) { operation(&integrator, q); });
        integrator.integrate(Kernel::integrate);

        resolve_hanging_nodes<true>(data, cell);

        Kokkos::single(Kokkos::PerTeam(data->team_member), [&]() {
          Number result = Number(2.0) * data->shared_data[0].values(node, component);
          for(unsigned int c = 0; c < n_components; ++c)
            result += unknowns.weights(i * n_components + c) * data->shared_data[0].values(node, c);

          Kokkos::atomic_add(
            &dst[precomputed_data.local_to_global(unknowns.node_and_component(i), cell)], result);
        });
        data->team_member.team_barrier();
      }
    }

    template<bool transpose>
    static DEAL_II_HOST_DEVICE void
    resolve_hanging_nodes(typename dealii::Portable::MatrixFree<dim, Number>::Data const * data,
                          unsigned int const                                               cell)
    {
      auto const & precomputed_data = data->precomputed_data[0];

      for(unsigned int c = 0; c < n_components; ++c)
        dealii::Portable::internal::resolve_hanging_nodes<dim, degree, transpose, Number>(
          data->team_member,
          precomputed_data.constraint_weights,
          precomputed_data.constraint_mask(cell * n_components + c),
          Kokkos::subview(data->shared_data[0].values, Kokkos::ALL, c));
    }

    CoupledUnknowns   unknowns;
    DiagonalOperation operation;
  };

  static void
  invert(VectorType & vector)
  {
    Number * values = vector.get_values();
    Kokkos::parallel_for(
      "ExaDG::Portable::CellOperator::invert",
      Kokkos::RangePolicy<dealii::MemorySpace::Default::kokkos_space::execution_space>(
        0, vector.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { values[i] = Number(1.0) / values[i]; });
  }

  MatrixFree<dim, Number> matrix_free;

  Kernel kernel;

  std::shared_ptr<LocalOperator<Number> const> additional_operator;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_CELL_OPERATOR_H_ */
