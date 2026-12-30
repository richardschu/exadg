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

#ifndef EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_TEMPLATES_H_
#define EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_TEMPLATES_H_

// ExaDG
#include <exadg/matrix_free/portable/boundary_face_operator.h>
#include <exadg/matrix_free/portable/cell_data.h>
#include <exadg/matrix_free/portable/cell_operator.h>
#include <exadg/matrix_free/portable/diagonal.h>
#include <exadg/matrix_free/portable/quadrature_point_maps.h>
#include <exadg/matrix_free/portable/quadrature_point_operator.h>
#include <exadg/matrix_free/portable/quadrature_point_operator_general.h>

// C/C++
#include <algorithm>

namespace ExaDG
{
namespace Portable
{
/**
 * Applies the stored maps in the quadrature points in reference coordinates.
 */
template<int dim, int n_components, typename Number, bool with_values>
struct QuadraturePointKernel
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  typedef QuadraturePointMap<dim, n_components> Map;
  typedef FactorizedQuadraturePointMap<dim>     FactorizedMap;

  // The factorized form is available for vectors only.
  static constexpr bool may_be_factorized = n_components == dim;

  static constexpr dealii::EvaluationFlags::EvaluationFlags evaluate =
    with_values ? (dealii::EvaluationFlags::values | dealii::EvaluationFlags::gradients) :
                  dealii::EvaluationFlags::gradients;
  static constexpr dealii::EvaluationFlags::EvaluationFlags integrate = evaluate;

  // quadrature point, entry (see Map and FactorizedMap), cell
  Kokkos::View<Number ***, Kokkos::LayoutLeft, MemorySpace> gradient_maps;
  // quadrature point, cell
  Kokkos::View<Number **, Kokkos::LayoutLeft, MemorySpace> value_factors;

  QuadraturePointMapForm form;

  /**
   * Kernel that only contains the code for one form.
   */
  template<QuadraturePointMapType type>
  struct SpecializedKernel
  {
    template<typename Integrator>
    DEAL_II_HOST_DEVICE void
    operator()(Integrator & integrator, int const q) const
    {
      kernel.template apply<type>(integrator, q);
    }

    QuadraturePointKernel kernel;
  };

  template<typename Function>
  void
  call_with_specialized_kernel(Function const & function) const
  {
    typedef QuadraturePointMapType Type;

    if constexpr(may_be_factorized)
    {
      if(form.type == Type::FactorizedIdentity)
        return function(SpecializedKernel<Type::FactorizedIdentity>{*this});
      if(form.type == Type::FactorizedMetric)
        return function(SpecializedKernel<Type::FactorizedMetric>{*this});
    }

    function(SpecializedKernel<Type::Full>{*this});
  }

  template<typename Integrator>
  DEAL_II_HOST_DEVICE void
  operator()(Integrator & integrator, int const q) const
  {
    typedef QuadraturePointMapType Type;

    if constexpr(may_be_factorized)
    {
      if(form.type == Type::FactorizedIdentity)
        return apply<Type::FactorizedIdentity>(integrator, q);
      if(form.type == Type::FactorizedMetric)
        return apply<Type::FactorizedMetric>(integrator, q);
    }

    apply<Type::Full>(integrator, q);
  }

private:
  template<QuadraturePointMapType type, typename Integrator>
  DEAL_II_HOST_DEVICE void
  apply(Integrator & integrator, int const q) const
  {
    QuadraturePoint const point = get_quadrature_point(integrator, q);

    auto const & shared_data = integrator.get_matrix_free_data()->shared_data[0];

    Number gradient[Map::n_gradient], flux[Map::n_gradient];
    for(unsigned int i = 0; i < Map::n_gradient; ++i)
      gradient[i] = shared_data.gradients(q, i % dim, i / dim);

    auto const get_entry = [&](unsigned int const entry) {
      return gradient_maps(point.q, entry, point.cell);
    };

    if constexpr(type == QuadraturePointMapType::Full)
      Map::apply(flux, gradient, get_entry);
    else
      FactorizedMap::template apply<type>(flux, gradient, form.n_tensors, get_entry);

    for(unsigned int i = 0; i < Map::n_gradient; ++i)
      shared_data.gradients(q, i % dim, i / dim) = flux[i];

    if constexpr(with_values)
    {
      Number const factor = value_factors(point.q, point.cell);
      for(unsigned int c = 0; c < n_components; ++c)
        shared_data.values(q, c) *= factor;
    }
  }
};

template<int dim, int degree, int n_components, typename Number, bool with_values>
class QuadraturePointOperator
  : public CellOperator<dim,
                        degree,
                        n_components,
                        Number,
                        QuadraturePointKernel<dim, n_components, Number, with_values>>
{
public:
  typedef QuadraturePointKernel<dim, n_components, Number, with_values> Kernel;
  typedef CellOperator<dim, degree, n_components, Number, Kernel>       Base;
  typedef ExaDG::OperatorBase<dim, Number, n_components>                OperatorHost;
  typedef typename OperatorHost::LocalVector                            LocalVector;

  QuadraturePointOperator(OperatorHost const &                                      operator_host,
                          std::shared_ptr<QuadraturePointMapEvaluator<dim, Number>> evaluator)
    : operator_host(operator_host),
      evaluator(evaluator),
      boundary_face_operator(std::make_shared<BoundaryFaceOperator<dim, n_components, Number>>())
  {
    Base::initialize(operator_host.get_matrix_free(),
                     operator_host.get_affine_constraints(),
                     operator_host.get_dof_index(),
                     operator_host.get_quad_index(),
                     Kernel(),
                     false /* copy_geometry */);
  }

  void
  update() final
  {
    update_cell_integrals();

    boundary_face_operator->update(operator_host, this->get_group_partitioner());
    this->set_additional_operator(boundary_face_operator->empty() ? nullptr :
                                                                    boundary_face_operator);
  }

  void
  reinit_constraints() final
  {
    AssertThrow(evaluator == nullptr,
                dealii::ExcMessage("The maps have to be computed by the operator on the CPU."));

    Base::reinit_constraints(operator_host.get_matrix_free(),
                             operator_host.get_affine_constraints());

    // depends on the constraints as well and is set up by the next update
    boundary_face_operator = std::make_shared<BoundaryFaceOperator<dim, n_components, Number>>();

    this->set_update_needed(false /* geometry_has_changed */);
  }

protected:
  bool
  add_diagonal_of_cell_integrals(typename Base::VectorType & diagonal) const final
  {
    auto const & data = this->get_matrix_free().get_cell_loop_data().colors[0];
    if(data.has_hanging_nodes)
      return false;

    add_diagonal_sum_factorization<dim, degree, n_components, with_values>(
      data, DiagonalCoefficients{kernel}, diagonal.get_values());
    return true;
  }

private:
  struct DiagonalCoefficients
  {
    DEAL_II_HOST_DEVICE void
    operator()(Number * const     values,
               unsigned int const cell,
               unsigned int const c,
               unsigned int const a,
               unsigned int const b) const
    {
      if(a == dim)
      {
        if constexpr(with_values)
          for(unsigned int q = 0; q < Base::n_q_points; ++q)
            values[q] = kernel.value_factors(q, cell);
      }
      else
      {
        if constexpr(Kernel::may_be_factorized)
          if(kernel.form.type != QuadraturePointMapType::Full)
          {
            for(unsigned int q = 0; q < Base::n_q_points; ++q)
              values[q] = Kernel::FactorizedMap::template get_entry_of_component<Number>(
                c, a, b, kernel.form, [&](unsigned int const entry) {
                  return kernel.gradient_maps(q, entry, cell);
                });
            return;
          }

        unsigned int const row   = c * dim + a;
        unsigned int const entry = row * (row + 1) / 2 + c * dim + b;
        for(unsigned int q = 0; q < Base::n_q_points; ++q)
          values[q] = kernel.gradient_maps(q, entry, cell);
      }
    }

    Kernel kernel;
  };

  void
  update_cell_integrals()
  {
    dealii::MatrixFree<dim, Number> const & matrix_free =
      operator_host.get_matrix_free_homogeneous();

    unsigned int const n_cells        = this->get_matrix_free().n_cells();
    unsigned int constexpr n_q_points = Base::n_q_points;
    unsigned int constexpr n          = Kernel::Map::n;

    RankGroup const & group = this->get_group_partitioner().get_group();

    if(evaluator != nullptr)
      kernel.form = evaluator->get_form();

    unsigned int n_entries = Kernel::Map::n_entries;
    if(kernel.form.type != QuadraturePointMapType::Full)
    {
      AssertThrow(Kernel::may_be_factorized,
                  dealii::ExcMessage("The factorized forms are available for vectors only."));

      n_entries = Kernel::FactorizedMap::get_n_entries(kernel.form.n_tensors);
    }

    if(group.is_owner() and kernel.gradient_maps.extent(2) != n_cells)
    {
      kernel.gradient_maps = decltype(
        kernel.gradient_maps)(Kokkos::view_alloc("gradient_maps", Kokkos::WithoutInitializing),
                              n_q_points,
                              n_entries,
                              n_cells);
      if(with_values)
        kernel.value_factors = decltype(kernel.value_factors)(
          Kokkos::view_alloc("value_factors", Kokkos::WithoutInitializing), n_q_points, n_cells);
    }

    if(evaluator != nullptr)
    {
      evaluator->evaluate(kernel.gradient_maps, kernel.value_factors, this->get_matrix_free());

      this->set_kernel(kernel);
      return;
    }

    // deviation from the form of the map implemented on the device
    Number deviation = 0.0;

    typename OperatorHost::IntegratorCell integrator(matrix_free,
                                                     operator_host.get_dof_index(),
                                                     operator_host.get_quad_index());

    LocalVector matrices;

    copy_cell_data_to_device<dim, Number>(
      {{kernel.gradient_maps.data(), n_q_points * Kernel::Map::n_entries},
       {kernel.value_factors.data(), with_values ? n_q_points : 0}},
      matrix_free,
      this->get_matrix_free(),
      [&](unsigned int const batch, LocalVector & data) {
        operator_host.compute_quadrature_point_matrices(integrator, batch, matrices);

        unsigned int entry = 0;
        for(unsigned int i = n_components; i < n; ++i)
          for(unsigned int j = n_components; j <= i; ++j)
            for(unsigned int q = 0; q < n_q_points; ++q, ++entry)
              data[entry] = matrices[(q * n + i) * n + j];

        if(with_values)
          for(unsigned int q = 0; q < n_q_points; ++q, ++entry)
            data[entry] = matrices[q * n * n];

        deviation = std::max(
          deviation,
          Kernel::Map::calculate_deviation(
            matrices, n_q_points, matrix_free.n_active_entries_per_cell_batch(batch), with_values));
      });

    Kernel::Map::check_deviation(deviation);

    this->set_kernel(kernel);
  }

  OperatorHost const & operator_host;

  std::shared_ptr<QuadraturePointMapEvaluator<dim, Number>> evaluator;

  std::shared_ptr<BoundaryFaceOperator<dim, n_components, Number>> boundary_face_operator;

  Kernel kernel;
};

template<int degree, int dim, int n_components, typename Number>
std::shared_ptr<OperatorBase<Number>>
create_quadrature_point_operator_for_degree(
  ExaDG::OperatorBase<dim, Number, n_components> const &    operator_host,
  std::shared_ptr<QuadraturePointMapEvaluator<dim, Number>> evaluator,
  unsigned int const                                        degree_runtime)
{
  if(degree_runtime == degree)
  {
    if(operator_host.cell_integral_needs_values())
      return std::make_shared<QuadraturePointOperator<dim, degree, n_components, Number, true>>(
        operator_host, evaluator);
    else
      return std::make_shared<QuadraturePointOperator<dim, degree, n_components, Number, false>>(
        operator_host, evaluator);
  }

  if constexpr(degree < max_degree_quadrature_point_operator)
    return create_quadrature_point_operator_for_degree<degree + 1>(operator_host,
                                                                   evaluator,
                                                                   degree_runtime);

  AssertThrow(false, dealii::ExcMessage("Polynomial degree is not implemented on the device."));
  return nullptr;
}

template<int dim, int n_components, typename Number>
std::shared_ptr<OperatorBase<Number>>
create_quadrature_point_operator(
  ExaDG::OperatorBase<dim, Number, n_components> const &    operator_host,
  std::shared_ptr<QuadraturePointMapEvaluator<dim, Number>> evaluator)
{
  dealii::DoFHandler<dim> const & dof_handler =
    operator_host.get_matrix_free().get_dof_handler(operator_host.get_dof_index());

  if(dof_handler.get_fe_collection().size() > 1 or
     not(dof_handler.get_fe().reference_cell().is_hyper_cube()))
    return std::make_shared<QuadraturePointOperatorGeneral<dim, n_components, Number>>(
      operator_host, evaluator);

  unsigned int const degree = dof_handler.get_fe().degree;

  return create_quadrature_point_operator_for_degree<1>(operator_host, evaluator, degree);
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_TEMPLATES_H_ */
