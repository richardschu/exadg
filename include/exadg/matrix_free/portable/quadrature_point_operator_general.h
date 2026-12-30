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

#ifndef EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_GENERAL_H_
#define EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_GENERAL_H_

// deal.II
#include <deal.II/dofs/dof_tools.h>

// ExaDG
#include <exadg/matrix_free/portable/boundary_face_operator.h>
#include <exadg/matrix_free/portable/constrained_dof_indices.h>
#include <exadg/matrix_free/portable/operator_base.h>
#include <exadg/matrix_free/portable/quadrature_point_maps.h>
#include <exadg/matrix_free/portable/quadrature_point_operator.h>
#include <exadg/matrix_free/portable/vector.h>
#include <exadg/utilities/profiler.h>

namespace ExaDG
{
namespace Portable
{
/**
 * Same as QuadraturePointOperator, but for continuous elements on all types of cells (simplices,
 * wedges, pyramids, hypercubes, and meshes with several types of cells) and all types of
 * constraints (e.g. hanging nodes of adaptively refined tetrahedra). The gradients of the shape
 * functions are applied as dense matrices, so this is only efficient for elements of low degree.
 *
 * Every thread computes the integrals of one cell, where nothing has to be stored between the
 * quadrature points. For cells with constant Jacobian and constant coefficients, only one map is
 * stored for all quadrature points. The maps are computed by `evaluator` on the device if it is
 * given, and by `operator_host` otherwise.
 */
template<int dim, int n_components, typename Number>
class QuadraturePointOperatorGeneral : public OperatorBase<Number>
{
public:
  typedef typename OperatorBase<Number>::VectorType      VectorType;
  typedef typename OperatorBase<Number>::DiagonalType    DiagonalType;
  typedef ExaDG::OperatorBase<dim, Number, n_components> OperatorHost;
  typedef typename OperatorHost::LocalVector             LocalVector;
  typedef dealii::MemorySpace::Default::kokkos_space     MemorySpace;
  typedef typename MemorySpace::execution_space          ExecutionSpace;
  typedef QuadraturePointMap<dim, n_components>          Map;
  typedef FactorizedQuadraturePointMap<dim>              FactorizedMap;
  typedef QuadraturePointMapEvaluator<dim, Number>       Evaluator;

  // The factorized forms are available for vectors only.
  static constexpr bool may_be_factorized = n_components == dim;

  // maximum number of degrees of freedom per cell and component (hypercube of degree 3)
  static constexpr unsigned int max_dofs = 64;

  QuadraturePointOperatorGeneral(OperatorHost const &       operator_host,
                                 std::shared_ptr<Evaluator> evaluator = nullptr)
    : operator_host(operator_host),
      evaluator(evaluator),
      with_values(operator_host.cell_integral_needs_values())
  {
    if(evaluator != nullptr)
      form = evaluator->get_form();
    AssertThrow(form.type == QuadraturePointMapType::Full or may_be_factorized,
                dealii::ExcMessage("The factorized forms are available for vectors only."));

    dealii::MatrixFree<dim, Number> const &   matrix_free = operator_host.get_matrix_free();
    dealii::AffineConstraints<Number> const & constraints = operator_host.get_affine_constraints();

    unsigned int const dof_index = operator_host.get_dof_index();

    dealii::DoFHandler<dim> const & dof_handler = matrix_free.get_dof_handler(dof_index);

    AssertThrow(matrix_free.get_mg_level() == dealii::numbers::invalid_unsigned_int,
                dealii::ExcMessage("Not implemented for the levels of a triangulation."));

    n_dofs = dof_handler.n_dofs();

    // The constraints may refer to degrees of freedom that do not belong to a ghost cell.
    dealii::IndexSet relevant_dofs = dealii::DoFTools::extract_locally_relevant_dofs(dof_handler);
    std::vector<dealii::types::global_dof_index> additional_dofs;
    for(auto const index : relevant_dofs)
      if(constraints.is_constrained(index))
        for(auto const & entry : *constraints.get_constraint_entries(index))
          if(not(relevant_dofs.is_element(entry.first)))
            additional_dofs.push_back(entry.first);
    std::sort(additional_dofs.begin(), additional_dofs.end());
    relevant_dofs.add_indices(additional_dofs.begin(), additional_dofs.end());

    partitioner = std::make_shared<GroupPartitioner const>(dof_handler.get_mpi_communicator(),
                                                           dof_handler.locally_owned_dofs(),
                                                           relevant_dofs);

    // One group of cells for each finite element. The groups are the same on all ranks that share
    // the device.
    std::vector<std::vector<unsigned int>> batches(
      std::max<unsigned int>(dof_handler.get_fe_collection().size(), 1));
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
      batches[matrix_free.get_cell_active_fe_index({batch, batch + 1}, dof_index)].push_back(batch);

    for(unsigned int fe_index = 0; fe_index < batches.size(); ++fe_index)
      if(partitioner->get_group().get_offset_and_sum(batches[fe_index].size()).second > 0)
        groups.push_back(create_group(fe_index, batches[fe_index]));

    initialize_constraints();
  }

  /**
   * The new constraints must not refer to other degrees of freedom outside of the ghost cells.
   */
  void
  reinit_constraints() final
  {
    initialize_constraints();

    // depends on the constraints as well and is set up by the next update
    boundary_face_operator = BoundaryFaceOperator<dim, n_components, Number>();

    this->set_update_needed(false /* geometry_has_changed */);
  }

  GroupPartitioner const &
  get_group_partitioner() const final
  {
    return *partitioner;
  }

  dealii::types::global_dof_index
  m() const final
  {
    return n_dofs;
  }

  void
  update() final
  {
    if(evaluator != nullptr)
    {
      std::vector<QuadraturePointMapCells<Number> *> cells;
      for(CellGroup & group : groups)
        cells.push_back(&group.maps);
      evaluator->evaluate(cells);

      for(CellGroup & group : groups)
      {
        group.is_constant   = group.maps.is_constant;
        group.gradient_maps = group.maps.gradient_maps;
        group.value_factors = group.maps.value_factors;
      }
    }
    else
    {
      update_cell_integrals();
    }

    boundary_face_operator.update(operator_host, *partitioner);
  }

  void
  vmult(VectorType & dst, VectorType const & src) const final
  {
    ProfilerScope const scope("Operator (GPU)");

    dst = Number(0.0);
    src.update_ghost_values();

    call_with_type([&](auto const type_constant) {
      constexpr QuadraturePointMapType type = decltype(type_constant)::value;

      for(CellGroup const & group : groups)
      {
        // small arrays on the stack for elements with few degrees of freedom
        if(group.n_dofs <= 10)
          apply_cell_integrals<10, type>(group, dst, src);
        else if(group.n_dofs <= 27)
          apply_cell_integrals<27, type>(group, dst, src);
        else
          apply_cell_integrals<max_dofs, type>(group, dst, src);
      }
    });

    boundary_face_operator.vmult_add(dst, src);

    compress_add(dst);
    src.zero_out_ghost_values();

    Number const * src_ptr = src.get_values();
    Number *       dst_ptr = dst.get_values();
    auto const     indices = constrained_indices;
    Kokkos::parallel_for(
      "ExaDG::Portable::QuadraturePointOperatorGeneral::constrained_values",
      Kokkos::RangePolicy<ExecutionSpace>(0, indices.extent(0)),
      KOKKOS_LAMBDA(int const i) { dst_ptr[indices(i)] = src_ptr[indices(i)]; });
    Kokkos::fence();
  }

  void
  calculate_inverse_diagonal() final
  {
    // keep the object, since solvers may refer to it
    if(this->inverse_diagonal == nullptr)
      this->inverse_diagonal = std::make_shared<DiagonalType>();
    VectorType & diagonal = this->inverse_diagonal->get_vector();
    this->initialize_dof_vector(diagonal);

    call_with_type([&](auto const type_constant) {
      for(CellGroup const & group : groups)
        add_diagonal<decltype(type_constant)::value>(group, diagonal);
    });

    boundary_face_operator.add_diagonal(diagonal);

    compress_add(diagonal);

    Number *   values  = diagonal.get_values();
    auto const indices = constrained_indices;
    Kokkos::parallel_for(
      "ExaDG::Portable::QuadraturePointOperatorGeneral::constrained_values",
      Kokkos::RangePolicy<ExecutionSpace>(0, indices.extent(0)),
      KOKKOS_LAMBDA(int const i) { values[indices(i)] = Number(1.0); });
    Kokkos::parallel_for(
      "ExaDG::Portable::QuadraturePointOperatorGeneral::invert",
      Kokkos::RangePolicy<ExecutionSpace>(0, diagonal.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { values[i] = Number(1.0) / values[i]; });
    Kokkos::fence();
  }

private:
  /**
   * Evaluates the maps on the CPU.
   */
  void
  update_cell_integrals()
  {
    for(CellGroup & group : groups)
    {
      // Try to store one map per cell. If this was not possible in the last update, it is unlikely
      // to be possible now.
      if(group.is_constant)
        group.is_constant = update_cell_integrals(group);
      if(not(group.is_constant))
        update_cell_integrals(group);
    }
  }

  // Cells with the same finite element. The index of the cell runs fastest, since neighboring
  // threads work on neighboring cells.
  struct CellGroupDevice
  {
    template<QuadraturePointMapType type, typename Gradient, typename Value>
    DEAL_II_HOST_DEVICE void
    apply_map(unsigned int const cell,
              unsigned int const q,
              Gradient &         gradient,
              Value &            value) const
    {
      unsigned int const index  = is_constant ? 0 : q;
      Number const       factor = is_constant ? weights(q) : Number(1.0);

      auto const get_entry = [&](unsigned int const entry) {
        return gradient_maps(cell, entry, index);
      };

      Number flux[Map::n_gradient];
      if constexpr(type == QuadraturePointMapType::Full)
        Map::apply(flux, gradient, get_entry);
      else
        FactorizedMap::template apply<type>(flux, gradient, n_tensors, get_entry);
      for(unsigned int i = 0; i < Map::n_gradient; ++i)
        gradient[i] = factor * flux[i];

      if(with_values)
        for(unsigned int c = 0; c < n_components; ++c)
          value[c] *= factor * value_factors(cell, index);
    }

    unsigned int n_cells    = 0;
    unsigned int n_dofs     = 0; // per component
    unsigned int n_q_points = 0;

    bool with_values = false;

    // The maps are the same in all quadrature points except for the quadrature weight.
    bool is_constant = true;

    // see FactorizedQuadraturePointMap
    unsigned int n_tensors = 0;

    // degree of freedom, direction, quadrature point
    Kokkos::View<Number ***, Kokkos::LayoutLeft, MemorySpace> shape_gradients;
    // degree of freedom, quadrature point
    Kokkos::View<Number **, Kokkos::LayoutLeft, MemorySpace> shape_values;
    // quadrature weights relative to the first quadrature point
    Kokkos::View<Number *, MemorySpace> weights;

    // cell, entry (see Map and FactorizedMap), quadrature point
    Kokkos::View<Number ***, Kokkos::LayoutLeft, MemorySpace> gradient_maps;
    // cell, quadrature point
    Kokkos::View<Number **, Kokkos::LayoutLeft, MemorySpace> value_factors;

    // cell, component * n_dofs + degree of freedom
    Kokkos::View<unsigned int **, Kokkos::LayoutLeft, MemorySpace> dof_indices;
  };

  struct CellGroup : public CellGroupDevice
  {
    // on the CPU
    unsigned int              n_cells_all_ranks = 0;
    unsigned int              first_cell        = 0; // first cell of this rank
    std::vector<unsigned int> batches;
    std::vector<Number>       weights_host;

    // used by the evaluator
    QuadraturePointMapCells<Number> maps;
  };

  /**
   * Calls the function with the type of the maps as a compile-time constant, such that every loop
   * on the device only contains the code for one type.
   */
  template<typename Function>
  void
  call_with_type(Function const & function) const
  {
    typedef QuadraturePointMapType Type;

    if constexpr(may_be_factorized)
    {
      if(form.type == Type::FactorizedIdentity)
        return function(std::integral_constant<Type, Type::FactorizedIdentity>());
      if(form.type == Type::FactorizedMetric)
        return function(std::integral_constant<Type, Type::FactorizedMetric>());
    }

    function(std::integral_constant<Type, Type::Full>());
  }

  /**
   * Sets the indices of the degrees of freedom of all cells and the constraints.
   */
  void
  initialize_constraints()
  {
    dealii::MatrixFree<dim, Number> const &   matrix_free = operator_host.get_matrix_free();
    dealii::AffineConstraints<Number> const & constraints = operator_host.get_affine_constraints();

    unsigned int const dof_index = operator_host.get_dof_index();

    std::vector<dealii::types::global_dof_index> indices;

    ConstrainedDoFsBuilder<Number> builder(constraints, *partitioner);
    for(unsigned int batch = 0; batch < matrix_free.n_cell_batches(); ++batch)
      for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v)
      {
        auto const cell = matrix_free.get_cell_iterator(batch, v, dof_index);
        indices.resize(cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(indices);
        for(auto const index : indices)
          builder.add(index);
      }
    constrained_dofs = builder.finalize();

    for(CellGroup & group : groups)
    {
      auto const dof_indices = create_shared_view(partitioner->get_group(),
                                                  group.dof_indices,
                                                  "dof_indices",
                                                  group.n_cells_all_ranks,
                                                  n_components * group.n_dofs);

      unsigned int cell_index = group.first_cell;
      for(unsigned int const batch : group.batches)
        for(unsigned int v = 0; v < matrix_free.n_active_entries_per_cell_batch(batch); ++v)
        {
          auto const cell = matrix_free.get_cell_iterator(batch, v, dof_index);
          indices.resize(cell->get_fe().n_dofs_per_cell());
          cell->get_dof_indices(indices);
          for(unsigned int c = 0; c < n_components; ++c)
            for(unsigned int i = 0; i < group.n_dofs; ++i)
              dof_indices(cell_index, c * group.n_dofs + i) =
                builder.get_index(indices[cell->get_fe().component_to_system_index(c, i)]);
          ++cell_index;
        }
      dof_indices.copy_to_device(group.dof_indices);
    }

    std::vector<unsigned int> constrained;
    for(auto const index : matrix_free.get_dof_handler(dof_index).locally_owned_dofs())
      if(constraints.is_constrained(index))
        constrained.push_back(partitioner->get_index(index));
    gather_values_on_device(partitioner->get_group(),
                            constrained_indices,
                            "constrained_indices",
                            constrained);
  }

  CellGroup
  create_group(unsigned int const fe_index, std::vector<unsigned int> const & batches) const
  {
    RankGroup const & ranks = partitioner->get_group();

    dealii::MatrixFree<dim, Number> const & matrix_free = operator_host.get_matrix_free();

    unsigned int const dof_index = operator_host.get_dof_index();

    dealii::FiniteElement<dim> const & fe = matrix_free.get_dof_handler(dof_index).get_fe(fe_index);
    dealii::Quadrature<dim> const &    quadrature =
      matrix_free.get_quadrature(operator_host.get_quad_index(), fe_index);

    AssertThrow(fe.n_components() == n_components,
                dealii::ExcMessage("Finite element does not match."));

    CellGroup group;
    group.batches     = batches;
    group.with_values = with_values;
    group.n_dofs      = fe.n_dofs_per_cell() / n_components;
    group.n_q_points  = quadrature.size();
    group.n_tensors   = form.n_tensors;

    unsigned int n_cells_rank = 0;
    for(unsigned int const batch : batches)
      n_cells_rank += matrix_free.n_active_entries_per_cell_batch(batch);
    auto const [first_cell, n_cells] = ranks.get_offset_and_sum(n_cells_rank);
    group.first_cell                 = first_cell;
    group.n_cells_all_ranks          = n_cells;
    group.n_cells                    = ranks.is_owner() ? n_cells : 0;

    AssertThrow(group.n_dofs <= max_dofs,
                dealii::ExcMessage("Polynomial degree is not implemented on the device."));

    auto const shape_gradients = create_shared_view(
      ranks, group.shape_gradients, "shape_gradients", group.n_dofs, dim, group.n_q_points);
    auto const shape_values =
      create_shared_view(ranks, group.shape_values, "shape_values", group.n_dofs, group.n_q_points);
    for(unsigned int q = 0; q < group.n_q_points; ++q)
    {
      for(unsigned int i = 0; i < group.n_dofs; ++i)
      {
        unsigned int const index = fe.component_to_system_index(0, i);

        shape_values(i, q)  = fe.shape_value_component(index, quadrature.point(q), 0);
        auto const gradient = fe.shape_grad_component(index, quadrature.point(q), 0);
        for(unsigned int d = 0; d < dim; ++d)
          shape_gradients(i, d, q) = gradient[d];
      }
      group.weights_host.push_back(quadrature.weight(q) / quadrature.weight(0));
    }

    double max_difference = 0.0;
    for(unsigned int q = 1; q < group.n_q_points; ++q)
      for(unsigned int i = 0; i < group.n_dofs; ++i)
        max_difference = std::max(
          max_difference,
          (fe.shape_grad_component(fe.component_to_system_index(0, i), quadrature.point(q), 0) -
           fe.shape_grad_component(fe.component_to_system_index(0, i), quadrature.point(0), 0))
            .norm());

    group.maps.batches                      = batches;
    group.maps.n_cells                      = group.n_cells_all_ranks;
    group.maps.first_cell                   = group.first_cell;
    group.maps.n_q_points                   = group.n_q_points;
    group.maps.with_values                  = with_values;
    group.maps.shape_gradients_are_constant = max_difference < 1.e-12;

    shape_gradients.copy_to_device(group.shape_gradients);
    shape_values.copy_to_device(group.shape_values);
    copy_values_to_device(
      ranks, group.weights, "weights", group.weights_host, group.weights_host.size());

    return group;
  }

  /**
   * Returns false if `is_constant` is set, but the maps are not constant.
   */
  bool
  update_cell_integrals(CellGroup & group) const
  {
    dealii::MatrixFree<dim, Number> const & matrix_free =
      operator_host.get_matrix_free_homogeneous();

    unsigned int const n_q_points = group.n_q_points;
    unsigned int const n_stored   = group.is_constant ? 1 : n_q_points;

    RankGroup const & ranks = partitioner->get_group();

    // free the memory first
    if(ranks.is_owner() and (group.gradient_maps.extent(0) != group.n_cells_all_ranks or
                             group.gradient_maps.extent(2) != n_stored))
    {
      group.gradient_maps = {};
      group.value_factors = {};
    }

    auto const gradient_maps = create_shared_view(ranks,
                                                  group.gradient_maps,
                                                  "gradient_maps",
                                                  group.n_cells_all_ranks,
                                                  Map::n_entries,
                                                  n_stored);
    auto const value_factors = create_shared_view(ranks,
                                                  group.value_factors,
                                                  "value_factors",
                                                  with_values ? group.n_cells_all_ranks : 0,
                                                  n_stored);

    CellIntegratorMixed<dim, n_components, Number> integrator(matrix_free,
                                                              operator_host.get_dof_index(),
                                                              operator_host.get_quad_index());

    // deviation from the form of the map implemented on the device
    Number deviation = 0.0;

    Number const tolerance = Number(100.0) * std::numeric_limits<Number>::epsilon();

    LocalVector  matrices;
    unsigned int cell        = group.first_cell;
    bool         is_constant = true;
    for(unsigned int const batch : group.batches)
    {
      if(not(is_constant))
        break;

      integrator.reinit(batch);
      operator_host.compute_quadrature_point_matrices(integrator.get(), batch, matrices);

      unsigned int const n_filled = matrix_free.n_active_entries_per_cell_batch(batch);

      unsigned int constexpr n = Map::n;

      if(group.is_constant)
      {
        for(unsigned int i = 0; i < n; ++i)
          for(unsigned int j = 0; j <= i; ++j)
          {
            auto const first = matrices[i * n + j];
            for(unsigned int q = 1; q < n_q_points; ++q)
            {
              auto const difference =
                std::abs(matrices[(q * n + i) * n + j] - group.weights_host[q] * first);
              // compare with the diagonal entries, which are not negative
              auto const reference =
                group.weights_host[q] * (matrices[i * n + i] + matrices[j * n + j]);
              for(unsigned int v = 0; v < n_filled; ++v)
                if(not(difference[v] <= tolerance * std::abs(reference[v])))
                  is_constant = false;
            }
          }
      }

      for(unsigned int q = 0; q < n_stored; ++q)
      {
        unsigned int entry = 0;
        for(unsigned int i = n_components; i < n; ++i)
          for(unsigned int j = n_components; j <= i; ++j, ++entry)
            for(unsigned int v = 0; v < n_filled; ++v)
              gradient_maps(cell + v, entry, q) = matrices[(q * n + i) * n + j][v];

        if(with_values)
          for(unsigned int v = 0; v < n_filled; ++v)
            value_factors(cell + v, q) = matrices[q * n * n][v];
      }

      deviation =
        std::max(deviation, Map::calculate_deviation(matrices, n_stored, n_filled, with_values));

      cell += n_filled;
    }

    Map::check_deviation(deviation);

    if(dealii::Utilities::MPI::logical_or(not(is_constant), ranks.get_communicator()))
      return false;

    gradient_maps.copy_to_device(group.gradient_maps);
    value_factors.copy_to_device(group.value_factors);

    return true;
  }

public:
  // public since lambda functions executed on the device can not be part of private functions

  template<unsigned int max_dofs_per_component, QuadraturePointMapType type>
  void
  apply_cell_integrals(CellGroup const & group_in, VectorType & dst, VectorType const & src) const
  {
    CellGroupDevice const group(group_in);

    Number const * src_ptr     = src.get_values();
    Number *       dst_ptr     = dst.get_values();
    auto const     constraints = constrained_dofs;

    Kokkos::parallel_for(
      "ExaDG::Portable::QuadraturePointOperatorGeneral::apply_cell_integrals",
      Kokkos::RangePolicy<ExecutionSpace>(0, group.n_cells),
      KOKKOS_LAMBDA(int const cell) {
        unsigned int const n_dofs = group.n_dofs;

        Number solution[n_components * max_dofs_per_component];
        Number residual[n_components * max_dofs_per_component];
        for(unsigned int i = 0; i < n_components * n_dofs; ++i)
        {
          solution[i] = constraints.read(src_ptr, group.dof_indices(cell, i));
          residual[i] = 0.0;
        }

        for(unsigned int q = 0; q < group.n_q_points; ++q)
        {
          Number gradient[Map::n_gradient] = {}, value[n_components] = {};
          for(unsigned int i = 0; i < n_dofs; ++i)
          {
            for(unsigned int d = 0; d < dim; ++d)
            {
              Number const shape_gradient = group.shape_gradients(i, d, q);
              for(unsigned int c = 0; c < n_components; ++c)
                gradient[c * dim + d] += shape_gradient * solution[c * n_dofs + i];
            }
            if(group.with_values)
              for(unsigned int c = 0; c < n_components; ++c)
                value[c] += group.shape_values(i, q) * solution[c * n_dofs + i];
          }

          group.template apply_map<type>(cell, q, gradient, value);

          for(unsigned int i = 0; i < n_dofs; ++i)
          {
            for(unsigned int d = 0; d < dim; ++d)
            {
              Number const shape_gradient = group.shape_gradients(i, d, q);
              for(unsigned int c = 0; c < n_components; ++c)
                residual[c * n_dofs + i] += shape_gradient * gradient[c * dim + d];
            }
            if(group.with_values)
              for(unsigned int c = 0; c < n_components; ++c)
                residual[c * n_dofs + i] += group.shape_values(i, q) * value[c];
          }
        }

        for(unsigned int i = 0; i < n_components * n_dofs; ++i)
          constraints.add(dst_ptr, group.dof_indices(cell, i), residual[i]);
      });
    Kokkos::fence();
  }

  template<QuadraturePointMapType type>
  void
  add_diagonal(CellGroup const & group_in, VectorType & diagonal) const
  {
    CellGroupDevice const group(group_in);

    Number *   dst_ptr     = diagonal.get_values();
    auto const constraints = constrained_dofs;

    Kokkos::parallel_for(
      "ExaDG::Portable::QuadraturePointOperatorGeneral::add_diagonal",
      Kokkos::RangePolicy<ExecutionSpace>(0, group.n_cells),
      KOKKOS_LAMBDA(int const cell) {
        unsigned int const n_dofs = group.n_dofs;

        // Entry (i, j) of the element matrix.
        auto const calculate_entry = [&](unsigned int const i, unsigned int const j) {
          unsigned int const c_i = i / n_dofs, c_j = j / n_dofs;
          Number             sum = 0.0;
          for(unsigned int q = 0; q < group.n_q_points; ++q)
          {
            Number gradient[Map::n_gradient] = {}, value[n_components] = {};
            for(unsigned int d = 0; d < dim; ++d)
              gradient[c_j * dim + d] = group.shape_gradients(j % n_dofs, d, q);
            value[c_j] = group.shape_values(j % n_dofs, q);

            group.template apply_map<type>(cell, q, gradient, value);

            for(unsigned int d = 0; d < dim; ++d)
              sum += group.shape_gradients(i % n_dofs, d, q) * gradient[c_i * dim + d];
            if(group.with_values)
              sum += group.shape_values(i % n_dofs, q) * value[c_i];
          }
          return sum;
        };

        for(unsigned int j = 0; j < n_components * n_dofs; ++j)
        {
          unsigned int const index = group.dof_indices(cell, j);
          if(index < constraints.size)
            Kokkos::atomic_add(&dst_ptr[index], calculate_entry(j, j));

          // A constrained degree of freedom couples the degrees of freedom it depends on with
          // themselves, and with all others of the cell that depend on the same.
          for(unsigned int i = 0; i < j; ++i)
          {
            unsigned int const index_i = group.dof_indices(cell, i);
            if(index < constraints.size and index_i < constraints.size)
              continue;

            Number const weight =
              calculate_weight(constraints, index, index_i, dst_ptr, Number(0.0));
            if(weight != Number(0.0))
              calculate_weight(constraints,
                               index,
                               index_i,
                               dst_ptr,
                               calculate_entry(i, j) + calculate_entry(j, i));
          }
          if(index >= constraints.size)
            calculate_weight(constraints, index, index, dst_ptr, calculate_entry(j, j));
        }
      });
    Kokkos::fence();
  }

private:
  /**
   * Adds `entry` times the product of the weights to all degrees of freedom that both `index_i` and
   * `index_j` depend on. Returns the sum of the absolute values of these products.
   */
  static DEAL_II_HOST_DEVICE Number
  calculate_weight(ConstrainedDoFs<Number> const & constraints,
                   unsigned int const              index_i,
                   unsigned int const              index_j,
                   Number *                        diagonal,
                   Number const                    entry)
  {
    unsigned int const size = constraints.size;

    unsigned int const n_i = index_i < size ? 1 :
                                              constraints.offsets(index_i - size + 1) -
                                                constraints.offsets(index_i - size);
    unsigned int const n_j = index_j < size ? 1 :
                                              constraints.offsets(index_j - size + 1) -
                                                constraints.offsets(index_j - size);

    Number sum = 0.0;
    for(unsigned int k = 0; k < n_i; ++k)
    {
      unsigned int const position_i = index_i < size ? 0 : constraints.offsets(index_i - size) + k;
      unsigned int const dof_i      = index_i < size ? index_i : constraints.columns(position_i);
      Number const       weight_i   = index_i < size ? Number(1.0) : constraints.values(position_i);
      for(unsigned int l = 0; l < n_j; ++l)
      {
        unsigned int const position_j =
          index_j < size ? 0 : constraints.offsets(index_j - size) + l;
        unsigned int const dof_j    = index_j < size ? index_j : constraints.columns(position_j);
        Number const       weight_j = index_j < size ? Number(1.0) : constraints.values(position_j);
        if(dof_i == dof_j)
        {
          Number const weight = weight_i * weight_j;
          sum += Kokkos::abs(weight);
          if(entry != Number(0.0))
            Kokkos::atomic_add(&diagonal[dof_i], weight * entry);
        }
      }
    }
    return sum;
  }

  OperatorHost const & operator_host;

  std::shared_ptr<Evaluator> evaluator;

  QuadraturePointMapForm form;

  bool const with_values;

  dealii::types::global_dof_index n_dofs;

  std::shared_ptr<GroupPartitioner const> partitioner;

  std::vector<CellGroup> groups;

  ConstrainedDoFs<Number> constrained_dofs;

  // constrained degrees of freedom owned by this process
  Kokkos::View<unsigned int *, MemorySpace> constrained_indices;

  BoundaryFaceOperator<dim, n_components, Number> boundary_face_operator;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_QUADRATURE_POINT_OPERATOR_GENERAL_H_ */
