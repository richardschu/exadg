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
 *
 * Source: https://github.com/MeltPoolDG/MeltPoolDG
 * Author: Peter Munch, Magdalena Schreter, TUM, December 2020
 */

#ifndef EXADG_OPERATORS_ADAPTIVE_MESH_REFINEMENT_H_
#define EXADG_OPERATORS_ADAPTIVE_MESH_REFINEMENT_H_

// C/C++
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

// deal.II
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/grid_refinement.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/distributed/tria_base.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/component_mask.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/solution_transfer.h>

// ExaDG
#include <exadg/grid/grid_data.h>
#include <exadg/operators/quadrature.h>
#include <exadg/utilities/enum_utilities.h>
#include <exadg/utilities/print_functions.h>

namespace ExaDG
{
enum class AMRMarkingStrategy
{
  FixedNumber,
  FixedFraction
};

struct AdaptiveMeshRefinementData
{
  AdaptiveMeshRefinementData()
    : trigger_every_n_time_steps(1),
      n_refinement_cycles(1),
      maximum_refinement_level(10),
      minimum_refinement_level(0),
      max_n_cells(dealii::numbers::invalid_dof_index),
      preserve_boundary_cells(false),
      marking_strategy(AMRMarkingStrategy::FixedNumber),
      fraction_of_cells_to_be_refined(0.0),
      fraction_of_cells_to_be_coarsened(0.0)
  {
  }

  void
  print(dealii::ConditionalOStream const & pcout, bool const unsteady = true) const
  {
    print_parameter(pcout, "Enable adaptivity", true);
    if(unsteady)
      print_parameter(pcout, "Triggered every n time steps", trigger_every_n_time_steps);
    else
      print_parameter(pcout, "Refinement cycles (steady)", n_refinement_cycles);
    print_parameter(pcout, "Maximum refinement level", maximum_refinement_level);
    print_parameter(pcout, "Minimum refinement level", minimum_refinement_level);
    if(max_n_cells != dealii::numbers::invalid_dof_index)
      print_parameter(pcout, "Maximum number of cells", max_n_cells);
    print_parameter(pcout, "Preserve boundary cells", preserve_boundary_cells);
    if(marking_strategy != AMRMarkingStrategy::FixedNumber)
      print_parameter(pcout, "Marking strategy", Utilities::enum_to_string(marking_strategy));
    print_parameter(pcout, "Fraction of cells to be refined", fraction_of_cells_to_be_refined);
    print_parameter(pcout, "Fraction of cells to be coarsened", fraction_of_cells_to_be_coarsened);
  }

  unsigned int trigger_every_n_time_steps;
  unsigned int n_refinement_cycles;

  int                              maximum_refinement_level;
  int                              minimum_refinement_level;
  dealii::types::global_cell_index max_n_cells;
  bool                             preserve_boundary_cells;

  AMRMarkingStrategy marking_strategy;
  double             fraction_of_cells_to_be_refined;
  double             fraction_of_cells_to_be_coarsened;
};

/**
 * Check the parameters of adaptive mesh refinement for the given `grid_data`.
 */
inline void
check_adaptivity(AdaptiveMeshRefinementData const & amr_data, GridData const & grid_data)
{
  AssertThrow(amr_data.maximum_refinement_level >= amr_data.minimum_refinement_level,
              dealii::ExcMessage("maximum_refinement_level must be >= minimum_refinement_level."));

  AssertThrow(grid_data.element_type == ElementType::Hypercube or
                grid_data.triangulation_type == TriangulationType::FullyDistributed,
              dealii::ExcMessage("Adaptive mesh refinement of simplex meshes requires "
                                 "TriangulationType::FullyDistributed."));
}

/**
 * Check if adaptive mesh refinement should be triggered depending on the
 * time_step_number.
 */
inline bool
trigger_coarsening_and_refinement_now(unsigned int const trigger_every_n_time_steps,
                                      unsigned int const time_step_number)
{
  return ((time_step_number == 0) or not(time_step_number % trigger_every_n_time_steps));
}

/**
 * Limit the coarsening and refinement by adapting the flags set in the
 * triangulation. This considers the maximum and minimum refinement levels
 * provided and removes refinement/coarsening flags on the boundary if
 * requested.
 */
template<int dim>
void
limit_coarsening_and_refinement(dealii::Triangulation<dim> &       tria,
                                AdaptiveMeshRefinementData const & amr_data,
                                int const                          min_level_floor = 0)
{
  int const effective_min_level = std::max(amr_data.minimum_refinement_level, min_level_floor);

  for(auto & cell : tria.active_cell_iterators())
  {
    if(cell->is_locally_owned())
    {
      // Clear refinement flags on or above maximum refinement level.
      if(cell->level() >= amr_data.maximum_refinement_level)
      {
        cell->clear_refine_flag();
      }

      // Clear coarsening flags on or below minimum refinement level.
      if(cell->level() <= effective_min_level)
      {
        cell->clear_coarsen_flag();
      }

      // Do not coarsen/refine cells along boundary if requested.
      if(amr_data.preserve_boundary_cells and cell->at_boundary())
      {
        cell->clear_refine_flag();
        cell->clear_coarsen_flag();
      }
    }
  }
}

/**
 * Loop over cells and check for refinement/coarsening flags set.
 */
template<int dim>
bool
any_cells_flagged_for_coarsening_or_refinement(dealii::Triangulation<dim> const & tria)
{
  bool any_flag_set = false;

  for(auto & cell : tria.active_cell_iterators())
  {
    if(cell->is_locally_owned())
    {
      if(cell->refine_flag_set() or cell->coarsen_flag_set())
      {
        any_flag_set = true;
        break;
      }
    }
  }

  any_flag_set = dealii::Utilities::MPI::logical_or(any_flag_set, tria.get_mpi_communicator());

  return any_flag_set;
}

/**
 * Compute per-cell Kelly error indicators on locally owned active cells for
 * hypercube and simplex meshes across Serial, Distributed, and FullyDistributed
 * triangulations.
 */
template<int dim, typename Number, typename VectorType>
void
compute_kelly_error_estimator(dealii::Triangulation<dim> const &        tria,
                              dealii::DoFHandler<dim> const &           dof_handler,
                              dealii::AffineConstraints<Number> const & constraints,
                              dealii::Mapping<dim> const &              mapping,
                              VectorType const &                        solution,
                              unsigned int const                        n_face_quadrature_points,
                              dealii::Vector<float> &                   estimated_error_per_cell,
                              dealii::ComponentMask const &             component_mask = {})
{
  VectorType locally_relevant_solution;
  locally_relevant_solution.reinit(dof_handler.locally_owned_dofs(),
                                   dealii::DoFTools::extract_locally_relevant_dofs(dof_handler),
                                   dof_handler.get_mpi_communicator());
  locally_relevant_solution.copy_locally_owned_data_from(solution);
  constraints.distribute(locally_relevant_solution);
  locally_relevant_solution.update_ghost_values();

  std::shared_ptr<dealii::hp::QCollection<dim - 1>> const face_quadrature =
    create_quadrature<dim - 1>(get_element_type(tria), n_face_quadrature_points);

  estimated_error_per_cell.reinit(tria.n_active_cells());

  dealii::types::subdomain_id const subdomain_id =
    (dynamic_cast<dealii::parallel::TriangulationBase<dim> const *>(&tria) != nullptr) ?
      tria.locally_owned_subdomain() :
      dealii::numbers::invalid_subdomain_id;

  dealii::KellyErrorEstimator<dim>::estimate(mapping,
                                             dof_handler,
                                             (*face_quadrature)[0],
                                             {},
                                             locally_relevant_solution,
                                             estimated_error_per_cell,
                                             component_mask,
                                             nullptr,
                                             0,
                                             subdomain_id);
}

/**
 * Combine multiple per-cell error indicator vectors using scale-invariant
 * global-L2 normalization so fields with different physical units contribute
 * according to `weights`.
 */
template<int dim>
void
combine_cell_error_estimates(dealii::Triangulation<dim> const &         tria,
                             std::vector<dealii::Vector<float>> const & field_errors,
                             std::vector<double> const &                weights,
                             dealii::Vector<float> &                    combined_error)
{
  AssertThrow(not field_errors.empty(),
              dealii::ExcMessage("At least one field error vector is required."));
  AssertDimension(field_errors.size(), weights.size());

  combined_error.reinit(tria.n_active_cells());
  combined_error = 0.0f;

  MPI_Comm const     mpi_comm = tria.get_mpi_communicator();
  unsigned int const n_fields = field_errors.size();

  std::vector<double> inv_norms(n_fields, 0.0);
  for(unsigned int m = 0; m < n_fields; ++m)
  {
    AssertDimension(field_errors[m].size(), tria.n_active_cells());
    double local_sq = 0.0;
    for(auto const & cell : tria.active_cell_iterators())
    {
      if(cell->is_locally_owned())
      {
        double const val = static_cast<double>(field_errors[m][cell->active_cell_index()]);
        local_sq += val * val;
      }
    }
    double const global_norm = std::sqrt(dealii::Utilities::MPI::sum(local_sq, mpi_comm));
    inv_norms[m]             = (global_norm > 0.0) ? (weights[m] / global_norm) : 0.0;
  }

  for(auto const & cell : tria.active_cell_iterators())
  {
    if(cell->is_locally_owned())
    {
      unsigned int const idx    = cell->active_cell_index();
      double             sum_sq = 0.0;
      for(unsigned int m = 0; m < n_fields; ++m)
      {
        double const scaled = inv_norms[m] * static_cast<double>(field_errors[m][idx]);
        sum_sq += scaled * scaled;
      }
      combined_error[idx] = static_cast<float>(std::sqrt(sum_sq));
    }
  }
}

/**
 * Mark active cells for refinement and coarsening on Serial, Distributed, and
 * FullyDistributed triangulations according to `amr_data`.
 */
template<int dim>
void
mark_cells_from_error_estimate(dealii::Triangulation<dim> &       tria,
                               dealii::Vector<float> const &      estimated_error_per_cell,
                               AdaptiveMeshRefinementData const & amr_data)
{
  dealii::types::global_cell_index const max_cells =
    (amr_data.max_n_cells == dealii::numbers::invalid_dof_index) ?
      std::numeric_limits<dealii::types::global_cell_index>::max() :
      amr_data.max_n_cells;

  double const top_fraction    = amr_data.fraction_of_cells_to_be_refined;
  double const bottom_fraction = amr_data.fraction_of_cells_to_be_coarsened;

  bool const is_parallel =
    (dynamic_cast<dealii::parallel::TriangulationBase<dim> *>(&tria) != nullptr);

  auto const mark_fixed_number = [&](double const top, double const bottom) {
    if(is_parallel)
      dealii::parallel::distributed::GridRefinement::refine_and_coarsen_fixed_number(
        tria, estimated_error_per_cell, top, bottom, max_cells);
    else
      dealii::GridRefinement::refine_and_coarsen_fixed_number(
        tria, estimated_error_per_cell, top, bottom, max_cells);
  };

  if(amr_data.marking_strategy == AMRMarkingStrategy::FixedFraction)
  {
    if(is_parallel)
      dealii::parallel::distributed::GridRefinement::refine_and_coarsen_fixed_fraction(
        tria, estimated_error_per_cell, top_fraction, bottom_fraction);
    else
      dealii::GridRefinement::refine_and_coarsen_fixed_fraction(tria,
                                                                estimated_error_per_cell,
                                                                top_fraction,
                                                                bottom_fraction);

    // If refining the marked cells would exceed the maximum number of cells,
    // mark the same numbers of cells as above, but limited by the maximum
    // number of cells.
    if(amr_data.max_n_cells != dealii::numbers::invalid_dof_index)
    {
      std::array<dealii::types::global_cell_index, 2> n_flagged = {{0, 0}};
      for(auto const & cell : tria.active_cell_iterators())
        if(cell->is_locally_owned())
        {
          if(cell->refine_flag_set())
            ++n_flagged[0];
          else if(cell->coarsen_flag_set())
            ++n_flagged[1];
        }
      dealii::Utilities::MPI::sum(
        dealii::ArrayView<dealii::types::global_cell_index const>(n_flagged.data(),
                                                                  n_flagged.size()),
        tria.get_mpi_communicator(),
        dealii::ArrayView<dealii::types::global_cell_index>(n_flagged.data(), n_flagged.size()));

      dealii::types::global_cell_index const n_cells = tria.n_global_active_cells();
      if(n_cells + n_flagged[0] * ((1u << dim) - 1) > max_cells)
      {
        for(auto const & cell : tria.active_cell_iterators())
        {
          cell->clear_refine_flag();
          cell->clear_coarsen_flag();
        }
        mark_fixed_number(static_cast<double>(n_flagged[0]) / n_cells,
                          static_cast<double>(n_flagged[1]) / n_cells);
      }
    }
  }
  else
  {
    mark_fixed_number(top_fraction, bottom_fraction);
  }
}

template<int dim, typename Number, typename VectorType>
void
mark_cells_kelly_error_estimator(dealii::Triangulation<dim> &              tria,
                                 dealii::DoFHandler<dim> const &           dof_handler,
                                 dealii::AffineConstraints<Number> const & constraints,
                                 dealii::Mapping<dim> const &              mapping,
                                 VectorType const &                        solution,
                                 unsigned int const                        n_face_quadrature_points,
                                 AdaptiveMeshRefinementData const &        amr_data,
                                 dealii::ComponentMask const &             component_mask = {})
{
  dealii::Vector<float> estimated_error_per_cell;
  compute_kelly_error_estimator(tria,
                                dof_handler,
                                constraints,
                                mapping,
                                solution,
                                n_face_quadrature_points,
                                estimated_error_per_cell,
                                component_mask);

  mark_cells_from_error_estimate(tria, estimated_error_per_cell, amr_data);
}

/**
 * Stationary multi-round adaptive refinement driver: solves and postprocesses
 * on the initial mesh, then runs up to `amr_data.n_refinement_cycles` rounds of
 * `[adapt_mesh() -> solve_and_postprocess()]`, stopping early if no cells are
 * flagged for coarsening or refinement.
 */
inline void
run_steady_adaptive_refinement_loop(bool const                         enable_adaptivity,
                                    AdaptiveMeshRefinementData const & amr_data,
                                    std::function<void()> const &      solve_and_postprocess,
                                    std::function<bool()> const &      adapt_mesh,
                                    dealii::ConditionalOStream const & pcout)
{
  solve_and_postprocess();

  if(not enable_adaptivity)
    return;

  for(unsigned int cycle = 0; cycle < amr_data.n_refinement_cycles; ++cycle)
  {
    pcout << std::endl
          << "Stationary adaptive mesh refinement cycle " << (cycle + 1) << " / "
          << amr_data.n_refinement_cycles << " ..." << std::endl;

    bool const mesh_changed = adapt_mesh();
    if(not mesh_changed)
    {
      pcout << "No cells flagged for refinement or coarsening; stopping adaptive loop."
            << std::endl;
      break;
    }

    solve_and_postprocess();
  }
}

} // namespace ExaDG

#endif /* EXADG_OPERATORS_ADAPTIVE_MESH_REFINEMENT_H_ */
