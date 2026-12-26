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
#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/mpi_consensus_algorithms.h>
#include <deal.II/base/polynomial.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe.h>
#include <deal.II/fe/fe_tools.h>
#include <deal.II/grid/cell_id_translator.h>

// ExaDG
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/matrix_free/portable/vector.h>
#include <exadg/solvers_and_preconditioners/portable/geometric_transfer.h>

// C/C++
#include <limits>
#include <map>
#include <unordered_map>
#include <utility>

namespace ExaDG
{
namespace Portable
{
namespace
{
typedef dealii::types::global_dof_index  Index;
typedef dealii::types::global_cell_index CellIndex;

// entries of a constraint
typedef std::vector<std::pair<Index, double>> ConstraintEntries;

/**
 * Global indices of the degrees of freedom of several cells one after another, and the constraints
 * of these degrees of freedom.
 */
typedef std::pair<std::vector<Index>, std::map<Index, ConstraintEntries>> CellDoFs;

/**
 * Coarse cells needed by this rank.
 */
struct CoarseCells
{
  CellDoFs dofs;

  // number of the cell in `dofs` for a cell index of the CellIDTranslator
  std::unordered_map<CellIndex, unsigned int> numbers;
};

template<int dim>
CellIndex
translate_parent(dealii::internal::CellIDTranslator<dim> const &                translator,
                 typename dealii::DoFHandler<dim>::active_cell_iterator const & cell)
{
  typename dealii::Triangulation<dim>::cell_iterator const parent(*cell->parent());
  return translator.translate(parent);
}

/**
 * A cell on the fine level has either been coarsened, or is part of the coarse mesh as well.
 */
template<int dim, typename Number>
CoarseCells
get_coarse_cells(dealii::DoFHandler<dim> const &                 dof_handler_fine,
                 dealii::DoFHandler<dim> const &                 dof_handler_coarse,
                 dealii::AffineConstraints<Number> const &       constraints,
                 std::vector<unsigned int> const &               numbering,
                 dealii::internal::CellIDTranslator<dim> const & translator)
{
  MPI_Comm const     comm = dof_handler_fine.get_mpi_communicator();
  unsigned int const rank = dealii::Utilities::MPI::this_mpi_process(comm);

  dealii::IndexSet owned(translator.size());
  {
    std::vector<CellIndex> indices;
    for(auto const & cell : dof_handler_coarse.active_cell_iterators())
      if(cell->is_locally_owned())
        indices.push_back(translator.translate(cell));
    std::sort(indices.begin(), indices.end());
    owned.add_indices(indices.begin(), indices.end());
    owned.compress();
  }

  dealii::IndexSet candidates(translator.size());
  {
    std::vector<CellIndex> indices;
    for(auto const & cell : dof_handler_fine.active_cell_iterators())
      if(cell->is_locally_owned())
      {
        indices.push_back(translator.translate(cell));
        if(cell->level() > 0)
          indices.push_back(translate_parent<dim>(translator, cell));
      }
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    candidates.add_indices(indices.begin(), indices.end());
    candidates.compress();
  }

  // The owner is invalid if the cell is not part of the coarse mesh.
  std::vector<unsigned int> const owners =
    dealii::Utilities::MPI::compute_index_owner(owned, candidates, comm);

  std::map<unsigned int, std::vector<CellIndex>> requests;
  {
    unsigned int i = 0;
    for(CellIndex const index : candidates)
    {
      if(owners[i] != dealii::numbers::invalid_unsigned_int)
        requests[owners[i]].push_back(index);
      ++i;
    }
  }

  auto const collect_dofs = [&](std::vector<CellIndex> const & cells) {
    CellDoFs result;
    result.first.reserve(cells.size() * numbering.size());

    std::vector<Index> indices(numbering.size());
    for(CellIndex const index : cells)
    {
      auto const cell = dof_handler_coarse.get_triangulation()
                          .create_cell_iterator(translator.to_cell_id(index))
                          ->as_dof_handler_iterator(dof_handler_coarse);
      cell->get_dof_indices(indices);
      for(unsigned int const i : numbering)
      {
        result.first.push_back(indices[i]);
        if(constraints.is_constrained(indices[i]))
        {
          auto const & entries = *constraints.get_constraint_entries(indices[i]);
          result.second.try_emplace(indices[i], entries.begin(), entries.end());
        }
      }
    }
    return result;
  };

  CoarseCells result;

  auto const add_dofs = [&](unsigned int const owner, CellDoFs const & dofs) {
    for(CellIndex const index : requests.at(owner))
      result.numbers.insert({index, result.numbers.size()});
    result.dofs.first.insert(result.dofs.first.end(), dofs.first.begin(), dofs.first.end());
    result.dofs.second.insert(dofs.second.begin(), dofs.second.end());
  };

  std::vector<unsigned int> targets;
  for(auto const & [owner, cells] : requests)
    if(owner == rank)
      add_dofs(rank, collect_dofs(cells));
    else
      targets.push_back(owner);

  dealii::Utilities::MPI::ConsensusAlgorithms::selector<std::vector<CellIndex>, CellDoFs>(
    targets,
    [&](unsigned int const owner) { return requests.at(owner); },
    [&](unsigned int const, std::vector<CellIndex> const & cells) { return collect_dofs(cells); },
    add_dofs,
    comm);

  return result;
}
} // namespace

template<int dim, typename Number>
void
GeometricTransfer<dim, Number>::reinit(dealii::DoFHandler<dim> const &           dof_handler_fine,
                                       dealii::DoFHandler<dim> const &           dof_handler_coarse,
                                       dealii::AffineConstraints<Number> const & constraints_fine,
                                       dealii::AffineConstraints<Number> const & constraints_coarse,
                                       GroupPartitioner const &                  partitioner_fine,
                                       GroupPartitioner const &                  partitioner_coarse)
{
  dealii::FiniteElement<dim> const & fe = dof_handler_fine.get_fe();

  AssertThrow(dof_handler_fine.get_fe_collection().size() == 1 and
                fe.reference_cell().is_hyper_cube() and fe.n_dofs_per_vertex() > 0 and
                fe.has_support_points(),
              dealii::ExcMessage("Only implemented for continuous elements on hypercubes."));
  AssertThrow(fe == dof_handler_coarse.get_fe(),
              dealii::ExcMessage("The finite elements of the two levels have to be the same."));

  RankGroup const & group = partitioner_fine.get_group();

  this->dof_handler_fine   = &dof_handler_fine;
  this->partitioner_fine   = partitioner_fine.get_partitioner();
  this->partitioner_coarse = partitioner_coarse.get_partitioner();

  n_components = fe.n_components();
  n_dofs_1d    = fe.degree + 1;

  unsigned int const n_dofs           = fe.n_dofs_per_cell();
  unsigned int const n_dofs_component = n_dofs / n_components;

  // lexicographic numbering of all components
  std::vector<unsigned int> const lexicographic =
    dealii::FETools::lexicographic_to_hierarchic_numbering<dim>(fe.degree);
  std::vector<unsigned int> numbering(n_dofs);
  for(unsigned int c = 0; c < n_components; ++c)
    for(unsigned int i = 0; i < n_dofs_component; ++i)
      numbering[c * n_dofs_component + i] = fe.component_to_system_index(c, lexicographic[i]);

  if(group.is_owner())
  {
    std::vector<dealii::Point<1>> points(n_dofs_1d);
    for(unsigned int i = 0; i < n_dofs_1d; ++i)
      points[i][0] = fe.unit_support_point(numbering[i])[0];
    auto const polynomials = dealii::Polynomials::generate_complete_Lagrange_basis(points);

    matrices                 = decltype(matrices)("matrices", 3, n_dofs_1d, n_dofs_1d);
    auto const matrices_host = Kokkos::create_mirror_view(matrices);
    for(unsigned int i = 0; i < n_dofs_1d; ++i)
      for(unsigned int j = 0; j < n_dofs_1d; ++j)
      {
        matrices_host(0, i, j) = polynomials[j].value(0.5 * points[i][0]);
        matrices_host(1, i, j) = polynomials[j].value(0.5 + 0.5 * points[i][0]);
        matrices_host(2, i, j) = i == j ? 1.0 : 0.0;
      }
    Kokkos::deep_copy(matrices, matrices_host);
  }

  dealii::internal::CellIDTranslator<dim> const translator(dof_handler_fine.get_triangulation());

  CoarseCells const coarse = get_coarse_cells(
    dof_handler_fine, dof_handler_coarse, constraints_coarse, numbering, translator);

  // degrees of freedom on the coarse level
  std::shared_ptr<GroupPartitioner const> partitioner_transfer;
  {
    std::vector<Index> relevant;
    for(Index const index : coarse.dofs.first)
      if(coarse.dofs.second.count(index) == 0)
        relevant.push_back(index);
    for(auto const & [row, entries] : coarse.dofs.second)
      for(auto const & [column, value] : entries)
        relevant.push_back(column);
    std::sort(relevant.begin(), relevant.end());
    relevant.erase(std::unique(relevant.begin(), relevant.end()), relevant.end());

    dealii::IndexSet relevant_dofs(dof_handler_coarse.n_dofs());
    relevant_dofs.add_indices(relevant.begin(), relevant.end());
    relevant_dofs.compress();

    partitioner_transfer =
      std::make_shared<GroupPartitioner const>(dof_handler_coarse.get_mpi_communicator(),
                                               dof_handler_coarse.locally_owned_dofs(),
                                               relevant_dofs);
  }

  use_vector_coarse = partitioner_transfer->has_ghosts_on_any_rank();
  vector_coarse.reinit(use_vector_coarse ?
                         partitioner_transfer->get_partitioner() :
                         std::make_shared<dealii::Utilities::MPI::Partitioner const>());

  // constraints on the coarse level
  std::unordered_map<Index, unsigned int> rows;
  {
    std::size_t n_entries_rank = 0;
    for(auto const & [row, entries] : coarse.dofs.second)
      n_entries_rank += entries.size();

    auto const [row_offset, n_rows]      = group.get_offset_and_sum(coarse.dofs.second.size());
    auto const [entry_offset, n_entries] = group.get_offset_and_sum(n_entries_rank);

    coarse_dofs.size = partitioner_transfer->size();

    auto const offsets =
      create_shared_view(group, coarse_dofs.offsets, "constraint_offsets", n_rows + 1);
    auto const columns =
      create_shared_view(group, coarse_dofs.columns, "constraint_columns", n_entries);
    auto const values =
      create_shared_view(group, coarse_dofs.values, "constraint_values", n_entries);

    std::size_t row_index = row_offset, entry = entry_offset;
    for(auto const & [row, entries] : coarse.dofs.second)
    {
      rows[row]          = coarse_dofs.size + row_index;
      offsets(row_index) = entry;
      for(auto const & [column, value] : entries)
      {
        columns(entry) = partitioner_transfer->get_index(column);
        values(entry)  = value;
        ++entry;
      }
      ++row_index;
    }
    if(group.is_owner())
      offsets(n_rows) = n_entries;

    offsets.copy_to_device(coarse_dofs.offsets);
    columns.copy_to_device(coarse_dofs.columns);
    values.copy_to_device(coarse_dofs.values);
  }

  // cells on the coarse level
  auto const [coarse_cell_offset, n_coarse_cells] = group.get_offset_and_sum(coarse.numbers.size());
  {
    auto const dof_indices = create_shared_view(
      group, dof_indices_coarse, "dof_indices_coarse", std::size_t(n_dofs), n_coarse_cells);
    for(std::size_t i = 0; i < coarse.dofs.first.size(); ++i)
    {
      Index const index = coarse.dofs.first[i];
      auto const  row   = rows.find(index);
      dof_indices(i % n_dofs, coarse_cell_offset + i / n_dofs) =
        row != rows.end() ? row->second : partitioner_transfer->get_index(index);
    }
    dof_indices.copy_to_device(dof_indices_coarse);
  }

  // cells on the fine level
  {
    dealii::VectorOperation::values constexpr add = dealii::VectorOperation::add;

    unsigned int n_cells_rank = 0;
    for(auto const & cell : dof_handler_fine.active_cell_iterators())
      if(cell->is_locally_owned())
        ++n_cells_rank;
    auto const [cell_offset, n_cells] = group.get_offset_and_sum(n_cells_rank);

    auto const cells   = create_shared_view(group, coarse_cells, "coarse_cells", n_cells);
    auto const numbers = create_shared_view(group, matrix_numbers, "matrix_numbers", n_cells);
    auto const dof_indices =
      create_shared_view(group, dof_indices_fine, "dof_indices_fine", std::size_t(n_dofs), n_cells);

    VectorHost<Number> valence(dof_handler_fine.locally_owned_dofs(),
                               dealii::DoFTools::extract_locally_relevant_dofs(dof_handler_fine),
                               dof_handler_fine.get_mpi_communicator());

    std::vector<Index> indices(n_dofs);
    std::size_t        c = cell_offset;
    for(auto const & cell : dof_handler_fine.active_cell_iterators())
      if(cell->is_locally_owned())
      {
        auto coarse_cell = coarse.numbers.find(translator.translate(cell));

        unsigned int number = 0;
        if(coarse_cell == coarse.numbers.end())
        {
          AssertThrow(cell->level() > 0, dealii::ExcInternalError());
          coarse_cell = coarse.numbers.find(translate_parent<dim>(translator, cell));

          unsigned int child = 0;
          while(cell->parent()->child_index(child) != cell->index())
            ++child;
          for(unsigned int d = 0, factor = 1; d < dim; ++d, factor *= 3)
            number += ((child >> d) & 1) * factor;
        }
        else
        {
          for(unsigned int d = 0, factor = 1; d < dim; ++d, factor *= 3)
            number += 2 * factor;
        }
        AssertThrow(coarse_cell != coarse.numbers.end(),
                    dealii::ExcMessage("The coarse mesh does not fit to the fine mesh."));

        cells(c)   = coarse_cell_offset + coarse_cell->second;
        numbers(c) = number;

        cell->get_dof_indices(indices);
        for(unsigned int i = 0; i < n_dofs; ++i)
        {
          Index const index = indices[numbering[i]];
          if(constraints_fine.is_constrained(index))
            dof_indices(i, c) = dealii::numbers::invalid_unsigned_int;
          else
          {
            dof_indices(i, c) = partitioner_fine.get_index(index);
            valence(index) += Number(1.0);
          }
        }
        ++c;
      }

    cells.copy_to_device(coarse_cells);
    numbers.copy_to_device(matrix_numbers);
    dof_indices.copy_to_device(dof_indices_fine);

    valence.compress(dealii::VectorOperation::add);
    for(Number & value : valence)
      value = value > Number(0.5) ? Number(1.0) / value : Number(0.0);

    weights.reinit(partitioner_fine.get_partitioner());
    partitioner_fine.copy_to_device(weights, valence);
    weights.update_ghost_values();
  }
}

template<int dim, typename Number>
template<bool prolongate>
void
GeometricTransfer<dim, Number>::loop(VectorType & dst, VectorType const & src) const
{
  typedef Kokkos::TeamPolicy<ExecutionSpace> TeamPolicy;
  typedef typename TeamPolicy::member_type   TeamMember;
  typedef Kokkos::View<Number *,
                       typename ExecutionSpace::scratch_memory_space,
                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>
    ScratchView;

  Number const * src_ptr     = src.get_values();
  Number *       dst_ptr     = dst.get_values();
  Number const * weights_ptr = weights.get_values();

  unsigned int const n                  = n_dofs_1d;
  unsigned int const n_dofs             = dealii::Utilities::pow(n, dim) * n_components;
  auto const         matrices           = this->matrices;
  auto const         coarse_cells       = this->coarse_cells;
  auto const         matrix_numbers     = this->matrix_numbers;
  auto const         dof_indices_fine   = this->dof_indices_fine;
  auto const         dof_indices_coarse = this->dof_indices_coarse;
  auto const         coarse_dofs        = this->coarse_dofs;

  // The team size chosen automatically by Kokkos is slow on NVIDIA GPUs.
  bool constexpr is_device = not(std::is_same_v<ExecutionSpace, Kokkos::DefaultHostExecutionSpace>);

  unsigned int const n_cells = coarse_cells.extent(0);
  TeamPolicy policy = is_device ? TeamPolicy(n_cells, 32) : TeamPolicy(n_cells, Kokkos::AUTO);
  policy.set_scratch_size(0, Kokkos::PerTeam(2 * ScratchView::shmem_size(n_dofs)));

  Kokkos::parallel_for(
    "ExaDG::Portable::GeometricTransfer", policy, KOKKOS_LAMBDA(TeamMember const & team_member) {
      int const          cell        = team_member.league_rank();
      unsigned int const coarse_cell = coarse_cells(cell);

      ScratchView const values_0(team_member.team_scratch(0), n_dofs);
      ScratchView const values_1(team_member.team_scratch(0), n_dofs);

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_dofs), [&](int const i) {
        Number value = 0.0;
        if constexpr(prolongate)
        {
          value = coarse_dofs.read(src_ptr, dof_indices_coarse(i, coarse_cell));
        }
        else
        {
          unsigned int const index = dof_indices_fine(i, cell);
          if(index != dealii::numbers::invalid_unsigned_int)
            value = src_ptr[index] * weights_ptr[index];
        }
        values_0(i) = value;
      });
      team_member.team_barrier();

      // sum factorization
      unsigned int stride = 1;
      unsigned int number = matrix_numbers(cell);
      for(unsigned int d = 0; d < dim; ++d)
      {
        Number const * const in     = d % 2 == 0 ? values_0.data() : values_1.data();
        Number * const       out    = d % 2 == 0 ? values_1.data() : values_0.data();
        unsigned int const   matrix = number % 3;

        Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_dofs), [&](int const i) {
          unsigned int const row   = (i / stride) % n;
          unsigned int const begin = i - row * stride;

          Number sum = 0.0;
          for(unsigned int k = 0; k < n; ++k)
            sum += (prolongate ? matrices(matrix, row, k) : matrices(matrix, k, row)) *
                   in[begin + k * stride];
          out[i] = sum;
        });
        team_member.team_barrier();

        stride *= n;
        number /= 3;
      }
      Number const * const values = dim % 2 == 0 ? values_0.data() : values_1.data();

      Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, n_dofs), [&](int const i) {
        if constexpr(prolongate)
        {
          unsigned int const index = dof_indices_fine(i, cell);
          if(index != dealii::numbers::invalid_unsigned_int)
            Kokkos::atomic_add(&dst_ptr[index], values[i] * weights_ptr[index]);
        }
        else
        {
          coarse_dofs.add(dst_ptr, dof_indices_coarse(i, coarse_cell), values[i]);
        }
      });
    });
  Kokkos::fence();
}

template<int dim, typename Number>
void
GeometricTransfer<dim, Number>::prolongate_and_add(VectorType & dst, VectorType const & src) const
{
  if(use_vector_coarse)
  {
    vector_coarse.copy_locally_owned_data_from(src);
    vector_coarse.update_ghost_values();
    loop<true>(dst, vector_coarse);
    vector_coarse.zero_out_ghost_values();
  }
  else
    loop<true>(dst, src);

  compress_add(dst);
}

template<int dim, typename Number>
void
GeometricTransfer<dim, Number>::restrict_and_add(VectorType & dst, VectorType const & src) const
{
  src.update_ghost_values();

  if(use_vector_coarse)
  {
    vector_coarse = Number(0.0);
    loop<false>(vector_coarse, src);
    compress_add(vector_coarse);

    // only the locally owned entries, since the ghost entries are different
    Number *       dst_ptr = dst.get_values();
    Number const * src_ptr = vector_coarse.get_values();
    Kokkos::parallel_for(
      "ExaDG::Portable::GeometricTransfer::add",
      Kokkos::RangePolicy<ExecutionSpace>(0, dst.locally_owned_size()),
      KOKKOS_LAMBDA(int const i) { dst_ptr[i] += src_ptr[i]; });
    Kokkos::fence();
  }
  else
    loop<false>(dst, src);

  src.zero_out_ghost_values();
}

template<int dim, typename Number>
void
GeometricTransfer<dim, Number>::interpolate(VectorType &, VectorType const &) const
{
  AssertThrow(false, dealii::ExcMessage("Not implemented."));
}

template<int dim, typename Number>
std::pair<bool, bool>
GeometricTransfer<dim, Number>::enable_inplace_operations_if_possible(
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> const &,
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> const &)
{
  return {not(use_vector_coarse), true};
}

template<int dim, typename Number>
std::size_t
GeometricTransfer<dim, Number>::memory_consumption() const
{
  return matrices.span() * sizeof(Number) + weights.memory_consumption() +
         vector_coarse.memory_consumption() +
         sizeof(unsigned int) * (coarse_cells.span() + matrix_numbers.span() +
                                 dof_indices_fine.span() + dof_indices_coarse.span());
}

template<int dim, typename Number>
std::pair<dealii::DoFHandler<dim> const *, unsigned int>
GeometricTransfer<dim, Number>::get_dof_handler_fine() const
{
  return {dof_handler_fine, dealii::numbers::invalid_unsigned_int};
}

template class GeometricTransfer<2, float>;
template class GeometricTransfer<2, double>;
template class GeometricTransfer<3, float>;
template class GeometricTransfer<3, double>;

} // namespace Portable
} // namespace ExaDG
