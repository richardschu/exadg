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

#ifndef EXADG_MATRIX_FREE_PORTABLE_CONSTRAINED_DOF_INDICES_H_
#define EXADG_MATRIX_FREE_PORTABLE_CONSTRAINED_DOF_INDICES_H_

// deal.II
#include <deal.II/lac/affine_constraints.h>

// ExaDG
#include <exadg/matrix_free/portable/group_partitioner.h>

// C/C++
#include <unordered_map>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Access to the entries of a vector on the device with homogeneous constraints of any type
 * (Dirichlet boundary conditions, hanging nodes, periodicity). Indices smaller than `size` are
 * local indices of the vector including ghost entries, all others refer to a constraint, i.e. to a
 * linear combination of entries (empty for Dirichlet boundary conditions).
 */
template<typename Number>
struct ConstrainedDoFs
{
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  DEAL_II_HOST_DEVICE Number
  read(Number const * vector, unsigned int const index) const
  {
    if(index < size)
      return vector[index];

    Number value = 0.0;
    for(unsigned int k = offsets(index - size); k < offsets(index - size + 1); ++k)
      value += values(k) * vector[columns(k)];
    return value;
  }

  DEAL_II_HOST_DEVICE void
  add(Number * vector, unsigned int const index, Number const value) const
  {
    if(index < size)
      Kokkos::atomic_add(&vector[index], value);
    else
      for(unsigned int k = offsets(index - size); k < offsets(index - size + 1); ++k)
        Kokkos::atomic_add(&vector[columns(k)], values(k) * value);
  }

  /**
   * Number of entries of the vector that belong to `index`, and index and weight of the k-th one.
   */
  DEAL_II_HOST_DEVICE unsigned int
  n_entries(unsigned int const index) const
  {
    return index < size ? 1 : offsets(index - size + 1) - offsets(index - size);
  }

  DEAL_II_HOST_DEVICE unsigned int
  get_entry(unsigned int const index, unsigned int const k) const
  {
    return index < size ? index : columns(offsets(index - size) + k);
  }

  DEAL_II_HOST_DEVICE Number
  get_weight(unsigned int const index, unsigned int const k) const
  {
    return index < size ? Number(1.0) : values(offsets(index - size) + k);
  }

  // locally owned and ghost entries of the vectors
  unsigned int size = 0;

  Kokkos::View<unsigned int *, MemorySpace> offsets, columns;
  Kokkos::View<Number *, MemorySpace>       values;
};

/**
 * Collects the constraints that are used by the indices requested with `get_index()`. The indices
 * refer to the constraints of all ranks that share the device, hence all indices have to be passed
 * to `add()` first, and `finalize()` has to be called by all ranks. The constraints may use another
 * number type (NumberHost).
 */
template<typename Number, typename NumberHost = Number>
class ConstrainedDoFsBuilder
{
public:
  ConstrainedDoFsBuilder(dealii::AffineConstraints<NumberHost> const & constraints,
                         GroupPartitioner const &                      partitioner)
    : constraints(constraints), partitioner(partitioner)
  {
  }

  void
  add(dealii::types::global_dof_index const global_index)
  {
    if(constraints.is_constrained(global_index) and rows.insert({global_index, rows.size()}).second)
    {
      auto const & entries = *constraints.get_constraint_entries(global_index);
      n_entries.push_back(entries.size());
      for(auto const & [column, value] : entries)
      {
        columns.push_back(partitioner.get_index(column));
        values.push_back(value);
      }
    }
  }

  ConstrainedDoFs<Number>
  finalize()
  {
    RankGroup const & group = partitioner.get_group();

    first_index = partitioner.size() + group.get_offset_and_sum(rows.size()).first;

    // position of the first entry of every row
    std::vector<unsigned int> offsets;
    offsets.reserve(n_entries.size() + 1);
    unsigned int offset = group.get_offset_and_sum(columns.size()).first;
    for(unsigned int const n : n_entries)
    {
      offsets.push_back(offset);
      offset += n;
    }
    if(group.is_last_rank())
      offsets.push_back(offset);

    ConstrainedDoFs<Number> result;
    result.size = partitioner.size();
    gather_values_on_device(group, result.offsets, "constraint_offsets", offsets);
    gather_values_on_device(group, result.columns, "constraint_columns", columns);
    gather_values_on_device(group, result.values, "constraint_values", values);
    return result;
  }

  /**
   * Must only be called after `finalize()`.
   */
  unsigned int
  get_index(dealii::types::global_dof_index const global_index) const
  {
    auto const row = rows.find(global_index);
    return row != rows.end() ? first_index + row->second : partitioner.get_index(global_index);
  }

private:
  dealii::AffineConstraints<NumberHost> const & constraints;
  GroupPartitioner const &                      partitioner;

  std::unordered_map<dealii::types::global_dof_index, unsigned int> rows;

  std::vector<unsigned int> n_entries, columns;
  std::vector<Number>       values;

  // index of the first constraint of this rank
  unsigned int first_index = 0;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_CONSTRAINED_DOF_INDICES_H_ */
