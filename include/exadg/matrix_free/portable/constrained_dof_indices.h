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
#include <deal.II/base/partitioner.h>
#include <deal.II/lac/affine_constraints.h>

// ExaDG
#include <exadg/matrix_free/portable/vector.h>

// C/C++
#include <algorithm>
#include <string>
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

  // locally owned and ghost entries of the vectors
  unsigned int size = 0;

  Kokkos::View<unsigned int *, MemorySpace> offsets, columns;
  Kokkos::View<Number *, MemorySpace>       values;
};

/**
 * Collects the constraints that are used by the indices requested with `get_index()`.
 */
template<typename Number>
class ConstrainedDoFsBuilder
{
public:
  ConstrainedDoFsBuilder(dealii::AffineConstraints<Number> const &   constraints,
                         dealii::Utilities::MPI::Partitioner const & partitioner)
    : constraints(constraints),
      partitioner(partitioner),
      size(partitioner.locally_owned_size() + partitioner.n_ghost_indices()),
      offsets(1, 0)
  {
  }

  unsigned int
  get_index(dealii::types::global_dof_index const global_index)
  {
    if(not(constraints.is_constrained(global_index)))
      return partitioner.global_to_local(global_index);

    auto const [row, is_new] = rows.insert({global_index, rows.size()});
    if(is_new)
    {
      for(auto const & [column, value] : *constraints.get_constraint_entries(global_index))
      {
        columns.push_back(partitioner.global_to_local(column));
        values.push_back(value);
      }
      offsets.push_back(columns.size());
    }
    return size + row->second;
  }

  ConstrainedDoFs<Number>
  copy_to_device() const
  {
    ConstrainedDoFs<Number> result;
    result.size = size;
    copy(result.offsets, "constraint_offsets", offsets);
    copy(result.columns, "constraint_columns", columns);
    copy(result.values, "constraint_values", values);
    return result;
  }

private:
  template<typename View, typename Vector>
  static void
  copy(View & view, std::string const & name, Vector const & vector)
  {
    view                 = View(name, vector.size());
    auto const view_host = Kokkos::create_mirror_view(view);
    std::copy(vector.begin(), vector.end(), view_host.data());
    Kokkos::deep_copy(view, view_host);
  }

  dealii::AffineConstraints<Number> const &   constraints;
  dealii::Utilities::MPI::Partitioner const & partitioner;
  unsigned int const                          size;

  std::unordered_map<dealii::types::global_dof_index, unsigned int> rows;

  std::vector<unsigned int> offsets, columns;
  std::vector<Number>       values;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_CONSTRAINED_DOF_INDICES_H_ */
