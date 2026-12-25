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

// ExaDG
#include <exadg/matrix_free/portable/group_partitioner.h>

// C/C++
#include <limits>

namespace ExaDG
{
namespace Portable
{
GroupPartitioner::GroupPartitioner(std::shared_ptr<RankGroup const> group,
                                   dealii::IndexSet const &         owned,
                                   dealii::IndexSet const &         relevant)
  : group(group), n_owned_rank(owned.n_elements())
{
  MPI_Comm const comm = group->get_communicator();

  begin =
    dealii::Utilities::MPI::min(owned.is_empty() ? owned.size() : owned.nth_index_in_set(0), comm);

  auto const [offset, sum] = group->get_offset_and_sum(n_owned_rank);
  AssertThrow(sum + relevant.n_elements() < std::numeric_limits<unsigned int>::max(),
              dealii::ExcMessage("Too many unknowns for one device."));
  offset_rank = offset;
  n_owned     = sum;
  if(n_owned == 0)
    begin = 0;

  AssertThrow(owned.is_empty() or
                (owned.is_contiguous() and owned.nth_index_in_set(0) == begin + offset_rank),
              dealii::ExcMessage("The entries of the ranks have to be numbered consecutively."));

  dealii::IndexSet owned_group(owned.size());
  owned_group.add_range(begin, begin + n_owned);

  // entries of other groups
  ghosts = relevant;
  ghosts.subtract_set(owned_group);
  if(group->size() > 1 and
     dealii::Utilities::MPI::max(static_cast<unsigned int>(not(ghosts.is_empty())), comm) > 0)
    for(auto const & ghosts_rank : dealii::Utilities::MPI::all_gather(comm, ghosts))
      ghosts.add_indices(ghosts_rank);
  ghosts.compress();

  unsigned int any_ghosts_group = ghosts.is_empty() ? 0 : 1;
  if(group->is_owner())
  {
    partitioner =
      std::make_shared<dealii::Utilities::MPI::Partitioner>(owned_group,
                                                            ghosts,
                                                            group->get_owner_communicator());
    any_ghosts_group =
      dealii::Utilities::MPI::max(any_ghosts_group, group->get_owner_communicator());
  }
  else
    partitioner = std::make_shared<dealii::Utilities::MPI::Partitioner>();
  any_ghosts = dealii::Utilities::MPI::max(any_ghosts_group, comm) > 0;
}

} // namespace Portable
} // namespace ExaDG
