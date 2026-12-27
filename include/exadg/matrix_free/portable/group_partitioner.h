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

#ifndef EXADG_MATRIX_FREE_PORTABLE_GROUP_PARTITIONER_H_
#define EXADG_MATRIX_FREE_PORTABLE_GROUP_PARTITIONER_H_

// deal.II
#include <deal.II/base/index_set.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

// ExaDG
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/matrix_free/portable/vector.h>
#include <exadg/utilities/profiler.h>

// C/C++
#include <algorithm>
#include <memory>
#include <type_traits>
#include <utility>

namespace ExaDG
{
namespace Portable
{
/**
 * Numbering of the vectors on the device, which contain the locally owned entries of all ranks of
 * a RankGroup, and copies between them and the vectors on the CPU.
 */
class GroupPartitioner
{
public:
  /**
   * `owned` and `relevant` are the indices of this rank. The latter are the entries used by this
   * rank, and may include locally owned ones.
   */
  GroupPartitioner(MPI_Comm const &         mpi_comm,
                   dealii::IndexSet const & owned,
                   dealii::IndexSet const & relevant);

  /**
   * Uses the locally relevant degrees of freedom.
   */
  template<int dim>
  GroupPartitioner(dealii::DoFHandler<dim> const & dof_handler)
    : GroupPartitioner(dof_handler.get_mpi_communicator(),
                       dof_handler.locally_owned_dofs(),
                       dealii::DoFTools::extract_locally_relevant_dofs(dof_handler))
  {
  }

  /**
   * Partitioner of the vectors on the device, without any entries if this rank is not the owner of
   * the group.
   */
  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> const &
  get_partitioner() const
  {
    return partitioner;
  }

  RankGroup const &
  get_group() const
  {
    return *group;
  }

  std::shared_ptr<RankGroup const> const &
  get_group_pointer() const
  {
    return group;
  }

  /**
   * Returns the index in the vectors on the device, can be called by all ranks of the group.
   */
  unsigned int
  get_index(dealii::types::global_dof_index const global_index) const
  {
    if(global_index >= begin and global_index < begin + n_owned)
      return global_index - begin;
    else
    {
      auto const index = ghosts.index_within_set(global_index);
      Assert(index != dealii::numbers::invalid_dof_index, dealii::ExcInternalError());
      return n_owned + index;
    }
  }

  /**
   * Number of entries of the vectors on the device, including ghost entries of other groups.
   */
  unsigned int
  size() const
  {
    return n_owned + ghosts.n_elements();
  }

  /**
   * First entry and number of entries owned by all ranks of the group.
   */
  std::pair<dealii::types::global_dof_index, unsigned int>
  get_owned_range() const
  {
    return {begin, n_owned};
  }

  /**
   * Entries of other groups used by the ranks of this group.
   */
  dealii::IndexSet const &
  get_ghosts() const
  {
    return ghosts;
  }

  bool
  has_ghosts_on_any_rank() const
  {
    return any_ghosts;
  }

  /**
   * Copy the locally owned entries of all ranks of the group between the CPU and the device, have
   * to be called by all of them. The number types may be different.
   */
  template<typename Number, typename NumberHost>
  void
  copy_to_device(VectorDevice<Number> & dst, VectorHost<NumberHost> const & src) const
  {
    ProfilerScope const scope("Copy to GPU");

    AssertThrow(src.locally_owned_size() == n_owned_rank and
                  dst.locally_owned_size() == partitioner->locally_owned_size(),
                dealii::ExcMessage("The vectors do not belong to this partitioner."));

    auto const view_dst = get_view(dst);
    if constexpr(std::is_same_v<Number, NumberHost>)
      if(group->size() == 1)
      {
        Kokkos::deep_copy(view_dst, get_view_host(src));
        return;
      }

    SharedView<Kokkos::View<Number *, MemorySpace>> const values(*group,
                                                                 true /* pinned */,
                                                                 std::size_t(n_owned));
    if(n_owned_rank > 0)
      std::copy(src.begin(), src.end(), &values(offset_rank));
    values.copy_to_device(view_dst);
  }

  template<typename Number, typename NumberHost>
  void
  copy_to_host(VectorHost<NumberHost> & dst, VectorDevice<Number> const & src) const
  {
    ProfilerScope const scope("Copy to CPU");

    AssertThrow(dst.locally_owned_size() == n_owned_rank and
                  src.locally_owned_size() == partitioner->locally_owned_size(),
                dealii::ExcMessage("The vectors do not belong to this partitioner."));

    auto const view_src = get_view(src);
    if constexpr(std::is_same_v<Number, NumberHost>)
      if(group->size() == 1)
      {
        Kokkos::deep_copy(get_view_host(dst), view_src);
        return;
      }

    SharedView<Kokkos::View<Number *, MemorySpace>> const values(*group,
                                                                 true /* pinned */,
                                                                 std::size_t(n_owned));
    values.copy_to_host(view_src);
    if(n_owned_rank > 0)
      std::copy_n(&values(offset_rank), n_owned_rank, dst.begin());
  }

private:
  typedef dealii::MemorySpace::Default::kokkos_space MemorySpace;

  template<typename Number>
  static Kokkos::View<Number *, MemorySpace>
  get_view(VectorDevice<Number> const & vector)
  {
    return Kokkos::View<Number *, MemorySpace>(const_cast<Number *>(vector.get_values()),
                                               vector.locally_owned_size());
  }

  template<typename Number>
  static auto
  get_view_host(VectorHost<Number> const & vector)
  {
    return Kokkos::View<Number *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(
      const_cast<Number *>(vector.get_values()), vector.locally_owned_size());
  }

  std::shared_ptr<RankGroup const> group;

  std::shared_ptr<dealii::Utilities::MPI::Partitioner const> partitioner;

  // entries of all ranks of the group
  dealii::types::global_dof_index begin   = 0;
  unsigned int                    n_owned = 0;
  dealii::IndexSet                ghosts;
  bool                            any_ghosts = false;

  // entries of this rank
  unsigned int offset_rank  = 0;
  unsigned int n_owned_rank = 0;
};

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_GROUP_PARTITIONER_H_ */
