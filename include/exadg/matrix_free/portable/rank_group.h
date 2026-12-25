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

#ifndef EXADG_MATRIX_FREE_PORTABLE_RANK_GROUP_H_
#define EXADG_MATRIX_FREE_PORTABLE_RANK_GROUP_H_

// deal.II
#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>

// Kokkos
#include <Kokkos_Core.hpp>

// C/C++
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ExaDG
{
namespace Portable
{
/**
 * Group of neighboring MPI ranks on one compute node that share a device (GPU). All ranks compute
 * the data of their cells and vectors on the CPU, but only one of them, the owner, copies the data
 * to the device and works with the device. The vectors on the device contain the entries of all
 * ranks of the group.
 *
 * With one rank per group, every rank is an owner and works with the device directly.
 */
class RankGroup
{
public:
  /**
   * Memory shared by the ranks of a group.
   */
  class SharedMemory
  {
  public:
    SharedMemory(RankGroup const & group, std::size_t const n_bytes);

    ~SharedMemory();

    SharedMemory(SharedMemory const &) = delete;

    SharedMemory &
    operator=(SharedMemory const &) = delete;

    void *
    data() const
    {
      return memory;
    }

    std::size_t
    size() const
    {
      return n_bytes;
    }

    /**
     * Makes the values written by one rank visible to the others.
     */
    void
    synchronize() const;

  private:
    MPI_Comm const    communicator;
    std::size_t const n_bytes;

    void *  memory = nullptr;
    MPI_Win window = MPI_WIN_NULL;

    std::unique_ptr<std::byte[]> memory_single_rank;
  };

  /**
   * `n_ranks_max` limits the number of ranks per group. With `0`, all ranks that use the same
   * device form a group.
   */
  RankGroup(MPI_Comm const & mpi_comm, unsigned int const n_ranks_max = 1);

  ~RankGroup();

  RankGroup(RankGroup const &) = delete;

  RankGroup &
  operator=(RankGroup const &) = delete;

  /**
   * Returns whether this rank works with the device.
   */
  bool
  is_owner() const
  {
    return rank == rank_owner;
  }

  /**
   * Rank of the owner in the communicator of the group.
   */
  unsigned int
  get_owner() const
  {
    return rank_owner;
  }

  /**
   * Number of ranks in this group.
   */
  unsigned int
  size() const
  {
    return n_ranks;
  }

  /**
   * Number of groups, i.e. of owners.
   */
  unsigned int
  n_groups() const
  {
    return n_owners;
  }

  /**
   * Communicator of the ranks of this group.
   */
  MPI_Comm
  get_communicator() const
  {
    return communicator;
  }

  /**
   * Communicator of the owners of all groups, which is used by the vectors on the device. It must
   * only be used by owners.
   */
  MPI_Comm
  get_owner_communicator() const
  {
    return owner_communicator;
  }

  /**
   * Returns the sum of `value` over all ranks of the group before this rank and over all ranks of
   * the group.
   */
  std::pair<std::size_t, std::size_t>
  get_offset_and_sum(std::size_t const value) const;

  /**
   * Returns shared memory, whose values are not initialized. This function and the release of the
   * returned object have to be called by all ranks of the group in the same order. The group keeps
   * released memory and returns it again in later calls, since its allocation is slow.
   */
  std::shared_ptr<SharedMemory const>
  get_shared_memory(std::size_t const n_bytes) const;

  /**
   * Frees the shared memory that is not used at the moment.
   */
  void
  release_unused_memory() const;

  /**
   * Runs `function` on the owner, while the other ranks wait. The owner may call the argument
   * `call_on_all_ranks` in order to run `function_on_all_ranks` on all ranks of the group. An
   * exception on the owner leads to an exception on all ranks.
   */
  void
  run_on_owner(
    std::function<void(std::function<void()> const & call_on_all_ranks)> const & function,
    std::function<void()> const & function_on_all_ranks = std::function<void()>()) const;

private:
  MPI_Comm communicator       = MPI_COMM_SELF;
  MPI_Comm owner_communicator = MPI_COMM_SELF;

  unsigned int rank       = 0;
  unsigned int rank_owner = 0;
  unsigned int n_ranks    = 1;
  unsigned int n_owners   = 1;

  mutable std::vector<std::shared_ptr<SharedMemory const>> shared_memory;
};

/**
 * View on the CPU to fill a view on the device, see create_shared_view().
 */
template<typename View>
class SharedView
{
public:
  typedef Kokkos::View<typename View::non_const_data_type,
                       typename View::array_layout,
                       Kokkos::HostSpace,
                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>
    HostView;

  template<typename... Sizes>
  SharedView(RankGroup const & group, Sizes const... sizes)
    : group(group),
      memory(group.get_shared_memory(HostView::required_allocation_size(sizes...))),
      view(static_cast<typename View::non_const_value_type *>(memory->data()), sizes...)
  {
  }

  template<typename... Indices>
  typename View::non_const_value_type &
  operator()(Indices const... indices) const
  {
    return view(indices...);
  }

  /**
   * Has to be called by all ranks after they have written their entries.
   */
  void
  copy_to_device(View const & view_device) const
  {
    memory->synchronize();
    if(group.is_owner())
      Kokkos::deep_copy(view_device, view);
  }

  /**
   * Has to be called by all ranks before they read the entries.
   */
  void
  copy_to_host(View const & view_device) const
  {
    if(group.is_owner())
      Kokkos::deep_copy(view, view_device);
    memory->synchronize();
  }

private:
  RankGroup const & group;

  std::shared_ptr<RankGroup::SharedMemory const> memory;

  HostView view;
};

/**
 * Allocates `view` on the device if the size has changed, and returns a view on the CPU that is
 * filled by all ranks of the group. The sizes and the indices refer to the whole group.
 */
template<typename View, typename... Sizes>
SharedView<View>
create_shared_view(RankGroup const &   group,
                   View &              view,
                   std::string const & name,
                   Sizes const... sizes)
{
  if(group.is_owner())
  {
    unsigned int i         = 0;
    bool const   same_size = ((view.extent(i++) == std::size_t(sizes)) and ...);
    if(not(same_size) or view.data() == nullptr)
      view = View(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), sizes...);
  }
  return SharedView<View>(group, sizes...);
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_RANK_GROUP_H_ */
