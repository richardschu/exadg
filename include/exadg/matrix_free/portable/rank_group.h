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
 * to the device. The vectors and all other data of the owner on the device contain the entries of
 * all ranks of the group, those of the other ranks are empty.
 *
 * Nevertheless, all ranks run the same code, e.g. the same Krylov solver. The kernels do nothing on
 * empty data, and the scalar products are computed by all ranks. Hence, solvers on the device do
 * not need to know about the groups and may be combined with functions that run on the CPU.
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
    /**
     * Copies from and to the device are faster if the memory is `pinned`, but the allocation is
     * slower.
     */
    SharedMemory(RankGroup const & group, std::size_t const n_bytes, bool const pinned);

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

    bool
    is_pinned() const
    {
      return pinned;
    }

    /**
     * Makes the values written by one rank visible to the others.
     */
    void
    synchronize() const;

  private:
    MPI_Comm const    communicator;
    std::size_t const n_bytes;
    bool const        pinned;

    void *  memory        = nullptr;
    MPI_Win window        = MPI_WIN_NULL;
    bool    is_registered = false;
  };

  /**
   * Returns the groups of the ranks of `mpi_comm`, has to be called by all of them. The same object
   * is returned as long as it is used.
   */
  static std::shared_ptr<RankGroup const>
  get(MPI_Comm const & mpi_comm);

  /**
   * Limits the number of ranks per group of the objects created afterwards. With `0` (default), all
   * ranks that use the same device form a group.
   */
  static void
  set_max_size(unsigned int const n_ranks_max);

  RankGroup(MPI_Comm const & mpi_comm, unsigned int const n_ranks_max);

  ~RankGroup();

  RankGroup(RankGroup const &) = delete;

  RankGroup &
  operator=(RankGroup const &) = delete;

  /**
   * Returns whether this rank has data on the device.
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
   * Number of this rank in the group.
   */
  unsigned int
  get_rank() const
  {
    return rank;
  }

  bool
  is_last_rank() const
  {
    return rank + 1 == n_ranks;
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
   * Communicator of the owners of all groups, which must only be used by owners.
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
  get_shared_memory(std::size_t const n_bytes, bool const pinned = false) const;

  /**
   * Frees the shared memory that is not used at the moment, except for the pinned memory used to
   * copy vectors.
   */
  void
  release_unused_memory() const;

private:
  // duplicate of the communicator of all groups, used to find existing objects
  MPI_Comm parent_communicator = MPI_COMM_NULL;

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
  SharedView(RankGroup const & group, bool const pinned, Sizes const... sizes)
    : group(group),
      memory(group.get_shared_memory(HostView::required_allocation_size(sizes...), pinned)),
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
   * View on the CPU with the entries of all ranks.
   */
  HostView const &
  get_view() const
  {
    return view;
  }

  /**
   * Makes the entries written by one rank visible to the others.
   */
  void
  synchronize() const
  {
    memory->synchronize();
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
 * Allocates `view` on the owner of the device if the size has changed, and returns a view on the
 * CPU that is filled by all ranks of the group and has to be copied by SharedView::copy_to_device()
 * afterwards. The sizes and the indices refer to the whole group.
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
  return SharedView<View>(group, false /* pinned */, sizes...);
}

/**
 * Copies values that are the same on all ranks of the group.
 */
template<typename View, typename Values>
void
copy_values_to_device(RankGroup const &   group,
                      View &              view,
                      std::string const & name,
                      Values const &      values,
                      std::size_t const   n)
{
  AssertThrow(values.size() >= n, dealii::ExcInternalError());

  if(group.is_owner())
  {
    view                 = View(name, n);
    auto const view_host = Kokkos::create_mirror_view(view);
    for(std::size_t i = 0; i < n; ++i)
      view_host(i) = values[i];
    Kokkos::deep_copy(view, view_host);
  }
}

/**
 * Copies the values of all ranks of the group one after another.
 */
template<typename View, typename Values>
void
gather_values_on_device(RankGroup const &   group,
                        View &              view,
                        std::string const & name,
                        Values const &      values)
{
  auto const [offset, n] = group.get_offset_and_sum(values.size());
  auto const  view_host  = create_shared_view(group, view, name, n);
  std::size_t i          = offset;
  for(auto const & value : values)
    view_host(i++) = value;
  view_host.copy_to_device(view);
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_RANK_GROUP_H_ */
