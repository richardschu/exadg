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
#include <exadg/matrix_free/portable/rank_group.h>

// CUDA
#ifdef KOKKOS_ENABLE_CUDA
#  include <cuda_runtime.h>
#endif

// C/C++
#include <algorithm>
#include <exception>
#include <set>

namespace ExaDG
{
namespace Portable
{
namespace
{
/**
 * Identifies the device used by this rank among all devices of the compute node.
 */
std::string
get_device_id()
{
#ifdef KOKKOS_ENABLE_CUDA
  // The number of a device may differ between ranks, e.g. if every rank sees only one device.
  char bus_id[32] = "";
  cudaDeviceGetPCIBusId(bus_id, 32, Kokkos::Cuda().cuda_device());
  return bus_id;
#else
  return std::to_string(Kokkos::device_id());
#endif
}
} // namespace

namespace
{
unsigned int max_size = 0;

// The groups are not kept alive, since MPI has to be active when they are destroyed.
std::vector<std::weak_ptr<RankGroup const>> existing_groups;
} // namespace

void
RankGroup::set_max_size(unsigned int const n_ranks_max)
{
  if(n_ranks_max != max_size)
    existing_groups.clear();
  max_size = n_ranks_max;
}

std::shared_ptr<RankGroup const>
RankGroup::get(MPI_Comm const & mpi_comm)
{
  std::erase_if(existing_groups, [](auto const & group) { return group.expired(); });

  for(auto const & existing_group : existing_groups)
  {
    auto const group = existing_group.lock();

    int       result = MPI_UNEQUAL;
    int const ierr   = MPI_Comm_compare(mpi_comm, group->parent_communicator, &result);
    AssertThrowMPI(ierr);
    if(result == MPI_IDENT or result == MPI_CONGRUENT)
      return group;
  }

  auto const group = std::make_shared<RankGroup const>(mpi_comm, max_size);
  existing_groups.push_back(group);
  return group;
}

RankGroup::RankGroup(MPI_Comm const & mpi_comm, unsigned int const n_ranks_max)
{
  {
    int const ierr = MPI_Comm_dup(mpi_comm, &parent_communicator);
    AssertThrowMPI(ierr);
  }

  bool constexpr has_device =
    not(std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>);

  if(n_ranks_max == 1 or not(has_device))
  {
    owner_communicator = parent_communicator;
    n_owners           = dealii::Utilities::MPI::n_mpi_processes(mpi_comm);
    return;
  }

  int const rank_global = dealii::Utilities::MPI::this_mpi_process(mpi_comm);

  // ranks on the same compute node
  MPI_Comm node_communicator;
  int      ierr = MPI_Comm_split_type(
    mpi_comm, MPI_COMM_TYPE_SHARED, rank_global, MPI_INFO_NULL, &node_communicator);
  AssertThrowMPI(ierr);
  unsigned int const n_ranks_node = dealii::Utilities::MPI::n_mpi_processes(node_communicator);
  unsigned int const rank_node    = dealii::Utilities::MPI::this_mpi_process(node_communicator);

  std::vector<std::string> const devices =
    dealii::Utilities::MPI::all_gather(node_communicator, get_device_id());

  // Neighboring ranks form a group, since their degrees of freedom are numbered consecutively.
  unsigned int const n_devices = std::set<std::string>(devices.begin(), devices.end()).size();
  unsigned int       n_ranks_per_group = (n_ranks_node + n_devices - 1) / n_devices;
  if(n_ranks_max > 0)
    n_ranks_per_group = std::min(n_ranks_per_group, n_ranks_max);

  unsigned int const group = rank_node / n_ranks_per_group;
  ierr                     = MPI_Comm_split(node_communicator, group, rank_node, &communicator);
  AssertThrowMPI(ierr);
  ierr = MPI_Comm_free(&node_communicator);
  AssertThrowMPI(ierr);

  rank    = dealii::Utilities::MPI::this_mpi_process(communicator);
  n_ranks = dealii::Utilities::MPI::n_mpi_processes(communicator);

  // Every group uses another device as long as there are unused ones.
  std::set<std::string> used_devices;
  for(unsigned int g = 0; g <= group; ++g)
  {
    unsigned int const begin = g * n_ranks_per_group;
    unsigned int const end   = std::min(begin + n_ranks_per_group, n_ranks_node);

    rank_owner = 0;
    for(unsigned int r = begin; r < end; ++r)
      if(used_devices.count(devices[r]) == 0)
      {
        rank_owner = r - begin;
        break;
      }
    used_devices.insert(devices[begin + rank_owner]);
  }

  ierr = MPI_Comm_split(mpi_comm, is_owner() ? 0 : MPI_UNDEFINED, rank_global, &owner_communicator);
  AssertThrowMPI(ierr);
  n_owners = dealii::Utilities::MPI::sum(is_owner() ? 1u : 0u, mpi_comm);
}

RankGroup::~RankGroup()
{
  // If only one rank throws, e.g. since the memory of the device is exhausted, collective functions
  // would wait for the other ranks forever.
  if(std::uncaught_exceptions() > 0)
    return;

  shared_memory.clear();

  if(communicator != MPI_COMM_SELF)
  {
    MPI_Comm_free(&communicator);
    if(owner_communicator != MPI_COMM_NULL)
      MPI_Comm_free(&owner_communicator);
  }
  MPI_Comm_free(&parent_communicator);
}

std::pair<std::size_t, std::size_t>
RankGroup::get_offset_and_sum(std::size_t const value) const
{
  return dealii::Utilities::MPI::partial_and_total_sum(value, communicator);
}

std::shared_ptr<RankGroup::SharedMemory const>
RankGroup::get_shared_memory(std::size_t const n_bytes, bool const pinned) const
{
  if(n_ranks == 1 and not(pinned))
    return std::make_shared<SharedMemory const>(*this, n_bytes, pinned);

  // All ranks have to be done with the previous use of the memory.
  if(n_ranks > 1)
  {
    int const ierr = MPI_Barrier(communicator);
    AssertThrowMPI(ierr);
  }

  // smallest unused memory that is large enough
  std::shared_ptr<SharedMemory const> result;
  for(auto const & memory : shared_memory)
    if(memory.use_count() == 1 and memory->size() >= n_bytes and memory->is_pinned() == pinned and
       (result == nullptr or memory->size() < result->size()))
      result = memory;

  if(result == nullptr)
  {
    result = std::make_shared<SharedMemory const>(*this, n_bytes, pinned);
    shared_memory.push_back(result);
  }

  return result;
}

void
RankGroup::release_unused_memory() const
{
  std::erase_if(shared_memory, [](auto const & memory) {
    return memory.use_count() == 1 and not(memory->is_pinned());
  });
}

RankGroup::SharedMemory::SharedMemory(RankGroup const & group,
                                      std::size_t const n_bytes,
                                      bool const        pinned)
  : communicator(group.get_communicator()), n_bytes(n_bytes), pinned(pinned)
{
  if(group.size() == 1)
  {
    memory = pinned ? Kokkos::kokkos_malloc<Kokkos::SharedHostPinnedSpace>(n_bytes) :
                      Kokkos::kokkos_malloc<Kokkos::HostSpace>(n_bytes);
    return;
  }

  // the first rank allocates the memory
  int ierr =
    MPI_Win_allocate_shared(dealii::Utilities::MPI::this_mpi_process(communicator) == 0 ? n_bytes :
                                                                                          0,
                            1,
                            MPI_INFO_NULL,
                            communicator,
                            &memory,
                            &window);
  AssertThrowMPI(ierr);
  MPI_Aint size;
  int      displacement_unit;
  ierr = MPI_Win_shared_query(window, 0, &size, &displacement_unit, &memory);
  AssertThrowMPI(ierr);
  ierr = MPI_Win_lock_all(MPI_MODE_NOCHECK, window);
  AssertThrowMPI(ierr);

#ifdef KOKKOS_ENABLE_CUDA
  // This only improves the speed, i.e. it is not a problem if it fails.
  if(pinned and group.is_owner() and n_bytes > 0)
    is_registered = cudaHostRegister(memory, n_bytes, cudaHostRegisterDefault) == cudaSuccess;
#endif
}

RankGroup::SharedMemory::~SharedMemory()
{
  // see ~RankGroup()
  if(window != MPI_WIN_NULL and std::uncaught_exceptions() > 0)
    return;

  if(window == MPI_WIN_NULL)
  {
    if(pinned)
      Kokkos::kokkos_free<Kokkos::SharedHostPinnedSpace>(memory);
    else
      Kokkos::kokkos_free<Kokkos::HostSpace>(memory);
    return;
  }

#ifdef KOKKOS_ENABLE_CUDA
  if(is_registered)
    cudaHostUnregister(memory);
#endif

  MPI_Win_unlock_all(window);
  MPI_Win_free(&window);
}

void
RankGroup::SharedMemory::synchronize() const
{
  if(window != MPI_WIN_NULL)
  {
    int ierr = MPI_Win_sync(window);
    AssertThrowMPI(ierr);
    ierr = MPI_Barrier(communicator);
    AssertThrowMPI(ierr);
    ierr = MPI_Win_sync(window);
    AssertThrowMPI(ierr);
  }
}

} // namespace Portable
} // namespace ExaDG
