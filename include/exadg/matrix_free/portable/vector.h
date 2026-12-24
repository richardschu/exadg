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

#ifndef EXADG_MATRIX_FREE_PORTABLE_VECTOR_H_
#define EXADG_MATRIX_FREE_PORTABLE_VECTOR_H_

// deal.II
#include <deal.II/lac/la_parallel_vector.h>

namespace ExaDG
{
namespace Portable
{
template<typename Number>
using VectorHost = dealii::LinearAlgebra::distributed::Vector<Number, dealii::MemorySpace::Host>;

template<typename Number>
using VectorDevice =
  dealii::LinearAlgebra::distributed::Vector<Number, dealii::MemorySpace::Default>;

/**
 * Copies the locally owned entries, which are numbered identically on the CPU and on the device.
 */
template<typename Number>
void
copy_to_device(VectorDevice<Number> & dst, VectorHost<Number> const & src)
{
  AssertDimension(dst.locally_owned_size(), src.locally_owned_size());

  using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
  Kokkos::deep_copy(Kokkos::View<Number *, dealii::MemorySpace::Default::kokkos_space, Unmanaged>(
                      dst.get_values(), dst.locally_owned_size()),
                    Kokkos::View<Number const *, Kokkos::HostSpace, Unmanaged>(
                      src.get_values(), src.locally_owned_size()));
}

template<typename Number>
void
copy_to_host(VectorHost<Number> & dst, VectorDevice<Number> const & src)
{
  AssertDimension(dst.locally_owned_size(), src.locally_owned_size());

  using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
  Kokkos::deep_copy(
    Kokkos::View<Number *, Kokkos::HostSpace, Unmanaged>(dst.get_values(),
                                                         dst.locally_owned_size()),
    Kokkos::View<Number const *, dealii::MemorySpace::Default::kokkos_space, Unmanaged>(
      src.get_values(), src.locally_owned_size()));
}

/**
 * Copies between vectors of different precision on the device.
 */
template<typename NumberDst, typename NumberSrc>
void
copy_on_device(VectorDevice<NumberDst> & dst, VectorDevice<NumberSrc> const & src)
{
  AssertDimension(dst.locally_owned_size(), src.locally_owned_size());

  NumberDst *       dst_ptr = dst.get_values();
  NumberSrc const * src_ptr = src.get_values();

  Kokkos::parallel_for(
    "ExaDG::Portable::copy_on_device",
    Kokkos::RangePolicy<dealii::MemorySpace::Default::kokkos_space::execution_space>(
      0, dst.locally_owned_size()),
    KOKKOS_LAMBDA(int const i) { dst_ptr[i] = static_cast<NumberDst>(src_ptr[i]); });
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_VECTOR_H_ */
