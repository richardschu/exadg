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

#ifndef EXADG_MATRIX_FREE_PORTABLE_VIEW_H_
#define EXADG_MATRIX_FREE_PORTABLE_VIEW_H_

// Kokkos
#include <Kokkos_Core.hpp>

// C/C++
#include <string>

namespace ExaDG
{
namespace Portable
{
/**
 * Allocates `view` on the device if the size has changed and returns a view on the CPU to fill it,
 * which has to be copied by Kokkos::deep_copy() afterwards.
 */
template<typename View, typename... Sizes>
typename View::host_mirror_type
create_view_host(View & view, std::string const & name, Sizes const... sizes)
{
  unsigned int i         = 0;
  bool const   same_size = ((view.extent(i++) == std::size_t(sizes)) and ...);
  if(not(same_size) or view.data() == nullptr)
    view = View(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), sizes...);
  return Kokkos::create_mirror_view(Kokkos::WithoutInitializing, view);
}

} // namespace Portable
} // namespace ExaDG

#endif /* EXADG_MATRIX_FREE_PORTABLE_VIEW_H_ */
