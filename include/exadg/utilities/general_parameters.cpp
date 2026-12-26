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
#include <deal.II/base/vectorization.h>

// Kokkos
#include <Kokkos_Core.hpp>

// C/C++
#include <type_traits>

// ExaDG
#include <exadg/matrix_free/portable/rank_group.h>
#include <exadg/utilities/general_parameters.h>

namespace ExaDG
{
void
GeneralParameters::check_device(bool const gpu_is_implemented) const
{
  // Is Kokkos (and hence deal.II) compiled for a GPU?
  bool constexpr deal_ii_supports_gpu =
    not(std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>);

#ifdef EXADG_WITH_GPU
  bool constexpr gpu_is_available = true;
  static_assert(deal_ii_supports_gpu, "EXADG_WITH_GPU requires a deal.II build for the GPU.");
#else
  bool constexpr gpu_is_available = false;
#endif

  if(uses_gpu())
  {
    AssertThrow(gpu_is_implemented,
                dealii::ExcMessage("The input file selects Device = GPU, but this solver is only "
                                   "implemented for the CPU. Use Device = CPU."));

    AssertThrow(gpu_is_available,
                dealii::ExcMessage("The input file selects Device = GPU, but ExaDG is not "
                                   "compiled with GPU support (EXADG_WITH_GPU), which requires a "
                                   "deal.II build for the GPU."));

    Portable::RankGroup::set_max_size(n_ranks_per_device_max);
  }
  else
  {
    // deal.II disables the vectorization on the CPU if it is compiled with nvcc.
    AssertThrow(not(deal_ii_supports_gpu) or dealii::VectorizedArray<double>::size() > 1,
                dealii::ExcMessage("The input file selects Device = CPU, but deal.II is compiled "
                                   "for the GPU without vectorization on the CPU. Use a deal.II "
                                   "build for the CPU."));
  }
}
} // namespace ExaDG
