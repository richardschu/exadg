#########################################################################
#
#                 #######               ######  #######
#                 ##                    ##   ## ##
#                 #####   ##  ## #####  ##   ## ## ####
#                 ##       ####  ## ##  ##   ## ##   ##
#                 ####### ##  ## ###### ######  #######
#
#  ExaDG - High-Order Discontinuous Galerkin for the Exa-Scale
#
#  Copyright (C) 2025 by the ExaDG authors
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program. If not, see <https://www.gnu.org/licenses/>.
#
#########################################################################

# Sets RESULT to ON if Kokkos used by deal.II is compiled for a GPU, and to OFF otherwise. deal.II
# does not provide this information, i.e. we have to read the configuration of Kokkos.
# To be called after DEAL_II_SETUP_TARGET(), which imports the targets of deal.II.
FUNCTION(EXADG_CHECK_DEAL_II_GPU_SUPPORT RESULT)

  SET(_include_dirs)
  FOREACH(_target dealii::interface_kokkos dealii::interface_bundled_kokkos ${DEAL_II_TARGET})
    IF(TARGET ${_target})
      GET_TARGET_PROPERTY(_dirs ${_target} INTERFACE_INCLUDE_DIRECTORIES)
      IF(_dirs)
        LIST(APPEND _include_dirs ${_dirs})
      ENDIF()
    ENDIF()
  ENDFOREACH()

  SET(_result OFF)
  FOREACH(_dir ${_include_dirs})
    IF(EXISTS ${_dir}/KokkosCore_config.h)
      FILE(STRINGS ${_dir}/KokkosCore_config.h _gpu_backend
        REGEX "^#define KOKKOS_ENABLE_(CUDA|HIP|SYCL|OPENACC|OPENMPTARGET)[ \t]*$")
      IF(_gpu_backend)
        SET(_result ON)
      ENDIF()
      # the compiler uses the first one as well
      BREAK()
    ENDIF()
  ENDFOREACH()

  SET(${RESULT} ${_result} PARENT_SCOPE)

ENDFUNCTION(EXADG_CHECK_DEAL_II_GPU_SUPPORT)
