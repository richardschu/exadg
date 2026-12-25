#!/bin/sh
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
#  Copyright (C) 2021 by the ExaDG authors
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

# Downloads, builds and installs Trilinos (with Kokkos) for the CPU version or the GPU
# version. Can be run from any folder:
#   config_trilinos.sh       CPU version
#   config_trilinos.sh gpu   GPU version, needs config_cuda.sh
#
# Trilinos 17 needs C++20 and does not contain Epetra, ML, Amesos, Ifpack and
# AztecOO anymore. ExaDG uses Tpetra, MueLu, Amesos2 (KLU2) and Ifpack2 instead.

set -e

SCRIPTS=$(cd "$(dirname "$0")" && pwd)
. "$SCRIPTS/settings.sh"

select_version "${1:-cpu}"

TAG=trilinos-release-$(echo $TRILINOS_VERSION | tr . -)
SOURCE=$SRC/Trilinos-$TAG

if [ "$VERSION" = "gpu" ]; then
  need "$CUDA_ROOT"
  # Kokkos and Tpetra for the CPU and the GPU. CUBLAS, CUSPARSE and CUSOLVER are not
  # needed: ExaDG uses the solvers of Trilinos on the CPU.
  set -- \
    -D TPL_ENABLE_CUDA:BOOL=ON \
    -D CUDAToolkit_ROOT="$CUDA_ROOT" \
    -D TPL_ENABLE_CUBLAS:BOOL=OFF \
    -D TPL_ENABLE_CUSPARSE:BOOL=OFF \
    -D TPL_ENABLE_CUSOLVER:BOOL=OFF \
    -D Kokkos_ENABLE_SERIAL:BOOL=ON \
    -D Kokkos_ENABLE_CUDA:BOOL=ON \
    -D Kokkos_ENABLE_CUDA_CONSTEXPR:BOOL=ON \
    -D Kokkos_CUDA_DIR="$CUDA_ROOT" \
    -D Kokkos_ARCH_"$GPU_ARCH":BOOL=ON \
    -D Tpetra_INST_SERIAL:BOOL=ON \
    -D Tpetra_INST_CUDA:BOOL=ON \
    -D Tpetra_ASSUME_GPU_AWARE_MPI:BOOL=OFF
else
  set --
fi

download "https://github.com/trilinos/Trilinos/archive/refs/tags/$TAG.tar.gz" "Trilinos-$TAG"

mkdir -p "$SRC/trilinos-build-$VERSION" && cd "$SRC/trilinos-build-$VERSION"
rm -rf CMakeFiles/ CMakeCache.txt

# SEACASExodus (needs NetCDF) is only required to read ExodusII grids. Tpetra is
# instantiated for the 64 bit indices of deal.II (DEAL_II_WITH_64BIT_INDICES).
cmake \
    -D CMAKE_BUILD_TYPE:STRING="RELEASE" \
    -D CMAKE_CXX_COMPILER:FILEPATH="$(command -v "$MPICXX_COMPILER")" \
    -D CMAKE_C_COMPILER:FILEPATH="$(command -v mpicc)" \
    -D CMAKE_Fortran_COMPILER:FILEPATH="$(command -v mpif90)" \
    -D CMAKE_CXX_STANDARD:STRING=20 \
    -D CMAKE_CXX_FLAGS="-march=native -O3" \
    -D CMAKE_C_FLAGS="-march=native -O3" \
    -D CMAKE_Fortran_FLAGS="-march=native" \
    -D CMAKE_INSTALL_PREFIX:STRING="$TRILINOS" \
    -D BUILD_SHARED_LIBS:BOOL=ON \
    -D Trilinos_ASSERT_MISSING_PACKAGES=OFF \
    -D Trilinos_ENABLE_ALL_PACKAGES:BOOL=OFF \
    -D Trilinos_ENABLE_ALL_OPTIONAL_PACKAGES:BOOL=OFF \
    -D Trilinos_ENABLE_EXPLICIT_INSTANTIATION:BOOL=ON \
    -D Trilinos_ENABLE_TESTS:BOOL=OFF \
    -D Trilinos_ENABLE_EXAMPLES:BOOL=OFF \
    -D Trilinos_ENABLE_Teuchos:BOOL=ON \
    -D Trilinos_ENABLE_Kokkos:BOOL=ON \
    -D Trilinos_ENABLE_Tpetra:BOOL=ON \
    -D Tpetra_INST_INT_LONG_LONG:BOOL=ON \
    -D Tpetra_INST_INT_INT:BOOL=OFF \
    -D Trilinos_ENABLE_Xpetra:BOOL=ON \
    -D Trilinos_ENABLE_MueLu:BOOL=ON \
    -D Trilinos_ENABLE_Amesos2:BOOL=ON \
    -D Amesos2_ENABLE_KLU2:BOOL=ON \
    -D Trilinos_ENABLE_Ifpack2:BOOL=ON \
    -D Trilinos_ENABLE_Belos:BOOL=ON \
    -D Trilinos_ENABLE_Zoltan:BOOL=ON \
    -D Trilinos_ENABLE_Zoltan2:BOOL=ON \
    -D Trilinos_ENABLE_Sacado:BOOL=ON \
    -D Trilinos_ENABLE_SEACASExodus:BOOL=ON \
    -D TPL_ENABLE_MPI:BOOL=ON \
    -D TPL_ENABLE_Netcdf:BOOL=ON \
    -D TPL_Netcdf_PARALLEL:BOOL=OFF \
    -D TPL_ENABLE_X11:BOOL=OFF \
    -D TPL_ENABLE_Matio:BOOL=OFF \
    "$@" \
    "$SOURCE"

# about 2 GB of memory per job
make -j"$(jobs 2)" install

touch "$TRILINOS/.installed"
