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

# Paths and versions for all scripts in this folder and for config_exadg-bio.sh. This
# is the only file to change them. It is included by the scripts, do not run it.
#
# Nothing depends on environment variables or on the folder from which a script is
# started: all paths follow from the location of this folder, SCRIPTS:
#
#   <working directory>/dealii                      source code of deal.II
#   <working directory>/exadg_for_exadg-bio/exadg   ExaDG,     builds: build, build_gpu
#   <working directory>/exadg-bio                   ExaDG-Bio, builds: build, build_gpu
#   <working directory>/libs                        everything that is installed by the
#                                                   scripts, including deal.II

WORKING_DIRECTORY=$(cd "$SCRIPTS/../../.." && pwd)
LIBS=$WORKING_DIRECTORY/libs
SRC=$LIBS/src

# source code of deal.II
DEALII=$WORKING_DIRECTORY/dealii

# libraries, used by the CPU version and the GPU version
PARMETIS_VERSION=4.0.3
HDF5_VERSION=1.12.2
P4EST_VERSION=2.3.2
PETSC_VERSION=3.22.5 # PETSc < 3.22 cannot be configured with Python >= 3.13
PARMETIS=$LIBS/parmetis-$PARMETIS_VERSION
HDF5=$LIBS/hdf5-$HDF5_VERSION
P4EST=$LIBS/p4est-$P4EST_VERSION
PETSC=$LIBS/petsc-$PETSC_VERSION

# optional libraries, switched off in config_exadg.sh and config_exadg-bio.sh
FFTW=$LIBS/fftw
LIKWID=$LIBS/likwid

# Trilinos contains Kokkos (17.3.0: Kokkos 5.2.2), which fixes the supported devices
# when it is compiled: there is one Trilinos and one deal.II for each version.
TRILINOS_VERSION=17.3.0

# only for the GPU version
CUDA_VERSION=12.9.1
CLANG_VERSION=20
# architecture of the GPU as named by Kokkos, e.g. AMPERE86 (RTX 30xx), ADA89
# (RTX 40xx), BLACKWELL120 (RTX 50xx)
GPU_ARCH=BLACKWELL120
CUDA_ROOT=$LIBS/gpu/cuda-$CUDA_VERSION
CLANG=$LIBS/gpu/clang-$CLANG_VERSION

# select_version cpu|gpu
select_version()
{
  VERSION=$1
  case "$VERSION" in
    cpu)
      TRILINOS=$LIBS/trilinos-$TRILINOS_VERSION
      DEAL=$LIBS/dealii
      CXX_COMPILER=g++
      MPICXX_COMPILER=mpicxx
      # g++ hardly inlines functions with -Og, the tests take a multiple of the time
      CXX_FLAGS_DEBUG=-O1
      ;;
    gpu)
      TRILINOS=$LIBS/trilinos-$TRILINOS_VERSION-gpu
      DEAL=$LIBS/dealii-gpu
      CXX_COMPILER=$LIBS/gpu/clang++-cuda
      MPICXX_COMPILER=$LIBS/gpu/mpicxx-cuda
      CXX_FLAGS_DEBUG=-Og # the same as -O1 for Clang
      export CUDA_ROOT
      export PATH="$CUDA_ROOT/bin:$PATH"
      ;;
    *)
      stop "Unknown version '$VERSION', use cpu or gpu."
      ;;
  esac
}

# The name of the build folder selects the version: *gpu* is the GPU version, all
# other names are the CPU version.
select_version_by_folder()
{
  case "$(basename "$PWD")" in
    *gpu*) select_version gpu ;;
    *) select_version cpu ;;
  esac
}

stop()
{
  echo "ERROR: $*" >&2
  exit 1
}

# Libraries are complete if the file .installed exists, it is written at the end of
# the installation.
is_installed()
{
  [ -e "$1/.installed" ]
}

need()
{
  for DIRECTORY in "$@"; do
    is_installed "$DIRECTORY" || stop "$DIRECTORY is not installed. Run $SCRIPTS/setup.sh ${VERSION:-cpu}"
  done
}

# Stops if deal.II is missing, incomplete, or belongs to another source code
check_dealii()
{
  need "$DEAL"
  BRANCH_BUILD=$(sed -n 's/.*DEAL_II_GIT_BRANCH "\(.*\)".*/\1/p' "$DEAL/lib/cmake/deal.II/deal.IIConfigGit.cmake")
  BRANCH_SOURCE=$(git -C "$DEALII" branch --show-current)
  [ "$BRANCH_BUILD" = "$BRANCH_SOURCE" ] || stop "$DEAL was compiled from the branch \
'$BRANCH_BUILD', but $DEALII is on the branch '$BRANCH_SOURCE'. Switch back to \
'$BRANCH_BUILD', or compile deal.II again with $SCRIPTS/config_dealii.sh $VERSION"
}

# download <url> <folder>: extracts an archive that contains <folder> into $SRC. The
# folder only exists if the download is complete.
download()
{
  [ -d "$SRC/$2" ] && return 0
  rm -rf "$SRC/tmp-$2" && mkdir -p "$SRC/tmp-$2"
  curl -fL -o "$SRC/tmp-$2/archive" "$1"
  tar xf "$SRC/tmp-$2/archive" -C "$SRC/tmp-$2"
  mv "$SRC/tmp-$2/$2" "$SRC/$2"
  rm -rf "$SRC/tmp-$2"
}

# Number of parallel jobs for a given memory per job in GB. Uses the free memory, or the
# memory limit of the shell (cgroup, e.g. from systemd-run or SLURM). JOBS overrides it.
jobs()
{
  if [ -n "$JOBS" ]; then
    echo "$JOBS"
    return
  fi
  LIMIT=$(cat "/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)/memory.max" 2> /dev/null || true)
  awk -v gb="$1" -v cores="$(nproc)" -v limit="$LIMIT" '/MemAvailable/ {
    memory = $2 / 1048576
    if(limit + 0 > 0 && limit / 1073741824 < memory) memory = limit / 1073741824
    n = int(memory / gb); if(n > cores) n = cores; if(n < 1) n = 1; print n }' /proc/meminfo
}
