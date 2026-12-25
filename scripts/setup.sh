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

# Installs everything. Can be run from any folder, and again after an error or an
# update: complete libraries are skipped.
#   setup.sh             CPU version (default)
#   setup.sh gpu         GPU version, only for computers with an NVIDIA GPU
# The second argument is the build type of ExaDG and ExaDG-Bio, release (default) or
# debug, e.g. setup.sh cpu debug.
#
# The number of parallel jobs depends on the free memory, JOBS=<N> overrides it.

set -e

SCRIPTS=$(cd "$(dirname "$0")" && pwd)
. "$SCRIPTS/settings.sh"

select_version "${1:-cpu}"
BUILD_TYPE="${2:-release}"
case "$BUILD_TYPE" in
  release | debug) ;;
  *) stop "Unknown build type '$BUILD_TYPE', use release or debug." ;;
esac

step()
{
  echo
  echo "=== $(date +%H:%M:%S) $*"
}

[ -d "$DEALII" ] || stop "$DEALII is missing, see README.md in $SCRIPTS"

is_installed "$PARMETIS" || { step "METIS and ParMETIS" && "$SCRIPTS/config_metis.sh"; }
is_installed "$HDF5" || { step "HDF5" && "$SCRIPTS/config_hdf5.sh"; }
is_installed "$P4EST" || { step "p4est" && "$SCRIPTS/config_p4est.sh"; }
is_installed "$PETSC" || { step "PETSc" && "$SCRIPTS/config_petsc.sh"; }

if [ "$VERSION" = "gpu" ]; then
  nvidia-smi > /dev/null || stop "No NVIDIA GPU found. Use the CPU version: setup.sh cpu"
  step "CUDA and Clang"
  "$SCRIPTS/config_cuda.sh"
fi

is_installed "$TRILINOS" || { step "Trilinos ($VERSION)" && "$SCRIPTS/config_trilinos.sh" "$VERSION"; }

if is_installed "$DEAL"; then
  check_dealii
  step "deal.II ($VERSION): compile changes"
  make -C "$DEAL" -j"$(jobs 6)"
else
  step "deal.II ($VERSION)"
  "$SCRIPTS/config_dealii.sh" "$VERSION"
fi

if [ "$VERSION" = "gpu" ]; then
  step "Test: does step-64 of deal.II use the GPU?"
  mkdir -p "$SRC/step-64" && cd "$SRC/step-64"
  cp "$DEALII/examples/step-64/step-64.cc" "$DEALII/examples/step-64/CMakeLists.txt" .
  cmake -D DEAL_II_DIR="$DEAL" -D CMAKE_BUILD_TYPE=Release . > /dev/null
  make > /dev/null
  KOKKOS_PRINT_CONFIGURATION=1 ./step-64 > output.log 2>&1 || true
  grep -q "Default Device.*Cuda" output.log && grep -q "Solved in" output.log \
    || stop "step-64 did not use the GPU, see $PWD/output.log"
  echo "yes"
fi

[ "$VERSION" = "gpu" ] && BUILD=build_gpu || BUILD=build

# compile <folder> <config script>
compile()
{
  [ -d "$1" ] || { echo "$1 does not exist, skipped."; return 0; }
  mkdir -p "$1/$BUILD" && cd "$1/$BUILD"
  "$2"
  make "$BUILD_TYPE"
  make -j"$(jobs 5)"
}

step "ExaDG ($VERSION, $BUILD_TYPE)"
compile "$WORKING_DIRECTORY/exadg_for_exadg-bio/exadg" "$SCRIPTS/config_exadg.sh"
step "ExaDG-Bio ($VERSION, $BUILD_TYPE)"
compile "$WORKING_DIRECTORY/exadg-bio" "$WORKING_DIRECTORY/exadg-bio/scripts/config_exadg-bio.sh"

step "Done. Run the tests with ctest -j4 in the folders $BUILD of ExaDG and ExaDG-Bio."
