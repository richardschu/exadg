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

# Downloads, builds and installs METIS and ParMETIS (used by PETSc/MUMPS and
# deal.II). Can be run from any folder.

set -e

SCRIPTS=$(cd "$(dirname "$0")" && pwd)
. "$SCRIPTS/settings.sh"

INSTALL=$PARMETIS

download "https://karypis.github.io/glaros/files/sw/parmetis/parmetis-$PARMETIS_VERSION.tar.gz" \
  "parmetis-$PARMETIS_VERSION"
cd "$SRC"

# build METIS as shared library as well
if ! grep -q "set(METIS_LIBRARY_TYPE SHARED)" "parmetis-$PARMETIS_VERSION/CMakeLists.txt"; then
  sed -i -e 's/set(ParMETIS_LIBRARY_TYPE SHARED)/&\n  set(METIS_LIBRARY_TYPE SHARED)/' \
         -e 's/set(ParMETIS_LIBRARY_TYPE STATIC)/&\n  set(METIS_LIBRARY_TYPE STATIC)/' \
         "parmetis-$PARMETIS_VERSION/CMakeLists.txt"
fi

# The old CMake files need CMAKE_POLICY_VERSION_MINIMUM with CMake 4.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

cd "parmetis-$PARMETIS_VERSION/metis"
make config prefix="$INSTALL" shared=1
make -j"$(jobs 1)"
make install

cd ..
make config prefix="$INSTALL" shared=1 cc=mpicc cxx=mpicxx
make -j"$(jobs 1)"
make install

touch "$INSTALL/.installed"
