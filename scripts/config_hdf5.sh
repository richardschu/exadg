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

# Downloads, builds and installs HDF5 with MPI (used by deal.II). Can be run
# from any folder.

set -e

# folder that contains dealii, exadg_for_exadg-bio, exadg-bio, and the libraries
WORKING_DIRECTORY="${WORKING_DIRECTORY:-$HOME/dealii-candi}"
JOBS="${JOBS:-$(nproc)}"

VERSION=1.12.2
INSTALL=$WORKING_DIRECTORY/hdf5-$VERSION

mkdir -p "$WORKING_DIRECTORY/src" && cd "$WORKING_DIRECTORY/src"
if [ ! -d "hdf5-$VERSION" ]; then
  curl -fL -o "hdf5-$VERSION.tar.gz" \
    "https://support.hdfgroup.org/ftp/HDF5/releases/hdf5-1.12/hdf5-$VERSION/src/hdf5-$VERSION.tar.gz"
  tar xzf "hdf5-$VERSION.tar.gz"
fi

mkdir -p "hdf5-$VERSION-build" && cd "hdf5-$VERSION-build"
"../hdf5-$VERSION/configure" --prefix="$INSTALL" --enable-shared --enable-parallel CC=mpicc
make -j"$JOBS"
make install
