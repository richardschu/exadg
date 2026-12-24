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

# Downloads, builds and installs PETSc with hypre (BoomerAMG) and MUMPS (direct
# solver for coarse problems). Can be run from any folder. Needs METIS/ParMETIS,
# see config_metis.sh.

set -e

# folder that contains dealii, exadg_for_exadg-bio, exadg-bio, and the libraries
WORKING_DIRECTORY="${WORKING_DIRECTORY:-$HOME/dealii-candi}"
JOBS="${JOBS:-$(nproc)}"

# PETSc < 3.22 cannot be configured with Python >= 3.13
VERSION=3.22.5
INSTALL=$WORKING_DIRECTORY/petsc-$VERSION
METIS=$WORKING_DIRECTORY/parmetis-4.0.3

mkdir -p "$WORKING_DIRECTORY/src" && cd "$WORKING_DIRECTORY/src"
if [ ! -d "petsc-$VERSION" ]; then
  curl -fL -o "petsc-$VERSION.tar.gz" \
    "https://web.cels.anl.gov/projects/petsc/download/release-snapshots/petsc-$VERSION.tar.gz"
  tar xzf "petsc-$VERSION.tar.gz"
fi

cd "petsc-$VERSION"
unset PETSC_DIR PETSC_ARCH
python3 ./configure \
  --prefix="$INSTALL" \
  --with-debugging=0 \
  --with-shared-libraries=1 \
  --with-mpi=1 \
  --with-x=0 \
  --with-64-bit-indices=0 \
  --with-parmetis-dir="$METIS" \
  --with-metis-dir="$METIS" \
  --download-hypre=1 \
  --download-scalapack=1 \
  --download-mumps=1 \
  --with-make-np="$JOBS" \
  CC=mpicc CXX=mpicxx FC=mpif90 \
  COPTFLAGS="-O3 -march=native" \
  CXXOPTFLAGS="-O3 -march=native" \
  FOPTFLAGS="-O3 -march=native"
make all
make install
