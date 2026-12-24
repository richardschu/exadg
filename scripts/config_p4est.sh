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

# Downloads, builds and installs p4est (required by deal.II). Can be run from
# any folder. Uses the setup script of deal.II, i.e., deal.II has to be cloned
# first.

set -e

# folder that contains dealii, exadg_for_exadg-bio, exadg-bio, and the libraries
WORKING_DIRECTORY="${WORKING_DIRECTORY:-$HOME/dealii-candi}"
JOBS="${JOBS:-$(nproc)}"

VERSION=2.3.2
DEALII=$WORKING_DIRECTORY/dealii
INSTALL=$WORKING_DIRECTORY/p4est-$VERSION

mkdir -p "$WORKING_DIRECTORY/src" && cd "$WORKING_DIRECTORY/src"
if [ ! -f "p4est-$VERSION.tar.gz" ]; then
  curl -fL -o "p4est-$VERSION.tar.gz" "https://p4est.github.io/release/p4est-$VERSION.tar.gz"
fi

export CFLAGS="-march=native"
export P4EST_CFLAGS_FAST="-O2"
export P4EST_CFLAGS_DEBUG="-O0 -g"
export MAKEFLAGS="-j$JOBS"
bash "$DEALII/doc/external-libs/p4est-setup.sh" "p4est-$VERSION.tar.gz" "$INSTALL"
