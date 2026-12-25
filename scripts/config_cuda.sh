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

# Only for the GPU version: downloads the CUDA libraries and Clang into libs/gpu, no
# root permissions are needed. Can be run from any folder. The driver of the GPU has to
# be installed (check with nvidia-smi).
#
# Clang is used instead of the compiler nvcc by NVIDIA, since deal.II switches off
# the vectorization on the CPU with nvcc, and since nvcc can not compile the
# headers of ExaDG.

set -e

SCRIPTS=$(cd "$(dirname "$0")" && pwd)
. "$SCRIPTS/settings.sh"

# CUDA tools and libraries
if ! is_installed "$CUDA_ROOT"; then
  URL=https://developer.download.nvidia.com/compute/cuda/redist
  mkdir -p "$CUDA_ROOT" "$SRC/cuda"
  cd "$SRC/cuda"
  curl -fsSL "$URL/redistrib_$CUDA_VERSION.json" -o redistrib.json
  python3 -I -c "
import json
packages = json.load(open('redistrib.json'))
for name in ('cuda_nvcc', 'cuda_cudart', 'cuda_cccl', 'cuda_nvml_dev', 'cuda_cuxxfilt', 'cuda_profiler_api', 'libcurand', 'libcublas', 'libcufft'):
    p = packages[name]['linux-x86_64']
    print(p['sha256'], p['relative_path'])" > list
  while read -r SUM FILE; do
    ARCHIVE=$(basename "$FILE")
    curl -fsSL "$URL/$FILE" -o "$ARCHIVE"
    echo "$SUM  $ARCHIVE" | sha256sum -c
    tar xf "$ARCHIVE" -C "$CUDA_ROOT" --strip-components=1
  done < list
  ln -sfn lib "$CUDA_ROOT/lib64"
  touch "$CUDA_ROOT/.installed"
fi

# Clang (packages of Ubuntu, extracted without installing them)
if ! is_installed "$CLANG"; then
  mkdir -p "$SRC/clang"
  cd "$SRC/clang"
  apt-get download clang-$CLANG_VERSION clang-tools-$CLANG_VERSION libclang-cpp$CLANG_VERSION \
    libclang1-$CLANG_VERSION libclang-common-$CLANG_VERSION-dev libllvm$CLANG_VERSION
  for PACKAGE in *.deb; do
    dpkg -x "$PACKAGE" "$CLANG"
  done
  touch "$CLANG/.installed"
fi

# Compiler wrapper that finds the CUDA tools
select_version gpu
CXX=$CXX_COMPILER
cat > "$CXX" <<EOF
#!/bin/sh
export LD_LIBRARY_PATH=$CLANG/usr/lib/x86_64-linux-gnu:$CLANG/usr/lib/llvm-$CLANG_VERSION/lib:\$LD_LIBRARY_PATH
export PATH=$CLANG/usr/lib/llvm-$CLANG_VERSION/bin:$CUDA_ROOT/bin:\$PATH
exec clang++ --cuda-path=$CUDA_ROOT -Wno-unknown-cuda-version -Wno-unused-command-line-argument "\$@"
EOF
chmod +x "$CXX"

# The same for MPI
MPICXX=$MPICXX_COMPILER
cat > "$MPICXX" <<EOF
#!/bin/sh
export OMPI_CXX=$CXX
exec mpicxx "\$@"
EOF
chmod +x "$MPICXX"
