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

# OPTIONAL: installs everything for the GPU version in $WORKING_DIRECTORY/gpu, and
# runs step-64 of deal.II as a test:
#   sh <path to this script>
# Afterwards, configure ExaDG with `GPU=ON <config_exadg.sh>`.
#
# The normal CPU version does not need this script and is not changed by it. See "CPU
# and GPU version" in README.md in this folder. Install the libraries of the CPU version
# first, they are reused. Only Trilinos is compiled a second time, since its library
# Kokkos needs GPU support. This takes less than an hour with 16 cores.
#
# The driver has to be installed (check with nvidia-smi). The CUDA libraries and Clang
# are downloaded without root permissions.
#
# Clang is used instead of the compiler nvcc by NVIDIA, since deal.II switches off
# the vectorization on the CPU with nvcc, and since nvcc can not compile the
# headers of ExaDG.

set -e

# folder that contains dealii and the libraries
WORKING_DIRECTORY="${WORKING_DIRECTORY:-$HOME/dealii-candi}"
JOBS="${JOBS:-$(nproc)}"
SCRIPTS=$(cd "$(dirname "$0")" && pwd)

# architecture of the GPU as named by Kokkos, e.g. AMPERE86 (RTX 30xx), ADA89
# (RTX 40xx), BLACKWELL120 (RTX 50xx)
export GPU_ARCH="${GPU_ARCH:-BLACKWELL120}"

# versions, tested with Trilinos 17.3.0 (contains Kokkos 5.2.2)
CUDA_VERSION=12.9.1
CLANG_VERSION=20

DEAL=$WORKING_DIRECTORY/dealii
GPU_DIRECTORY=$WORKING_DIRECTORY/gpu

mkdir -p "$GPU_DIRECTORY/src"

# CUDA tools and libraries
CUDA_ROOT=$GPU_DIRECTORY/cuda-$CUDA_VERSION
if [ ! -e "$CUDA_ROOT/include/cuda_profiler_api.h" ] || [ ! -e "$CUDA_ROOT/lib/libcufft.so" ]; then
  URL=https://developer.download.nvidia.com/compute/cuda/redist
  mkdir -p "$CUDA_ROOT" "$GPU_DIRECTORY/src/cuda"
  cd "$GPU_DIRECTORY/src/cuda"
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
fi
export CUDA_ROOT

# Clang (packages of Ubuntu, extracted without installing them)
CLANG=$GPU_DIRECTORY/clang-$CLANG_VERSION
if [ ! -d "$CLANG" ]; then
  mkdir -p "$GPU_DIRECTORY/src/clang"
  cd "$GPU_DIRECTORY/src/clang"
  apt-get download clang-$CLANG_VERSION clang-tools-$CLANG_VERSION libclang-cpp$CLANG_VERSION \
    libclang1-$CLANG_VERSION libclang-common-$CLANG_VERSION-dev libllvm$CLANG_VERSION
  for PACKAGE in *.deb; do
    dpkg -x "$PACKAGE" "$CLANG"
  done
fi

# Compiler wrapper that finds the CUDA tools
CXX=$GPU_DIRECTORY/clang++-cuda
cat > "$CXX" <<EOF
#!/bin/sh
export LD_LIBRARY_PATH=$CLANG/usr/lib/x86_64-linux-gnu:$CLANG/usr/lib/llvm-$CLANG_VERSION/lib:\$LD_LIBRARY_PATH
export PATH=$CLANG/usr/lib/llvm-$CLANG_VERSION/bin:$CUDA_ROOT/bin:\$PATH
exec clang++ --cuda-path=$CUDA_ROOT -Wno-unknown-cuda-version -Wno-unused-command-line-argument "\$@"
EOF
chmod +x "$CXX"

# The same for MPI
MPICXX=$GPU_DIRECTORY/mpicxx-cuda
cat > "$MPICXX" <<EOF
#!/bin/sh
export OMPI_CXX=$CXX
exec mpicxx "\$@"
EOF
chmod +x "$MPICXX"

# The scripts below use the GPU version with this setting
export GPU=ON WORKING_DIRECTORY

# Trilinos including Kokkos (about 2 GB of memory per job)
if [ ! -d "$GPU_DIRECTORY/trilinos-17.3.0" ]; then
  mkdir -p "$GPU_DIRECTORY/src/trilinos-build"
  cd "$GPU_DIRECTORY/src/trilinos-build"
  sh "$SCRIPTS/config_trilinos.sh"
  PATH="$CUDA_ROOT/bin:$PATH" make -j "$JOBS" install
fi

# deal.II (about 3 GB of memory per job)
mkdir -p "$GPU_DIRECTORY/dealii-build"
cd "$GPU_DIRECTORY/dealii-build"
sh "$SCRIPTS/config_dealii.sh"
make -j "$JOBS"

# test: is the GPU used?
mkdir -p "$GPU_DIRECTORY/step-64"
cp "$DEAL/examples/step-64/step-64.cc" "$DEAL/examples/step-64/CMakeLists.txt" "$GPU_DIRECTORY/step-64"
cd "$GPU_DIRECTORY/step-64"
cmake -D DEAL_II_DIR="$GPU_DIRECTORY/dealii-build" -D CMAKE_BUILD_TYPE=Release .
make
KOKKOS_PRINT_CONFIGURATION=1 ./step-64 > output.log 2>&1
cat output.log
if grep -q "Default Device.*Cuda" output.log; then
  echo "step-64 used the GPU, vectorization on the CPU:"
  grep "Vectorization level" "$GPU_DIRECTORY/dealii-build/summary.log"
else
  echo "step-64 did NOT use the GPU."
  exit 1
fi
