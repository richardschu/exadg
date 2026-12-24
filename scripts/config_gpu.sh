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

# OPTIONAL: only needed to solve the Poisson equation with continuous elements on
# an NVIDIA GPU ("Device": "GPU" in the input file). Everything else in ExaDG runs
# on the CPU and uses the deal.II build of config_dealii.sh.
#
# Installs a second deal.II for the GPU in $WORKING_DIRECTORY/gpu, and runs step-64
# as a test:
#   sh <path to this script>
#
# The deal.II build for the CPU is not changed. The driver has to be installed
# (check with nvidia-smi). The CUDA libraries and Clang are downloaded without root
# permissions.
#
# Clang is used instead of the compiler nvcc by NVIDIA, since deal.II switches off
# the vectorization on the CPU with nvcc, and since nvcc can not compile the
# headers of ExaDG.

set -e

# folder that contains dealii and p4est
WORKING_DIRECTORY="${WORKING_DIRECTORY:-$HOME/dealii-candi}"
JOBS="${JOBS:-$(nproc)}"

# architecture of the GPU as named by Kokkos, e.g. AMPERE86 (RTX 30xx), ADA89
# (RTX 40xx), BLACKWELL120 (RTX 50xx)
GPU_ARCH="${GPU_ARCH:-BLACKWELL120}"

CUDA_VERSION=12.9.1
CLANG_VERSION=20
KOKKOS_VERSION=4.7.01

DEAL=$WORKING_DIRECTORY/dealii
P4EST=$WORKING_DIRECTORY/p4est-2.3.2
GPU=$WORKING_DIRECTORY/gpu
KOKKOS=$GPU/kokkos-$KOKKOS_VERSION

mkdir -p "$GPU/src"

# CUDA tools and libraries
CUDA_ROOT=$GPU/cuda-$CUDA_VERSION
if [ ! -e "$CUDA_ROOT/include/curand_mtgp32_kernel.h" ]; then
  URL=https://developer.download.nvidia.com/compute/cuda/redist
  mkdir -p "$CUDA_ROOT" "$GPU/src/cuda"
  cd "$GPU/src/cuda"
  curl -fsSL "$URL/redistrib_$CUDA_VERSION.json" -o redistrib.json
  python3 -I -c "
import json
packages = json.load(open('redistrib.json'))
for name in ('cuda_nvcc', 'cuda_cudart', 'cuda_cccl', 'cuda_nvml_dev', 'cuda_cuxxfilt', 'libcurand'):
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
CLANG=$GPU/clang-$CLANG_VERSION
if [ ! -d "$CLANG" ]; then
  mkdir -p "$GPU/src/clang"
  cd "$GPU/src/clang"
  apt-get download clang-$CLANG_VERSION clang-tools-$CLANG_VERSION libclang-cpp$CLANG_VERSION \
    libclang1-$CLANG_VERSION libclang-common-$CLANG_VERSION-dev libllvm$CLANG_VERSION
  for PACKAGE in *.deb; do
    dpkg -x "$PACKAGE" "$CLANG"
  done
fi

# Compiler wrapper that finds the CUDA tools
CXX=$GPU/clang++-cuda
cat > "$CXX" <<EOF
#!/bin/sh
export LD_LIBRARY_PATH=$CLANG/usr/lib/x86_64-linux-gnu:$CLANG/usr/lib/llvm-$CLANG_VERSION/lib:\$LD_LIBRARY_PATH
export PATH=$CLANG/usr/lib/llvm-$CLANG_VERSION/bin:$CUDA_ROOT/bin:\$PATH
exec clang++ --cuda-path=$CUDA_ROOT -Wno-unknown-cuda-version -Wno-unused-command-line-argument "\$@"
EOF
chmod +x "$CXX"

# Kokkos
if [ ! -d "$KOKKOS" ]; then
  curl -fL "https://github.com/kokkos/kokkos/archive/refs/tags/$KOKKOS_VERSION.tar.gz" \
    | tar xz -C "$GPU/src"
  SOURCE=$GPU/src/kokkos-$KOKKOS_VERSION
  cmake -S "$SOURCE" -B "$GPU/src/kokkos-build" \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_CXX_COMPILER="$CXX" \
    -D CMAKE_INSTALL_PREFIX="$KOKKOS" \
    -D BUILD_SHARED_LIBS=ON \
    -D CMAKE_CXX_STANDARD=17 \
    -D Kokkos_ENABLE_SERIAL=ON \
    -D Kokkos_ENABLE_CUDA=ON \
    -D Kokkos_ENABLE_CUDA_CONSTEXPR=ON \
    -D Kokkos_CUDA_DIR="$CUDA_ROOT" \
    -D Kokkos_ARCH_"$GPU_ARCH"=ON
  cmake --build "$GPU/src/kokkos-build" -j "$JOBS" --target install
fi

# deal.II with few dependencies (about 2 GB of memory per job)
cmake -S "$DEAL" -B "$GPU/dealii-build" \
    -D CMAKE_BUILD_TYPE=DebugRelease \
    -D CMAKE_CXX_COMPILER="$CXX" \
    -D CMAKE_CXX_FLAGS="-march=native" \
    -D CMAKE_INSTALL_PREFIX="$GPU/dealii-install" \
    -D DEAL_II_ALLOW_AUTODETECTION=OFF \
    -D DEAL_II_WITH_MPI=ON \
    -D DEAL_II_WITH_LAPACK=ON \
    -D DEAL_II_WITH_ZLIB=ON \
    -D DEAL_II_WITH_P4EST=ON \
    -D P4EST_DIR="$P4EST" \
    -D DEAL_II_WITH_KOKKOS=ON \
    -D KOKKOS_DIR="$KOKKOS" \
    -D DEAL_II_COMPONENT_EXAMPLES=OFF \
    -D DEAL_II_COMPONENT_DOCUMENTATION=OFF
cmake --build "$GPU/dealii-build" -j "$JOBS"

# test: is the GPU used?
mkdir -p "$GPU/step-64"
cp "$DEAL/examples/step-64/step-64.cc" "$DEAL/examples/step-64/CMakeLists.txt" "$GPU/step-64"
cd "$GPU/step-64"
cmake -D DEAL_II_DIR="$GPU/dealii-build" -D CMAKE_BUILD_TYPE=Release .
make
KOKKOS_PRINT_CONFIGURATION=1 ./step-64 > output.log 2>&1
cat output.log
if grep -q "Default Device.*Cuda" output.log; then
  echo "step-64 used the GPU, vectorization on the CPU:"
  grep "Vectorization level" "$GPU/dealii-build/summary.log"
else
  echo "step-64 did NOT use the GPU."
  exit 1
fi
