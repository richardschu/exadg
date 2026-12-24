# Building ExaDG and ExaDG-Bio from scratch

The scripts in this folder build everything below one folder, `$WORKING_DIRECTORY`
(default: `~/dealii-candi`). Tested with Ubuntu 24.04 (GCC 13.3, CMake 3.28, Open MPI 4.1).

| Library | Version | Script |
|---|---|---|
| METIS, ParMETIS | 5.1.0, 4.0.3 | `config_metis.sh` |
| HDF5 | 1.12.2 | `config_hdf5.sh` |
| p4est | 2.3.2 | `config_p4est.sh` |
| PETSc with hypre and MUMPS | 3.22.5 | `config_petsc.sh` |
| Trilinos (Tpetra, MueLu) | 17.3.0 | `config_trilinos.sh` |

## 1. System packages

```bash
sudo apt install build-essential gfortran cmake git curl python3 m4 pkg-config \
  libopenmpi-dev openmpi-bin libblas-dev liblapack-dev libboost-all-dev \
  libsuitesparse-dev libnetcdf-dev zlib1g-dev gmsh numdiff
```

## 2. Source code

deal.II, ExaDG and ExaDG-Bio have to be on matching branches.

```bash
export WORKING_DIRECTORY=~/dealii-candi   # needed in every new terminal
mkdir -p $WORKING_DIRECTORY/exadg_for_exadg-bio && cd $WORKING_DIRECTORY
git clone -b simplex_bdm git@github.com:richardschu/dealii.git
git clone -b franricca git@github.com:richardschu/exadg-bio.git
git clone -b franricca_GNNs git@github.com:richardschu/exadg.git exadg_for_exadg-bio/exadg
export SCRIPTS=$WORKING_DIRECTORY/exadg_for_exadg-bio/exadg/scripts
```

## 3. Third-party libraries

These scripts download, build and install. `JOBS` sets the number of parallel jobs (default: all
cores).

All scripts build the CPU version by default. For the GPU version, see [CPU and GPU
version](#cpu-and-gpu-version) after these steps.

```bash
$SCRIPTS/config_metis.sh
$SCRIPTS/config_hdf5.sh
$SCRIPTS/config_p4est.sh
$SCRIPTS/config_petsc.sh
```

Trilinos is only downloaded and configured by the script. Allow about 2 GB of memory per job:

```bash
mkdir -p $WORKING_DIRECTORY/src/trilinos-build && cd $WORKING_DIRECTORY/src/trilinos-build
$SCRIPTS/config_trilinos.sh
make -j12 install
```

## 4. deal.II, ExaDG, ExaDG-Bio

Some files of deal.II need more than 5 GB of memory to compile (due to
`FE_EVAL_FACTORY_DEGREE_MAX=15`), several of them at the same time. Hence, use at most one job per
6 GB of memory for deal.II, e.g. `-j10` with 64 GB.

```bash
mkdir -p $WORKING_DIRECTORY/dealii/build && cd $WORKING_DIRECTORY/dealii/build
$SCRIPTS/config_dealii.sh
make -j10

mkdir -p $WORKING_DIRECTORY/exadg_for_exadg-bio/exadg/build
cd $WORKING_DIRECTORY/exadg_for_exadg-bio/exadg/build
$SCRIPTS/config_exadg.sh
make release
make -j12

mkdir -p $WORKING_DIRECTORY/exadg-bio/build && cd $WORKING_DIRECTORY/exadg-bio/build
bash ../scripts/config_exadg-bio.sh
make release
make -j12
```

Run the tests with `ctest -j4` in the build folders of ExaDG and ExaDG-Bio.

For a debug build, use `make debug` instead of `make release`. Some files of ExaDG then need more
than 4 GB of memory to compile, i.e. use at most one job per 5 GB of memory.

## CPU and GPU version

The steps above build the **CPU version. It is the default and all you need**, unless you want to solve
large problems on an NVIDIA GPU. So far, only the Poisson equation can be solved on the GPU (see below).

There is only one source code of deal.II, ExaDG and ExaDG-Bio. Kokkos allows to write a solver once for the
CPU and the GPU, but it fixes the supported devices when it is compiled. Therefore, the GPU version is a
second build of the same source code in separate folders:

| | CPU version (default) | GPU version |
|---|---|---|
| Setting for the scripts | none (`GPU=OFF`) | `GPU=ON` |
| Compiler | g++ | Clang 20 with CUDA 12.9.1 |
| METIS, HDF5, p4est, PETSc | `$WORKING_DIRECTORY` | the same, reused |
| Trilinos 17.3.0 with Kokkos 5.2.2 | `trilinos-17.3.0` | `gpu/trilinos-17.3.0` |
| deal.II | `dealii/build` | `gpu/dealii-build` |
| ExaDG | `exadg_for_exadg-bio/exadg/build` | `exadg_for_exadg-bio/exadg/build_gpu` |
| ExaDG-Bio | `exadg-bio/build` | `exadg-bio/build_gpu` |
| Runs on | every computer | only on computers with an NVIDIA GPU |
| Solvers | everything on the CPU | everything on the CPU, and Poisson on the GPU |

### Install the GPU version (once)

Install the libraries of step 3 first. The following script downloads Clang and CUDA (no root permissions
needed), and builds Trilinos and deal.II for the GPU. It takes less than an hour with 16 cores. Set
`GPU_ARCH` if the GPU is not of the RTX 50xx series, see the script.

```bash
JOBS=16 $SCRIPTS/config_gpu.sh
```

### Switch between the versions

Use the same scripts as above with `GPU=ON`, in the folder `build_gpu` instead of `build`:

```bash
mkdir -p $WORKING_DIRECTORY/exadg_for_exadg-bio/exadg/build_gpu
cd $WORKING_DIRECTORY/exadg_for_exadg-bio/exadg/build_gpu
GPU=ON $SCRIPTS/config_exadg.sh
make release
make -j12

mkdir -p $WORKING_DIRECTORY/exadg-bio/build_gpu && cd $WORKING_DIRECTORY/exadg-bio/build_gpu
GPU=ON bash ../scripts/config_exadg-bio.sh
make release
make -j12
```

Both versions can be used side by side: run the solver in `build` or in `build_gpu`, nothing has to be
compiled again. In the GPU version, the input file decides for each run between CPU and GPU (see `Device`
below, default `CPU`), i.e. one GPU version is sufficient for both on a computer with a GPU.

Use the CPU version if in doubt:
- The GPU version does not start without an NVIDIA GPU, even if everything runs on the CPU.
- Every MPI rank of the GPU version occupies about 160 MB of GPU memory, also in runs on the CPU.
- The solvers on the CPU are equally fast in both versions, but the setup takes about 20 % longer in the
  GPU version.

### Solvers on the GPU

The scalar and vector-valued Poisson equation with continuous elements on hypercubes (degree 1 to 6) can be
solved on the GPU, including hanging nodes, periodic boundaries, and curved cells. Everything else runs on the
CPU, e.g. the Navier-Stokes and structure solvers, algebraic multigrid (MueLu, BoomerAMG), and direct solvers.

The CMake option `EXADG_WITH_GPU` is `ON` by default if deal.II is compiled for a GPU, and `OFF`
otherwise. The tests in `tests/gpu` only exist if it is `ON` (`ctest -R "^gpu/"`).

The device is selected in the section `General` of the input file:

| Parameter | Value | Meaning |
|---|---|---|
| `Device` | `CPU` (default) | everything on the CPU |
| | `GPU` | conjugate gradient method and operator on the GPU |
| `PreconditionerDevice` | `GPU` (default) | preconditioner on the GPU: none, point Jacobi, multigrid |
| | `CPU` | any preconditioner of ExaDG on the CPU, copies two vectors per iteration |

A solver that is not implemented for the GPU stops with an error message if `Device` is `GPU`. This
includes problems without a Dirichlet boundary (for each component of a vector-valued problem), and
meshes with a different refinement on the two sides of a periodic boundary.

Use one rank per GPU: several ranks shorten the setup, but the solver is much slower
(8 ranks: 2.5 s instead of 0.35 s for 7.2 million unknowns).

The operator is defined by a small kernel for one quadrature point, see `LaplaceKernel` in
`include/exadg/poisson/device/laplace_operator.h` and `include/exadg/matrix_free/portable/cell_operator.h`.
The kernels for the evaluation of the shape functions are part of `bundled/portable_multigrid`. There
are no face integrals on the GPU yet.

Time for the linear solver (`applications/poisson/gaussian`, 3D, curved mesh, degree 3, double precision,
multigrid with point Jacobi on the coarse grid) on an RTX 5070 Ti Laptop GPU and a 16-core Ryzen 9 9955HX3D:

| Unknowns | CPU, 16 ranks | `GPU` + `GPU`, 1 rank | `GPU` + `CPU`, 16 ranks |
|---|---|---|---|
| 0.12 million | 0.007 s | 0.024 s | 0.10 s |
| 0.91 million | 0.13 s | 0.056 s | 0.20 s |
| 7.2 million | 2.1 s | 0.35 s | 2.1 s |

The setup runs on the CPU. It took 20 s with 1 rank for 7.2 million unknowns, i.e. the GPU only pays off for
many solves with the same operator.

## Epetra and ML

Trilinos 17 does not contain Epetra and ML anymore. ExaDG uses Tpetra and MueLu if deal.II was
configured with such a Trilinos version, and still Epetra and ML with Trilinos 16 or older. The
names in ExaDG did not change: `AMGType::ML` and `ml_data` select MueLu, and the coarse solver
`"Amesos-KLU"` is mapped to KLU2.
