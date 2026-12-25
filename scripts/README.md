# Building ExaDG and ExaDG-Bio from scratch

One command downloads, compiles and installs everything: libraries, deal.II, ExaDG and ExaDG-Bio. Tested
with Ubuntu 24.04 (GCC 13.3, CMake 3.28, Open MPI 4.1).

## 1. System packages

```bash
sudo apt install build-essential gfortran cmake git curl python3 m4 pkg-config \
  libopenmpi-dev openmpi-bin libblas-dev liblapack-dev libboost-all-dev \
  libsuitesparse-dev libnetcdf-dev zlib1g-dev gmsh numdiff
```

## 2. Source code

Choose any folder instead of `~/dealii-candi`. The names of the folders below it are fixed. deal.II, ExaDG and
ExaDG-Bio have to be on matching branches.

```bash
mkdir -p ~/dealii-candi/exadg_for_exadg-bio && cd ~/dealii-candi
git clone -b simplex_bdm git@github.com:richardschu/dealii.git
git clone -b franricca git@github.com:richardschu/exadg-bio.git
git clone -b franricca_GNNs git@github.com:richardschu/exadg.git exadg_for_exadg-bio/exadg
```

## 3. Compile everything

```bash
exadg_for_exadg-bio/exadg/scripts/setup.sh         # CPU version
exadg_for_exadg-bio/exadg/scripts/setup.sh gpu     # GPU version, only if needed (see below)
```

That is all. ExaDG and ExaDG-Bio are compiled in release mode, `setup.sh cpu debug` selects the debug mode.
Then run the tests with `ctest -j4` in the folder `build` (GPU version: `build_gpu`) of ExaDG and ExaDG-Bio.

- No environment variables are needed, and it does not matter from which folder the script is started.
- After an error or an update of the source code, run the same command again. Libraries that are complete are
  skipped.
- The number of parallel jobs follows from the free memory. `JOBS=8 .../setup.sh` overrides it.

## 4. Compile ExaDG or ExaDG-Bio again

This is only needed to change the options in the config scripts. **The name of the build folder selects the
version**: `build` is the CPU version, `build_gpu` the GPU version. The scripts are the same.

```bash
cd ~/dealii-candi/exadg_for_exadg-bio/exadg/build     # or build_gpu
../scripts/config_exadg.sh
make release                                          # or debug
make -j8                                              # about 5 GB of memory per job

cd ~/dealii-candi/exadg-bio/build                     # or build_gpu
../scripts/config_exadg-bio.sh
make release
make -j8
```

The scripts stop with an error message if something is missing, or if deal.II was compiled from another branch
than the one in the folder `dealii`.

## Where is what?

All paths and versions are defined in one file, [settings.sh](settings.sh). Everything that is
installed is in the folder `libs`:

| | Version | Folder | Script |
|---|---|---|---|
| METIS, ParMETIS | 5.1.0, 4.0.3 | `libs/parmetis-4.0.3` | `config_metis.sh` |
| HDF5 | 1.12.2 | `libs/hdf5-1.12.2` | `config_hdf5.sh` |
| p4est | 2.3.2 | `libs/p4est-2.3.2` | `config_p4est.sh` |
| PETSc with hypre and MUMPS | 3.22.5 | `libs/petsc-3.22.5` | `config_petsc.sh` |
| Trilinos with Kokkos 5.2.2 | 17.3.0 | `libs/trilinos-17.3.0` | `config_trilinos.sh` |
| deal.II | branch in `dealii` | `libs/dealii` | `config_dealii.sh` |
| only GPU: CUDA, Clang | 12.9.1, 20 | `libs/gpu` | `config_cuda.sh` |
| only GPU: Trilinos | 17.3.0 | `libs/trilinos-17.3.0-gpu` | `config_trilinos.sh gpu` |
| only GPU: deal.II | branch in `dealii` | `libs/dealii-gpu` | `config_dealii.sh gpu` |

- To install a library again, delete its folder and run `setup.sh`.
- The downloads in `libs/src` can be deleted after the installation.
- After changes in deal.II, `setup.sh` (or `make` in `libs/dealii`) compiles what has changed.
- `libs/dealii` uses the header files in `dealii`: stay on the same branch, or compile deal.II again.
- Other installations are not touched, e.g. deal.II with an older Trilinos in `dealii/build`. To use it, run
  `../scripts/config_exadg.sh -D DEAL_II_DIR=<path>`.

## CPU and GPU version

The CPU version is **the default and all you need**, unless you want to solve large problems on an NVIDIA
GPU. So far, only the Poisson equation can be solved on the GPU (see below).

There is only one source code of deal.II, ExaDG and ExaDG-Bio. Kokkos allows to write a solver once for the
CPU and the GPU, but it fixes the supported devices when it is compiled. Therefore, the GPU version is a
second build of the same source code in separate folders:

| | CPU version (default) | GPU version |
|---|---|---|
| Install | `setup.sh` | `setup.sh gpu` |
| Build folders of ExaDG and ExaDG-Bio | `build` | `build_gpu` |
| Compiler | g++ | Clang 20 with CUDA 12.9.1 |
| Runs on | every computer | only on computers with an NVIDIA GPU |
| Solvers | everything on the CPU | everything on the CPU, and Poisson on the GPU |

The GPU version needs the driver of the GPU (check with `nvidia-smi`), everything else is downloaded without
root permissions. Set `GPU_ARCH` in [settings.sh](settings.sh) if the GPU is not of the RTX 50xx series.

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
