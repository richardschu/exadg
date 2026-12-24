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

deal.II, ExaDG and ExaDG-Bio have to be on matching branches, here `trilinos17_muelu`.

```bash
export WORKING_DIRECTORY=~/dealii-candi   # needed in every new terminal
export BRANCH=trilinos17_muelu
mkdir -p $WORKING_DIRECTORY/exadg_for_exadg-bio && cd $WORKING_DIRECTORY
git clone -b $BRANCH git@github.com:richardschu/dealii.git
git clone -b $BRANCH git@github.com:richardschu/exadg-bio.git
git clone -b $BRANCH git@github.com:richardschu/exadg.git exadg_for_exadg-bio/exadg
export SCRIPTS=$WORKING_DIRECTORY/exadg_for_exadg-bio/exadg/scripts
```

## 3. Third-party libraries

These scripts download, build and install. `JOBS` sets the number of parallel jobs (default: all
cores).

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

## Optional: Poisson solver on the GPU

ExaDG can solve the scalar and vector-valued Poisson equation with continuous elements on hypercubes
(degree 1 to 6) on an NVIDIA GPU, including hanging nodes, periodic boundaries, and curved cells. All
other solvers run on the CPU only. This needs a second build of deal.II and ExaDG; the builds above
do not change.

```bash
JOBS=16 $SCRIPTS/config_gpu.sh   # Clang, CUDA, Kokkos, deal.II in $WORKING_DIRECTORY/gpu, runs step-64

mkdir -p $WORKING_DIRECTORY/exadg_for_exadg-bio/exadg/build_gpu
cd $WORKING_DIRECTORY/exadg_for_exadg-bio/exadg/build_gpu
DEAL=$WORKING_DIRECTORY/gpu/dealii-build PRECOMPILED_HEADERS=OFF $SCRIPTS/config_exadg.sh
make release
make -j12
```

Set `GPU_ARCH` for `config_gpu.sh` if the GPU is not of the RTX 50xx series. This deal.II build does
not contain Trilinos and PETSc, i.e. there is no algebraic multigrid.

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

Use one rank per GPU: several ranks shorten the setup, but the solver is three to four times slower.

The operator is defined by a small kernel for one quadrature point, see `LaplaceKernel` in
`include/exadg/poisson/device/laplace_operator.h` and `include/exadg/matrix_free/portable/cell_operator.h`.
The kernels for the evaluation of the shape functions are part of `bundled/portable_multigrid`. There
are no face integrals on the GPU yet.

Time for the linear solver (`applications/poisson/gaussian`, 3D, curved mesh, degree 3, double precision,
multigrid with point Jacobi on the coarse grid) on an RTX 5070 Ti Laptop GPU and a 16-core Ryzen 9 9955HX3D:

| Unknowns | CPU, 16 ranks | `GPU` + `GPU`, 1 rank | `GPU` + `CPU`, 16 ranks |
|---|---|---|---|
| 0.12 million | 0.007 s | 0.027 s | 0.10 s |
| 0.91 million | 0.13 s | 0.10 s | 0.21 s |
| 7.2 million | 2.1 s | 0.63 s | 2.0 s |

The setup runs on the CPU. It took 20 s with 1 rank for 7.2 million unknowns, i.e. the GPU only pays off for
many solves with the same operator.

## Epetra and ML

Trilinos 17 does not contain Epetra and ML anymore. ExaDG uses Tpetra and MueLu if deal.II was
configured with such a Trilinos version, and still Epetra and ML with Trilinos 16 or older. The
names in ExaDG did not change: `AMGType::ML` and `ml_data` select MueLu, and the coarse solver
`"Amesos-KLU"` is mapped to KLU2.
