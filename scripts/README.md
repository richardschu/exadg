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
GPU. [Solvers on the GPU](#solvers-on-the-gpu) lists what can be solved on the GPU.

There is only one source code of deal.II, ExaDG and ExaDG-Bio. Kokkos allows to write a solver once for the
CPU and the GPU, but it fixes the supported devices when it is compiled. Therefore, the GPU version is a
second build of the same source code in separate folders:

| | CPU version (default) | GPU version |
|---|---|---|
| Install | `setup.sh` | `setup.sh gpu` |
| Build folders of ExaDG and ExaDG-Bio | `build` | `build_gpu` |
| Compiler | g++ | Clang 20 with CUDA 12.9.1 |
| Runs on | every computer | only on computers with an NVIDIA GPU |
| Solvers | everything on the CPU | everything on the CPU, several solvers also on the GPU |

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

| Module | On the GPU | Elements, degree |
|---|---|---|
| Poisson (scalar, vector-valued) | linear solver | continuous and discontinuous: hypercubes 1-6, simplices and mixed meshes 1-3 |
| Structure (linear and nonlinear, all materials) | linear solver, material tangents of St. Venant-Kirchhoff, compressible and incompressible neo-Hookean with fibers | hypercubes 1-4, simplices and mixed meshes 1-3 |
| Compressible Navier-Stokes | complete explicit Runge-Kutta time integration | hypercubes 1-5 |
| Incompressible Navier-Stokes, splitting schemes (dual splitting, pressure correction, consistent splitting) | linear solvers: pressure Poisson equation, projection step, momentum equation (viscous step, also with an implicit or linearly implicit convective term) | hypercubes with velocity degree 2-6, simplices and mixed meshes 2-3 |
| the same with H(div) elements | pressure Poisson equation, momentum equation, global mass matrix | velocity degree 2-3, projection step on the CPU |
| Incompressible Navier-Stokes, coupled solver | multigrid of the velocity block and of the pressure block, outer solver on the CPU | hypercubes with velocity degree 2-6, simplices and mixed meshes 2-3 |
| Fluid-structure interaction | linear solvers of the fluid, the structure, and the mesh motion | see the solvers above |

The setup, right-hand sides, boundary conditions, Newton's method, coarse grid solvers of multigrid (except
for algebraic multigrid, see below), and postprocessing run on the CPU. Curved cells, hanging nodes, periodic
boundaries, moving meshes, and variable viscosity are possible. All operators are matrix-free on the GPU, operators
that are matrices run on the CPU (except for the coarse matrix of algebraic multigrid).

Not on the GPU (stops with an error message if `Device` is `GPU`): all other modules, fluid-structure interaction
with preCICE, algebraic multigrid with BoomerAMG as preconditioner on the finest level, the smoothers listed below,
Poisson problems without a Dirichlet boundary (for each component of a vector-valued problem), and continuous elements
on meshes with a different refinement on the two sides of a periodic boundary.
Every preconditioner that is not implemented on the GPU can be applied on the CPU, see `PreconditionerDevice`.

All Krylov solvers can be used on the GPU: CG, GMRES, FGMRES, and BiCGStab.

The CMake option `EXADG_WITH_GPU` is `ON` by default if deal.II is compiled for a GPU, and `OFF`
otherwise. The tests in `tests/gpu` only exist if it is `ON` (`ctest -R "^gpu/"`). They compare the
operators and the solutions with the ones of the CPU. Apart from them, `ctest` in `build_gpu` only runs a
small selection of the tests on the CPU, all of them run in `build`. The CMake option `PICKUP_ALL_TESTS=ON`
selects all tests in `build_gpu` as well.

The device is selected in the section `General` of the input file:

| Parameter | Value | Meaning |
|---|---|---|
| `Device` | `CPU` (default) | everything on the CPU |
| | `GPU` | Krylov solver and operator (compressible flow: time integration) on the GPU |
| `PreconditionerDevice` | `GPU` (default) | preconditioner on the GPU: none, point Jacobi, inverse mass matrix, multigrid (smoothers: Chebyshev, Jacobi, GMRES, and CG with point Jacobi; for discontinuous elements also with block Jacobi or vertex patches), algebraic multigrid with MueLu (Poisson, structure) |
| | `CPU` | any preconditioner of ExaDG on the CPU, copies two vectors per iteration |
| `PreconditionerDevicePressurePoisson`, `PreconditionerDeviceProjection`, `PreconditionerDeviceMomentum` | `Default`, `CPU`, `GPU` | incompressible flow: preconditioner of one linear solver, `Default` is the value of `PreconditionerDevice` |
| `DeviceStructure`, `DeviceMeshMotion` | `Default`, `CPU`, `GPU` | fluid-structure interaction: device of the structure and of the mesh motion, `Default` is the value of `Device` |
| `MaxRanksPerGPU` | `0` (default) | all ranks of a compute node with the same GPU share it, see below |
| | n > 0 | at most n ranks use the GPU through one of them |

For good performance:
- Use all cores of the CPU, e.g. `mpirun -np 16`. The ranks share the GPU, see below.
- Use the deal.II branch `simplex_bdm` (see above), which skips scalar products on ranks without data on the
  GPU. With other versions of deal.II, all results are correct, but solvers with many scalar products are slower with
  several ranks per GPU, e.g. incompressible flow by a factor of 3 for 0.9 million and 1.3 for 7.2 million unknowns.
- GeForce GPUs are slow in double precision. Multigrid always uses single precision, and the Krylov solvers of
  the incompressible Navier-Stokes solver do so for all corrections (`SolverData::mixed_precision`, default
  `Automatic`). The tolerance is checked in double precision, i.e. the accuracy is the same. The defaults for the
  CPU and the GPU are set in `include/exadg/solvers_and_preconditioners/number_types.h`.
- `export GLIBC_TUNABLES=glibc.malloc.mmap_max=0:glibc.malloc.trim_threshold=1000000000000` made the
  incompressible Navier-Stokes solver about 20 % faster, since memory on the CPU is reused.

### Several ranks per GPU

Everything except for the linear solvers and the operators on the GPU runs on the CPU, where ExaDG only uses one core
per MPI rank. All ranks compute the data of their cells, but only one rank per GPU copies the data to the GPU and
launches kernels. The other ranks execute the same solver with empty vectors. This is used automatically for all
solvers. The parameter `MaxRanksPerGPU` in the section `General` limits the number of ranks that use the GPU through one
of them (default `0`: no limit, `1`: every rank uses the GPU directly, which is slow for several ranks).

Complete runs in 3D with degree 3 on the computer described below:

| | GPU, 1 rank | GPU, 16 ranks | CPU, 16 ranks |
|---|---|---|---|
| Poisson, curved cells, 7.2 million unknowns, geometric multigrid | 21.5 s | **3.3 s** | 4.4 s |
| - setup / solver / postprocessing (error) | 6.5 / 0.37 / 13.7 s | 1.7 / 0.50 / 0.97 s | 1.2 / 2.1 / 0.97 s |
| the same, coarse solver AMG | 23.8 s | **3.1 s** | 4.4 s |
| - setup / solver / postprocessing (error) | 8.6 / 0.54 / 13.7 s | 1.5 / 0.55 / 0.94 s | 1.2 / 2.1 / 0.99 s |
| Incompressible Navier-Stokes, 7.2 million unknowns, 20 time steps | 9.5 s | **7.3 s** | 10.3 s |
| - setup / time loop | 1.5 / 8.1 s | 0.59 / 6.7 s | 0.22 / 10.1 s |

Every rank needs about 160 to 190 MB of GPU memory, even if it does not use the GPU, i.e. 16 ranks need 3 GB more
than one rank. Use fewer ranks if the memory is not sufficient. The ranks of a compute node have to be numbered
consecutively, which is the default of `mpirun`. Several GPUs per compute node have not been tested yet.

The explicit convective term of the incompressible Navier-Stokes solver remains on the CPU: for 6.3 million unknowns,
one evaluation takes 11 ms on 16 cores, and 18 ms on the GPU including the copies of the vectors (10 ms without them).

### Block Jacobi and vertex patch smoothers on the GPU

The smoothers GMRES and CG, and the preconditioners block Jacobi and vertex patches run on the GPU for discontinuous
elements. The blocks are computed by applying the matrix-free operator, i.e. no sparse matrix is assembled. For H(div)
elements, the vertex patches are sums of the matrices of cells and faces, which are computed on the GPU
(`local_matrix_patch_preconditioner.h`). All matrices are inverted on the GPU in batches, see
`include/exadg/solvers_and_preconditioners/portable/patch_preconditioner.h`. The results agree with the CPU. Not
implemented on the GPU:
- vertex patches: iterative solvers (`VertexPatchSolver::CG`, `GMRES`, `Multigrid`), inner iterations of
  `VertexPatchSolver::Woodbury`, and `VertexPatchOrdering::Downwind`,
- momentum equation with `GradDivFormulation::AugmentationExactPreconditioner`: smoothers other than
  `VertexPatchSolver::Woodbury`,
- H(div) elements: block Jacobi, vertex patches other than `VertexPatchSolver::Direct`, and vertex patches on meshes
  with hanging nodes.

Vertex patches of degree 2 in 3D, additive, single precision, on a laptop GPU (GeForce RTX 5070 Ti) with 1 rank and
12 cores of the CPU with OpenBLAS (ExaDG and deal.II in Release mode for both):

| | CPU, setup / application | GPU, setup / application |
|---|---|---|
| hexahedra, 332 thousand unknowns | 4.1 s / 121 ms | **1.2 s / 8 ms** |
| tetrahedra, 77 thousand unknowns | 0.48 s / 14 ms | **0.11 s / 1.2 ms** |

The CPU version needs an optimized BLAS library: the LU factorizations are about 10 times slower with the reference
BLAS (`libblas3` of Debian and Ubuntu) than with OpenBLAS (`libopenblas0`). Install the version without threads with
`sudo apt install libopenblas0-serial`, nothing has to be compiled again.

The coarse grid solver `MultigridCoarseGridSolver::Direct` runs on the CPU, also if the smoothers run on the GPU.
`MultigridCoarseGridDirectSolver::MUMPSFloat` uses MUMPS in single precision, which needs half of the memory for the
factors and is sufficient for a preconditioner. Steady Beltrami flow with `AugmentationExactPreconditioner` (coefficient
10, tetrahedra, 12 ranks, 1 GPU, Release mode), total time and coarse grid solver only, with the same number of
iterations in all cases:

| | reference BLAS, `PETScMUMPS` | OpenBLAS, `PETScMUMPS` | OpenBLAS, `MUMPSFloat` |
|---|---|---|---|
| degree 2 (GPU) | 2.8 s / 0.41 s | 1.4 s / 0.37 s | **0.9 s / 0.20 s** |
| degree 3 (GPU) | 5.0 s / 0.84 s | 3.5 s / 0.80 s | **2.8 s / 0.47 s** |
| degree 3 (CPU) | 10.1 s / 0.87 s | 8.5 s / 0.81 s | **8.1 s / 0.49 s** |

Grad-div formulations for the same flow on the GPU with vertex patches as smoother, number of iterations / time of the
linear solver (`MUMPSFloat` for the first two rows, `PETScMUMPS` for the last one, OpenBLAS):

| Degree 3, coefficient | 1 | 10 | 100 | 1000 |
|---|---|---|---|---|
| `AugmentationExactPreconditioner` | 51 / 1.8 s | 57 / 2.0 s | 59 / 2.1 s | 61 / 2.2 s |
| `AugmentationPenaltyPreconditioner` | 146 / 6.6 s | 381 / 20 s | > 60 s | > 60 s |
| `Penalty` | **18 / 0.8 s** | **20 / 0.9 s** | > 60 s | - |

`Penalty` changes the discrete solution, and the errors increase for large coefficients. It is a good choice for small
coefficients. Use `AugmentationExactPreconditioner` for large ones, e.g. for large differences of the viscosity.

The coefficient has the unit of the kinematic viscosity, i.e. it has to be chosen relative to velocity * cell size. The
residual of `AugmentationExactPreconditioner` contains the divergence multiplied by the coefficient. Reduce the relative
tolerance of the linear solver if the coefficient is large, otherwise the velocity is less accurate (e.g. partitioned
fluid-structure interaction needs many more iterations).

Compare coefficients only at the same accuracy, i.e. with different tolerances. `AugmentationExactPreconditioner` on the
CPU, linear iterations and time per time step for the largest tolerance with the same solution (all printed digits):

| | without | with |
|---|---|---|
| vascular flow with shear thinning, tetrahedra (`vascular_cfd`) | 59 / 0.118 s | **14-17 / 0.049-0.055 s** |
| vortex in 2D, constant viscosity, moving mesh | **27 / 0.023 s** | 13 / 0.052 s |

Number of iterations for different types of cells (same flow and settings, coefficient 1 / 1000). The errors do not
depend on the coefficient:

| | hexahedra | tetrahedra | mixed mesh |
|---|---|---|---|
| degree 2 | 27 / 24 | 27 / 22 | 39 / 34 |
| degree 3 | 32 / 44 | 47 / 45 | 64 / 85 |

The operators on the GPU are slow on mixed meshes with few cells of one type (degree 3, 2176 cells: 9 ms).

`GradDivTransferCorrection` removes the divergence that the transfer between the multigrid levels adds. For this flow
it saves up to 5 of 44 iterations, but the time increases by 0-24 % (`Prolongation`) and 12-67 % (both transfers). It
can pay off for large differences of the viscosity, and is off by default.

H(div) elements, Stokes flow with inclusions of 1e4 times the viscosity (`stokes_random_sinkers_hdiv_condensed`),
iterations / time of the solver with setup of the preconditioner (12 ranks, 1 GPU, Release mode, OpenBLAS):

| | | point Jacobi | patches, additive | patches, multiplicative | condensed patches |
|---|---|---|---|---|---|
| 2D, degree 3, 65 thousand cells | GPU | 102 / 9.1 s | **58 / 5.2 s** | 33 / 8.3 s | - |
| | CPU | 103 / 8.3 s | 58 / 11.4 s | 34 / 12.6 s | 36 / 11.7 s |
| 3D, degree 2, 4096 cells | GPU | 160 / 3.2 s | **58 / 1.8 s** | 24 / 4.6 s | - |
| | CPU | **160 / 1.8 s** | 58 / 3.2 s | 24 / 3.5 s | 25 / 2.2 s |
| 3D, degree 3, 4096 cells | GPU | 169 / 18.1 s | 58 / 11.4 s | - | - |
| | CPU | **169 / 5.4 s** | 58 / 29.4 s | - | 26 / 7.7 s |

Multiplicative patches apply the operator once per color (about 12 in 2D, 30 in 3D), which does not pay off on the GPU.

### Algebraic multigrid on the GPU

Algebraic multigrid (AMG) with MueLu (`AMGType::ML`) can be used on the GPU in two ways:
- As coarse grid solver of multigrid, directly (`MultigridCoarseGridSolver::AMG`) or as preconditioner of CG or
  GMRES (`MultigridCoarseGridPreconditioner::AMG`): Poisson, structure, and the pressure Poisson equation of
  the incompressible Navier-Stokes solver. This is the recommended way if the coarse mesh is large.
- As preconditioner on the finest level (`Preconditioner::AMG`): Poisson and structure.

The matrix is assembled on the CPU and copied. The setup of the levels and the cycles run on the GPU in double
precision, the coarsest level is solved on the CPU. The parameters in `ml_data` are the same as on the CPU, but:
- Use the smoother `Chebyshev`. `ILU` is possible, but slow on the GPU.
- Coarse problems with less than `min_unknowns_device` unknowns (default 2000) are solved on the CPU.
- The aggregation threshold is not used for systems like elasticity, since it increases the number of
  iterations on the GPU.
- MueLu forms other aggregates on the GPU, i.e. the number of iterations is similar, but not equal.

Several ranks per GPU assemble the matrix together, and the levels are set up on the GPU. For linear elasticity in 3D
with degree 2, 2.4 million unknowns, and p-multigrid with AMG as coarse solver, 16 ranks reduce the setup of the
preconditioner from 4.3 s to 2.2 s (CPU: 0.9 s), and the solver takes 1.5 s (CPU: 2.1 s).

Linear elasticity in 3D with degree 2 on the computer described below, GPU with 1 rank and CPU with 16 ranks.
The setup is the assembly of the matrix and the setup of the levels, it is repeated if the operator changes:

| Preconditioner | Unknowns | Setup GPU | Setup CPU | Solve GPU | Solve CPU |
|---|---|---|---|---|---|
| p-multigrid, coarse solver CG with point Jacobi | 0.82 million | 0.32 s | 0.08 s | 3.4 s | 0.37 s |
| p-multigrid, coarse solver AMG | 0.82 million | 1.4 s | 0.28 s | 0.39 s | 0.27 s |
| | 6.4 million | 10.3 s | 1.8 s | 3.7 s | 3.8 s |
| p-multigrid, coarse solver AMG, simplices | 0.69 million | 1.6 s | 0.25 s | 1.2 s | 0.42 s |
| AMG on the finest level | 0.11 million | 1.8 s | 0.29 s | **0.13 s** | 0.71 s |

AMG on the finest level needs much memory: 12 GB are not enough for 0.7 million unknowns with degree 2. The
matrix of the coarse grid solver has linear elements and is much smaller. If the mesh was refined from a coarse
mesh, geometric multigrid without a matrix is faster (0.29 s for 0.82 million unknowns).

An operator is defined by a small kernel for one quadrature point, see
`include/exadg/matrix_free/portable`: `cell_operator.h` (cell integrals), `discontinuous_operator.h` (cell and
face integrals), `quadrature_point_operator.h` (any operator with symmetric cell integrals, e.g. all
materials, without writing a kernel; nonlinear materials use a form with less data, see `quadrature_point_maps.h`,
and a single map per cell on simplices with constant gradients), `boundary_face_operator.h` (boundary integrals of
continuous elements), and `general_operator.h` (cell and face integrals on simplices, mixed meshes, and for H(div)
elements, with the same kernels). The last one uses `Portable::GeneralMatrixFree` of deal.II (branch
`simplex_bdm`): the shape functions are dense matrices, and the integrals are computed for one cell or face per
thread. The viscosity of generalized Newtonian fluids is computed on the GPU from the velocity on these elements.
The evaluation of the shape functions on continuous hypercubes is part of
`bundled/portable_multigrid`.

### Is the GPU faster?

Only for large problems. All times are for 3D and double precision, on a laptop with an RTX 5070 Ti and a 16-core
Ryzen 9 9955HX3D (16 ranks). A GPU for data centers is much faster in double precision.

| Problem | Unknowns | GPU, 1 rank | GPU, 16 ranks | CPU |
|---|---|---|---|---|
| Poisson, degree 3, one solve | 0.91 million | 0.042 s | 0.11 s | 0.033 s |
| | 7.2 million | **0.28 s** | 0.38 s | 0.60 s |
| Poisson, degree 3, curved cells, one solve | 0.91 million | **0.060 s** | 0.12 s | 0.13 s |
| Poisson, discontinuous, degree 3, one solve | 2.1 million | 0.15 s | 0.20 s | 0.11 s |
| | 16.8 million | **1.4 s** | 1.5 s | 1.6 s |
| Poisson, discontinuous, degree 3, curved cells, one solve | 2.1 million | **0.18 s** | 0.24 s | 0.37 s |
| Linear elasticity, degree 2, one solve | 0.82 million | 0.61 s | 0.56 s | 0.12 s |
| | 6.4 million | 4.5 s | 3.7 s | 1.6 s |
| Compressible neo-Hookean, degree 2, 10 load steps | 0.11 million | - | 1.3 s | 0.47 s |
| | 0.82 million | - | **3.6 s** | 5.2 s |
| Compressible neo-Hookean, degree 3, 10 load steps | 0.35 million | - | 4.3 s | 1.8 s |
| Fibrous tissue, degree 2, 10 load steps | 0.82 million | - | **9.5 s** | 18 s |
| Compressible neo-Hookean, tetrahedra, degree 2, 10 load steps | 0.054 million | - | 1.5 s | 0.94 s |
| | 0.41 million | - | **7.2 s** | 13.4 s |
| Fibrous tissue, tetrahedra, degree 2, 10 load steps | 0.41 million | - | **19.2 s** | 52 s |
| Compressible Navier-Stokes, degree 3, 50 time steps | 10.5 million | 17 s | 18 s | 9.0 s |
| the same in single precision | 10.5 million | 4.3 s | - | 3.3 s |
| Incompressible Navier-Stokes, degree 3, 20 time steps | 0.90 million | 1.2 s | 1.0 s | 0.47 s |
| | 7.2 million | 8.5 s | **6.7 s** | 10.1 s |
| Incompressible Navier-Stokes, tetrahedra, degree 2, 10 time steps | 5.6 million | - | **13 s** | 20 s |
| the same with curved cells | 5.6 million | - | **16 s** | 27 s |
| Fluid-structure interaction, degree 2, 3 time steps | 2.2 (fluid) + 0.2 (structure) million | - | 10.0 s | 5.1 s |
| | 7.3 + 0.45 million | - | 16.0 s | 14.3 s |

The setup is not included. With several ranks per GPU, a solve needs up to 0.1 s more, i.e. one rank is faster for a
single solve of a small problem, but the setup and all other parts on the CPU are much slower, see above.

## Epetra and ML

Trilinos 17 does not contain Epetra and ML anymore. ExaDG uses Tpetra and MueLu if deal.II was
configured with such a Trilinos version, and still Epetra and ML with Trilinos 16 or older. The
names in ExaDG did not change: `AMGType::ML` and `ml_data` select MueLu, and the coarse solver
`"Amesos-KLU"` is mapped to KLU2.
