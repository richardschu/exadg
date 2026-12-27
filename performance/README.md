# Performance benchmark for one node

Measures the splitting schemes, the structure solver and partitioned fluid-structure interaction on
the CPU and the GPU. All problems fit on a laptop and take a few minutes in total.

```bash
performance/run.sh build <build folder>                    # release build of ExaDG
performance/run.sh <build folder> before                   # all cases on the CPU
performance/run.sh <build folder> before GPU bar fsi       # some cases on the GPU
performance/run.sh compare before after                    # table with the speed-up
```

The settings (number of processes, repetitions, output folder) are described in `run.sh`, which also
lists the cases. Timings are only meaningful if nothing else is running on the machine.

## Where is the time spent?

`PROFILE=1` adds one run per case with the environment variable `EXADG_PROFILE=1`, which prints the
time of the parts of the solvers, e.g., of the smoother on each multigrid level. This works for all
ExaDG programs. To time another part of the code, add

```cpp
ProfilerScope const scope("Name");
```

at the beginning of a block, see `include/exadg/utilities/profiler.h`. The scopes cost nothing
noticeable if the profiler is switched off. Compare total times without the profiler, since it waits
for the GPU at each scope.

## Mixed precision

The multigrid preconditioners and the corrections of the velocity (momentum equation and projection
step) use single precision by default. The tolerances are checked in double precision. To compare to
double precision,
- set `SolverData::mixed_precision` to `MixedPrecision::None` for one solver, or
- change the defaults for all solvers and preconditioners in
  `include/exadg/solvers_and_preconditioners/number_types.h` and recompile.

The benchmarks also accept the environment variable `MIXED=none` (solvers in double precision) and
`MIXED=basis` (GMRES and FGMRES store the basis in single precision).

## Large memory pages

`GLIBC_TUNABLES=glibc.malloc.hugetlb=1` makes the C library request large memory pages. This saves
about 10 % of the time for structure problems with tetrahedra and does not matter for hexahedra. With
Open MPI on several nodes, pass the variable to all processes with `mpirun -x GLIBC_TUNABLES`.
