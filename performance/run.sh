#!/bin/bash
# Measures the solvers of ExaDG on one node (all problems fit on a laptop). Needs release builds.
#
#   run.sh build <folder of the ExaDG build>            compiles the programs of the benchmark
#   run.sh <folder of the ExaDG build> <label> [device] [case...]
#   run.sh compare <label before> <label after>
#
#   device: CPU (default) or GPU            case: all (default) or some of the names below
#
# Settings (environment): RANKS (16), REPEAT (2, the fastest run counts), PROFILE=1 (one additional
# run per case with the time of all parts of the solvers, see include/exadg/utilities/profiler.h),
# RESULTS (folder of the output, default results). The cases run one after another, and only if no
# compiler or other MPI program is running, since the times are useless otherwise.

HERE=$(cd "$(dirname "$0")" && pwd)
RESULTS=${RESULTS:-$HERE/results}

# name | program | input | variables (see patches)
CASES="
splitting        | taylor_green_vortex | taylor_green_vortex       | N_STEPS=10 CFL=0.4
correction       | taylor_green_vortex | taylor_green_vortex       | N_STEPS=10 CFL=0.4 MODE=correction
consistent       | taylor_green_vortex | taylor_green_vortex       | N_STEPS=10 CFL=0.4 MODE=consistent
splitting_small  | taylor_green_vortex | taylor_green_vortex_small | N_STEPS=20 CFL=0.4
bar              | bar                 | bar                       |
bar_tetrahedra   | bar                 | bar_tetrahedra            | ELEMENT=1
fsi              | pressure_wave       | pressure_wave             | N_STEPS=3
"

if [ "$1" = build ]; then
  BUILD=$(cd "$2" && pwd)
  mkdir -p "$BUILD/performance" && cd "$BUILD/performance" && rm -rf source || exit 1
  COMPILER=$(sed -n 's/^CMAKE_CXX_COMPILER:[A-Z]*=//p' "$BUILD/CMakeCache.txt")
  FLAGS=$(sed -n 's/^CMAKE_CXX_FLAGS:[A-Z]*=//p' "$BUILD/CMakeCache.txt")
  cmake -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_COMPILER="$COMPILER" -D CMAKE_CXX_FLAGS="$FLAGS" \
    -D EXADG_BUILD="$BUILD" "$HERE" > cmake.log &&
    make -j3
  exit
fi

if [ "$1" = compare ]; then
  exec python3 "$HERE/compare.py" "$RESULTS" "$2" "$3"
fi

BUILD=$(cd "$1" && pwd) LABEL=$2 DEVICE=${3:-CPU}
shift; shift; shift
OUT=$RESULTS/$LABEL/$DEVICE
mkdir -p "$OUT"

wait_until_idle()
{
  for _ in $(seq 60); do
    pgrep -x "make|ninja|cc1plus|clang|clang\+\+|clang-20|ctest|mpirun" > /dev/null || return 0
    sleep 1
  done
  echo "Another program is running, stopped."
  exit 1
}

# run <variables> <program> <input> <output>
run()
{
  wait_until_idle
  sleep 1
  env $1 OMP_NUM_THREADS=1 timeout 200 mpirun --bind-to core -np "${RANKS:-16}" \
    "$BUILD/performance/$2" "$3" > "$4" 2>&1 < /dev/null || echo "FAILED, see $4"
}

while IFS='|' read -r NAME PROGRAM INPUT VARIABLES; do
  NAME=${NAME// /} PROGRAM=${PROGRAM// /} INPUT=${INPUT// /}
  [ -n "$NAME" ] || continue
  [ $# -eq 0 ] || [[ " $* " == *" $NAME "* ]] || continue

  sed "s/@DEVICE@/$DEVICE/" "$HERE/inputs/$INPUT.json" > "$OUT/$NAME.json"
  for i in $(seq "${REPEAT:-2}"); do
    run "$VARIABLES" "$PROGRAM" "$OUT/$NAME.json" "$OUT/$NAME.$i.log"
  done
  if [ "${PROFILE:-0}" = 1 ]; then
    run "$VARIABLES EXADG_PROFILE=1" "$PROGRAM" "$OUT/$NAME.json" "$OUT/$NAME.profile"
  fi
  python3 "$HERE/compare.py" "$RESULTS" "$LABEL/$DEVICE/$NAME"
done <<< "$CASES"
