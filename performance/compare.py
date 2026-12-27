"""Extracts the wall times of the output of run.sh.

compare.py <results> <label>/<device>/<case>       times of one case (fastest run)
compare.py <results> <label before> <label after>  table with all cases
"""

import glob
import os
import re
import sys

ENTRY = re.compile(r"^( *)(\S.*?)\s+([0-9.]+e[+-][0-9]+) s\s+[0-9.]+ %")


def read(folder, case):
    """Times of the fastest run: {part: seconds}, where the parts are those of the timer tree."""
    best = None
    for name in glob.glob(os.path.join(folder, case + ".*.log")):
        times = {}
        parent = ""
        for line in open(name, errors="ignore"):
            match = ENTRY.match(line)
            if not match:
                continue
            depth, part = len(match[1]) // 2, match[2]
            if depth <= 1:
                parent = part
            key = part if depth <= 1 else parent + " / " + part
            times.setdefault(key, float(match[3]))
        # the first entry is the total time, the setup is not part of the comparison of the solvers
        if not times:
            continue
        total = next(iter(times.values()))
        times = {"Total": total, "Solver": total - times.get("Setup", 0.0), **times}
        if best is None or times["Solver"] < best["Solver"]:
            best = times
    return best


def main():
    results = sys.argv[1]
    if len(sys.argv) == 3:
        folder, case = os.path.split(sys.argv[2])
        times = read(os.path.join(results, folder), case)
        if times is None:
            print(f"{sys.argv[2]:40s} no result")
            return
        parts = [f"{k} {v:.3g}" for k, v in list(times.items())[3:] if v > 0.02 * times["Total"]]
        print(f"{sys.argv[2]:40s} solver {times['Solver']:6.2f} s, total {times['Total']:6.2f} s: "
              + ", ".join(parts))
        return

    before, after = sys.argv[2:4]
    print(f"{'case':28s} {'before':>8s} {'after':>8s}  speed-up")
    for device in ("CPU", "GPU"):
        for name in sorted(glob.glob(os.path.join(results, after, device, "*.json"))):
            case = os.path.basename(name)[:-5]
            old = read(os.path.join(results, before, device), case)
            new = read(os.path.join(results, after, device), case)
            if old is None or new is None:
                continue
            for part in new:
                if part in old and new[part] + old[part] > 0.1 * new["Total"] and part != "Total":
                    print(f"{device + ' ' + case if part == 'Solver' else '    ' + part:28.28s} "
                          f"{old[part]:7.2f}s {new[part]:7.2f}s  {old[part] / new[part]:6.2f}")


main()
