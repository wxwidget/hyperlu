"""Recompute C10-021 paired ratios and reject incomplete or inaccurate runs."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def audit(folder, trials, updates, count, threads, solvers):
    def key(row):
        return row["matrix"], row["solver"], int(row["threads"]), int(row["trial"])

    steps = defaultdict(list)
    for row in read(folder + "/steps.csv"):
        assert row["status"] == "ok" and 0 <= float(row["residual"]) < 1e-8
        times = steps[key(row)]
        assert int(row["step"]) == len(times)
        times.append(float(row["ms"]))
    runs = {}
    for row in read(folder + "/runs.csv"):
        k = key(row)
        assert k not in runs and row["status"] == row["exit_status"] == "ok"
        assert int(row["completed_updates"]) == updates
        times = steps[k]
        assert len(times) == updates + 1
        runs[k] = (times[0], sum(times[1:]), sum(times))
        for metric, ms in zip(("first", "updates", "complete"), runs[k]):
            assert abs(float(row[metric]) - ms) < 1e-6
    cases = sorted({k[0] for k in runs})
    assert len(cases) == count
    assert set(steps) == set(runs) == {
        (m, s, t, i) for m in cases for s in solvers
        for t in ([1] if s == "klu" else threads) for i in range(1, trials + 1)}
    print(f"\n## {folder} · {len(runs)} successful runs on {count} matrices")
    if len(solvers) == 1:
        return
    print()
    print("| Baseline | HyperLU threads | Matrix | First | Updates | Complete |")
    print("|---|---:|---|---:|---:|---:|")
    for solver in solvers[1:]:
        for t in threads:
            values = []
            b = 1 if solver == "klu" else t
            for m in cases:
                row = [median(runs[m, solver, b, i][j] / runs[m, "hyperlu", t, i][j]
                              for i in range(1, trials + 1)) for j in range(3)]
                values.append(row)
                if folder == "paired":
                    print(f"| {solver} {b}T | {t} | {m} | " +
                          " | ".join(f"{v:.3f}×" for v in row) + " |")
            print(f"| {solver} {b}T | {t} | Geomean | " +
                  " | ".join(f"{geometric_mean(v):.3f}×" for v in zip(*values)) + " |")


print("# C10-021 · Baseline time divided by HyperLU time")
audit("paired", 3, 10, 3, [2, 4], ["hyperlu", "reference"])
audit("live", 1, 10, 4, [1, 2, 4], ["hyperlu", "reference", "cktso", "klu"])
audit("reg", 1, 1, 51, [2], ["hyperlu"])
