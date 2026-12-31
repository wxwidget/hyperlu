"""Recompute C10-024 paired ratios and reject incomplete or inaccurate runs."""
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
    phases = defaultdict(list)
    for row in read(folder + "/phases.csv"):
        phases[key(row)].append(row)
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
        phase = phases[k]
        assert len(phase) == len(times)
        for i, row in enumerate(phase):
            assert int(row["step"]) == i
            assert abs(sum(float(row[j]) for j in ("setup_ms", "numeric_ms", "solve_ms")) - times[i]) < 1e-6
        parts = tuple(sum(float(v[j]) for v in phase[1:]) for j in ("numeric_ms", "solve_ms"))
        runs[k] = (times[0], *parts, sum(times[1:]), sum(times))
    assert set(phases) == set(runs)
    cases = sorted({k[0] for k in runs})
    assert len(cases) == count
    assert set(steps) == set(runs) == {
        (m, s, t, i) for m in cases for s in solvers
        for t in ([1] if s == "klu" else threads) for i in range(1, trials + 1)}
    print(f"\n## {folder} · {len(runs)} successful runs on {count} matrices")
    if len(solvers) == 1:
        return
    print()
    print("| Baseline | HyperLU threads | Matrix | First | Refactor | Solve | Updates | Complete |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for solver in solvers[1:]:
        for t in threads:
            values = []
            b = 1 if solver == "klu" else t
            for m in cases:
                row = [median(runs[m, solver, b, i][j] / runs[m, "hyperlu", t, i][j]
                              for i in range(1, trials + 1)) for j in range(5)]
                values.append(row)
                if folder == "release" or solver == "klu":
                    print(f"| {solver} {b}T | {t} | {m} | " +
                          " | ".join(f"{v:.3f}×" for v in row) + " |")
            print(f"| {solver} {b}T | {t} | Geomean | " +
                  " | ".join(f"{geometric_mean(v):.3f}×" for v in zip(*values)) + " |")


print("# C10-024 · Baseline time divided by HyperLU time")
audit("release", 3, 10, 4, [4], ["hyperlu", "reference"])
audit("live", 2, 10, 4, [4], ["hyperlu", "reference", "cktso", "klu"])
audit("reg", 1, 1, 51, [4], ["hyperlu"])

print("\n## First solve · median ms from two external trials\n")
print("| Matrix | Solver | Setup and analyze | Factor | Solve |")
print("|---|---|---:|---:|---:|")
first = defaultdict(list)
for r in read("live/phases.csv"):
    if int(r["step"]) == 0 and r["solver"] != "cktso":
        first[r["matrix"],r["solver"]].append(tuple(float(r[k]) for k in ("setup_ms","numeric_ms","solve_ms")))
for (name, solver), rows in sorted(first.items()):
    assert len(rows) == 2
    print(f"| {name} | {solver} | " + " | ".join(f"{median(col):.2f}" for col in zip(*rows)) + " |")

audit("scale", 2, 10, 4, [1, 2, 4], ["hyperlu", "klu"])
print("\n## HyperLU one thread divided by HyperLU parallel time\n")
print("| Threads | First | Updates | Complete |")
print("|---:|---:|---:|---:|")
records = {(r["matrix"],int(r["threads"]),r["trial"]): r for r in read("scale/runs.csv")
           if r["solver"] == "hyperlu"}
for t in (2,4):
    speed = []
    for metric in ("first","updates","complete"):
        ratios = defaultdict(list)
        for (name, threads, trial), row in records.items():
            if threads == t:
                ratios[name].append(float(records[name,1,trial][metric])/float(row[metric]))
        speed.append(geometric_mean(median(values) for values in ratios.values()))
    print(f"| {t} | " + " | ".join(f"{v:.3f}×" for v in speed) + " |")
