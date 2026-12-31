"""Check step and phase coverage, then take medians of paired time ratios."""
import csv
import sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent


def audit(folder, trials, updates, cases, budgets):
    def read(name):
        with (root / folder / (name + ".csv")).open() as stream:
            return list(csv.DictReader(stream))

    def key(r):
        return r["matrix"], r["solver"], int(r["threads"]), int(r["trial"])

    runs = read("runs")
    names = {r["matrix"] for r in runs}
    assert len(names) == cases and (cases > 1 or names == {"rajat26"})
    expected = {(m, s, t, i) for m in names for s in budgets for t in budgets[s]
                for i in range(1, trials + 1)}
    assert {key(r) for r in runs} == expected and len(runs) == len(expected)
    steps, phases = read("steps"), read("phases")
    assert len(steps) == len(phases) == len(runs) * (updates + 1)
    times = {k: [] for k in expected}
    parts = {k: [0.0, 0.0] for k in expected}
    for row, phase in zip(steps, phases):
        k = key(row)
        assert k == key(phase) and int(row["step"]) == int(phase["step"]) == len(times[k])
        assert row["status"] == "ok" and 0 <= float(row["residual"]) < 1e-8
        ms = float(row["ms"])
        assert abs(ms - sum(float(phase[j]) for j in ("setup_ms", "numeric_ms", "solve_ms"))) < 1e-6
        if times[k]:
            parts[k][0] += float(phase["numeric_ms"])
            parts[k][1] += float(phase["solve_ms"])
        times[k].append(ms)
    values = {}
    for row in runs:
        k = key(row)
        seq = times[k]
        assert row["exit_status"] == row["status"] == "ok" and len(seq) == updates + 1
        values[k] = (seq[0], sum(seq[1:]), sum(seq))
        for metric, value in zip(("first", "updates", "complete"), values[k]):
            assert abs(value - float(row[metric])) < 1e-6
        values[k] = (seq[0], *parts[k], sum(seq[1:]), sum(seq))
    print(f"\n## {folder} · {len(runs)} successful runs · matrices tested = {cases}")
    if cases > 1:
        return
    print("\n| Baseline | HyperLU threads | First | Refactor | Solve | Updates | Complete |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for solver in budgets:
        for t in budgets["hyperlu"]:
            b = min(budgets[solver]) if solver in ("klu", "hyperlu") else t
            if solver == "hyperlu" and b == t:
                continue
            ratios = [median(values["rajat26", solver, b, i][j] / values["rajat26", "hyperlu", t, i][j]
                             for i in range(1, trials + 1)) for j in range(5)]
            print(f"| {solver} {b}T | {t} | " + " | ".join(f"{v:.3f}×" for v in ratios) + " |")


print("# C10-027 · Baseline time divided by HyperLU time")
audit("release", 11, 30, 1, {"hyperlu": [4], "reference": [4]})
threads = [1, 2, 4]
audit("live", 7, 30, 1, {"hyperlu": threads, "reference": threads, "klu": [1], "cktso": threads})
audit("reg", 1, 1, 51, {"hyperlu": [4]})

# Report shorter horizons without changing the measured update sequence.
with (root / "live/steps.csv").open() as stream:
    steps = list(csv.DictReader(stream))
print("\n## KLU 1T / HyperLU · first solve plus N updates\n")
print("| Requested threads | N=0 | N=1 | N=10 | N=30 |")
print("|---:|---:|---:|---:|---:|")
for t in threads:
    row = []
    for horizon in (0, 1, 10, 30):
        totals = {}
        for r in steps:
            if int(r["step"]) <= horizon:
                k = r["solver"], int(r["threads"]), int(r["trial"])
                totals[k] = totals.get(k, 0) + float(r["ms"])
        row.append(median(totals["klu", 1, i] / totals["hyperlu", t, i] for i in range(1, 8)))
    print(f"| {t} | " + " | ".join(f"{v:.3f}×" for v in row) + " |")
