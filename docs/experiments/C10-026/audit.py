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
    for row, phase in zip(steps, phases):
        k = key(row)
        assert k == key(phase) and int(row["step"]) == int(phase["step"]) == len(times[k])
        assert row["status"] == "ok" and 0 <= float(row["residual"]) < 1e-8
        ms = float(row["ms"])
        assert abs(ms - sum(float(phase[j]) for j in ("setup_ms", "numeric_ms", "solve_ms"))) < 1e-6
        times[k].append(ms)
    values = {}
    for row in runs:
        k = key(row)
        seq = times[k]
        assert row["exit_status"] == row["status"] == "ok" and len(seq) == updates + 1
        values[k] = (seq[0], sum(seq[1:]), sum(seq))
        for metric, value in zip(("first", "updates", "complete"), values[k]):
            assert abs(value - float(row[metric])) < 1e-6
    print(f"\n## {folder} · {len(runs)} successful runs · matrices tested = {cases}")
    if cases > 1:
        return
    print("\n| Baseline | HyperLU threads | First | Updates | Complete |")
    print("|---|---:|---:|---:|---:|")
    for solver in budgets:
        for t in budgets["hyperlu"]:
            b = min(budgets[solver]) if solver in ("klu", "hyperlu") else t
            if solver == "hyperlu" and b == t:
                continue
            ratios = [median(values["rajat26", solver, b, i][j] / values["rajat26", "hyperlu", t, i][j]
                             for i in range(1, trials + 1)) for j in range(3)]
            print(f"| {solver} {b}T | {t} | " + " | ".join(f"{v:.3f}×" for v in ratios) + " |")


print("# C10-026 · Baseline time divided by HyperLU time")
audit("release", 11, 10, 1, {"hyperlu": [4], "reference": [4]})
threads = [1, 2, 4]
audit("live", 3, 10, 1, {"hyperlu": threads, "reference": threads, "klu": [1], "cktso": threads})
audit("reg", 1, 1, 51, {"hyperlu": [4]})
