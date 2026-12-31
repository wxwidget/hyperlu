"""Audit each solve and aggregate same-matrix, same-trial ratios."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import geometric_mean, median
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
cases = ("hcircuit", "transient", "rajat26", "rajat29")
metrics = ("first", "refactor", "solve", "updates", "complete")


def read(folder, name):
    with (root / folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def key(row):
    assert row["threads"] == "1"
    return row["matrix"], row["solver"], int(row["trial"])


def load(folder, trials, updates):
    steps, phases, runs = defaultdict(list), defaultdict(list), {}
    for row in read(folder, "steps"):
        steps[key(row)].append(row)
    for row in read(folder, "phases"):
        phases[key(row)].append(row)
    for row in read(folder, "runs"):
        k = key(row)
        assert k not in runs
        runs[k] = None
        if row["status"] != "ok":
            print(f"- {folder} {k} {row['status']} {row['max_residual']}".rstrip())
            continue
        assert row["exit_status"] == "ok" and int(row["completed_updates"]) == updates
        for rows in (steps[k], phases[k]):
            assert [int(v["step"]) for v in rows] == list(range(updates + 1))
        for step, phase in zip(steps[k], phases[k]):
            assert step["status"] == "ok" and 0 <= float(step["residual"]) < 1e-8
            total = sum(float(phase[j]) for j in ("setup_ms", "numeric_ms", "solve_ms"))
            assert abs(total - float(step["ms"])) < 1e-6
        first = float(steps[k][0]["ms"])
        reuse = sum(float(v["ms"]) for v in steps[k][1:])
        for field, value in (("first", first), ("updates", reuse), ("complete", first + reuse)):
            assert abs(value - float(row[field])) < 1e-6
        runs[k] = (first, sum(float(v["numeric_ms"]) for v in phases[k][1:]),
                   sum(float(v["solve_ms"]) for v in phases[k][1:]), reuse, first + reuse)
    names = cases if folder not in ("reg", "prefix-pairs", "full-pairs") else {k[0] for k in runs}
    solvers = ["reference", "hyperlu"]
    if folder == "external":
        solvers = ["hyperlu", "klu", "cktso"]
    if folder == "live":
        solvers.extend(["klu", "cktso"])
    assert set(runs) == {(n, s, t + 1) for n in names for s in solvers for t in range(trials)}
    for s in solvers:
        count = sum(all(runs[n, s, t+1] for t in range(trials)) for n in names)
        print(f"- {folder} {s} {count}/{len(names)}")
    return runs


def compare(title, batches, baseline="reference"):
    print(f"\n## {title}\n")
    print("| Matrix | Pairs | " + " | ".join(metrics) + " |")
    print("|---|---:|" + "---:|" * len(metrics))
    scores = []
    for name in cases:
        pairs = [(v, d[n, "hyperlu", i]) for d in batches
                 for (n, s, i), v in d.items() if n == name and s == baseline]
        if not all(a and b for a, b in pairs):
            print(f"| {name} | — |" + " — |" * len(metrics))
            continue
        ratios = [median(a[j] / b[j] for a, b in pairs) for j in range(len(metrics))]
        scores.append(ratios)
        print(f"| {name} | {len(pairs)} | " + " | ".join(f"{v:.3f}×" for v in ratios) + " |")
    if scores:
        print(f"| Geomean ({len(scores)}) | | " +
              " | ".join(f"{geometric_mean(v):.3f}×" for v in zip(*scores)) + " |")


print("# C10-020 · Baseline time / HyperLU time\n")
a = load("paired", 3, 10)
b = load("live", 1, 10)
c = load("retest", 3, 10)
d = load("long", 1, 100)
compare("Seven paired trials vs d0dc06b, ten updates", [a, b, c])
compare("One paired trial vs d0dc06b, 100 updates", [d])
compare("First external run vs reference, one trial, ten updates", [b])
print("\n## Additional trials\n")
external = load("external", 2, 10)
for s in ("cktso", "klu"):
    compare(f"External runs vs {s}, three trials, ten updates", [b, external], s)
print("\n## Regression · one update\n")
reg = load("reg", 1, 1)
for split, count in (("dev", 21), ("heldout", 15), ("blind", 15)):
    names = {r["matrix"] for r in read("reg", "runs") if r["split"] == split}
    assert len(names) == count
    lost = [n for n in names if reg[n, "reference", 1] and not reg[n, "hyperlu", 1]]
    passed = sum(bool(reg[n, "hyperlu", 1]) for n in names)
    print(f"- {split} {passed}/{count}, lost {sorted(lost)}")
print("\n## rajat26 · ablations, seven pairs each\n")
cases = ("rajat26",)
for mode, label in (("full", "AMO2 on the full block"), ("prefix", "waves without interleaving")):
    compare(f"Compared with {label}", [load(mode + "-pairs", 7, 10)])
