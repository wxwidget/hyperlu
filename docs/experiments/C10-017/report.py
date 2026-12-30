"""Check every paired timing, retain failures, and report within-trial ratios."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import geometric_mean, median
import sys

base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
groups = {
    "paired": ["hcircuit", "twotone", "scircuit", "transient", "ASIC_680k", "circuit5M_dc"],
    "holdout": ["ASIC_100k", "ASIC_320ks", "rajat26", "rajat29"],
}
groups["live"] = groups["holdout"]
groups["large-results"] = ["G2_circuit", "torso2", "bcircuit", "apache1", "lung2", "poisson3Db"]
groups["main"] = groups["paired"]


def read(folder, name):
    with (base / folder / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def key(row):
    assert row["threads"] == "1"
    return row["matrix"], row["solver"], int(row["trial"])


def load(folder, names, solvers, trials):
    steps = defaultdict(list)
    phases = defaultdict(list)
    for row in read(folder, "steps"):
        steps[key(row)].append(row)
    for row in read(folder, "phases"):
        phases[key(row)].append(row)
    runs = {}
    for row in read(folder, "runs"):
        k = key(row)
        assert k not in runs
        runs[k] = {}
        if row["status"] != "ok":
            print(f"- Incomplete {k[0]} {k[1]} trial {k[2]} {row['status']} {row['max_residual']}".rstrip())
            continue
        assert row["completed_updates"] == "10" and row["exit_status"] == "ok"
        assert [int(v["step"]) for v in steps[k]] == list(range(11))
        assert [int(v["step"]) for v in phases[k]] == list(range(11))
        for step, phase in zip(steps[k], phases[k]):
            assert step["status"] == "ok" and 0 <= float(step["residual"]) < 1e-8
            ms = sum(float(phase[c]) for c in ("setup_ms", "numeric_ms", "solve_ms"))
            assert abs(ms - float(step["ms"])) < 1e-6
        first = float(steps[k][0]["ms"])
        updates = sum(float(v["ms"]) for v in steps[k][1:])
        for col, value in (("first", first), ("updates", updates), ("complete", first+updates)):
            assert abs(value - float(row[col])) < 1e-6
        runs[k] = dict(first=first, updates=updates, complete=first+updates,
                       setup=float(phases[k][0]["setup_ms"]))
    assert set(runs) == {(name, s, t) for name in names for s in solvers for t in trials}
    return runs


def display(values):
    return f"{median(values):.2f}" if values else "—"


print("# C10-017 · Measured times and speedups")
for folder, names in groups.items():
    trials = range(1, 4 if folder in ("paired", "holdout") else 2)
    solvers = ["hyperlu", "cktso", "klu"] if folder in ("live", "main") else ["hyperlu", "reference"]
    print(f"\n## {folder} · {len(trials)} trial(s)\n")
    data = load(folder, names, solvers, trials)
    for s in solvers:
        solved = sum(all(data[n, s, t] for t in trials) for n in names)
        print(f"- {s} {solved}/{len(names)}")
    print("\n| Matrix | Baseline | Baseline ms | HyperLU ms | Setup | First | Ten updates | Total |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for s in solvers[1:]:
        ratios = []
        for n in names:
            arms = [[data[n, solver, t] for t in trials] for solver in (s, "hyperlu")]
            times = [display([v["complete"] for v in arm]) if all(arm) else "—" for arm in arms]
            cells = ["—"]*4
            if all(map(all, arms)):
                scores = [median(a[k]/b[k] for a,b in zip(*arms))
                          for k in ("setup", "first", "updates", "complete")]
                ratios.append(scores)
                cells = [f"{x:.3f}×" for x in scores]
            print("| " + " | ".join([n, s, *times, *cells]) + " |")
        if ratios:
            print(f"| Geomean ({len(ratios)}) | {s} | | | " +
                  " | ".join(f"{geometric_mean(v):.3f}×" for v in zip(*ratios)) + " |")

print("\n## Baseline Analyze probe (ms)\n")
print("| Matrix | Matching + scaling | SCC | Block order | Whole order | Symbolic + plan |")
print("|---|---:|---:|---:|---:|---:|")
for name in groups["paired"]:
    totals = defaultdict(float)
    with (base / "trace" / (name+".log")).open() as stream:
        events = [(row[1],float(row[2])) for row in csv.reader(stream) if row[0] == "TIME"]
    for (stage, t), (_, end) in zip(events,events[1:]):
        totals[stage] += 1000*(end-t)
    if totals["schur"]:
        print(f"| {name} | nested Schur | — | — | — | — |")
        continue
    vals = [totals[k] for k in ("match","scc","block_order","order")]
    vals.append(totals["symbolic"] + totals["plan"])
    print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")

print("\n## First factor storage · outside timed runs\n")
print("| Matrix | Previous method | Current method | Previous entries | Current entries | Change |")
print("|---|---:|---:|---:|---:|---:|")
with (base / "fill.csv").open() as stream:
    entries = {}
    for row in csv.DictReader(stream):
        k = row["matrix"], row["version"]
        assert k not in entries
        entries[k] = (row["method"], int(row["factor_entries"]))
for name in groups["paired"] + groups["holdout"]:
    old, before = entries[name, "previous"]
    new, after = entries[name, "current"]
    change = f"{100*(after/before-1):+.3f}%" if before and after else "—"
    print(f"| {name} | {old} | {new} | {before} | {after} | {change} |")

print("\n## Ten updates by phase · one trial, ms\n")
print("| Matrix | Solver | Refactor | Solve | Refactor share |")
print("|---|---|---:|---:|---:|")
for folder in ("main", "live"):
    phases = defaultdict(list)
    for phase in read(folder, "phases"):
        if int(phase["step"]) > 0:
            phases[key(phase)].append(phase)
    for name in groups[folder]:
        for solver in ("hyperlu", "cktso", "klu"):
            rows = phases[name, solver, 1]
            if len(rows) != 10:
                print(f"| {name} | {solver} | — | — | — |")
                continue
            numeric = sum(float(v["numeric_ms"]) for v in rows)
            solve = sum(float(v["solve_ms"]) for v in rows)
            print(f"| {name} | {solver} | {numeric:.2f} | {solve:.2f} | "
                  f"{100*numeric/(numeric+solve):.1f}% |")
