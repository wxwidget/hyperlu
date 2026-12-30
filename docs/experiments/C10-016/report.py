"""Audit C10-016 serial runs and summarize complete paired trials."""
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
names = ["hcircuit", "twotone", "scircuit", "transient", "ASIC_680k", "circuit5M_dc"]
solvers = ["hyperlu", "previous", "cktso", "klu"]
keys = ("first", "updates", "complete", "setup", "factor", "refactor", "solve")
results = {}
failures = []


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def key(row, folder):
    assert row["solver"] in ({"hyperlu", "klu", "cktso"} if folder == "main" else {"hyperlu"})
    assert row["threads"] == "1" and row["split"] == "circuits"
    solver = row["solver"]
    if folder == "main" and solver == "hyperlu":
        solver = "previous"
    return row["matrix"], solver, int(row["trial"])


for folder in ("main", "current"):
    path = root / folder
    steps = defaultdict(list)
    phases = defaultdict(list)
    for row in read(path / "steps.csv"):
        steps[key(row, folder)].append(row)
    for row in read(path / "phases.csv"):
        phases[key(row, folder)].append(row)
    for row in read(path / "runs.csv"):
        k = key(row, folder)
        assert k not in results
        results[k] = {}
        if row["first"]:
            first = steps[k][0]
            assert first["status"] == "ok" and 0 <= float(first["residual"]) < 1e-8
            results[k]["first"] = float(row["first"])
        if row["status"] != "ok":
            failures.append((*k, row["status"], row["max_residual"]))
            continue
        assert row["exit_status"] == "ok" and int(row["completed_updates"]) == 10
        assert abs(float(row["first"]) - float(steps[k][0]["ms"])) < 1e-6
        assert abs(float(row["updates"]) - sum(float(s["ms"]) for s in steps[k][1:])) < 1e-6
        assert [int(s["step"]) for s in steps[k]] == list(range(11))
        assert [int(s["step"]) for s in phases[k]] == list(range(11))
        for s, p in zip(steps[k], phases[k]):
            assert s["status"] == "ok" and 0 <= float(s["residual"]) < 1e-8
            total = sum(float(p[col]) for col in ("setup_ms", "numeric_ms", "solve_ms"))
            assert abs(total - float(s["ms"])) < 1e-6
        assert abs(sum(float(s["ms"]) for s in steps[k]) - float(row["complete"])) < 1e-6
        results[k].update(updates=float(row["updates"]), complete=float(row["complete"]),
                          setup=float(phases[k][0]["setup_ms"]), factor=float(phases[k][0]["numeric_ms"]),
                          refactor=sum(float(p["numeric_ms"]) for p in phases[k][1:]),
                          solve=sum(float(p["solve_ms"]) for p in phases[k]))

trials = range(1, 1 + max(k[2] for k in results))
assert set(results) == {(n, s, t) for n in names for s in solvers for t in trials}


def values(name, solver, metric):
    times = [results[name, solver, t].get(metric) for t in trials]
    return times if all(times) else []


def display(times):
    return f"{median(times):.2f}" if times else "—"


print("# C10-016 · Large circuit workloads\n")
print("Median milliseconds for the first solve plus ten updates. A dash indicates incomplete coverage.\n")
print("| Matrix | HyperLU | Previous | CKTSO | KLU | HyperLU first | HyperLU updates |")
print("|---|---:|---:|---:|---:|---:|---:|")
for name in names:
    cells = [display(values(name, s, "complete")) for s in solvers]
    cells += [display(values(name, "hyperlu", mode)) for mode in ("first", "updates")]
    print("|", name, "|", " | ".join(cells), "|")

print("\nSpeedup is baseline / HyperLU. Parentheses give valid pairs out of six.\n")
print("| Baseline | First | Updates | Complete | Setup | Factor | Refactor | Solve |")
print("|---|" + "---:|" * len(keys))
for solver in solvers[1:]:
    cells = []
    for metric in keys:
        ratios = []
        for name in names:
            base = values(name, solver, metric)
            new = values(name, "hyperlu", metric)
            if base and new:
                ratios.append(median(a / b for a, b in zip(base, new)))
        cells.append(f"{geometric_mean(ratios):.3f}× ({len(ratios)})" if ratios else "—")
    print("|", solver, "|", " | ".join(cells), "|")

print("\n## Per-case speedups\n")
print("| Matrix | Baseline | First | Ten updates | Complete |")
print("|---|---|---:|---:|---:|")
for name in names:
    for solver in ("cktso", "klu"):
        cells = []
        for metric in ("first", "updates", "complete"):
            base, new = values(name, solver, metric), values(name, "hyperlu", metric)
            cells.append(f"{median(a/b for a, b in zip(base, new)):.2f}×" if base and new else "—")
        print("|", name, "|", solver, "|", " | ".join(cells), "|")

print("\n## HyperLU time breakdown (ms)\n")
print("Setup includes initialization and Analyze. Solve includes all eleven solves. "
      "The medians of the components need not sum to the median total.\n")
print("| Matrix | Setup | First factor | Ten refactors | Eleven solves |")
print("|---|---:|---:|---:|---:|")
for name in names:
    print("|", name, "|", " | ".join(display(values(name, "hyperlu", k)) for k in keys[3:]), "|")

print("\n## Index maps and process memory\n")
print("| Matrix | Order | nnz | Previous maps MiB | Current maps MiB | Peak RSS MiB |")
print("|---|---:|---:|---:|---:|---:|")
maps = read(root / "current/maps.csv")
for name in names:
    rows = [r for r in maps if r["matrix"] == name]
    if not rows:
        continue
    r = rows[0]
    for record in rows:
        slots = int(record["main_slots"]) + int(record["off_slots"])
        assert int(record["previous_bytes"]) == 8 * slots and int(record["current_bytes"]) == 4 * slots
    print(f"| {name} | {r['n']} | {r['nnz']} | {int(r['previous_bytes'])/2**20:.2f} | "
          f"{int(r['current_bytes'])/2**20:.2f} | {max(int(x['peak_kib']) for x in rows)/1024:.2f} |")

print("\n## Coverage\n")
for solver in solvers:
    print(f"- {solver} {sum(bool(values(n, solver, 'complete')) for n in names)}/{len(names)}")
if failures:
    print("\n## Incomplete trials\n")
    for name, solver, trial, status, residual in failures:
        print(f"- {name} {solver} trial {trial} {status} {residual}".rstrip())
