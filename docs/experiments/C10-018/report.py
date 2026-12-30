"""Recompute paired ratios and check the phase and residual ledgers."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import geometric_mean, median
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
with (root / "profile.csv").open() as f:
    routes = {name: route for name, route, *_ in csv.reader(f)}
assert len(routes) == 10
affected = [n for n in routes if routes[n] in ("mf", "extended")]
assert len(affected) == 4
metrics = ("setup", "first", "refactor", "solve", "updates", "complete")


def read(group, filename):
    with (root / group / (filename + ".csv")).open() as f:
        return list(csv.DictReader(f))


def key(r):
    return r["matrix"], r["solver"], int(r["threads"]), int(r["trial"])


def load(group, names, trials, solvers=("hyperlu", "reference"), threads=(1,), updates=10):
    phases, steps = defaultdict(list), defaultdict(list)
    for r in read(group, "phases"):
        phases[key(r)].append(r)
    for r in read(group, "steps"):
        steps[key(r)].append(r)
    data = {}
    for r in read(group, "runs"):
        k = key(r)
        assert k not in data
        data[k] = None
        if r["status"] != "ok":
            print(f"- {group} {k} {r['status']} {r['max_residual']}".rstrip())
            continue
        assert r["exit_status"] == "ok" and int(r["completed_updates"]) == updates
        for rows in (steps[k], phases[k]):
            assert [int(x["step"]) for x in rows] == list(range(updates + 1))
        for a, b in zip(steps[k], phases[k]):
            assert a["status"] == "ok" and 0 <= float(a["residual"]) < 1e-8
            ms = sum(float(b[c]) for c in ("setup_ms", "numeric_ms", "solve_ms"))
            assert abs(ms - float(a["ms"])) < 1e-6
        first = float(steps[k][0]["ms"])
        reuse = sum(float(v["ms"]) for v in steps[k][1:])
        for c, ms in (("first", first), ("updates", reuse), ("complete", first + reuse)):
            assert abs(float(r[c]) - ms) < 1e-6
        data[k] = [float(phases[k][0]["setup_ms"]), first,
                   sum(float(v["numeric_ms"]) for v in phases[k][1:]),
                   sum(float(v["solve_ms"]) for v in phases[k][1:]), reuse, first + reuse]
    assert set(data) == {(n, s, t, i+1) for n in names for s in solvers
                         for t in threads for i in range(trials)}
    for s in solvers:
        for t in threads:
            solved = sum(all(data[n, s, t, i+1] for i in range(trials)) for n in names)
            print(f"- {group} {s} {t}T {solved}/{len(names)}")
    return data


def compare(title, names, batches, baseline="reference"):
    print(f"\n## {title}\n")
    print("| Matrix | Pairs | " + " | ".join(metrics) + " |")
    print("|---|---:|" + "---:|" * len(metrics))
    scores = []
    for n in names:
        pairs = [(v, data[n, "hyperlu", 1, i]) for data in batches
                 for (name, s, t, i), v in data.items() if name == n and s == baseline and t == 1]
        assert pairs
        if not all(a and b for a, b in pairs):
            print(f"| {n} | — |" + " — |" * len(metrics))
            continue
        values = [median(a[j] / b[j] for a, b in pairs) for j in range(len(metrics))]
        scores.append(values)
        print(f"| {n} | {len(pairs)} | " + " | ".join(f"{x:.3f}×" for x in values) + " |")
    if scores:
        print(f"| Geomean ({len(scores)}) | | " +
              " | ".join(f"{geometric_mean(v):.3f}×" for v in zip(*scores)) + " |")


print("# C10-018 · Baseline time / HyperLU time\n")
pilot = load("pair", [n for n in routes if routes[n] == "mf"], 3)
extended = load("epair", [n for n in routes if routes[n] == "extended"], 3)
compare("Kernel screening", affected, [pilot, extended])
print("\n## Coverage and failures\n")
live = load("live", routes, 1, ("hyperlu", "reference", "cktso", "klu"))
load("smp", affected, 1, ("hyperlu",), (2, 4), 2)
clean = load("clean", affected, 3)
compare("Clean builds vs 2ced57f", affected, [clean])
compare("All seven pairs vs 2ced57f, mixed link layouts", affected, [pilot, extended, live, clean])
for solver in ("reference", "cktso", "klu"):
    compare(f"Ten circuits vs {solver}, one trial", routes, [live], solver)

print("\n## Regression coverage, one changed matrix per case\n")
rows = read("regression", "runs")
suite = {r["matrix"] for r in rows}
assert len(suite) == 51
reg = load("regression", suite, 1, updates=1)
for split, count in (("dev", 21), ("heldout", 15), ("blind", 15)):
    cases = {r["matrix"] for r in rows if r["split"] == split}
    assert len(cases) == count
    passed = {s: {n for n in cases if reg[n, s, 1, 1]} for s in ("reference", "hyperlu")}
    lost = passed["reference"] - passed["hyperlu"]
    print(f"- {split} reference {len(passed['reference'])}/{count}, "
          f"HyperLU {len(passed['hyperlu'])}/{count}, lost {sorted(lost)}")

print("\n## Extra first-solve check\n")
extra = load("recheck", ["ASIC_320ks"], 7)
compare("ASIC_320ks independent retest vs 2ced57f", ["ASIC_320ks"], [extra])
