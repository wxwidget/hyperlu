"""Recompute paired speedups. Reject missing, duplicate, or inaccurate solves."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("steps.csv")
samples = defaultdict(dict)
peak = defaultdict(float)
with path.open() as src:
    for row in csv.DictReader(src):
        n, r, trial, t = (int(row[k]) for k in ("cells", "shells", "trial", "step"))
        solver = row["solver"]
        time, res = float(row["us"]), float(row["residual"])
        assert int(row["rc"]) == 0 and 0 <= res < 1e-12 and 0 < time < math.inf
        key = (n, r, trial, solver)
        assert t not in samples[key]
        samples[key][t] = time
        peak[solver] = max(peak[solver], res)

trials = 1 + max(k[2] for k in samples)
updates = max(max(values) for values in samples.values())
assert updates > 0 and len(samples) == 18 * trials
print("# Particle diffusion and exchange · CKTSO / HyperLU\n")
print(f"{trials} trials, {updates} updates per trial. Maximum relative residuals "
      f"were {peak['cktso']:.3g} for CKTSO and {peak['particle']:.3g} for HyperLU.\n")
print("| Cells | Shells | Unknowns | CKTSO reuse µs/step | HyperLU reuse µs/step | First | Reuse | Total |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|")
scores = []
for n in (32, 128, 512):
    for r in (8, 16, 32):
        pairs = []
        for trial in range(trials):
            times = []
            for solver in ("cktso", "particle"):
                v = samples[n, r, trial, solver]
                assert set(v) == set(range(updates + 1))
                times.append((v[0], sum(v[i] for i in range(1, updates+1)), sum(v.values())))
            pairs.append([a/b for a, b in zip(*times)] + [v[1]/updates for v in times])
        first, reuse, total, ck, hl = map(median, zip(*pairs))
        scores.append((first, reuse, total))
        print(f"| {n} | {r} | {n*(r+1)} | {ck:.3f} | {hl:.3f} | "
              f"{first:.2f}× | {reuse:.2f}× | {total:.2f}× |")
print("| Geomean | | | | | " + " | ".join(f"{geometric_mean(v):.2f}×" for v in zip(*scores)) + " |")
