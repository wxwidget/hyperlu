"""Recompute paired dev ratios from the archived benchmark, Python 3.9+."""
import csv
import sys
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

stages = ("Analyze", "Factor1", "Refactor1", "Factor4", "Refactor4", "Solve")
samples = defaultdict(dict)
archive = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("runs.csv")
with archive.open(newline="") as stream:
    for row in csv.DictReader(stream):
        key = row["matrix"], row["trial"]
        if row["solver"] in samples[key]:
            raise ValueError(f"duplicate measurement {key}")
        if row["status"] != "OK" or not 0 <= float(row["relative_residual"]) < 1e-8:
            raise ValueError(f"failed measurement {key}")
        samples[key][row["solver"]] = row

cases = sorted({name for name, trial in samples})
if len(cases) != 21 or set(samples) != {(n, t) for n in cases for t in "123"}:
    raise ValueError("expected 21 dev matrices with three trials each")
print("matrix", *stages)
ratios = []
for name in cases:
    trials = []
    for trial in "123":
        pair = samples[name, trial]
        if set(pair) != {"Previous", "HyperLU"}:
            raise ValueError(f"incomplete pair {name} {trial}")
        values = [float(pair["Previous"][s]) / float(pair["HyperLU"][s]) for s in stages]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f"invalid timing {name} {trial}")
        trials.append(values)
    result = list(map(median, zip(*trials)))
    print(name, *(f"{v:.4f}" for v in result))
    ratios.append(result)
print("GM", *(f"{geometric_mean(col):.4f}" for col in zip(*ratios)))
