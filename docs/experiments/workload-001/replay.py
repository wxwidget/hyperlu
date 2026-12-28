"""Recompute saved workload ratios and Analyze share."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[2] / "benchmarks"))
from run_workload import FIELDS, summarize

pairs = defaultdict(dict)
with (root / "serial.csv").open() as stream:
    for row in csv.DictReader(stream):
        key = row["split"], row["matrix"], row["trial"]
        if row["arm"] in pairs[key]:
            raise ValueError(f"duplicate arm {key}")
        pairs[key][row["arm"]] = [row[k] for k in FIELDS]
groups = defaultdict(lambda: defaultdict(list))
for (split, name, _), arms in pairs.items():
    groups[split][name].append((arms["base"], arms["current"]))
expected = {"dev": 21, "heldout": 15, "blind": 15}
assert {name: len(group) for name, group in groups.items()} == expected
for split, group in groups.items():
    print(split)
    assert all(len(p) == 2 for p in group.values())
    summarize(group)
print("all")
summarize({name: trials for group in groups.values() for name, trials in group.items()})
valid = [arms["current"] for arms in pairs.values() if arms["current"][-1] == "0"]
print("Maximum relative residual", max(float(r[-2]) for r in valid))
print("Median Analyze share of first and total",
      *(median(float(r[2]) / float(r[k]) for r in valid) for k in (3, 5)))
