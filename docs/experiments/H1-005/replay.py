import csv
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

pairs = defaultdict(dict)
with Path(__file__).with_name("runs.csv").open() as stream:
    for trial, matrix, arm, ms, *structure in csv.reader(stream):
        arms = pairs[matrix, int(trial)]
        if arm in arms or float(ms) <= 0:
            raise ValueError((matrix, trial, arm))
        arms[arm] = (float(ms), structure)

ratios = defaultdict(list)
changed = set()
for (matrix, trial), arms in pairs.items():
    old, new = arms["base"], arms["candidate"]
    if old[1] != new[1]:
        changed.add(matrix)
    ratios[matrix].append(old[0] / new[0])
assert len(ratios) == 21 and all(len(v) == 3 for v in ratios.values())
print("Matrices", len(ratios), "pairs", len(pairs), "changed", sorted(changed))
print("Analyze geometric mean", geometric_mean(median(v) for v in ratios.values()))
