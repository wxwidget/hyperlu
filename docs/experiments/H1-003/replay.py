"""Summarize graph construction and paired Analyze independently."""
from collections import defaultdict
from csv import DictReader
import sys
from pathlib import Path
from statistics import median, geometric_mean

root = Path(__file__).parent
graphs = defaultdict(dict)
symmetric = {}
with (root / "graph.csv").open() as stream:
    for row in DictReader(stream):
        name = row["matrix"]
        symmetric[name] = int(row["symmetric"])
        graphs[name][int(row["trial"])] = float(row["baseline_us"]) / float(row["candidate_us"])
pairs = defaultdict(dict)
filename = sys.argv[1] if len(sys.argv) > 1 else "analyze.csv"
with (root / filename).open() as stream:
    for row in DictReader(stream):
        key = row["matrix"], int(row["trial"])
        mode = int(row["candidate"])
        if mode in pairs[key]:
            raise ValueError(key)
        pairs[key][mode] = row
if len(graphs) != 51 or set(pairs) != {(n,t) for n in graphs for t in range(3)}:
    raise ValueError("incomplete suite")
times = defaultdict(list)
for (name, trial), modes in pairs.items():
    old, new = modes[0], modes[1]
    if any(old[k] != new[k] for k in ("nnz", "flops", "signature")):
        raise ValueError((name, trial, "structure changed"))
    if set(graphs[name]) != set(range(9)):
        raise ValueError((name, "missing graph trials"))
    times[name].append(float(old["ms"]) / float(new["ms"]))
for group in ("dev", "heldout", "blind"):
    cases = [Path(line.split()[-1]).stem for line in (root / "inputs.sha256").read_text().splitlines()
             if line.split()[-1].startswith(group + "/")]
    print(group, len(cases), geometric_mean(median(times[n]) for n in cases))
for kind in (1, 0, None):
    cases = [n for n in graphs if kind is None or symmetric[n] == kind]
    print(kind, len(cases), geometric_mean(median(graphs[n].values()) for n in cases),
          geometric_mean(median(times[n]) for n in cases))

# Independent integration run. Timings here check stage completion only.
with (root / "full.csv").open() as stream:
    finished = set()
    for row in DictReader(stream):
        name = row["matrix"]
        if name in finished or row["status"] != "OK" or not 0 <= float(row["relative_residual"]) < 1e-8:
            raise ValueError(name)
        for stage in ("Analyze", "Factor1", "Refactor1", "Factor4", "Refactor4", "Solve"):
            if not float(row[stage]) > 0:
                raise ValueError((name, stage))
        finished.add(name)
    if finished != set(graphs):
        raise ValueError("integration coverage changed")
    print("Completed six stages:", len(finished))
