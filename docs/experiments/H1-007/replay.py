"""Verify raw steps, compare paired wall times and display important losses."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median
import sys


def replay(folder):
    import json
    cfg = json.loads((folder / "config.json").read_text())
    split = Path(cfg["lists"][0]).stem
    trials = cfg["trials"]
    expected = {Path(line.split()[1]).stem for line in
                (Path(__file__).parent.parent / "H1-003/inputs.sha256").read_text().splitlines()
                if line.split()[1].startswith(split + "/")}
    if folder.name == "retest":
        expected = set("1138_bus 685_bus add20 add32 memplus nos5 scircuit wathen100 bcsstk18 torso2 qc2534".split())

    def read(name):
        with (folder / name).open() as stream:
            yield from csv.DictReader(stream)

    def key(row):
        return row["matrix"], row["solver"], int(row["trial"])

    steps = defaultdict(list)
    for row in read("steps.csv"):
        steps[key(row)].append(row)
    times = {}
    first = {}
    names = set()
    for row in read("runs.csv"):
        k = key(row)
        if k in times or row["threads"] != "1" or row["split"] != split:
            raise ValueError(k)
        names.add(k[0])
        times[k] = None
        first[k] = float(row["first"]) if row["first"] else None
        if row["status"] != "ok":
            print("failed", k, row["status"], row["completed_updates"])
            continue
        series = steps[k]
        if ([int(r["step"]) for r in series] != list(range(11))
                or not all(0 <= float(r["residual"]) < 1e-8 and r["status"] == "ok"
                           and float(r["ms"]) > 0 for r in series)):
            raise ValueError(k)
        ms = [float(r["ms"]) for r in series]
        times[k] = (ms[0], sum(ms[1:]), sum(ms))
        for field, value in zip(("first", "updates", "complete"), times[k]):
            if abs(float(row[field])-value) > 1e-6:
                raise ValueError((k, field))
    if names != expected or len(times) != 2 * len(expected) * trials:
        raise ValueError("incomplete input set")
    pairs = {}
    cold = []
    for name in sorted(names):
        old, new = ([times[name, arm, t] for t in range(1, trials+1)]
                    for arm in ("reference", "hyperlu"))
        starts = [(first[name, "reference", t], first[name, "hyperlu", t])
                  for t in range(1, trials+1)]
        if all(a and b for a, b in starts):
            cold.append(median(a/b for a,b in starts))
        if not all(old + new):
            continue
        ratios = [median(a[i]/b[i] for a, b in zip(old, new)) for i in range(3)]
        print(name, *(f"{x:.3f}" for x in ratios))
        pairs[name] = ratios
    print("valid", len(pairs), "wins", sum(r[2]>1 for r in pairs.values()),
          "at least 2x", sum(r[2]>=2 for r in pairs.values()))
    if cold:
        print("first", len(cold), f"{geometric_mean(cold):.4f}")
    if pairs:
        for i, label in ((1, "updates"), (2, "T10")):
            print(label, f"{geometric_mean(row[i] for row in pairs.values()):.4f}")
    return [row[2] for row in pairs.values()]


if __name__ == "__main__":
    if sys.argv[1:] == ["--solution-all"]:
        totals = []
        for name in ("solution", "heldout", "blind"):
            totals.extend(replay(Path(__file__).parent / name))
        print("solution-only", len(totals), f"{geometric_mean(totals):.4f}")
    else:
        replay(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "direct")
