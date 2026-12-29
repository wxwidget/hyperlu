"""Recompute geometric means of paired times, rejecting incomplete runs."""
import csv
from pathlib import Path
from statistics import geometric_mean, mean
import sys

base = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent


def read(path):
    with (base / path).open() as src:
        return list(csv.DictReader(src))


def report(label, ratios):
    print(label, " ".join(f"{geometric_mean(col):.4f}x ({sum(x>1 for x in col)}/6)"
                          for col in zip(*ratios)))


rows = read("runs.csv")
names = sorted({r["matrix"] for r in rows})
assert len(names) == 6 and len(rows) == 414
print("peak residual", max(float(r["residual"]) for r in rows))
print("paired: refactor, updates with solve, first through last")
for edits, steps in [(1,4), (32,12), (-1,4)]:
    ratios = [[], []]
    work = []
    for name in names:
        times, visited = [], []
        for arm in range(3):
            group = [r for r in rows if r["matrix"] == name and
                     int(r["changes"]) == edits and int(r["arm"]) == arm]
            assert [int(r["step"]) for r in group] == list(range(steps+1))
            assert all(0 <= float(r["residual"]) < 1e-8 for r in group)
            num = [float(r["numeric_ms"]) for r in group]
            both = [x + float(r["solve_ms"]) for x,r in zip(num, group)]
            times.append((sum(num[1:]), sum(both[1:]), sum(both)))
            visited.append(mean(float(r["work_fraction"]) for r in group[1:]))
        work.append(visited)
        for i in [0,1]:
            ratios[i].append([x/y for x,y in zip(times[i], times[2])])
        if edits == 32:
            print(name, round(int(group[0]["cache_bytes"])/2**20,2),
                  *(round(x,3) for x in visited[1:] + ratios[1][-1]))
    print(edits, "estimated work", *map(mean, zip(*work)))
    for label, values in zip(["full","coarse"], ratios):
        report(label, values)

print("workflow: first, updates with solve, first through last")
for folder, steps, threads in [("long",12,[1]), ("parallel",1,[2,4]), ("pinned",24,[1])]:
    runs = read(folder+"/runs.csv")
    solvers = ["hyperlu","reference"] + (["cktso"] if threads == [1] else [])
    assert len(runs) == 6*len(threads)*len(solvers)
    index = {}
    for r in runs:
        assert r["status"] == r["exit_status"] == "ok" and int(r["completed_updates"]) == steps
        assert 0 <= float(r["max_residual"]) < 1e-8
        index[r["matrix"],int(r["threads"]),r["solver"]] = [
            float(r[k]) for k in ("first","updates","complete")]
    print(folder, "peak residual", max(float(r["max_residual"]) for r in runs))
    for t in threads:
        for solver in solvers[1:]:
            pairs = [[x/y for x,y in zip(index[n,t,solver],index[n,t,"hyperlu"])] for n in names]
            if t == 1:
                report(folder+" "+solver, pairs)
