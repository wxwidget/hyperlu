"""Recompute the internal comparison and CKTSO ratios from recorded runs."""
import csv
from pathlib import Path
from statistics import geometric_mean, median
import sys

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent


def read(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def runs(directory, count, updates):
    rows = read(directory + "/runs.csv")
    assert len(rows) == count
    assert all(r["status"] == "ok" and int(r["completed_updates"]) == updates
               and 0 <= float(r["max_residual"]) < 1e-8 for r in rows)
    return rows


parallel = runs("parallel", 12, 1)
mf = runs("fused-pair", 36, 4)
profile = read("profile.csv")
names = sorted({r["matrix"] for r in mf})
assert len(names) == 6
same = {(r["matrix"], int(r["step"]), r["variant"]): r for r in read("paired.csv")}
assert len(same) == 120 and all(0 <= float(r["residual"]) < 1e-8 for r in same.values())
separate = {(r["matrix"], int(r["trial"]), r["variant"], int(r["step"])): float(r["refactor_ms"])
            for r in read("split.csv")}
assert len(separate) == 144
timing = {(r["matrix"], int(r["trial"]), r["solver"]): r for r in mf}
print("|矩阵|旧版矩阵乘占比|同进程重分解|分进程重分解|四次更新含求解|首解加四次更新|")
print("|---|---:|---:|---:|---:|---:|")
ratios = []
for name in names:
    assert {r["threads"] for r in parallel if r["matrix"] == name} == {"2", "4"}
    share = median((float(r["inner_gemm"])+float(r["final_gemm"]))/float(r["refactor"])
                   for r in profile if r["matrix"] == name)
    adjacent = []
    for i in range(1, 11):
        a, b = same[name,i,"old"], same[name,i,"fused"]
        assert int(a["pass"]) == (i+1)%2 and int(b["pass"]) == i%2
        adjacent.append(float(a["wall_ms"])/float(b["wall_ms"]))
    api, update, complete = [], [], []
    for trial in (1, 2, 3):
        left, right = (sum(separate[name,trial,v,i] for i in range(1,5)) for v in ("old","fused"))
        api.append(left/right)
        ref, new = timing[name,trial,"reference"], timing[name,trial,"hyperlu"]
        update.append(float(ref["updates"])/float(new["updates"]))
        complete.append(float(ref["complete"])/float(new["complete"]))
    row = [median(x) for x in (adjacent,api,update,complete)]
    print(f"|{name}|{share:.1%}|" + "".join(f"{x:.3f}×|" for x in row))
    ratios.append(row)
print("|几何平均| |" + "".join(f"{geometric_mean(col):.3f}×|" for col in zip(*ratios)))

dev = runs("dev", 42, 10)
times = {(r["matrix"], r["solver"]): r for r in dev}
assert len(times) == 42
pairs = [(r, times[r["matrix"],"hyperlu"]) for r in dev if r["solver"] == "cktso"]
assert len(pairs) == 21
print("\n|dev 单线程|CKTSO 合计 ms|HyperLU 合计 ms|几何平均|胜场|")
print("|---|---:|---:|---:|---:|")
for key, label in [("first","首解"),("updates","十次更新含求解"),("complete","全程")]:
    old, new = zip(*[(float(a[key]),float(b[key])) for a,b in pairs])
    speeds = [a/b for a,b in zip(old,new)]
    print(f"|{label}|{sum(old):.1f}|{sum(new):.1f}|{geometric_mean(speeds):.3f}×|{sum(x>1 for x in speeds)}/21|")
