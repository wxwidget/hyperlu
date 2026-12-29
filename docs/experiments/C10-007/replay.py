"""Recompute the serial timing table and verify coverage of the threaded checks."""
import csv
from pathlib import Path
from statistics import geometric_mean, median
import sys

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent


def read(path):
    with (root/path).open() as f:
        return list(csv.DictReader(f))


def paired(path):
    raw = read(path)
    data = {(r["matrix"], int(r["step"]), r["variant"]): r for r in raw}
    assert len(data) == len(raw) == 120
    assert all(0 <= float(r["residual"]) < 1e-8 for r in raw)
    ratios = {}
    for name in sorted({r["matrix"] for r in raw}):
        samples = []
        for step in range(1,11):
            old, new = [data[name,step,v] for v in ("old","fused")]
            assert int(old["pass"]) == (step+1)%2 and int(new["pass"]) == step%2
            samples.append(float(old["wall_ms"])/float(new["wall_ms"]))
        ratios[name] = median(samples)
    return ratios


def runs(path, count, updates):
    rows = read(path)
    assert len(rows) == count
    assert all(r["status"]=="ok" and int(r["completed_updates"])==updates
               and 0 <= float(r["max_residual"]) < 1e-8 for r in rows)
    return rows


if (root/"pilot").exists():
    for arm in ("defer","rows","upper","combined"):
        print(arm, round(geometric_mean(paired("pilot/"+arm+".csv").values()),5))
single = paired("paired.csv")
times = {(r["matrix"],r["solver"],int(r["trial"])):r for r in runs("pair/runs.csv",36,4)}
parallel = runs("parallel/runs.csv",12,1)
assert len(times)==36 and len(single)==6
print("|矩阵|纯重分解|四次更新含求解|首解加四次更新|")
print("|---|---:|---:|---:|")
all_ratios = []
for name, api in single.items():
    assert {r["threads"] for r in parallel if r["matrix"]==name} == {"2","4"}
    pairs = [(times[name,"reference",t],times[name,"hyperlu",t]) for t in (1,2,3)]
    ratios = [api]+[median(float(a[k])/float(b[k]) for a,b in pairs)
                    for k in ("updates","complete")]
    all_ratios.append(ratios)
    print(f"|{name}|"+"".join(f"{x:.4f}×|" for x in ratios))
print("|几何平均|"+"".join(f"{geometric_mean(xs):.4f}×|" for xs in zip(*all_ratios)))
