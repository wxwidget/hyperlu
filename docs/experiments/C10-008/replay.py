"""Compare equal workloads. Compute each matrix ratio before averaging."""
import csv
from pathlib import Path
from statistics import geometric_mean
import sys

path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("runs.csv")
with path.open() as f:
    records = list(csv.DictReader(f))
assert all(0 <= float(r["residual"]) < 1e-8 for r in records)
names = sorted({r["matrix"] for r in records})
steps = max(int(r["step"]) for r in records)
assert len(names)==6 and steps>0


def times(name, count, mode):
    seq = [r for r in records if r["matrix"]==name and int(r["changes"])==count]
    assert [int(r["step"]) for r in seq]==list(range(steps+1))
    def total(rows, solve):
        return sum(float(r[mode+"_ms"])+(float(r[mode+"_solve_ms"]) if solve else 0)
                   for r in rows)
    return total(seq[1:],False),total(seq[1:],True),total(seq,True)


print("|每步修改位置|重分解|更新含求解|首解加全部更新|全程胜场|")
print("|---|---:|---:|---:|---:|")
for count in (1,32,-1):
    ratios = []
    for name in names:
        a,b = [times(name,count,v) for v in ("full","local")]
        ratios.append([x/y for x,y in zip(a,b)])
    print(f"|{count if count>0 else '全量'}|"+
          "".join(f"{geometric_mean(c):.3f}×|" for c in zip(*ratios))+
          f"{sum(x[2]>1 for x in ratios)}/6|")
    if count==1:
        single=ratios
print("\n|单点更新|重分解|更新含求解|首解加全部更新|")
print("|---|---:|---:|---:|")
for name,row in zip(names,single):
    print(f"|{name}|"+"".join(f"{x:.3f}×|" for x in row))

with (path.parent/"long/runs.csv").open() as f:
    runs = list(csv.DictReader(f))
indexed = {(r["matrix"],r["solver"]):r for r in runs}
assert len(indexed)==len(runs)==18
assert all(r["status"]=="ok" and int(r["completed_updates"])==20
           and 0<=float(r["max_residual"])<1e-8 for r in runs)
print("\n|二十步单点更新基线|首解|更新含求解|全程|全程胜场|")
print("|---|---:|---:|---:|---:|")
for key,label in [("reference","HyperLU 全量"),("cktso","CKTSO")]:
    pairs = [(indexed[n,key],indexed[n,"hyperlu"]) for n in names]
    ratios = [[float(a[k])/float(b[k]) for a,b in pairs] for k in ("first","updates","complete")]
    print(f"|{label}|"+"".join(f"{geometric_mean(xs):.3f}×|" for xs in ratios)
          +f"{sum(x>1 for x in ratios[2])}/6|")
