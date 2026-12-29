"""Recompute paired speedups and check residuals including threaded smoke tests."""
import csv
from pathlib import Path
from statistics import geometric_mean, median

root = Path(__file__).parent

def load(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

rows = load("runs.csv")
parallel = load("parallel.csv")
storage = load("storage.csv")
assert len(rows)==36 and len(parallel)==12 and len(storage)==6
for group, steps in [(rows,4),(parallel,1)]:
    assert all(r["status"]=="ok" and int(r["completed_updates"])==steps and
               0<=float(r["max_residual"])<1e-8 for r in group)
times = {(r["matrix"],r["solver"],int(r["trial"])):r for r in rows}
ratios = []
print("|问题|旧栈 KiB|新栈 KiB|每次免复制 KiB|四次更新|首解加四次更新|")
print("|---|---:|---:|---:|---:|---:|")
for s in storage:
    name = s["matrix"]
    assert {r["threads"] for r in parallel if r["matrix"]==name}=={"2","4"}
    before,after,copy = [int(s[k])/1024 for k in ("old_stack","new_stack","copy_removed")]
    assert after<=before
    pairs = [(times[name,"reference",t],times[name,"hyperlu",t]) for t in (1,2,3)]
    u,c = [median(float(a[k])/float(b[k]) for a,b in pairs) for k in ("updates","complete")]
    ratios.append((u,c))
    print(f"|{name}|{before:.1f}|{after:.1f}|{copy:.1f}|{u:.3f}×|{c:.3f}×|")
print("|几何平均| | | |%.3f×|%.3f×|" % tuple(map(geometric_mean,zip(*ratios))))
