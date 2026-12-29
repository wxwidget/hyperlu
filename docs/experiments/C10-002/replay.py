"""Recompute paired ratios from raw times. Fail closed on incomplete runs."""
import csv
from pathlib import Path
from statistics import geometric_mean, median
import sys

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent

def read(path):
    with (root/path).open() as f:
        return list(csv.DictReader(f))

profile = read("profile.csv")
cases = list(dict.fromkeys(r["matrix"] for r in profile))
assert len(cases)==21 and len(profile)==63
for field in "matching order_btf plan analyze_other factor solve".split():
    print(field, round(100*median(median(float(r[field])/float(r["total"])
          for r in profile if r["matrix"]==name) for name in cases),2))
print("leaf %",100*sum(float(r['leaf_bytes']) for r in profile)/sum(float(r['cb_bytes']) for r in profile))
for experiment in ("batch","ilu","target","check"):
    rows = read(experiment+"/runs.csv")
    names = cases if experiment!="target" else ["crystm02"]
    trials = 1 if experiment=="check" else 3
    refs = ["reference"] if experiment in ("batch","ilu") else ["reference","cktso"]
    times = {(r["matrix"],r["solver"],int(r["trial"])):r for r in rows}
    assert len(times)==len(rows)==len(names)*trials*(1+len(refs))
    assert all(r["status"]=="ok" and r["threads"]=="1" and int(r["completed_updates"])==10
               and float(r["max_residual"])<1e-8 for r in rows)
    steps = read(experiment+"/steps.csv")
    assert len(steps)==11*len(times)
    seen=set()
    for r in steps:
        key=(r["matrix"],r["solver"],int(r["trial"]))
        step=int(r["step"])
        assert key in times and 0<=step<=10 and (key,step) not in seen
        assert r["status"]=="ok" and 0<=float(r["residual"])<1e-8
        seen.add((key,step))
    for ref in refs:
        ratios = []
        for name in names:
            pair = [(times[name,ref,t],times[name,"hyperlu",t]) for t in range(1,trials+1)]
            ratios.append([median(float(a[key])/float(b[key]) for a,b in pair)
                           for key in ("first","updates","complete")])
            print(experiment,ref,name,*[round(v,4) for v in ratios[-1]])
        print(experiment,ref,"GM",*[round(geometric_mean(col),6) for col in zip(*ratios)],
              "wins",sum(row[2]>1 for row in ratios))
