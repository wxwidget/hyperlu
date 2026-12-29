"""Compare actual measured prefixes, including refactor fallback latency."""
import csv
import json
from pathlib import Path
from statistics import geometric_mean, median
import sys

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
labels = {"reference":"严格 LU", "hyperlu":"预测修正"}
print("| 任务 | HyperLU | 完成 H / C | 配对 | CKTSO 合计 ms | HyperLU 合计 ms | 几何平均 | 胜 | ≥10× |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|")
for folder in ("cold","reuse"):
    path = root/folder
    cfg = json.loads((path/"config.json").read_text())
    n = cfg["updates"]
    trials = range(1,cfg["trials"]+1)
    cases = set()
    times = {}
    with (path/"steps.csv").open() as f:
        for r in csv.DictReader(f):
            case = (r["split"],r["matrix"])
            cases.add(case)
            key = (case,r["solver"],int(r["trial"]),int(r["step"]))
            if key in times:
                raise ValueError(key)
            if r["status"]=="ok" and 0<=float(r["residual"])<cfg["residual"]:
                times[key] = float(r["ms"])
    with (path/"runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    cases = {(r["split"],r["matrix"]) for r in rows}
    ok = {(r["split"],r["matrix"],r["solver"],int(r["trial"])) for r in rows if r["status"]=="ok"}
    assert len(rows)==len(cases)*len(cfg["solvers"])*len(trials)
    windows = [("独立首解",0,0)] if not n else [
        (f"首解 + {k} 次",0,k) for k in sorted({1,min(3,n),min(5,n),n})]+[(f"仅 {n} 次更新",1,n)]
    for title,start,end in windows:
        def elapsed(case,solver):
            return [sum(times[case,solver,t,i] for i in range(start,end+1)) for t in trials
                    if (end<n or (*case,solver,t) in ok) and all((case,solver,t,i) in times for i in range(end+1))]
        def solved(solver):
            return {c for c in cases if len(elapsed(c,solver))==len(trials)}
        base = solved("cktso")
        for solver in (["reference","hyperlu"] if n else ["hyperlu"]):
            valid = solved(solver)
            pairs = sorted(valid & base)
            if not pairs:
                print(f"| {title} | {labels[solver] if n else '严格 LU'} | {len(valid)} / {len(base)} | 0 | — | — | — | — | — |")
                continue
            ratios = [median(a/b for a,b in zip(elapsed(c,"cktso"),elapsed(c,solver))) for c in pairs]
            a,b = [sum(median(elapsed(c,s)) for c in pairs) for s in ("cktso",solver)]
            print(f"| {title} | {labels[solver] if n else '严格 LU'} | {len(valid)} / {len(base)} | {len(pairs)} | {a:.1f} | {b:.1f} | {geometric_mean(ratios):.3f}× | {sum(x>1 for x in ratios)} | {sum(x>=10 for x in ratios)} |")
