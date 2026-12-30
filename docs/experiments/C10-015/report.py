"""Validate complete paired trajectories and reproduce the DFN summary."""
import csv
import math
from pathlib import Path
from statistics import geometric_mean, median
import sys

base = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent

def read(name):
    with (base/name).open() as stream:
        rows = [{k:float(v) for k,v in r.items()} for r in csv.DictReader(stream)]
    assert all(math.isfinite(v) for row in rows for v in row.values())
    return rows

data, audit = read("steps.csv"), read("audit.csv")
trials = int(max(row["trial"] for row in data))+1
assert len(data)==216*trials and len(audit)==216
for row in data + audit:
    assert 0<=row["state_inf"]<1e-9 and 0<=row["full_inf"]<1e-10
for row in audit:
    assert all(0<=row[k]<1e-12 for k in ("projected_rel","ck_rel","raw_defect_inf","rhs_drift_inf"))
for row in data:
    assert 0<=row["balance"]<1e-10 and row["hyper_us"]>0 and row["ck_us"]>0
    assert row["hyper_newton"]==row["ck_newton"] and 1<=row["hyper_newton"]<=12
    assert row["unknowns"]==row["cells"]*(7+2*row["shells"])

print("# Isothermal DFN · CKTSO / HyperLU\n")
print(f"{trials} paired runs per grid, 24 steps per run. Both completed {len(data):,} steps "
      f"and {int(sum(r['hyper_newton'] for r in data)):,} Newton updates. "
      "Total includes setup. Warm excludes the first step. Kernel is a separate diagnostic.\n")
print("| Cells per electrode | Radial nodes | Unknowns | CKTSO ms | HyperLU ms | Total | Warm | Kernel |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|")
scores=[]
for n in (8,16,32):
    for r in (12,24,48):
        group=[v for v in data if (v['cells'],v['shells'])==(n,r)]
        probe=[v for v in audit if (v['cells'],v['shells'])==(n,r)]
        assert [v["step"] for v in probe]==list(range(24))
        kernel=sum(v['ck_kernel_us'] for v in probe)/sum(v['hyper_kernel_us'] for v in probe)
        runs=[]
        for i in range(trials):
            seq=[v for v in group if v["trial"]==i]
            assert [v["step"] for v in seq]==list(range(24))
            assert all(v["hyper_newton"]==p["newton"] for v,p in zip(seq,probe))
            ck,hl=(sum(v[k] for v in seq) for k in ("ck_us","hyper_us"))
            warm=(ck-seq[0]["ck_us"])/(hl-seq[0]["hyper_us"])
            runs.append((ck/1000,hl/1000,ck/hl,warm))
        ck,hl,total,warm=map(median,zip(*runs))
        scores.append((total,warm,kernel))
        print(f"| {n} | {r} | {int(group[0]['unknowns'])} | {ck:.4f} | {hl:.4f} | "
              f"{total:.2f}× | {warm:.2f}× | {kernel:.2f}× |")
print("| Geomean | | | | | "+" | ".join(f"{geometric_mean(v):.2f}×" for v in zip(*scores))+" |")
print("\nMaximum errors across steps\n")
for table,keys in [(data,['state_inf','full_inf','balance']),
                   (audit,['projected_rel','ck_rel','raw_defect_inf','rhs_drift_inf','raw_rel'])]:
    for k in keys:
        print(f"- `{k}` {max(row[k] for row in table):.5g}")
