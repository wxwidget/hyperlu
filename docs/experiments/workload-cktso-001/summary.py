from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import geometric_mean

root = Path(__file__).resolve().parent
cases = defaultdict(dict)
with (root/'runs.csv').open() as stream:
    for row in csv.DictReader(stream):
        key = row['split'], row['matrix']
        solver = row['solver']
        if solver in cases[key]:
            raise ValueError((key, solver))
        cases[key][solver] = row

def valid(row, first):
    status, residual = ('first_status', 'first_residual') if first else ('status','max_residual')
    return (row[status] == '0' and 0 <= float(row[residual]) < 1e-8
            and (first or row['completed'] == '10'))

with (root/'summary.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['split','metric','cases','hyperlu_pass','cktso_pass','pairs',
                     'hyperlu_faster','geomean_speedup','hyperlu_sum_ms','cktso_sum_ms','sum_speedup'])
    for split in ('dev','heldout','blind','all'):
        group = [arms for (group_name,_),arms in cases.items()
                 if split in (group_name,'all')]
        for metric in ('first_ms','updates_ms','total_ms'):
            first = metric == 'first_ms'
            pass_count = [sum(valid(d[solver], first) for d in group if solver in d)
                          for solver in ('hyperlu','cktso')]
            pairs = []
            for arms in group:
                if len(arms) == 2 and all(valid(r, first) for r in arms.values()):
                    pair = [float(arms[s][metric]) for s in ('hyperlu','cktso')]
                    if all(t > 0 and isfinite(t) for t in pair):
                        pairs.append(pair)
            ratio = [c/h for h,c in pairs]
            hsum,csum = (sum(p[k] for p in pairs) for k in (0,1))
            row = [split,metric,len(group),*pass_count,len(pairs),sum(r>1 for r in ratio),
                   geometric_mean(ratio) if pairs else '',hsum,csum,csum/hsum if pairs else '']
            writer.writerow(row)
            print(*row)
print('Incomplete workloads:')
for key, arms in cases.items():
    for solver,row in arms.items():
        if not valid(row, False):
            print(*key,solver,row['first_status'],row['status'],row['completed'],row['max_residual'])
