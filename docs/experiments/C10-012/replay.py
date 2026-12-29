"""Recompute ratios from raw timings. Fail on missing runs or residual errors."""
import csv
from pathlib import Path
from statistics import geometric_mean
import sys

base = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
names = sorted(('G2_circuit','bcsstk18','nasasrb','torso2','wang4','wathen100'))


def read(path):
    with (base/path).open() as stream:
        return list(csv.DictReader(stream))


def report(label, pairs):
    print(label)
    for n, pair in zip(names,pairs):
        print(n, *(f'{v:.4f}' for v in pair))
    print('mean', *(f'{geometric_mean(col):.4f}x ({sum(x>1 for x in col)}/6)'
                     for col in zip(*pairs)))


rows = read('paired.csv')
assert len(rows)==408 and all(0 <= float(r['residual']) < 1e-12 for r in rows)
print('paired: refactor, updates, complete. Peak residual', max(float(r['residual']) for r in rows))
for edits,steps in [(1,16),(4,8),(32,3),(-1,3)]:
    pairs = []
    used = 0
    for name in names:
        times = []
        for arm in range(2):
            g = [r for r in rows if r['matrix']==name and int(r['changes'])==edits and int(r['arm'])==arm]
            assert [int(r['step']) for r in g]==list(range(steps+1))
            num = [float(r['numeric_ms']) for r in g]
            both = [x+float(r['solve_ms']) for x,r in zip(num,g)]
            times.append((sum(num[1:]),sum(both[1:]),sum(both)))
            if arm:
                used += sum(int(r['rank_used']) for r in g[1:])
        pairs.append([a/b for a,b in zip(*times)])
    report(f'{edits} changes, {used}/{steps*6} rank updates', pairs)

print('workflow: first, updates, complete')
for folder, steps, solvers, threads in [
        ('compare',16,['hyperlu','reference','cktso'],[1]),
        ('long',100,['hyperlu'],[1]),
        ('pool',8,['hyperlu'],[1,2,4]),
        ('hundred',100,['hyperlu','cktso'],[1])]:
    data = read(folder+'/runs.csv')
    detail = read(folder+'/steps.csv')
    assert len(data) == len(names)*len(solvers)*len(threads)
    assert len(detail)==len(data)*(steps+1)
    assert all(r['status']=='ok' and 0<=float(r['residual'])<1e-12 for r in detail)
    print(folder,'peak residual',max(float(r['max_residual']) for r in data))
    index = {}
    for r in data:
        assert r['status']==r['exit_status']=='ok' and int(r['completed_updates'])==steps
        key = (r['matrix'],r['solver'],int(r['threads']))
        matches = [s for s in detail if (s['matrix'],s['solver'],int(s['threads']))==key]
        assert [int(s['step']) for s in matches]==list(range(steps+1))
        times = [float(s['ms']) for s in matches]
        index[key] = (times[0],sum(times[1:]),sum(times))
        assert abs(sum(times)-float(r['complete']))<1e-5
    for solver in solvers:
        for t in threads:
            if solver=='hyperlu' and t==1:
                assert all((n,solver,t) in index for n in names)
                continue
            pairs = [[a/b for a,b in zip(index[n,solver,1],index[n,'hyperlu',t])] for n in names]
            report(f'{folder}: {solver} 1T / candidate {t}T',pairs)

# Prefixes share the same first solve. They are not independent trials.
from itertools import accumulate
prefix = {(n,s): list(accumulate(float(r['ms']) for r in detail
                                 if r['matrix']==n and r['solver']==s))
          for n in names for s in ('hyperlu','cktso')}
for t in (0,1,10,16,32,64,65,100):
    v = [prefix[n,'cktso'][t]/prefix[n,'hyperlu'][t] for n in names]
    print('prefix',t,round(geometric_mean(v),3),sum(x>=10 for x in v),'/6 at 10x')
