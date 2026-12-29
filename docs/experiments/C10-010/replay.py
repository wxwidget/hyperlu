"""Paired geometric means from per-matrix cumulative wall times."""
import csv
from pathlib import Path
from statistics import geometric_mean, median
import sys

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
rows = list(csv.DictReader((root/'paired.csv').open()))
names = sorted({r['matrix'] for r in rows})
assert len(names)==6 and len(rows)==564
assert all(0 <= float(r['residual']) < 1e-8 for r in rows)
print('max residual', max(float(r['residual']) for r in rows))
print('changes: refactor / refactor+solve / including first / median paired refactor')
for edits, steps in [(1,16),(32,8),(-1,3),(0,16)]:
    results=[]
    for name in names:
        times=[]
        nums=[]
        for arm in range(2):
            group=[r for r in rows if (r['matrix'],int(r['changes']),int(r['arm'])) == (name,edits,arm)]
            assert [int(r['step']) for r in group] == list(range(steps+1))
            num=[float(r['numeric_ms']) for r in group]
            both=[x+float(r['solve_ms']) for x,r in zip(num,group)]
            nums.append(num[1:])
            times.append((sum(num[1:]),sum(both[1:]),sum(both)))
        results.append([a/b for a,b in zip(*times)] + [median(a/b for a,b in zip(*nums))])
    print(edits, *(f'{geometric_mean(c):.4f} ({sum(x>1 for x in c)}/6)' for c in zip(*results)))

for folder, count, trials, refs in [('update-1',16,1,['reference','cktso']),
                                    ('update-32',8,2,['reference']), ('repeat',16,3,['reference'])]:
    data = list(csv.DictReader((root/folder/'runs.csv').open()))
    assert len(data) == len(names)*(1+len(refs))*trials
    assert all(r['status']==r['exit_status']=='ok' and int(r['completed_updates'])==count
               and 0<=float(r['max_residual'])<1e-8 for r in data)
    cases = {(r['matrix'],int(r['trial']),r['solver']):r for r in data}
    print(folder,'max residual',max(float(r['max_residual']) for r in data))
    for ref in refs:
        for col in ['first','updates','complete']:
            ratios = [median(float(cases[n,t,ref][col])/float(cases[n,t,'hyperlu'][col])
                             for t in range(1,trials+1)) for n in names]
            print(ref,col,round(geometric_mean(ratios),4),sum(x>1 for x in ratios),'/6')
