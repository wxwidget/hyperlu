"""Validate archived timings and report geometric means on common successes."""
from pathlib import Path
from statistics import geometric_mean
import csv
import sys

base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent


def read(name):
    with (base/name).open() as f:
        return list(csv.DictReader(f))


def times(folder):
    data=read(folder+'/runs.csv')
    steps=read(folder+'/steps.csv')
    index={}
    for r in data:
        key=r['split'],r['matrix'],r['solver']
        assert key not in index and r['threads']=='1' and r['trial']=='1'
        index[key]=r
        if r['status']!='ok':
            print('failure',*key,r['status'],r['max_residual'])
            continue
        raw=[x for x in steps if (x['split'],x['matrix'],x['solver'])==key]
        assert [int(x['step']) for x in raw]==list(range(int(r['completed_updates'])+1))
        assert all(x['status']=='ok' and 0<=float(x['residual'])<1e-12 for x in raw)
        assert abs(sum(float(x['ms']) for x in raw)-float(r['complete']))<1e-5
    return index


def ratio(values):
    return f'{geometric_mean(values):.4f}x ({sum(x>1 for x in values)}/{len(values)})'


runs=times('full')
final=times('direct')
assert len(final)==51 and set(final)=={k for k in runs if k[2]=='hyperlu'}
print('initial pilot successes',sum(r['status']=='ok' for k,r in runs.items() if k[2]=='hyperlu'))
runs.update(final)
solvers=['hyperlu','reference','cktso']
assert len(runs)==51*3
print('coverage: hyperlu/previous/cktso. Paired: first, updates, complete, >=10x')
for split,size in [('dev',21),('heldout',15),('blind',15),('all',51)]:
    names=sorted({(d,n) for d,n,s in runs if d==split or split=='all'})
    assert len(names)==size
    ok={s:{k for k in names if runs[k+(s,)]['status']=='ok'} for s in solvers}
    print(split, [len(ok[s]) for s in solvers], '/',size)
    for ref in solvers[1:]:
        common=sorted(ok['hyperlu'] & ok[ref])
        pairs=[(runs[k+(ref,)],runs[k+('hyperlu',)]) for k in common]
        assert all(a['completed_updates']==b['completed_updates'] for a,b in pairs)
        scores=[[float(a[col])/float(b[col]) for a,b in pairs]
                for col in ['first','updates','complete']]
        print(ref, *map(ratio,scores),sum(x>=10 for x in scores[-1]))
        if split=='all' and ref=='cktso':
            print('first alone exceeds 10x budget',
                  sum(float(b['first'])>float(a['complete'])/10 for a,b in pairs))
            print('slowest ratios',sorted(zip(scores[-1],common))[:4])
if (base/'retry/runs.csv').exists():
    retried=times('retry')
    assert {n for d,n,s in retried}=={n for (d,n,s),r in runs.items()
                                      if r['status']!='ok' and s=='hyperlu'}
    for (_,n,_),r in retried.items():
        print('refined',n,r['status'],r['complete'],r['max_residual'])

for suffix in ['', '2', '3']:
    print('paired trial', suffix or '1')
    rows=read(f'devices{suffix}.csv')
    assert len(rows)==288 and all(0<=float(r['residual'])<1e-12 for r in rows)
    print('stamp study: refactor, solve, combined. Peak residual',max(float(r['residual']) for r in rows))
    matrices=sorted({r['matrix'] for r in rows})
    assert len(matrices)==6
    for count in [1,2,4]:
        results=[]
        ranks=[]
        for name in matrices:
            durations=[]
            for arm in [0,1]:
                g=[r for r in rows if r['matrix']==name and int(r['devices'])==count
                   and int(r['candidate'])==arm]
                assert [int(r['step']) for r in g]==[k for k in range(24) if 1<<(k%3)==count]
                if arm:
                    ranks.extend(int(r['ranks']) for r in g)
                ref=sum(float(r['refactor_ms']) for r in g)
                solve=sum(float(r['solve_ms']) for r in g)
                durations.append((ref,solve,ref+solve))
            results.append([x/y for x,y in zip(*durations)])
        print(count, 'devices',ranks.count(count),'/48 at requested rank',
              *(ratio(col) for col in zip(*results)))

    solves=read(f'solves{suffix}.csv')
    assert len(solves)==192 and all(0<=float(r['residual'])<1e-12 for r in solves)
    speed=[]
    for name in matrices:
        times_ms=[]
        for arm in [0,1]:
            g=[r for r in solves if r['matrix']==name and int(r['candidate'])==arm]
            assert [int(r['step']) for r in g]==list(range(16))
            times_ms.append(sum(float(r['ms']) for r in g))
        speed.append(times_ms[0]/times_ms[1])
        print(name,'solve',round(speed[-1],4))
    print('isolated solve',ratio(speed))

guard=times('guard')
assert guard.keys() == final.keys()
for split in ['dev','heldout','blind','all']:
    selected=[(d,n) for d,n,s in guard if split in (d,'all')]
    valid=[(d,n) for d,n in selected if guard[d,n,'hyperlu']['status']=='ok']
    valid.sort()
    both=[(runs[d,n,'cktso'],guard[d,n,'hyperlu']) for d,n in valid if runs[d,n,'cktso']['status']=='ok']
    print('guarded', split,len(valid),'/',len(selected),'CKTSO / guarded',
          *(ratio([float(a[c])/float(b[c]) for a,b in both]) for c in ['first','updates','complete']))
    if split=='all':
        print('guarded at least 10x',sum(float(a['complete'])>=10*float(b['complete']) for a,b in both))
        print('peak accepted residual',max(float(r['max_residual']) for r in guard.values() if r['status']=='ok'))
