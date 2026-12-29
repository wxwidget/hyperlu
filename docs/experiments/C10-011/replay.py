"""Report mean phase shares and geometric means of paired cumulative ratios."""
import csv
from pathlib import Path
from statistics import geometric_mean, mean
import sys

base = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent


def read(file):
    with (base/file).open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 312
    assert all(0 <= float(r['residual']) < 1e-8 for r in rows)
    print(file, 'peak residual', max(float(r['residual']) for r in rows))
    return rows


def metrics(rows, name, count, steps):
    times = []
    for arm in range(2):
        group = [r for r in rows if r['matrix']==name and int(r['changes'])==count
                 and int(r['arm'])==arm]
        assert [int(r['step']) for r in group] == list(range(steps+1))

        def total(key):
            return sum(float(r.get(key,0)) for r in group[1:])

        ref = total('numeric_ms') + total('prep_ms')
        update = ref + total('solve_ms')
        full = update + float(group[0]['numeric_ms']) + float(group[0]['solve_ms'])
        times.append((ref, update, full))
        if not arm:
            mark = total('mark_ms')
            gather = total('gather_ms')
            shares = [100*mark/ref, 100*mark/update, 100*gather/update,
                      update/(update-mark-gather), full/(full-mark-gather)]
    return shares + [x/y for x,y in zip(*times)]


def summary(label, results):
    print(label, *(f'{(mean if i<3 else geometric_mean)(col):.4f}'
                   for i,col in enumerate(zip(*results))))


for layout in ('runs','csc'):
    runs = [read(layout+suffix+'.csv') for suffix in ('','2')]
    names = sorted({r['matrix'] for r in runs[0]})
    assert len(names)==6
    for count, steps in [(1,16),(32,8)]:
        print(count,'mark/ref %, mark/update %, gather/update %, ideal update, ideal total, ref, update, total')
        rounds = [[metrics(rows,n,count,steps) for n in names] for rows in runs]
        for name, pair in zip(names,zip(*rounds)):
            summary(name,pair)
        summary('first',rounds[0])
        summary('reverse',rounds[1])
        summary('both',rounds[0]+rounds[1])
        print('wins on both runs', *(sum(a[j]>1 and b[j]>1 for a,b in zip(*rounds))
                                     for j in (5,6,7)))
