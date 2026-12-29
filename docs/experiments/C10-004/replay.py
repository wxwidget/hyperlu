"""Rebuild the per-case table from the strict-LU trials and structural audit."""
import csv
from statistics import median, geometric_mean
from pathlib import Path
import sys

root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
with (root/'runs.csv').open() as f:
    trials=list(csv.DictReader(f))
with (root/'audit.csv').open() as f:
    audit={(r['matrix'],r['variant']):r for r in csv.DictReader(f)}
data={(r['matrix'],r['solver'],int(r['trial'])):r for r in trials}
assert len(trials)==len(data)==36 and len(audit)==12
assert all(r['status']=='ok' and r['completed_updates']=='4' and float(r['max_residual'])<1e-8 for r in trials)
print('|矩阵|超节点数变化|贡献块字节减少|补零上三角位置|更新倍率|全程倍率|')
print('|---|---:|---:|---:|---:|---:|')
ratios=[]
for name in sorted({r['matrix'] for r in trials}):
    a,b=(audit[name,v] for v in ('exact','relaxed'))
    assert int(a['padded_upper'])==0
    saved=1-int(b['cb_bytes'])/int(a['cb_bytes'])
    pairs=[(data[name,'reference',t],data[name,'hyperlu',t]) for t in range(1,4)]
    u,c=[median(float(x[key])/float(y[key]) for x,y in pairs) for key in ('updates','complete')]
    ratios.append((u,c))
    print(f"|{name}|{a['nodes']} → {b['nodes']}|{saved:.1%}|{b['padded_upper']}|{u:.4f}×|{c:.4f}×|")
print('|几何平均| | | |%.4f×|%.4f×|' % tuple(map(geometric_mean,zip(*ratios))))

# Each audit row corresponds to one initial factorization and one refactor.
flat=(root/'flat.log').read_text().splitlines()
assert len(flat)==24
for i,line in enumerate(flat):
    label,step,ms,error,status,rc=line.split(',')
    assert label=='STEP' and int(step)==i%2 and status=='ok' and rc=='0' and 0<=float(error)<1e-8
