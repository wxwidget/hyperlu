"""Generate the 51-case summary from archived raw measurements."""
from pathlib import Path
import csv
import sys

base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent


def index(folder):
    with (base/folder/'runs.csv').open() as src:
        return {(r['split'],r['matrix'],r['solver']):r for r in csv.DictReader(src)}


def display(row):
    return f"{float(row['complete']):.3f}" if row['status']=='ok' else row['status']


data=index('full')
safe=index('guard')
revised=index('direct')
assert len(data)==153 and len(safe)==51
print('# C10-013 · 51 题首解与更新全程耗时（毫秒）')
print()
print('同机单线程。基准组为普通求解，保护组单独计入残差检查和必要的精化。'
      '倍率只用基准组共同成功题。residual 表示某一步未达到相对残差门槛。')
print()
print('| 数据集 | 矩阵 | 旧版 | 新版 | CKTSO | CKTSO / 新版 | 新版保护组 |')
print('|---|---|---:|---:|---:|---:|---:|')
for (split,n,s),r in data.items():
    if s!='hyperlu':
        continue
    r=revised[split,n,s]
    ref=data[split,n,'reference']
    c=data[split,n,'cktso']
    gain='—'
    if r['status']==c['status']=='ok':
        gain=f"{float(c['complete'])/float(r['complete']):.3f}×"
    print('|',split,'|',n,'|',display(ref),'|',display(r),'|',display(c),
          '|',gain,'|',display(safe[split,n,s]),'|')
