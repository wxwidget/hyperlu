"""Plot common-pair speedup distributions on a shared log scale."""
from math import log2, floor, ceil
from statistics import geometric_mean
from replay import Batch, LU, X, LABEL, ROOT

b = Batch("full")
groups = {"全部":b.names, **b.groups["category"]}
data = {label: [b.ratios(names, a) for a in (LU, X)] for label,names in groups.items()}
values = [v for arms in data.values() for row in arms for v in row.values()]
low = min(-1, floor(log2(min(values))))
high = max(4, ceil(log2(max(values))))
height = 156 + 78*len(data)
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" viewBox="0 0 960 {height}">',
       '<rect width="100%" height="100%" rx="16" fill="#f5f8fc"/>',
       '<g font-family="Arial, Noto Sans CJK SC, sans-serif" fill="#182b46">']


def text(x,y,string,size=14,weight=400,align="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{string}</text>')


def pos(v):
    return 184+635*(log2(v)-low)/(high-low)


text(25,37,"相对 CKTSO 的端到端速度比",23,700)
text(25,66,"单线程  /  首次求解 + 10 次更新  /  对数轴  /  每个点对应一个完整配对，竖杠标记几何平均值")
text(930,92,"几何平均",13,600,"end")
colors = ["#2262bf","#00806c"]
for i,arm in enumerate((LU,X)):
    svg.append(f'<circle cx="{610+i*128}" cy="29" r="6" fill="{colors[i]}"/>')
    text(625+i*128,34,LABEL[arm],15,600)
for tick in [2**p for p in range(low,high+1) if p!=3]+[10]:
    x = pos(tick)
    color = "#c44c25" if tick==10 else "#526378" if tick==1 else "#d7e0ec"
    svg.append(f'<path d="M{x},102 V{height-40}" stroke="{color}" stroke-dasharray="4 3"/>')
    text(x,92,f"{tick:g}×",13,600,"middle")
for j,(label,arms) in enumerate(data.items()):
    y = 126+j*78
    text(25,y+5,label,16,600)
    text(25,y+27,f"{len(arms[0])} / {len(arms[1])} 对",13)
    for a,row in enumerate(arms):
        center = y+a*23
        color = colors[a]
        for name,v in row.items():
            svg.append(f'<circle cx="{pos(v)}" cy="{center}" r="4.5" fill="{color}" fill-opacity=".48"><title>{name} {v:.3f}×</title></circle>')
        avg = geometric_mean(row.values())
        svg.append(f'<path d="M{pos(avg)},{center-9} v18" stroke="{color}" stroke-width="4"/>')
        text(930,center+5,f"{avg:.3f}×",15,600,"end")
text(25,height-17,"1× 左侧为 CKTSO 更快。橙线为 10× 目标。未通过完整序列的样本不画点，成功率另表列出。",13)
(ROOT / "speedup.svg").write_text("\n".join(svg+["</g></svg>"])+"\n")
