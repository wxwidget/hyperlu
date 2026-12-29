"""Build the offline speedup calculator from the full single-thread ledger."""
from replay import Batch, ROOT, read
import json

batch = Batch("full")
data = []
for c in read(ROOT/"cases.csv"):
    name = c["matrix"]
    arms = {}
    for a in ("reference","hyperlu","cktso"):
        run = batch.rows[name,a,1,1]
        arms[a] = [float(run[k]) if run[k] else None for k in ("first","updates","complete")]
        arms[a].append(run["status"])
    data.append([name,c["split"],c["category"],arms])
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>HyperLU · 10× 时间预算</title>
<style>
*{box-sizing:border-box}body{background:#f3f6fb;color:#132947;font:15px/1.65 system-ui,sans-serif;margin:auto;padding:4vw;max-width:1150px}
h1{font-size:clamp(23px,4vw,38px);margin:0}small{color:#43618b;letter-spacing:.12em;font-weight:bold}
main,section{background:white;border:1px solid #dee6ee;border-radius:14px;padding:20px;margin:18px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px}
b{font-size:27px;display:block;color:#006e60}select,button{display:block;width:100%;font:inherit;padding:6px;background:white;color:inherit;border:1px solid #bbc9db;border-radius:8px}
input{accent-color:#156dc4;width:100%}output{color:#12569e;font-weight:bold}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #e3ebf3;padding:8px}td:first-child,th:first-child{text-align:left}
th{position:sticky;top:0;background:#ecf3fb}tr:hover{background:#f7f9fd}.hit{color:#007059;font-weight:bold}.miss{color:#af4119}
button{background:#163966;color:white;cursor:pointer}p{margin:9px 0}section{overflow:auto;max-height:58vh}
</style>
<small>HYPERLU &nbsp; / &nbsp; C10-001</small>
<h1>距离 CKTSO 的 10× 还差多少？</h1>
<p>单线程 · 51 个矩阵 · 首次求解与 10 次更新 · 单轮。时间为毫秒。所有倍率均以 CKTSO 时间为分子。</p>
<main>
<div class="grid">
<label>HyperLU 路径<select id="arm"><option value="hyperlu">预测修正 · 只求解</option><option value="reference">直接 LU · 更新因子</option></select></label>
<label>分组<select id="split"><option value="">全部</option></select></label>
<label>类别<select id="cat"><option value="">全部</option></select></label>
</div>
<p id="coverage"></p>
<div class="grid"><div>实测几何平均<b id="observed"></b></div><div>达到 10× 所需整体提速<b id="need"></b></div><div>模拟几何平均<b id="sim"></b></div><div>模拟达到 10× 的配对<b id="wins"></b></div></div>
<hr style="border:1px solid #e7edf5">
<div class="grid">
<label>首次求解再加速 <output id="coldVal"></output><input type="range" min="1" max="10" step=".1" value="1" id="cold"></label>
<label>更新阶段再加速 <output id="warmVal"></output><input type="range" min="1" max="10" step=".1" value="1" id="warm"></label>
<button id="reset">还原实测</button></div>
<p>滑块只改变模拟列。假设解的质量、成功集合和其他条件不变，逐例将首次与更新耗时分别除以对应倍数，再相加。模型不含额外开销。超时和残差失败保留在表中，排除在配对统计外。</p></main>
<section><table><thead><tr><th>矩阵</th><th>组别</th><th>CKTSO 总计</th><th>首次</th><th>十次更新</th><th>实测倍率</th><th>模拟倍率</th></tr></thead><tbody id="body"></tbody></table></section>
<p>固定右端项、系数按步线性微扰。预测修正使用历史解和旧 LU，失败转直接法，不保证提供新因子。相对残差门槛 1e-8。实测不能直接外推到非平滑时间序列。</p>
<script>
const raw=DATA_HERE;
const el=id=>document.getElementById(id);
for (let [id,k] of [['split',1],['cat',2]]) for(let value of new Set(raw.map(x=>x[k]))) el(id).add(new Option(value,value));
const mean=a=>a.length?Math.exp(a.reduce((s,x)=>s+Math.log(x),0)/a.length):null;
const fmt=x=>x==null?'—':x.toFixed(3);
const mult=x=>x==null?'—':fmt(x)+'×';
function render(){
 const arm=el('arm').value,c=+el('cold').value,w=+el('warm').value;
 el('coldVal').textContent=c.toFixed(1)+'×'; el('warmVal').textContent=w.toFixed(1)+'×';
 let obs=[],pred=[],ck=0,h=0,html='';
 let cases=raw.filter(r=>(!el('split').value||r[1]===el('split').value)&&(!el('cat').value||r[2]===el('cat').value));
 for(const [name,s,category,d] of cases){
   const ref=d.cktso,[a,b,t,status]=d[arm];
   if(ref[2])ck++; if(t)h++;
   let ratio=null,sim=null;
   if(t&&ref[2]){ratio=ref[2]/t;sim=ref[2]/(a/c+b/w);obs.push(ratio);pred.push(sim)}
   const cell=v=>'<td class="'+(v>=10?'hit':v&&v<1?'miss':'')+'">'+mult(v)+'</td>';
   html+='<tr><td>'+name+'</td><td>'+s+'</td><td>'+(ref[2]?fmt(ref[2]):ref[3])+'</td><td>'+fmt(a)+'</td><td>'+(t?fmt(b):status)+'</td>'+cell(ratio)+cell(sim)+'</tr>';
 }
 el('coverage').textContent='完整成功　CKTSO '+ck+'/'+cases.length+'　HyperLU '+h+'/'+cases.length+'　有效配对 '+obs.length;
 el('observed').textContent=mult(mean(obs));el('need').textContent=obs.length?mult(Math.max(1,10/mean(obs))):'—';
 el('sim').textContent=mult(mean(pred));el('wins').textContent=pred.filter(x=>x>=10).length+' / '+pred.length;el('body').innerHTML=html;
}
for(let id of ['arm','split','cat','cold','warm'])el(id).oninput=render;
el('reset').onclick=()=>{el('cold').value=el('warm').value=1;render()};render();
</script></html>"""
(ROOT/"explore.html").write_text(page.replace("DATA_HERE", json.dumps(data, separators=(',',':')))+"\n")
