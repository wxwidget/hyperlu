"""Recompute paired timing, success and process RSS from the C10-001 ledgers."""
from collections import defaultdict
from csv import DictReader
from itertools import product
from math import isclose
from pathlib import Path
from statistics import geometric_mean as gm, median
import json

ROOT = Path(__file__).resolve().parent
CK, LU, X = "cktso", "reference", "hyperlu"
LABEL = {CK:"CKTSO", LU:"直接 LU", X:"预测修正"}
MODES = ("first", "updates", "complete")


def read(path):
    with path.open() as stream:
        return list(DictReader(stream))


def key(row):
    return row["matrix"], row["solver"], int(row["threads"]), int(row["trial"])


class Batch:
    def __init__(self, name):
        root = ROOT / name
        cfg = json.loads((root / "config.json").read_text())
        self.trials = range(1, cfg["trials"]+1)
        self.threads = cfg["threads"]
        self.count = cfg["updates"]
        self.rows, self.mem, self.trace = {}, {}, defaultdict(list)
        cases = read(ROOT / "cases.csv")
        if name.startswith("panel"):
            medium = {}
            for c in cases:
                if c["split"] == "dev" and c["difficulty"] == "Medium":
                    medium.setdefault(c["category"], c)
            cases = list(medium.values())
        if name in ("ablation", "cold-test"):
            cases = [c for c in cases if c["split"] == "dev"]
        self.names = [c["matrix"] for c in cases]
        self.groups = {field: {c[field]: [a["matrix"] for a in cases if a[field] == c[field]]
                               for c in cases} for field in ("split", "category")}
        steps = defaultdict(list)
        for s in read(root / "steps.csv"):
            steps[key(s)].append(s)
        for r in read(root / "runs.csv"):
            k = key(r)
            if k in self.rows:
                raise ValueError(k)
            self.rows[k] = r
            times = []
            for i, s in enumerate(steps[k]):
                if int(s["step"]) != i:
                    raise ValueError(k)
                if s["status"] != "ok":
                    break
                if not (0 <= float(s["residual"]) < cfg["residual"] and int(s["api_status"]) == 0
                        and 0 < float(s["ms"]) < float("inf")):
                    raise ValueError(k)
                times.append(float(s["ms"]))
            complete = len(times) == self.count+1 and r["exit_status"] == "ok"
            if complete != (r["status"] == "ok"):
                raise ValueError(k)
            expected = (times[0] if times else None, sum(times[1:]) if complete else None,
                        sum(times) if complete else None)
            for m, v in zip(MODES, expected):
                if (v is None and r[m]) or (v is not None and not isclose(float(r[m]), v)):
                    raise ValueError((k, m))
        if set(self.rows) != set(product(self.names, cfg["solvers"], self.threads, self.trials)):
            raise ValueError("missing cases or trials")
        for line in (root / "stderr.log").read_text().splitlines():
            fields = line.split()
            if len(fields) == 5 and fields[2] in cfg["solvers"]:
                k = (fields[1], fields[2], int(fields[3]), int(fields[4]))
            elif line.startswith("RSS_KIB,"):
                self.mem[k] = int(line.split(",")[1])/1024
            elif line.startswith("CORRECTION,"):
                self.trace[k].append(int(line.split(",")[2]))
        for k, row in self.rows.items():
            if row["status"] == "ok" and (k not in self.mem or
                    ((k[1] == X or name in ("ablation", "cold-test")) and len(self.trace[k]) != self.count)):
                raise ValueError(("missing diagnostic", k))

    def values(self, case, arm, mode, thread=1):
        rows = [self.rows[case, arm, thread, t][mode] for t in self.trials]
        return list(map(float, rows)) if all(rows) else []

    def ratios(self, names, arm, mode="complete", thread=1, base=CK):
        result = {}
        for case in names:
            a = self.values(case, base, mode, thread)
            b = self.values(case, arm, mode, thread)
            if a and b:
                result[case] = median(x/y for x,y in zip(a,b))
        return result

    def coverage(self, names, arm, thread=1):
        return sum(bool(self.values(c, arm, "complete", thread)) for c in names)


def speed(r):
    return f"{gm(r.values()):.3f}×" if r else "—"


def summary(b, names, label, thread=1):
    out = []
    for arm in (LU, X):
        first, updates, total = [b.ratios(names, arm, m, thread) for m in MODES]
        out.append(f"| {label} | {LABEL[arm]} | {b.coverage(names,CK,thread)}/{len(names)} | "
                   f"{b.coverage(names,arm,thread)}/{len(names)} | {len(total)} | {speed(first)} | "
                   f"{speed(updates)} | **{speed(total)}** | {sum(v>1 for v in total.values())} | "
                   f"{sum(v>=10 for v in total.values())} |")
    return out


HEADER = ["| 范围 | 路径 | CKTSO 完成 | HyperLU 完成 | 配对 | 首次 | 更新 | 总体 | 胜 | ≥10× |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]


def report():
    b = Batch("full")
    lines = ["# CKTSO 同机性能对照 · 实测明细", "",
             "速度比为 CKTSO 毫秒数除以 HyperLU 毫秒数。大于 1 表示 HyperLU 更快。首次独立配对，"
             "其余列要求所有更新均通过。多轮先逐例取配对比值中位数，再跨矩阵取几何平均。", "",
             "## 51 例 · 1 线程 · 首次和十次更新 · 一轮", "", *HEADER]
    for group, names in {"全部":b.names, **b.groups["split"], **b.groups["category"]}.items():
        lines.extend(summary(b,names,group))
    shared = [c for c in b.names if all(b.values(c,a,"complete") for a in (CK,LU,X))]
    lines += ["", f"三方均完成的 {len(shared)} 个矩阵上，直接 LU 为 {speed(b.ratios(shared,LU))}，"
              f"预测修正为 {speed(b.ratios(shared,X))}。总体为首次加全部更新的实测和。"]
    lines += ["", "## 成功率、数值质量与内存", "",
              "| 路径 | 首次通过 | 完整通过 | 成功序列最大相对残差 | 峰值 RSS 中位数 MiB | 最大 MiB |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm in (CK,LU,X):
        valid = [k for k,v in b.rows.items() if k[1]==arm and v["complete"]]
        peak = [b.mem[k] for k in valid]
        error = max(float(b.rows[k]["max_residual"]) for k in valid)
        cold = sum(bool(b.values(c,arm,"first")) for c in b.names)
        lines.append(f"| {LABEL[arm]} | {cold}/51 | {len(valid)}/51 | {error:.3e} | {median(peak):.1f} | {max(peak):.1f} |")
    lines += ["", "RSS 是 Linux 子进程的峰值，含矩阵读取及驱动。仅统计完整成功进程。失败记录如下。",""]
    for k,v in b.rows.items():
        if v["status"] != "ok":
            lines.append(f"- {LABEL[k[1]]} · {k[0]} · {v['status']}，完成 {v['completed_updates']} 次更新，记录到的最大残差 {v['max_residual'] or '缺失'}。")
    fallbacks = [c for c in shared if -1 in b.trace[c,X,1,1]]
    normal = [c for c in shared if c not in fallbacks]
    lines += ["", "## 何时值得复用旧因子", "",
              "按实际是否回退分组，仅供诊断。上线前无法预知哪些矩阵属于每组。", "",
              "| 组 | 数量 | 修正相对直接 LU | 修正相对 CKTSO |",
              "|---|---:|---:|---:|"]
    for label,names in (("全程未回退",normal),("发生回退",fallbacks)):
        lines.append(f"| {label} | {len(names)} | {speed(b.ratios(names,X,base=LU))} | {speed(b.ratios(names,X))} |")
    lines += ["", "## 10× 的时间预算", "",
              "假设仅将指定部分的用时降为零，其他开销不变。每条路径使用自己的完整配对集合，两个上限不能相乘。", "",
              "| 路径 | 还需整体提速 | 更新免费时上限 | 首次免费时上限 | 首次已超 10× 预算 | 配对累计时间比 |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm in (LU,X):
        valid = b.ratios(b.names, arm)
        ck, first, updates = [[b.values(c,a,m)[0] for c in valid] for a,m in
                              ((CK,"complete"),(arm,"first"),(arm,"updates"))]
        lines.append(f"| {LABEL[arm]} | {10/gm(valid.values()):.2f}× | {gm(ck)/gm(first):.2f}× | "
                     f"{gm(ck)/gm(updates):.2f}× | {sum(s>t/10 for s,t in zip(first,ck))}/{len(ck)} | "
                     f"{sum(ck)/(sum(first)+sum(updates)):.2f}× |")
    lines += ["", "## 五类中等规模样本 · 请求线程与长序列", "",
              "各类取 dev 清单首个 Medium。10 次更新配对三轮，100 次更新配对一轮。宿主 CPU 配额两核，4T 仅表示请求值。", "", *HEADER]
    for name in ("panel10","panel100"):
        panel = Batch(name)
        for t in panel.threads:
            lines.extend(summary(panel,panel.names,f"{t}T · N={panel.count}",t))
        for k,v in panel.rows.items():
            if v["status"] != "ok":
                lines.append(f"| {k[0]} {k[2]}T 第{k[3]}轮 | {LABEL[k[1]]} {v['status']} |")
    thread_batch = Batch("panel10")
    lines += ["", "样本为 "+ "、".join(panel.names)+"。", "",
              "线程扩展性按同一求解流程的 1T 时间除以相应线程时间，逐例按轮次配对。"
              "小于 1 表示请求更多线程反而较慢。", "",
              "| 流程 | 1T / 2T | 1T / 4T |", "|---|---:|---:|"]
    for arm in (CK, LU, X):
        values = []
        for thread in (2,4):
            ratio = {}
            for case in thread_batch.names:
                one = thread_batch.values(case,arm,"complete")
                many = thread_batch.values(case,arm,"complete",thread)
                if one and many:
                    ratio[case] = median(u/v for u,v in zip(one,many))
            values.append(speed(ratio))
        lines.append(f"| {LABEL[arm]} | {values[0]} | {values[1]} |")
    lines += ["", "百次更新分项。总体倍率按首次加一百次更新实测。", "",
              "| 矩阵 | CKTSO ms | 直接 LU ms | 预测修正 ms | 直接倍率 | 修正倍率 |",
              "|---|---:|---:|---:|---:|---:|"]
    for c in panel.names:
        ms = [panel.values(c,a,"complete") for a in (CK,LU,X)]
        cells = [f"{median(ts):.3f}" if ts else "—" for ts in ms]
        lines.append("| "+" | ".join([c,*cells,speed(panel.ratios([c],LU)),speed(panel.ratios([c],X))])+" |")
    lines += ["",
              "", "## 两项独立算法试验 · dev 单轮", "",
              "以当前预测修正为共同基线。两次单独配对，不能把倍率相乘。", "",
              "| 改动 | 有效配对 | 首次 | 更新 | 整体 | 胜 | 基线与候选回退例数 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for folder,label in (("ablation","X02 残差最小化"),("cold-test","放宽 AMO2 筛选")):
        exp = Batch(folder)
        rates = [exp.ratios(exp.names, X, field, base=LU) for field in MODES]
        failed = [sum(-1 in exp.trace[c,a,1,1] for c in exp.names) for a in (LU,X)]
        lines.append(f"| {label} | {len(rates[2])}/21 | {speed(rates[0])} | {speed(rates[1])} | "
                     f"{speed(rates[2])} | {sum(v>1 for v in rates[2].values())} | {failed[0]} → {failed[1]} |")
    lines += ["", "## 全量单线程逐例明细", "",
              "时间单位为毫秒。失败显示状态，末列是预测修正首次回退的更新步。", "",
              "| 分组 | 矩阵 | CKTSO | 直接 LU | 预测修正 | 直接倍率 | 修正倍率 | 回退步 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in b.names:
        rows = [b.rows[c,a,1,1] for a in (CK,LU,X)]
        ms = [f"{float(r['complete']):.3f}" if r["complete"] else r["status"] for r in rows]
        trace = b.trace[c,X,1,1]
        ratios = [speed(b.ratios([c],a)) for a in (LU,X)]
        lines.append("| "+" | ".join([rows[0]["split"], c, *ms, *ratios,
                                     str(trace.index(-1)+1) if -1 in trace else "—"])+" |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    print(report(),end="")
