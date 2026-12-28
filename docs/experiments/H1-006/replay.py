"""Check the full dev ledger, then summarize paired per-case medians."""
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median
import sys

HERE = Path(__file__).resolve().parent
ARMS = ("baseline", "amo2")
TRIALS = ("1", "2", "3")


def summarize_run(rows):
    if not rows or any(row["status"] != "ok" for row in rows):
        return None
    if ([int(r["step"]) for r in rows] != list(range(11))
            or any(r["step_status"] != "ok" or int(r["rc"]) != 0
                   or not 0 <= float(r["residual"]) < 1e-8 for r in rows)):
        raise ValueError("invalid successful run")
    for r in rows:
        ms = float(r["ms"])
        parts = [float(r[key]) for key in ("analyze_ms", "numeric_ms", "solve_ms")]
        if not 0 < ms < float("inf") or not all(isfinite(x) and x >= 0 for x in parts) or sum(parts) > ms + 1e-6:
            raise ValueError("inconsistent phase timing")
    first = rows[0]
    return dict(analyze=float(first["analyze_ms"]), first=float(first["ms"]),
                factor=float(first["numeric_ms"]),
                refactor=sum(float(r["numeric_ms"]) for r in rows[1:]),
                solve=sum(float(r["solve_ms"]) for r in rows[1:]),
                updates=sum(float(r["ms"]) for r in rows[1:]),
                total=sum(float(r["ms"]) for r in rows),
                nnz=int(first["nnz_stat"]), route=rows[-1]["route"])


def main(path):
    runs = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            runs[row["matrix"], row["trial"], row["arm"]].append(row)
    names = [Path(line.split()[1]).stem for line in
             (HERE.parent / "H1-003/inputs.sha256").read_text().splitlines()
             if line.split()[1].startswith("dev/")]
    if set(runs) != {(n, t, a) for n in names for t in TRIALS for a in ARMS}:
        raise ValueError("missing or unexpected dev runs")
    metrics = ("analyze", "first", "refactor", "solve", "updates", "total")
    ratios = defaultdict(list)
    shares = defaultdict(list)
    complete = dict.fromkeys(ARMS, 0)
    numeric = defaultdict(float)
    peak = dict.fromkeys(ARMS, 0.0)
    print("matrix route(base/new) analyze first refactor solve updates T10 nnz(new/base) A/T R/T Supdate/T")
    for name in names:
        arms = [[summarize_run(runs[name, t, a]) for t in TRIALS] for a in ARMS]
        for arm, data in zip(ARMS, arms):
            complete[arm] += int(all(data))
        if not all(map(all, arms)):
            print(name, "excluded", [(t, a, runs[name, t, a][0]["status"])
                                     for t in TRIALS for a in ARMS if runs[name, t, a][0]["status"] != "ok"])
            continue
        for trial in TRIALS:
            for arm in ARMS:
                for row in runs[name, trial, arm]:
                    peak[arm] = max(peak[arm], float(row["residual"]))
                    if arm == "baseline" and row["step"] != "0":
                        numeric[row["route"]] += float(row["numeric_ms"])
        base, new = arms
        route = "/".join(",".join(sorted({r["route"] for r in arm})) for arm in arms)
        values = []
        for metric in metrics:
            ratio = median(b[metric] / c[metric] for b, c in zip(base, new))
            ratios[metric].append(ratio)
            values.append(ratio)
        values.append(median(c["nnz"] / b["nnz"] for b, c in zip(base, new)))
        for metric in ("analyze", "refactor", "solve"):
            share = median(b[metric] / b["total"] for b in base)
            shares[metric].append(share)
            values.append(share)
        print(name, route, *(f"{x:.3f}" for x in values))
    print("all-trial successes", complete, "paired", len(ratios["total"]), "/", len(names))
    print("maximum residual on paired cases", peak)
    for route, elapsed in sorted(numeric.items()):
        print(route, f"share of cumulative baseline refactor time {elapsed/sum(numeric.values()):.2%}")
    for key, data in ratios.items():
        if data:
            print(key, f"{geometric_mean(data):.4f}x", "wins", sum(x > 1 for x in data))
    for key, data in shares.items():
        print(key, f"median share {median(data):.2%}, zero-cost limit {geometric_mean(1/(1-x) for x in data):.3f}x")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "steps.csv")
