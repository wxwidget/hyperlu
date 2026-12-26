#!/usr/bin/env python3
"""
Unified comparison & heldout evaluation script for HyperLU vs:
  - Open-source SOTA: SuiteSparse KLU, SuiteSparse UMFPACK
  - Commercial/Closed SOTA: CKTSO
"""

import argparse
import math
import sys


def passed(row):
    return row is not None and row["status"] == "OK" and 0 <= row["relres"] < 1e-8


def load_csv(paths):
    data = {}
    for p in paths:
        if not p:
            continue
        with open(p) as f:
            for line in f:
                if not line.startswith("CSV,"):
                    continue
                ps = line.strip().split(",")
                if len(ps) < 20:
                    continue
                solver, name, cat, diff = ps[1], ps[2], ps[3], ps[4]
                if solver in ("HYPERLU", "HyperLU"):
                    solver = "HyperLU"
                is_c, n, nnz, ord_s = int(ps[5]), int(ps[6]), int(ps[7]), ps[8]
                vals = [float(x) for x in ps[9:15]]  # ana, f1, r1, f4, r4, sol
                nnz_lu, sn, relres, flops, status = (
                    float(ps[15]), int(ps[16]), float(ps[17]), float(ps[18]), ps[19]
                )
                key = (solver, name)
                row = dict(solver=solver, name=name, cat=cat, diff=diff, is_c=is_c,
                           n=n, nnz=nnz, ord=ord_s, vals=vals, nnz_lu=nnz_lu,
                           sn=sn, relres=relres, flops=flops, status=status)
                previous = data.get(key)
                if previous is None or (passed(row) and not passed(previous)):
                    data[key] = row
                elif passed(row) and passed(previous):
                    for i, val in enumerate(vals):
                        if math.isfinite(val) and val > 0:
                            prior = previous["vals"][i]
                            if not math.isfinite(prior) or prior <= 0 or val < prior:
                                previous["vals"][i] = val
    return data


def gm(xs):
    xs = [x for x in xs if x > 0 and math.isfinite(x)]
    if not xs:
        return float("nan")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    ap = argparse.ArgumentParser(description="Compare HyperLU against open-source and SOTA solvers")
    ap.add_argument("--title", default="HyperLU Benchmark")
    ap.add_argument("--hyperlu", required=True, help="Comma-separated HyperLU CSV files")
    ap.add_argument("--baselines", required=True, help="Comma-separated baseline CSV files (KLU, UMFPACK, NICSLU_202110, CKTSO, PARDISO)")
    args = ap.parse_args()

    D = {}
    D.update(load_csv(args.hyperlu.split(",")))
    D.update(load_csv(args.baselines.split(",")))

    names = []
    seen = set()
    for p in args.hyperlu.split(","):
        with open(p) as f:
            for line in f:
                if line.startswith("CSV,"):
                    nm = line.split(",")[2]
                    if nm not in seen:
                        names.append(nm)
                        seen.add(nm)

    avail = [s for s in ("KLU", "UMFPACK", "NICSLU_202110", "CKTSO", "PARDISO")
             if any((s, nm) in D for nm in names)]

    print(f"=== {args.title} ({len(names)} SuiteSparse matrices) ===")
    print(f"Baselines detected: {', '.join(avail)}")
    print(f"{'Matrix':14s} {'Cat':10s} {'Diff':4s} {'C':1s} | {'HyperLU F1/F4/R4/Sol (ms)':26s} | {'KLU F1/Sol':15s} | {'UMF F1/Sol':15s} | {'CKTSO F4':9s} | {'PARDISO F4':10s} | {'Res(H)':7s}")
    print("-" * 124)

    def fv(d, idx, dec=2):
        if not d or d["vals"][idx] <= 0:
            return "ERR"
        v = d["vals"][idx]
        return f"{v:.{dec}f}" if v < 1000 else f"{v:.0f}"

    for nm in names:
        h = D.get(("HyperLU", nm))
        if not h:
            continue
        klu = D.get(("KLU", nm))
        umf = D.get(("UMFPACK", nm))
        ckt = D.get(("CKTSO", nm))
        pardiso = D.get(("PARDISO", nm))
        h_str = f"{fv(h,1)}/{fv(h,3)}/{fv(h,4)}/{fv(h,5,2)}"
        k_str = f"{fv(klu,1)}/{fv(klu,5,2)}" if klu else "-"
        u_str = f"{fv(umf,1)}/{fv(umf,5,2)}" if umf else "-"
        c_str = fv(ckt, 3) if ckt else "-"
        p_str = fv(pardiso, 3) if pardiso else "-"
        res_s = "ERR" if h["relres"] > 1e8 else f"{h['relres']:.0e}"
        print(f"{nm:14s} {h['cat']:10s} {h['diff'][:4]:4s} {'Z' if h['is_c'] else 'R'} | {h_str:26s} | {k_str:15s} | {u_str:15s} | {c_str:9s} | {p_str:10s} | {res_s:7s}")

    print("\nSUMMARY (Geometric Mean Speedup > 1.0x means HyperLU is FASTER):")
    for base in avail:
        base_indices = (0, 1, 2, 3, 4, 5) if base in ("NICSLU_202110", "CKTSO", "PARDISO") else (0, 1, 2, 1, 2, 5)
        pairs = [(D.get(("HyperLU", name)), D.get((base, name))) for name in names]
        metrics = []
        for idx, (label, base_idx) in enumerate(zip(("Ana", "F1", "R1", "F4", "R4", "Sol"), base_indices)):
            ratios = []
            for hyperlu, baseline in pairs:
                if passed(hyperlu) and passed(baseline):
                    th, tb = hyperlu["vals"][idx], baseline["vals"][base_idx]
                    if all(t > 0 and math.isfinite(t) for t in (th, tb)):
                        ratios.append(tb / th)
            metrics.append(f"{label}={gm(ratios):.2f}x ({len(ratios)}/{len(names)})")
        ok_h = sum(passed(h) for h, _ in pairs)
        ok_b = sum(passed(b) for _, b in pairs)
        print(f"  vs {base:12s}: {' | '.join(metrics)} | Pass: HyperLU {ok_h}/{len(names)} vs {base} {ok_b}/{len(names)}")


if __name__ == "__main__":
    main()
