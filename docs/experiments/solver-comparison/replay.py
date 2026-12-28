"""Summarize the same-host stage comparisons."""
import csv
import math
from pathlib import Path
from statistics import geometric_mean

root = Path(__file__).resolve().parent
stages = ("Analyze", "Factor1", "Refactor1", "Factor4", "Refactor4", "Solve")
splits = ("dev", "heldout", "blind")
with (root / "runs.csv").open() as stream:
    live = list(csv.DictReader(stream))
with (root / "nicslu-runs.csv").open() as stream:
    nicslu = list(csv.DictReader(stream))


def valid(row):
    return row["status"] == "OK" and 0 <= float(row["relative_residual"]) < 1e-8


def index(rows, solver):
    result = {}
    for row in rows:
        if row["solver"] == solver:
            key = row["split"], row["matrix"]
            if key in result:
                raise ValueError((solver, key))
            result[key] = row
    return result


with (root / "stages.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("solver", "source", "split", "cases", "residual_pairs", "stage", "timing_pairs", "speedup"))
    for name, source, base_rows, hyper_rows in (
        ("CKTSO", "same_host", live, live),
        ("KLU", "same_host", live, live),
        ("UMFPACK", "same_host", live, live),
        ("PARDISO", "same_host", live, live),
        ("NICSLU", "same_host", nicslu, nicslu),
    ):
        base, hyper = index(base_rows, name), index(hyper_rows, "HyperLU")
        if {split: sum(k[0] == split for k in hyper) for split in splits} != {
            "dev": 21, "heldout": 15, "blind": 15,
        }:
            raise ValueError("incorrect HyperLU coverage")
        if source == "same_host" and base.keys() != hyper.keys():
            raise ValueError(f"incomplete coverage for {name}")
        for split in (*splits, "all"):
            cases = [key for key in hyper if split in ("all", key[0])]
            pairs = [(base[k], hyper[k]) for k in cases if k in base and valid(base[k]) and valid(hyper[k])]
            for phase in stages:
                times = [(float(b[phase]), float(h[phase])) for b, h in pairs]
                ratios = [b / h for b, h in times if 0 < b < math.inf and 0 < h < math.inf]
                writer.writerow((name, source, split, len(cases), len(pairs), phase,
                                 len(ratios), geometric_mean(ratios) if ratios else ""))

with (root / "excluded.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("split", "solver", "matrix", "status", "relative_residual"))
    for row in (*live, *nicslu):
        if not valid(row):
            writer.writerow(tuple(row[k] for k in
                            ("split", "solver", "matrix", "status", "relative_residual")))
