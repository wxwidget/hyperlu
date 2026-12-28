"""Read archived paired Analyze calls. Each matrix gets equal weight."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

root = Path(__file__).parent
splits = defaultdict(set)
for entry in (root.parent / "H1-003" / "inputs.sha256").read_text().splitlines():
    path = Path(entry.split()[-1])
    splits[path.parent.name].add(path.stem)
suite = set.union(*splits.values())
pilot = {"crystm02", "circuit_3", "sherman5", "rajat12", "lung2", "sherman4", "sherman3"}
synthetic = {"path", "cycle", "unequal", "large"}


def compare(filename, trials, expected):
    pairs = defaultdict(dict)
    with (root / filename).open() as stream:
        for row in csv.DictReader(stream):
            key = row["matrix"], int(row["trial"])
            if row["arm"] in pairs[key] or not 0 < float(row["ms"]) < float("inf"):
                raise ValueError((key, row))
            pairs[key][row["arm"]] = row
    if set(pairs) != {(n, t) for n in expected for t in range(trials)}:
        raise ValueError(f"Incomplete coverage in {filename}")
    by_name = defaultdict(list)
    for (name, trial), arms in pairs.items():
        old = arms.pop("original")
        new, = arms.values()
        for field in ("flops", "estimate", "fill", "ordering", "signature"):
            if old[field] != new[field]:
                raise ValueError((name, trial, field))
        by_name[name].append(float(old["ms"]) / float(new["ms"]))
    return {n: median(times) for n, times in by_name.items()}


if __name__ == "__main__":
    compare("refactor.csv", 1, suite)
    for filename in ("fused.csv", "combined.csv"):
        ratios = compare(filename, 3, suite)
        for label, names in {**splits, "all": suite}.items():
            print(filename, label, len(names), round(geometric_mean(ratios[n] for n in names), 4))
    ratios = compare("block-pilot.csv", 7, synthetic | pilot)
    repeat = compare("combined-pilot.csv", 7, synthetic | pilot)
    for n in sorted(ratios):
        print(n, round(ratios[n], 4), round(repeat[n], 4))

    with (root / "klu-coverage.csv").open() as stream:
        historic = {r["matrix"] for r in csv.DictReader(stream) if r["status"] == "OK"}
    current = {}
    residuals = []
    with (root / "full.csv").open() as stream:
        for r in csv.DictReader(stream):
            name = r["matrix"]
            residual = float(r["relative_residual"])
            if name in current or r["status"] != "OK" or not 0 <= residual < 1e-8:
                raise ValueError(name)
            for stage in ("Analyze", "Factor1", "Refactor1", "Factor4", "Refactor4", "Solve", "klu_analyze_ms"):
                if not 0 < float(r[stage]) < float("inf"):
                    raise ValueError((name, stage))
            current[name] = float(r["klu_analyze_ms"]) / float(r["Analyze"])
            residuals.append(residual)
    if set(current) != suite or len(historic) != 44 or not historic <= suite:
        raise ValueError("coverage changed")
    print("Maximum relative residual", max(residuals))
    for label, names in {**splits, "all": suite, "historic": historic}.items():
        print("KLU Analyze / HyperLU", label, len(names), geometric_mean(current[n] for n in names))
