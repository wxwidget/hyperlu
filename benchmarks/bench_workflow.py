#!/usr/bin/env python3
"""Run matched HyperLU/CKTSO benchmarks and check every stage against a speedup target."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import geometric_mean, median
import subprocess
import tempfile

from eval_compare import load_csv, passed


STAGES = ("Analyze", "Factor1", "Refactor1", "Factor4", "Refactor4", "Solve")


def sample(command, case, manifest, timeout, tag):
    name, category, difficulty, complex_values, _ = case
    try:
        completed = subprocess.run(
            [command[0], tag, str(manifest), *command[1:]],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
        status = f"EXIT_{completed.returncode}" if completed.returncode else "NO_RECORD"
        if completed.returncode == 0:
            for line in completed.stdout.splitlines():
                if not line.startswith("CSV,"):
                    continue
                fields = next(csv.reader([line]))
                if len(fields) == 20 and fields[1:3] == [tag, name]:
                    return fields
    except subprocess.TimeoutExpired:
        status = "TIMEOUT"
    return ["CSV", tag, name, category, difficulty, complex_values,
            0, 0, "ERR", *([-1] * 6), 0, 0, 1e9, 0, status]


def valid(row):
    return row[19] == "OK" and 0 <= float(row[17]) < 1e-8


def ratio(numerator, denominator):
    if all(math.isfinite(x) and x > 0 for x in (numerator, denominator)):
        return numerator / denominator
    return None


def summarize(samples, baselines, names, target):
    speedups = {label: [] for label in STAGES}
    failed = []
    missing = []
    for name in names:
        trials = samples[name]
        if any(not valid(hyper) for hyper, _ in trials):
            failed.append(name)
            continue
        if baselines is None:
            pairs = [(hyper[9:15], other[9:15]) for hyper, other in trials if valid(other)]
        else:
            other = baselines.get(("CKTSO", name))
            pairs = [(hyper[9:15], other["vals"]) for hyper, _ in trials] if passed(other) else []
        if not pairs:
            missing.append(name)
            continue
        for stage, i in zip(STAGES, range(len(STAGES))):
            values = [ratio(float(baseline[i]), float(hyper[i])) for hyper, baseline in pairs]
            values = [value for value in values if value is not None]
            if values:
                speedups[stage].append((median(values), name))

    metrics = {
        stage: {
            "speedup": geometric_mean(value for value, _ in values) if values else None,
            "pairs": len(values),
            "slowest": [{"matrix": name, "speedup": value}
                        for value, name in sorted(values)[:3]],
        }
        for stage, values in speedups.items()
    }
    return {
        "target": target, "matrices": len(names), "hyperlu_failed": failed,
        "cktso_unavailable": missing, "stages": metrics,
        "passed": not failed and all(
            row["speedup"] is not None and row["speedup"] >= target for row in metrics.values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lists", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hyperlu", type=Path, default=Path("./bench_hyperlu"))
    parser.add_argument("--cktso", type=Path, default=Path("./bench_cktso"))
    parser.add_argument("--reference", type=Path, help="Previous HyperLU benchmark executable.")
    parser.add_argument("--baseline-csv", help="Comma-separated saved CKTSO CSVs. Omit for live runs.")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--target", type=float, default=2)
    args = parser.parse_args()
    if args.repeats < 1 or not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.target)):
        parser.error("repeats, timeout and target must be positive")

    cases = {}
    for listing in args.lists:
        for line in listing.read_text().splitlines():
            if not line.strip():
                continue
            fields = line.split(maxsplit=4)
            if len(fields) != 5 or fields[0] in cases:
                parser.error(f"invalid or repeated matrix in {listing}: {line}")
            cases[fields[0]] = fields
    if not cases:
        parser.error("matrix lists are empty")

    baselines = load_csv(args.baseline_csv.split(",")) if args.baseline_csv else None
    hyperlu = [str(args.hyperlu.resolve())]
    cktso = [str(args.cktso.resolve())]
    reference = [str(args.reference.resolve())] if args.reference else None
    if baselines is None:
        try:
            subprocess.run([*cktso, "CKTSO", "/dev/null"], check=True, timeout=args.timeout)
        except (OSError, subprocess.SubprocessError) as error:
            parser.error(f"CKTSO initialization failed: {error}")

    args.output.mkdir(parents=True, exist_ok=True)
    samples = {name: [] for name in cases}
    previous = {name: [] for name in cases}
    with tempfile.TemporaryDirectory() as directory, (args.output / "runs.csv").open("w") as stream:
        manifest = Path(directory) / "case.list"
        writer = csv.writer(stream)
        writer.writerow(["trial", "record", "solver", "matrix", "category", "difficulty",
                         "complex", "order_n", "input_nnz", "ordering", *STAGES,
                         "factor_nnz", "supernodes", "relative_residual", "flops", "status"])
        for matrix_index, (name, case) in enumerate(cases.items()):
            manifest.write_text(" ".join(case) + "\n")
            for trial in range(args.repeats):
                commands = [(hyperlu, "HyperLU")]
                if baselines is None:
                    commands.append((cktso, "CKTSO"))
                if reference:
                    commands.append((reference, "Previous"))
                if (trial + matrix_index) % 2:
                    commands.reverse()
                rows = {}
                for command, tag in commands:
                    rows[tag] = sample(command, case, manifest, args.timeout, tag)
                    writer.writerow([trial + 1, *rows[tag]])
                stream.flush()
                samples[name].append((rows["HyperLU"], rows.get("CKTSO")))
                if reference:
                    previous[name].append((rows["HyperLU"], rows["Previous"]))

    summary = summarize(samples, baselines, cases, args.target)
    if reference:
        comparison = summarize(previous, None, cases, 1)
        summary["previous_hyperlu"] = {
            "stages": comparison["stages"], "unavailable": comparison["cktso_unavailable"],
        }
    summary["baseline"] = "saved CKTSO" if baselines is not None else "live CKTSO"
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("  ".join(
        f"{name}={row['speedup']:.2f}x ({row['pairs']})"
        if row["speedup"] is not None else f"{name}=NA"
        for name, row in summary["stages"].items()
    ))
    print(f"Target {args.target:g}x: {'PASS' if summary['passed'] else 'FAIL'}. "
          f"HyperLU failures {len(summary['hyperlu_failed'])}; "
          f"CKTSO unavailable {len(summary['cktso_unavailable'])}.")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
