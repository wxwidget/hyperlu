"""Run paired HyperLU workflows and report complete, valid workloads."""
import argparse
import csv
import math
from pathlib import Path
import subprocess
from statistics import geometric_mean, median
import tempfile

FIELDS = ("matrix", "threads", "analyze_ms", "first_ms", "updates_ms",
          "total_ms", "residual", "status")


def sample(binary, threads, manifest, name, timeout):
    try:
        result = subprocess.run([str(binary.resolve()), str(threads), str(manifest)],
                                capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return [name, threads, "", "", "", "", "", "timeout"]
    for line in reversed(result.stdout.splitlines()):
        row = line.split(",")
        if len(row) == len(FIELDS) and row[0] == name:
            return row
    return [name, threads, "", "", "", "", "", f"exit_{result.returncode}"]


def summarize(samples):
    for label, column in (("first", 3), ("updates", 4), ("total", 5)):
        per_matrix = []
        for pairs in samples.values():
            ratios = []
            for base, current in pairs:
                try:
                    good = all(r[-1] == "0" and 0 <= float(r[-2]) < 1e-8 and
                               0 < float(r[column]) < math.inf for r in (base, current))
                except ValueError:
                    good = False
                if good:
                    ratios.append(float(base[column]) / float(current[column]))
            if len(ratios) == len(pairs):
                per_matrix.append(median(ratios))
        value = f"{geometric_mean(per_matrix):.4f}x" if per_matrix else "NA"
        print(f"{label} {value} ({len(per_matrix)}/{len(samples)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("lists", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 4), default=1)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    if args.trials < 1 or not 0 < args.timeout < math.inf:
        parser.error("trials and timeout must be positive")
    with tempfile.TemporaryDirectory() as tmp, args.output.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("split", "trial", "arm", *FIELDS))
        manifest = Path(tmp) / "matrix.list"
        all_samples = {}
        for listing in args.lists:
            group = {}
            for i, line in enumerate(listing.read_text().splitlines()):
                if not line.strip():
                    continue
                name = line.split()[0]
                if name in group:
                    raise ValueError(f"duplicate matrix {name}")
                manifest.write_text(line + "\n")
                pairs = group[name] = []
                for trial in range(args.trials):
                    arms = (("base", args.base), ("current", args.current))
                    if (i + trial) % 2:
                        arms = arms[::-1]
                    result = {}
                    for arm, binary in arms:
                        row = result[arm] = sample(binary, args.threads, manifest, name, args.timeout)
                        writer.writerow((listing.stem, trial, arm, *row))
                        out.flush()
                    pairs.append((result["base"], result["current"]))
            print(listing.stem, flush=True)
            summarize(group)
            all_samples.update({(listing.stem, n): pairs for n, pairs in group.items()})
        print("all", flush=True)
        summarize(all_samples)


if __name__ == "__main__":
    main()
