"""Run the same cold and fixed-pattern update workloads on each solver."""
import argparse
import csv
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
from statistics import geometric_mean, median
import subprocess
from tempfile import TemporaryDirectory

MODES = ("first", "updates", "complete")


def read_cases(paths):
    cases = {}
    splits = set()
    for manifest in paths:
        split = manifest.stem
        if split == "all" or split in splits:
            raise ValueError(f"duplicate or reserved split: {split}")
        splits.add(split)
        before = len(cases)
        for line in manifest.read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            name, category, difficulty, is_complex, filename = line.split(maxsplit=4)
            if ((split, name) in cases or len(name.encode()) >= 64
                    or len(category.encode()) >= 32 or len(difficulty.encode()) >= 16
                    or is_complex not in ("0", "1")):
                raise ValueError(f"invalid or duplicate case: {split}/{name}")
            path = Path(filename)
            if not path.is_absolute():
                local = manifest.parent / path
                path = local if local.is_file() else path
            path = path.resolve(strict=True)
            if len(os.fsencode(path)) >= 4096 or not path.is_file():
                raise ValueError(f"invalid matrix path: {path}")
            cases[split, name] = f"{name} {category} {difficulty} {is_complex} {path}\n"
        if len(cases) == before:
            raise ValueError(f"empty split: {split}")
    return cases


def run_worker(command, cwd, timeout, updates, tolerance, phases=None):
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        stdout, stderr = result.stdout, result.stderr
        exit_status = "ok" if result.returncode == 0 else f"exit_{result.returncode}"
    except subprocess.TimeoutExpired as error:
        stdout = (error.stdout or b"").decode(errors="replace")
        stderr = (error.stderr or b"").decode(errors="replace")
        exit_status = "timeout"
    steps = []
    for line in stdout.splitlines():
        if phases is not None and line.startswith("PHASE,"):
            try:
                _, step, setup, numeric, solve = line.split(",")
                durations = tuple(map(float, (setup, numeric, solve)))
                if int(step) == len(phases) and all(0 <= x < float("inf") for x in durations):
                    phases.append((int(step), *durations))
            except ValueError:
                pass
        if not line.startswith("STEP,"):
            continue
        try:
            _, step, ms, error, state, rc = line.split(",")
            step, ms, error, rc = int(step), float(ms), float(error), int(rc)
        except ValueError:
            break
        if step != len(steps) or step > updates or not 0 <= ms < float("inf"):
            break
        if state == "ok" and (rc or ms <= 0 or not 0 <= error < tolerance):
            state = "invalid_result"
        steps.append((step, ms, error, state, rc))
        if state != "ok":
            break
    success = [row for row in steps if row[3] == "ok"]
    first = success[0][1] if success else None
    complete = len(success) == updates + 1 and exit_status == "ok"
    detail = steps[-1][3] if steps else "missing_output"
    status = "ok" if complete else exit_status if exit_status == "timeout" else (
        detail if detail != "ok" else exit_status if exit_status != "ok" else "incomplete")
    if not steps and exit_status != "ok":
        status = exit_status
    return {
        "first": first, "updates": sum(row[1] for row in success[1:]) if complete and updates else None,
        "complete": sum(row[1] for row in success) if complete else None,
        "status": status, "exit_status": exit_status,
        "completed_updates": max(0, len(success) - 1),
        "max_residual": max((row[2] for row in steps if isfinite(row[2])), default=None),
    }, steps, stderr


def summarize(records, cases, solvers, threads, trials, updates):
    modes = MODES if updates else ("first",)
    groups = {"all": list(cases)}
    for key in cases:
        groups.setdefault(key[0], []).append(key)
    coverage, comparisons = [], []

    def counts(solver):
        return [1] if solver == "klu" else threads

    def times(case, solver, thread, mode):
        return [records[case, solver, thread, i][mode] for i in range(trials)]

    for split, matrices in groups.items():
        for mode in modes:
            for solver in solvers:
                for thread in counts(solver):
                    valid = sum(all(x is not None for x in times(case, solver, thread, mode))
                                for case in matrices)
                    coverage.append(dict(split=split, mode=mode, solver=solver, threads=thread,
                                         solved=valid, cases=len(matrices), success_rate=valid / len(matrices)))
            reference_thread = min(threads)
            pairs = [(reference, 1 if reference == "klu" else thread, "hyperlu", thread, "solver")
                     for reference in solvers if reference != "hyperlu" for thread in threads]
            pairs += [(solver, reference_thread, solver, thread, "scaling")
                      for solver in solvers if solver != "klu" for thread in threads if thread != reference_thread]
            for baseline, base_thread, solver, thread, kind in pairs:
                ratios = []
                for case in matrices:
                    base = times(case, baseline, base_thread, mode)
                    new = times(case, solver, thread, mode)
                    if all(x is not None for x in (*base, *new)):
                        ratios.append(median(a / b for a, b in zip(base, new)))
                comparisons.append(dict(split=split, mode=mode, kind=kind, baseline=baseline,
                                        baseline_threads=base_thread, solver=solver, threads=thread,
                                        pairs=len(ratios), cases=len(matrices),
                                        speedup=geometric_mean(ratios) if ratios else None))
    return coverage, comparisons


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(out, coverage, comparisons, update_mode, compare_corrections=False):
    lines = ["# Solver workflow", "", "## Success coverage", "",
             "| Split | Workload | Solver | Threads | Solved | Success rate |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    if update_mode == "correct":
        lines[1:1] = ["", "**Solution only.** HyperLU uses prediction, correction and fallback. "
                      + ("Both HyperLU drivers use correction. CKTSO and KLU, if present, use refactorization."
                         if compare_corrections else "Reference drivers rebuild numerical factors at each update.")]
    for row in coverage:
        lines.append("| {split} | {mode} | {solver} | {threads} | {solved}/{cases} | {success_rate:.1%} |".format(**row))
    lines += ["", "## Paired speedups", "",
              "| Split | Workload | Baseline | Solver | Valid pairs | Speedup |",
              "| --- | --- | --- | --- | ---: | ---: |"]
    for row in comparisons:
        speed = row["speedup"]
        lines.append(("| {split} | {mode} | {baseline} ({baseline_threads}T) | "
                      "{solver} ({threads}T) | {pairs}/{cases} | ").format(**row)
                     + (f"{speed:.3f}× |" if speed is not None else "— |"))
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--reference-driver", type=Path, help="Paired baseline HyperLU worker")
    parser.add_argument("--compare-corrections", action="store_true",
                        help="Also run the reference HyperLU in solution-only mode")
    parser.add_argument("--lists", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--klu-driver", type=Path, help="Serial KLU workflow worker")
    parser.add_argument("--cktso-lib", type=Path)
    parser.add_argument("--cktso-cwd", type=Path, help="Directory containing CKTSO's license")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--update-mode", choices=("refactor", "factor", "correct"), default="refactor")
    parser.add_argument("--perturb", type=float, default=1e-6)
    parser.add_argument("--residual", type=float, default=1e-8)
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    if (min(args.threads) < 1 or max(args.threads) > 256 or len(set(args.threads)) != len(args.threads)
            or args.trials < 1 or not 0 <= args.updates < 2**31 - 1
            or not all(0 < v < float("inf") for v in (args.perturb, args.residual, args.timeout))
            or not isfinite(7 * args.perturb * args.updates)):
        parser.error("invalid thread count, trials, updates, perturbation, residual, or timeout")
    if args.compare_corrections and (not args.reference_driver or args.update_mode != "correct"):
        parser.error("--compare-corrections needs --reference-driver and --update-mode correct")
    args.driver = args.driver.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    solvers = {"hyperlu": (None, [])}
    drivers = {"hyperlu": args.driver}
    if args.reference_driver:
        drivers["reference"] = args.reference_driver.resolve(strict=True)
        solvers["reference"] = (None, [])
    if args.klu_driver:
        drivers["klu"] = args.klu_driver.resolve(strict=True)
        solvers["klu"] = (None, [])
    if args.cktso_cwd and not args.cktso_lib:
        parser.error("--cktso-cwd requires --cktso-lib")
    if args.cktso_lib:
        lib = args.cktso_lib.resolve(strict=True)
        cwd = args.cktso_cwd.resolve(strict=True) if args.cktso_cwd else lib.parent
        solvers["cktso"] = (cwd, [lib])
    cases = read_cases(args.lists)
    quota = Path("/sys/fs/cgroup/cpu.max")
    settings = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings["driver_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for name, path in drivers.items()}
    settings.update(lists=[str(p.resolve()) for p in args.lists], solvers=list(solvers),
                    cpu_quota=quota.read_text().strip() if quota.exists() else None,
                    logical_cpus=os.cpu_count())
    (args.out / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
    records = {}
    with TemporaryDirectory() as temp, (args.out / "runs.csv").open("w", newline="") as raw, \
            (args.out / "steps.csv").open("w", newline="") as steps_file, \
            (args.out / "phases.csv").open("w", newline="") as phases_file, \
            (args.out / "stderr.log").open("w") as log:
        manifest = Path(temp) / "case.list"
        writer, step_writer = csv.writer(raw), csv.writer(steps_file)
        keys = ("split", "matrix", "solver", "threads", "trial")
        fields = (*MODES, "status", "exit_status", "completed_updates", "max_residual")
        phase_writer = csv.writer(phases_file)
        phase_writer.writerow((*keys, "step", "setup_ms", "numeric_ms", "solve_ms"))
        writer.writerow((*keys, *fields))
        step_writer.writerow((*keys, "step", "ms", "residual", "status", "api_status"))
        for number, (case, line) in enumerate(cases.items(), 1):
            manifest.write_text(line)
            arms = [(solver, thread) for thread in args.threads for solver in solvers if solver != "klu"]
            if "klu" in solvers:
                arms.append(("klu", 1))
            for trial in range(args.trials):
                offset = (number - 1 + trial) % len(arms)
                for solver, thread in arms[offset:] + arms[:offset]:
                    cwd, extra = solvers[solver]
                    backend = "hyperlu" if solver == "reference" else solver
                    mode = args.update_mode
                    if mode == "correct" and (solver in ("cktso", "klu") or
                                              (solver == "reference" and not args.compare_corrections)):
                        mode = "refactor"  # solution-only comparison against the direct baseline
                    command = [drivers.get(solver, args.driver), backend, manifest,
                               str(thread), str(args.updates),
                               str(args.perturb), str(args.residual), mode, *extra]
                    phases = []
                    row, steps, stderr = run_worker(command, cwd, args.timeout, args.updates,
                                                    args.residual, phases)
                    records[case, solver, thread, trial] = row
                    prefix = (*case, solver, thread, trial + 1)
                    phase_writer.writerows((*prefix, *phase) for phase in phases)
                    writer.writerow((*prefix, *(row[k] for k in fields)))
                    for step in steps:
                        step_writer.writerow((*prefix, *step))
                    if stderr:
                        print(*prefix, file=log)
                        print(stderr, file=log)
                    raw.flush()
                    steps_file.flush()
                    phases_file.flush()
            print(f"{number}/{len(cases)} {case[0]}/{case[1]}", flush=True)
    coverage, comparisons = summarize(records, cases, solvers, args.threads, args.trials, args.updates)
    write_csv(args.out / "coverage.csv", coverage)
    write_csv(args.out / "comparisons.csv", comparisons,
              ("split", "mode", "kind", "baseline", "baseline_threads", "solver", "threads",
               "pairs", "cases", "speedup"))
    report(args.out, coverage, comparisons, args.update_mode, args.compare_corrections)


if __name__ == "__main__":
    main()
