"""Isolated dev probe for the cost of keeping only AMO2 in select_order."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
from solver_workflow import read_cases, run_worker

BUILD = ROOT / "build/h1-006"
ARMS = ("baseline", "amo2")
PHASES = ("analyze_ms", "numeric_ms", "solve_ms", "order", "nnz_stat", "btf", "route")


def inject(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"unexpected source version at {anchor}")
    return source.replace(anchor, replacement)


def build():
    """Compile both drivers with the same probes. Never edit the source tree."""
    BUILD.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-j4", "BUILD=build/h1-006", "build/h1-006/libhyperlu.a"],
                   check=True, cwd=ROOT)
    driver = (ROOT / "benchmarks/bench_solver_workflow.c").read_text()
    driver = inject(driver, '#include "hyperlu.h"', '#include "hyperlu_internal.h"')
    driver = inject(driver, 'stage = "analyze";',
                    'stage = "analyze"; double analyze_start = ss_now_sec();')
    driver = inject(driver, 'SSMat current = *m;',
                    'double analysis = ss_now_sec() - analyze_start; SSMat current = *m;')
    driver = inject(driver, 'rc = numeric(', 'double begin = ss_now_sec(); rc = numeric(')
    driver = inject(driver, 'threads, step && reuse);',
                    'threads, step && reuse); double middle = ss_now_sec();')
    driver = inject(driver, 'double ms = 1000 * (ss_now_sec() - start);', r'''
        double end = ss_now_sec(), ms = 1000 * (end - start);
        HyperLUContext *ctx = solver;
        const char *route = ctx->schur ? "schur" :
            (ctx->mf_valid && ctx->mf_dirty) ?
            (ctx->is_complex ? "mf_complex" : ctx->mf_is_ext ? "mf_ext" : "mf_real") :
            ctx->is_complex ? "flat_complex" : "flat_real";
        fprintf(stderr, "PROFILE,%d,%.9f,%.9f,%.9f,%.0f,%.0f,%d,%s\n", step,
                step ? 0 : analysis * 1000, (middle-begin)*1000, (end-middle)*1000,
                ctx->stat[16], ctx->stat[8], (int)ctx->btf_active, route);''')
    (BUILD / "probe.c").write_text(driver)
    src = (ROOT / "hyperlu_analyze.c").read_text()
    anchor = "HyperluOrderCand candidates[7] = {0};"
    variant = inject(src, anchor, anchor + """
    static const int only[] = {ORDERING_AMO2};
    methods = only;
    count = 1;""")
    (BUILD / "amo2.c").write_text(variant)
    for arm, source in zip(ARMS, (ROOT / "hyperlu_analyze.c", BUILD / "amo2.c")):
        subprocess.run(["cc", "-O3", "-fPIC", "-std=gnu11", "-mfma", "-mavx2",
                        "-I.", "-Iinclude", "-Ibenchmarks", BUILD / "probe.c", source,
                        BUILD / "libhyperlu.a", "-pthread", "-lm", "-ldl", "-o", BUILD / arm],
                       check=True, cwd=ROOT)


def main(manifest):
    cases = read_cases([manifest])
    checks = (HERE.parent / "H1-003/inputs.sha256").read_text().splitlines()
    hashes = {name: digest for digest, name in (line.split() for line in checks)}
    if {f"{split}/{name}.mtx" for split, name in cases} != {p for p in hashes if p.startswith("dev/")}:
        raise ValueError("expected complete dev set")
    for (_, name), line in cases.items():
        path = Path(line.split(maxsplit=4)[4].rstrip())
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[f"dev/{name}.mtx"]:
            raise ValueError(name)
    build()
    case = BUILD / "case.list"
    with (BUILD / "steps.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("matrix", "trial", "arm", "status", "step", "ms", "residual",
                         "step_status", "rc", *PHASES))
        for i, ((_, name), line) in enumerate(cases.items()):
            case.write_text(line)
            for trial in range(1, 4):
                for arm in (ARMS if (i + trial) % 2 else ARMS[::-1]):
                    cmd = [BUILD / arm, "hyperlu", case, "1", "10", "1e-6", "1e-8", "refactor"]
                    row, steps, log = run_worker(cmd, ROOT, 90, 10, 1e-8)
                    info = {int(parts[1]): parts[2:] for parts in csv.reader(log.splitlines())
                            if parts and parts[0] == "PROFILE"}
                    for step in steps or [(-1, "", "", "missing", "")]:
                        writer.writerow((name, trial, arm, row["status"], *step,
                                         *info.get(step[0], [""] * len(PHASES))))
                    out.flush()
            print(name, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
