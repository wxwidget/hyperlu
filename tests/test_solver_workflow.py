"""Regression tests for benchmark coverage and paired timing."""
import csv
import math
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from solver_workflow import run_worker, summarize


class WorkflowTests(unittest.TestCase):
    def test_correction_comparison_is_explicit(self):
        script = Path(__file__).resolve().parents[1] / "benchmarks/solver_workflow.py"
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            driver = root / "worker"
            driver.write_text('#!/bin/sh\ntest "$7" = correct || exit 2\necho STEP,0,1,0,ok,0\n')
            driver.chmod(0o700)
            manifest = root / "dev.list"
            manifest.write_text("toy circuit easy 0 dev.list\n")
            cmd = [sys.executable, script, "--driver", driver, "--reference-driver", driver,
                   "--lists", manifest, "--out", root, "--updates", "0", "--threads", "1"]
            bad = subprocess.run([*cmd, "--compare-corrections"], capture_output=True)
            self.assertEqual(bad.returncode, 2)
            for flags, expected in (([], "0"), (["--compare-corrections"], "1")):
                subprocess.run([*cmd, "--update-mode", "correct", *flags], check=True,
                               capture_output=True)
                with (root / "comparisons.csv").open() as stream:
                    self.assertEqual(next(csv.DictReader(stream))["pairs"], expected)

    def test_reference_uses_hyperlu_protocol(self):
        script = Path(__file__).resolve().parents[1] / "benchmarks/solver_workflow.py"
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "dev.list"
            manifest.write_text("toy circuit easy 0 dev.list\n")
            for name, ms in (("base", 2), ("new", 1)):
                driver = root / name
                driver.write_text("#!/bin/sh\n"
                                  'test "$1" = hyperlu || exit 2\n'
                                  f"echo STEP,0,{ms},1e-14,ok,0\n")
                driver.chmod(0o700)
            subprocess.run([sys.executable, script, "--driver", root / "new",
                            "--reference-driver", root / "base", "--lists", manifest,
                            "--out", root, "--threads", "1", "--trials", "2",
                            "--updates", "0"], check=True, capture_output=True)
            with (root / "comparisons.csv").open() as stream:
                row = next(csv.DictReader(stream))
                self.assertEqual(row["baseline"], "reference")
                self.assertEqual(float(row["speedup"]), 2.0)

    def test_serial_klu_is_paired_once_with_each_thread_count(self):
        case = ("circuits", "toy")
        times = {("hyperlu", 2): 4, ("hyperlu", 4): 2, ("klu", 1): 8}
        records = {(case, solver, thread, 0): {"first": value}
                   for (solver, thread), value in times.items()}
        coverage, ratios = summarize(records, [case], ["hyperlu", "klu"], [2, 4], 1, 0)
        self.assertEqual([r["threads"] for r in coverage
                          if r["solver"] == "klu" and r["split"] == "all"], [1])
        self.assertEqual([(r["baseline_threads"], r["threads"], r["speedup"]) for r in ratios
                          if r["baseline"] == "klu" and r["split"] == "all"],
                         [(1, 2, 2), (1, 4, 4)])

    def test_phase_output_and_legacy_worker(self):
        for extra in ("", 'print("PHASE,0,1,2,3");'):
            cmd = [sys.executable, "-c", extra + 'print("STEP,0,6,0,ok,0")']
            phases = []
            row, _, _ = run_worker(cmd, None, 5, 0, 1e-8, phases)
            self.assertEqual(row["status"], "ok")
            self.assertEqual(phases, [(0, 1, 2, 3)] if extra else [])

    def test_timeout_preserves_first_solution(self):
        command = [sys.executable, "-c",
                   'import time; print("STEP,0,2,1e-15,ok,0", flush=True); time.sleep(10)']
        row, steps, _ = run_worker(command, None, 1, 1, 1e-8)
        self.assertEqual(row["status"], "timeout")
        self.assertEqual(row["first"], 2)
        self.assertEqual(row["completed_updates"], 0)
        self.assertIsNone(row["complete"])
        self.assertEqual(len(steps), 1)

    def test_residual_failure_excludes_update(self):
        command = [sys.executable, "-c",
                   'print("STEP,0,2,1e-15,ok,0"); print("STEP,1,3,5e-8,residual,-1"); raise SystemExit(1)']
        row, _, _ = run_worker(command, None, 5, 1, 1e-8)
        self.assertEqual(row["status"], "residual")
        self.assertEqual(row["first"], 2)
        self.assertIsNone(row["updates"])
        self.assertIsNone(row["complete"])

    def test_coverage_uses_all_trials_and_speedup_uses_pairs(self):
        fixtures = [("dev", "a"), ("dev", "b"), ("dev", "c")]
        records = {}
        for matrix, cktso_time in zip(fixtures, (2, 8, 10)):
            for trial in (0, 1):
                for solver, total in (("hyperlu", 1), ("cktso", cktso_time)):
                    records[matrix, solver, 1, trial] = dict(first=total, updates=total, complete=total)
        records[fixtures[-1], "cktso", 1, 1]["complete"] = None
        coverage, speedups = summarize(records, fixtures, ["hyperlu", "cktso"], [1], 2, 1)
        row = next(r for r in coverage if (r["split"], r["mode"], r["solver"]) == ("dev", "complete", "cktso"))
        self.assertEqual((row["solved"], row["cases"]), (2, 3))
        ratio = next(r for r in speedups if (r["split"], r["mode"]) == ("dev", "complete"))
        self.assertEqual(ratio["pairs"], 2)
        self.assertAlmostEqual(ratio["speedup"], math.sqrt(2 * 8))


if __name__ == "__main__":
    unittest.main()
