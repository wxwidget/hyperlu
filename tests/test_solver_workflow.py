"""Regression tests for benchmark coverage and paired timing."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from solver_workflow import run_worker, summarize


class WorkflowTests(unittest.TestCase):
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
