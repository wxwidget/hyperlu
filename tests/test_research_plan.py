"""Check the single-task export and the archived dev pilot without external data."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

DOCS = Path(__file__).resolve().parents[1] / "docs"
sys.path.insert(0, str(DOCS))
from luna import load_cards


class ResearchPlanTests(unittest.TestCase):
    def test_export_just_one_task(self):
        _, cards = load_cards(DOCS / "luna-tasks.md")
        for code, (_, title, _) in cards.items():
            with self.subTest(code=code):
                output = subprocess.check_output(
                    [sys.executable, DOCS / "luna.py", code], text=True)
                self.assertIn(title, output)
                self.assertEqual(output.count("\n## "), 1)
                self.assertIn("result.md", output)

    def test_reject_unavailable_dependency(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tasks.md"
            path.write_text("# test\n## A01 | A02 | task\n范围 动作 验收\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cards(path)

    def test_pilot_replay(self):
        pilot = DOCS / "experiments" / "H1-006"
        replay = [sys.executable, pilot / "replay.py"]
        result = subprocess.check_output(replay, text=True)
        self.assertIn("paired 21 / 21", result)
        self.assertIn("total 1.3306x wins 17", result)
        with TemporaryDirectory() as folder:
            truncated = Path(folder) / "steps.csv"
            rows = (pilot / "steps.csv").read_text().splitlines()
            truncated.write_text("\n".join(rows[:-1]) + "\n")
            result = subprocess.run([*replay, truncated], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("invalid successful run", result.stderr)


if __name__ == "__main__":
    unittest.main()
