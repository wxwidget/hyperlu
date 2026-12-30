"""Optional integration test. Set KLU_DRIVER to the serial workflow executable."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(os.environ.get("KLU_DRIVER"), "requires KLU_DRIVER")
class KluWorkerTest(unittest.TestCase):
    def test_real_and_complex_csr_updates(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            case = root / "input.list"
            matrix = root / "input.mtx"
            for kind, ax in (("real", ["5", "-1", "3", "8"]),
                             ("complex", ["5 1", "-1 2", "3 4", "8 -1"])):
                case.write_text(f"toy Circuit test {int(kind == 'complex')} {matrix}\n")
                matrix.write_text(
                    f"%%MatrixMarket matrix coordinate {kind} general\n2 2 4\n"
                    f"1 1 {ax[0]}\n1 2 {ax[1]}\n2 1 {ax[2]}\n2 2 {ax[3]}\n")
                for mode in ("factor", "refactor"):
                    cmd = [os.environ["KLU_DRIVER"], "klu", case, "1", "3", "0.01", "1e-12", mode]
                    output = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
                    rows = [line.split(",") for line in output.splitlines() if line.startswith("STEP,")]
                    self.assertEqual([int(r[1]) for r in rows], [0, 1, 2, 3])
                    self.assertTrue(all(r[4] == "ok" and float(r[3]) < 1e-12 for r in rows))
            for data in ("2 2 2\n1 1 4\n", "2 2 1\n3 1 1\n", "2 2 2147483648\n"):
                matrix.write_text("%%MatrixMarket matrix coordinate real general\n" + data)
                self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 4)


if __name__ == "__main__":
    unittest.main()
