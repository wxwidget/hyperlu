"""Download a separate circuit validation set without changing the main lists."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
from download_suitesparse import SUITE, download_one

root = Path(sys.argv[1])
cases = (("Sandia", "ASIC_100k"), ("Sandia", "ASIC_320ks"),
         ("Rajat", "rajat26"), ("Rajat", "rajat29"))
lines = []
for group, name in cases:
    _, row = download_one(("validation", "Circuit", "Hard", 0, group, name), root)
    lines.append(row)
(root / "validation.list").write_text("".join(lines))


large = {"G2_circuit", "torso2", "bcircuit", "apache1", "lung2", "poisson3Db"}
lines = []
for _, category, level, kind, group, name in SUITE:
    if name in large:
        _, row = download_one(("large", category, level, kind, group, name), root)
        lines.append(row)
assert len(lines) == len(large)
(root / "large.list").write_text("".join(lines))
