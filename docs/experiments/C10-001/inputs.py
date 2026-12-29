"""Verify both manifest membership and Matrix Market file hashes."""
import csv
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "benchmarks"))
from solver_workflow import read_cases


def prepare(data, panel):
    cases = read_cases([data/f"{s}.list" for s in ("dev","heldout","blind")])
    rows = list(csv.DictReader((HERE/"cases.csv").read_text().splitlines()))
    hashes = {p: h for h,p in (line.split() for line in
              (HERE.parent/"H1-003/inputs.sha256").read_text().splitlines())}
    if list(cases) != [(r["split"],r["matrix"]) for r in rows]:
        raise ValueError("different benchmark membership or order")
    selected = {}
    for (split, name), case in cases.items():
        _, category, difficulty, _, path = case.strip().split(maxsplit=4)
        digest = hashlib.sha256()
        with open(path,"rb") as f:
            for chunk in iter(lambda:f.read(1<<20), b""):
                digest.update(chunk)
        if digest.hexdigest() != hashes[f"{split}/{name}.mtx"]:
            raise ValueError(name)
        if split == "dev" and difficulty == "Medium":
            selected.setdefault(category,case)
    panel.write_text("".join(selected.values()))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
