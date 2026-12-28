import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

repo = Path.cwd()
out = Path(__file__).resolve().parent
matrix_dir = Path(sys.argv[1]).resolve()
vendor = Path(sys.argv[2]).resolve()
env = {**os.environ, "MKL_THREADING_LAYER": "GNU", "OPENBLAS_NUM_THREADS": "1",
       "OMP_NUM_THREADS": "1"}
commands = {
    "HyperLU": ((repo / "build/system-bench/hyperlu", "HyperLU"), repo),
    "NICSLU": ((repo / "benchmarks/bench_nicslu", "NICSLU"), vendor / "license"),
}
fields = ("split record solver matrix category difficulty complex order_n input_nnz ordering "
          "Analyze Factor1 Refactor1 Factor4 Refactor4 Solve factor_nnz supernodes relative_residual flops status").split()
with tempfile.TemporaryDirectory() as temp, (out / "runs.csv").open("w", newline="") as stream:
    manifest = Path(temp) / "case.list"
    writer = csv.writer(stream)
    writer.writerow(fields)
    for split in ("dev", "heldout", "blind"):
        for i, line in enumerate((matrix_dir / f"{split}.list").read_text().splitlines()):
            name, category, difficulty, complex_values, path = line.split(maxsplit=4)
            source = (matrix_dir / path).resolve()
            manifest.write_text(f"{name} {category} {difficulty} {complex_values} {source}\n")
            order = list(commands)
            for tag in order[i % len(order):] + order[:i % len(order)]:
                command, cwd = commands[tag]
                full_command = [*command, manifest]
                if tag == "NICSLU":
                    full_command.append(vendor / "linux/lib_centos6_x64_gcc482_fma/int32/libnicslu.so")
                row = None
                try:
                    result = subprocess.run(full_command, env=env, cwd=cwd, capture_output=True,
                                            text=True, timeout=35)
                    status = f"EXIT_{result.returncode}" if result.returncode else "NO_RECORD"
                    if not result.returncode:
                        row = next((r for r in csv.reader(result.stdout.splitlines())
                                    if len(r) == 20 and r[:3] == ["CSV", tag, name]), None)
                except subprocess.TimeoutExpired:
                    status = "TIMEOUT"
                writer.writerow([split, *(row or ["CSV", tag, name, category, difficulty,
                                complex_values, 0, 0, "ERR", *([-1] * 6), 0, 0, 1e9, 0, status])])
                stream.flush()
        print(split, "complete", flush=True)
