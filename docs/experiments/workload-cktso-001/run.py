import csv
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent
lists = Path('/workspace/nicslu/hyperlu/benchmarks/data')
library = Path('/workspace/scratch/cktso/rocky8_x64_gcc850')
fields = 'matrix threads analyze_ms first_ms updates_ms total_ms max_residual status first_residual first_status completed'.split()

with (root / 'runs.csv').open('w', newline='') as f, tempfile.TemporaryDirectory() as tmp, (root/'stderr.log').open('w') as log:
    writer = csv.writer(f)
    writer.writerow(['split', 'solver', *fields])
    manifest = Path(tmp) / 'case.list'
    for split in ('dev', 'heldout', 'blind'):
        for i, line in enumerate((lists / f'{split}.list').read_text().splitlines()):
            manifest.write_text(line+'\n')
            name = line.split()[0]
            arms = ['hyperlu', 'cktso']
            if i % 2: arms.reverse()
            for solver in arms:
                try:
                    run = subprocess.run([str(root / solver), '4', manifest], cwd=library, capture_output=True, text=True, timeout=90)
                    row = next((r.split(',') for r in reversed(run.stdout.splitlines())
                                if r.startswith(name+',') and len(r.split(',')) == len(fields)), None)
                    failure = f'exit_{run.returncode}'
                    if run.stderr: print(split, name, solver, run.stderr, file=log, flush=True)
                except subprocess.TimeoutExpired:
                    row, failure = None, 'timeout'
                if row is None:
                    row = [name, '4', '', '', '', '', '', failure, '', failure, '0']
                writer.writerow([split, solver, *row])
                f.flush()
        print(split, 'complete', flush=True)
