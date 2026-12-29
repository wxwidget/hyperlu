"""Build two identical-layout serial engines. Rotate calls on independent handles."""
from pathlib import Path
import subprocess as sp
import sys

out, lib = map(Path, sys.argv[1:])
(out/'prev.c').write_bytes(sp.check_output(['git','show','3ad7a9d:hyperlu_mf_real.c']))
cc = ['cc','-O3','-mfma','-mavx2','-DHYPERLU_TRY_AMO2','-DHYPERLU_SHORTLIST',
      '-I.','-Iinclude','-Ibenchmarks','-Itests']
sp.run([*cc,'-c',out/'prev.c','-o',out/'prev.o'],check=True)
syms = sp.check_output(['nm','-g','--defined-only',out/'prev.o'],text=True)
names = [r.split()[-1] for r in syms.splitlines() if r.split()[-1].startswith('hyperlu_mf_')]
sp.run(['objcopy',*[f'--redefine-sym={n}=previous_{n}' for n in names],
        out/'prev.o',out/'old.o'],check=True)
sp.run([*cc,Path(__file__).with_suffix('.c'),lib/'hyperlu_analyze.c',out/'old.o',lib/'lib/libhyperlu.a',
        '-Wl,--wrap=hyperlu_mf_factor_serial','-lm','-pthread','-o',out/'paired'],check=True)
