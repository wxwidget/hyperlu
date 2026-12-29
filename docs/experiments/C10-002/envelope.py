"""Compare fixed-order symbolic work with and without the symmetric envelope."""
from pathlib import Path
import csv
import subprocess
import sys

sys.path.insert(0, "benchmarks")
from solver_workflow import read_cases

out = Path(sys.argv[1]).resolve()
with (out/"profile.csv").open() as stream:
    targets = {row["matrix"] for row in csv.DictReader(stream) if float(row["dense_ops"]) > 0}
symbolic = Path("hyperlu_symbolic.c").read_text()
anchor = "SYM_LU_COMMIT:"
assert symbolic.count(anchor) == 1
symbolic = symbolic.replace(anchor,anchor+r"""
    {
        double ops=0;
        for(size_t p=0; p<l_pos; ++p){
            _uint_t j=l_ai[p];
            ops+=1+2.0*(u_ap[j+1]-u_ap[j]-1);
        }
        /* Stop at the first committed pattern. This is never a timed solve. */
        fprintf(stderr,"%d,%zu,%zu,%.0f\n",symmetric_pattern,l_pos,u_pos,ops);
        fwrite(ctx->row_perm,sizeof(_uint_t),n,stdout);
        fwrite(ctx->col_perm,sizeof(_uint_t),n,stdout);
        exit(0);
    }
""")
for label in ["standard","exact"]:
    if label == "exact":
        pos=symbolic.index("if (ctx->etree)",symbolic.index("int hyperlu_symbolic_lu_static("))
        symbolic=symbolic[:pos]+symbolic[pos:].replace("if (ctx->etree)","if (0)",1)
    (out/"sym.c").write_text(symbolic)
    subprocess.run(["cc","-O3","-mfma","-mavx2","-I.","-Iinclude","-Ibenchmarks",
                    "benchmarks/bench_solver_workflow.c",out/"sym.c",sys.argv[3],
                    "-o",out/label,"-ldl","-lm","-pthread"],check=True)
with (out/"work.csv").open("w") as stream:
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(["matrix","path","symmetric","L_strict","U","ops"])
    for (_,name),line in read_cases([Path(sys.argv[2])]).items():
        if name not in targets:
            continue
        (out/"one.list").write_text(line)
        orders=[]
        for label in ["standard","exact"]:
            r=subprocess.run([out/label,"hyperlu",out/"one.list","1","0","1e-6","1e-8","refactor"],
                             check=True,capture_output=True,timeout=90)
            fields=r.stderr.decode().strip().split(",")
            if len(fields)!=4 or not r.stdout: raise ValueError(name)
            orders.append(r.stdout)
            writer.writerow([name,label,*fields])
        if orders[0]!=orders[1]: raise ValueError("permutation changed")
