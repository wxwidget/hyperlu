"""Instrument private copies of the serial Analyze pipeline at f8eb115."""
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1])
for src, points in {
    "api": [("    ret = hyperlu_check_matrix(", "start"),
            ("        ret = hyperlu_discover_matching(", "match"),
            ("        if (ret == HYPERLU_OK &&\n            !hyperlu_reduce_blocks", "blocks"),
            ("        /* Combine matching", "permute"),
            ("    if (!ctx->schur)\n    {\n        ret = hyperlu_build_reordered_b", "symbolic"),
            ("        ret = hyperlu_schur_prepare", "schur"),
            ("    hyperlu_prepare_numeric_plan(ctx", "plan"),
            ("    if (ctx->cfg[0] != 0.0) ctx->stat[0] = hyperlu_now_sec() - t0;\n    return HYPERLU_OK;\n}\n\nstatic int run_parallel_factor", "end")],
    "reduce": [("    _uint_t count = hyperlu_discover_blocks", "scc"),
               ("    if (count <= 1)", "block_order")],
    "analyze": [("    ret = hyperlu_build_sym_pattern(", "graph"),
                ("    /* Step 4: Ordering selection */", "order")],
}.items():
    name = f"hyperlu_{src}.c"
    s = subprocess.check_output(["git", "show", "f8eb115:"+name], text=True)
    for anchor, label in points:
        assert s.count(anchor)==1, anchor
        s = s.replace(anchor, f'    fprintf(stderr, "TIME,{label},%.9f\\n", hyperlu_now_sec());\n'+anchor)
    if src == "analyze":
        anchor = "        if (c->status != HYPERLU_OK || !c->perm) continue;"
        assert s.count(anchor) == 1
        s = s.replace(anchor, anchor + '''
        if (n >= 512)
            fprintf(stderr, "CAND,%d,%d,%u,%u,%d,%.0f,%.0f\\n", block, c->method,
                    (unsigned)n, (unsigned)ap[n], inexpensive_pattern(c, ap[n]),
                    c->pred_nnz, c->pred_flops);''')
    (out/name).write_text(s)
