from pathlib import Path
src = Path('benchmarks/bench_workload.c').read_text()
src = src.replace('int rc = -1;', 'int rc = -1, first_rc = -1, completed = 0;\n    double first_residual = NAN;')
src = src.replace('        if (!(residual >= 0 && residual < 1e-8)) rc = -1;', '''        if (!(residual >= 0 && residual < 1e-8)) rc = -1;
        if (!step) {
            first_rc = rc;
            first_residual = residual;
        } else if (!rc) {
            completed = step;
        }''')
src = src.replace('%.12g,%d\\n', '%.12g,%d,%.12g,%d,%d\\n').replace('max_residual, rc);','max_residual, rc, first_residual, first_rc, completed);')
out = Path('build/cktso-workload')
(out / 'hyperlu.c').write_text(src)
cktso = src.replace('"hyperlu.h"', '"cktso.h"').replace('IHyperLU', 'ICktSo').replace('_uint_t','int')
cktso = cktso.replace('HyperLU_Initialize(&solver, NULL, NULL, NULL)', 'CKTSO_CreateSolver(&solver, NULL, NULL)')
i = cktso.index('    rc = HyperLU_Analyze')
j = cktso.index('    first =', i)
cktso = cktso[:i]+'''    rc = CKTSO_Analyze(solver, m->is_cplx != 0, m->n, ap, ai, ax, threads);
    analyze_ms = (ss_now_sec() - analysis_start) * 1000;
    if (!rc) rc = CKTSO_Factorize(solver, ax, true);
    if (!rc) rc = CKTSO_Solve(solver, b, x, threads == 1, false);
'''+cktso[j:]
cktso = cktso.replace('HyperLU_ReFactorize(solver, ax, threads)', 'CKTSO_Refactorize(solver, ax)').replace('HyperLU_Solve(solver, b, x)', 'CKTSO_Solve(solver, b, x, threads == 1, false)').replace('HyperLU_Free', 'CKTSO_DestroySolver')
(out / 'cktso.c').write_text(cktso)
