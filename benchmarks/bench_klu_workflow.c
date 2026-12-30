/* KLU worker for solver_workflow.py. One trial per process, always serial. */
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include <stdbool.h>
#include <suitesparse/klu.h>
#include "mm_loader.h"

static bool run(SSMat *m, int updates, double perturb, double tolerance, bool reuse)
{
    const size_t width = m->is_cplx ? 2 : 1;
    const size_t count = width * m->n;
    const size_t values = width * m->nnz;
    int *cp = calloc((size_t)m->n + 1, sizeof(int));
    int *ci = malloc(m->nnz * sizeof(int));
    int *slot = malloc(m->nnz * sizeof(int));
    double *cx = malloc(values * sizeof(double));
    double *ax = malloc(values * sizeof(double));
    double *rhs = malloc(count * sizeof(double));
    double *x = malloc(count * sizeof(double));
    klu_common common;
    klu_symbolic *sym = NULL;
    klu_numeric *num = NULL;
    bool ok = false;
    if (!cp || !ci || !slot || !cx || !ax || !rhs || !x)
        goto done;

    /* Build the CSC permutation outside solve timing. Perturb by CSR
     * slot even for complex entries, so all backends receive the same A. */
    for (size_t p = 0; p < m->nnz; ++p)
        ++cp[m->ai[p] + 1];
    for (int i = 0; i < m->n; ++i)
        cp[i + 1] += cp[i];
    for (int i = 0; i < m->n; ++i)
        for (int p = m->ap[i]; p < m->ap[i + 1]; ++p)
        {
            slot[p] = cp[m->ai[p]]++;
            ci[slot[p]] = i;
        }
    for (int i = m->n; i > 0; --i)
        cp[i] = cp[i - 1];
    cp[0] = 0;
    ss_make_rhs(m, rhs);
    SSMat current = *m;
    current.ax = ax;
    for (int step = 0; step <= updates; ++step)
    {
        for (size_t p = 0; p < m->nnz; ++p)
        {
            double scale = 1 + perturb * step * (1 + p % 7);
            for (size_t k = 0; k < width; ++k)
                cx[width * slot[p] + k] = ax[width * p + k] = scale * m->ax[width * p + k];
        }
        const char *stage = "analyze";
        double start = ss_now_sec();
        if (!step)
        {
            klu_defaults(&common);
            sym = klu_analyze(m->n, cp, ci, &common);
        }
        ok = sym != NULL;
        double begin = ss_now_sec();
        if (ok && step && reuse)
        {
            stage = "refactor";
            ok = m->is_cplx ? klu_z_refactor(cp, ci, cx, sym, num, &common)
                            : klu_refactor(cp, ci, cx, sym, num, &common);
        }
        else if (ok)
        {
            stage = "factor";
            if (num)
            {
                if (m->is_cplx)
                    klu_z_free_numeric(&num, &common);
                else
                    klu_free_numeric(&num, &common);
            }
            num = m->is_cplx ? klu_z_factor(cp, ci, cx, sym, &common)
                             : klu_factor(cp, ci, cx, sym, &common);
            ok = num != NULL;
        }
        double mid = ss_now_sec();
        if (ok)
        {
            stage = "solve";
            memcpy(x, rhs, count * sizeof(double));
            ok = m->is_cplx ? klu_z_solve(sym, num, m->n, 1, x, &common)
                            : klu_solve(sym, num, m->n, 1, x, &common);
        }
        double end = ss_now_sec();
        double residual = NAN;
        if (ok)
        {
            stage = "residual";
            residual = ss_calc_rel_res(&current, rhs, x);
            ok = residual >= 0 && residual < tolerance;
        }
        printf("PHASE,%d,%.9f,%.9f,%.9f\n", step, 1000 * (begin - start), 1000 * (mid - begin),
               1000 * (end - mid));
        printf("STEP,%d,%.9f,%.17g,%s,%d\n", step, 1000 * (end - start), residual, ok ? "ok" : stage,
               common.status);
        fflush(stdout);
        if (!ok)
            break;
    }
done:
    if (num)
    {
        if (m->is_cplx)
            klu_z_free_numeric(&num, &common);
        else
            klu_free_numeric(&num, &common);
    }
    if (sym)
        klu_free_symbolic(&sym, &common);
    free(cp);
    free(ci);
    free(slot);
    free(cx);
    free(ax);
    free(rhs);
    free(x);
    return ok;
}

int main(int argc, char **argv)
{
    if (argc != 8 || strcmp(argv[1], "klu") || atoi(argv[3]) != 1)
        return 2;
    bool reuse = !strcmp(argv[7], "refactor");
    if (!reuse && strcmp(argv[7], "factor"))
        return 2;
    FILE *list = fopen(argv[2], "r");
    if (!list)
        return 2;
    char name[64], category[32], difficulty[16], path[4096];
    int complex_input;
    bool read_case = fscanf(list, "%63s %31s %15s %d %4095[^\n]", name, category, difficulty,
                            &complex_input, path) == 5;
    fclose(list);
    SSMat m;
    if (!read_case || ss_load_mtx(path, name, category, difficulty, &m))
        return 4;
    bool ok = run(&m, atoi(argv[4]), atof(argv[5]), atof(argv[6]), reuse);
    ss_free_mat(&m);
    return ok ? 0 : 1;
}
