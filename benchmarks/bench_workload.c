/* Measure a fresh solve and ten subsequent numerical updates. */
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include "hyperlu.h"
#include "mm_loader.h"

static int run(const SSMat *m, int threads)
{
    size_t width = m->is_cplx ? 2 : 1;
    size_t count = (size_t)m->n * width;
    _uint_t *ap = malloc(((size_t)m->n + 1) * sizeof(*ap));
    _uint_t *ai = malloc(m->nnz * sizeof(*ai));
    size_t value_count = m->nnz * width;
    double *ax = malloc(value_count * sizeof(*ax));
    double *b = malloc(count * sizeof(*b));
    double *x = malloc(count * sizeof(*x));
    IHyperLU solver = NULL;
    double first = 0, updates = 0, analyze_ms = 0, max_residual = 0;
    int rc = -1;

    if (!ap || !ai || !ax || !b || !x) goto done;
    for (int i = 0; i <= m->n; ++i) ap[i] = m->ap[i];
    for (size_t i = 0; i < m->nnz; ++i) ai[i] = m->ai[i];
    memcpy(ax, m->ax, value_count * sizeof(*ax));
    ss_make_rhs(m, b);

    double start = ss_now_sec();
    rc = HyperLU_Initialize(&solver, NULL, NULL, NULL);
    if (rc) goto done;
    double analysis_start = ss_now_sec();
    rc = HyperLU_Analyze(solver, m->n, ax, ai, ap,
                         m->is_cplx ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL,
                         NULL, NULL, NULL, NULL);
    analyze_ms = (ss_now_sec() - analysis_start) * 1000;
    if (!rc && threads > 1) rc = HyperLU_CreateThreads(solver, threads);
    if (!rc) rc = HyperLU_Factorize(solver, ax, threads);
    if (!rc) rc = HyperLU_Solve(solver, b, x);
    first = (ss_now_sec() - start) * 1000;

    SSMat current = *m;
    current.ax = ax;
    for (int step = 0; step <= 10 && !rc; ++step)
    {
        if (step)
        {
            /* Vary each stored entry while preserving the sparsity pattern. */
            for (size_t p = 0; p < m->nnz; ++p)
            {
                double scale = 1.0 + 1e-6 * step * (1 + p % 7);
                for (size_t k = 0; k < width; ++k)
                    ax[p * width + k] = scale * m->ax[p * width + k];
            }
            start = ss_now_sec();
            rc = HyperLU_ReFactorize(solver, ax, threads);
            if (!rc) rc = HyperLU_Solve(solver, b, x);
            updates += (ss_now_sec() - start) * 1000;
            if (rc) break;
        }
        for (size_t i = 0; i < count; ++i)
            if (!isfinite(x[i])) rc = -1;
        double residual = ss_calc_rel_res(&current, b, x);
        if (!(residual >= 0 && residual < 1e-8)) rc = -1;
        max_residual = fmax(max_residual, residual);
    }
done:
    printf("%s,%d,%.8f,%.8f,%.8f,%.8f,%.12g,%d\n", m->name, threads,
           analyze_ms, first, updates, first + updates, max_residual, rc);
    if (solver) HyperLU_Free(solver);
    free(ap); free(ai); free(ax); free(b); free(x);
    return rc != 0;
}

int main(int argc, char **argv)
{
    if (argc != 3 || (strcmp(argv[1], "1") && strcmp(argv[1], "4"))) return 2;
    FILE *list = fopen(argv[2], "r");
    if (!list) return 2;
    char name[64], category[32], difficulty[16], path[4096];
    int complex_input, failed = 0;
    while (fscanf(list, "%63s %31s %15s %d %4095s", name, category, difficulty,
                  &complex_input, path) == 5)
    {
        SSMat matrix;
        if (ss_load_mtx(path, name, category, difficulty, &matrix))
        {
            failed = 1;
            break;
        }
        failed |= run(&matrix, atoi(argv[1]));
        ss_free_mat(&matrix);
    }
    fclose(list);
    return failed;
}
