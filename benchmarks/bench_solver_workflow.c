#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include "hyperlu.h"
#include "mm_loader.h"
#include "cktso_loader.h"
#include "correction.h"

static int numeric(void *solver, bool cktso, const double *ax, int threads, bool reuse)
{
    if (cktso)
        return reuse ? c_refactor(solver, ax) : c_factor(solver, ax, true);
    return reuse ? HyperLU_ReFactorize(solver, ax, threads)
                 : HyperLU_Factorize(solver, ax, threads);
}

static bool run(SSMat *m, bool cktso, int threads, int updates, double perturb,
                double tolerance, bool reuse, bool correct)
{
    const size_t width = m->is_cplx ? 2 : 1;
    const size_t count = (size_t)m->n * width;
    const size_t value_count = m->nnz * width;
    double *ax = malloc(value_count * sizeof(*ax));
    double *rhs = malloc(count * sizeof(*rhs));
    double *x = malloc(count * sizeof(*x));
    _uint_t *ap = NULL, *ai = NULL;
    void *solver = NULL;
    double *history = NULL;
    int rc = -1;
    const char *stage = "allocation";
    if (!ax || !rhs || !x) goto done;
    if (!cktso)
    {
        ap = malloc(((size_t)m->n + 1) * sizeof(*ap));
        ai = malloc(m->nnz * sizeof(*ai));
        if (!ap || !ai) goto done;
        for (int k = 0; k <= m->n; ++k) ap[k] = m->ap[k];
        for (size_t k = 0; k < m->nnz; ++k) ai[k] = m->ai[k];
    }
    memcpy(ax, m->ax, value_count * sizeof(*ax));
    ss_make_rhs(m, rhs);

    for (size_t k = 0; k < count; ++k) x[k] = NAN;
    double start = ss_now_sec();
    bool attempt = correct;
    if (correct)
    {
        history = calloc(count, 3 * sizeof(double));
        if (!history) goto done;
    }
    stage = "initialize";
    if (cktso)
        rc = c_create(&solver, NULL, NULL);
    else
    {
        double *cfg;
        rc = HyperLU_Initialize(&solver, &cfg, NULL, NULL);
        if (!rc)
        {
            cfg[3] = threads == 1 ? ORDERING_BEST_SEQUENTIAL : ORDERING_BEST_PARALLEL;
            if (threads > 1)
            {
                stage = "thread_setup";
                rc = HyperLU_CreateThreads(solver, threads);
            }
        }
    }
    if (rc) goto done;
    stage = "analyze";
    rc = cktso ? c_analyze(solver, m->is_cplx, m->n, m->ap, m->ai, ax, threads)
               : HyperLU_Analyze(solver, m->n, ax, ai, ap,
                                 m->is_cplx ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL,
                                 NULL, NULL, NULL, NULL);
    if (rc) goto done;

    SSMat current = *m;
    current.ax = ax;
    for (int step = 0; step <= updates; ++step)
    {
        if (step)
        {
            for (size_t p = 0; p < m->nnz; ++p)
            {
                double scale = 1 + perturb * step * (1 + p % 7);
                for (size_t k = 0; k < width; ++k)
                    ax[p * width + k] = scale * m->ax[p * width + k];
            }
            if (!correct) for (size_t k = 0; k < count; ++k) x[k] = NAN;
            start = ss_now_sec();
        }
        double begin = ss_now_sec(), mid = begin;
        int corrections = -1;
        if (attempt && step)
        {
            corrections = try_correction(solver, &current, rhs, x, history, history + 2 * count,
                                         step, tolerance);
            if (corrections < 0) attempt = false;
        }
        else if (correct && step)
        {
            corrections = -2;
            reuse = true;
        }
        if (corrections < 0)
        {
            stage = step && reuse ? "refactor" : "factor";
            rc = numeric(solver, cktso, ax, threads, step && reuse);
            mid = ss_now_sec();
            if (!rc)
            {
                stage = "solve";
                rc = cktso ? c_solve(solver, rhs, x, threads == 1, false)
                           : HyperLU_Solve(solver, rhs, x);
            }
        }
        double ms = 1000 * (ss_now_sec() - start);
        if (!correct)
            printf("PHASE,%d,%.9f,%.9f,%.9f\n", step, 1000 * (begin - start),
                   1000 * (mid - begin), ms - 1000 * (mid - start));
        if (correct && step) fprintf(stderr, "CORRECTION,%d,%d\n", step, corrections);
        double residual = NAN;
        if (!rc)
        {
            residual = ss_calc_rel_res(&current, rhs, x);
            if (!(residual >= 0 && residual < tolerance))
            {
                stage = "residual";
                rc = -1;
            }
        }
        printf("STEP,%d,%.9f,%.17g,%s,%d\n", step, ms, residual, rc ? stage : "ok", rc);
        fflush(stdout);
        if (rc) break;
    }
    stage = NULL;

done:
    if (stage) printf("STEP,0,0,nan,%s,%d\n", stage, rc);
    if (solver)
    {
        if (cktso) c_destroy(solver);
        else HyperLU_Free(solver);
    }
    free(history);
    free(ap); free(ai); free(ax); free(rhs); free(x);
    return !rc;
}

int main(int argc, char **argv)
{
    if (argc < 8 || argc > 9) return 2;
    bool cktso = !strcmp(argv[1], "cktso");
    if ((cktso && argc != 9) || (!cktso && (argc != 8 || strcmp(argv[1], "hyperlu"))))
        return 2;
    bool reuse = !strcmp(argv[7], "refactor");
    bool correct = !cktso && !strcmp(argv[7], "correct");
    if (!reuse && !correct && strcmp(argv[7], "factor")) return 2;
    if (cktso && load_cktso(argv[8])) return 3;

    FILE *list = fopen(argv[2], "r");
    if (!list) return 2;
    char name[64], category[32], difficulty[16], path[4096];
    int complex_input;
    bool read_case = fscanf(list, "%63s %31s %15s %d %4095[^\n]", name, category,
                            difficulty, &complex_input, path) == 5;
    fclose(list);
    SSMat matrix;
    if (!read_case || ss_load_mtx(path, name, category, difficulty, &matrix)) return 4;
    bool ok = run(&matrix, cktso, atoi(argv[3]), atoi(argv[4]), atof(argv[5]), atof(argv[6]), reuse, correct);
    ss_free_mat(&matrix);
    return ok ? 0 : 1;
}
