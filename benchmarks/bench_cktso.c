/*
 * Live benchmark runner for CKTSO (dynamic loading via dlopen).
 *
 * Usage:
 *   ./bench_cktso <TAG> <list_file> [path/to/libcktso.so]
 *
 * If libcktso.so path is omitted, checks $CKTSO_LIB environment variable,
 * then falls back to "libcktso.so" on the dynamic linker search path.
 * Uses the 32-bit index C API from CKTSO 20261123.
 * Outputs the exact same CSV schema as bench_hyperlu and bench_suitesparse.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <dlfcn.h>
#include <stdbool.h>
#include "mm_loader.h"

typedef void *ICktsoSolver;
typedef int (*cktso_create_t)(ICktsoSolver *, int **, const long long **);
typedef int (*cktso_analyze_t)(ICktsoSolver, bool, int, const int *, const int *, const double *, int);
typedef int (*cktso_factor_t)(ICktsoSolver, const double *, bool);
typedef int (*cktso_refactor_t)(ICktsoSolver, const double *);
typedef int (*cktso_solve_t)(ICktsoSolver, const double *, double *, bool, bool);
typedef int (*cktso_destroy_t)(ICktsoSolver);

static cktso_create_t   c_create;
static cktso_analyze_t  c_analyze;
static cktso_factor_t   c_factor;
static cktso_refactor_t c_refactor;
static cktso_solve_t    c_solve;
static cktso_destroy_t  c_destroy;

static int load_cktso(const char *path) {
    void *h = dlopen(path, RTLD_NOW);
    if (!h) {
        fprintf(stderr, "[bench_cktso] dlopen(%s) failed: %s\n", path, dlerror());
        return -1;
    }
    c_create   = (cktso_create_t)dlsym(h, "CKTSO_CreateSolver");
    c_analyze  = (cktso_analyze_t)dlsym(h, "CKTSO_Analyze");
    c_factor   = (cktso_factor_t)dlsym(h, "CKTSO_Factorize");
    c_refactor = (cktso_refactor_t)dlsym(h, "CKTSO_Refactorize");
    c_solve    = (cktso_solve_t)dlsym(h, "CKTSO_Solve");
    c_destroy  = (cktso_destroy_t)dlsym(h, "CKTSO_DestroySolver");
    if (!c_create || !c_analyze || !c_factor || !c_refactor || !c_solve || !c_destroy) {
        fprintf(stderr, "[bench_cktso] Missing required CKTSO_* symbols in %s\n", path);
        return -2;
    }
    return 0;
}

static void run_one(const SSMat *m, const char *tag) {
    size_t esz = m->is_cplx ? 2 : 1;
    double *b = (double *)malloc((size_t)m->n * esz * sizeof(double));
    double *x = (double *)malloc((size_t)m->n * esz * sizeof(double));
    if (!b || !x) {
        printf("CSV,%s,%s,%s,%s,%d,%d,%zu,ERR,-1,-1,-1,-1,-1,-1,0,0,1e9,0,OOM\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz);
        free(b);
        free(x);
        return;
    }
    ss_make_rhs(m, b);
    memset(x, 0, (size_t)m->n * esz * sizeof(double));

    double factor_ms[2] = {-1.0, -1.0};
    double refactor_ms[2] = {-1.0, -1.0};
    double ana_ms = -1.0, sol_ms = -1.0, relres = 1e9;
    long long nnz_lu = 0, sn = 0, flops = 0;
    int ord = 0, err = 0;
    const char *stage = "OK";

    for (int pass = 0; pass < 2; ++pass) {
        int threads = pass == 0 ? 1 : 4;
        ICktsoSolver s = NULL;
        const long long *oparm = NULL;
        err = c_create(&s, NULL, &oparm);
        if (err != 0) { stage = "init"; break; }

        double start = ss_now_sec();
        err = c_analyze(s, m->is_cplx != 0, m->n, m->ap, m->ai, m->ax, threads);
        if (pass == 1) ana_ms = (ss_now_sec() - start) * 1e3;
        stage = "ana";

        if (err == 0) {
            flops = oparm[17];
            int reps = (m->nnz > 1000000 || flops > 1e10) ? 2 : (flops > 1e8 ? 3 : 5);
            stage = "factor";
            for (int r = 0; r < reps; ++r) {
                start = ss_now_sec();
                err = c_factor(s, m->ax, true);
                if (err != 0) { factor_ms[pass] = -1.0; break; }
                double dt = (ss_now_sec() - start) * 1e3;
                if (factor_ms[pass] < 0.0 || dt < factor_ms[pass]) factor_ms[pass] = dt;
            }
            if (err == 0) {
                stage = "refactor";
                for (int r = 0; r < reps; ++r) {
                    start = ss_now_sec();
                    err = c_refactor(s, m->ax);
                    if (err != 0) { refactor_ms[pass] = -1.0; break; }
                    double dt = (ss_now_sec() - start) * 1e3;
                    if (refactor_ms[pass] < 0.0 || dt < refactor_ms[pass]) refactor_ms[pass] = dt;
                }
            }
            if (err == 0 && pass == 1) {
                stage = "solve";
                int sreps = m->nnz > 500000 ? 5 : 20;
                int batches = flops > 1e10 ? 1 : 3;
                for (int r = 0; r < batches; ++r) {
                    start = ss_now_sec();
                    for (int k = 0; k < sreps; ++k) {
                        err = c_solve(s, b, x, false, false);
                        if (err != 0) break;
                    }
                    if (err != 0) { sol_ms = -1.0; break; }
                    double dt = (ss_now_sec() - start) * 1e3 / sreps;
                    if (sol_ms < 0.0 || dt < sol_ms) sol_ms = dt;
                }
                if (err == 0) relres = ss_calc_rel_res(m, b, x);
                nnz_lu = oparm[5] + oparm[6];
                sn = oparm[7];
                ord = (int)oparm[8];
            }
        }
        c_destroy(s);
        if (err != 0) break;
    }

    char status[32] = "OK";
    if (err != 0) snprintf(status, sizeof(status), "%s_%d", stage, err);
    printf("CSV,%s,%s,%s,%s,%d,%d,%zu,CKTSO_%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%lld,%lld,%.3e,%lld,%s\n",
           tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz, ord,
           ana_ms, factor_ms[0], refactor_ms[0], factor_ms[1], refactor_ms[1],
           sol_ms, nnz_lu, sn, relres, flops, status);
    fflush(stdout);

    free(b); free(x);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <TAG> <list_file> [libcktso.so]\n", argv[0]);
        return 1;
    }
    const char *tag = argv[1];
    const char *libpath = (argc >= 4) ? argv[3] : getenv("CKTSO_LIB");
    if (!libpath || !*libpath) libpath = "libcktso.so";

    if (load_cktso(libpath) != 0) {
        fprintf(stderr, "Hint: pass path to libcktso.so as arg 3 or set CKTSO_LIB=/path/to/libcktso.so\n");
        return 2;
    }

    FILE *fp = fopen(argv[2], "r");
    if (!fp) { fprintf(stderr, "Cannot open list %s\n", argv[2]); return 1; }
    char name[64], cat[32], diff[16], path[512];
    int is_c = 0;
    while (fscanf(fp, "%63s %31s %15s %d %511s", name, cat, diff, &is_c, path) == 5) {
        SSMat m;
        if (ss_load_mtx(path, name, cat, diff, &m) == 0) {
            run_one(&m, tag);
            ss_free_mat(&m);
        } else {
            printf("CSV,%s,%s,%s,%s,%d,0,0,LOADERR,-1,-1,-1,-1,-1,-1,0,0,1e9,0,LOADERR\n",
                   tag, name, cat, diff, is_c);
        }
    }
    fclose(fp);
    return 0;
}
