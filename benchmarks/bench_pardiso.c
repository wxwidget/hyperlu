/* Intel oneMKL PARDISO benchmark using the LP64 C interface. */
#include <mkl.h>
#include <time.h>
#include "mm_loader.h"

_Static_assert(sizeof(MKL_INT) == sizeof(int), "Build with the oneMKL LP64 interface");
_Static_assert(sizeof(MKL_Complex16) == 2 * sizeof(double),
               "Complex entries must use interleaved real and imaginary doubles");

typedef struct {
    void *pt[64];
    MKL_INT iparm[64];
    MKL_INT mtype;
} PardisoState;

static MKL_INT run_phase(PardisoState *state, const SSMat *m, MKL_INT phase,
                         double *b, double *x)
{
    MKL_INT maxfct = 1, mnum = 1, n = m->n, nrhs = 1, msglvl = 0, error = 0;
    MKL_INT perm = 0; /* Ignored when iparm[4] is zero. */
    pardiso(state->pt, &maxfct, &mnum, &state->mtype, &phase, &n,
            m->ax, m->ap, m->ai, &perm, &nrhs, state->iparm, &msglvl,
            b, x, &error);
    return error;
}

static void run_one(const SSMat *m)
{
    size_t entries = (size_t)m->n * (m->is_cplx ? 2 : 1);
    double *b = malloc(entries * sizeof(*b));
    double *x = calloc(entries, sizeof(*x));
    double ana = -1, factor[2] = {-1, -1}, solve = -1, relres = 1e9;
    double flops = 0;
    long long factor_nnz = 0;
    char status[48] = "OOM";
    if (!b || !x)
        goto report;
    ss_make_rhs(m, b);
    strcpy(status, "OK");

    for (int pass = 0; pass < 2; ++pass) {
        PardisoState state = {.mtype = m->is_cplx ? 13 : 11};
        mkl_set_num_threads_local(pass == 0 ? 1 : 4);
        pardisoinit(state.pt, &state.mtype, state.iparm);
        state.iparm[0] = 1;
        state.iparm[7] = 0; /* Time triangular solves without iterative refinement. */
        state.iparm[17] = -1;
        state.iparm[18] = -1;
        state.iparm[34] = 1; /* Zero-based CSR. */
        MKL_INT phase = 11;
        double start = ss_now_sec();
        MKL_INT error = run_phase(&state, m, phase, b, x);
        if (pass == 1)
            ana = (ss_now_sec() - start) * 1e3;
        if (!error) {
            flops = state.iparm[18] > 0 ? state.iparm[18] * 1e6 : 0;
            int reps = (m->nnz > 1000000 || flops > 1e10) ? 2 : (flops > 1e8 ? 3 : 5);
            phase = 22;
            for (int r = 0; r < reps; ++r) {
                start = ss_now_sec();
                error = run_phase(&state, m, phase, b, x);
                double elapsed = (ss_now_sec() - start) * 1e3;
                if (error) {
                    factor[pass] = -1;
                    break;
                }
                if (factor[pass] < 0 || elapsed < factor[pass])
                    factor[pass] = elapsed;
            }
        }
        if (!error && pass == 1) {
            factor_nnz = state.iparm[17] > 0 ? state.iparm[17] : 0;
            int solves = m->nnz > 500000 ? 5 : 20;
            int batches = flops > 1e10 ? 1 : 3;
            phase = 33;
            for (int r = 0; r < batches; ++r) {
                start = ss_now_sec();
                for (int k = 0; k < solves && !error; ++k)
                    error = run_phase(&state, m, phase, b, x);
                double elapsed = (ss_now_sec() - start) * 1e3 / solves;
                if (error) {
                    solve = -1;
                    break;
                }
                if (solve < 0 || elapsed < solve)
                    solve = elapsed;
            }
        } else if (!error) {
            phase = 33;
            error = run_phase(&state, m, phase, b, x);
        }
        if (!error) {
            double residual = ss_calc_rel_res(m, b, x);
            relres = pass == 0 ? residual : fmax(relres, residual);
            if (!isfinite(residual) || residual >= 1e-8)
                strcpy(status, "RESIDUAL");
        }
        run_phase(&state, m, -1, b, x);
        if (error)
            snprintf(status, sizeof(status), "phase%d_%d", (int)phase, (int)error);
        if (strcmp(status, "OK") != 0)
            break;
    }
    mkl_set_num_threads_local(0);

report:
    printf("CSV,PARDISO,%s,%s,%s,%d,%d,%zu,MKL,%.3f,%.3f,-1,%.3f,-1,%.4f,%lld,0,%.3e,%.0f,%s\n",
           m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz, ana,
           factor[0], factor[1], solve, factor_nnz, relres, flops, status);
    free(b);
    free(x);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <list_file>\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "r");
    if (!fp) {
        perror(argv[1]);
        return 1;
    }
    if (mkl_set_interface_layer(MKL_INTERFACE_LP64) < 0) {
        fprintf(stderr, "Unable to select oneMKL LP64\n");
        fclose(fp);
        return 1;
    }
    mkl_set_dynamic(0);
    char name[64], cat[32], diff[16], path[512];
    int is_complex;
    while (fscanf(fp, "%63s %31s %15s %d %511s", name, cat, diff, &is_complex, path) == 5) {
        SSMat m;
        if (ss_load_mtx(path, name, cat, diff, &m) == 0) {
            run_one(&m);
            ss_free_mat(&m);
        } else {
            printf("CSV,PARDISO,%s,%s,%s,%d,0,0,LOADERR,-1,-1,-1,-1,-1,-1,0,0,1e9,0,LOADERR\n",
                   name, cat, diff, is_complex);
        }
    }
    fclose(fp);
    return 0;
}
