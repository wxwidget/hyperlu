/* Independent handles. Rotate their order every step. */
#include <time.h>
#include "hyperlu_internal.h"
#include "mm_loader.h"
#include "test_common.h"

static struct { size_t pos; double value; } edits[32];
static int use_patch, edit_count, reverse;
static double mark_ms, gather_ms;
#include "instrumented.c"
#ifdef TEST_CSC
#include "api.c"
#endif

static void compare(SSMat *m, int trials, double budget)
{
    IHyperLU h[2] = {0};
    double *x[2], *rhs = malloc(m->n * sizeof(double));
    double *orig = malloc(m->nnz * sizeof(double));
    CHECK(rhs && orig && !m->is_cplx && m->nnz >= 32);
    ss_make_rhs(m, rhs);
    memcpy(orig, m->ax, m->nnz * sizeof(double));
    double ref[2], solve[2], err[2];
    double marks[2], prep[2], gather[2];
    _uint_t *ap = (_uint_t *)m->ap, *ai = (_uint_t *)m->ai;
    double *input = m->ax;
    int format = MATRIX_ROW_REAL;
#ifdef TEST_CSC
    /* Transpose the CSR structure to obtain CSC, preserving the matrix.
     * to_row[csc] is used only by the workload generator. */
    _uint_t *to_row, *to_col = malloc(m->nnz*sizeof(*to_col));
    input = malloc(m->nnz*sizeof(double));
    CHECK(input && to_col);
    CHECK(!hyperlu_build_csc_to_csr_map(m->n,ap,ai,&ap,&ai,&to_row));
    for (size_t k=0; k<m->nnz; ++k) to_col[to_row[k]]=k;
    format = MATRIX_COLUMN_REAL;
    _uint_t *inverse = NULL;
#endif
    for (int mode=0; mode<2; ++mode)
    {
        int count = mode ? 32 : 1;
        int steps = mode ? trials : 16;
        memcpy(m->ax, orig, m->nnz * sizeof(double));
#ifdef TEST_CSC
        for (size_t k=0; k<m->nnz; ++k) input[k]=orig[to_row[k]];
#endif
        for (int step=0; step<=steps; ++step)
        {
            size_t slots[32];
            for (int j=0; step && j<count; ++j)
            {
                size_t p = ((size_t)(step-1)*count+j+1)*104729 % m->nnz;
                for (int k=0; k<j; ++k) CHECK(slots[k]!=p);
                m->ax[p] *= 1 + 1e-6 * (1+p%7);
                slots[j] = p;
#ifdef TEST_CSC
                input[to_col[p]] = m->ax[p];
#endif
            }
            for (int pass=0; pass<2; ++pass)
            {
                int i = (pass+step+mode+reverse)%2;
                if (!step) x[i] = malloc(m->n * sizeof(double));
                CHECK(x[i]);
                use_patch = i;
                mark_ms = -1;
                gather_ms = 0;
                prep[i] = 0;
                if (i && step)
                {
                    double begin = ss_now_sec();
                    edit_count = count;
                    for (int j=0; j<count; ++j)
                    {
                        size_t slot = slots[j];
#ifdef TEST_CSC
                        slot = to_col[slot];
                        edits[j].pos = inverse[slot];
#else
                        edits[j].pos = slot;
#endif
                        edits[j].value = input[slot];
                    }
                    prep[i] = 1000 * (ss_now_sec() - begin);
                }
                double t = ss_now_sec();
                if (!step)
                {
                    double *cfg;
                    CHECK(!HyperLU_Initialize(&h[i], &cfg, NULL, NULL));
                    cfg[3] = ORDERING_BEST_SEQUENTIAL;
                    cfg[24] = 1;
                    cfg[25] = budget;
                    CHECK(!HyperLU_Analyze(h[i],m->n,input,ai,ap,
                                          format,NULL,NULL,NULL,NULL));
#ifdef TEST_CSC
                    if (i)
                    {
                        inverse = malloc(m->nnz*sizeof(*inverse));
                        CHECK(inverse);
                        HyperLUContext *ctx = h[i];
                        for (size_t k=0; k<m->nnz; ++k) inverse[ctx->csc_to_csr[k]]=k;
                    }
#endif
                    CHECK(!HyperLU_Factorize(h[i],input,1));
                }
                else CHECK(!HyperLU_ReFactorize(h[i],input,1));
                double u = ss_now_sec();
                CHECK(!HyperLU_Solve(h[i],rhs,x[i]));
                double v = ss_now_sec();
                ref[i] = 1000*(u-t);
                solve[i] = 1000*(v-u);
                HyperLUContext *ctx=h[i];
                HyperluMFPlan *p=ctx->mf_plan;
                CHECK(p && !ctx->mf_is_ext && ctx->mf_dirty);
                CHECK(ctx->mf_snapshot_valid);
                CHECK((p->checkpoint_bytes && p->checkpoint_bytes<=budget*1048576));
                CHECK(!step || mark_ms >= 0);
                gather[i] = gather_ms;
                marks[i] = step ? mark_ms : 0;
                CHECK(!memcmp(p->previous, m->ax, m->nnz*sizeof(double)));
                err[i] = ss_calc_rel_res(m,rhs,x[i]);
                CHECK(err[i] >= 0 && err[i] < 1e-8);
            }
            for (int i=0; i<2; ++i)
            {
                CHECK(!memcmp(x[0],x[i],m->n*sizeof(double)));
                HyperluMFPlan *p=((HyperLUContext *)h[i])->mf_plan;
                printf("%s,%d,%d,%d,%.9f,%.9f,%.17g,%zu,%.9f,%.9f,%zu,%.9f\n",
                       m->name,count,step,i,ref[i],solve[i],err[i],p->checkpoint_bytes,marks[i],prep[i],(size_t)m->nnz,gather[i]);
            }
            fflush(stdout);
        }
#ifdef TEST_CSC
        free(inverse);
#endif
        for (int i=0; i<2; ++i) { HyperLU_Free(h[i]); free(x[i]); }
    }
#ifdef TEST_CSC
    free(input); free(to_col); free(to_row); free(ap); free(ai);
#endif
    free(rhs);
    free(orig);
}

int main(int argc, char **argv)
{
    CHECK(argc==4 && atoi(argv[2])>0 && sizeof(_uint_t)==sizeof(int));
    reverse = getenv("REVERSE") != NULL;
    FILE *f = fopen(argv[1],"r");
    CHECK(f);
    char name[64],cat[32],diff[16],path[4096];
    int complex_input;
    puts("matrix,changes,step,arm,numeric_ms,solve_ms,residual,cache_bytes,mark_ms,prep_ms,nnz,gather_ms");
    while (fscanf(f,"%63s %31s %15s %d %4095[^\n]",name,cat,diff,&complex_input,path)==5)
    {
        SSMat m;
        CHECK(!ss_load_mtx(path,name,cat,diff,&m));
        compare(&m,atoi(argv[2]),atof(argv[3]));
        ss_free_mat(&m);
    }
    fclose(f);
}
