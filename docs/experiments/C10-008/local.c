/* Two independent handles. Compare identical updates in alternating order. */
#include <time.h>
#include "hyperlu_internal.h"
#include "mm_loader.h"
#include "test_common.h"

static void compare(SSMat *m, int trials)
{
    IHyperLU h[2] = {0};
    double *x[2], *rhs = malloc(m->n * sizeof(double));
    double *orig = malloc(m->nnz * sizeof(double));
    CHECK(rhs && orig && !m->is_cplx && m->nnz >= 32);
    ss_make_rhs(m, rhs);
    memcpy(orig, m->ax, m->nnz * sizeof(double));
    double ref[2], solve[2], err[2];
    const int sizes[] = {1,32,-1};
    for (int mode=0; mode<3; ++mode)
    {
        int count = sizes[mode];
        memcpy(m->ax, orig, m->nnz * sizeof(double));
        for (int step=0; step<=trials; ++step)
        {
            if (step && count<0)
                for (size_t p=0; p<m->nnz; ++p)
                    m->ax[p] = orig[p] * (1 + 1e-6 * step * (1+p%7));
            if (step && count>0)
                for (int j=0; j<count; ++j)
                {
                    size_t p = ((size_t)(step-1)*count+j+1)*104729 % m->nnz;
                    m->ax[p] *= 1 + 1e-6 * (1+p%7);
                }
            for (int pass=0; pass<2; ++pass)
            {
                int i = (pass+step+mode)%2;
                if (!step) x[i] = malloc(m->n * sizeof(double));
                CHECK(x[i]);
                double t = ss_now_sec();
                if (!step)
                {
                    double *cfg;
                    CHECK(!HyperLU_Initialize(&h[i], &cfg, NULL, NULL));
                    cfg[3] = ORDERING_BEST_SEQUENTIAL;
                    cfg[24] = i;
                    CHECK(!HyperLU_Analyze(h[i],m->n,m->ax,(_uint_t *)m->ai,(_uint_t *)m->ap,
                                          MATRIX_ROW_REAL,NULL,NULL,NULL,NULL));
                    CHECK(!HyperLU_Factorize(h[i],m->ax,1));
                }
                else CHECK(!HyperLU_ReFactorize(h[i],m->ax,1));
                double u = ss_now_sec();
                CHECK(!HyperLU_Solve(h[i],rhs,x[i]));
                double v = ss_now_sec();
                ref[i] = 1000*(u-t);
                solve[i] = 1000*(v-u);
                CHECK(!i || ((HyperLUContext *)h[i])->mf_snapshot_valid);
                err[i] = ss_calc_rel_res(m,rhs,x[i]);
                CHECK(err[i] >= 0 && err[i] < 1e-8);
            }
            CHECK(!memcmp(x[0], x[1], m->n * sizeof(double)));
            printf("%s,%d,%d,%.9f,%.9f,%.9f,%.9f,%.17g\n",
                   m->name,count,step,ref[0],ref[1],solve[0],solve[1],err[1]);
            fflush(stdout);
        }
        for (int i=0; i<2; ++i) { HyperLU_Free(h[i]); free(x[i]); }
    }
    free(rhs);
    free(orig);
}

int main(int argc, char **argv)
{
    CHECK(argc==3 && atoi(argv[2])>0 && sizeof(_uint_t)==sizeof(int));
    FILE *f = fopen(argv[1],"r");
    CHECK(f);
    char name[64],cat[32],diff[16],path[4096];
    int complex_input;
    puts("matrix,changes,step,full_ms,local_ms,full_solve_ms,local_solve_ms,residual");
    while (fscanf(f,"%63s %31s %15s %d %4095[^\n]",name,cat,diff,&complex_input,path)==5)
    {
        SSMat m;
        CHECK(!ss_load_mtx(path,name,cat,diff,&m));
        compare(&m,atoi(argv[2]));
        ss_free_mat(&m);
    }
    fclose(f);
}
