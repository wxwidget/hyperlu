/* Independent handles. Rotate their order every step. */
#include <time.h>
#include "hyperlu_mf_real.c"
#include "mm_loader.h"
#include "test_common.h"

/* Estimated flops actually visited. A non-retained child is regenerated
 * whenever its parent is visited, even if its own input is unchanged. */
static double visited(const HyperluMFPlan *p, _uint_t s, int fine)
{
    const HyperluMFSN *sn = &p->sns[s];
    double total = sn->self_flops;
    for (_uint_t j=0; j<sn->nchild; ++j)
    {
        _uint_t c = p->children[sn->ch_off+j];
        if (fine && p->sns[c].spine_cb && !p->changed[c]) continue;
        total += visited(p,c,fine);
    }
    return total;
}

static double fraction(const HyperluMFPlan *p, int fine)
{
    double total=0, run=0;
    for (_uint_t s=0; s<p->nsn; ++s) total+=p->sns[s].self_flops;
    for (_uint_t j=0; j<p->n_subtrees; ++j)
    {
        _uint_t s=p->subtrees[j];
        if (p->changed[s]) run+=visited(p,s,fine);
    }
    for (_uint_t j=0; j<p->n_spine; ++j)
    {
        _uint_t s=p->spine_order[j];
        if (p->changed[s]) run+=p->sns[s].self_flops;
    }
    return run/total;
}

static void compare(SSMat *m, int trials, double budget)
{
    IHyperLU h[3] = {0};
    double *x[3], *rhs = malloc(m->n * sizeof(double));
    double *orig = malloc(m->nnz * sizeof(double));
    CHECK(rhs && orig && !m->is_cplx && m->nnz >= 32);
    ss_make_rhs(m, rhs);
    memcpy(orig, m->ax, m->nnz * sizeof(double));
    double ref[3], solve[3], err[3], work[3];
    const int sizes[] = {1,32,-1};
    for (int mode=0; mode<3; ++mode)
    {
        int count = sizes[mode];
        int steps = count==32 ? trials : 4;
        memcpy(m->ax, orig, m->nnz * sizeof(double));
        for (int step=0; step<=steps; ++step)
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
            for (int pass=0; pass<3; ++pass)
            {
                int i = (pass+step+mode)%3;
                if (!step) x[i] = malloc(m->n * sizeof(double));
                CHECK(x[i]);
                double t = ss_now_sec();
                if (!step)
                {
                    double *cfg;
                    CHECK(!HyperLU_Initialize(&h[i], &cfg, NULL, NULL));
                    cfg[3] = ORDERING_BEST_SEQUENTIAL;
                    cfg[24] = i != 0;
                    cfg[25] = i == 2 ? budget : 0;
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
                HyperLUContext *ctx=h[i];
                HyperluMFPlan *p=ctx->mf_plan;
                CHECK(p && !ctx->mf_is_ext && ctx->mf_dirty);
                CHECK(!i || ctx->mf_snapshot_valid);
                CHECK(i!=2 || (p->checkpoint_bytes && p->checkpoint_bytes<=budget*1048576));
                work[i]=i && step && count>0 ? fraction(p,i==2) : 1;
                err[i] = ss_calc_rel_res(m,rhs,x[i]);
                CHECK(err[i] >= 0 && err[i] < 1e-8);
            }
            for (int i=0; i<3; ++i)
            {
                CHECK(!memcmp(x[0],x[i],m->n*sizeof(double)));
                HyperluMFPlan *p=((HyperLUContext *)h[i])->mf_plan;
                printf("%s,%d,%d,%d,%.9f,%.9f,%.17g,%zu,%.9f\n",
                       m->name,count,step,i,ref[i],solve[i],err[i],p->checkpoint_bytes,work[i]);
            }
            fflush(stdout);
        }
        for (int i=0; i<3; ++i) { HyperLU_Free(h[i]); free(x[i]); }
    }
    free(rhs);
    free(orig);
}

int main(int argc, char **argv)
{
    CHECK(argc==4 && atoi(argv[2])>0 && sizeof(_uint_t)==sizeof(int));
    FILE *f = fopen(argv[1],"r");
    CHECK(f);
    char name[64],cat[32],diff[16],path[4096];
    int complex_input;
    puts("matrix,changes,step,arm,numeric_ms,solve_ms,residual,cache_bytes,work_fraction");
    while (fscanf(f,"%63s %31s %15s %d %4095[^\n]",name,cat,diff,&complex_input,path)==5)
    {
        SSMat m;
        CHECK(!ss_load_mtx(path,name,cat,diff,&m));
        compare(&m,atoi(argv[2]),atof(argv[3]));
        ss_free_mat(&m);
    }
    fclose(f);
}
