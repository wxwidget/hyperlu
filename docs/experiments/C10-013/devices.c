/* Synthetic two-terminal stamps, alternating paired runs on independent LU
 * handles. The comparison disables packing only, keeping the same solver. */
#include <time.h>
static int unpacked;
#include "paired_engine.c"
#include "old_solve.c"
#include "mm_loader.h"
#include "test_common.h"

typedef struct { int slot[4]; double g; } Stamp;

static int locate(const SSMat *m, int i, int j)
{
    for (int q=m->ap[i]; q<m->ap[i+1]; ++q)
        if (m->ai[q]==j) return q;
    return -1;
}

/* Use a power of two to separate exact stamp compression from rounding
 * of a decimal device value. Require disjoint nodes in each step. */
static void select_stamps(const SSMat *m, int step, Stamp *stamps)
{
    int used[8], count=0;
    for (int k=0; k<m->n && count<4; ++k)
    {
        int i=(int)(((size_t)step*104729+k)%m->n);
        for (int q=m->ap[i]; q<m->ap[i+1]; ++q)
        {
            int j=m->ai[q], ok=i!=j;
            for (int t=0; t<2*count; ++t) if (used[t]==i || used[t]==j) ok=0;
            if (!ok) continue;
            Stamp s={{locate(m,i,i),q,locate(m,j,i),locate(m,j,j)},0};
            double min_abs=INFINITY;
            for (int t=0; t<4; ++t)
            {
                if (s.slot[t]<0) { ok=0; break; }
                min_abs=fmin(min_abs,fabs(m->ax[s.slot[t]]));
            }
            if (!ok || min_abs==0) continue;
            s.g=ldexp(1.0,ilogb(min_abs)-20);
            if (!(s.g>0)) continue;
            for (int t=0; t<4; ++t)
            {
                double v=m->ax[s.slot[t]], d=(t==0 || t==3) ? s.g : -s.g;
                if ((v+d)-v!=d) ok=0;
            }
            if (!ok) continue;
            used[2*count]=i; used[2*count+1]=j;
            stamps[count++]=s;
            break;
        }
    }
    CHECK(count==4);
}

static void run(SSMat *m, FILE *solves)
{
    IHyperLU h[2]={0};
    double *rhs=malloc(m->n*sizeof(double)), *x=malloc(m->n*sizeof(double));
    CHECK(rhs && x && !m->is_cplx);
    ss_make_rhs(m,rhs);
    for (int i=0; i<2; ++i)
    {
        double *cfg;
        CHECK(!HyperLU_Initialize(&h[i],&cfg,NULL,NULL));
        cfg[3]=ORDERING_BEST_SEQUENTIAL;
        cfg[24]=cfg[26]=cfg[27]=1;
        cfg[25]=64;
        CHECK(!HyperLU_Analyze(h[i],m->n,m->ax,(_uint_t*)m->ai,(_uint_t*)m->ap,
                               MATRIX_ROW_REAL,NULL,NULL,NULL,NULL));
        CHECK(!HyperLU_Factorize(h[i],m->ax,1));
        CHECK(((HyperLUContext*)h[i])->mf_snapshot_valid);
    }
    /* Isolate the triangular kernel on one identical set of factors. */
    for (int t=0; t<16; ++t)
        for (int pass=0; pass<2; ++pass)
        {
            int i=(t+pass)%2;
            double start=ss_now_sec();
            CHECK(!(i ? hyperlu_mf_solve_real(h[0],rhs,x,0) : old_solve(h[0],rhs,x,0)));
            double ms=1000*(ss_now_sec()-start);
            double err=ss_calc_rel_res(m,rhs,x);
            CHECK(err>=0 && err<1e-12);
            fprintf(solves,"%s,%d,%d,%.9f,%.17g\n",m->name,t,i,ms,err);
        }
    fflush(solves);
    for (int step=0; step<24; ++step)
    {
        Stamp stamps[4];
        int devices=1<<(step%3);
        select_stamps(m,step+1,stamps);
        for (int j=0; j<devices; ++j)
            for (int k=0; k<4; ++k)
                m->ax[stamps[j].slot[k]]+=(k==0 || k==3) ? stamps[j].g : -stamps[j].g;
        for (int pass=0; pass<2; ++pass)
        {
            int i=(step+pass)%2;
            unpacked=!i;
            HyperLUContext *ctx=h[i];
            double start=ss_now_sec();
            CHECK(!HyperLU_ReFactorize(ctx,m->ax,1));
            double mid=ss_now_sec();
            CHECK(!(i ? hyperlu_mf_solve_real(ctx,rhs,x,0) : old_solve(ctx,rhs,x,0)));
            double end=ss_now_sec();
            HyperluMFPlan *p=ctx->mf_plan;
            double err=ss_calc_rel_res(m,rhs,x);
            CHECK(err>=0 && err<1e-12);
            CHECK(!memcmp(p->previous,m->ax,m->nnz*sizeof(double)));
            printf("%s,%d,%d,%d,%d,%.9f,%.9f,%.17g\n",m->name,step,devices,i,
                   p->rank_used,1000*(mid-start),1000*(end-mid),err);
        }
        fflush(stdout);
    }
    for (int i=0; i<2; ++i) HyperLU_Free(h[i]);
    free(rhs); free(x);
}

int main(int argc, char **argv)
{
    CHECK(argc==3 && sizeof(_uint_t)==sizeof(int));
    FILE *f=fopen(argv[1],"r");
    FILE *solves=fopen(argv[2],"w");
    CHECK(f && solves);
    fputs("matrix,step,candidate,ms,residual\n",solves);
    char name[64],cat[32],diff[16],path[4096];
    int complex_input;
    puts("matrix,step,devices,candidate,ranks,refactor_ms,solve_ms,residual");
    while (fscanf(f,"%63s %31s %15s %d %4095[^\n]",name,cat,diff,&complex_input,path)==5)
    {
        SSMat m;
        CHECK(!ss_load_mtx(path,name,cat,diff,&m));
        run(&m,solves);
        ss_free_mat(&m);
    }
    fclose(f);
    fclose(solves);
}
