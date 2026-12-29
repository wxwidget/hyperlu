/* Exercise the private planner without adding a public diagnostic API. */
#include "hyperlu_mf_real.c"
#include "test_common.h"

/* Use exactly representable entries to check the separate destination,
 * vector tails, rank-one zero rows, and disjoint worker ranges. The
 * original front may be overwritten by the portable fallback. */
static void check_final_panel(_uint_t m, _uint_t k)
{
    const _uint_t b0 = 32, bs = b0 + k, ld = ((bs + m + 3) & ~3U);
    const _uint_t stride = (m + 3) & ~3U;
    HyperluMFSN sn = {.bs=bs, .m=m, .m_ld=stride};
    size_t len = (size_t)(bs + m) * ld;
    double *front = malloc(len * sizeof(double));
    double *out = malloc((size_t)m * stride * sizeof(double));
    double *expected = malloc((size_t)m * stride * sizeof(double));
    CHECK(front && out && expected);
    for (size_t q=0; q<len; ++q) front[q] = (double)(q % 13) - 6;
    for (_uint_t i=0; i<m; ++i)
    {
        if (i%3 == 0) front[(bs+i)*ld+b0] = 0;
        for (_uint_t j=0; j<stride; ++j)
        {
            out[i*stride+j] = expected[i*stride+j] = -9999;
            if (j >= m) continue;
            double v = front[(bs+i)*ld+bs+j];
            for (_uint_t t=b0; t<bs; ++t)
                v -= front[(bs+i)*ld+t] * front[t*ld+bs+j];
            expected[i*stride+j] = v;
        }
    }
    /* Execute the last range first, verifying no earlier rows were touched. */
    _uint_t split = m/3;
    mf_finish_cb(front, ld, &sn, b0, out, split, m);
    for (_uint_t q=0; q<split*stride; ++q) CHECK(out[q] == -9999);
    mf_finish_cb(front, ld, &sn, b0, out, 0, split);
    check_vector(out, expected, (size_t)m * stride);
    free(expected);
    free(out);
    free(front);
}

/* Manufacture a full front as [L11; L21] [U11 U12] + diag(0,S).
 * Unit pivots and small integers make each elimination exactly representable.
 * Check D, L, U and S independently, including panels with a partial tail. */
static void check_panel_factor(_uint_t bs, _uint_t m)
{
    const _uint_t width = bs + m, ld = (width + 3U) & ~3U;
    size_t count = (size_t)width * ld;
    double *front = calloc(count, sizeof(double));
    double *factor = calloc(count, sizeof(double));
    double *storage = calloc(count, sizeof(double));
    double *inverse = calloc(bs, sizeof(double));
    CHECK(front && factor && storage && inverse);
    HyperLUContext ctx = {.diag_inv=inverse};
    HyperluMFSN sn = {.bs=bs, .bs_ld=bs, .m=m, .m_ld=m, .D=storage,
        .L=storage+bs*bs, .U=storage+bs*width};
    double *out = storage+bs*width+bs*m;
    for (_uint_t i=0; i<width; ++i)
        for (_uint_t j=0; j<width; ++j)
            factor[i*ld+j] = i==j ? 1.0 : (double)((i*17+j*13+i*j)%5)-2.0;
    for (_uint_t i=0; i<width; ++i)
        for (_uint_t j=0; j<width; ++j)
        {
            if (i>=bs && j>=bs) front[i*ld+j] = factor[i*ld+j];
            for (_uint_t k=0; k<bs && k<=i && k<=j; ++k)
                front[i*ld+j] += factor[i*ld+k] * factor[k*ld+j];
        }
    _uint_t singular = 0;
    CHECK(mf_panel_and_copy(&ctx, NULL, &sn, front, ld, NULL, 1, &singular)==HYPERLU_OK);
    mf_finish_cb(front, ld, &sn, mf_cb_begin(bs,m), out, 0, m);
    for (_uint_t i=0; i<width; ++i)
    {
        const double *left = i<bs ? sn.D+i*bs : sn.L+(i-bs)*bs;
        const double *right = i<bs ? sn.U+i*m : out+(i-bs)*m;
        check_vector(left, factor+i*ld, bs);
        check_vector(right, factor+i*ld+bs, m);
    }
    free(inverse);
    free(storage);
    free(factor);
    free(front);
}

/* Two independent one-column subtrees feed a shared spine pivot.
 * A successful retry after a late singular pivot must rebuild the leaves
 * even when the input matches the last successful snapshot. */
static void check_local_replay(void)
{
    double diag[3], d[3], u[2], l[2], cb[2], stack[1], front[8];
    double ax[] = {2, 1, 1, 4, 1, 1, 10};
    _uint_t children[] = {0,1}, roots[] = {0,1}, spine = 2, rel = 0;
    _uint_t perm[] = {0,1,2};
    HyperluMFScat scatter[] = {{0,0,0},{1,0,1},{2,1,0},
                               {3,0,0},{4,0,1},{5,1,0},{6,0,0}};
    HyperluMFSN nodes[3] = {0};
    for (int i=0; i<2; ++i)
        nodes[i] = (HyperluMFSN){.s0=i, .bs=1, .bs_ld=1, .m=1, .m_ld=1,
            .D=d+i, .U=u+i, .L=l+i, .rel=&rel, .scats=scatter+3*i, .nscat=3,
            .subtree_id=i, .parent=2, .spine_cb=cb+i};
    nodes[2] = (HyperluMFSN){.s0=2, .bs=1, .bs_ld=1, .D=d+2, .nchild=2,
        .parent=HYPERLU_EMPTY, .is_spine=1, .scats=scatter+6, .nscat=1};
    HyperluMFPlan p = {.nsn=3, .sns=nodes, .children=children, .subtrees=roots,
        .n_subtrees=2, .n_spine=1, .spine_order=&spine};
    p.cb_stacks[0]=stack;
    p.front_bufs[0]=front;
    HyperLUContext ctx = {.mf_plan=&p, .row_perm=perm, .diag_inv=diag, .nnz=7};
    ctx.cfg[24]=1;
    mf_plan_local_updates(&p,ctx.nnz);
    CHECK(p.previous && p.task && p.changed);
    roots[0]=1; roots[1]=0; /* simulate the subsequent LPT sort */
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    ctx.mf_dirty=1;
    CHECK(ctx.mf_snapshot_valid && d[2]==9.25);
    ax[0]=4;
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    CHECK(p.changed[0] && !p.changed[1] && p.changed[2] && d[2]==9.5);
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    CHECK(!p.changed[0] && !p.changed[1] && !p.changed[2]);
    ax[0]=2;
    ax[6]=0.75;
    CHECK(hyperlu_mf_factor_serial(&ctx,ax)==HYPERLU_ERR_NUM_SINGULAR);
    CHECK(!ctx.mf_snapshot_valid && ctx.stat[18]==2);
    ax[0]=4;
    ax[6]=10;
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    CHECK(d[0]==4 && d[2]==9.5 && ctx.mf_snapshot_valid);
    ctx.cfg[24]=0;
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    CHECK(!ctx.mf_snapshot_valid);
    free(p.previous);
    free(p.task);
    free(p.changed);
}

/* A two-terminal conductance stamp changes four slots. Both leaves
 * publish a Schur contribution. Check that the cached one is valid even
 * after a later ordinary replay visits only its sibling. */
static void check_rank_path(void)
{
    double diag[3], d[3], u[2], l[2], cb[2], stack[1], front[24];
    double ax[] = {2, -1, -1, 4, -1, -1, 10};
    _uint_t children[] = {0,1}, roots[] = {0,1}, spine = 2, rel = 0;
    _uint_t perm[] = {0,1,2};
    HyperluMFScat scatter[] = {{0,0,0},{1,0,1},{2,1,0},
                               {3,0,0},{4,0,1},{5,1,0},{6,0,0}};
    HyperluMFSN nodes[3] = {0};
    for (int i=0; i<2; ++i)
        nodes[i] = (HyperluMFSN){.s0=i, .bs=1, .bs_ld=1, .m=1, .m_ld=1,
            .D=d+i, .U=u+i, .L=l+i, .cols=&spine, .rel=&rel, .scats=scatter+3*i, .nscat=3,
            .subtree_id=i, .parent=2, .spine_cb=cb+i};
    nodes[2] = (HyperluMFSN){.s0=2, .bs=1, .bs_ld=1, .D=d+2, .nchild=2,
        .parent=HYPERLU_EMPTY, .is_spine=1, .scats=scatter+6, .nscat=1};
    HyperluMFPlan p = {.nsn=3, .sns=nodes, .children=children, .subtrees=roots,
        .n_subtrees=2, .n_spine=1, .spine_order=&spine, .scat_pool=scatter,
        .rank_enabled=1, .max_front_d=24};
    p.cb_stacks[0]=stack;
    p.front_bufs[0]=front;
    p.front_caps[0]=24;
    HyperLUContext ctx = {.mf_plan=&p, .row_perm=perm, .diag_inv=diag, .nnz=7};
    ctx.cfg[24]=ctx.cfg[26]=1;
    mf_plan_local_updates(&p,ctx.nnz);
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    ctx.mf_dirty=1;
    const double delta=1.0/1024;
    ax[0]+=delta; ax[1]-=delta; ax[2]-=delta; ax[6]+=delta;
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    CHECK(p.rank_used==1 && p.rank_steps==1);
    double c=-ax[1]*ax[2]/ax[0];
    CHECK(fabs(cb[0]-c)<1e-14 && fabs(d[2]-(ax[6]+c-0.25))<1e-14);
    CHECK(fabs(diag[2]*d[2]-1)<1e-14);
    ax[3]=8;
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    CHECK(!p.rank_used && !p.changed[0] && fabs(d[2]-(ax[6]+c-0.125))<1e-14);

    /* Trip the pivot guard at the root AFTER modifying leaf 0. The
     * replay must repair the leaf and leave the clean sibling untouched. */
    ax[0]=2; ax[1]=ax[2]=-1; ax[6]=0.625+delta;
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    CHECK(d[2]==delta);
    ax[1]+=2*delta;
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    CHECK(!p.rank_used && !p.changed[1] && d[2]==2*delta && u[0]==ax[1]);
    ax[1]=-1-2*delta;
    CHECK(hyperlu_mf_factor_serial(&ctx,ax)==HYPERLU_ERR_NUM_SINGULAR);
    CHECK(!ctx.mf_snapshot_valid);
    ax[1]=-1; ax[6]=10;
    CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
    CHECK(!p.rank_steps && !p.rank_used && d[2]==9.375);
    for (int i=0; i<65; ++i)
    {
        ax[1] += (i%2 ? -delta : delta);
        CHECK(!hyperlu_mf_factor_serial(&ctx,ax));
        CHECK(p.rank_used==(i<64));
        CHECK(fabs(d[2]-(ax[6]+ax[1]/2-0.125))<1e-14);
    }
    free(p.previous);
    free(p.task);
    free(p.changed);
}

/* Exercise both ends of a comparison block, the partial tail, and the
 * exact sparse/dense boundary. Signed zero must dirty its owner. */
static void check_snapshot_blocks(void)
{
    enum { n = 1027 };
    double values[n] = {0}, previous[n] = {0};
    _uint_t owner[n] = {0};
    unsigned char dirty[2];
    HyperluMFSN nodes[2] = {{.parent=1}, {.parent=HYPERLU_EMPTY}};
    HyperluMFPlan p = {.nsn=2, .sns=nodes, .previous=previous,
                       .task=owner, .changed=dirty};
    values[63] = -0.0;
    CHECK(mf_mark_updates(&p,values,n) && dirty[0] && dirty[1]);
    CHECK(!memcmp(values,previous,sizeof(values)));
    values[64] = 1;
    values[n-1] = 2;
    CHECK(mf_mark_updates(&p,values,n) && dirty[0] && dirty[1]);
    CHECK(!memcmp(values,previous,sizeof(values)));
    CHECK(mf_mark_updates(&p,values,n) && !dirty[0] && !dirty[1]);
    for (int i=0; i<1024; ++i) values[i]=3;
    CHECK(mf_mark_updates(&p,values,n) && !memcmp(values,previous,sizeof(values)));
    for (int i=0; i<1025; ++i) values[i]=4;
    CHECK(!mf_mark_updates(&p,values,n));
    memcpy(previous,values,sizeof(values)); /* full replay commits all values */
    owner[n-1]=HYPERLU_EMPTY;
    values[n-1]=5;
    CHECK(!mf_mark_updates(&p,values,n));
}

/* CSC conversion reuses an internal buffer. After parallel work that buffer
 * can contain newer values than the last successful serial snapshot. */
static void check_snapshot_transition(void)
{
    enum { n = 512 };
    _uint_t ap[n+1], *ai = malloc(n*n*sizeof(*ai));
    double *ax = malloc(n*n*sizeof(*ax)), rhs[n], expected[n];
    CHECK(ai && ax);
    for (int j=0; j<n; ++j)
    {
        ap[j]=j*n;
        for (int i=0; i<n; ++i)
        {
            ai[j*n+i]=i;
            ax[j*n+i]=(i==j) ? 1024 : 1;
        }
        rhs[j]=1024+n-1;
        expected[j]=1;
    }
    ap[n]=n*n;
    IHyperLU h = NULL;
    double *cfg;
    CHECK(!HyperLU_Initialize(&h,&cfg,NULL,NULL));
    CHECK(!HyperLU_CreateThreads(h,2));
    cfg[3]=ORDERING_AMD;
    cfg[13]=0;
    cfg[24]=cfg[26]=1;
    CHECK(!HyperLU_Analyze(h,n,ax,ai,ap,MATRIX_COLUMN_REAL,NULL,NULL,NULL,NULL));
    CHECK(!HyperLU_Factorize(h,ax,1));
    HyperLUContext *ctx = h;
    CHECK(ctx->mf_snapshot_valid);
    ax[1]+=1.0/1024;
    CHECK(!HyperLU_ReFactorize(h,ax,1));
    CHECK(((HyperluMFPlan *)ctx->mf_plan)->rank_used);
    double direct[n];
    memcpy(direct,rhs,sizeof(direct));
    direct[1]+=1.0/1024;
    CHECK(!HyperLU_Solve(h,direct,NULL));
    check_vector(direct,expected,n);
    /* A shared two-node stamp in the first and last columns exercises
     * distant slots, lower/upper entries and the CSC permutation. */
    const double g=1.0/2048;
    for (int sign=1; sign>=-1; sign-=2)
    {
        ax[0]+=sign*g;
        ax[n-1]-=sign*g;
        ax[n*(n-1)]-=sign*g;
        ax[n*n-1]+=sign*g;
        CHECK(!HyperLU_ReFactorize(h,ax,1));
        CHECK(((HyperluMFPlan *)ctx->mf_plan)->rank_used);
        for (int i=0; i<n; ++i) expected[i]=1.0+i%5;
        for (int i=0; i<n; ++i)
        {
            direct[i]=0;
            for (int j=0; j<n; ++j) direct[i]+=ax[j*n+i]*expected[j];
        }
        CHECK(!HyperLU_Solve(h,direct,NULL));
        check_vector(direct,expected,n);
    }
    /* Four disjoint devices, including non-adjacent slots. Each pair
     * contributes exactly one signed rectangle in permuted coordinates. */
    HyperluMFPlan *plan=ctx->mf_plan;
    for (int sign=1; sign>=-1; sign-=2)
    {
        for (int k=0; k<4; ++k)
        {
            int a=k*17, b=n-1-k*11;
            double change=sign*g*(k+1);
            ax[a*n+a]+=change; ax[b*n+b]+=change;
            ax[a*n+b]-=change; ax[b*n+a]-=change;
        }
        CHECK(!HyperLU_ReFactorize(h,ax,1));
        CHECK(plan->rank_used==4 && plan->rank_count==16);
        for (int i=0; i<n; ++i)
        {
            direct[i]=0;
            for (int j=0; j<n; ++j) direct[i]+=ax[j*n+i]*expected[j];
        }
        CHECK(!HyperLU_Solve(h,direct,NULL));
        check_vector(direct,expected,n);
    }
    /* Two devices sharing a node stamp the same diagonal twice. The
     * combined matrix has seven changes and three independent row writes. */
    for (int sign=1; sign>=-1; sign-=2)
    {
        for (int j=1; j<=2; ++j)
        {
            ax[0]+=sign*g;
            ax[j]-=sign*g;
            ax[n*j]-=sign*g;
            ax[n*j+j]+=sign*g;
        }
        CHECK(!HyperLU_ReFactorize(h,ax,1));
        CHECK(plan->rank_count==7 && plan->rank_used==3);
        for (int i=0; i<n; ++i)
        {
            direct[i]=0;
            for (int j=0; j<n; ++j) direct[i]+=ax[j*n+i]*expected[j];
        }
        CHECK(!HyperLU_Solve(h,direct,NULL));
        check_vector(direct,expected,n);
    }
    /* A nonmatching rectangle must keep the actual deltas. */
    ax[0]+=g; ax[n]-=g; ax[1]-=g; ax[n+1]+=2*g;
    CHECK(!HyperLU_ReFactorize(h,ax,1));
    CHECK(plan->rank_used==2);
    ax[0]-=g; ax[n]+=g; ax[1]+=g; ax[n+1]-=2*g;
    CHECK(!HyperLU_ReFactorize(h,ax,1));
    for (int j=0; j<17; ++j) ax[j]+=g;
    CHECK(!HyperLU_ReFactorize(h,ax,1) && !plan->rank_used);
    for (int j=0; j<17; ++j) ax[j]-=g;
    CHECK(!HyperLU_ReFactorize(h,ax,1) && !plan->rank_used);
    for (int i=0; i<n; ++i) expected[i]=1;
    ax[1]=3;
    CHECK(!HyperLU_ReFactorize(h,ax,1));
    CHECK(ctx->mf_snapshot_valid);
    /* Force early exit after the first 1024 changed positions. Then undo
     * just the final position, which a partial snapshot would miss. */
    for (int i=0; i<1024; ++i) ax[i]+=1;
    ax[n*n-1]+=1;
    CHECK(!HyperLU_ReFactorize(h,ax,1));
    ax[n*n-1]-=1;
    CHECK(!HyperLU_ReFactorize(h,ax,1));
    double check[n];
    for (int i=0; i<n; ++i) check[i]=rhs[i]+2;
    check[1]+=2;
    CHECK(!HyperLU_Solve(h,check,NULL));
    check_vector(check,expected,n);
    for (int i=0; i<1024; ++i) ax[i]-=1;
    CHECK(!HyperLU_ReFactorize(h,ax,1));
    ax[1]=7;
    CHECK(!HyperLU_ReFactorize(h,ax,2));
    CHECK(!ctx->mf_snapshot_valid);
    ax[1]=3;
    CHECK(!HyperLU_ReFactorize(h,ax,1));
    rhs[1]+=2;
    CHECK(!HyperLU_Solve(h,rhs,NULL));
    check_vector(rhs,expected,n);
    HyperLU_Free(h);
    free(ax);
    free(ai);
}

/* Two dense 6-by-6 leaves share one separator. A one-double budget must
 * retain only the higher-scoring child, even though it is visited last. */
static void check_internal_checkpoint(void)
{
    enum { entries = 38, nnz = entries*2 + 1 };
    double values[nnz] = {0}, inverse[13], d[73], l[12], u[12];
    double stack[2], front[56];
    _uint_t children[] = {0,1}, root = 2, rel = 0, perm[13];
    HyperluMFScat scat[nnz];
    HyperluMFSN nodes[3] = {0};
    for (int i=0; i<13; ++i) perm[i]=i;
    for (int i=0; i<2; ++i)
    {
        int base = i*entries;
        for (int j=0; j<36; ++j)
        {
            scat[base+j]=(HyperluMFScat){base+j,j/6,j%6};
            if (j%7==0) values[base+j]=2;
        }
        scat[base+36]=(HyperluMFScat){base+36,0,6};
        scat[base+37]=(HyperluMFScat){base+37,6,0};
        values[base+36]=values[base+37]=1;
        nodes[i]=(HyperluMFSN){.s0=6*i,.bs=6,.bs_ld=6,.m=1,.m_ld=1,
            .D=d+36*i,.U=u+6*i,.L=l+6*i,.rel=&rel,.scats=scat+base,
            .nscat=entries,.parent=2,.self_flops=100+i,.cb_offset=i};
    }
    values[nnz-1]=10;
    scat[nnz-1]=(HyperluMFScat){nnz-1,0,0};
    nodes[2]=(HyperluMFSN){.s0=12,.bs=1,.bs_ld=1,.D=d+72,.nchild=2,
        .parent=HYPERLU_EMPTY,.scats=scat+nnz-1,.nscat=1};
    HyperluMFPlan p={.nsn=3,.sns=nodes,.children=children,.subtrees=&root,.n_subtrees=1};
    p.cb_stacks[0]=stack;
    p.front_bufs[0]=front;
    HyperLUContext ctx={.mf_plan=&p,.row_perm=perm,.diag_inv=inverse,.nnz=nnz};
    ctx.cfg[24]=1;
    mf_plan_local_updates(&p,nnz);
    CHECK(p.task && p.task[0]==root);
    mf_plan_checkpoints(&p,nnz,7.0/1048576);
    CHECK(!p.checkpoint_pool && p.task[0]==root);
    mf_plan_checkpoints(&p,nnz,8.0/1048576);
    CHECK(p.checkpoint_bytes==8 && nodes[1].spine_cb && !nodes[0].spine_cb);
    CHECK(!hyperlu_mf_factor_serial(&ctx,values));
    ctx.mf_dirty=1;
    CHECK(d[72]==9);
    stack[1]=NAN;
    values[0]=4;
    CHECK(!hyperlu_mf_factor_serial(&ctx,values));
    CHECK(p.partial_replay && p.changed[0] && !p.changed[1] && p.changed[2]);
    CHECK(d[72]==9.25 && isnan(stack[1]));
    values[entries]=4;
    values[nnz-1]=0.5;
    CHECK(hyperlu_mf_factor_serial(&ctx,values)==HYPERLU_ERR_NUM_SINGULAR);
    values[entries]=2;
    values[nnz-1]=10;
    CHECK(!hyperlu_mf_factor_serial(&ctx,values));
    CHECK(!p.partial_replay && d[72]==9.25 && *nodes[1].spine_cb==-0.5);
    free(p.checkpoint_pool);
    free(p.previous);
    free(p.task);
    free(p.changed);
}

int main(void)
{
    check_local_replay();
    check_rank_path();
    check_internal_checkpoint();
    check_snapshot_blocks();
    check_snapshot_transition();
    const _uint_t widths[] = {1,7,8,9,16,23,24,25,31,47,53,191,192,193,217};
    for (size_t i=0; i<sizeof(widths)/sizeof(*widths); ++i)
    {
        check_final_panel(widths[i], 1);
        check_final_panel(widths[i], 7);
        check_final_panel(widths[i], 32);
    }
    check_panel_factor(33, 127);
    check_panel_factor(64, 128);
    check_panel_factor(95, 131);
    check_panel_factor(97, 193);
    check_panel_factor(161, 255);
    /* 65 children used to trigger a malloc at every numeric replay.
     * Each contributes -1/d to the root pivot. The root has a successor
     * on the spine and must publish its result outside the worker stack. */
    enum { leaves = 65 };
    HyperluMFSN nodes[leaves + 1] = {0};
    _uint_t children[leaves], rel = 0, singular = 0, perm[leaves+1];
    double diag[leaves+1], d[leaves+1], l[leaves+1], u[leaves+1];
    double stack[leaves], front[8], output = 0;
    HyperluMFScat scatter[] = {{0,0,0}, {1,0,1}, {1,1,0}};
    double values[] = {1, 1, 100};
    HyperLUContext ctx = {.diag_inv=diag, .row_perm=perm};
    HyperluMFPlan plan = {.sns=nodes, .children=children};
    plan.cb_stacks[0] = stack;
    plan.front_bufs[0] = front;
    for (_uint_t i=0; i<=leaves; ++i)
    {
        perm[i] = i;
        if (i<leaves) children[i] = i;
        nodes[i] = (HyperluMFSN){.s0=i, .bs=1, .bs_ld=1, .m=1, .m_ld=1,
            .rel=&rel, .scats=scatter, .nscat=3, .D=d+i, .U=u+i, .L=l+i};
    }
    HyperluMFScat root_scatter[] = {{2,0,0}, {1,0,1}, {1,1,0}};
    nodes[leaves].scats = root_scatter;
    nodes[leaves].nchild = leaves;
    nodes[leaves].spine_cb = &output;
    size_t peak = 0;
    mf_plan_cb_stack(&plan, leaves, 0, &peak);
    CHECK(peak == leaves);
    for (int i=0; i<leaves; ++i) CHECK(nodes[i].cb_offset == (size_t)i);
    for (int step=1; step<=2; ++step)
    {
        values[0] = step;
        CHECK(mf_run_subtree(&ctx,&plan,leaves,0,values,1,&singular)==HYPERLU_OK);
        double pivot = 100.0 - (double)leaves/step;
        CHECK(d[leaves] == pivot);
        double expected = -1.0/pivot;
        check_vector(&output, &expected, 1);
    }
    values[0] = 0;
    CHECK(mf_run_subtree(&ctx,&plan,leaves,0,values,1,&singular)==HYPERLU_ERR_NUM_SINGULAR);
    CHECK(singular == 0);
}
