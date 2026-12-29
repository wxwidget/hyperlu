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

int main(void)
{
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
