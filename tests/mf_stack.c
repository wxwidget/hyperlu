/* Exercise the private planner without adding a public diagnostic API. */
#include "hyperlu_mf_real.c"
#include "test_common.h"

int main(void)
{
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
