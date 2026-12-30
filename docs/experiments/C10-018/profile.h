/* Include the private plan only in the diagnostic worker. */
#include "hyperlu_mf_real.c"
#include "hyperlu_mf_real_ext.c"
static void profile_plan(HyperLUContext *ctx)
{
    size_t small = 0, inputs = 0, slots = 0, one = 0, nodes = 0, leaves = 0;
    const char *route = "other";
    if (ctx->schur)
        route = "schur";
    else if (ctx->mf_valid && !ctx->mf_is_ext && !ctx->has_static_scale)
    {
        route = "mf";
        HyperluMFPlan *p = ctx->mf_plan;
        nodes = p->nsn;
        for (_uint_t s = 0; s < p->nsn; ++s)
        {
            HyperluMFSN *sn = p->sns + s;
            size_t f = sn->bs + sn->m;
            slots += f * f;
            inputs += sn->nscat;
            small += f <= 8;
            one += sn->bs == 1;
            leaves += !sn->nchild;
        }
    }
    else if (ctx->mf_valid && ctx->mf_is_ext)
    {
        route = "extended";
        HyperluRMFEPlan *p = ctx->mf_plan;
        nodes = p->nsn;
        for (_uint_t s = 0; s < p->nsn; ++s)
        {
            HyperluRMFESN *sn = p->sns + s;
            size_t f = sn->bs + sn->m;
            slots += f * f;
            inputs += sn->sc_cnt;
            small += f <= 8;
            one += sn->bs == 1;
            leaves += !sn->n_child;
        }
    }
    else if (!ctx->mf_valid && ctx->lu_l_ap)
    {
        route = "row";
        nodes = ctx->n;
        for (_uint_t i = 0; i < ctx->n; ++i)
        {
            size_t l = ctx->lu_l_ap[i + 1] - ctx->lu_l_ap[i];
            size_t u = ctx->lu_u_ap[i + 1] - ctx->lu_u_ap[i];
            slots += l + u;
            inputs += ctx->b_ap[i + 1] - ctx->b_ap[i];
            small += l + u <= 8;
            one += u == 1;
            leaves += !l;
        }
    }
    printf("PROFILE,%s,%zu,%zu,%zu,%zu,%zu,%zu\n", route, nodes, small, one, leaves, inputs, slots);
}
