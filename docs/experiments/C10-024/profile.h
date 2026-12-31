/* Structural count for a real flat LU. Use a separate diagnostic binary:
 * reading every L edge would otherwise disturb the measured cache state. */
#include "hyperlu_internal.h"

static void profile_factors(const HyperLUContext *ctx)
{
    if (!ctx->use_flat_lu || ctx->is_complex || ctx->mf_dirty)
        return;
    double work = 0;
    for (_uint_t p = 0; p < ctx->lu_l_ap[ctx->n]; ++p)
    {
        _uint_t j = ctx->lu_l_ai[p];
        /* One multiplier and one multiply/subtract per off-diagonal entry. */
        work += 1 + 2.0 * (ctx->lu_u_ap[j + 1] - ctx->lu_u_ap[j] - 1);
    }
    printf("PROFILE,%d,%d,%.0f,%.0f\n", (int)ctx->stat[16], ctx->static_piv_failed, ctx->stat[8], work);
}
