#include "hyperlu_internal.h"

/* Layer 1. Matched column c identifies row col_match[c].
 * Duff and Koster (2001), see REFERENCES.md. */
int hyperlu_discover_matching(HyperLUContext *ctx, const double *csr_ax,
                              _uint_t *row_match, _uint_t *col_match)
{
    _uint_t n = ctx->n, i, sing_row = 0;
    int is_cplx = ctx->is_complex, ret;
    int used_mc64 = 0;
    /* Step 1: Maximum-product weighted matching (MC64) or unweighted transversal */
    if (ctx->cfg[23] != 0.0 && csr_ax)
    {
        ret = hyperlu_mc64_matching(n, ctx->a_ap, ctx->a_ai, csr_ax, is_cplx,
                                 row_match, col_match, ctx->row_scale, ctx->col_scale,
                                 &sing_row, &used_mc64);
    }
    else
    {
        ret = hyperlu_max_matching(n, ctx->a_ap, ctx->a_ai, row_match, col_match, &sing_row);
    }
    if (ret != HYPERLU_OK)
    {
        ctx->stat[18] = (double)sing_row;
        hyperlu_set_err(ctx, "matrix is structurally singular");
        return ret;
    }

    /* Step 2: Static equilibration scaling (MC64 dual scaling OR cfg[5] != 0 Ruiz) */
    ctx->has_static_scale = (used_mc64 || ctx->cfg[5] != 0.0) && csr_ax ? 1 : 0;
    if (ctx->has_static_scale)
    {
        if (used_mc64)
        {
            for (i = 0; i < n; ++i)
            {
                if (hyperlu_is_bad_double(ctx->row_scale[i]) || ctx->row_scale[i] <= 0.0) ctx->row_scale[i] = 1.0;
                if (hyperlu_is_bad_double(ctx->col_scale[i]) || ctx->col_scale[i] <= 0.0) ctx->col_scale[i] = 1.0;
            }
        }
        else
        {
            hyperlu_static_scaling(n, ctx->a_ap, ctx->a_ai, csr_ax, is_cplx,
                                row_match, col_match, ctx->row_scale, ctx->col_scale,
                                (int)ctx->cfg[23]);
        }
    }

    return HYPERLU_OK;
}

/* Tarjan (1972). Keep a dominant component intact for multifrontal LU. */
_uint_t hyperlu_discover_blocks(HyperLUContext *ctx, const _uint_t *col_match,
                                 _uint_t *btf_perm, _uint_t *btf_ptr)
{
    _uint_t n = ctx->n, nblocks = 0;
    if (btf_perm && btf_ptr &&
        hyperlu_btf_scc(n, ctx->a_ap, ctx->a_ai, col_match, btf_perm, btf_ptr, &nblocks) == HYPERLU_OK &&
        nblocks > 1)
    {
        _uint_t bi_chk, max_bs = 0;
        for (bi_chk = 0; bi_chk < nblocks; ++bi_chk)
        {
            _uint_t bsz = btf_ptr[bi_chk + 1] - btf_ptr[bi_chk];
            if (bsz > max_bs) max_bs = bsz;
        }
        /* Skip BTF if a single dominant SCC contains >= 85% of rows (avoids disabling MF
         * on irreducible meshes with a few decoupled boundary/Dirichlet rows). */
        if (n >= 2000 && (double)max_bs >= 0.85 * (double)n)
            nblocks = 1;
    }
    return nblocks;
}
