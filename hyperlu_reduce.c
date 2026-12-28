#include "hyperlu_internal.h"

/* Layer 2. Retain only the preceding nontrivial SCC during one Analyze.
 * The local vertex order matters for tie breaking. Equal edge counts
 * alone are insufficient, so compare the entire ordered adjacency. */
typedef struct {
    _uint_t n;
    _uint_t *ap, *ai, *perm;
    double flops, nnz;
} BlockOrder;

static void release_block(BlockOrder *block)
{
    free(block->ap);
    free(block->ai);
    free(block->perm);
}

static int same_graph(const BlockOrder *a, const BlockOrder *b)
{
    return a->n == b->n &&
           a->ap[a->n] == b->ap[b->n] &&
           !memcmp(a->ap, b->ap, ((size_t)a->n + 1) * sizeof(*a->ap)) &&
           !memcmp(a->ai, b->ai, (size_t)a->ap[a->n] * sizeof(*a->ai));
}

/* Only internal edges belong to this graph. Cross-block entries remain
 * in F for the numerical plan (Davis & Natarajan, 2010). */
static int build_block_graph(const HyperLUContext *ctx, const _uint_t *match,
                             const _uint_t *vertices, _uint_t *local, BlockOrder *block)
{
    _uint_t n = block->n;
    size_t capacity = 0;
    for (_uint_t k = 0; k < n; ++k)
    {
        _uint_t row = match[vertices[k]];
        capacity += ctx->a_ap[row + 1] - ctx->a_ap[row];
    }
    _uint_t *ap = malloc(((size_t)n + 1) * sizeof(*ap));
    _uint_t *ai = malloc((capacity ? capacity : 1) * sizeof(*ai));
    if (!ap || !ai)
    {
        free(ap);
        free(ai);
        return HYPERLU_ERR_OOM;
    }
    for (_uint_t k = 0; k < n; ++k) local[vertices[k]] = k;
    ap[0] = 0;
    _uint_t used = 0;
    for (_uint_t k = 0; k < n; ++k)
    {
        _uint_t row = match[vertices[k]];
        for (_uint_t p = ctx->a_ap[row]; p < ctx->a_ap[row + 1]; ++p)
        {
            _uint_t col = local[ctx->a_ai[p]];
            if (col != HYPERLU_EMPTY) ai[used++] = col;
        }
        ap[k + 1] = used;
    }
    for (_uint_t k = 0; k < n; ++k) local[vertices[k]] = HYPERLU_EMPTY;
    int status = hyperlu_build_sym_pattern(n, ap, ai, NULL, NULL, &block->ap, &block->ai);
    free(ap);
    free(ai);
    return status;
}

static int order_component(HyperLUContext *ctx, const _uint_t *match,
                           const _uint_t *vertices, _uint_t *local, _uint_t n,
                           BlockOrder *previous, int *method)
{
    BlockOrder block = {.n = n};
    int status = build_block_graph(ctx, match, vertices, local, &block);
    if (status != HYPERLU_OK) return status;
    if (same_graph(previous, &block))
    {
        release_block(&block);
        return HYPERLU_OK;
    }
    release_block(previous);
    *previous = (BlockOrder){0};
    block.perm = malloc((size_t)n * sizeof(*block.perm));
    if (!block.perm)
    {
        release_block(&block);
        return HYPERLU_ERR_OOM;
    }
    _uint_t dense = ctx->cfg[4] > 0 ? (_uint_t)(ctx->cfg[4] * sqrt((double)n)) : n;
    if (dense < 16) dense = 16;
    status = hyperlu_order_block(ctx, n, block.ap, block.ai, dense, block.perm, method,
                                 &block.flops, &block.nnz);
    if (status == HYPERLU_OK) *previous = block;
    else release_block(&block);
    return status;
}

int hyperlu_reduce_blocks(HyperLUContext *ctx, const _uint_t *match,
                          _uint_t *perm, int *method, double *flops, double *nnz)
{
    if ((int)ctx->cfg[3] == ORDERING_NATURAL || ctx->disable_btf) return 0;
    _uint_t n = ctx->n;
    _uint_t *vertices = malloc((size_t)n * sizeof(*vertices));
    _uint_t *ptr = malloc(((size_t)n + 1) * sizeof(*ptr));
    _uint_t count = hyperlu_discover_blocks(ctx, match, vertices, ptr);
    if (count <= 1)
    {
        free(vertices);
        free(ptr);
        return 0;
    }
    _uint_t *owner = malloc((size_t)n * sizeof(*owner));
    _uint_t *local = malloc((size_t)n * sizeof(*local));
    if (!owner || !local)
    {
        free(owner);
        free(local);
        free(vertices);
        free(ptr);
        return 0;
    }
    BlockOrder previous = {0};
    for (_uint_t k = 0; k < n; ++k) local[k] = HYPERLU_EMPTY;
    for (_uint_t b = 0; b < count; ++b)
    {
        _uint_t start = ptr[b], size = ptr[b + 1] - start;
        for (_uint_t j = start; j < ptr[b + 1]; ++j) owner[vertices[j]] = b;
        if (size <= 2)
            *nnz += (double)(size * size);
        else if (order_component(ctx, match, vertices + start, local, size, &previous, method) == HYPERLU_OK)
        {
            *flops += previous.flops;
            *nnz += previous.nnz;
            for (_uint_t j = 0; j < size; ++j)
                perm[start + j] = vertices[start + previous.perm[j]];
            continue;
        }
        /* Tiny components and allocation fallback keep the SCC order. */
        memcpy(perm + start, vertices + start, (size_t)size * sizeof(*perm));
    }
    release_block(&previous);
    free(local);
    free(vertices);
    ctx->btf_active = 1;
    ctx->btf_nblocks = count;
    ctx->btf_ptr = ptr;
    ctx->btf_blk_of = owner;
    return 1;
}
