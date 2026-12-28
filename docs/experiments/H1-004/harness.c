#include "hyperlu_internal.h"
#include "mm_loader.h"

static unsigned long long hash_indices(unsigned long long h, const _uint_t *a, size_t n)
{
    if (a) for (size_t i = 0; i < n; ++i) h = h * 65599 + a[i] + 1;
    return h;
}

int main(int argc, char **argv)
{
    if (argc != 3) return 2;
    FILE *fp = fopen(argv[2], "r");
    if (!fp) return 2;
    char name[64], cat[32], difficulty[16], path[512];
    int complex_input;
    while (fscanf(fp, "%63s %31s %15s %d %511s", name, cat, difficulty, &complex_input, path) == 5)
    {
        SSMat m;
        if (ss_load_mtx(path, name, cat, difficulty, &m)) return 3;
        IHyperLU handle;
        double *cfg;
        const double *stats;
        if (HyperLU_Initialize(&handle, &cfg, &stats, NULL)) return 4;
        cfg[0] = 1;
        cfg[3] = 2;
        cfg[13] = 1;
        if (sizeof(*m.ap) != sizeof(_uint_t)) return 5;
        double start = ss_now_sec();
        int rc = HyperLU_Analyze(handle, m.n, m.ax, (const _uint_t *)m.ai, (const _uint_t *)m.ap,
                                 complex_input ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL, NULL,NULL,NULL,NULL);
        double ms = (ss_now_sec() - start) * 1000;
        if (rc) return 6;
        HyperLUContext *ctx = (HyperLUContext *)handle;
        unsigned long long h = hash_indices(0, ctx->row_perm, m.n);
        h = hash_indices(h, ctx->col_perm, m.n);
        h = hash_indices(h, ctx->etree, m.n);
        h = hash_indices(h, ctx->level_rows, m.n);
        h = hash_indices(h, ctx->row_level, m.n);
        if (ctx->has_sym_lu)
        {
            h = hash_indices(h,ctx->lu_l_ap,m.n+1);
            h = hash_indices(h,ctx->lu_u_ap,m.n+1);
            h = hash_indices(h,ctx->lu_l_ai,ctx->lu_l_ap[m.n]);
            h = hash_indices(h,ctx->lu_u_ai,ctx->lu_u_ap[m.n]);
        }
        printf("%s,%s,%.6f,%.0f,%.0f,%.0f,%.0f,%llu\n",name,argv[1],ms,stats[3],stats[4],stats[8],stats[16],h);
        fflush(stdout);
        HyperLU_Free(handle);
        ss_free_mat(&m);
    }
    fclose(fp);
    return 0;
}
