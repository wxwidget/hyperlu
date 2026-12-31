#include "hyperlu_internal.h"
static void profile(HyperLUContext *c)
{
    size_t hist[6][6] = {0}, costs[6][6] = {0}, skip = 0, work = 0;
    for (_uint_t i = 0; i < c->n; ++i)
    {
        _uint_t l = c->lu_l_ap[i + 1] - c->lu_l_ap[i], u = c->lu_u_ap[i + 1] - c->lu_u_ap[i];
        size_t f = 0;
        int sn = c->row_to_sn && c->row_to_sn[i] >= 0;
        for (_uint_t p = c->lu_l_ap[i]; p < c->lu_l_ap[i + 1]; ++p)
        {
            _uint_t j = c->lu_l_ai[p];
            sn |= c->row_to_sn && c->row_to_sn[j] >= 0;
            f += c->lu_u_ap[j + 1] - c->lu_u_ap[j];
        }
        work += f;
        if (sn)
        {
            ++skip;
            continue;
        }
        if (l > 5)
            l = 5;
        if (u > 5)
            u = 5;
        ++hist[l][u];
        costs[l][u] += f;
    }
    printf("PROFILE,%zu,%d,%d,%d,%zu,%zu\n", (size_t)c->n, c->has_static_scale, !!c->b_step,
           c->par_check_piv_stab, skip, work);
    for (int i = 0; i < 6; ++i)
        for (int j = 1; j < 6; ++j)
            if (hist[i][j])
                printf("SHAPE,%d,%d,%zu,%zu\n", i, j, hist[i][j], costs[i][j]);
}
