/* Differential checks against the ordinary panel and contribution kernels. */
#include "hyperlu_mf_real.c"
#include "hyperlu_mf_real_ext.c"
#include "test_common.h"

static void check_single(_uint_t m)
{
    double front[64], copy[64], expected[64], actual[64];
    double d, u[8], l[8], diagonal, du, uu[8], lu[8];
    _uint_t ld = (m + 4U) & ~3U, row = 0, perm = 71;
    HyperLUContext ctx = {.diag_inv = &diagonal, .row_perm = &perm};
    HyperluMFSN sn = {.bs = 1, .bs_ld = 1, .m = m, .m_ld = 8, .D = &d, .U = u, .L = l};
    HyperluMFSN ref = sn;
    ref.D = &du;
    ref.U = uu;
    ref.L = lu;
    for (int i = 0; i < 64; ++i)
    {
        front[i] = (i % 7) - 3.0;
        actual[i] = expected[i] = 99;
    }
    front[0] = 4;
    memcpy(copy, front, sizeof(copy));
    CHECK(mf_panel_and_copy(&ctx, NULL, &ref, copy, ld, NULL, 1, &row) == HYPERLU_OK);
    mf_finish_cb(copy, ld, &ref, 0, expected, 0, m);
    CHECK(mf_single_pivot(&ctx, &sn, front, ld, actual, 1, &row) == HYPERLU_OK);
    CHECK(d == du && diagonal == 0.25);
    check_vector(u, uu, m);
    check_vector(l, lu, m);
    check_vector(actual, expected, 64);

    front[0] = 1e-15;
    CHECK(mf_single_pivot(&ctx, &sn, front, ld, actual, 1, &row) == HYPERLU_ERR_NUM_SINGULAR);
    CHECK(row == perm);
    front[0] = 0;
    CHECK(mf_single_pivot(&ctx, &sn, front, ld, actual, 0, &row) == HYPERLU_ERR_NUM_SINGULAR);
    front[0] = NAN;
    CHECK(mf_single_pivot(&ctx, &sn, front, ld, actual, 1, &row) == HYPERLU_ERR_ABNORMAL_VAL);
}

/* Two leaves share a destination in their parent. Publishing either child
 * to the wrong offset changes the pivot from 10 - 1/2 - 1/4. */
static void check_postorder(void)
{
    _uint_t child[] = {0, 1}, order[] = {0, 1, 2}, off[] = {0, 3}, rel[] = {0, 0};
    _uint_t perm[] = {2, 1, 0}, map[] = {0, 1, 2, 3, 4, 5, 6}, row;
    size_t dst[] = {0, 1, 8, 0, 1, 8, 0}, peak = 0;
    double scale[] = {2, 1, 1, 1, 1, 1, 1}, ax[] = {1, 1, 1, 4, 1, 1, 10};
    double stack[16], front[16], u[5], l[5], diag[3];
    HyperLUContext ctx = {.diag_inv = diag, .row_perm = perm};
    HyperluRMFESN sn[3] = {0};
    for (_uint_t i = 0; i < 3; ++i)
    {
        sn[i] = (HyperluRMFESN){.s0 = i,
                                .bs = 1,
                                .m = i < 2,
                                .f_ld = 8,
                                .cb_ld = 8,
                                .u_ld = 2,
                                .l_ld = 1,
                                .parent = i < 2 ? 2 : HYPERLU_EMPTY,
                                .n_child = i < 2 ? 0 : 2,
                                .sc_off = 3 * i,
                                .rel_off = i,
                                .sc_cnt = i < 2 ? 3 : 1,
                                .u_data = u + 2 * i,
                                .l_data = l + 2 * i};
    }
    double *stacks[] = {stack}, *fronts[] = {front};
    HyperluRMFEPlan p = {.sns = sn,
                         .children = child,
                         .sub_sns = order,
                         .sub_sn_off = off,
                         .rel_pos = rel,
                         .b_dst = dst,
                         .b_mp = map,
                         .b_scale = scale,
                         .cb_stacks = stacks,
                         .front_bufs = fronts};
    rmfe_cb_req(&p, 2, 0, &peak);
    CHECK(peak == 16 && sn[1].cb_offset == 8);
    CHECK(rmfe_run_subtree(&ctx, &p, 0, 0, ax, 1, &row) == HYPERLU_OK);
    CHECK(u[4] == 9.25 && l[4] == u[4]);
    ax[0] = 2;
    CHECK(rmfe_run_subtree(&ctx, &p, 0, 0, ax, 1, &row) == HYPERLU_OK);
    CHECK(u[4] == 9.5);
    sn[2].n_child = 0;
    scale[6] = 2;
    CHECK(rmfe_factor_front_serial(&ctx, &p, sn + 2, front, ax, stack, NULL, 1, &row) == HYPERLU_OK);
    CHECK(u[4] == 20 && l[4] == 20 && diag[2] == 0.05);
    ax[6] = 0;
    CHECK(rmfe_factor_front_serial(&ctx, &p, sn + 2, front, ax, stack, NULL, 0, &row) ==
          HYPERLU_ERR_NUM_SINGULAR);
    CHECK(row == perm[2]);
    ax[6] = INFINITY;
    CHECK(rmfe_factor_front_serial(&ctx, &p, sn + 2, front, ax, stack, NULL, 1, &row) ==
          HYPERLU_ERR_ABNORMAL_VAL);
}

int main(void)
{
    for (_uint_t m = 1; m < 8; ++m)
        check_single(m);
    check_postorder();
    puts("front replay tests passed");
    return EXIT_SUCCESS;
}
