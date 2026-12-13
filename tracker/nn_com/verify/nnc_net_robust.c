#include "nnc_net_test.h"

// 算子直调健壮性: 空输入 / 单元素 / 坐标越界 / 非法形状 / NULL 指针 / 容量上限 / 重复运行

#define RB_CAP (2048u)

static f32_t* rbA;
static f32_t* rbB;
static u16_t* rbCoord;
static Nnc_Pillar_t* rbPillar;

static u8_t rb_alloc(void)
{
    if (rbA == NULL)
    {
        rbA = (f32_t*)net_alloc64(sizeof(f32_t) * RB_CAP * 8u);
        rbB = (f32_t*)net_alloc64(sizeof(f32_t) * RB_CAP * 8u);
        rbCoord = (u16_t*)net_alloc64(sizeof(u16_t) * 2u * RB_CAP);
        rbPillar = (Nnc_Pillar_t*)net_alloc64(sizeof(Nnc_Pillar_t) * RB_CAP);
        if ((rbA == NULL) || (rbB == NULL) || (rbCoord == NULL) || (rbPillar == NULL))
        {
            return FALSE;
        }
    }
    return TRUE;
}

void rb_free(void)
{
    free(rbA);
    free(rbB);
    free(rbCoord);
    free(rbPillar);
    rbA = NULL;
    rbB = NULL;
    rbCoord = NULL;
    rbPillar = NULL;
}

/*____________________ function _____________________*/
// pillarize: 空输入 / 单点 / 全越界 / NaN / 边界值
static u32_t rb_pillarize(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum)
{
    u32_t nFail = 0u;
    u32_t num = 12345u;
    int ok;
    static const f32_t one[6] = {10.5f, 3.25f, 0.f, 1.f, 2.f, 5.f};
    // 8 个点: 左下角、右上角、恰好等于上界(半开区间应排除)、恰好等于下界、NaN、inf
    static const f32_t edge[8][6] = {
        {0.f, -20.f, -10.f, 0, 0, 0},
        {199.9999f, 19.9999f, 9.9999f, 0, 0, 0},
        {200.f, 0.f, 0.f, 0, 0, 0},
        {0.f, 20.f, 0.f, 0, 0, 0},
        {10.f, 0.f, 10.f, 0, 0, 0},
        {10.f, 0.f, -10.f, 0, 0, 0},
        {NAN, 0.f, 0.f, 0, 0, 0},
        {INFINITY, 0.f, 0.f, 0, 0, 0},
    };

#define RB_CASE(name_, cond_, fmt_)                                         \
    do                                                                      \
    {                                                                       \
        ok = (cond_) ? 1 : 0;                                               \
        net_line(sum, "robust", name_, ok, fmt_);                           \
        if (ok == 0)                                                        \
        {                                                                   \
            nFail++;                                                        \
        }                                                                   \
    } while (0)

    if (rb_alloc() == FALSE)
    {
        net_line(sum, "robust", "alloc", 0, "内存不足");
        return 1u;
    }
    // 空输入: num=0, 返回 TRUE, pillarNum=0
    nnc_init_std(ctx);
    num = 12345u;
    ok = (nnc_pillarize(ctx, one, 0u, rbPillar, &num) != FALSE) && (num == 0u);
    RB_CASE("pillarize_empty", ok, "0 点返回 TRUE, pillarNum=0");
    // NULL 点云 + num=0: 仍应 FALSE (pts 为 NULL 属非法指针)
    nnc_init_std(ctx);
    RB_CASE("pillarize_null", nnc_pillarize(ctx, NULL, 4u, rbPillar, &num) == FALSE,
            "pts=NULL 且 num>0 返回 FALSE");
    nnc_init_std(ctx);
    RB_CASE("pillarize_null_out", nnc_pillarize(ctx, one, 1u, NULL, &num) == FALSE,
            "pillars=NULL 返回 FALSE");
    // 单点
    nnc_init_std(ctx);
    num = 0u;
    ok = (nnc_pillarize(ctx, one, 1u, rbPillar, &num) != FALSE) && (num == 1u) &&
         (rbPillar[0].n == 1u) && (rbPillar[0].x == 10) && (rbPillar[0].y == 46);
    RB_CASE("pillarize_one", ok, "单点成 1 柱, 坐标 (10,46)");
    // 边界 8 点: 3 个在范围内 — 两个下界点 (含) 与右上角内点; 上界 x/y/z 三点 (不含)、NaN、inf 被排除.
    // NaN/inf 必须被排除: 曾因"越界则排除"的否定式判断漏过, (s32_t)NaN 在 A53 上为 0 被收进 (0,0) 柱
    nnc_init_std(ctx);
    num = 0u;
    ok = (nnc_pillarize(ctx, &edge[0][0], 8u, rbPillar, &num) != FALSE) && (num == 3u) &&
         (rbPillar[0].x == 0) && (rbPillar[0].y == 0) && (rbPillar[1].x == 199) &&
         (rbPillar[1].y == 79) && (rbPillar[2].x == 10) && (rbPillar[2].y == 40);
    RB_CASE("pillarize_edges", ok, "半开区间: 下界 2 点+内点 1 点共 3 柱, 上界/NaN/inf 5 点在外");
    // 重复运行一致
    {
        u32_t num2 = 0u;
        u8_t r1;
        u8_t r2;

        nnc_init_std(ctx);
        r1 = nnc_pillarize(ctx, &edge[0][0], 8u, rbPillar, &num);
        {
            Nnc_Pillar_t save[2];

            memcpy(save, rbPillar, sizeof(save));
            r2 = nnc_pillarize(ctx, &edge[0][0], 8u, rbPillar, &num2);
            ok = (r1 != FALSE) && (r2 != FALSE) && (num == num2) &&
                 (memcmp(save, rbPillar, sizeof(save)) == 0);
        }
        RB_CASE("pillarize_rerun", ok, "连跑两次结果逐位相同");
    }
    // 点数超上限 (u16 索引): num > 65536 返回 FALSE
    nnc_init_std(ctx);
    RB_CASE("pillarize_too_many", nnc_pillarize(ctx, one, 65537u, rbPillar, &num) == FALSE,
            "num > 65536 返回 FALSE");
    // 柱数超上限: 3300 个独占格的点, 结果被截到编译期上限 NNC_MAX_PILLARS 且返回 TRUE
    {
        u32_t i;
        f32_t* pts = (f32_t*)net_alloc64(sizeof(f32_t) * 6u * 3300u);

        for (i = 0u; i < 3300u; i++)
        {
            pts[i * 6u] = (f32_t)(i % 200u) + 0.5f;
            pts[i * 6u + 1u] = (f32_t)(i / 200u) * 0.5f - 19.75f;
            pts[i * 6u + 2u] = 0.f;
            pts[i * 6u + 3u] = 0.f;
            pts[i * 6u + 4u] = 0.f;
            pts[i * 6u + 5u] = 0.f;
        }
        nnc_init_std(ctx);
        num = 0u;
        ok = (pts != NULL) && (nnc_pillarize(ctx, pts, 3300u, ctx->pillar, &num) != FALSE) &&
             (num == NNC_MAX_PILLARS);
        free(pts);
        RB_CASE("pillarize_cap", ok, "3300 格截到 NNC_MAX_PILLARS, 返回 TRUE");
    }
#undef RB_CASE
    rb_free();
    return nFail;
}

/*____________________ interface ______________________*/
u32_t net_test_robust(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum)
{
    return rb_pillarize(ctx, sum);
}
