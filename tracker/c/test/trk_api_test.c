#include <stdio.h>
#include <string.h>
#include <math.h>

#include "trk_api.h"
#include "trk_cfg.h"
#include "trk_model_pack.h"
#include "nnc_cfg.h"

// API 边界测试: 单核约束 / 后端白名单 / 空指针 / 未初始化调用
// 用法: trk_api_test <modelPackDir>

static u32_t gFail;

static void check(int cond, const char* what)
{
    if (!cond)
    {
        gFail++;
        printf("  FAIL %s\n", what);
    }
}

// 容量 Fault 用例的点数: 柱数上限已进 pack 配置 (pillar 行 maxPillars, 缺省 512),
// attention 行上限 NNC_ATTN_MAX_M 须小于柱上限才可能触发; 点数取 min(maxPillars, attn)+1,
// 两者相等时 (如缺省 512 = attn 512) 无法触发容量 Fault, 跳过该用例
static u32_t capCasePoints(const char* modelDir, u32_t* n)
{
    Trk_ModelPack_t pk;
    u32_t cap;

    memset(&pk, 0, sizeof(pk));
    if (!Trk_ModelPackLoad(modelDir, &pk))
    {
        return FALSE;
    }
    cap = (pk.geo.present && pk.geo.maxPillars) ? pk.geo.maxPillars : NNC_MAX_PILLARS;
    Trk_ModelPackRelease(&pk);
    *n = ((cap <= NNC_ATTN_MAX_M) || (NNC_ATTN_MAX_M >= cap)) ? 0u
                                                              : (NNC_ATTN_MAX_M + 1u);
    return TRUE;
}

int main(int argc, char** argv)
{
    Trk_Cfg_t cfg;
    const char* modelDir = (argc > 1) ? argv[1] : "./model/gt548_normal";

    printf("[api] version: %s\n", Trk_Version());

    // ---- coreNum 约束: 1..4 允许, 0/5 拒绝 ----
    Trk_CfgDefault(&cfg);
    check(Trk_Init(&cfg) == FALSE, "默认 cfg 的 modelDir 为空, 应失败 (不崩溃)");
    Trk_CfgDefault(&cfg);
    snprintf(cfg.modelDir, TRK_PATH_MAX, "%s", modelDir);
    cfg.coreNum = 2u;
    check(Trk_Init(&cfg) == TRUE, "coreNum=2 应成功 (coreMask 自动)");
    Trk_Deinit();
    cfg.coreNum = 4u;
    check(Trk_Init(&cfg) == TRUE, "coreNum=4 应成功 (coreMask 自动)");
    Trk_Deinit();
    cfg.coreNum = 0u;
    check(Trk_Init(&cfg) == FALSE, "coreNum=0 必须 Init 失败");
    cfg.coreNum = 5u;
    check(Trk_Init(&cfg) == FALSE, "coreNum=5 必须 Init 失败");
    cfg.coreNum = 1u;
    check(Trk_Init(&cfg) == TRUE, "coreNum=1 应成功");
    Trk_Deinit();

    // ---- 后端 / 滤波类型白名单 ----
    Trk_CfgDefault(&cfg);
    snprintf(cfg.modelDir, TRK_PATH_MAX, "%s", modelDir);
    cfg.modelBackend = TRK_MODEL_ONNX;
    check(Trk_Init(&cfg) == FALSE, "modelBackend=ONNX 本阶段不支持");
    cfg.modelBackend = TRK_MODEL_VART;
    check(Trk_Init(&cfg) == FALSE, "modelBackend=VART 本阶段不支持");
    cfg.modelBackend = TRK_MODEL_TRT;
    check(Trk_Init(&cfg) == FALSE, "modelBackend=TRT 本阶段不支持");
    cfg.modelBackend = TRK_MODEL_NATIVE;
    cfg.filterType = TRK_FILTER_IMM;
    check(Trk_Init(&cfg) == FALSE, "filterType=IMM 本阶段不支持");
    cfg.filterType = TRK_FILTER_KF;
    check(Trk_Init(&cfg) == TRUE, "native + KF 应成功");

    // ---- 空指针 / 边界 ----
    check(Trk_Step(NULL, NULL) == TRK_ERROR, "in=NULL out=NULL 返回 ERROR");
    {
        Trk_Out_t out;
        Trk_In_t in;

        memset(&out, 0, sizeof(out));
        check(Trk_Step(NULL, &out) == TRK_ERROR, "in=NULL 返回 ERROR");
        memset(&in, 0, sizeof(in));
        check(Trk_Step(&in, NULL) == TRK_ERROR, "out=NULL 返回 ERROR");
        // 空帧 (detNum=0, dets=NULL): 合法输入, 返回 OK 且无目标
        {
            static Trk_Obj_t objs[TRK_MAX_OBJS];
            static Trk_t trks[TRK_MAX_TRKS];

            memset(&out, 0, sizeof(out));
            out.objs = objs;
            out.trks = trks;
            check(Trk_Step(&in, &out) == TRK_OK, "空帧返回 OK");
            check(out.objNum == 0u, "空帧无检测目标");
            check(out.trkNum == 0u, "空帧无航迹");
            in.detNum = 1u;
            check(Trk_Step(&in, &out) == TRK_ERROR, "有点数但空点指针必须 ERROR");
            in.detNum = 0u;
            // 柱数超 attention 上限触发模型容量 Fault, 不能以零检测返回 OK;
            // 柱上限进 pack 配置后, maxPillars <= attn 上限的包无法触发 (跳过)
            {
                u32_t nCap = 0u;
                u8_t hasCap = capCasePoints(modelDir, &nCap);

                if (hasCap && (nCap > 0u))
                {
                    static Trk_Det_t points[NNC_MAX_PILLARS];
                    u32_t k;
                    for (k = 0u; k < nCap; k++)
                    {
                        double x = 10.25 + (double)(k % 100u);
                        double y = -18.0 + (double)(k / 100u) * 3.0;
                        points[k].range_cm = (s32_t)lround(sqrt(x*x + y*y) * 100.0);
                        points[k].azimuth_cdeg = (s16_t)lround(atan2(y,x) * 18000.0 / 3.141592653589793);
                    }
                    in.dets = points;
                    in.detNum = nCap;
                    check(Trk_Step(&in, &out) == TRK_ERROR, "容量Fault传播为TRK_ERROR");
                    in.detNum = 1u;
                    check(Trk_Step(&in, &out) == TRK_OK, "Fault后下一帧恢复");
                }
                else
                {
                    printf("  SKIP 容量Fault用例: maxPillars <= attention 上限, 无法触发\n");
                }
            }
        }
    }
    {
        Trk_Timing_t tm;

        Trk_GetTiming(&tm);
        check(tm.totalMs >= 0.f, "计时非负");
        Trk_GetTiming(NULL);   // 空指针不崩
    }
    // Deinit 后调用: 必须安全返回 ERROR
    Trk_Deinit();
    {
        Trk_Out_t out;
        Trk_In_t in;

        memset(&in, 0, sizeof(in));
        memset(&out, 0, sizeof(out));
        check(Trk_Step(&in, &out) == TRK_ERROR, "Deinit 后 Step 返回 ERROR");
    }
    Trk_Deinit();   // 重复 Deinit 安全

    printf("[api] %s (fail=%u)\n", (gFail == 0u) ? "PASS" : "FAIL", gFail);
    return (gFail == 0u) ? 0 : 1;
}
