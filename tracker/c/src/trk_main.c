#include "trk_tracker.h"
#include <stdlib.h>

// 回放驱动: trk.cfg → Trk_Init → 逐帧 Trk_ReplayNext + Trk_Step → 落盘 0200/0201.<suffix>.bin
// 用法: trk_replay <trk.cfg> [--seq <序列目录>]
//   --seq 覆盖 cfg 的 input.path (便于在 .tmp 副本上跑, 不写真实数据集)

typedef struct
{
    u16_t version;
    u16_t frameCnt;
    u16_t trkNum;
    u16_t reserved;
} Out_Head_t;   // 同 Trk_DetHead_t 布局 (0200 帧头)

/*____________________ function _____________________*/
// 落盘: 帧头文件 + 记录文件 (结构同源 0100/0101)
static u8_t outWrite(const char* dir, const char* suffix, const Out_Head_t* heads, u32_t nHeads,
                     const Trk_t* recs, u32_t nRecs)
{
    char path[1024];
    FILE* fp;

    snprintf(path, sizeof(path), "%s/radar.default/0200.%s.bin", dir, suffix);
    fp = fopen(path, "wb");
    if (fp == NULL)
    {
        Trk_Log(TRK_LOG_ERR, "output: 打不开 %s", path);
        return FALSE;
    }
    fwrite(heads, sizeof(Out_Head_t), (size_t)nHeads, fp);
    fclose(fp);
    snprintf(path, sizeof(path), "%s/radar.default/0201.%s.bin", dir, suffix);
    fp = fopen(path, "wb");
    if (fp == NULL)
    {
        Trk_Log(TRK_LOG_ERR, "output: 打不开 %s", path);
        return FALSE;
    }
    fwrite(recs, sizeof(Trk_t), (size_t)nRecs, fp);
    fclose(fp);
    return TRUE;
}

/*____________________ interface ______________________*/
int main(int argc, char** argv)
{
    Trk_Cfg_t cfg;
    Trk_Vds_t vds;
    Trk_In_t in;
    Trk_Out_t out;
    Trk_Obj_t* objs;
    Trk_t* trks;
    const char* cfgPath = NULL;
    const char* seq = NULL;
    Out_Head_t* heads;
    Trk_t* recs;
    u32_t nHeads = 0u;
    u32_t nRecs = 0u;
    u32_t nErr = 0u;
    f64_t sum[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    f32_t mx[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    int a;
    int rc;

    for (a = 1; a < argc; a++)
    {
        if ((strcmp(argv[a], "--seq") == 0) && (a + 1 < argc))
        {
            seq = argv[++a];
        }
        else if (cfgPath == NULL)
        {
            cfgPath = argv[a];
        }
    }
    if (cfgPath == NULL)
    {
        fprintf(stderr, "usage: trk_replay <trk.cfg> [--seq <seqDir>]\n");
        return 2;
    }
    if (Trk_CfgLoad(cfgPath, &cfg) == FALSE)
    {
        fprintf(stderr, "[main] 读不到配置 %s\n", cfgPath);
        return 2;
    }
    if (seq != NULL)
    {
        snprintf(cfg.inputPath, TRK_PATH_MAX, "%s", seq);
    }
    if ((cfg.coreNum < 1u) || (cfg.coreNum > 4u))
    {
        fprintf(stderr, "[main] coreNum=%u 超出 1..4\n", (u32_t)cfg.coreNum);
        return 3;
    }
    if (Trk_ReplayOpen(cfg.inputPath, &cfg, &vds) == FALSE)
    {
        return 3;
    }
    if (Trk_Init(&cfg) == FALSE)
    {
        Trk_ReplayClose();
        return 3;
    }
    heads = (Out_Head_t*)malloc(sizeof(Out_Head_t) * 16384u);
    recs = (Trk_t*)malloc(sizeof(Trk_t) * TRK_MAX_TRKS * 16384u);
    objs = (Trk_Obj_t*)malloc(sizeof(Trk_Obj_t) * TRK_MAX_OBJS);
    trks = (Trk_t*)malloc(sizeof(Trk_t) * TRK_MAX_TRKS);
    if ((heads == NULL) || (recs == NULL) || (objs == NULL) || (trks == NULL))
    {
        fprintf(stderr, "[main] 内存不足\n");
        rc = 4;
        goto done;
    }
    while (Trk_ReplayNext(&in) != FALSE)
    {
        Trk_Status_t st;

        memset(&out, 0, sizeof(out));
        out.objs = objs;
        out.trks = trks;
        st = Trk_Step(&in, &out);
        if (st == TRK_ERROR)
        {
            nErr++;
            break;
        }
        {
            Trk_Timing_t tm;
            u32_t k;

            Trk_GetTiming(&tm);
            sum[0] += tm.loadMs;
            sum[1] += tm.preprocessMs;
            sum[2] += tm.inferenceMs;
            sum[3] += tm.trackerMs;
            sum[4] += tm.totalMs;
            if (tm.preprocessMs > mx[1]) { mx[1] = tm.preprocessMs; }
            if (tm.inferenceMs > mx[2]) { mx[2] = tm.inferenceMs; }
            if (tm.trackerMs > mx[3]) { mx[3] = tm.trackerMs; }
            if (tm.totalMs > mx[4]) { mx[4] = tm.totalMs; }
            for (k = 0u; k < out.trkNum; k++)
            {
                if (nRecs < (TRK_MAX_TRKS * 16384u))
                {
                    recs[nRecs++] = trks[k];
                }
            }
        }
        if (nHeads < 16384u)
        {
            heads[nHeads].version = 1u;
            heads[nHeads].frameCnt = in.frameCnt;   // frame_cnt 为 u16 契约, 透传源 0100 头帧号
            heads[nHeads].trkNum = out.trkNum;
            heads[nHeads].reserved = 0u;
            nHeads++;
        }
    }
    if (cfg.outputEnable != 0u)
    {
        if (outWrite(cfg.inputPath, cfg.outputSuffix, heads, nHeads, recs, nRecs) == FALSE)
        {
            nErr++;
        }
    }
    rc = (nErr == 0u) ? 0 : 5;

done:
    printf("[replay] %u 帧 %u 目标%s\n", nHeads, nRecs, (nErr != 0u) ? " (有错误)" : "");
    if (nHeads > 0u)
    {
        printf("[timing] 平均(ms) load=%.3f preprocess=%.3f inference=%.3f tracker=%.3f total=%.3f\n",
               sum[0] / nHeads, sum[1] / nHeads, sum[2] / nHeads, sum[3] / nHeads, sum[4] / nHeads);
        printf("[timing] 最大(ms) preprocess=%.3f inference=%.3f tracker=%.3f total=%.3f\n",
               (f64_t)mx[1], (f64_t)mx[2], (f64_t)mx[3], (f64_t)mx[4]);
    }
    free(heads);
    free(recs);
    free(objs);
    free(trks);
    Trk_Deinit();
    Trk_ReplayClose();
    return rc;
}
