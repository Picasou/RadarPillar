#include "trk_internal.h"
#include <stdlib.h>

// 输入回放: 读 <inputPath>/radar.default/{0100,0101,2021,2031}.00000.bin → 逐帧 Trk_In_t
// 对齐 tracker/python/modules/loader.py: delay=1 (点云 i 配 vdd[i-1]), vds 优先取 2031 否则用 cfg 默认

/*____________________ struct _________________________*/
// 源 2021 动态参数记录 (Raw_Vdd, 84B) / 2031 静态参数记录 (Raw_Vds, 84B); 只取用到的字段
// 偏移由 tracker/python/utils/rw_struct.py 的 ctypes 布局实测得出 (Raw_Vdd/Raw_Vds)
#define RAW_VDD_SIZE (84u)
#define VDD_OFF_VELOCITY (8u)
#define VDD_OFF_YAWRATE (32u)
#define VDD_OFF_GEAR (61u)

#define RAW_VDS_SIZE (84u)
#define VDS_OFF_WHEELBASE (16u)
#define VDS_OFF_XPOS (36u)
#define VDS_OFF_YPOS (40u)
#define VDS_OFF_ZPOS (44u)
#define VDS_OFF_ROTATION (48u)
#define VDS_OFF_ORIENTATION (76u)

typedef struct
{
    u8_t* data;
    size_t bytes;
} Raw_File_t;

typedef struct
{
    Trk_DetHead_t* heads;
    u32_t nHeads;
    Trk_Det_t* dets;
    u32_t nDets;
    u8_t* vdd;
    u32_t nVdd;
    u8_t* vds;
    u32_t nVds;
} Replay_Data_t;

static Replay_Data_t gRep;
static Trk_Vds_t gVds;
static u32_t gRepIdx;
static u32_t gRepDetOff;
static f32_t gVdsCycleS;

/*____________________ function _____________________*/
static u8_t repReadFile(const char* dir, const char* name, Raw_File_t* f)
{
    char path[TRK_PATH_MAX + 32];
    FILE* fp;
    long n;

    f->data = NULL;
    f->bytes = 0u;
    snprintf(path, sizeof(path), "%s/radar.default/%s", dir, name);
    fp = fopen(path, "rb");
    if (fp == NULL)
    {
        return FALSE;
    }
    if ((fseek(fp, 0, SEEK_END) != 0) || ((n = ftell(fp)) < 0) || (fseek(fp, 0, SEEK_SET) != 0))
    {
        fclose(fp);
        return FALSE;
    }
    f->bytes = (size_t)n;
    f->data = (u8_t*)malloc((f->bytes > 0u) ? f->bytes : 1u);
    if (f->data == NULL)
    {
        fclose(fp);
        return FALSE;
    }
    if ((f->bytes > 0u) && (fread(f->data, 1u, f->bytes, fp) != f->bytes))
    {
        free(f->data);
        f->data = NULL;
        fclose(fp);
        return FALSE;
    }
    fclose(fp);
    return TRUE;
}

static f32_t repF32(const u8_t* base, u32_t off)
{
    f32_t v;

    memcpy(&v, base + off, sizeof(v));
    return v;
}

/*____________________ interface ______________________*/
u8_t Trk_ReplayOpen(const char* inputPath, const Trk_Cfg_t* cfg, Trk_Vds_t* vdsOut)
{
    Raw_File_t h;
    Raw_File_t d;
    Raw_File_t v;
    Raw_File_t s;
    u32_t i;
    u32_t sum;

    memset(&gRep, 0, sizeof(gRep));
    gRepIdx = 0u;
    gRepDetOff = 0u;
    if ((inputPath == NULL) || (cfg == NULL) || (vdsOut == NULL))
    {
        return FALSE;
    }
    if (repReadFile(inputPath, "0100.00000.bin", &h) == FALSE)
    {
        Trk_Log(TRK_LOG_ERR, "replay: 缺 0100.00000.bin (%s)", inputPath);
        return FALSE;
    }
    if (repReadFile(inputPath, "0101.00000.bin", &d) == FALSE)
    {
        Trk_Log(TRK_LOG_ERR, "replay: 缺 0101.00000.bin");
        free(h.data);
        return FALSE;
    }
    if ((h.bytes % sizeof(Trk_DetHead_t)) != 0u)
    {
        Trk_Log(TRK_LOG_ERR, "replay: 0100 长度 %lu 非 8 的整数倍", (unsigned long)h.bytes);
        free(h.data);
        free(d.data);
        return FALSE;
    }
    gRep.heads = (Trk_DetHead_t*)h.data;
    gRep.nHeads = (u32_t)(h.bytes / sizeof(Trk_DetHead_t));
    gRep.dets = (Trk_Det_t*)d.data;
    gRep.nDets = (u32_t)(d.bytes / sizeof(Trk_Det_t));
    // 可选流: vdd (2021) / vds (2031)
    if (repReadFile(inputPath, "2021.00000.bin", &v) == TRUE)
    {
        gRep.vdd = v.data;
        gRep.nVdd = (u32_t)(v.bytes / RAW_VDD_SIZE);
    }
    if (repReadFile(inputPath, "2031.00000.bin", &s) == TRUE)
    {
        gRep.vds = s.data;
        gRep.nVds = (u32_t)(s.bytes / RAW_VDS_SIZE);
    }
    // 帧数以点云为准; 头内 det_num 总和不得超记录数
    sum = 0u;
    for (i = 0u; i < gRep.nHeads; i++)
    {
        sum += (u32_t)gRep.heads[i].detNum;
    }
    if (sum > gRep.nDets)
    {
        Trk_Log(TRK_LOG_INFO, "replay: 头内点数 %u > 记录数 %u, 尾帧按记录截断", sum, gRep.nDets);
    }
    // vds: 2031 存在则取首条, 否则沿用 cfg (Python _vds_from_cfg: rotation=0, orientation=0)
    memset(&gVds, 0, sizeof(gVds));
    gVdsCycleS = 0.1f;
    if (gRep.nVds > 0u)
    {
        gVds.wheelbaseM = repF32(gRep.vds, VDS_OFF_WHEELBASE);
        gVds.xPosM = repF32(gRep.vds, VDS_OFF_XPOS);
        gVds.yPosM = repF32(gRep.vds, VDS_OFF_YPOS);
        gVds.zPosM = repF32(gRep.vds, VDS_OFF_ZPOS);
        gVds.rotationRad = repF32(gRep.vds, VDS_OFF_ROTATION);
        gVds.orientation = (s32_t)gRep.vds[VDS_OFF_ORIENTATION];
        // Python _load_vds 固定 cycle_s=0.1
        gVdsCycleS = 0.1f;
    }
    else
    {
        gVds.wheelbaseM = 4.5f;
        gVds.xPosM = 0.f;
        gVds.yPosM = 0.f;
        gVds.zPosM = 0.f;
        gVds.rotationRad = 0.f;
        gVds.orientation = 0;
        gVdsCycleS = 0.1f;
    }
    gVds.cycleS = gVdsCycleS;
    *vdsOut = gVds;
    Trk_Log(TRK_LOG_INFO, "replay: %u 帧 / %u 点, vdd %u 条, vds %s",
            gRep.nHeads, gRep.nDets, gRep.nVdd, (gRep.nVds > 0u) ? "2031" : "cfg 默认");
    return TRUE;
}

// 取下一帧; 无更多帧返回 FALSE (调用方转 TRK_END)
u8_t Trk_ReplayNext(Trk_In_t* in)
{
    u32_t num;
    u32_t avail;
    const Trk_DetHead_t* hd;

    if ((in == NULL) || (gRepIdx >= gRep.nHeads))
    {
        return FALSE;
    }
    hd = &gRep.heads[gRepIdx];
    num = (u32_t)hd->detNum;
    avail = (gRepDetOff < gRep.nDets) ? (gRep.nDets - gRepDetOff) : 0u;
    if (num > avail)
    {
        num = avail;
    }
    in->frameCnt = hd->frameCnt;
    in->detNum = (u16_t)num;
    in->dets = &gRep.dets[gRepDetOff];
    in->vds = gVds;
    // delay=1: 点云 i 配 vdd[i-1]; 越界 (i=0 或无 2021) 时 vdd 全零 (Python VDD(0,0,0))
    memset(&in->vdd, 0, sizeof(in->vdd));
    {
        u32_t j = (gRepIdx > 0u) ? (gRepIdx - 1u) : 0u;

        if ((gRep.nVdd > 0u) && (gRepIdx > 0u) && (j < gRep.nVdd))
        {
            in->vdd.speedMps = repF32(gRep.vdd, j * RAW_VDD_SIZE + VDD_OFF_VELOCITY);
            in->vdd.yawRateRadps = repF32(gRep.vdd, j * RAW_VDD_SIZE + VDD_OFF_YAWRATE);
            in->vdd.gear = gRep.vdd[j * RAW_VDD_SIZE + VDD_OFF_GEAR];
            in->vdd.speedValid = 1u;
            in->vdd.yawValid = 1u;
        }
    }
    gRepDetOff += (u32_t)hd->detNum;
    gRepIdx++;
    return TRUE;
}

void Trk_ReplayClose(void)
{
    free(gRep.heads);
    free(gRep.dets);
    free(gRep.vdd);
    free(gRep.vds);
    memset(&gRep, 0, sizeof(gRep));
}
