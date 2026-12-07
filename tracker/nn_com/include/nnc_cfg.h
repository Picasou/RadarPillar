#ifndef NNC_CFG_H_
#define NNC_CFG_H_

#ifdef __cplusplus
extern "C"
{
#endif

// 模型常量 —— 与 msrv2_pp64_ch2d_veltrunk.yaml (单支 200x80) 同源, 修改须同步

/*____________________ macros _________________________*/
/* 点云范围与柱网格 */
#define NNC_PCR_MIN_X           (0.f)
#define NNC_PCR_MAX_X           (200.f)
#define NNC_PCR_MIN_Y           (-20.f)
#define NNC_PCR_MAX_Y           (20.f)
#define NNC_PCR_MIN_Z           (-10.f)
#define NNC_PCR_MAX_Z           (10.f)
#define NNC_VOXEL_X             (1.f)
#define NNC_VOXEL_Y             (0.5f)
#define NNC_VOXEL_Z             (20.f)
#define NNC_GRID_X              (200u)
#define NNC_GRID_Y              (80u)
#define NNC_MAX_PTS_PILLAR      (16u)

#ifndef NNC_MAX_PILLARS
#define NNC_MAX_PILLARS         (3096u)
#endif

/* VFE, 柱中心 = voxel/2 + pcr_min */
#define NNC_VFE_IN              (12u)
#define NNC_VFE_OUT             (32u)
#define NNC_CENTER_OFF_X        (0.5f)
#define NNC_CENTER_OFF_Y        (-19.75f)
#define NNC_CENTER_OFF_Z        (0.f)

/* attention */
#define NNC_ATTN_D              (32u)
#define NNC_ATTN_F              (32u)
#define NNC_ATTN_SCALE          (0.17677669529663687f)
#define NNC_ATTN_LN_EPS         (1e-5f)
#define NNC_GELU_C              (0.70710678118f)
/* 转置权重工作区: wqkv(3d,d) + wout(d,d) + wff1(f,d) + wff2(d,f) 全转成 k 主序 */
#define NNC_ATTN_WT_MAX         (3u * NNC_ATTN_D * NNC_ATTN_D + \
                                 NNC_ATTN_D * NNC_ATTN_D + \
                                 2u * NNC_ATTN_D * NNC_ATTN_F)

/* scatter 输出张量形状 */
#define NNC_SPATIAL_C           (32u)
#define NNC_SPATIAL_H           (80u)
#define NNC_SPATIAL_W           (200u)

/* 稀疏算子: 格映射工作区上限与空标记 */
#define NNC_SPARSE_CELL_MAX     (NNC_GRID_Y * NNC_GRID_X)
#define NNC_SPARSE_EMPTY        (0xFFFFu)
/* 稀疏张量行数上限: pillarize 最多 NNC_MAX_PILLARS 行, stride-2 每行最多映射到 1 个输出格,
 * 且输出活跃格数不会超过输入格数, 故各稀疏层行数均 <= NNC_MAX_PILLARS */
#define NNC_SPARSE_ROWS_MAX     (NNC_MAX_PILLARS)
/* 规则表 pair 数上限: subm 每个 kv 最多 num 对; strided 每个输入格 9 个 offset 各至多 1 对 */
#define NNC_SPARSE_PAIR_MAX     (9u * NNC_SPARSE_ROWS_MAX)
/* 稀疏特征通道上限: 与稠密 backbone 同为 64, conv 权重重排区 (cout*cin) 须装得下 im2col */
#define NNC_SPARSE_C_MAX        (64u)

/* decode (classless vel trunk, 无尺寸/朝向) */
#define NNC_DEC_HM              (1u)
#define NNC_DEC_X_STEP          (2.f)
#define NNC_DEC_Y_STEP          (1.f)
#define NNC_DEC_X_MIN           (0.f)
#define NNC_DEC_Y_MIN           (-20.f)
#define NNC_SCORE_THRES         (0.2f)
#define NNC_NMS_THRES           (1.3f)
#define NNC_NMS_WX              (1.f)
#define NNC_NMS_WY              (1.f)
#define NNC_NMS_POST_MAX        (40u)
#define NNC_MAX_DETS            (40u)
#define NNC_MAX_CANDS           (4096u)
/* velocity_ellipse NMS (msrv2_pp64_ch2d_veltrunk_gt548_normal.yaml): 长轴沿胜者速度方向 */
#define NNC_ELLIPSE_THRESH      (1.5f)
#define NNC_ELLIPSE_LENGTH      (5.f)
#define NNC_ELLIPSE_WIDTH       (2.f)
#define NNC_ELLIPSE_MIN_SPEED   (0.5f)
#define NNC_ELLIPSE_FALLBACK_R  (1.f)

/* 工作区容量 */
/* attention 行数上限: 目标数据集真实帧柱数最大 409, 取 512;
 * 注意仍小于 NNC_MAX_PILLARS, 柱数超过时 attention 拒绝 (见 docs/API.md 容量限制) */
#ifndef NNC_ATTN_MAX_M
#define NNC_ATTN_MAX_M          (512u)
#endif
#define NNC_IM2COL_ROWS         (1u)
#define NNC_IM2COL_COLS         (64u)
#define NNC_IM2COL_CIN_MAX      (192u)
#define NNC_IM2COL_K_MAX        (3u)
#define NNC_CONV_COUT_MAX       (128u)
#define NNC_NUM_BUF             (16u)
#define NNC_MAX_OPS             (64u)
#define NNC_MAX_CONV_PARAM      (64u)
#define NNC_MAX_VFE_PARAM       (4u)
#define NNC_MAX_ATTN_PARAM      (4u)
#define NNC_MAX_DEC_PARAM       (4u)
#define NNC_MAX_ELL_PARAM       (4u)
#define NNC_MAX_SPARSE_PARAM    (32u)
#define NNC_BUF_NONE            (0xFFFFu)

/* 对齐: 进入 NEON 的缓冲一率 64 B */
#define NNC_ALIGNED             __attribute__((aligned(64)))

/* 架构分派: aarch64 走 src/neon, 其余落 ref */
#if defined(__aarch64__) && !defined(NNC_USE_NEON)
#define NNC_USE_NEON
#endif

#ifdef __cplusplus
}
#endif

#endif
