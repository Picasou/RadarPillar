#ifndef NNC_NET_PLAN_H_
#define NNC_NET_PLAN_H_

// 稠密整网: buf 分配 / 对拍节点 / 构建接口
// 层序以模型代码为准 (BaseBEVBackbone + RadarNeXtCenterHead2DVelTrunk):
//   pillarize → vfe → attention → scatter → blk0(1+3) → blk1(1+5) → blk2(1+5)
//   → deblock0(k1) / deblock1(k2) / deblock2(k4) → concat → head_shared → head_trunk
//   → hm / reg / vel (1x1) → concat → decode_nms_ellipse

#include "nnc.h"
#include "nnc_net_common.h"

/*____________________ macros _________________________*/
#define NET_BUF_PTS        (0u)   // 点云 (N,6), 指向外部数据
#define NET_BUF_FEAT       (1u)   // vfe / attention 输出 (32,M)
#define NET_BUF_SCATTER    (2u)   // scatter 出口 (32,80,200) = blk0_l0 输入
// 空间尺寸: scatter 80x200 → blk0 40x100 → blk1 20x50 → blk2 10x25;
// 三个 deblock (k=1/2/4) 都上采样回 40x100, concat 后 head 全程工作在 40x100 (OUT_SIZE_FACTOR=2)
#define NET_BUF_B0A        (3u)   // blk0 偶数步 (64,40,100)
#define NET_BUF_B0B        (4u)   // blk0 奇数步
#define NET_BUF_B0C        (5u)   // blk0 第 2 步; 复用: hm 输出 (1,40,100)
#define NET_BUF_B1A        (6u)   // blk1 偶数步 (64,20,50); 复用: reg 输出 (2,40,100)
#define NET_BUF_B1B        (7u)   // blk1 奇数步; 复用: vel 输出 (2,40,100)
#define NET_BUF_B2A        (8u)   // blk2 偶数步 (64,10,25)
#define NET_BUF_B2B        (9u)   // blk2 奇数步
#define NET_BUF_DB0        (10u)  // deblock0 出口 (64,40,100)
#define NET_BUF_DB1        (11u)  // deblock1 出口 (64,40,100); concat 之后复用: head_shared 输出
#define NET_BUF_DB2        (12u)  // deblock2 出口 (64,40,100)
#define NET_BUF_CAT        (13u)  // concat 出口 (192,40,100) = head_shared 输入
#define NET_BUF_LOGITS     (14u)  // hm/reg/vel concat → logits (5,40,100)
#define NET_BUF_HSH        (15u)  // head_trunk 输出 (64,40,100) = hm/reg/vel 输入

#define NET_CAP_FEAT       (NNC_MAX_PILLARS * NNC_VFE_OUT)
#define NET_CAP_SCATTER    (NNC_SPATIAL_C * NNC_SPATIAL_H * NNC_SPATIAL_W)
#define NET_CAP_B0         (64u * 40u * 100u)
#define NET_CAP_B1         (64u * 20u * 50u)      // 也容纳 reg/vel (2x40x100)
#define NET_CAP_B2         (64u * 10u * 25u)
#define NET_CAP_DB0        (64u * 40u * 100u)
#define NET_CAP_DB1        (64u * 40u * 100u)
#define NET_CAP_DB2        (64u * 40u * 100u)
#define NET_CAP_CAT        (192u * 40u * 100u)
#define NET_CAP_LOGITS     (5u * 40u * 100u)
#define NET_CAP_HSH        (64u * 40u * 100u)

// 整网容差: head 输出是 24 层端到端累积的舍入, 实测 max ~1e-4 (逐层 golden 的 1e-5 只适用于单层);
// 相对判据不变, 最终由 NMS 后检测框逐项匹配兜底
#define NET_HEAD_ATOL      1e-04

#define NET_NODE_MAX       (16u)
#define NET_N_OPS          (31u)

/*____________________ struct _________________________*/
// 对拍节点: 跑完前 opAfter 个 op 后, buf 内即该节点输出
typedef struct
{
    char name[32];
    u32_t opAfter;
    u16_t buf;
    u32_t c;
    u32_t h;
    u32_t w;
} Nnc_NetNode_t;

typedef struct
{
    u32_t nNodes;
    Nnc_NetNode_t node[NET_NODE_MAX];
} Nnc_NetPlan_t;

/*____________________ interface ______________________*/
// nnc_net_params.c: 解析 weights.meta → vfe/attn/ell 参数块 (conv 参数由 net_build_ops 填)
u8_t net_load_params(Nnc_Ctx_t* ctx, const Nnc_Meta_t* wm, const f32_t* wdata, size_t wn);
u8_t net_seg(const Nnc_Meta_t* wm, const char* name, size_t wn, size_t* off, size_t* cnt);
u8_t net_layer_row(const Nnc_Meta_t* wm, const char* name, long* f, u8_t* isDeconv);

// nnc_net_ops.c: 建稠密整网算子表 (31 个 op, conv[0..23]) 与对拍节点
u8_t net_build_ops(Nnc_Ctx_t* ctx, const Nnc_Meta_t* wm, const f32_t* wdata, size_t wn,
                   Nnc_NetPlan_t* plan);

#endif
