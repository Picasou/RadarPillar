#ifndef NNC_OPS_H_
#define NNC_OPS_H_

#include "nnc_types.h"
#include "nnc_cfg.h"
#include "nnc_com.h"

#ifdef __cplusplus
extern "C"
{
#endif

/*____________________ interface ______________________*/
/* nnc_pillarize: 点云 → 柱, 半开区间, 每柱前 16 点, 首现序
 * 输入   pts  (num,6) = x,y,z,dop_x_gnd,dop_y_gnd,rcs
 * 输出   pillars (NNC_MAX_PILLARS) 与 *pillarNum
 * 约束   x/y/z 半开区间 [min,max); 格内点数超限丢弃, 柱数超限丢弃
 * 精度   整数逐位, 无浮点累加
 * 依据   golden/pillarize/<case>.meta */
u8_t nnc_pillarize(Nnc_Ctx_t* ctx, const f32_t* pts, u32_t num,
                   Nnc_Pillar_t* pillars, u32_t* pillarNum);

/* nnc_vfe: 12 维特征 → 折叠 Linear → ReLU → max(含 pad 行)
 * 输入   pts (N,6), pillars (M), p 指向折叠权重, geo 本上下文柱几何 (中心偏移取自 geo)
 * 输出   out (M,NNC_VFE_OUT)
 * 权重   p->w (cout,cin) 按行折叠, p->b (cout) 已含 BN
 * 约束   pad 行先乘零再进 Linear, 其原值为 0 → max 初值 n<16 取 0, n==16 取 -FLT_MAX
 * 精度   FP32, 先乘后加不融合, k 升序
 * 依据   golden/vfe/<case>.meta */
u8_t nnc_vfe(Nnc_Workspace_t* ws, const f32_t* pts, const Nnc_Pillar_t* pillars, u32_t num,
             const Nnc_VfeParam_t* p, const Nnc_Geo_t* geo, f32_t* out);

/* nnc_attention: 单头自注意力 + FFN + LN, 原地
 * 输入   feat (M,NNC_ATTN_D), 原地覆写
 * 输出   feat (M,NNC_ATTN_D)
 * 权重   p 内 12 个块, 均为 PyTorch 原生布局
 * 约束   M ≤ NNC_ATTN_MAX_M; 空输入直接返回 TRUE
 * 精度   FP32, 先乘后加不融合, k 升序; LN 用 double 累加
 * 依据   golden/attention/<case>.meta */
u8_t nnc_attention(Nnc_Workspace_t* ws, f32_t* feat, u32_t m, const Nnc_AttnParam_t* p);

/* nnc_scatter: 柱 → (C,H,W), 清零后逐柱写
 * 输入   pillars (M), feat (M,C)
 * 输出   out (C,H,W) 通道优先, idx=c*H*W+h*W+w
 * 约束   out 先整体清零; 柱坐标须在网格内
 * 精度   逐位拷贝
 * 依据   golden/scatter/<case>.meta */
u8_t nnc_scatter(Nnc_Ctx_t* ctx, const Nnc_Pillar_t* pillars, u32_t num,
                 const f32_t* feat, Nnc_Tensor_t* out);

/* nnc_scatter_quant: Scatter 与 QuantizeLinear 融合, 填图时直接量化写 u8
 * 输入   pillars (M), feat (M,C) f32
 * 输出   out (C,H,W) u8; Q 参数取自 out 自身
 * 约束   空格写 out->zeroPoint; 非有限值整层拒绝; 柱坐标须在网格内
 * 精度   与"先写 f32 scatter、再逐元素 Q"逐位相同 (同一 nnc_quantize_f32)
 * 依据   nnc_scatter + nnc_quantize 的组合语义 */
u8_t nnc_scatter_quant(Nnc_Ctx_t* ctx, const Nnc_Pillar_t* pillars, u32_t num,
                       const f32_t* feat, Nnc_Tensor_t* out);

/* nnc_conv2d: 2D 卷积, BN-ReLU 已折叠
 * 输入   pIn   (Cin,H,W) 通道优先
 * 输出   pOut  (Cout,Hout,Wout), Hout=(H+2*(prepad+pad)-Kh)/s+1
 * 权重   pW (Cout,Cin,Kh,Kw), pB Cout
 * 约束   K=1 或 3; s=1 或 2; (s=2,K=3) 时 prepad=1,pad=0; (s=1,K=3) 时 prepad=0,pad=1
 * 精度   FP32, 先乘后加不融合, k 升序(通道外, 核内行优先)
 * 依据   golden/conv2d/<case>.meta */
u8_t nnc_conv2d(Nnc_Workspace_t* ws, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                const Nnc_ConvParam_t* p);

/* nnc_convtranspose2d: 2D 转置卷积, BN-ReLU 已折叠
 * 输入   pIn   (Cin,H,W)
 * 输出   pOut  (Cout,H*k,W*k)
 * 权重   pW (Cin,Cout,Kh,Kw) PyTorch ConvTranspose2d 原生布局, pB Cout
 * 约束   k == s 且为 2 或 4; 块间不重叠; prepad/pad 忽略
 * 精度   FP32, 先乘后加不融合, cin 升序
 * 依据   golden/convtranspose2d/<case>.meta */
u8_t nnc_convtranspose2d(Nnc_Workspace_t* ws, const Nnc_Tensor_t* in, Nnc_Tensor_t* out,
                         const Nnc_ConvParam_t* p);

/* nnc_concat: 通道拼接
 * 输入   in[0..num) 各 (Ci,H,W), H/W 须一致
 * 输出   out (sum Ci,H,W)
 * 约束   1 ≤ num ≤ NNC_MAX_BUF; 不做分块写
 * 精度   逐位拷贝
 * 依据   golden/concat/<case>.meta */
u8_t nnc_concat(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* const* in, u32_t num, Nnc_Tensor_t* out);

/* nnc_add: 逐元素相加
 * 输入   a,b 形状一致 (C,H,W)
 * 输出   out = a + b
 * 约束   形状逐维一致
 * 精度   FP32 逐元素, 单次加法
 * 依据   golden/add/<case>.meta */
u8_t nnc_add(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* a, const Nnc_Tensor_t* b, Nnc_Tensor_t* out);

/* nnc_decode_nms: sigmoid → 分数阈值 → 范围掩膜 → circle NMS, classless
 * 输入   logits (hm+4,H,W): hm(1) reg_dx reg_dy vel_vx vel_vy
 * 输出   dets (NNC_MAX_DETS) 与 *detNum, 按分数降序
 * 约束   无 topk; 距离判据 nmsWx*dx^2 + nmsWy*dy^2 ≤ nmsThres; 保留前 postMax 个
 * 精度   FP32; sigmoid 用 expf, 排序按分数降序/cell 升序
 * 依据   golden/decode_nms/<case>.meta */
u8_t nnc_decode_nms(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* logits, const Nnc_DecodeParam_t* p,
                    Nnc_Det_t* dets, u32_t* detNum);

/* nnc_decode_nms_ellipse: sigmoid → 分数阈值 → 范围掩膜 → velocity_ellipse NMS, classless
 * 输入   logits (hm+4,H,W): hm(1) reg_dx reg_dy vel_vx vel_vy
 * 输出   dets (NNC_MAX_DETS) 与 *detNum, 按分数降序
 * 权重   p->base 同 circle; p->ellThres/ellLen/ellWid/minSpeed/fallbackR 为椭圆参数
 * 约束   胜者速度 < minSpeed 或非有限时回退圆 (dist^2 <= fallbackR^2); 否则沿胜者速度方向
 *        归一化马氏距离平方 (u/(ellLen/2))^2 + (v/(ellWid/2))^2 <= ellThres 抑制; 保留前 postMax 个
 * 精度   FP32 候选与排序 (同分 cell 降序, 对应 argsort()[::-1]); 椭圆归一化用 double 累加
 * 依据   golden/decode_nms_ellipse/<case>.meta、pcdet centernet_utils.velocity_ellipse_nms */
u8_t nnc_decode_nms_ellipse(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* logits, const Nnc_EllipseParam_t* p,
                            Nnc_Det_t* dets, u32_t* detNum);

/* nnc_sparse_build: 稀疏坐标 → 规范行序 + 每个 kernel offset 的 (in_idx,out_idx) 规则表
 * 输入   coords (num,2) u16 x/y, 行序任意, 不允许重复坐标
 * 输出   rule->outCoords (numOut,2) 按 (y*Wout+x) 升序; numPerLoc[9]; pair (kv 主序); pairOff[10]
 * 约束   k=3; s=1 或 2; subm=1 时 s=1 且 numOut=num; H*W 与 Hout*Wout ≤ NNC_SPARSE_CELL_MAX
 * 精度   整数逐位; 每个 kv 内 pair 按输入排序行号升序
 * 依据   golden/sparse_build/<case>.meta */
u8_t nnc_sparse_build(Nnc_Ctx_t* ctx, const u16_t* coords, u32_t num,
                      const Nnc_SparseBuildParam_t* p, Nnc_SparseRule_t* rule);

/* nnc_sparse_subm: 稀疏 SubM 3×3, stride 1, 活跃集不变
 * 输入   in (num,cin), coords (num,2) u16, 行序任意但须唯一
 * 输出   out (num,cout), outCoords (num,2) 行序 = 输入行序 (与 spconv SubM 一致)
 * 权重   p->wgt (cout,cin,3,3), p->bias cout, BN 已折叠
 * 约束   p->subm=1, s=1, pad=1; 9 个 offset 全量生成, 不学 spconv 的半套反向复用
 * 精度   FP32, gemm_ref k 升序, kv 升序累加, 最后 +b 与可选 ReLU
 * 依据   golden/sparse_subm/<case>.meta */
u8_t nnc_sparse_subm(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                     const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                     u32_t outCap, u32_t* numOut);

/* nnc_sparse_strided: 稀疏 stride 2 卷积, padding 1
 * 输入   in (num,cin), coords (num,2) u16, 行序任意但须唯一
 * 输出   out (numOut,cout), outCoords (numOut,2) 按 (y*Wout+x) 升序
 * 权重   p->wgt (cout,cin,3,3), p->bias cout, BN 已折叠
 * 约束   p->subm=0, s=2, pad=1; numOut 由输出格并集生成, 调用方须给足 out 与 outCoords 容量
 * 精度   同 nnc_sparse_subm
 * 依据   golden/sparse_strided/<case>.meta、golden/sparse_chain/<case>.meta */
u8_t nnc_sparse_strided(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                        const Nnc_SparseConvParam_t* p, f32_t* out, u16_t* outCoords,
                        u32_t outCap, u32_t* numOut);

/* nnc_sparse_to_dense: 稀疏 (num,C) → 稠密 (C,H,W)
 * 输入   in (num,C), coords (num,2) u16; out->c/h/w 描述目标网格
 * 输出   out 先整体清零, 再逐行写入 out->data[c*H*W + y*W + x]
 * 约束   坐标须在网格内; 越界返回失败
 * 精度   逐位拷贝
 * 依据   golden/sparse_to_dense/<case>.meta */
u8_t nnc_sparse_to_dense(Nnc_Ctx_t* ctx, const f32_t* in, const u16_t* coords, u32_t num,
                         Nnc_Tensor_t* out);

/* nnc_sparse_from_dense: 稠密 (C,H,W) → 稀疏 (num,C), 活跃集按坐标表继承
 * 输入   in (C,H,W), coords (num,2) u16
 * 输出   out (num,C), 行序 = 坐标表行序
 * 约束   活跃集不按特征非零判定 (BN+ReLU 后活跃格可能全零)
 * 精度   逐位拷贝
 * 依据   golden/sparse_from_dense/<case>.meta */
u8_t nnc_sparse_from_dense(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, const u16_t* coords,
                           u32_t num, f32_t* out);

/* nnc_quantize: f32 → u8 逐元素仿射量化, RNE, 饱和
 * 输入   in (C,H,W) f32
 * 输出   out (C,H,W) u8, real = out->scale * (q - out->zeroPoint)
 * 约束   Q 参数取自 out 自身; 非有限激活整层拒绝, 不默认为 0
 * 精度   整数逐位
 * 依据   quant_ref.quantize_f32 */
u8_t nnc_quantize(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, Nnc_Tensor_t* out);

/* nnc_dequantize: u8 → f32 逐元素反量化
 * 输入   in (C,H,W) u8, Q 参数取自 in 自身
 * 输出   out (C,H,W) f32 = in->scale * (q - in->zeroPoint)
 * 精度   整数中心化后单次 f32 乘
 * 依据   quant_ref.dequantize_u8 */
u8_t nnc_dequantize(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* in, Nnc_Tensor_t* out);

/* nnc_concat_quant: 量化通道拼接, 各输入对齐到输出 scale
 * 输入   in[0..num) 各 (Ci,H,W) u8, H/W 须一致
 * 输出   out (sum Ci,H,W) u8
 * 约束   mult[n]/shift[n] 为离线定点参数, 板端不重算比例; 同 Q 参数走字节拷贝
 * 精度   整数逐位, 每元素仅一次 RNE requant
 * 依据   quant_ref.run_integer_graph 的 concat 分支 */
u8_t nnc_concat_quant(Nnc_Ctx_t* ctx, const Nnc_Tensor_t* const* in, u32_t num, Nnc_Tensor_t* out,
                      const s32_t* mult, const u32_t* shift);

#ifdef __cplusplus
}
#endif

#endif
