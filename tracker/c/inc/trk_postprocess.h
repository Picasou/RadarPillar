#ifndef TRK_POSTPROCESS_H
#define TRK_POSTPROCESS_H

#include "trk_model_pack.h"
#include "nnc.h"

#ifdef __cplusplus
extern "C"
{
#endif

    // 跨支合并输入上限: 三支各至多 NNC_MAX_DETS 个候选
    #define TRK_MERGE_IN_MAX (3u * NNC_MAX_DETS)

    // metadata 必须齐全且合法, 不提供静默阈值回退
    u8_t Trk_PostprocessBind(const Trk_ModelPack_t *pack, Nnc_EllipseParam_t *param);
    // 唯一应用层检测后处理入口: logits → decode + ellipse NMS
    u8_t Trk_PostprocessRun(Nnc_Ctx_t *ctx, const Nnc_Tensor_t *logits, const Nnc_EllipseParam_t *param);
    // 多分支跨支合并: 对齐 PyTorch _merge_predictions 的全局 velocity-ellipse NMS;
    // 输入按分数降序/同分按支内序重排, 输出至多 cap 个; 返回保留数
    u32_t Trk_DetMergeEllipse(Nnc_Det_t *dets, u32_t n, const Nnc_EllipseParam_t *param,
                              Nnc_Det_t *out, u32_t cap);

#ifdef __cplusplus
}
#endif
#endif
