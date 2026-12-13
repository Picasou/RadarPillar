"""Freespace 热图头: IN_CHANNELS(默认 64, N4 add32 时 32) → 3×3(32)+BN+ReLU[+SE] → 1×1(1) → 道路线热图 logits.

输入 t (B,C,40,100) 来自 TrunkSepHead.last_trunk(检测头与 freespace 头共用同一张特征图).
参数量 = Conv3×3 in_ch×32×9 + BN(32) 64 + Conv1×1 32→1 33:
  IN_CHANNELS=64 → 18,529; HEAD_V2.SE=True 时 +552(FC1 32×8+8 + FC2 8×32+32) = 19,081.
  IN_CHANNELS=32(Fix 3 N4) → 9,313 / 开 SE 9,865.
(方案文档写的 18,464/18,561 是 64×32×9 的手算误差, 正确值 18,432; 以实际计数为准.)

HEAD_V2:
  SE        ReLU 后接通道门控 s=sigmoid(FC2(ReLU(FC1(avgpool_hw(x))))), x=x*s
  UPSAMPLE  >1 时先对 trunk 特征双线性上采样(UPSAMPLE=2: 40×100 → 80×200, 1m×0.5m 格)再卷积;
            训练 loss 用同倍最近邻上采样的 GT, 推理时 map 由检测器以 DOWNSAMPLE×DOWNSAMPLE max pooling 降回 40×100
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# 正样本比 2.39%(fs548 全集栅格化统计) → focal 稳定初始 bias
DEFAULT_POS_RATIO = 0.0239
EXPECTED_NUM_PARAMS = 18529          # IN_CHANNELS=64: 64×32×9 + 64 + 33
SE_NUM_PARAMS = 552          # reduction=4: 32×8+8 + 8×32+32
EXPECTED_NUM_PARAMS_V2_SE = EXPECTED_NUM_PARAMS + SE_NUM_PARAMS


class SEBlock(nn.Module):
    """通道门控: s = sigmoid(FC2(ReLU(FC1(avgpool_hw(x))))), 输出 x*s(逐通道)."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(int(channels // reduction), 1)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        """
        前向: (B,C,H,W) → 同形状; 门控 s (B,C,1,1) 逐通道相乘
        """
        s = torch.sigmoid(self.fc2(torch.relu(self.fc1(x.mean(dim=(2, 3))))))
        return x * s.unsqueeze(-1).unsqueeze(-1)


class FreespaceHeatmapHead(nn.Module):
    """trunk 特征 → 1 通道热图 logits; 不含 sigmoid(loss 内部做)."""

    def __init__(self, model_cfg):
        super().__init__()
        in_ch = int(model_cfg.get('IN_CHANNELS', 64))
        mid_ch = int(model_cfg.get('MID_CHANNELS', 32))
        out_ch = int(model_cfg.get('OUT_CHANNELS', 1))
        pos_ratio = float(model_cfg.get('POS_RATIO', DEFAULT_POS_RATIO))
        head_v2 = model_cfg.get('HEAD_V2', None) or {}
        self.upsample = int(head_v2.get('UPSAMPLE', 1))
        # 评测 map 降采样倍率: 缺省同输入上采样(旧 stride1: 80×200 → maxpool 回 40×100);
        # ROI 版本 GT 与头输出同尺寸(120×100), 配 DOWNSAMPLE=1 不降采样
        self.map_downsample = int(head_v2.get('DOWNSAMPLE', self.upsample))
        self.se_enabled = bool(head_v2.get('SE', False))
        self.conv = nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(mid_ch)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(mid_ch, int(head_v2.get('SE_REDUCTION', 4))) if self.se_enabled else None
        self.final = nn.Conv2d(mid_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=True)
        # CenterPoint 惯例: bias = -log((1-π)/π), 初始 sigmoid(bias) ≈ π
        self.final.bias.data.fill_(-math.log((1.0 - pos_ratio) / pos_ratio))
        n = sum(p.numel() for p in self.parameters())
        # 参数量随 IN_CHANNELS 变: 64 → 18,529(+SE 19,081); 32(Fix 3 N4 add32) → 9,313(+SE 9,865)
        expect = in_ch * mid_ch * 9 + 2 * mid_ch + mid_ch * out_ch + out_ch
        expect += SE_NUM_PARAMS if self.se_enabled else 0
        assert n == expect, 'FreespaceHeatmapHead 参数量 %d != 预期 %d' % (n, expect)
        if self.se is not None:
            n_se = sum(p.numel() for p in self.se.parameters())
            assert n_se == SE_NUM_PARAMS, 'SE 参数量 %d != 预期 %d' % (n_se, SE_NUM_PARAMS)

    def forward(self, t):
        """
        前向: trunk 特征 (B,64,40,100) → logits (B,1,40,100); UPSAMPLE=2 时输出 (B,1,80,200)
        """
        if self.upsample > 1:
            t = F.interpolate(t, scale_factor=self.upsample, mode='bilinear', align_corners=False)
        out = self.relu(self.bn(self.conv(t)))
        if self.se is not None:
            out = self.se(out)
        return self.final(out)
