"""Freespace 逐格 focal loss(CenterNet/CenterPoint 逐像素版, α=2 β=4) + 可选 Dice / pos·neg 加权 / soft-argmax 定位(head v2).

只在 valid 列(有线覆盖的列)计 loss; 分母只数 Y=1 中心格(不含邻格).

参数化开关, 缺省值 = 原版(A)行为:
  NEIGHBOR_WEIGHT  真值邻格权重. LABELS_MAP 编码 0.5(=128), 这里在 loss 内重标: 0.5 → NEIGHBOR_WEIGHT.
                   不改数据; 0.25 让邻格负样本的 focal 权重 (1-Y)^4 从 1/16 升到 ~0.32, 抑制"全亮".
                   0.0 = 邻格作硬负样本(center-only 变体 A).
  NEIGHBOR_IGNORE  True 时邻格既不算正也不算负, 从 focal/Dice/loc 全部剔除(center-only 变体 B); 优先于 NEIGHBOR_WEIGHT.
  DICE_WEIGHT      valid 列内 Dice loss 权重, 0 = 关. Dice 直接优化重叠, 对 2.3% 正样本比的类别不平衡更鲁棒.
  POS_WEIGHT       pos 项倍率, 1.0 = 原版.
  NEG_WEIGHT       neg 项倍率, 1.0 = 原版.
  LOC_WEIGHT       soft-argmax 行定位 loss 权重, 0 = 关(Fix 3 "L1 loss" 缺省; 旧 loss 显式 0.5).
                   逐 GT 中心列 j 的期望行 E_j=Σ r·p_r/(Σ p_r+1e-6), 与 GT 中心行均值的 L1(乘以行高 loc_row_m 换算到米),
                   只算 GT 中心格所在列.
  LOC_ROW_M        行高(米): 40 行(1m) = 1.0, 80 行(0.5m) = 0.5.
  GT_UPSAMPLE      >1 时 loss 内把 GT map/valid 最近邻上采样同倍(配合 stride-1 高分辨率头).

训练期改进项(try4, 推理/部署零增量):
  DT_WEIGHT        距离变换加权边界项权重(追加, 不替换 Dice). 逐格 BCE × w, 只算 valid 列.
                   E2′(2026-12-07): w_neg = 1 − exp(−min(d, DT_DIST_MAX_M)/DT_SIGMA_M), 随距离增大, 只作用在
                   negatives, positives 权重 1 照旧; 旧实现 w = exp(−d/σ) 方向反了(远处错误几乎不罚).
  DT_SIGMA_M       距离权重尺度(米), E2′ 缺省 1.0.
  DT_DIST_MAX_M    距离截断上限(米), 缺省 30.
  USE_OBSERVED_MASK True 时用 gt_observed(BEV 有点/邻格有点) 把无观测格的负样本 ignore; 正样本不受影响.
  ABL_WEIGHT       ABL 式主动边界项权重: 4p(1-p)·dist(米)/ABL_NORM_M, 只算 valid 列; 最后 ABL_FRAC 段 epoch 才启用.
  ABL_START_ITER   从第几个训练 iter 起启用 ABL(由 cfg 按 iters_per_epoch 换算).
  ABL_NORM_M       距离归一化尺度(米), 使该项量纲 ~[0,1].
  CLDICE_WEIGHT    soft-clDice 权重(与 Focal+Dice 组合); 0 = 关.
  CLDICE_ITERS     soft skeleton 迭代次数.

try5/E5′ 训练期改进(与 E3 的 observed ignore 无关, 推理/部署零增量):
  SUPPORT_WEIGHT   λ: 无回波正例惩罚权重, 0 = 关.
                   主 loss 不变(不删任何负样本); 惩罚只作用在"预测为正但该格无回波"的置信度上.
  SUPPORT_GAMMA    γ: p 的指数(γ=2 → focal 式, 只重罚自信正例, 弱预测几乎不罚).
  E5′ 修正(2026-12-07): L_support = λ × mean_cells(p^γ × (1 − observed) × (1 − gt_positive) × gt_valid);
                   旧实现漏了后两个掩码, 把 GT 正例(真线无回波格)和 ignore 带/ROI 外也罚了, 压制真阳性.
                   GT 正例格(pos_mask)不罚; ignore 带(NEIGHBOR_IGNORE 邻格)/ROI 外(valid=0)不罚.
  mean 按全部格子取平均(不是求和), 避免场景规模漂移; observed 由原始点云在 native 栅格生成(点格 + 3×3 邻域).

静态点独立实验(默认关闭，不替换E5′):
  STATIC_SUPPORT_WEIGHT λ: λ·mean(sigmoid(logits)^2·(1-S)·(1-GTpos)·valid_eff·support_valid)。
  原始sigmoid不clamp、全batch全图均值；S来自显式校准和有效ego，invalid帧支项0。
  last_static为加权支项；last_static_grad_rms/max为该支项对logits的解析梯度量级。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HeatmapFocalLoss(nn.Module):
    """逐格 focal: pos=(1-p)^2·log p @Y=1; neg=(1-Y)^4·p^2·log(1-p) @Y<1; 可选 Dice + pos/neg 加权 + soft-argmax 定位."""

    def __init__(self, alpha=2.0, beta=4.0, clamp=1e-4,
                 neighbor_weight=0.5, dice_weight=0.0, pos_weight=1.0, neg_weight=1.0,
                 loc_weight=0.0, loc_row_m=1.0, gt_upsample=1, neighbor_ignore=False,
                 dt_weight=0.0, dt_sigma_m=1.0, dt_dist_max_m=30.0, use_observed=False,
                 abl_weight=0.0, abl_start_iter=0, abl_norm_m=10.0,
                 cldice_weight=0.0, cldice_iters=10,
                 support_weight=0.0, support_gamma=2.0, static_support_weight=0.0, dynamic_support_weight=0.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.clamp = clamp
        self.neighbor_weight = float(neighbor_weight)
        # 邻格 ignore(center-only 目标 B 变体): 邻格既不算正也不算负, 从 focal/Dice/loc 全部剔除
        self.neighbor_ignore = bool(neighbor_ignore)
        self.dice_weight = float(dice_weight)
        self.pos_weight = float(pos_weight)
        self.neg_weight = float(neg_weight)
        self.loc_weight = float(loc_weight)
        self.loc_row_m = float(loc_row_m)
        self.gt_upsample = int(gt_upsample)
        # try4 训练期改进: 缺省全关 → 与 Fix 3 N4 行为逐位一致
        self.dt_weight = float(dt_weight)
        self.dt_sigma_m = float(dt_sigma_m)
        self.dt_dist_max_m = float(dt_dist_max_m)
        self.use_observed = bool(use_observed)
        self.abl_weight = float(abl_weight)
        self.abl_start_iter = int(abl_start_iter)
        self.abl_norm_m = float(abl_norm_m)
        self.cldice_weight = float(cldice_weight)
        self.cldice_iters = int(cldice_iters)
        # try5: 无回波正例惩罚(缺省关 → 与 N4 逐位一致)
        self.support_weight = float(support_weight)
        self.support_gamma = float(support_gamma)
        self.last_support = 0.0           # 最近一次 forward 的 L_support(未乘 λ), 供训练日志分开打印
        self.last_main = 0.0              # 最近一次 forward 的主 loss(Focal+2×Dice, 不含 L_support)
        self._it = 0                     # ABL 启用的 iter 计数(仅训练 forward 增长)
        self.static_support_weight = float(static_support_weight)
        if not 0. <= self.static_support_weight < float('inf'):
            raise ValueError('STATIC_SUPPORT_WEIGHT must be nonnegative')
        self.last_static = 0.0
        self.last_static_grad_rms = 0.0
        self.last_static_grad_max = 0.0
        self.dynamic_support_weight = float(dynamic_support_weight)
        if not 0. <= self.dynamic_support_weight < float('inf'):
            raise ValueError('DYNAMIC_SUPPORT_WEIGHT must be nonnegative')
        self.last_dyn = 0.0
        self.last_dyn_grad_rms = 0.0
        self.last_dyn_grad_max = 0.0

    def forward(self, logits, gt_map, gt_valid, gt_dist=None, gt_observed=None,
                static_support=None, static_support_valid=None, dynamic_support=None, dynamic_support_valid=None):
        """
        计算 loss: logits (B,1,H,W) / gt_map (B,1,H,W) {0,0.5,1} / gt_valid (B,1,H,W) {0,1} → 标量
            gt_dist (B,1,H,W) 到 GT 中心格的距离(米, 训练期可选); gt_observed (B,1,H,W) 观测掩码(可选)
            启用 SUPPORT_WEIGHT 时把主 loss / L_support(未乘 λ 的原始均值)分别留在 last_main / last_support 供日志打印
        """
        p_raw = torch.sigmoid(logits)          # 定位 loss 用未 clamp 的原始概率(避免 clamp 地板引入 ~0.03 行偏置)
        p = p_raw.clamp(self.clamp, 1.0 - self.clamp)
        # dataloader 的 GT 是 (B,H,W)(无通道维), 这里补成 (B,1,H,W); 否则会与 (B,1,H,W) 的预测
        # 广播成 (B,B,H,W) —— 跨帧混算且 loss 放大 ~B 倍的静默 bug
        if gt_map.dim() == logits.dim() - 1:
            gt_map = gt_map.unsqueeze(1)
        if gt_valid.dim() == logits.dim() - 1:
            gt_valid = gt_valid.unsqueeze(1)
        if gt_dist is not None and gt_dist.dim() == logits.dim() - 1:
            gt_dist = gt_dist.unsqueeze(1)
        if gt_observed is not None and gt_observed.dim() == logits.dim() - 1:
            gt_observed = gt_observed.unsqueeze(1)
        gt_hw = gt_map.shape[-2:]
        if self.gt_upsample > 1:
            gt_map = F.interpolate(gt_map, scale_factor=self.gt_upsample, mode='nearest')
            gt_valid = F.interpolate(gt_valid, scale_factor=self.gt_upsample, mode='nearest')
            if gt_dist is not None and gt_dist.shape[-2:] == gt_hw:
                gt_dist = F.interpolate(gt_dist, scale_factor=self.gt_upsample, mode='nearest')
            if gt_observed is not None and gt_observed.shape[-2:] == gt_hw:
                gt_observed = F.interpolate(gt_observed, scale_factor=self.gt_upsample, mode='nearest')
        # 辅助图与预测尺寸对齐(原生分辨率标签已是对齐尺寸时不重复放大)
        if gt_dist is not None and gt_dist.shape[-2:] != logits.shape[-2:]:
            gt_dist = F.interpolate(gt_dist.float(), size=logits.shape[-2:], mode='nearest')
        if gt_observed is not None and gt_observed.shape[-2:] != logits.shape[-2:]:
            gt_observed = F.interpolate(gt_observed.float(), size=logits.shape[-2:], mode='nearest')
        assert gt_map.shape[-2:] == logits.shape[-2:] and gt_valid.shape[-2:] == logits.shape[-2:], (
            'GT/预测空间尺寸不一致: %s vs %s' % (tuple(gt_map.shape), tuple(logits.shape)))
        gt_map = gt_map.to(p.dtype)
        gt_valid = gt_valid.to(p.dtype)
        pos_mask = gt_map.eq(1.0)
        neigh_mask = gt_map.eq(0.5)
        if self.neighbor_ignore:
            # 邻格不计 loss: 把 valid 置 0 即从 focal/Dice/loc 全部剔除(loc 的 col_has/center 只看中心格, 不受影响)
            gt_valid = gt_valid * (~neigh_mask).to(p.dtype)
        # 邻格 0.5 → NEIGHBOR_WEIGHT(loss 内重标, 数据不变); 中心格/背景不动
        elif self.neighbor_weight != 0.5:
            gt_map = torch.where(pos_mask, gt_map,
                                 torch.where(gt_map.eq(0.5),
                                             torch.full_like(gt_map, self.neighbor_weight), gt_map))
        neg_mask = gt_map.lt(1.0)
        # 观测掩码: 无回波格不当负样本(正样本保留), 只影响训练
        if self.use_observed and gt_observed is not None:
            obs = gt_observed.gt(0.5).to(p.dtype)
            neg_mask = neg_mask & obs.gt(0.5)
        else:
            obs = None
        pos = (1.0 - p).pow(self.alpha) * torch.log(p)
        neg = (1.0 - gt_map).pow(self.beta) * p.pow(self.alpha) * torch.log(1.0 - p)
        loss = -gt_valid * (self.pos_weight * pos * pos_mask + self.neg_weight * neg * neg_mask)
        denom = (gt_valid * pos_mask).sum().clamp(min=1.0)
        loss = loss.sum() / denom
        # Dice: valid 列内 soft Dice, 目标 = 仅中心格(邻格不算正, 否则 3 格宽带子又被撑开), eps 1e-6
        if self.dice_weight > 0:
            target = (pos_mask & gt_valid.gt(0.5)).to(p.dtype)
            if obs is not None:
                prob = p * gt_valid * torch.clamp(obs + pos_mask.to(p.dtype), max=1.0)
            else:
                prob = p * gt_valid
            inter = (prob * target).sum()
            dice = 1.0 - (2.0 * inter + 1e-6) / (prob.sum() + target.sum() + 1e-6)
            loss = loss + self.dice_weight * dice
        if self.loc_weight > 0:
            loss = loss + self.loc_weight * self._loc_loss(p_raw, pos_mask, gt_valid)
        # ---- try4 E2′: 距离变换加权边界项(追加, 不替换 Dice; 权重随距离增大) ----
        if self.dt_weight > 0 and gt_dist is not None:
            dist = torch.clamp(gt_dist.to(p.dtype), max=self.dt_dist_max_m)
            bce = F.binary_cross_entropy_with_logits(logits, pos_mask.to(p.dtype), reduction='none')
            # E2′: w_neg = 1 − exp(−d/σ) 随距离增大(旧实现 exp(−d/σ) 方向反了, 远处错误几乎不罚);
            # 只作用在 negatives, positives 权重 1 照旧; gt_valid/邻格 ignore 语义不变
            w_neg = 1.0 - torch.exp(-dist / max(self.dt_sigma_m, 1e-6))
            w = (pos_mask.to(p.dtype) + neg_mask.to(p.dtype) * w_neg) * gt_valid
            loss = loss + self.dt_weight * (bce * w).sum() / w.sum().clamp(min=1e-6)
        # ---- try4: ABL 式主动边界项(最后 ABL_FRAC 段 epoch 启用; 二分类 concat [pred,-pred] 的 softmax 边界激活) ----
        if self.training:
            self._it += 1
        if self.abl_weight > 0 and gt_dist is not None and self._it >= self.abl_start_iter:
            # q0 = softmax(concat([logits, -logits]))[0] = sigmoid(2·logits); 4q0q1 在 pred=0.5 处最大
            q0 = torch.sigmoid(2.0 * logits)
            b = 4.0 * q0 * (1.0 - q0) * gt_valid
            d = torch.clamp(gt_dist.to(p.dtype), max=self.abl_norm_m) / max(self.abl_norm_m, 1e-6)
            bsum = b.sum(dim=(1, 2, 3)).clamp(min=1e-6)
            abl = ((b * d).sum(dim=(1, 2, 3)) / bsum).mean()
            loss = loss + self.abl_weight * abl
        # ---- try4: soft-clDice(拓扑/连通性项) ----
        if self.cldice_weight > 0:
            target = (pos_mask & gt_valid.gt(0.5)).to(p.dtype)
            prob = p * gt_valid
            skel_p = _soft_skeleton(prob, self.cldice_iters)
            skel_t = _soft_skeleton(target, self.cldice_iters)
            tprec = (skel_p * target).sum() / skel_p.sum().clamp(min=1e-6)
            tsens = (skel_t * prob).sum() / skel_t.sum().clamp(min=1e-6)
            cldice = 2.0 * tprec * tsens / (tprec + tsens).clamp(min=1e-6)
            loss = loss + self.cldice_weight * (1.0 - cldice)
        # ---- try5/E5′: 无回波正例惩罚(主 loss 不变, 不删任何负样本) ----
        # L_support = λ × mean_cells( p^γ × (1 − observed) × (1 − gt_positive) × gt_valid ):
        # 预测越自信且该格无任何回波 → 罚越大; GT 正例(真线中心格)与 ignore 带/ROI 外不罚
        # (旧实现漏了后两个掩码, 会惩罚无回波的真线格 → 压制真阳性);
        # mean 按全部格子取平均(不求和), 与场景规模解耦; observed 缺省(推理/未开数据开关)时该项为 0.
        self.last_main = loss.detach()
        self.last_support = 0.0
        if self.support_weight > 0 and gt_observed is not None:
            unobserved = 1.0 - gt_observed.gt(0.5).to(p.dtype)
            support_mask = gt_valid * (~pos_mask).to(p.dtype)
            support = (p.pow(self.support_gamma) * unobserved * support_mask).mean()
            self.last_support = float(support.detach().item())
            loss = loss + self.support_weight * support
        self.last_static = 0.0
        self.last_static_grad_rms = 0.0
        self.last_static_grad_max = 0.0
        if self.static_support_weight > 0:
            if static_support is None or static_support_valid is None:
                raise ValueError('static support loss requires explicit support and frame validity')
            s = static_support.unsqueeze(1) if static_support.dim() == 3 else static_support
            if s.shape != logits.shape or static_support_valid.numel() != logits.shape[0]:
                raise ValueError('static support must match native logits and batch validity')
            frame_valid = static_support_valid.reshape(-1, 1, 1, 1).to(p_raw.dtype)
            torch._assert_async((torch.isfinite(frame_valid) & ((frame_valid == 0) | (frame_valid == 1))).all(),
                                'static frame validity must be finite binary')
            # 无效帧即使占位值为NaN也不得污染支项；有效数据由物理reader提供二值图。
            s = torch.where(frame_valid > .5, s.to(p_raw.dtype), torch.ones_like(p_raw))
            torch._assert_async((torch.isfinite(s) & ((s == 0) | (s == 1))).all(),
                                'static support must be finite binary for valid frames')
            mask = gt_valid * (~pos_mask).to(p_raw.dtype) * (1. - s) * frame_valid
            weighted = self.static_support_weight * (p_raw.square() * mask).mean()
            self.last_static = weighted.detach()
            # dL_static/dlogits 的精确解析值，仅detach诊断，不额外反向/碎GPU调用。
            grad = (self.static_support_weight * 2. / p_raw.numel()) * p_raw.detach().square() * (1. - p_raw.detach()) * mask.detach()
            self.last_static_grad_rms = grad.square().mean().sqrt()
            self.last_static_grad_max = grad.abs().amax()
            loss = loss + weighted
        # λdyn=0完全跳过旁路：包括NaN占位都不读取，原static-only算术路径逐位不变。
        self.last_dyn = 0.0
        self.last_dyn_grad_rms = 0.0
        self.last_dyn_grad_max = 0.0
        if self.dynamic_support_weight > 0:
            if dynamic_support is None or dynamic_support_valid is None:
                raise ValueError('dynamic support loss requires explicit support and frame validity')
            d = dynamic_support.unsqueeze(1) if dynamic_support.dim() == 3 else dynamic_support
            if d.shape != logits.shape or dynamic_support_valid.numel() != logits.shape[0]:
                raise ValueError('dynamic support must match native logits and batch validity')
            frame_valid = dynamic_support_valid.reshape(-1, 1, 1, 1).to(p_raw.dtype)
            torch._assert_async((torch.isfinite(frame_valid) & ((frame_valid == 0) | (frame_valid == 1))).all(),
                                'dynamic frame validity must be finite binary')
            d = torch.where(frame_valid > .5, d.to(p_raw.dtype), torch.zeros_like(p_raw))
            torch._assert_async((torch.isfinite(d) & ((d == 0) | (d == 1))).all(),
                                'dynamic support must be finite binary for valid frames')
            # 不扣除S：S=0,D=1静动态叠加；S=D=1只加动态，GT正格/ignore/invalid豁免。
            mask = gt_valid * (~pos_mask).to(p_raw.dtype) * d * frame_valid
            weighted = self.dynamic_support_weight * (p_raw.square() * mask).mean()
            self.last_dyn = weighted.detach()
            grad = (self.dynamic_support_weight * 2. / p_raw.numel()) * p_raw.detach().square() * (1. - p_raw.detach()) * mask.detach()
            self.last_dyn_grad_rms = grad.square().mean().sqrt()
            self.last_dyn_grad_max = grad.abs().amax()
            loss = loss + weighted
        return loss

    def _loc_loss(self, p, pos_mask, gt_valid):
        """
        soft-argmax 行定位: 逐 GT 中心列的期望行 E_j 与 GT 中心行均值的 L1(米), 帧均值 → 批均值;
        p 传原始 sigmoid(不 clamp), 否则地板概率让完美预测也有 ~0.03 行偏差
        """
        h = pos_mask.shape[2]
        rows = torch.arange(h, device=p.device, dtype=p.dtype).view(1, 1, h, 1)
        center = pos_mask.to(p.dtype)
        p = p * gt_valid                                   # ignore 模式下邻格行 valid=0, 期望行不受邻格概率影响; 非 ignore 时 valid 整列为 1 等价原式
        col_has = (center.sum(dim=2) > 0) & (gt_valid.amax(dim=2) > 0.5)   # (B,1,W) 有 GT 中心且 valid 的列
        n_col = col_has.sum(dim=(1, 2))
        r_gt = (center * rows).sum(dim=2) / center.sum(dim=2).clamp(min=1.0)   # (B,1,W) 中心行均值
        e = (p * rows).sum(dim=2) / (p.sum(dim=2) + 1e-6)                      # (B,1,W) 期望行
        err = (e - r_gt).abs() * self.loc_row_m
        frame = (err * col_has.to(err.dtype)).sum(dim=(1, 2)) / n_col.clamp(min=1).to(err.dtype)
        has = n_col > 0
        return (frame * has.to(frame.dtype)).sum() / has.sum().clamp(min=1).to(frame.dtype)


def _soft_skeleton(x, iters):
    """
    soft skeleton: 可微形态学细化(3×3 stride1 soft-open 差分累加, 形状不变) → 与 x 同形状的骨架概率
    """
    def soft_erode(t):
        return -F.max_pool2d(-t, kernel_size=3, stride=1, padding=1)

    def soft_dilate(t):
        return F.max_pool2d(t, kernel_size=3, stride=1, padding=1)

    def soft_open(t):
        return soft_dilate(soft_erode(t))

    x1 = soft_open(x)
    skel = F.relu(x - x1)
    for _ in range(max(int(iters) - 1, 0)):
        x1 = soft_open(x1)
        skel = skel + F.relu(x1 - soft_open(x1))
    return skel


def endpoint_focal_loss(logits, target, neg_weight=0.05):
    """
    端点热图 focal: logits (B,1,H,W) / target (B,1,H,W) {0,1} → 正样本数归一化的标量
        负格只按 neg_weight(0.05) 计: 端点仅 ~4 个/帧, 全权负样本(16000 格)会淹没主 loss
    """
    p = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)
    pos_mask = target.gt(0.5)
    pos = (1.0 - p).pow(2.0) * torch.log(p)
    neg = p.pow(2.0) * torch.log(1.0 - p)        # (1 - Y)^4, Y∈{0,1} → 负格权重 1
    loss = -(pos * pos_mask.to(p.dtype) + float(neg_weight) * neg * (~pos_mask).to(p.dtype))
    return loss.sum() / pos_mask.sum().clamp(min=1.0)


def build_freespace_loss(head_cfg):
    """
    从 FREESPACE_HEAD cfg 建 loss: 读 NEIGHBOR/DICE/POS/NEG_WEIGHT + HEAD_V2 的 LOC_WEIGHT/LOC_ROW_M/GT_UPSAMPLE
        + try4 的 DT_WEIGHT/DT_SIGMA_M/USE_OBSERVED_MASK/ABL_WEIGHT/ABL_START_ITER/ABL_NORM_M/CLDICE_WEIGHT; 缺省 = 原版(loc 关)
    """
    head_v2 = head_cfg.get('HEAD_V2', None) or {}
    return HeatmapFocalLoss(
        neighbor_weight=float(head_cfg.get('NEIGHBOR_WEIGHT', 0.5)),
        neighbor_ignore=bool(head_cfg.get('NEIGHBOR_IGNORE', False)),
        dice_weight=float(head_cfg.get('DICE_WEIGHT', 0.0)),
        pos_weight=float(head_cfg.get('POS_WEIGHT', 1.0)),
        neg_weight=float(head_cfg.get('NEG_WEIGHT', 1.0)),
        loc_weight=float(head_v2.get('LOC_WEIGHT', 0.0)),
        loc_row_m=float(head_v2.get('LOC_ROW_M', 1.0)),
        # GT_UPSAMPLE 缺省回退 UPSAMPLE(旧 stride1: GT 40×100 → 80×200);
        # ROI 版本 GT 已与头输出同尺寸, 显式 GT_UPSAMPLE: 1
        gt_upsample=int(head_v2.get('GT_UPSAMPLE', head_v2.get('UPSAMPLE', 1))),
        dt_weight=float(head_cfg.get('DT_WEIGHT', 0.0)),
        dt_sigma_m=float(head_cfg.get('DT_SIGMA_M', 1.0)),
        dt_dist_max_m=float(head_cfg.get('DT_DIST_MAX_M', 30.0)),
        use_observed=bool(head_cfg.get('USE_OBSERVED_MASK', False)),
        abl_weight=float(head_cfg.get('ABL_WEIGHT', 0.0)),
        abl_start_iter=int(head_cfg.get('ABL_START_ITER', 0)),
        abl_norm_m=float(head_cfg.get('ABL_NORM_M', 10.0)),
        cldice_weight=float(head_cfg.get('CLDICE_WEIGHT', 0.0)),
        cldice_iters=int(head_cfg.get('CLDICE_ITERS', 10)),
        support_weight=float(head_cfg.get('SUPPORT_WEIGHT', 0.0)),
        support_gamma=float(head_cfg.get('SUPPORT_GAMMA', 2.0)),
        static_support_weight=float(head_cfg.get('STATIC_SUPPORT_WEIGHT', 0.0)),
        dynamic_support_weight=float(head_cfg.get('DYNAMIC_SUPPORT_WEIGHT', 0.0)),
    )
