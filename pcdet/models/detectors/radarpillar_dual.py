"""TransformBackbone 双头扩展: 检测 + freespace 热图(item71 阶段 0)。

在 TransformBackboneSparse(三支分段共享权重)基础上挂 FreespaceHeatmapHead:

fs 特征支(第 4 路, 只出特征不出检测框):
  - 分桶 x[0,200] y±20 voxel(1.0, 0.5) → BEV (80,200)(已 8 倍数不补零)
  - vfe/attention/scatter/backbone 与检测三支共享权重(_tie_weights 绑到 0 号支);
    backbone 稀疏段/upsample 后输出 (40,100) = x 2 m × y 1 m 格, 与 fs GT 栅格完全一致
  - freespace 头吃该支 trunk(shared_conv 后 trunk)特征, 输出 (40,100) logits 直接对齐 GT,
    无需上采样/maxpool(fs548 N4 的 HR_BRANCH+UPSAMPLE 链路由此支几何等价替代)

训练: loss = det_loss + FS_WEIGHT × fs_loss(联合); FREEZE_BACKBONE=true 时冻结基座
  (检测全部参数 + fs 支的 vfe/backbone requires_grad=False + BN eval, 只训 fs 头, 实验 A 阶段 2)。
推理: pred 走基类合并; 附加 batch_dict['freespace_map'] = sigmoid 概率 (B,1,40,100)。
"""
import torch
import torch.nn as nn

from .. import backbones_2d, backbones_3d
from ..backbones_3d import vfe
from ..backbones_2d import map_to_bev
from ..dense_heads.freespace_heatmap_head import FreespaceHeatmapHead
from ..dense_heads.freespace_losses import build_freespace_loss
from .transform_backbone_sparse import TransformBackboneSparse


class RadarPillarDual(TransformBackboneSparse):
    """检测 + freespace 双头: 三支分段基座 + fs 专用特征支(共享权重)。"""

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg, num_class, dataset)
        head_cfg = model_cfg.get('FREESPACE_HEAD', None)
        if head_cfg is None:
            raise ValueError('RadarPillarDual 需要 MODEL.FREESPACE_HEAD 配置')
        fs_branch_cfg = model_cfg.FS_BRANCH
        self.fs_branch_cfg = fs_branch_cfg
        # fs 特征支: 与检测支同构(vfe→attention→scatter→backbone), 无 head
        self.fs_branch = self._build_fs_branch(fs_branch_cfg)
        # 共享权重: fs 支参数张量绑到 0 号检测支(几何属性各自保留)
        if self.share_weights:
            for key in ('vfe', 'attention', 'scatter', 'backbone'):
                self._tie_weights(self.branches[0][key], self.fs_branch[key])
        self.freespace_head = FreespaceHeatmapHead(head_cfg)
        self.fs_crit = build_freespace_loss(head_cfg)
        self.fs_loss_weight = float(head_cfg.get('LOSS_WEIGHT', 1.0))
        self._freeze_backbone = bool(model_cfg.get('FREEZE_BACKBONE', False))
        if self._freeze_backbone:
            n_frozen = 0
            for name, p in self.named_parameters():
                if not name.startswith('freespace_head'):
                    p.requires_grad_(False)
                    n_frozen += p.numel()
            assert n_frozen > 0, 'FREEZE_BACKBONE=true 但无基座参数可冻'
            self.n_frozen_params = n_frozen

    def _build_fs_branch(self, cfg):
        """fs 特征支构建: 复用检测支的模块配置, 几何用 FS_BRANCH 的范围/格距。"""
        voxel = tuple(cfg.VOXEL_SIZE)
        pcr = tuple(cfg.POINT_CLOUD_RANGE)
        raw_grid = tuple(int(round((pcr[i + 3] - pcr[i]) / voxel[i])) for i in range(3))
        grid = tuple(((size + 7) // 8) * 8 for size in raw_grid[:2]) + (raw_grid[2],)
        vfe_cfg = self.model_cfg.VFE
        vf = vfe.__all__[vfe_cfg.NAME](
            vfe_cfg, self.dataset.point_feature_encoder.num_point_features, voxel, pcr)
        attn_cfg = self.model_cfg.BACKBONE_3D
        attn = backbones_3d.__all__[attn_cfg.NAME](
            attn_cfg, vf.get_output_feature_dim(), voxel_size=voxel, point_cloud_range=pcr)
        scatter = map_to_bev.__all__[self.model_cfg.MAP_TO_BEV.NAME](self.model_cfg.MAP_TO_BEV, grid)
        backbone = backbones_2d.__all__[self.model_cfg.BACKBONE_2D.NAME](
            self.model_cfg.BACKBONE_2D, scatter.num_bev_features, grid_size=grid)
        return nn.ModuleDict({'vfe': vf, 'attention': attn, 'scatter': scatter,
                              'backbone': backbone})

    def train(self, mode=True):
        """覆写 train: 冻结时基座 BN 固定 eval(fs548 同口径), freespace_head 的 BN 跟随 mode。"""
        super().train(mode)
        if getattr(self, '_freeze_backbone', False):
            for name, m in self.named_modules():
                if not name.startswith('freespace_head') and isinstance(
                        m, torch.nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def _fs_forward(self, batch_dict):
        """fs 特征支前向: (B,1,40,100) logits。"""
        current = {'batch_size': batch_dict['batch_size'],
                   'voxels': batch_dict['fs_voxels'],
                   'voxel_coords': batch_dict['fs_voxel_coords'],
                   'voxel_num_points': batch_dict['fs_voxel_num_points'],
                   'use_lead_xyz': batch_dict.get('use_lead_xyz', True)}
        for key in ('vfe', 'attention', 'scatter', 'backbone'):
            current = self.fs_branch[key](current)
        feat = current['spatial_features_2d']
        return self.freespace_head(feat)

    def forward(self, batch_dict):
        if not self.training:
            pred_dicts, ret = super().forward(batch_dict)
            logits = self._fs_forward(batch_dict)
            batch_dict['freespace_map'] = torch.sigmoid(logits)
            return pred_dicts, ret
        # 训练: 基类前向产出三支检测 loss
        ret_dict, tb_dict, _ = super().forward(batch_dict)
        det_loss = ret_dict['loss']
        logits = self._fs_forward(batch_dict)
        fs_loss = self.fs_crit(logits, batch_dict['gt_boundary_map'],
                               batch_dict['gt_boundary_valid'])
        total = det_loss + self.fs_loss_weight * fs_loss
        tb_dict = dict(tb_dict)
        tb_dict['fs_loss'] = fs_loss.detach()
        return {'loss': total}, tb_dict, {}
