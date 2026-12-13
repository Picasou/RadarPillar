"""Three-branch transform backbone with sparse block0/1 BEV backbone."""
from easydict import EasyDict
import numpy as np
import torch
import torch.nn as nn

from .. import backbones_2d, backbones_3d, dense_heads
from ..backbones_2d import map_to_bev
from ..backbones_3d import vfe
from .transform_backbone import TransformBackbone


class TransformBackboneSparse(TransformBackbone):
    """
    三支 TransformBackbone + 稀疏 block0/1: 不做 scatter, backbone 直接吃 pillar 稀疏特征

    MERGE_FORWARD: True 时三支稀疏段合并为一个 batch 一次前向(默认), False 时退回逐支串行。
    """

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg, num_class, dataset)
        self.merge_forward = bool(model_cfg.get('MERGE_FORWARD', True))
        # 合并前向只用 0 号支的 conv 权重, 仅在各支共用权重时成立; 独立权重必须退回串行
        assert not self.merge_forward or self.share_weights, \
            'MERGE_FORWARD=true requires SHARE_WEIGHTS=true (merged kernel reuses branch-0 conv weights)'

    def _build_branch(self, cfg):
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
        head_cfg = EasyDict(dict(self.model_cfg.DENSE_HEAD))
        head_cfg.POINT_CLOUD_RANGE = list(pcr)
        head_cfg.CORE_RANGE = list(cfg.CORE_RANGE)
        head_cfg.POST_CENTER_LIMIT_RANGE = list(cfg.CORE_RANGE)
        head = dense_heads.__all__[head_cfg.NAME](
            head_cfg, backbone.num_bev_features, 1, self.class_names, grid, pcr)
        # 基类用 (range / grid) 反推格距会受补零影响, 改回真实格距
        head.voxel_size = np.array(voxel, dtype=np.float64)
        return nn.ModuleDict({'vfe': vf, 'attention': attn, 'scatter': scatter, 'backbone': backbone,
                              'head': head, 'name': nn.Identity()})

    @staticmethod
    def _preds_to_fp32(head):
        """
        autocast loss 降级: head 缓存预测若不是 fp32 则提升后再算 loss

        focal/reg 的 `target[isnan] = pred[...]` 原地写要求 source/dest dtype 一致,
        GT 目标恒为 fp32; 前向可跑 fp16, loss 统一在 fp32 计算。
        """
        ret = getattr(head, 'forward_ret_dict', None)
        if ret is None:
            return
        ret['preds_dicts'] = [
            {key: (value.float() if torch.is_tensor(value) else value) for key, value in preds.items()}
            for preds in ret['preds_dicts']]

    def _branch_forward(self, batch_dict):
        """
        逐支 vfe/attention → 稀疏 backbone(合并或串行) → head, 返回各支 head 输出
        """
        branch_dicts = []
        branch_infos = []
        for idx, (branch_cfg, branch) in enumerate(zip(self.model_cfg.BRANCHES, self.branches)):
            current = self._branch_dict(batch_dict, branch_cfg)
            for key in ('vfe', 'attention'):
                current = branch[key](current)
            branch_dicts.append(current)
            if self.merge_forward:
                coords = current['voxel_coords']
                branch_infos.append({
                    'features': current['pillar_features'],
                    'indices': torch.cat([coords[:, 0:1], coords[:, 2:4]], dim=1).int(),
                    'spatial_shape': branch['backbone'].spatial_shape,
                })
            else:
                branch_dicts[idx] = branch['backbone'](current)
        if self.merge_forward:
            backbones = [branch['backbone'] for branch in self.branches]
            merged = backbones[0].forward_merged(batch_dict, branch_infos, backbones)
            for current, features_2d in zip(branch_dicts, merged):
                current['spatial_features_2d'] = features_2d
        return [branch['head'](current)
                for branch, current in zip(self.branches, branch_dicts)]

    def forward(self, batch_dict):
        predictions = []
        losses = []
        branch_out = self._branch_forward(batch_dict)
        for (branch_cfg, branch), current in zip(zip(self.model_cfg.BRANCHES, self.branches), branch_out):
            if self.training:
                self._preds_to_fp32(branch['head'])
                loss, tb = branch['head'].get_loss()
                losses.append((loss, tb, branch_cfg.NAME))
            else:
                predictions.append(current['pred_dicts'])
        if self.training:
            total = sum((entry[0] for entry in losses), batch_dict['gt_boxes'].new_zeros(()))
            tb = {f'{name}_{key}': value for _, values, name in losses for key, value in values.items()}
            return {'loss': total}, tb, {}
        return self._merge_predictions(predictions), {}
