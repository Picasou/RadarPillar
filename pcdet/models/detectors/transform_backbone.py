"""Three-branch RadarPillar transform-backbone detector."""
from easydict import EasyDict
import numpy as np
import torch
import torch.nn as nn

from .. import backbones_2d, backbones_3d, dense_heads
from ..backbones_2d import map_to_bev
from ..backbones_3d import vfe
from ..model_utils import centernet_utils
from .pointpillar import PointPillar


class TransformBackbone(PointPillar):
    def __init__(self, model_cfg, num_class, dataset):
        nn.Module.__init__(self)
        self.model_cfg, self.num_class, self.dataset = model_cfg, num_class, dataset
        self.class_names = dataset.class_names
        self.register_buffer('global_step', torch.LongTensor(1).zero_())
        self.share_weights = bool(model_cfg.get('SHARE_WEIGHTS', True))
        self.branches = nn.ModuleList()
        for branch_cfg in model_cfg.BRANCHES:
            self.branches.append(self._build_branch(branch_cfg))
        if self.share_weights and len(self.branches) > 1:
            # 三支共用一套权重: 各支保留自己的格距/范围等几何参数, 仅把参数张量绑到第一支
            for other in self.branches[1:]:
                for key in ('vfe', 'attention', 'backbone', 'head'):
                    self._tie_weights(self.branches[0][key], other[key])

    @staticmethod
    def _tie_weights(reference, target):
        """
        绑定两模块参数: target 的同名参数替换为 reference 的同一 Parameter 对象(几何属性各自保留)
        """
        ref_params = dict(reference.named_parameters())
        for name, param in target.named_parameters():
            assert name in ref_params, f'parameter {name} missing on reference module'
            module_name, _, leaf = name.rpartition('.')
            holder = target.get_submodule(module_name) if module_name else target
            setattr(holder, leaf, ref_params[name])

    def _build_branch(self, cfg):
        voxel = tuple(cfg.VOXEL_SIZE)
        pcr = tuple(cfg.POINT_CLOUD_RANGE)
        raw_grid = tuple(int(round((pcr[i + 3] - pcr[i]) / voxel[i])) for i in range(3))
        grid = tuple(((size + 7) // 8) * 8 for size in raw_grid[:2]) + (raw_grid[2],)
        vfe_cfg = self.model_cfg.VFE
        vf = vfe.__all__[vfe_cfg.NAME](vfe_cfg, self.dataset.point_feature_encoder.num_point_features, voxel, pcr)
        attn_cfg = self.model_cfg.BACKBONE_3D
        attn = backbones_3d.__all__[attn_cfg.NAME](attn_cfg, vf.get_output_feature_dim(), voxel_size=voxel, point_cloud_range=pcr)
        scatter = map_to_bev.__all__[self.model_cfg.MAP_TO_BEV.NAME](self.model_cfg.MAP_TO_BEV, grid)
        backbone = backbones_2d.__all__[self.model_cfg.BACKBONE_2D.NAME](self.model_cfg.BACKBONE_2D, scatter.num_bev_features)
        head_cfg = EasyDict(dict(self.model_cfg.DENSE_HEAD))
        head_cfg.POINT_CLOUD_RANGE = list(pcr)
        head_cfg.CORE_RANGE = list(cfg.CORE_RANGE)
        head_cfg.POST_CENTER_LIMIT_RANGE = list(cfg.CORE_RANGE)
        head = dense_heads.__all__[head_cfg.NAME](head_cfg, backbone.num_bev_features, 1, self.class_names, grid, pcr)
        # 基类用 (range / grid) 反推格距, 但 grid 是补零到 8 的倍数后的尺寸, 反推会偏小; 改回真实格距
        head.voxel_size = np.array(voxel, dtype=np.float64)
        return nn.ModuleDict({'vfe': vf, 'attention': attn, 'scatter': scatter, 'backbone': backbone, 'head': head,
                              'name': nn.Identity()})

    def _branch_dict(self, batch_dict, branch_cfg):
        name = branch_cfg.NAME
        return {'batch_size': batch_dict['batch_size'], 'gt_boxes': batch_dict.get('gt_boxes'),
                'voxels': batch_dict[f'{name}_voxels'], 'voxel_coords': batch_dict[f'{name}_voxel_coords'],
                'voxel_num_points': batch_dict[f'{name}_voxel_num_points'], 'use_lead_xyz': batch_dict.get('use_lead_xyz', True)}

    def forward(self, batch_dict):
        predictions = []
        losses = []
        for branch_cfg, branch in zip(self.model_cfg.BRANCHES, self.branches):
            current = self._branch_dict(batch_dict, branch_cfg)
            for key in ('vfe', 'attention', 'scatter', 'backbone'):
                current = branch[key](current)
            current = branch['head'](current)
            if self.training:
                loss, tb = branch['head'].get_loss()
                losses.append((loss, tb, branch_cfg.NAME))
            else:
                predictions.append(current['pred_dicts'])
        if self.training:
            total = sum((entry[0] for entry in losses), batch_dict['gt_boxes'].new_zeros(()))
            tb = {f'{name}_{key}': value for _, values, name in losses for key, value in values.items()}
            return {'loss': total}, tb, {}
        # tools/test.py 的约定是 (pred_dicts, ret_dict); ret_dict 供 statistics_info 读 recall 字段,
        # classless 中心距评测不需要它, 给空 dict (statistics_info 用 .get 取默认 0) 即可
        return self._merge_predictions(predictions), {}

    def _merge_predictions(self, branch_predictions):
        """
        全局 NMS 合并三支预测 → 去重后的最终预测。

        classless 头(pred_xyvxvy/pred_scores): 拼接后一次 velocity_ellipse NMS(原实现)。
        多类别头(pred_boxes 9 维/pred_scores/pred_labels 1-based): 拼接后逐类
        velocity_ellipse NMS, 输出 pred_boxes/pred_scores/pred_labels(保持 1-based labels)。
        """
        nms_cfg = self.model_cfg.GLOBAL_NMS
        multi_class = 'pred_boxes' in branch_predictions[0][0]
        merged = []
        for sample in zip(*branch_predictions):
            if not multi_class:
                boxes = torch.cat([item['pred_xyvxvy'] for item in sample], dim=0)
                scores = torch.cat([item['pred_scores'] for item in sample], dim=0)
                dets = torch.stack(
                    [boxes[:, 0], boxes[:, 1], scores, boxes[:, 2], boxes[:, 3]], dim=1)
                keep = centernet_utils._velocity_ellipse_nms(
                    dets,
                    thresh=float(nms_cfg.get('NMS_ELLIPSE_THRESH', 1.0)),
                    ellipse_length=float(nms_cfg.get('NMS_ELLIPSE_LENGTH', 5.0)),
                    ellipse_width=float(nms_cfg.get('NMS_ELLIPSE_WIDTH', 2.0)),
                    min_speed=float(nms_cfg.get('NMS_ELLIPSE_MIN_SPEED', 0.5)),
                    fallback_radius=float(nms_cfg.get('NMS_ELLIPSE_FALLBACK_RADIUS', 1.0)),
                    post_max_size=int(nms_cfg.POST_MAX_SIZE))
                merged.append({'pred_xyvxvy': boxes[keep], 'pred_scores': scores[keep]})
                continue
            boxes = torch.cat([item['pred_boxes'] for item in sample], dim=0)
            scores = torch.cat([item['pred_scores'] for item in sample], dim=0)
            labels = torch.cat([item['pred_labels'] for item in sample], dim=0)
            out_boxes = boxes.new_zeros((0, boxes.shape[-1] if boxes.numel() else 9))
            out_scores = scores.new_zeros((0,))
            out_labels = labels.new_zeros((0,))
            for class_id in labels.unique():
                class_sel = labels == class_id
                boxes_class, scores_class, labels_class = boxes[class_sel], scores[class_sel], labels[class_sel]
                dets = torch.stack([boxes_class[:, 0], boxes_class[:, 1], scores_class,
                                    boxes_class[:, 7], boxes_class[:, 8]], dim=1)
                keep = centernet_utils._velocity_ellipse_nms(
                    dets,
                    thresh=float(nms_cfg.get('NMS_ELLIPSE_THRESH', 1.5)),
                    ellipse_length=float(nms_cfg.get('NMS_ELLIPSE_LENGTH', 5.0)),
                    ellipse_width=float(nms_cfg.get('NMS_ELLIPSE_WIDTH', 2.0)),
                    min_speed=float(nms_cfg.get('NMS_ELLIPSE_MIN_SPEED', 0.5)),
                    fallback_radius=float(nms_cfg.get('NMS_ELLIPSE_FALLBACK_RADIUS', 1.0)),
                    post_max_size=int(nms_cfg.POST_MAX_SIZE))
                out_boxes = torch.cat((out_boxes, boxes_class[keep]), dim=0)
                out_scores = torch.cat((out_scores, scores_class[keep]), dim=0)
                out_labels = torch.cat((out_labels, labels_class[keep]), dim=0)
            merged.append({'pred_boxes': out_boxes, 'pred_scores': out_scores,
                           'pred_labels': out_labels})
        return merged
