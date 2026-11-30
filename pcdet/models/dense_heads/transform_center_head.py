"""Classless branch head with core-range ownership and optional heatmap masking."""
import torch

from .radarnext_center_head_2d_vel_trunk import RadarNeXtCenterHead2DVelTrunk


class TransformCenterHead(RadarNeXtCenterHead2DVelTrunk):
    def __init__(self, model_cfg, *args, **kwargs):
        super().__init__(model_cfg, *args, **kwargs)
        self.core_range = tuple(float(value) for value in model_cfg.CORE_RANGE)

    def get_targets(self, gt_boxes_full):
        """
        GT 归属: 中心 (x,y) 落在本支核心区(左闭右开)内的目标才作正样本, 其余置零。
        """
        centers = gt_boxes_full[..., :2]
        owned = ((centers[..., 0] >= self.core_range[0]) & (centers[..., 0] < self.core_range[3]) &
                 (centers[..., 1] >= self.core_range[1]) & (centers[..., 1] < self.core_range[4]))
        filtered = torch.where(owned.unsqueeze(-1), gt_boxes_full, torch.zeros_like(gt_boxes_full))
        return super().get_targets(filtered)

    def loss_by_feat(self, preds_dicts, gt_boxes_full):
        """
        Masked branch loss: overlap and padded feature cells contribute no heatmap focal loss.
        """
        for prediction in preds_dicts:
            _, _, height, width = prediction['hm'].shape
            ys = torch.arange(height, device=prediction['hm'].device, dtype=prediction['hm'].dtype)
            xs = torch.arange(width, device=prediction['hm'].device, dtype=prediction['hm'].dtype)
            x = self.point_cloud_range[0] + xs * self.out_size_factor * self.voxel_size[0]
            y = self.point_cloud_range[1] + ys * self.out_size_factor * self.voxel_size[1]
            mask = ((x[None, :] >= self.core_range[0]) & (x[None, :] < self.core_range[3]) &
                    (y[:, None] >= self.core_range[1]) & (y[:, None] < self.core_range[4]))
            prediction['spatial_mask'] = mask
        return super().loss_by_feat(preds_dicts, gt_boxes_full)
