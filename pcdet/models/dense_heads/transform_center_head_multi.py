"""三支分段多类别 CenterHead(item71 阶段 0): TrunkVel + 分支核心区归属 + 椭圆 NMS。

RadarNeXtCenterHead2DTrunkVel(8-cat: offset_xy + log_lw + sin_cos_h + vx_vy,
TrunkSepHead 共享 trunk, numpy 向量化 targets)之上加:
  - TransformCenterHead 同款分支核心区归属(overlap 带与补零格不计 heatmap loss,
    GT 按中心 (x,y) 归一支核心区)
  - velocity_ellipse NMS 覆写: 逐类椭圆去重(与 classless 基线同口径), 替换父类
    rotated IoU NMS —— 本头预测对象以中心点+速度为主, 旋转框 IoU 对远距小目标
    与 classless 基线不可比; NMS_CONFIG.NMS_TYPE=velocity_ellipse 时启用,
    否则回落父类 nms_gpu(rotated IoU)。

输出契约(与 detector 多类别合并对齐): pred_dicts[i] =
  {'pred_boxes': (N,9) [x,y,z,l,w,h,rot,vx,vy], 'pred_scores': (N,), 'pred_labels': (N,) 1-based}
"""
import torch

from ..model_utils import centernet_utils
from .radarnext_center_head_2d_trunk_vel import RadarNeXtCenterHead2DTrunkVel


class TransformCenterHeadMulti(RadarNeXtCenterHead2DTrunkVel):
    """多类别分支 head: 核心区归属 + 8-cat 监督 + per-class 椭圆 NMS。"""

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
        Masked branch loss: overlap 和补零格不计 heatmap focal loss(与 TransformCenterHead 同实现)。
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

    def post_processing(self, task_id, batch_box_preds, batch_hm, post_center_range, batch_iou):
        """Per-sample NMS 分派: NMS_TYPE=velocity_ellipse 时逐类椭圆去重, 否则父类 rotated IoU。

        椭圆口径输入 dets=[x, y, score, vx, vy](box 9 维的 [0,1,7,8,9] 列), 与
        classless 基线 RadarNeXtCenterHead2DVelTrunk.post_processing 同参数表。
        """
        nms_cfg = self.model_cfg.NMS_CONFIG
        if str(nms_cfg.get('NMS_TYPE', 'nms_gpu')) != 'velocity_ellipse':
            return super().post_processing(task_id, batch_box_preds, batch_hm,
                                           post_center_range, batch_iou)

        score_threshold = float(self.model_cfg.get('SCORE_THRESHOLD', 0.1))
        prediction_dicts = []
        for i in range(len(batch_hm)):
            box_preds = batch_box_preds[i]          # (K,9)
            hm_preds = batch_hm[i]                  # (K,num_cls) sigmoid 后
            scores, labels = torch.max(hm_preds, dim=-1)
            score_mask = scores > score_threshold
            distance_mask = (box_preds[..., :3] >= post_center_range[:3]).all(1) \
                & (box_preds[..., :3] <= post_center_range[3:]).all(1)
            keep_mask = score_mask & distance_mask
            box_preds = box_preds[keep_mask]
            scores = scores[keep_mask]
            labels = labels[keep_mask]
            selected_boxes = torch.zeros((0, box_preds.shape[-1] if box_preds.numel() else 9),
                                         device=box_preds.device, dtype=box_preds.dtype)
            selected_labels = torch.zeros((0,), dtype=torch.int64, device=labels.device)
            selected_scores = torch.zeros((0,), dtype=scores.dtype, device=scores.device)
            for class_id in range(hm_preds.shape[-1]):
                class_sel = (labels == class_id)
                if not class_sel.any():
                    continue
                boxes_class = box_preds[class_sel]
                scores_class = scores[class_sel]
                labels_class = labels[class_sel]
                dets = torch.stack([boxes_class[:, 0], boxes_class[:, 1], scores_class,
                                    boxes_class[:, 7], boxes_class[:, 8]], dim=1)
                keep = centernet_utils._velocity_ellipse_nms(
                    dets,
                    thresh=float(nms_cfg.get('NMS_ELLIPSE_THRESH', 1.5)),
                    ellipse_length=float(nms_cfg.get('NMS_ELLIPSE_LENGTH', 5.0)),
                    ellipse_width=float(nms_cfg.get('NMS_ELLIPSE_WIDTH', 2.0)),
                    min_speed=float(nms_cfg.get('NMS_ELLIPSE_MIN_SPEED', 0.5)),
                    fallback_radius=float(nms_cfg.get('NMS_ELLIPSE_FALLBACK_RADIUS', 1.0)),
                    post_max_size=int(nms_cfg.NMS_POST_MAXSIZE))
                selected_boxes = torch.cat((selected_boxes, boxes_class[keep]), dim=0)
                selected_scores = torch.cat((selected_scores, scores_class[keep]), dim=0)
                selected_labels = torch.cat((selected_labels, labels_class[keep]), dim=0)
            prediction_dicts.append({
                'bboxes': selected_boxes,
                'scores': selected_scores,
                'labels': selected_labels,
            })
        return prediction_dicts
