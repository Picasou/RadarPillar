"""RadarNeXt trunk classless head: objectness + XYVXVY only.

The single heatmap channel is objectness; it is not a semantic class score.
The regression target is [offset_x, offset_y, vx, vy]. Prediction output is
[ x, y, vx, vy ] plus score, and evaluation uses center distance rather than
box IoU.
"""
import warnings

import numpy as np
import torch

from .radarnext_center_head import draw_heatmap_gaussian_np, gaussian_radius_np
from .radarnext_center_head_2d_trunk import RadarNeXtCenterHead2DTrunk
from .radarnext_losses import SpeedWeightedFocalLoss, SpeedWeightedRegLoss


class RadarNeXtCenterHead2DVelTrunk(RadarNeXtCenterHead2DTrunk):
    """Classless trunk head: one objectness heatmap and XYVXVY regression."""

    def __init__(self, model_cfg, input_channels, num_class, class_names, grid_size,
                 point_cloud_range, predict_boxes_when_training=True):
        from easydict import EasyDict

        cfg = EasyDict(dict(model_cfg))
        common = dict(cfg.get('COMMON_HEADS', {}))
        for key in ('height', 'dim', 'rot', 'iou'):
            common.pop(key, None)
        cfg.COMMON_HEADS = common
        cfg.CODE_WEIGHTS = [1.0] * 4
        cfg.BBOX_CODE_SIZE = 4
        cfg.WITH_CORNER = False
        cfg.WITH_REG_IOU = False
        # The caller's task is a one-channel objectness task. Raw MSR labels
        # are kept by the dataset but never consumed here.
        cfg.TASKS = [{'num_class': 1, 'class_names': ['Object']}]

        super().__init__(cfg, input_channels, num_class, class_names,
                         grid_size, point_cloud_range, predict_boxes_when_training)
        self.code_weights = [1.0] * 4
        self.class_names = [['Object']]
        self.num_classes = [1]
        self._warned_no_vel = False

        reg_w = model_cfg.get('SPEED_REG_WEIGHT', None)
        if reg_w is not None:
            self.crit_reg = SpeedWeightedRegLoss(
                w_min=reg_w.get('W_MIN', 0.5), w_max=reg_w.get('W_MAX', 1.5),
                v_cap=reg_w.get('V_CAP', 5.0), gamma=reg_w.get('GAMMA', 0.7))
        hm_w = model_cfg.get('SPEED_HM_WEIGHT', None)
        self.speed_hm = hm_w is not None
        if hm_w is not None:
            self.crit = SpeedWeightedFocalLoss(
                w_min=hm_w.get('W_MIN', 0.5), w_max=hm_w.get('W_MAX', 1.5),
                v_cap=hm_w.get('V_CAP', 5.0), gamma=hm_w.get('GAMMA', 0.7))

    def get_targets(self, gt_boxes_full):
        """
        classless target batching: all raw labels → one objectness task → 4-cat target
        """
        last = gt_boxes_full.shape[-1]
        if last == 10:
            gt_bboxes = gt_boxes_full[..., :9]
        elif last == 8:
            gt_bboxes = gt_boxes_full[..., :7]
        else:
            raise ValueError(
                f'classless vel head gt_boxes columns invalid: {last} '
                '(expected 8 or 10)')

        results = [self.get_targets_single(None, gt_bboxes[b])
                   for b in range(gt_bboxes.shape[0])]
        keys_count = 7
        transposed = [[[] for _ in range(len(self.tasks))] for _ in range(keys_count)]
        for result in results:
            for key_index, per_task in enumerate(result):
                for task_index, tensor in enumerate(per_task):
                    transposed[key_index][task_index].append(tensor)
        stacked = [[torch.stack(transposed[key_index][task_index])
                    for task_index in range(len(self.tasks))]
                   for key_index in range(keys_count)]
        return tuple(stacked)

    def get_targets_single(self, _gt_labels_unused, gt_bboxes_3d):
        """
        classless target rasterization: every GT writes channel 0 and cat 0
        """
        device = gt_bboxes_3d.device
        max_objs = int(self.model_cfg.get('MAX_OBJS', 500)) * int(
            self.model_cfg.get('DENSE_REG', 1))
        gt_annotation_num = 4
        boxes_np = gt_bboxes_3d.detach().cpu().numpy()
        has_vel = boxes_np.shape[1] >= 9
        if not has_vel:
            raise ValueError(
                'classless vel head requires USE_GT_VELOCITY=true and 9-column GT boxes')

        pcr = np.asarray(self.point_cloud_range, dtype=np.float32)
        vs = np.asarray(self.voxel_size, dtype=np.float32)
        osf = np.float32(self.out_size_factor)
        fm_w = int(self.grid_size[0]) // self.out_size_factor
        fm_h = int(self.grid_size[1]) // self.out_size_factor
        min_overlap = float(self.model_cfg.get('GAUSSIAN_OVERLAP', 0.1))
        min_radius = int(self.model_cfg.get('MIN_RADIUS', 2))

        heatmaps, anno_boxes, inds, masks, corner_heatmaps, cat_labels, gt_boxes =             [], [], [], [], [], [], []
        heatmap = np.zeros((1, fm_h, fm_w), dtype=np.float32)
        corner_heatmap = np.zeros((1, fm_h, fm_w), dtype=np.float32)
        anno_box = np.zeros((max_objs, gt_annotation_num), dtype=np.float32)
        gt_box = np.zeros((max_objs, 7), dtype=np.float32)
        ind = np.zeros(max_objs, dtype=np.int64)
        mask = np.zeros(max_objs, dtype=np.uint8)
        cat_label = np.zeros(max_objs, dtype=np.int64)

        num_objs = min(boxes_np.shape[0], max_objs)
        for k in range(num_objs):
            length = boxes_np[k, 3] / vs[0] / osf
            width = boxes_np[k, 4] / vs[1] / osf
            if length <= 0 or width <= 0:
                continue
            radius = max(min_radius, int(gaussian_radius_np(
                (float(width), float(length)), min_overlap)))
            coor_x = (boxes_np[k, 0] - pcr[0]) / vs[0] / osf
            coor_y = (boxes_np[k, 1] - pcr[1]) / vs[1] / osf
            cx, cy = int(coor_x), int(coor_y)
            if not (0 <= cx < fm_w and 0 <= cy < fm_h):
                continue

            draw_heatmap_gaussian_np(heatmap[0], cx, cy, radius)
            ind[k] = cy * fm_w + cx
            mask[k] = 1
            # The only heatmap channel is objectness, so cat is always 0.
            cat_label[k] = 0
            anno_box[k] = np.concatenate([
                np.asarray([coor_x - cx, coor_y - cy], dtype=np.float32),
                np.asarray(boxes_np[k, 7:9], dtype=np.float32),
            ])
            gt_box[k] = boxes_np[k, 0:7]

        for target_list, array in (
            (heatmaps, heatmap), (corner_heatmaps, corner_heatmap),
            (anno_boxes, anno_box), (gt_boxes, gt_box),
            (masks, mask), (inds, ind), (cat_labels, cat_label)):
            target_list.append(torch.from_numpy(array).to(device))
        return heatmaps, anno_boxes, inds, masks, corner_heatmaps, cat_labels, gt_boxes

    def loss_by_feat(self, preds_dicts, gt_boxes_full):
        """classless heatmap loss + XYVXVY regression loss"""
        heatmaps, anno_boxes, gt_inds, gt_masks, corner_heatmaps, cat_labels, gt_boxes =             self.get_targets(gt_boxes_full)
        losses = {}
        for task_id, preds_dict in enumerate(preds_dicts):
            preds_dict['hm'] = self._sigmoid(preds_dict['hm'])
            if self.speed_hm:
                hm_loss = self.crit(
                    preds_dict['hm'], heatmaps[task_id], gt_inds[task_id],
                    gt_masks[task_id], cat_labels[task_id],
                    vel=anno_boxes[task_id][..., 2:4],
                    spatial_mask=preds_dict.get('spatial_mask'))
            else:
                hm_loss = self.crit(
                    preds_dict['hm'], heatmaps[task_id], gt_inds[task_id],
                    gt_masks[task_id], cat_labels[task_id],
                    spatial_mask=preds_dict.get('spatial_mask'))
            losses[f'{task_id}_hm_loss'] = hm_loss

            preds_dict['anno_box'] = torch.cat(
                (preds_dict['reg'], preds_dict['vel']), dim=1)
            box_loss = self.crit_reg(
                preds_dict['anno_box'], gt_masks[task_id], gt_inds[task_id],
                anno_boxes[task_id])
            box_loss = box_loss * box_loss.new_tensor(self.code_weights)
            losses[f'{task_id}_loc_loss'] = box_loss[0:2].sum() * self.weight
            losses[f'{task_id}_vel_loss'] = box_loss[2:4].sum() * self.weight
        return losses

    @torch.no_grad()
    def predict(self, preds_dicts, data_dict):
        """Decode one objectness heatmap into [x, y, vx, vy] predictions."""
        rets = []
        post_center_range = torch.as_tensor(
            list(self.model_cfg.get('POST_CENTER_LIMIT_RANGE', self.point_cloud_range)),
            dtype=preds_dicts[0]['hm'].dtype, device=preds_dicts[0]['hm'].device)
        for preds_dict in preds_dicts:
            for key, val in preds_dict.items():
                preds_dict[key] = val.permute(0, 2, 3, 1).contiguous()
            batch_hm = torch.sigmoid(preds_dict['hm'])
            batch_reg = preds_dict['reg']
            batch_vel = preds_dict['vel']
            batch, height, width, _ = batch_hm.shape
            n_cells = height * width
            batch_reg = batch_reg.reshape(batch, n_cells, 2)
            batch_vel = batch_vel.reshape(batch, n_cells, 2)
            batch_hm = batch_hm.reshape(batch, n_cells, 1)
            ys, xs = torch.meshgrid(
                torch.arange(height, device=batch_hm.device),
                torch.arange(width, device=batch_hm.device), indexing='ij')
            xs = xs.reshape(1, n_cells, 1).expand(batch, -1, -1).float()
            ys = ys.reshape(1, n_cells, 1).expand(batch, -1, -1).float()
            xs = xs + batch_reg[..., 0:1]
            ys = ys + batch_reg[..., 1:2]
            xs = xs * self.out_size_factor * self.voxel_size[0] + self.point_cloud_range[0]
            ys = ys * self.out_size_factor * self.voxel_size[1] + self.point_cloud_range[1]
            point_preds = torch.cat([xs, ys, batch_vel], dim=2)
            rets.append(self.post_processing(point_preds, batch_hm, post_center_range))

        pred_dicts = []
        for sample_index in range(len(rets[0])):
            pred_xyvxvy = torch.cat(
                [ret[sample_index]['pred_xyvxvy'] for ret in rets], dim=0)
            pred_scores = torch.cat(
                [ret[sample_index]['scores'] for ret in rets], dim=0)
            pred_dicts.append({
                'pred_xyvxvy': pred_xyvxvy,
                'pred_scores': pred_scores,
            })
        return pred_dicts

    def post_processing(self, batch_point_preds, batch_hm, post_center_range):
        """Global classless NMS: circle(默认)或 velocity_ellipse(NMS_TYPE 分派)。"""
        from ..model_utils import centernet_utils

        nms_cfg = self.model_cfg.NMS_CONFIG
        score_threshold = float(self.model_cfg.get('SCORE_THRESHOLD', 0.1))
        prediction_dicts = []
        for point_preds, hm_preds in zip(batch_point_preds, batch_hm):
            scores = hm_preds[:, 0]
            score_mask = scores > score_threshold
            xy = point_preds[:, :2]
            range_mask = (
                (xy[:, 0] >= post_center_range[0]) &
                (xy[:, 0] <= post_center_range[3]) &
                (xy[:, 1] >= post_center_range[1]) &
                (xy[:, 1] <= post_center_range[4])
            )
            keep_mask = score_mask & range_mask
            candidates = point_preds[keep_mask]
            scores = scores[keep_mask]
            if candidates.shape[0] == 0:
                selected = candidates
                selected_scores = scores
            else:
                if str(nms_cfg.get('NMS_TYPE', 'circle')) == 'velocity_ellipse':
                    dets = torch.stack(
                        [candidates[:, 0], candidates[:, 1], scores,
                         candidates[:, 2], candidates[:, 3]], dim=1)
                    keep = centernet_utils._velocity_ellipse_nms(
                        dets,
                        thresh=float(nms_cfg.get('NMS_ELLIPSE_THRESH', 1.0)),
                        ellipse_length=float(nms_cfg.get('NMS_ELLIPSE_LENGTH', 5.0)),
                        ellipse_width=float(nms_cfg.get('NMS_ELLIPSE_WIDTH', 2.0)),
                        min_speed=float(nms_cfg.get('NMS_ELLIPSE_MIN_SPEED', 0.5)),
                        fallback_radius=float(nms_cfg.get('NMS_ELLIPSE_FALLBACK_RADIUS', 1.0)),
                        post_max_size=int(nms_cfg.NMS_POST_MAXSIZE))
                else:
                    dets = torch.stack([candidates[:, 0], candidates[:, 1], scores], dim=1)
                    keep = centernet_utils._circle_nms(
                        dets, min_radius=float(nms_cfg.NMS_THRESH),
                        post_max_size=int(nms_cfg.NMS_POST_MAXSIZE),
                        wx=float(nms_cfg.get('NMS_WEIGHT_X', 1.0)),
                        wy=float(nms_cfg.get('NMS_WEIGHT_Y', 1.0)))
                selected = candidates[keep]
                selected_scores = scores[keep]
            prediction_dicts.append({
                'pred_xyvxvy': selected,
                'scores': selected_scores,
            })
        return prediction_dicts
