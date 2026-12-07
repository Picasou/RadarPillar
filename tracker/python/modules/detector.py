from __future__ import annotations
from dataclasses import fields
from typing import List
from pathlib import Path

import numpy as np
import torch

from pcdet.config import cfg as pcdet_global_cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.datasets.msr.msr_utils import build_msr_features
from pcdet.models import build_network, load_data_to_gpu
from pcdet.models.detectors.detector3d_template import Detector3DTemplate
from pcdet.utils import common_utils

from tracker.python.utils import cpu_patch
from tracker.python.schemas import Cfg, FRAME, Obj, PT, PTs


class _PcdetDataset(DatasetTemplate):
    """DatasetTemplate 子类: 点云来自内存, 复用 prepare_data 跑完整预处理管线 (training=False)."""

    def __init__(self, model_cfg, class_names, logger=None):
        super().__init__(
            dataset_cfg=model_cfg.DATA_CONFIG, class_names=class_names,
            training=False, root_path=Path('.'), logger=logger,
        )


def _pts_to_raw(pts: PTs) -> np.ndarray:
    """
    PT 列表转原始字段数组: dataclass 全字段直填, 供 build_msr_features 消费
    """
    assert pts.num == len(pts.Lst), f"pts.num({pts.num}) != len(Lst)({len(pts.Lst)})"
    names = [f.name for f in fields(PT)]
    raw = np.zeros(pts.num, dtype=[(n, '<f8') for n in names])
    for n in names:
        raw[n] = [getattr(p, n) for p in pts.Lst]
    return raw


class Detector:
    """
    in: frame.pts (PTs 原始字段, 经 build_msr_features 转训练口径);
    out: list[Obj] (vx/vy=0).
    """

    def __init__(self, cfg: Cfg) -> None:
        self.score_thresh = cfg.MODEL.score_thresh
        self.device = cfg.MODEL.device
        if self.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cpu':
            cpu_patch.apply_cpu_patch()
        self.logger = common_utils.create_logger()

        pcdet_cfg = cfg_from_yaml_file(cfg.MODEL.cfg, pcdet_global_cfg)
        self.class_names = pcdet_cfg.CLASS_NAMES  # type: ignore[attr-defined]
        self.point_cloud_range = pcdet_cfg.DATA_CONFIG.POINT_CLOUD_RANGE  # type: ignore[index]

        self.dataset = _PcdetDataset(pcdet_cfg, self.class_names, self.logger)
        self.model: Detector3DTemplate = build_network(model_cfg=pcdet_cfg.MODEL, num_class=len(self.class_names), dataset=self.dataset)  # type: ignore[attr-defined]
        self.model.load_params_from_file(filename=cfg.MODEL.ckpt, logger=self.logger, to_cpu=(self.device == 'cpu'))
        if self.device == 'cuda':
            self.model.cuda()
        self.model.eval()

    def run(self, frame: FRAME, pts: PTs) -> List[Obj]:
        """
        单帧检测: 叠加 PTs 原始字段 → build_msr_features 特征编码 → dataset 管线前处理 → 前向
        """
        if pts.num == 0 or not pts.Lst:
            return []
        raw = _pts_to_raw(pts)
        ego = frame.vdd.speed_ms if frame.vdd is not None else 0.0
        yr = frame.vdd.yaw_rate if frame.vdd is not None else 0.0
        yr = yr if ego > 0.5 else 0.0
    
        feats = build_msr_features(raw, list(raw.dtype.names), ego_speed=ego, yaw_rate=yr)
        
        pcr = self.point_cloud_range
        in_roi = ((feats[:, 0] >= pcr[0]) & (feats[:, 0] <= pcr[3]) &
                  (feats[:, 1] >= pcr[1]) & (feats[:, 1] <= pcr[4]) &
                  (feats[:, 2] >= pcr[2]) & (feats[:, 2] <= pcr[5]))
        if not in_roi.any():
            return []
        data_dict = self._prepare(feats)
        pred_dicts = self._infer(data_dict)
        return self._to_objs(pred_dicts[0])

    def _prepare(self, points: np.ndarray) -> dict:
        # prepare_data 跑完整 DATA_PROCESSOR 管线 (mask/shuffle/feature_encoding/voxelize),
        # collate_batch 再做 batch collate
        data_dict = self.dataset.prepare_data({'points': points, 'frame_id': 0})
        return self.dataset.collate_batch([data_dict])

    def _infer(self, data_dict: dict) -> list:
        if self.device == 'cuda':
            load_data_to_gpu(data_dict)
        else:
            cpu_patch.load_data_to_cpu(data_dict)
        with torch.no_grad():
            pred_dicts, _ = self.model.forward(data_dict)  # type: ignore[call-arg]
        return pred_dicts

    def _to_objs(self, pred: dict) -> List[Obj]:
        """
        检测输出转换: veltrunk 的 classless 输出 → Python tracker Obj
        """
        scores = pred['pred_scores'].detach().cpu().numpy()
        keep = scores >= self.score_thresh
        scores = scores[keep]
        if 'pred_boxes' in pred:
            boxes = pred['pred_boxes'].detach().cpu().numpy()[keep]
            labels_t = pred.get('pred_labels')
            labels = (labels_t.detach().cpu().numpy()[keep]
                      if labels_t is not None else np.ones(len(boxes), dtype=np.int64))
            rows = [(box[0], box[1], box[2], 0.0, 0.0, box[3], box[4], box[5],
                     float(np.degrees(box[6])), int(label), float(score))
                    for box, label, score in zip(boxes, labels, scores)]
        else:
            rows_raw = pred['pred_xyvxvy'].detach().cpu().numpy()[keep]
            # heading=atan2(vy,vx): classless 无朝向头, 航向取速度方向 (与 0201 落盘校验同口径)
            rows = [(row[0], row[1], 0.0, row[2], row[3], 0.0, 0.0, 0.0,
                     float(np.degrees(np.arctan2(row[3], row[2]))), 1, float(score))
                    for row, score in zip(rows_raw, scores)]
        return [Obj(id=i, x=x, y=y, z=z, vx=vx, vy=vy,
                    length=length, width=width, height=height,
                    heading=heading, type=label, score=score,
                    isghost=0, ispassable=0)
                for i, (x, y, z, vx, vy, length, width, height, heading, label, score)
                in enumerate(rows)]
