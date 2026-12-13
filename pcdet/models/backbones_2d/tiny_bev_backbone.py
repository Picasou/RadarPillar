"""Tiny student BEV backbone: 4 级各一层 3×3, 取 /8 级输出给检测头。"""
import torch.nn as nn

from .pp_common import StandardMultiScale


class TinyBEVBackbone(nn.Module):
    """
    候选 A student backbone: 4 级单层 3×3 (C=16 uniform), 只把 HEAD_LEVEL 级输出给 head
    """

    def __init__(self, model_cfg, input_channels):
        super().__init__()
        self.model_cfg = model_cfg
        self.body = StandardMultiScale(model_cfg, input_channels)
        self.head_level = int(model_cfg.get('HEAD_LEVEL', len(model_cfg.NUM_FILTERS) - 2))
        assert 0 <= self.head_level < len(model_cfg.NUM_FILTERS)
        self.num_bev_features = int(model_cfg.NUM_FILTERS[self.head_level])

    def forward(self, data_dict):
        """
        多级 3×3 下采样: spatial_features → spatial_features_2d (HEAD_LEVEL 级, /8)
        """
        outs = self.body(data_dict['spatial_features'])
        data_dict['spatial_features_2d'] = outs[self.head_level]
        data_dict['tiny_multiscale'] = outs
        return data_dict
