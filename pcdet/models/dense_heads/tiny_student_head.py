"""Tiny student head: 1×1 C→32 + 3×3 32 + cls/reg, 复用 vel-trunk 的 loss/decode。"""
import copy

from torch import nn

from .radarnext_center_head_2d_vel_trunk import RadarNeXtCenterHead2DVelTrunk
from .radarnext_center_head_trunk import TrunkSepHead


class TinyStudentHead(RadarNeXtCenterHead2DVelTrunk):
    """
    候选 A student head: 1×1 in→HEAD_HIDDEN, 共享 3×3 trunk, 各任务 1×1 final
    """

    def __init__(self, model_cfg, *args, **kwargs):
        super().__init__(model_cfg, *args, **kwargs)
        hidden = int(model_cfg.get('HEAD_HIDDEN', 32))
        init_bias = float(model_cfg.get('INIT_BIAS', -2.19))
        # 父类默认 shared_conv 是 3×3 in→64; student 规格要求 1×1 输入投影
        self.shared_conv = nn.Sequential(
            nn.Conv2d(self.in_channels, hidden, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.tasks = nn.ModuleList()
        for (num_cls, stride) in zip(self.num_classes, self.strides):
            self.tasks.append(
                TrunkSepHead(hidden, num_cls, copy.deepcopy(self.common_heads), 0, init_bias)
            )
        self.init_weights()
