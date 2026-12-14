"""Sparse-first BEV backbone: block0/1 用 spconv 2D 稀疏卷积, 深段仍 dense。

与 BaseBEVBackbone 拓扑对齐: 每个 block 仍按 LAYER_NUMS/LAYER_STRIDES 生成
(ZeroPad+3×3 下采样 + 若干 3×3), deblock 也保持一致; 区别仅在前 SPARSE_BLOCKS 个
block 的输入是 pillar 稀疏特征 (不 scatter), 稀疏段结束后 .dense() 转回稠密再跑
剩余 block/deblock/head。配置语义:
- SPARSE_BLOCKS: 前 N 个 block 走稀疏 (默认 2)
- 稀疏 block 用 SubMConv2d/SparseConv2d + BatchNorm1d, 稠密 block 用 Conv2d + BatchNorm2d
"""
import numpy as np
import torch
import torch.nn as nn

from ...utils.spconv_utils import spconv

_CONV_TYPES = (spconv.SubMConv2d, spconv.SparseConv2d)


class SparseBaseBEVBackbone(nn.Module):
    """
    sparse+dense 混合 BEV backbone: pillar 稀疏特征 → 前 N block 稀疏 → dense 尾段
    """

    def __init__(self, model_cfg, input_channels, grid_size=None):
        super().__init__()
        assert grid_size is not None, 'SparseBaseBEVBackbone needs grid_size=(nx, ny, nz)'
        self.model_cfg = model_cfg
        self.spatial_shape = (int(grid_size[1]), int(grid_size[0]))  # spconv 2D: (H=y, W=x)

        layer_nums = list(self.model_cfg.LAYER_NUMS)
        layer_strides = list(self.model_cfg.LAYER_STRIDES)
        num_filters = list(self.model_cfg.NUM_FILTERS)
        upsample_strides = list(self.model_cfg.UPSAMPLE_STRIDES)
        num_upsample_filters = list(self.model_cfg.NUM_UPSAMPLE_FILTERS)
        assert len(layer_nums) == len(layer_strides) == len(num_filters)
        assert len(upsample_strides) == len(num_upsample_filters) == len(layer_nums), \
            'SparseBaseBEVBackbone 暂只支持每级一个 deblock (与 BaseBEVBackbone 三级配置对齐)'
        self.num_sparse_blocks = int(self.model_cfg.get('SPARSE_BLOCKS', 2))
        assert 0 < self.num_sparse_blocks <= len(layer_nums)

        c_in_list = [input_channels, *num_filters[:-1]]
        self.sparse_blocks = nn.ModuleList()
        self.dense_blocks = nn.ModuleList()
        for idx in range(len(layer_nums)):
            if idx < self.num_sparse_blocks:
                self.sparse_blocks.append(self._build_sparse_block(
                    c_in_list[idx], num_filters[idx], layer_strides[idx], layer_nums[idx], f'sb{idx}'))
            else:
                self.dense_blocks.append(self._build_dense_block(
                    c_in_list[idx], num_filters[idx], layer_strides[idx], layer_nums[idx]))

        self.deblocks = nn.ModuleList()
        for idx in range(len(layer_nums)):
            stride = int(upsample_strides[idx])
            if stride >= 1:
                self.deblocks.append(nn.Sequential(
                    nn.ConvTranspose2d(num_filters[idx], num_upsample_filters[idx], stride,
                                       stride=stride, bias=False),
                    nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                    nn.ReLU(),
                ))
            else:
                stride = int(np.round(1 / stride))
                self.deblocks.append(nn.Sequential(
                    nn.Conv2d(num_filters[idx], num_upsample_filters[idx], stride,
                              stride=stride, bias=False),
                    nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                    nn.ReLU(),
                ))
        self.num_bev_features = sum(num_upsample_filters)

    @staticmethod
    def _build_sparse_block(c_in, c_out, stride, layer_num, indice_key):
        """
        稀疏 block: 首个 3×3 下采样(或 stride=1 时 SubM), 后接 layer_num 个 SubM 3×3
        """
        layers = []
        if int(stride) == 1:
            conv = spconv.SubMConv2d(c_in, c_out, 3, padding=1, bias=False, indice_key=indice_key)
        else:
            # 下采样 conv 必须与 SubM 用不同 indice_key: SubM 不能复用非 SubM 索引
            conv = spconv.SparseConv2d(c_in, c_out, 3, stride=int(stride), padding=1,
                                       bias=False, indice_key=indice_key.replace('sb', 'spc'))
        layers += [conv, nn.BatchNorm1d(c_out, eps=1e-3, momentum=0.01), nn.ReLU()]
        for _ in range(int(layer_num)):
            layers += [
                spconv.SubMConv2d(c_out, c_out, 3, padding=1, bias=False, indice_key=indice_key),
                nn.BatchNorm1d(c_out, eps=1e-3, momentum=0.01),
                nn.ReLU(),
            ]
        return spconv.SparseSequential(*layers)

    @staticmethod
    def _build_dense_block(c_in, c_out, stride, layer_num):
        """
        稠密 block: 与 BaseBEVBackbone 一致 (ZeroPad2d(1)+3×3) 再接 layer_num 个 3×3
        """
        layers = [
            nn.ZeroPad2d(1),
            nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=0, bias=False),
            nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.01),
            nn.ReLU(),
        ]
        for _ in range(int(layer_num)):
            layers += [
                nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.01),
                nn.ReLU(),
            ]
        return nn.Sequential(*layers)

    def _dense_tail(self, stage_outputs):
        """
        稀疏段之后的稠密段: dense block → deblock 拼接 → spatial_features_2d
        """
        for block in self.dense_blocks:
            stage_outputs.append(block(stage_outputs[-1]))
        ups = [deblock(out) for deblock, out in zip(self.deblocks, stage_outputs)]
        return torch.cat(ups, dim=1) if len(ups) > 1 else ups[0]

    def _zero_bev(self, batch_size, ref):
        """
        空帧输出: 与 forward 空帧分支同形的全零 spatial_features_2d (deblocks 回到 1/2 分辨率)
        """
        h, w = self.spatial_shape
        return torch.zeros(batch_size, self.num_bev_features, h // 2, w // 2,
                           dtype=ref.dtype, device=ref.device)

    def _bn_forward_guarded(self, bn, feats):
        """
        单行输入 BN 守卫: train 态 BN1d 统计需 >1 值, 输入 1 行即崩
        (先例: 同格多 pillar 经 stride conv 合并为 1 行, 或整支仅 1 pillar).
        行数 <2 时临时切 eval 用 running stats 归一化, 跑完立即恢复, 不污染统计.
        """
        if bn.training and feats.shape[0] < 2:
            bn.eval()
            out = bn(feats)
            bn.train()
            return out
        return bn(feats)

    def _run_sparse_block(self, block, x):
        """
        逐层执行稀疏 block, BN 层替换为带行数守卫的版本.
        不用整段 eval: 输入 N>=2 时正常层仍走 train 统计, 只有实际 1 行的 BN 降级.
        """
        for layer in block:
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                x = x.replace_feature(self._bn_forward_guarded(layer, x.features))
            elif isinstance(layer, nn.ReLU):
                # SparseSequential 内 ReLU 作用于 features (spconv.SparseReLU 同语义)
                x = x.replace_feature(torch.relu(x.features))
            else:
                x = layer(x)
        return x

    def forward(self, data_dict):
        """
        pillar 稀疏特征 → 前 N block 稀疏 → dense() → 剩余 block/deblock → spatial_features_2d
        """
        features = data_dict['pillar_features']
        coords = data_dict['voxel_coords']
        batch_size = int(data_dict['batch_size'])
        h, w = self.spatial_shape
        if features.numel() == 0:
            # 空帧: 用输入特征张量自身的 dtype/device（eval 时 gt_boxes 可能为 None）
            data_dict['spatial_features_2d'] = torch.zeros(
                batch_size, self.num_bev_features, h // 2, w // 2,
                dtype=features.dtype, device=features.device)
            return data_dict
        indices = torch.cat([coords[:, 0:1], coords[:, 2:4]], dim=1).int()  # (batch, y, x), z 恒 0
        x = spconv.SparseConvTensor(
            features=features, indices=indices, spatial_shape=[h, w], batch_size=batch_size)
        stage_outputs = []
        for block in self.sparse_blocks:
            # 逐层执行 + BN 行数守卫: stride conv 可把 N>=2 合并为 1 行(同格多 pillar),
            # 仅按输入行数整段切 eval 不够(先例: gt548 ep82 仍崩, 铁证 N=2→1 中途态)
            x = self._run_sparse_block(block, x)
            stage_outputs.append(x.dense())
        data_dict['spatial_features_2d'] = self._dense_tail(stage_outputs)
        return data_dict

    def forward_merged(self, data_dict, branches_inputs, backbones):
        """
        三支共用权重的一次稀疏前向: (features, indices, spatial_shape) × 支 → list[spatial_features_2d]

        spconv 稀疏卷积以 batch(= branch*B + b) 索引, 三支拼成一个 batch 只跑一遍 kernel;
        BN/dense 段仍按支各用各自模块(参数已共享, running stats 各支独立), 逐位等价。
        """
        nb = len(branches_inputs)
        batch_size = int(data_dict['batch_size'])
        shapes = [inp['spatial_shape'] for inp in branches_inputs]
        # 合并画布取三支最大; 各支坐标仍按自身范围编码, 只是画布变大
        hmax = max(int(s[0]) for s in shapes)
        wmax = max(int(s[1]) for s in shapes)
        if sum(inp['features'].shape[0] for inp in branches_inputs) == 0:
            # 三支皆空帧: spconv 不允许 N=0 启动, 直接给各支零 BEV (与单支 forward 的空帧语义一致)
            return [backbones[b]._zero_bev(batch_size, branches_inputs[b]['features']) for b in range(nb)]
        feats, idxs = [], []
        for b, inp in enumerate(branches_inputs):
            feats.append(inp['features'])
            ii = inp['indices'].clone()
            ii[:, 0] += b * batch_size
            idxs.append(ii)
        x = spconv.SparseConvTensor(torch.cat(feats, 0), torch.cat(idxs, 0).int(),
                                    [hmax, wmax], batch_size * nb)
        bns_per_branch = [[[layer for layer in bb.sparse_blocks[blk_i]
                            if isinstance(layer, nn.BatchNorm1d)] for bb in backbones]
                          for blk_i in range(self.num_sparse_blocks)]
        stage_outputs = [[] for _ in range(nb)]
        strides = [int(s) for s in self.model_cfg.LAYER_STRIDES[:self.num_sparse_blocks]]
        for blk_i, block in enumerate(self.sparse_blocks):
            counts = None
            bn_idx = 0
            for layer in block:
                if isinstance(layer, _CONV_TYPES):
                    x = layer(x)
                    # SubM 不改变行数; 仅 block 首 conv 与 stride conv 后需重算分支行区间。
                    # spconv 输出按 batch 升序, 故每支的行区间是连续的。
                    if counts is None or isinstance(layer, spconv.SparseConv2d):
                        counts = torch.bincount(x.indices[:, 0].long(),
                                                minlength=batch_size * nb).tolist()
                elif isinstance(layer, nn.BatchNorm1d):
                    lo = 0
                    parts = []
                    for b in range(nb):
                        n_b = sum(counts[b * batch_size:(b + 1) * batch_size])
                        part = x.features[lo:lo + n_b]
                        # 空支/单 pillar 支: 跳过 BN 或走 eval(N<2 时 train 态统计崩, 同串行守卫口径)
                        bn = bns_per_branch[blk_i][b][bn_idx]
                        if n_b > 1:
                            parts.append(bn(part))
                        elif n_b == 1:
                            parts.append(self._bn_forward_guarded(bn, part))
                        else:
                            parts.append(part)
                        lo += n_b
                    x = spconv.SparseConvTensor(torch.cat(parts, 0), x.indices, x.spatial_shape,
                                                x.batch_size, x.indice_dict)
                    bn_idx += 1
                elif isinstance(layer, nn.ReLU):
                    x = spconv.SparseConvTensor(layer(x.features), x.indices, x.spatial_shape,
                                                x.batch_size, x.indice_dict)
                else:
                    raise TypeError(f'unsupported sparse layer {type(layer)}')
            prod = 1
            for s in strides[:blk_i + 1]:
                prod *= s
            lo = 0
            for b in range(nb):
                n_b = sum(counts[b * batch_size:(b + 1) * batch_size])
                # 与 spconv 的 stride 输出尺寸同式 (3×3/pad1 时即 ceil(in/stride)), 用 ceil 保证非整除网格也对齐
                shape = (-(-int(shapes[b][0]) // prod), -(-int(shapes[b][1]) // prod))
                f_b = x.features[lo:lo + n_b]
                i_b = x.indices[lo:lo + n_b].clone()
                i_b[:, 0] -= b * batch_size
                stage_outputs[b].append(spconv.SparseConvTensor(
                    f_b, i_b.int(), list(shape), batch_size).dense())
                lo += n_b
        return [backbones[b]._dense_tail(outputs) for b, outputs in enumerate(stage_outputs)]
