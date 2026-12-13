#!/usr/bin/env python3
"""从 PyTorch ckpt 导出 dense BEV 子图 ONNX (backbone_2d + dense_head).

职责: 给 onnx_to_pack.py 的 gt548 回归提供真实 ONNX:
    输入  spatial_features (1, 32, 80, 200)
    输出  concat[hm, reg, vel] (1, 5, 40, 100)
VFE / attention / scatter / decode 不在图内 (C 侧固定 pre/post-processing);
本脚本只产 ONNX 与 layer 名映射, 不写模型包.

用法 (仓库根目录):
    /home/admin/anaconda3/bin/python tracker/nn_com/tools/export_dense_onnx.py \
        --cfg experiments/MC_DATASET/YAML/msrv2_pp64_ch2d_veltrunk_gt548_normal.yaml \
        --ckpt /home/admin/projects/RadarPillar/output/train_log/msr/202611222331_.../best.pth \
        --out tracker/nn_com/build/onnx/gt548_dense.onnx
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools/export'))
os.environ.setdefault('NUMBA_DISABLE_CUDA', '1')

import torch
import torch.nn as nn


def inline_zeropad(model):
    """把 blocks 的 ZeroPad2d(1)+Conv(p0,s2) 折成 Conv(p1,s2).

    ZeroPad2d(1) 后接 k3s2p0 与 k3s2p1 逐位等价, 但 torch 导出会为前者生成
    一段由输入形状算 pads 的动态 Pad 子图 (Slice/Transpose/Cast), 无法静态折叠;
    折成 p1 后 ONNX 只有 Conv, 转换器可直接读 pads 属性.
    """
    for blk in model.backbone_2d.blocks:
        if isinstance(blk[0], nn.ZeroPad2d):
            conv = blk[1]
            if tuple(conv.kernel_size) == (3, 3) and tuple(conv.stride) == (2, 2) and \
                    tuple(conv.padding) == (0, 0):
                blk[0] = nn.Identity()
                conv.padding = (1, 1)


class DenseBevHead(nn.Module):
    """backbone_2d + dense_head 的 dense 子图: spatial_features → logits (hm|reg|vel)."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone_2d
        self.head = model.dense_head

    def forward(self, spatial_features):
        batch = {'spatial_features': spatial_features}
        batch = self.backbone(batch)
        feat2d = batch['spatial_features_2d']
        shared = self.head.shared_conv(feat2d)
        pred = self.head.tasks[0](shared)
        return torch.cat([pred['hm'], pred['reg'], pred['vel']], dim=1)


def _conv_layer_name(node_name):
    """torch 导出节点名 → nn_com 层名 (与旧 pack 的 layer 名对齐)."""
    import re

    m = re.search(r'/blocks\.(\d+)/blocks\.\d+\.(\d+)/Conv$', node_name)
    if m is not None:
        # 每个 conv 后跟 BN+ReLU, Sequential 内序号 1,4,7,... → 层号 (j-1)//3
        return f'blk{m.group(1)}_l{(int(m.group(2)) - 1) // 3}'
    m = re.search(r'/deblocks\.(\d+)/deblocks\.\d+\.\d+/ConvTranspose$', node_name)
    if m is not None:
        return f'deblock{m.group(1)}'
    for tag, alias in (('shared_conv', 'head_shared'), ('trunk', 'head_trunk'),
                       ('hm', 'head_hm'), ('reg', 'head_reg'), ('vel', 'head_vel')):
        if tag in node_name:
            return alias
    return None


def layer_name_map(onnx_path):
    """按 torch 导出命名推断 conv 节点 → nn_com 层名 (与旧 pack 的 layer 名对齐)."""
    import onnx

    model = onnx.load(str(onnx_path))
    out = {}
    for node in model.graph.node:
        if node.op_type not in ('Conv', 'ConvTranspose'):
            continue
        layer = _conv_layer_name(node.name or '')
        if layer is not None:
            out[node.name] = layer
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='gt548 dense BEV 子图 ONNX 导出')
    ap.add_argument('--cfg', default='experiments/MC_DATASET/YAML/'
                                    'msrv2_pp64_ch2d_veltrunk_gt548_normal.yaml')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='tracker/nn_com/build/onnx/gt548_dense.onnx')
    ap.add_argument('--data-path', default='/mnt/d/DataSet/548/DataSet/train_548_dataset/gt548_normal')
    ap.add_argument('--height', type=int, default=80)
    ap.add_argument('--width', type=int, default=200)
    ap.add_argument('--in-channels', type=int, default=32)
    ap.add_argument('--opset', type=int, default=17)
    args = ap.parse_args(argv)

    from pcdet.config import cfg, cfg_from_yaml_file

    cfg_path = Path(args.cfg)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg_from_yaml_file(str(cfg_path), cfg)

    sys.path.insert(0, str(ROOT / 'tools/export'))
    import nnc_export_golden as ex
    from pcdet.models import build_network

    ds = ex.build_dataset(cfg, args.data_path)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    state = torch.load(str(args.ckpt), map_location='cpu')
    sd = state.get('model_state', state) if isinstance(state, dict) else state
    if all(k.startswith('module.') for k in sd):
        sd = {k[len('module.'):]: v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()
    inline_zeropad(model)

    wrapper = DenseBevHead(model).eval()
    dummy = torch.zeros(1, args.in_channels, args.height, args.width, dtype=torch.float32)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        # 关掉常量折叠: 让 BN 留在图里, 由 onnx_to_pack 统一折叠 (与旧 pack 的折法一致)
        torch.onnx.export(wrapper, dummy, str(out), input_names=['spatial_features'],
                          output_names=['logits'], opset_version=args.opset,
                          do_constant_folding=False)
    names = layer_name_map(out)
    meta_path = out.with_suffix('.layers.json')
    meta_path.write_text(json.dumps(names, indent=2, sort_keys=True) + '\n')
    print(f'[onnx] {out} ({out.stat().st_size} B)')
    print(f'[onnx] layer map {len(names)} 条 -> {meta_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
