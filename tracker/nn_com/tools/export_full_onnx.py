#!/usr/bin/env python3
"""从 PyTorch ckpt 导出 gt548 整网 ONNX (点云 → logits), 供 onnx_to_pack.py 生成完整 pack.

图的分段与导出方式:
    Pillarize / Vfe / Scatter   domain=nnc 自定义 op. 它们依赖 pillar 表这类非张量状态, 标准算子
                                表达不了; 图里只承载拓扑与权重, 真实计算由 nn_com 的
                                nnc_pillarize / nnc_vfe / nnc_scatter 完成. CPU 实现是占位.
    PillarAttention             显式等价展开的标准 op 链 (单头, batch=1, 无 padding mask),
                                由 onnx_to_pack.py 折成一个 ATTENTION op.
                                nn.MultiheadAttention 直接导出是 115 节点的动态形状分解, 无法模式匹配.
    backbone_2d + dense_head    原模块直出 (ZeroPad2d(1)+Conv(p0,s2) 先折成 Conv(p1,s2)).

等价性自检 (导出前, CPU): 用固定 seed 随机 attention 输入, 比对 "显式展开 vs 原 PillarAttention 模块".

用法 (仓库根目录):
    /home/admin/anaconda3/bin/python tracker/nn_com/tools/export_full_onnx.py \
        --ckpt <best.pth> --out tracker/nn_com/build/onnx/gt548_full.onnx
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.onnx import register_custom_op_symbolic

# ---------------------------------------------------------------- 自定义 op (domain=nnc)

torch.library.define('nnc::pillarize', '(Tensor pts) -> Tensor')
torch.library.impl('nnc::pillarize', 'CPU', lambda pts: torch.zeros(1, dtype=torch.int64))
torch.library.define('nnc::vfe', '(Tensor pts, Tensor cells, Tensor w, Tensor gamma, Tensor beta, '
                                 'Tensor mean, Tensor var, int cout) -> Tensor')
torch.library.impl('nnc::vfe', 'CPU', lambda pts, cells, w, gamma, beta, mean, var, cout:
                   torch.zeros(1, cout, dtype=pts.dtype))
torch.library.define('nnc::scatter', '(Tensor feat, Tensor cells, int grid_h, int grid_w) -> Tensor')
torch.library.impl('nnc::scatter', 'CPU', lambda feat, cells, grid_h, grid_w:
                   torch.zeros(feat.shape[1], grid_h, grid_w, dtype=feat.dtype))


_PILLAR = {'grid_h': 0, 'grid_w': 0, 'max_pts': 0, 'pcr': [0.0] * 6, 'voxel': [0.0] * 3}
# pillarize 几何, 由 main() 从模型 cfg 取出后写入 (symbolic 里取不到 int/float 实参)
_GRID = {'h': 0, 'w': 0, 'c': 0}   # scatter 输出 (c, h, w): 网格来自 cfg, c 来自 VFE 输出通道
_M = {'n': 0}                       # 导出用静态点数/柱数上限, 由 main() 写入


def _sym_pillarize(g, pts):
    # cells 是占位张量 (转换器视作 pseudo, 不落 buf); 形状/类型无意义, 跟随 pts.
    # 几何属性与旧 pack 的 export_model_pack.py 同源 (cfg 的 POINT_CLOUD_RANGE / VOXEL_SIZE)
    p = _PILLAR
    return g.op('nnc::Pillarize', pts,
                grid_h_i=p['grid_h'], grid_w_i=p['grid_w'], max_pts_i=p['max_pts'],
                pcr_f=[float(v) for v in p['pcr']],
                voxel_f=[float(v) for v in p['voxel']]
                ).setType(pts.type())


def _sym_vfe(g, pts, cells, w, gamma, beta, mean, var, cout):
    # linear 无 bias (use_norm=True 时 nn.Linear(bias=False)); BN 折叠留给转换器.
    # 输出 (1, M, cout): 柱数 M 运行时才知, 这里给导出用静态点数作占位 (转换器只取通道数)
    return g.op('nnc::Vfe', pts, cells, w, gamma, beta, mean, var, epsilon_f=1e-3).setType(
        pts.type().with_sizes([1, _M['n'], _GRID['c']]))


def _sym_scatter(g, feat, cells, grid_h, grid_w):
    # schema 里的 int 实参到 symbolic 时已是 Value; 网格是导出期常量, 从 _GRID 取.
    # 输出形状 (C,H,W) 必须静态: 下游 Conv 的形状推导依赖它
    return g.op('nnc::Scatter', feat, cells, grid_h_i=_GRID['h'], grid_w_i=_GRID['w']).setType(
        feat.type().with_sizes([_GRID['c'], _GRID['h'], _GRID['w']]))


register_custom_op_symbolic('nnc::pillarize', _sym_pillarize, 17)
register_custom_op_symbolic('nnc::vfe', _sym_vfe, 17)
register_custom_op_symbolic('nnc::scatter', _sym_scatter, 17)

# ---------------------------------------------------------------- 模型包装


class ExplicitPillarAttention(nn.Module):
    """PillarAttention 的显式等价展开; 子模块原样复用原模块, initializer 名即原权重名.

    与 PillarAttention.forward 在 batch=1、无 padding 时逐算子一致:
        qkv = x·Wqkvᵀ + bqkv;  a = softmax(q·kᵀ/√d)·v·Woutᵀ + bout;
        h = LN1(x + a);  y = LN2(h + ffn(h))
    """

    def __init__(self, src):
        super().__init__()
        self.attn = src.attn
        self.norm1 = src.norm1
        self.ffn = src.ffn
        self.norm2 = src.norm2
        self.d = int(src.attn.embed_dim)
        if int(src.attn.num_heads) != 1:
            raise ValueError(f'只支持单头 attention, 得到 {src.attn.num_heads} 头')

    def forward(self, x):
        d = self.d
        qkv = F.linear(x, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        att = torch.softmax((q @ k.transpose(-1, -2)) / (d ** 0.5), dim=-1)
        a = F.linear(att @ v, self.attn.out_proj.weight, self.attn.out_proj.bias)
        h = F.layer_norm(x + a, (d,), self.norm1.weight, self.norm1.bias, self.norm1.eps)
        o = self.ffn[2](F.gelu(self.ffn[0](h)))
        return F.layer_norm(h + o, (d,), self.norm2.weight, self.norm2.bias, self.norm2.eps)


class FullNet(nn.Module):
    """点云 → logits 的整网包装: 自定义前置 op + 显式 attention + 原 dense 子图."""

    def __init__(self, model, grid_h, grid_w):
        super().__init__()
        self.grid_h, self.grid_w = int(grid_h), int(grid_w)
        vfe = model.vfe.pfn_layers[0]
        self.vfe_linear = vfe.linear
        self.vfe_norm = vfe.norm
        self.attn_block = ExplicitPillarAttention(model.backbone_3d)
        self.backbone = model.backbone_2d
        self.head = model.dense_head

    def forward(self, pts):
        cells = torch.ops.nnc.pillarize(pts)
        feat = torch.ops.nnc.vfe(pts, cells, self.vfe_linear.weight, self.vfe_norm.weight,
                                 self.vfe_norm.bias, self.vfe_norm.running_mean,
                                 self.vfe_norm.running_var, int(self.vfe_linear.out_features))
        feat = self.attn_block(feat)
        spatial = torch.ops.nnc.scatter(feat, cells, self.grid_h, self.grid_w)
        batch = {'spatial_features': spatial[None]}
        batch = self.backbone(batch)
        shared = self.head.shared_conv(batch['spatial_features_2d'])
        pred = self.head.tasks[0](shared)
        return torch.cat([pred['hm'], pred['reg'], pred['vel']], dim=1)


def inline_zeropad(model):
    """把 blocks 的 ZeroPad2d(1)+Conv(p0,s2) 折成 Conv(p1,s2) (同 export_dense_onnx.py)."""
    for blk in model.backbone_2d.blocks:
        if isinstance(blk[0], nn.ZeroPad2d):
            conv = blk[1]
            if tuple(conv.kernel_size) == (3, 3) and tuple(conv.stride) == (2, 2) and \
                    tuple(conv.padding) == (0, 0):
                blk[0] = nn.Identity()
                conv.padding = (1, 1)


def _conv_layer_name(node_name):
    """torch 导出节点名 → nn_com 层名 (与旧 pack 的 layer 名对齐, 同 export_dense_onnx.py)."""
    import re

    m = re.search(r'/blocks\.(\d+)/blocks\.\d+\.(\d+)/Conv$', node_name)
    if m is not None:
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
    import onnx

    out = {}
    for node in onnx.load(str(onnx_path)).graph.node:
        if node.op_type not in ('Conv', 'ConvTranspose'):
            continue
        layer = _conv_layer_name(node.name or '')
        if layer is not None:
            out[node.name] = layer
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='gt548 整网 ONNX 导出 (点云 → logits)')
    ap.add_argument('--cfg', default='experiments/MC_DATASET/YAML/'
                                    'msrv2_pp64_ch2d_veltrunk_gt548_normal.yaml')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='tracker/nn_com/build/onnx/gt548_full.onnx')
    ap.add_argument('--data-path', default='/mnt/d/DataSet/548/DataSet/train_548_dataset/gt548_normal')
    ap.add_argument('--num-points', type=int, default=65535, help='点云 buffer 容量 (运行时点数可变, 上限 65535)')
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--skip-selfcheck', action='store_true')
    args = ap.parse_args(argv)
    if not 1 <= args.num_points <= 65535:
        ap.error('--num-points 必须在 1..65535 (pillar 点索引为 u16)')

    from pcdet.config import cfg, cfg_from_yaml_file

    cfg_path = Path(args.cfg)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg_from_yaml_file(str(cfg_path), cfg)

    import nnc_export_golden as ex
    from pcdet.models import build_network

    ds = ex.build_dataset(cfg, args.data_path)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    state = torch.load(args.ckpt, map_location='cpu')
    sd = state.get('model_state', state) if isinstance(state, dict) else state
    if all(k.startswith('module.') for k in sd):
        sd = {k[len('module.'):]: v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()

    # grid_size 是 (nx, ny, nz); scatter 的输出是 (C, ny, nx)
    nx, ny, _nz = (int(v) for v in ds.grid_size)
    # pillarize 几何进 Pillarize 节点属性, 转换器据此写 pillar 行
    dp = next(it for it in cfg.DATA_CONFIG.DATA_PROCESSOR if it.NAME == 'transform_points_to_voxels')
    _PILLAR.update(grid_h=ny, grid_w=nx, max_pts=int(dp.MAX_POINTS_PER_VOXEL),
                   pcr=[float(v) for v in cfg.DATA_CONFIG.POINT_CLOUD_RANGE],
                   voxel=[float(v) for v in dp.VOXEL_SIZE])
    # scatter 输出 (C,ny,nx): C = VFE 输出通道 (= MAP_TO_BEV 的 NUM_BEV_FEATURES)
    _GRID.update(h=ny, w=nx, c=int(model.map_to_bev_module.num_bev_features))
    # Vfe 占位柱数: 与点云容量分开, pillar 表最多保留测试配置的 MAX_NUMBER_OF_VOXELS.
    _M['n'] = int(dp.MAX_NUMBER_OF_VOXELS['test'])
    inline_zeropad(model)
    wrapper = FullNet(model, ny, nx).eval()

    if not args.skip_selfcheck:
        # 等价性自检 (CPU): 原模块与显式展开喂同一输入, 逐元素比对
        torch.manual_seed(0)
        m = 151
        x = torch.randn(m, int(model.backbone_3d.attn.embed_dim))
        coords = torch.zeros(m, 4, dtype=torch.int32)
        batch = {'pillar_features': x, 'voxel_coords': coords, 'batch_size': 1}
        with torch.no_grad():
            y_ref = model.backbone_3d(batch)['pillar_features']
            y_new = wrapper.attn_block(x[None])[0]
        d = float((y_ref - y_new).abs().max())
        print(f'[selfcheck] attention 显式展开 vs 原 PillarAttention: max_abs {d:.3g}')
        if d > 2e-5:
            raise SystemExit('[error] attention 显式展开与原模块不等价')

    dummy = torch.zeros(args.num_points, 6, dtype=torch.float32)
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(wrapper, dummy, str(out), input_names=['pts'], output_names=['logits'],
                          opset_version=args.opset, do_constant_folding=False)
    names = layer_name_map(out)
    meta_path = out.with_suffix('.layers.json')
    meta_path.write_text(json.dumps(names, indent=2, sort_keys=True) + '\n')
    print(f'[onnx] {out} ({out.stat().st_size} B)')
    print(f'[onnx] layer map {len(names)} 条 -> {meta_path}')

    # 后处理仅导出参数, 不进入 ONNX/pack 的模型算子表; 由 tracker/c 检测后处理层调用.
    head = model.dense_head
    nms = head.model_cfg.NMS_CONFIG
    if str(nms.NMS_TYPE) != 'velocity_ellipse':
        raise SystemExit('[error] 当前完整导出只支持 velocity_ellipse 后处理参数')
    osf = int(head.out_size_factor)
    lim = head.model_cfg.POST_CENTER_LIMIT_RANGE
    meta = dict(grid=[nx, ny, int(_nz)], voxel=_PILLAR['voxel'], pcr=_PILLAR['pcr'],
                max_pts_pillar=_PILLAR['max_pts'],
                vfe_cin=int(wrapper.vfe_linear.in_features), vfe_cout=_GRID['c'],
                attn_d=wrapper.attn_block.d, attn_f=int(wrapper.attn_block.ffn[0].out_features),
                attn_ln_eps=float(wrapper.attn_block.norm1.eps),
                dec_h=ny // osf, dec_w=nx // osf, dec_hm=int(head.tasks[0].hm.out_channels),
                dec_score_thres=float(head.model_cfg.get('SCORE_THRESHOLD', 0.1)),
                dec_post_max=int(nms.NMS_POST_MAXSIZE),
                dec_x_step=float(head.voxel_size[0] * osf),
                dec_y_step=float(head.voxel_size[1] * osf),
                dec_x_min=float(head.point_cloud_range[0]), dec_y_min=float(head.point_cloud_range[1]),
                dec_limit_min=[float(lim[0]), float(lim[1])],
                dec_limit_max=[float(lim[3]), float(lim[4])],
                ell_thresh=float(nms.get('NMS_ELLIPSE_THRESH', 1.0)),
                ell_len=float(nms.get('NMS_ELLIPSE_LENGTH', 5.0)),
                ell_wid=float(nms.get('NMS_ELLIPSE_WIDTH', 2.0)),
                ell_min_speed=float(nms.get('NMS_ELLIPSE_MIN_SPEED', 0.5)),
                ell_fallback_r=float(nms.get('NMS_ELLIPSE_FALLBACK_RADIUS', 1.0)))
    meta_path = out.with_suffix('.meta.json')
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + '\n')
    print(f'[onnx] 后处理/几何参数 -> {meta_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
