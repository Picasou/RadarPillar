#!/usr/bin/env python3
"""tracker C 端模型包离线转换: PyTorch ckpt → {trk_model.cfg, weights.bin, meta_flat.txt}.

职责: 复用 tools/export/nnc_export_golden.py 的 BN 折叠, 按 nn_com 整网 31 op 层序
(verify/nnc_net_ops.c) 把 gt548_normal 导成 C 端 Trk_Init 只读的模型包:
  trk_model.cfg   扁平文本: op 行 (算子表) + seg 行 (权重段) + layer 行 (层几何) + 标量
  weights.bin     所有折叠权重与 bias 拼成一个 f32 数组, 文件长度按 64B 对齐
  meta_flat.txt   网格/阈值/版本/权重 hash, 供加载时对账

用法 (在装有 pcdet 编译产物与 spconv 的仓库根目录执行):
    python tracker/c/tools/export_model_pack.py --cfg <model.yaml> --ckpt <best.pth> \
        --out tracker/c/model/gt548_normal
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/export'))
os.environ.setdefault('NUMBA_DISABLE_CUDA', '1')
# pcdet 须带编译产物 (.so/version.py, 不入库): 已能 import (如 PYTHONPATH 指向装好的树) 就不抢路径
try:
    import pcdet  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import nnc_export_golden as ex

PACK_VERSION = 1
ALIGN_BYTES = 64
NONE = 255                                   # 算子表里"无此 buf"的占位

# nn_com 算子 id (Nnc_OpId_t)
OP_PILLARIZE, OP_VFE, OP_ATTENTION, OP_SCATTER = 0, 1, 2, 3
OP_CONV2D, OP_CONVTRANSPOSE2D, OP_CONCAT, OP_DECODE_NMS_ELLIPSE = 4, 5, 6, 14

# conv 类层走向, 与 nn_com verify/nnc_net_ops.c netConv[24] 同序: 名字 -> (入 buf, 出 buf)
NET_CONV = [
    ('blk0_l0', 2, 3), ('blk0_l1', 3, 4), ('blk0_l2', 4, 5), ('blk0_l3', 5, 4),
    ('blk1_l0', 4, 6), ('blk1_l1', 6, 7), ('blk1_l2', 7, 6), ('blk1_l3', 6, 7),
    ('blk1_l4', 7, 6), ('blk1_l5', 6, 7),
    ('blk2_l0', 7, 8), ('blk2_l1', 8, 9), ('blk2_l2', 9, 8), ('blk2_l3', 8, 9),
    ('blk2_l4', 9, 8), ('blk2_l5', 8, 9),
    ('deblock0', 4, 10), ('deblock1', 7, 11), ('deblock2', 9, 12),
    ('head_shared', 13, 11), ('head_trunk', 11, 15),
    ('head_hm', 15, 5), ('head_reg', 15, 6), ('head_vel', 15, 7),
]

# attention 的 12 段权重, 顺序同 API.md §5.1
ATTN_SEGS = [('wqkv', 'attn.in_proj_weight'), ('bqkv', 'attn.in_proj_bias'),
             ('wout', 'attn.out_proj.weight'), ('bout', 'attn.out_proj.bias'),
             ('ln1w', 'norm1.weight'), ('ln1b', 'norm1.bias'),
             ('wff1', 'ffn.0.weight'), ('bff1', 'ffn.0.bias'),
             ('wff2', 'ffn.2.weight'), ('bff2', 'ffn.2.bias'),
             ('ln2w', 'norm2.weight'), ('ln2b', 'norm2.bias')]


def flat_f32(*arrays):
    """多个张量 (torch 或 numpy) 按顺序拼成一维 f32: 各数组转 f32 展平后拼接"""
    parts = []
    for a in arrays:
        if torch.is_tensor(a):
            a = a.detach().cpu().numpy()
        parts.append(np.ascontiguousarray(a, dtype=np.float32).reshape(-1))
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def ellipse_cfg(model):
    """取 velocity_ellipse NMS 参数: model → dict(thresh/长/宽/最小速度/回退半径/post_max)"""
    nms = model.dense_head.model_cfg.NMS_CONFIG
    return dict(thresh=float(nms.get('NMS_ELLIPSE_THRESH', 1.0)),
                ellipse_length=float(nms.get('NMS_ELLIPSE_LENGTH', 5.0)),
                ellipse_width=float(nms.get('NMS_ELLIPSE_WIDTH', 2.0)),
                min_speed=float(nms.get('NMS_ELLIPSE_MIN_SPEED', 0.5)),
                fallback_radius=float(nms.get('NMS_ELLIPSE_FALLBACK_RADIUS', 1.0)),
                post_max_size=int(nms.NMS_POST_MAXSIZE))


def collect_layers(model):
    """收集全部 conv 类层的折叠权重: model → {层名: dict(conv, W, b, prepad, pad, relu, deconv)}"""
    out = {}
    for ly in ex.conv_layer_cases(model, None):
        conv = ly['conv']
        if ly['bn'] is not None:
            Wc, bc = ex.fold_conv_bn(conv, ly['bn'])
        else:
            Wc = conv.weight.detach().contiguous()
            bc = conv.bias.detach() if conv.bias is not None else torch.zeros(conv.out_channels)
        out[ly['name']] = dict(conv=conv, W=Wc, b=bc, prepad=ly['prepad'], pad=ly['pad'],
                               relu=ly['relu'], deconv=False)
    for ly in ex.deconv_layer_cases(model):
        conv = ly['conv']
        Wc, bc = ex.fold_deconv_bn(conv, ly['bn'])
        k = int(conv.kernel_size[0])
        if k == 1:   # deblock0 (k=1) 按 1x1 conv2d 导出, 权重 (Cin,Cout,1,1) -> (Cout,Cin,1,1)
            Wc = Wc.permute(1, 0, 2, 3).contiguous()
        out[ly['name']] = dict(conv=conv, W=Wc, b=bc, prepad=0, pad=0, relu=ly['relu'],
                               deconv=(k > 1))
    return out


class Pack:
    """模型包累加器: 依次登记权重段并记录 op/layer/标量行, 最后落盘"""

    def __init__(self):
        self.segs = []      # (name, off, cnt, data)
        self.ops = []       # op 行
        self.layers = []    # layer 行
        self.scalars = []   # 标量行
        self.nameToSeg = {} # 段名 -> 段号 (op/layer 行只引用段号, 不写名字)

    def add(self, name, *arrays):
        """登记一个权重段: 返回段号"""
        off = int(sum(s[2] for s in self.segs))
        data = flat_f32(*arrays)
        self.nameToSeg[name] = len(self.segs)
        self.segs.append((name, off, int(data.size), data))
        return len(self.segs) - 1

    def op(self, kind, i0, i1=NONE, i2=NONE, out=NONE, param=0):
        """追加一条算子表行"""
        self.ops.append('op %d %d %d %d %d %d %d' % (len(self.ops), kind, i0, i1, i2, out, param))

    def blob(self):
        """全部权重段拼成一个 f32 数组"""
        return np.concatenate([s[3] for s in self.segs]) if self.segs else np.zeros(0, np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description='tracker C 端模型包导出')
    ap.add_argument('--cfg', default='tracker/python/cfg/model/msrv2_pp64_ch2d_veltrunk_gt548_normal.yaml')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='tracker/c/model/gt548_normal')
    ap.add_argument('--name', default='gt548_normal')
    ap.add_argument('--data-path', default=ex.DEFAULT_DATA_PATH)
    args = ap.parse_args(argv)

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    from pcdet.config import cfg, cfg_from_yaml_file
    cfg_from_yaml_file(str(ROOT / args.cfg), cfg)
    nms_type = str(cfg.MODEL.DENSE_HEAD.NMS_CONFIG.NMS_TYPE)
    if nms_type != 'velocity_ellipse':
        raise RuntimeError(f'cfg NMS_TYPE={nms_type}, 本转换器只支持 velocity_ellipse')

    print('[setup] dataset ...', flush=True)
    ds = ex.build_dataset(cfg, args.data_path)
    print('[setup] model ...', flush=True)
    ckpt = Path(args.ckpt) if Path(args.ckpt).is_absolute() else ROOT / args.ckpt
    model = ex.build_model(cfg, ds, ckpt)

    pcr = [float(v) for v in cfg.DATA_CONFIG.POINT_CLOUD_RANGE]
    voxel = [float(v) for v in next(it for it in cfg.DATA_CONFIG.DATA_PROCESSOR
                                    if it.NAME == 'transform_points_to_voxels').VOXEL_SIZE]
    head = model.dense_head
    E = ellipse_cfg(model)
    layers = collect_layers(model)
    pk = Pack()

    # ---- 前端: vfe + attention 权重, 再登记 4 个 op ----
    vfeW, vfeB = ex.fold_linear_bn(model.vfe.pfn_layers[0].linear, model.vfe.pfn_layers[0].norm)
    pk.add('vfe_w', vfeW)
    pk.add('vfe_b', vfeB)
    a = model.backbone_3d
    for short, path in ATTN_SEGS:
        t = a
        for part in path.split('.'):
            t = t[int(part)] if part.isdigit() else getattr(t, part)
        pk.add('attn_' + short, t)
    pk.op(OP_PILLARIZE, 0)
    pk.op(OP_VFE, 0, out=1)
    pk.op(OP_ATTENTION, 1)
    pk.op(OP_SCATTER, 1, out=2)

    # ---- conv 类 24 层: 前 19 个 (blk16 + deblock3) → concat → head5 → concat ----
    def push_conv(idx):
        name, bufIn, bufOut = NET_CONV[idx]
        ly = layers[name]
        conv = ly['conv']
        wSeg = pk.add(name + '_w', ly['W'])
        bSeg = pk.add(name + '_b', ly['b'])
        kind = OP_CONVTRANSPOSE2D if ly['deconv'] else OP_CONV2D
        k = int(conv.kernel_size[0])
        s = k if ly['deconv'] else int(conv.stride[0])
        pk.layers.append('layer %s %d %d %d %d %d %d %d %d %d %d %d %d' % (
            name, kind, k, s, ly['prepad'], ly['pad'], 1 if ly['relu'] else 0,
            int(conv.in_channels), int(conv.out_channels), bufIn, bufOut, wSeg, bSeg))
        pk.op(kind, bufIn, out=bufOut, param=idx)

    for i in range(19):
        push_conv(i)
    pk.op(OP_CONCAT, 10, 11, 12, out=13)
    for i in range(19, 24):
        push_conv(i)
    pk.op(OP_CONCAT, 5, 6, 7, out=14)
    pk.op(OP_DECODE_NMS_ELLIPSE, 14)

    # ---- 标量行: 解码/网格/attention 几何 ----
    osf = int(head.out_size_factor)
    g = [int(round((pcr[i + 3] - pcr[i]) / voxel[i])) for i in range(3)]
    lim = [float(v) for v in head.model_cfg.get('POST_CENTER_LIMIT_RANGE', pcr)]
    pk.scalars = [
        'pack_name %s' % args.name,
        'grid %d %d %d' % tuple(g),                        # x y z 柱网格
        'voxel %.9g %.9g %.9g' % tuple(voxel),
        'pcr %.9g %.9g %.9g %.9g %.9g %.9g' % tuple(pcr),
        'max_pts_pillar %d' % int(next(it for it in cfg.DATA_CONFIG.DATA_PROCESSOR
                                      if it.NAME == 'transform_points_to_voxels').MAX_POINTS_PER_VOXEL),
        'vfe_cin %d' % int(vfeW.shape[1]),
        'vfe_cout %d' % int(vfeW.shape[0]),
        'attn_d %d' % int(a.attn.embed_dim),
        'attn_f %d' % int(a.ffn[0].out_features),
        'attn_ln_eps %.9g' % float(a.norm1.eps),
        'dec_h %d' % (g[1] // osf),
        'dec_w %d' % (g[0] // osf),
        'dec_hm %d' % int(head.tasks[0].hm.out_channels),
        'dec_score_thres %.9g' % float(head.model_cfg.get('SCORE_THRESHOLD', 0.1)),
        'dec_post_max %d' % E['post_max_size'],
        'dec_x_step %.9g' % float(head.voxel_size[0] * osf),
        'dec_y_step %.9g' % float(head.voxel_size[1] * osf),
        'dec_x_min %.9g' % float(head.point_cloud_range[0]),
        'dec_y_min %.9g' % float(head.point_cloud_range[1]),
        'dec_limit_min %.9g %.9g' % (lim[0], lim[1]),
        'dec_limit_max %.9g %.9g' % (lim[3], lim[4]),
        'ell_thresh %.9g' % E['thresh'],
        'ell_len %.9g' % E['ellipse_length'],
        'ell_wid %.9g' % E['ellipse_width'],
        'ell_min_speed %.9g' % E['min_speed'],
        'ell_fallback_r %.9g' % E['fallback_radius'],
    ]

    # ---- 落盘 ----
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    blob = pk.blob()
    pad = (-blob.nbytes) % ALIGN_BYTES
    wbytes = blob.tobytes() + bytes(pad)
    (out / 'weights.bin').write_bytes(wbytes)
    crc = hashlib.sha256(wbytes).hexdigest()
    cfgLines = ['# tracker C 模型包 (BN 已折叠); 由 export_model_pack.py 生成, 勿手改',
                '# op <序号> <op> <in0> <in1> <in2> <out> <param>   (buf 255 = 无)',
                '# seg <段号> <off> <cnt>  (weights.bin 内 f32 偏移/长度)',
                '# layer <名> <op> <k> <s> <prepad> <pad> <relu> <cin> <cout> <bufIn> <bufOut> <wSeg> <bSeg>']
    cfgLines += pk.ops
    cfgLines += ['seg %d %d %d' % (i, s[1], s[2]) for i, s in enumerate(pk.segs)]
    cfgLines += pk.layers
    (out / 'trk_model.cfg').write_text('\n'.join(cfgLines) + '\n', newline='\n')
    metaLines = ['# tracker C 模型包元数据', 'pack_version %d' % PACK_VERSION,
                 'weights_bytes %d' % len(wbytes), 'weights_f32 %d' % int(blob.size),
                 'weights_sha256 %s' % crc, 'n_ops %d' % len(pk.ops), 'n_segs %d' % len(pk.segs)]
    metaLines += pk.scalars
    (out / 'meta_flat.txt').write_text('\n'.join(metaLines) + '\n', newline='\n')

    print('\n===== summary =====')
    print('ops=%d segs=%d weights=%d f32 (%d B)' % (len(pk.ops), len(pk.segs), blob.size, len(wbytes)))
    print('sha256=%s' % crc)
    print('out=%s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
