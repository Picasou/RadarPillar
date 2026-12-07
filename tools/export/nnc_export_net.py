#!/usr/bin/env python3
"""nn_com 第 4 步 golden 导出: velocity_ellipse 解码 + 稠密整网多帧.

职责: 复用 nnc_export_golden.py 的工具 (数据/模型/BN 折叠/hook), 不改动既有 301 用例的
导出逻辑; 新增三类标准答案并各自落独立目录:
  golden/decode_nms_ellipse/   合成 (高速/低速/异常速度/空集/并列分数/链式/截断) + 真实帧 logits
  golden/net/                  整网权重包 + 每帧点云输入 + 关键节点参考 + ellipse NMS 检测框
  golden/net/cases_net.txt     整网帧清单 (C 侧整网程序读)

用法 (在仓库根目录):
    /home/admin/anaconda3/bin/python tools/export/nnc_export_net.py \
        --cfg experiments/MC_DATASET/YAML/msrv2_pp64_ch2d_veltrunk_gt548_normal.yaml \
        --ckpt output/train_log/msr/202611222331_.../best.pth \
        --out tracker/nn_com/golden
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools/export'))
os.environ.setdefault('NUMBA_DISABLE_CUDA', '1')

import numpy as np
import torch
import torch.nn.functional as F

import nnc_export_golden as ex

# 12 个 session 的中位帧 (pillar 数居中) + 全库最少/最多两帧; 由 testing 全集 pillar 扫描选出
NET_FRAMES = [
    ('testing', '00001408'), ('testing', '00002159'), ('testing', '00003507'),
    ('testing', '00004920'), ('testing', '00005523'), ('testing', '00006441'),
    ('testing', '00007384'), ('testing', '00009208'), ('testing', '00010496'),
    ('testing', '00011968'), ('testing', '00022422'), ('testing', '00024913'),
    ('testing', '00039615'), ('testing', '00050057'),
    ('testing', '00018854'),   # 全库 pillar 最少 (54)
    ('testing', '00024933'),   # 全库 pillar 最多 (347)
]
# 旧 golden 用过的两帧, 与 301 用例的逐层参考同帧, 便于交叉对照
NET_FRAMES_LEGACY = [('training', '00008696'), ('training', '00024955')]

FP_ATOL = 1e-05
FP_RTOL = 1e-04


# ---------------------------------------------------------------- 工具

def np_(t):
    return t.detach().cpu().numpy()


def flat_f32(*arrays):
    """多个张量 (torch 或 numpy, 可在 CUDA) 按顺序拼成一维 f32."""
    parts = []
    for a in arrays:
        if torch.is_tensor(a):
            a = np_(a)
        parts.append(np.ascontiguousarray(a, dtype=np.float32).reshape(-1))
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def meta_common(op, case, shape_in_groups, shape_out, extra=(), tol_abs=FP_ATOL, tol_rel=FP_RTOL):
    lines = ex.meta_common(op, case, shape_in_groups, shape_out, tol_abs, tol_rel)
    lines.extend(extra)
    return lines


def logit(p):
    p = np.asarray(p, dtype=np.float64)
    return (np.log(p) - np.log1p(-p)).astype(np.float32)


# ---------------------------------------------------------------- ellipse 参数

def ellipse_cfg(model):
    nms = model.dense_head.model_cfg.NMS_CONFIG
    return dict(thresh=float(nms.get('NMS_ELLIPSE_THRESH', 1.0)),
                ellipse_length=float(nms.get('NMS_ELLIPSE_LENGTH', 5.0)),
                ellipse_width=float(nms.get('NMS_ELLIPSE_WIDTH', 2.0)),
                min_speed=float(nms.get('NMS_ELLIPSE_MIN_SPEED', 0.5)),
                fallback_radius=float(nms.get('NMS_ELLIPSE_FALLBACK_RADIUS', 1.0)),
                post_max_size=int(nms.NMS_POST_MAXSIZE))


def ellipse_ref(logits, model, post_max=None):
    """参考答案: 直接走模型自带 head.predict() (score/range mask + velocity_ellipse_nms)."""
    head = model.dense_head
    hm = torch.from_numpy(logits[0:1]).cuda()[None]      # (1,1,H,W)
    reg = torch.from_numpy(logits[1:3]).cuda()[None]     # (1,2,H,W)
    vel = torch.from_numpy(logits[3:5]).cuda()[None]     # (1,2,H,W)
    old = head.model_cfg.NMS_CONFIG.NMS_POST_MAXSIZE
    if post_max is not None:
        head.model_cfg.NMS_CONFIG.NMS_POST_MAXSIZE = post_max
    try:
        preds = head.predict([{'hm': hm, 'reg': reg, 'vel': vel}], {})
    finally:
        head.model_cfg.NMS_CONFIG.NMS_POST_MAXSIZE = old
    t = np.concatenate([np_(preds[0]['pred_xyvxvy']), np_(preds[0]['pred_scores'])[:, None]], axis=1)
    return np.ascontiguousarray(t, dtype=np.float32)


def dets_body(dets):
    """检测框二进制: u32 num 后接 f32[num][5] (x,y,vx,vy,score), 同 decode_nms 用例."""
    return np.array([dets.shape[0]], dtype='<u4').tobytes() + np.ascontiguousarray(dets, '<f4').tobytes()


# ---------------------------------------------------------------- ellipse 合成用例

def synth_ellipse_cases():
    """(名称, H, W, 候选列表[(x, y, score, vx, vy)]).

    坐标为米; 反解成 logits: hm=logit(score), reg_dx=(x-x_min)/x_step-w, reg_dy=(y-y_min)/y_step-h.
    网格 40x100 = y∈[-20,20] 步长 1 m × x∈[0,200] 步长 2 m, 与真实 head 输出同形.
    一格只放一个候选 (mk 内断言). 小间距靠"跨格线"布置: 胜者 y=h+0.45, 被测者 y=h+1.35,
    间距 0.9 m; 相邻 x 格间距 2 m (同格行内 reg 可再调 ±1 m).
    """
    H, W = 40, 100
    cases = []

    def mk(name, cands):
        cells = set()
        for (x, y, s, vx, vy) in cands:
            w = min(int(np.floor(x / 2.0)), W - 1)
            h = min(int(np.floor(y + 20.0)), H - 1)
            assert 0 <= w < W and 0 <= h < H, (name, x, y)
            assert (h, w) not in cells, (name, 'cell reused', (h, w), (x, y))
            cells.add((h, w))
        cases.append((name, H, W, cands))

    # 胜者在格 (20,10) 即 y∈[0,1) x∈[20,22), reg 偏移把它摆到 (20.0, 0.45)
    # --- 高速: 速度沿 +x, 半长轴 2.5 / 半短轴 1.0 ---
    mk('syn_high_speed', [
        (20.0, 0.45, 0.9, 10.0, 0.0),   # 胜者
        (22.0, 0.45, 0.5, 0.0, 0.0),    # 沿速度 +2.0 m -> 抑制 (<= 2.5)
        (24.3, 0.45, 0.5, 0.0, 0.0),    # 沿速度 +4.3 m -> 保留
        (20.0, 1.35, 0.5, 0.0, 0.0),    # 正交 +0.9 m -> 抑制 (<= 1.0)
        (20.0, 2.0, 0.5, 0.0, 0.0),     # 正交 +1.55 m -> 保留
        (20.0, -0.45, 0.5, 0.0, 0.0),   # 正交 -0.9 m -> 抑制
    ])
    # --- 低速胜者: 回退圆 r=1.0, 与被测者速度无关 ---
    mk('syn_low_speed', [
        (20.0, 0.45, 0.9, 0.1, 0.0),
        (22.0, 0.45, 0.5, 10.0, 0.0),   # 距 2.0 m -> 保留 (圆 r=1)
        (20.0, 1.35, 0.5, 10.0, 0.0),   # 距 0.9 m -> 抑制
        (20.0, 2.0, 0.5, 10.0, 0.0),    # 距 1.55 m -> 保留
        (20.0, -0.45, 0.5, 0.0, 0.0),   # 距 0.9 m -> 抑制
    ])
    # --- 速度恰等于 min_speed (0.5): 判据是 <, 走椭圆 ---
    mk('syn_speed_eq_min', [
        (20.0, 0.45, 0.9, 0.5, 0.0),
        (22.0, 0.45, 0.5, 0.0, 0.0),    # 沿速度 2.0 m -> 抑制 (椭圆; 若误走圆 r=1 则保留)
        (20.0, 1.35, 0.5, 0.0, 0.0),    # 正交 0.9 m -> 抑制 (两种判据都抑制)
        (20.0, -0.5, 0.5, 0.0, 0.0),    # 正交 0.95 m -> 抑制
    ])
    # --- 斜向速度 (1,1)/sqrt2: 沿速度方向抑制, 正交方向保留 ---
    #   胜者 (20,0.45); 沿速度 1.5*sqrt2 ≈ 2.121 m 处 -> (21.5, 1.95) 抑制
    #   正交 1.5 m 处 (沿 (-1,1)/sqrt2) -> (18.94, 1.51) -> 保留 (超半短轴 1.0)
    mk('syn_diag_speed', [
        (20.0, 0.45, 0.9, 8.0, 8.0),
        (21.5, 1.95, 0.5, 0.0, 0.0),    # 沿速度 2.12 m -> 抑制
        (18.94, 1.51, 0.5, 0.0, 0.0),   # 正交 1.5 m -> 保留
    ])
    # --- 异常速度: NaN / inf / 0 -> 回退圆 ---
    for nm, vv in (('nan', float('nan')), ('inf', float('inf')), ('zero', 0.0)):
        mk(f'syn_{nm}_vel', [
            (20.0, 0.45, 0.9, vv, 0.0),
            (20.0, 1.35, 0.5, 0.0, 0.0),    # 0.9 m -> 抑制
            (20.0, 2.0, 0.5, 0.0, 0.0),     # 1.55 m -> 保留
            (22.0, 0.45, 0.5, 0.0, 0.0),    # 2.0 m -> 保留
        ])
    # --- 链式: A 抑制 B; B 已出局不再抑制 C; C 距 A 4.0 m 保留 ---
    mk('syn_chain', [
        (20.0, 0.45, 0.9, 10.0, 0.0),   # A
        (22.0, 0.45, 0.8, 10.0, 0.0),   # B: 距 A 2.0 -> 被 A 抑制
        (24.0, 0.45, 0.7, 10.0, 0.0),   # C: 距 B 2.0 (本可被 B 抑制), 距 A 4.0 -> 保留
    ])
    # --- 并列分数: argsort()[::-1] 同分组内索引降序, cell 大者先当胜者 ---
    mk('syn_tie_high', [
        (20.0, 0.45, 0.9, 10.0, 0.0),
        (22.0, 0.45, 0.9, 10.0, 0.0),   # 同分 cell 更大 -> 先胜出, 抑制前者
        (40.0, 0.45, 0.5, 0.0, 0.0),
    ])
    mk('syn_tie_low', [
        (20.0, 0.45, 0.9, 0.1, 0.0),
        (20.0, 1.35, 0.9, 0.1, 0.0),    # 同分 cell 更大, 相距 0.9 <= r=1 -> 胜出并抑制前者
        (40.0, 0.45, 0.5, 0.0, 0.0),
    ])
    mk('syn_tie_apart', [
        (20.0, 0.45, 0.9, 0.1, 0.0),
        (40.0, 0.45, 0.9, 0.1, 0.0),    # 同分相距 20 m: 两者都留, cell 大者在前
        (60.0, 0.45, 0.5, 0.0, 0.0),
    ])
    # --- 空集 / 阈值边界 / 范围边界 ---
    mk('syn_empty', [])
    mk('syn_score_edge', [
        (20.0, 0.45, 0.2, 0.0, 0.0),    # 恰好 0.2: 判据是 >, 不保留
        (40.0, 0.45, 0.21, 0.0, 0.0),   # 保留
    ])
    # 范围边界 (闭区间): x=200.0 由格 99 reg=1.0 表达 -> 保留; x=200.5 越界 -> 不保留
    mk('syn_range_edge', [
        (200.0, 0.45, 0.9, 0.0, 0.0),   # x 恰为上限 200 (闭区间) -> 保留
        (199.0, 20.0, 0.5, 0.0, 0.0),   # y=20.0 恰为上限 (格 39, reg 1.0) -> 保留
        (199.0, -20.0, 0.5, 0.0, 0.0),  # y=-20.0 恰为下限 (格 0, reg 0) -> 保留
        (200.5, 3.45, 0.5, 0.0, 0.0),   # x=200.5 越界 -> 不保留
        (197.0, 20.5, 0.5, 0.0, 0.0),   # y=20.5 越界 -> 不保留
    ])
    # --- 截断: 45 个互不抑制 (间隔 4 m), post_max 40 -> 只留前 40 (分数递减) ---
    mk('syn_post_max', [(8.0 + 4.0 * i, 0.45 if i % 2 == 0 else 3.45, 0.9 - 0.005 * i, 0.0, 0.0)
                        for i in range(45)])
    return cases


def logits_from_cands(cands, H, W, x_step=2.0, y_step=1.0, x_min=0.0, y_min=-20.0, fill=-10.0):
    """候选 → logits (5,H,W). 每候选独占一格: w=floor((x-x_min)/x_step), h=floor((y-y_min)/y_step).

    闭区间上界 (x=200, y=20) 由边缘格的 reg 偏移 (>0.5) 表达, 故格索引 clamp 到最后一格;
    越界值 (x=200.5) 同样落边缘格, 解码后由范围掩膜剔除.
    """
    lg = np.full((5, H, W), fill, dtype=np.float32)
    for (x, y, s, vx, vy) in cands:
        w = min(int(np.floor((x - x_min) / x_step)), W - 1)
        h = min(int(np.floor((y - y_min) / y_step)), H - 1)
        if not (0 <= w < W and 0 <= h < H):
            raise ValueError(f'cand out of grid: {(x, y)} -> {(h, w)}')
        if lg[0, h, w] != fill:
            raise ValueError(f'cell ({h},{w}) reused')
        lg[0, h, w] = logit(s)
        lg[1, h, w] = (x - x_min) / x_step - w
        lg[2, h, w] = (y - y_min) / y_step - h
        lg[3, h, w] = vx
        lg[4, h, w] = vy
    return lg


def export_ellipse(w, model, real_logits, stats):
    """ellipse golden: 合成用例 + 真实帧 logits (真实帧的 logits 来自整网导出)."""
    E = ellipse_cfg(model)
    common = ['hm 1', 'score_thres 0.2', f'post_max {E["post_max_size"]}',
              'x_step 2', 'y_step 1', 'x_min 0', 'y_min -20',
              'limit_min 0 -20', 'limit_max 200 20',
              f'ell_thresh {E["thresh"]:.9g}', f'ell_len {E["ellipse_length"]:.9g}',
              f'ell_wid {E["ellipse_width"]:.9g}', f'ell_min_speed {E["min_speed"]:.9g}',
              f'ell_fallback_r {E["fallback_radius"]:.9g}']
    for name, H, W, cands in synth_ellipse_cases():
        lg = logits_from_cands(cands, H, W)
        dets = ellipse_ref(lg, model)
        meta = meta_common('decode_nms_ellipse', name, [[1, 5, H, W]], [1, 1, dets.shape[0], 5],
                           common + ['synth 1', f'n_cands {len(cands)}'])
        ex.run_op_case(w, 'decode_nms_ellipse', name, meta,
                       {'in.bin': lg, 'out.bin': dets_body(dets)})
        stats['decode_nms_ellipse'] += 1
    for frame, lg in real_logits:
        dets = ellipse_ref(lg, model)
        meta = meta_common('decode_nms_ellipse', f'real_{frame}', [[1, 5, lg.shape[1], lg.shape[2]]],
                           [1, 1, dets.shape[0], 5], common + [f'frame {frame}'])
        ex.run_op_case(w, 'decode_nms_ellipse', f'real_{frame}', meta,
                       {'in.bin': lg, 'out.bin': dets_body(dets)})
        stats['decode_nms_ellipse'] += 1


# ---------------------------------------------------------------- 整网权重包

def export_net_weights(w, model, stats):
    """整网权重包: 所有折叠权重拼成一个 f32 数组, meta 记录每段偏移/长度与层参数."""
    segs = []
    meta = ['# nn_com 整网权重包 (msrv2_pp64_ch2d_veltrunk_gt548_normal, BN 已折叠)', 'dtype f32']

    def add(name, *arrays):
        off = sum(s[1] for s in segs)
        data = flat_f32(*arrays)
        segs.append((name, data.size, off, data))
        meta.append(f'seg {name} {off} {data.size}')

    # VFE: 折叠 Linear (32,12) + b(32)
    W, b = ex.fold_linear_bn(model.vfe.pfn_layers[0].linear, model.vfe.pfn_layers[0].norm)
    add('vfe_w', W)
    add('vfe_b', b)
    # attention: 12 块, 顺序同 API.md §5.1 attention w.bin
    a = model.backbone_3d
    for nm, t in (('wqkv', a.attn.in_proj_weight), ('bqkv', a.attn.in_proj_bias),
                  ('wout', a.attn.out_proj.weight), ('bout', a.attn.out_proj.bias),
                  ('ln1w', a.norm1.weight), ('ln1b', a.norm1.bias),
                  ('wff1', a.ffn[0].weight), ('bff1', a.ffn[0].bias),
                  ('wff2', a.ffn[2].weight), ('bff2', a.ffn[2].bias),
                  ('ln2w', a.norm2.weight), ('ln2b', a.norm2.bias)):
        add('attn_' + nm, t.detach())
    # backbone + head: 按 conv_layer_cases 的枚举顺序 (即整网算子表顺序)
    convs = ex.conv_layer_cases(model, None)
    for ly in convs:
        conv = ly['conv']
        if ly['bn'] is not None:
            Wc, bc = ex.fold_conv_bn(conv, ly['bn'])
        else:
            Wc = conv.weight.detach().contiguous()
            bc = conv.bias.detach() if conv.bias is not None else torch.zeros(conv.out_channels, device=Wc.device)
        add(f'{ly["name"]}_w', Wc)
        add(f'{ly["name"]}_b', bc)
    # deblocks: deblock0 (k=1) 按 1x1 conv2d 导出, 权重 (Cin,Cout,1,1)->(Cout,Cin,1,1)
    for ly in ex.deconv_layer_cases(model):
        conv = ly['conv']
        Wc, bc = ex.fold_deconv_bn(conv, ly['bn'])
        k = int(conv.kernel_size[0])
        if k == 1:
            Wc = Wc.permute(1, 0, 2, 3).contiguous()
        add(f'{ly["name"]}_w', Wc)
        add(f'{ly["name"]}_b', bc)
    # 层几何: 名字 类型 k s prepad pad relu cin cout hin win
    meta.append('# layer <name> <kind> <k> <s> <prepad> <pad> <relu> <cin> <cout> <hin> <win>')
    for ly in convs:
        conv = ly['conv']
        meta.append('layer %s conv2d %d %d %d %d %d %d %d %d %d' % (
            ly['name'], int(conv.kernel_size[0]), int(conv.stride[0]), ly['prepad'], ly['pad'],
            1 if ly['relu'] else 0, int(conv.in_channels), int(conv.out_channels),
            0, 0))   # hin/win 由 C 侧按上游推导, 这里留 0
    for ly in ex.deconv_layer_cases(model):
        conv = ly['conv']
        k = int(conv.kernel_size[0])
        kind = 'conv2d' if k == 1 else 'convtranspose2d'
        meta.append('layer %s %s %d %d %d %d %d %d %d %d %d' % (
            ly['name'], kind, k, k if k > 1 else 1, 0, 0, 1 if ly['relu'] else 0,
            int(conv.in_channels), int(conv.out_channels), 0, 0))
    # VFE / attention / decode 几何
    meta.append('vfe_cin %d' % int(W.shape[1]))
    meta.append('vfe_cout %d' % int(W.shape[0]))
    meta.append('attn_d %d' % int(a.attn.embed_dim))
    meta.append('attn_f %d' % int(a.ffn[0].out_features))
    meta.append('attn_ln_eps %.9g' % float(a.norm1.eps))
    E = ellipse_cfg(model)
    head = model.dense_head
    meta.append('dec_hm 1')
    meta.append('dec_score_thres %.9g' % float(head.model_cfg.get('SCORE_THRESHOLD', 0.1)))
    meta.append('dec_post_max %d' % E['post_max_size'])
    meta.append('dec_x_step %.9g' % float(head.voxel_size[0] * head.out_size_factor))
    meta.append('dec_y_step %.9g' % float(head.voxel_size[1] * head.out_size_factor))
    meta.append('dec_x_min %.9g' % float(head.point_cloud_range[0]))
    meta.append('dec_y_min %.9g' % float(head.point_cloud_range[1]))
    pcr = head.model_cfg.get('POST_CENTER_LIMIT_RANGE', head.point_cloud_range)
    meta.append('dec_limit_min %.9g %.9g' % (float(pcr[0]), float(pcr[1])))
    meta.append('dec_limit_max %.9g %.9g' % (float(pcr[3]), float(pcr[4])))
    meta.append('ell_thresh %.9g' % E['thresh'])
    meta.append('ell_len %.9g' % E['ellipse_length'])
    meta.append('ell_wid %.9g' % E['ellipse_width'])
    meta.append('ell_min_speed %.9g' % E['min_speed'])
    meta.append('ell_fallback_r %.9g' % E['fallback_radius'])
    blob = np.concatenate([s[3] for s in segs])
    w.write_f32('net/weights.bin', blob)
    w.write_meta('net/weights.meta', meta)
    stats['net_weights'] = 1
    return segs


# ---------------------------------------------------------------- 整网帧

# 关键节点: (节点名, caps 键)
NET_NODES = [
    ('vfe_out', 'vfe.out:pillar_features'),
    ('attn_out', 'attn.out:pillar_features'),
    ('scatter', 'scatter.out:spatial_features'),
    ('blk0', 'b0.r5.out'),     # 每个 block 最后一个 ReLU
    ('blk1', 'b1.r17.out'),
    ('blk2', 'b2.r17.out'),
    ('deblock0', 'db0.r.out'),
    ('deblock1', 'db1.r.out'),
    ('deblock2', 'db2.r.out'),
    ('concat', 'backbone2d.out:spatial_features_2d'),
    ('head_shared', 'sh.r.out'),
    ('head_trunk', 'tr.r.out'),
    ('hm', 'hm.out'),
    ('reg', 'reg.out'),
    ('vel', 'vel.out'),
]


def caps_get(caps, key):
    """caps 键 'a.b' 或 'mod:key'."""
    if ':' in key:
        k, field = key.split(':', 1)
        return caps[k][field]
    return caps[key]


def block_last_relu_keys(model):
    """每个 block 最后一个 ReLU 的 caps 键 (b{i}.r{j}.out)."""
    keys = []
    for i, blk in enumerate(model.backbone_2d.blocks):
        last = None
        for j, mod in enumerate(blk):
            if isinstance(mod, torch.nn.ReLU):
                last = f'b{i}.r{j}.out'
        keys.append(last)
    return keys


def export_net_frame(w, frame, split, model, caps, pred, pts6, stats, real_logits):
    """一帧: 点云输入 + 关键节点参考 (拼成一个 f32 + 偏移表) + ellipse 检测框."""
    keys = block_last_relu_keys(model)
    nodes = []
    for name, key in NET_NODES:
        if name in ('blk0', 'blk1', 'blk2'):
            key = keys[int(name[3])]
        t = caps_get(caps, key)
        nodes.append((name, np_(t).astype(np.float32)))
    # logits: hm(1) reg_dx reg_dy vel_vx vel_vy → (5,H,W), 与 decode 用例同布局
    hm, reg, vel = caps['hm.out'], caps['reg.out'], caps['vel.out']
    logits = np.stack([np_(hm)[0, 0], np_(reg)[0, 0], np_(reg)[0, 1],
                       np_(vel)[0, 0], np_(vel)[0, 1]]).astype(np.float32)
    real_logits.append((frame, logits))
    # 检测框: pred 是 model() 的返回 (已走 predict→velocity_ellipse)
    dets = np.concatenate([np_(pred['pred_xyvxvy']), np_(pred['pred_scores'])[:, None]], axis=1) \
        if pred is not None else np.zeros((0, 5), np.float32)
    dets = np.ascontiguousarray(dets, dtype=np.float32)

    meta = ['# nn_com 整网帧参考', f'case {frame}', 'dtype f32', f'frame {frame}', f'split {split}',
            f'n_pts {pts6.shape[0]}', f'tol_abs {FP_ATOL:.9g}', f'tol_rel {FP_RTOL:.9g}',
            '# node <name> <offset_elems> <c> <h> <w>']
    arrs = []
    off = 0
    for name, a in nodes:
        if a.ndim == 2:          # (M,C) 柱特征 → {c=C, h=M, w=1}
            c, h, wd = a.shape[1], a.shape[0], 1
        else:
            _, c, h, wd = a.shape
        meta.append('node %s %d %d %d %d' % (name, off, c, h, wd))
        arrs.append(a.reshape(-1))
        off += a.size
    meta.append('node logits %d %d %d %d' % (off, 5, logits.shape[1], logits.shape[2]))
    arrs.append(logits.reshape(-1))
    off += logits.size
    meta.append('shape_out 1 1 %d 5' % dets.shape[0])
    meta.append('n_dets %d' % dets.shape[0])
    w.write_f32(f'net/frame_{frame}.pts.bin', np.ascontiguousarray(pts6, dtype=np.float32))
    w.write_f32(f'net/frame_{frame}.ref.bin', np.concatenate(arrs))
    w.write_meta(f'net/frame_{frame}.meta', meta)
    w.write_raw(f'net/frame_{frame}.det.bin', dets_body(dets))
    stats['net_frames'] += 1
    return logits


# ---------------------------------------------------------------- 合成边界帧

def synth_net_frames():
    """合成边界点云 (N,6): 空帧 / 单 pillar / 全在范围外 / 超容量. 列: x y z dopx dopy rcs."""
    cases = {}
    cases['syn_empty'] = np.zeros((0, 6), dtype=np.float32)
    one = np.array([[10.5, 3.0, 0.0, 1.0, 2.0, 5.0]], dtype=np.float32)
    cases['syn_one_pillar'] = one
    out = np.array([[-5.0, 0.0, 0.0, 0, 0, 0], [250.0, 0.0, 0.0, 0, 0, 0],
                    [10.0, 30.0, 0.0, 0, 0, 0], [10.0, 0.0, 20.0, 0, 0, 0]], dtype=np.float32)
    cases['syn_all_outside'] = out
    # 柱数超过 NNC_MAX_PILLARS=3096: 每点独占一格, 80x200=16000 格足够
    rng = np.random.default_rng(20261207)
    n = 3300
    xs = (np.arange(n) % 200).astype(np.float32) + 0.5
    ys = (np.arange(n) // 200).astype(np.float32) * 0.5 - 20.0 + 0.25
    pts = np.zeros((n, 6), dtype=np.float32)
    pts[:, 0] = xs
    pts[:, 1] = ys
    pts[:, 2] = 0.0
    pts[:, 3] = rng.standard_normal(n).astype(np.float32)
    pts[:, 4] = rng.standard_normal(n).astype(np.float32)
    pts[:, 5] = (rng.standard_normal(n) * 5).astype(np.float32)
    cases['syn_over_capacity'] = pts
    # 单柱 16 点满 (每柱前 16 点) + 同格多余点丢弃
    dense = np.zeros((20, 6), dtype=np.float32)
    dense[:, 0] = 10.1 + np.arange(20) * 0.01
    dense[:, 1] = 1.0
    dense[:, 2] = np.linspace(-1.0, 1.0, 20)
    dense[:, 3] = np.arange(20, dtype=np.float32)
    dense[:, 4] = -np.arange(20, dtype=np.float32)
    dense[:, 5] = np.full(20, 3.0, np.float32)
    cases['syn_one_pillar_20pts'] = dense
    return cases


def forward_pts(model, pts):
    """合成点云 → 体素化 (spconv PointToVoxel, 与 dataloader 同路径) → 整网前向."""
    from pcdet.utils import common_utils
    mask = common_utils.mask_points_by_range(pts, ex.PC_RANGE)
    pts_masked = np.ascontiguousarray(pts[mask])
    voxelizer = forward_pts.voxelizer
    voxels, coords, num = voxelizer(torch.from_numpy(pts_masked).float())
    voxels = np.array(voxels.numpy(), dtype=np.float32, copy=True)
    coords = np.array(coords.numpy(), dtype=np.int32, copy=True)
    num = np.array(num.numpy(), dtype=np.int32, copy=True)
    return pts_masked, voxels, coords, num


# ---------------------------------------------------------------- main

def main(argv=None):
    import time
    from collections import defaultdict

    ap = argparse.ArgumentParser(description='nn_com 第 4 步 golden 导出 (ellipse + 整网)')
    ap.add_argument('--cfg', default='experiments/MC_DATASET/YAML/msrv2_pp64_ch2d_veltrunk_gt548_normal.yaml')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-path', default=ex.DEFAULT_DATA_PATH)
    ap.add_argument('--out', default='tracker/nn_com/golden')
    ap.add_argument('--cases', default='tracker/nn_com/verify/cases_net.txt')
    ap.add_argument('--no-synth', action='store_true', help='跳过合成边界帧')
    args = ap.parse_args(argv)

    t0 = time.time()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    from pcdet.config import cfg, cfg_from_yaml_file
    cfg_from_yaml_file(str(ROOT / args.cfg), cfg)
    nms_type = str(cfg.MODEL.DENSE_HEAD.NMS_CONFIG.NMS_TYPE)
    if nms_type != 'velocity_ellipse':
        raise RuntimeError(f'cfg NMS_TYPE={nms_type}, 本脚本只对 velocity_ellipse 导出')

    print('[setup] dataset ...', flush=True)
    ds = ex.build_dataset(cfg, args.data_path)
    voxelizer = ex.make_voxelizer(cfg)
    forward_pts.voxelizer = voxelizer
    print('[setup] model ...', flush=True)
    model = ex.build_model(cfg, ds, ROOT / args.ckpt if not Path(args.ckpt).is_absolute() else Path(args.ckpt))
    if str(model.dense_head.model_cfg.NMS_CONFIG.NMS_TYPE) != 'velocity_ellipse':
        raise RuntimeError('model NMS_TYPE is not velocity_ellipse')

    out_dir = ROOT / args.out
    # 只清本脚本负责的两个目录 (重跑不留陈旧文件), 不动既有 301 用例
    import shutil
    for d in ('net', 'decode_nms_ellipse'):
        if (out_dir / d).exists():
            shutil.rmtree(out_dir / d)
    w = ex.GoldenWriter(out_dir, ROOT / args.cases)
    stats = defaultdict(int)
    real_logits = []
    rows = []

    # ---- 真实帧
    for split, frame in NET_FRAMES + NET_FRAMES_LEGACY:
        pts6, pts_masked, voxels, coords3, num = ex.prepare_frame(ds, voxelizer, frame)
        caps, pred = ex.forward_frame(model, voxels, coords3, num)
        lg = export_net_frame(w, frame, split, model, caps, pred, pts6, stats, real_logits)
        rows.append(f'frame {frame} {split} {pts6.shape[0]} {voxels.shape[0]}')
        print(f'[frame] {frame} ({split}) pts={pts6.shape[0]} pillars={voxels.shape[0]} '
              f'logits={lg.shape}', flush=True)
        del caps
    # ---- 合成边界帧
    if not args.no_synth:
        for name, pts in synth_net_frames().items():
            pts_masked, voxels, coords3, num = forward_pts(model, pts)
            caps, pred = ex.forward_frame(model, voxels, coords3, num)
            lg = export_net_frame(w, name, 'synth', model, caps, pred, pts, stats, real_logits)
            rows.append(f'frame {name} synth {pts.shape[0]} {voxels.shape[0]}')
            print(f'[synth] {name} pts={pts.shape[0]} masked={pts_masked.shape[0]} '
                  f'pillars={voxels.shape[0]}', flush=True)
            del caps

    # ---- 权重包 + ellipse 用例
    export_net_weights(w, model, stats)
    export_ellipse(w, model, real_logits, stats)
    # ellipse 用例登记进主 cases.txt 之外的独立清单, 由 nnc_test 统一跑
    with open(ROOT / 'tracker/nn_com/verify/cases_ellipse.txt', 'w', newline='\n') as f:
        f.write('# op <prefix>: velocity_ellipse 解码用例 (docs/API.md §5)\n')
        f.write('\n'.join(w.rows) + '\n')
    with open(ROOT / args.cases, 'w', newline='\n') as f:
        f.write('# 整网帧: <frame> <split> <n_pts> <n_pillars>; 文件 golden/net/frame_<frame>.*\n')
        f.write('\n'.join(rows) + '\n')

    print('\n===== summary =====')
    for k, v in sorted(stats.items()):
        print(f'{k:22s} {v}')
    print(f'logical bytes={w.logical/1024/1024:.2f} MB')
    print(f'elapsed: {time.time() - t0:.1f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
