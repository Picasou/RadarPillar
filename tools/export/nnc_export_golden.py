#!/usr/bin/env python3
"""nn_com golden 导出: 逐层抓取折叠单元 + spconv 稀疏标准答案.

职责: 固定 cudnn 确定性, 用 ckpt 在 GPU 上逐帧前向, 按 SPEC §7 分级把
折叠后的输入/输出/权重写成 C 侧契约 (docs/API.md §5) 的裸数据与扁平 .meta,
并生成 verify/cases.txt.

用法:
    /home/admin/anaconda3/bin/python tools/export/nnc_export_golden.py \
        --cfg experiments/MC_DATASET/YAML/msrv2_pp64_ch2d_veltrunk.yaml \
        --ckpt output/train_log/msr/.../best.pth \
        --out tracker/nn_com/golden
"""
import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('NUMBA_DISABLE_CUDA', '1')

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- 常量

# 548 数据集真实帧: (split, frame, 期望 pillar 数).
# 21 为 gt548_normal 全库最少 (training), 413 为全库最多 (training);
# 其余 14 帧按 testing 分裂 pillar 数分位选取, 覆盖 59..354.
DEFAULT_FRAMES = [
    ('training', '00061388', 21),
    ('testing', '00013714', 59),
    ('testing', '00047017', 103),
    ('testing', '00038245', 128),
    ('testing', '00009244', 143),
    ('testing', '00001356', 156),
    ('testing', '00001354', 166),
    ('testing', '00030387', 176),
    ('testing', '00019987', 189),
    ('testing', '00004178', 208),
    ('testing', '00059589', 227),
    ('testing', '00053201', 238),
    ('testing', '00051046', 249),
    ('testing', '00039549', 270),
    ('testing', '00024955', 354),
    ('training', '00008696', 413),
]

DEFAULT_DATA_PATH = '/mnt/d/DataSet/548/DataSet/train_548_dataset/gt548_normal'
DEFAULT_CKPT = ('output/train_log/msr/202611222331_rpillar_msrv2_pp64_ch2d_veltrunk_gt548_normal_'
                'msrv2_pp64_ch2d_veltrunk_gt548_normal/best.pth')

PC_RANGE = [0.0, -20.0, -10.0, 200.0, 20.0, 10.0]
VOXEL = [1.0, 0.5, 20.0]
GRID_X, GRID_Y = 200, 80
MAX_PTS_PILLAR = 16
MAX_VOXELS = 3096
POST_MAX = 40          # C 侧 NNC_MAX_DETS = 40
FP_ATOL = 1e-05
FP_RTOL = 1e-04

DENSE_OPS = ['pillarize', 'vfe', 'attention', 'scatter', 'conv2d', 'convtranspose2d',
             'concat', 'add', 'decode_nms']
SPARSE_OPS = ['sparse_build', 'sparse_subm', 'sparse_strided', 'sparse_to_dense',
              'sparse_from_dense', 'sparse_chain']


# ---------------------------------------------------------------- 写盘

class GoldenWriter:
    """golden 目录写入: f32 小端裸数据 + 内容哈希硬链接去重 + cases.txt."""

    def __init__(self, root: Path, cases_path: Path):
        self.root = root
        self.cases_path = cases_path
        self._by_hash = {}
        self.rows = []
        self.logical = 0
        self.dedup = 0
        root.mkdir(parents=True, exist_ok=True)

    def reset_op_dirs(self):
        for op in DENSE_OPS + SPARSE_OPS:
            d = self.root / op
            if d.exists():
                shutil.rmtree(d)
        if self.cases_path.exists():
            self.cases_path.unlink()
        self._by_hash.clear()
        self.rows.clear()
        self.logical = 0
        self.dedup = 0

    def _write_bytes(self, rel: str, data: bytes):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()
        h = hashlib.sha1(data).hexdigest()
        self.logical += len(data)
        first = self._by_hash.get(h)
        if first is not None and Path(first).exists():
            os.link(first, path)
            self.dedup += len(data)
        else:
            with open(path, 'wb') as f:
                f.write(data)
            self._by_hash[h] = str(path)

    def write_f32(self, rel: str, arr):
        a = np.ascontiguousarray(arr, dtype='<f4')
        self._write_bytes(rel, a.tobytes())
        return a.size

    def write_u16(self, rel: str, arr):
        a = np.ascontiguousarray(arr, dtype='<u2')
        self._write_bytes(rel, a.tobytes())

    def write_u32(self, rel: str, arr):
        a = np.ascontiguousarray(arr, dtype='<u4')
        self._write_bytes(rel, a.tobytes())

    def write_raw(self, rel: str, data: bytes):
        self._write_bytes(rel, data)

    def write_meta(self, rel: str, lines):
        text = '\n'.join(lines) + '\n'
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='\n') as f:
            f.write(text)

    def add_case(self, op: str, case: str):
        self.rows.append(f'{op} golden/{op}/{case}')

    def flush_cases(self):
        self.cases_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cases_path, 'w', newline='\n') as f:
            f.write('# op <prefix>: <prefix>.in.bin/.out.bin/.w.bin/.meta (docs/API.md §5)\n')
            f.write('\n'.join(self.rows) + '\n')


def meta_common(op, case, shape_in_groups, shape_out, tol_abs=FP_ATOL, tol_rel=FP_RTOL):
    lines = [f'op {op}', f'case {case}', 'dtype f32']
    for g in shape_in_groups:
        lines.append('shape_in ' + ' '.join(str(int(v)) for v in g))
    lines.append('shape_out ' + ' '.join(str(int(v)) for v in shape_out))
    lines.append(f'tol_abs {tol_abs:.9g}')
    lines.append(f'tol_rel {tol_rel:.9g}')
    return lines


def pillar_blob(m, payload_f32, coords_xy, counts, elem_bytes=None):
    """pillar blob: u32 m, u32 elemBytes, f32 payload[m][elem/4], u16 coord[m][2], u16 n[m]"""
    payload = np.ascontiguousarray(payload_f32, dtype='<f4')
    elem = elem_bytes if elem_bytes is not None else payload.size // max(m, 1) * 4
    coord = np.ascontiguousarray(coords_xy, dtype='<u2').reshape(-1, 2)
    cnt = np.ascontiguousarray(counts, dtype='<u2').reshape(-1)
    hdr = np.array([m, elem], dtype='<u4').tobytes()
    return hdr + payload.tobytes() + coord.tobytes() + cnt.tobytes()


# ---------------------------------------------------------------- 数据与模型

def build_dataset(cfg, data_path):
    from pcdet.datasets.msr.msr_dataset import MsrDataset
    import copy
    dc = copy.deepcopy(cfg.DATA_CONFIG)
    dc.DATA_PATH = data_path
    return MsrDataset(dataset_cfg=dc, class_names=cfg.CLASS_NAMES, training=False)


def make_voxelizer(cfg):
    from spconv.pytorch.utils import PointToVoxel
    dp = None
    for item in cfg.DATA_CONFIG.DATA_PROCESSOR:
        if item['NAME'] == 'transform_points_to_voxels':
            dp = item
            break
    max_vox = int(dp.MAX_NUMBER_OF_VOXELS['test'])
    return PointToVoxel(vsize_xyz=list(dp.VOXEL_SIZE), coors_range_xyz=list(cfg.DATA_CONFIG.POINT_CLOUD_RANGE),
                        num_point_features=6, max_num_voxels=max_vox,
                        max_num_points_per_voxel=int(dp.MAX_POINTS_PER_VOXEL),
                        device=torch.device('cpu:0'))


def prepare_frame(ds, voxelizer, frame):
    """一帧: get_radar → PFE 6 列 → 范围掩膜 → 体素化 (与 dataloader 同路径)."""
    from pcdet.utils import common_utils
    pts18 = ds.get_radar(frame)
    pts6, _ = ds.point_feature_encoder.absolute_coordinates_encoding(pts18)
    mask = common_utils.mask_points_by_range(pts6, ds.point_cloud_range)
    pts_masked = np.ascontiguousarray(pts6[mask])
    voxels, coords, num = voxelizer(torch.from_numpy(pts_masked).float())
    voxels = np.array(voxels.numpy(), dtype=np.float32, copy=True)
    coords = np.array(coords.numpy(), dtype=np.int32, copy=True)
    num = np.array(num.numpy(), dtype=np.int32, copy=True)
    return pts6, pts_masked, voxels, coords, num


def build_model(cfg, ds, ckpt):
    from pcdet.models import build_network
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=ds)
    state = torch.load(str(ckpt), map_location='cpu')
    sd = state['model_state'] if 'model_state' in state else state
    model.load_state_dict(sd)
    model.cuda().eval()
    return model


class Capture:
    """一次前向的 hook 抓取: 折叠单元输入 (ReLU 前) 与输出 (ReLU 后)."""

    def __init__(self, model):
        self.model = model
        self.caps = {}
        self.handles = []

    @staticmethod
    def _snap(obj):
        # 立即克隆: 下游模块(如 PillarAttention)会原地改写 batch_dict 里的张量,
        # 存引用会让 hook 记录在 forward 结束后变成下游的值 (vfe.out 实测被 attn 覆盖)。
        if torch.is_tensor(obj):
            return obj.detach().clone()
        if isinstance(obj, dict):
            return {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in obj.items()}
        return obj

    def _in(self, key):
        def f(mod, inp):
            self.caps[key] = self._snap(inp[0])
        return f

    def _out(self, key):
        def f(mod, inp, out):
            self.caps[key] = self._snap(out)
        return f

    def _dict_in(self, key):
        def f(mod, inp):
            self.caps[key] = self._snap(inp[0])
        return f

    def register(self):
        m = self.model
        self.handles.append(m.vfe.register_forward_hook(self._out('vfe.out')))
        self.handles.append(m.backbone_3d.register_forward_pre_hook(self._dict_in('attn.in')))
        self.handles.append(m.backbone_3d.register_forward_hook(self._out('attn.out')))
        self.handles.append(m.map_to_bev_module.register_forward_pre_hook(self._dict_in('scatter.in')))
        self.handles.append(m.map_to_bev_module.register_forward_hook(self._out('scatter.out')))
        self.handles.append(m.backbone_2d.register_forward_hook(self._out('backbone2d.out')))
        for i, blk in enumerate(m.backbone_2d.blocks):
            if isinstance(blk[0], torch.nn.ZeroPad2d):
                self.handles.append(blk[0].register_forward_pre_hook(self._in(f'b{i}.zp.in')))
            for j, mod in enumerate(blk):
                if isinstance(mod, torch.nn.Conv2d):
                    self.handles.append(mod.register_forward_pre_hook(self._in(f'b{i}.c{j}.in')))
                if isinstance(mod, torch.nn.ReLU):
                    self.handles.append(mod.register_forward_hook(self._out(f'b{i}.r{j}.out')))
        for i, dblk in enumerate(m.backbone_2d.deblocks):
            self.handles.append(dblk[0].register_forward_pre_hook(self._in(f'db{i}.c.in')))
            self.handles.append(dblk[0].register_forward_hook(self._out(f'db{i}.c.out')))
            self.handles.append(dblk[2].register_forward_hook(self._out(f'db{i}.r.out')))
        h = m.dense_head
        self.handles.append(h.shared_conv[0].register_forward_pre_hook(self._in('sh.c.in')))
        self.handles.append(h.shared_conv[0].register_forward_hook(self._out('sh.c.out')))
        self.handles.append(h.shared_conv[2].register_forward_hook(self._out('sh.r.out')))
        tk = h.tasks[0]
        self.handles.append(tk.trunk.conv.register_forward_pre_hook(self._in('tr.c.in')))
        self.handles.append(tk.trunk.conv.register_forward_hook(self._out('tr.c.out')))
        self.handles.append(tk.trunk.act.register_forward_hook(self._out('tr.r.out')))
        for nm in ('hm', 'reg', 'vel'):
            mod = getattr(tk, nm)
            self.handles.append(mod.register_forward_pre_hook(self._in(nm + '.in')))
            self.handles.append(mod.register_forward_hook(self._out(nm + '.out')))
        return self

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def forward_frame(model, voxels, coords, num):
    M = int(voxels.shape[0])
    coords4 = np.zeros((M, 4), dtype=np.int32)
    if M:
        coords4[:, 1:] = coords
    batch = {
        'batch_size': 1,
        'voxels': torch.from_numpy(np.ascontiguousarray(voxels)).cuda(),
        'voxel_num_points': torch.from_numpy(np.ascontiguousarray(num)).cuda(),
        'voxel_coords': torch.from_numpy(coords4).cuda(),
    }
    cap = Capture(model).register()
    try:
        with torch.no_grad():
            out = model(batch)
    finally:
        cap.remove()
    pred = out[0][0] if out and out[0] else None
    return cap.caps, pred


def np_(t):
    return t.detach().cpu().numpy()
# ---------------------------------------------------------------- BN 折叠

def fold_conv_bn(conv, bn):
    s = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    W = conv.weight.detach() * s[:, None, None, None]
    b = bn.bias.detach() - bn.running_mean.detach() * s
    if conv.bias is not None:
        b = b + conv.bias.detach() * s
    return W.contiguous(), b.contiguous()


def fold_deconv_bn(conv, bn):
    """ConvTranspose2d: 权重保持 PyTorch 原生 (Cin,Cout,K,K)."""
    s = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    W = conv.weight.detach() * s[None, :, None, None]
    b = bn.bias.detach() - bn.running_mean.detach() * s
    if conv.bias is not None:
        b = b + conv.bias.detach() * s
    return W.contiguous(), b.contiguous()


def fold_linear_bn(lin, bn):
    s = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    W = lin.weight.detach() * s[:, None]
    b = bn.bias.detach() - bn.running_mean.detach() * s
    if lin.bias is not None:
        b = b + lin.bias.detach() * s
    return W.contiguous(), b.contiguous()


def check_close(name, got, ref, atol=2e-4, rtol=2e-4):
    d = (got - ref).abs().max().item() if ref.numel() else 0.0
    lim = atol + rtol * (ref.abs().max().item() if ref.numel() else 0.0)
    if d > lim:
        raise RuntimeError(f'[fold-check] {name}: max_abs {d:.3e} > {lim:.3e}')
    return d


def conv_layer_cases(model, caps):
    """返回 backbone/head 的逐卷积层描述: (layer, conv, bn or None, in_key, out_key, prepad, pad)."""
    layers = []
    for i, blk in enumerate(model.backbone_2d.blocks):
        ci = 0
        for j, mod in enumerate(blk):
            if not isinstance(mod, torch.nn.Conv2d):
                continue
            bn = blk[j + 1] if isinstance(blk[j + 1], torch.nn.BatchNorm2d) else None
            rl = blk[j + 2] if (j + 2 < len(blk) and isinstance(blk[j + 2], torch.nn.ReLU)) else None
            stride = mod.stride[0]
            prepad = 1 if (stride == 2) else 0
            pad = mod.padding[0]
            in_key = f'b{i}.zp.in' if prepad else f'b{i}.c{j}.in'
            out_key = f'b{i}.r{j + 2}.out' if rl is not None else f'b{i}.c{j}.out'
            layers.append(dict(name=f'blk{i}_l{ci}', conv=mod, bn=bn, relu=rl is not None,
                               in_key=in_key, out_key=out_key, prepad=prepad, pad=pad))
            ci += 1
    h = model.dense_head
    layers.append(dict(name='head_shared', conv=h.shared_conv[0], bn=h.shared_conv[1], relu=True,
                       in_key='sh.c.in', out_key='sh.r.out', prepad=0, pad=1))
    layers.append(dict(name='head_trunk', conv=h.tasks[0].trunk.conv.conv, bn=h.tasks[0].trunk.norm,
                       relu=True, in_key='tr.c.in', out_key='tr.r.out', prepad=0, pad=1))
    for nm in ('hm', 'reg', 'vel'):
        layers.append(dict(name='head_' + nm, conv=getattr(h.tasks[0], nm), bn=None, relu=False,
                           in_key=nm + '.in', out_key=nm + '.out', prepad=0, pad=0))
    return layers


def deconv_layer_cases(model):
    out = []
    for i, dblk in enumerate(model.backbone_2d.deblocks):
        conv, bn, rl = dblk[0], dblk[1], dblk[2]
        out.append(dict(name=f'deblock{i}', conv=conv, bn=bn, relu=isinstance(rl, torch.nn.ReLU),
                        in_key=f'db{i}.c.in', out_key=f'db{i}.r.out'))
    return out


# ---------------------------------------------------------------- 稠密算子导出

def run_op_case(w, op, case, meta_lines, files):
    for suffix, payload in files.items():
        if isinstance(payload, bytes):
            w.write_raw(f'{op}/{case}.{suffix}', payload)
        elif payload.dtype == np.uint16:
            w.write_u16(f'{op}/{case}.{suffix}', payload)
        elif payload.dtype == np.uint32:
            w.write_u32(f'{op}/{case}.{suffix}', payload)
        else:
            w.write_f32(f'{op}/{case}.{suffix}', payload)
    w.write_meta(f'{op}/{case}.meta', meta_lines)
    w.add_case(op, case)


def export_pillarize(w, frame, split, pts6, voxels, coords3, num, stats):
    m = int(voxels.shape[0])
    xi = coords3[:, 2].astype(np.int64) if m else np.zeros(0, np.int64)
    yi = coords3[:, 1].astype(np.int64) if m else np.zeros(0, np.int64)

    # 独立参考: 半开区间 + 首现序 + 每柱前 16 点 (nnc_pillarize 语义)
    x, y, z = pts6[:, 0], pts6[:, 1], pts6[:, 2]
    keep = (x >= PC_RANGE[0]) & (x < PC_RANGE[3]) & (y >= PC_RANGE[1]) & (y < PC_RANGE[4]) \
        & (z >= PC_RANGE[2]) & (z < PC_RANGE[5])
    sub = np.nonzero(keep)[0]
    gx = np.floor((x[keep] - PC_RANGE[0]) / VOXEL[0]).astype(np.int64)
    gy = np.floor((y[keep] - PC_RANGE[1]) / VOXEL[1]).astype(np.int64)
    ok = (gx >= 0) & (gx < GRID_X) & (gy >= 0) & (gy < GRID_Y)
    sub, gx, gy = sub[ok], gx[ok], gy[ok]
    key = gy * GRID_X + gx
    uniq, first_idx, inv = np.unique(key, return_index=True, return_inverse=True)
    order = np.argsort(first_idx, kind='stable')
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    vid = rank[inv]
    mm = int(uniq.size)
    idxs = [[] for _ in range(mm)]
    for p, v in zip(sub.tolist(), vid.tolist()):
        if len(idxs[v]) < MAX_PTS_PILLAR:
            idxs[v].append(p)
    counts = np.array([len(v) for v in idxs], dtype=np.int64)
    payload = np.zeros((mm, MAX_PTS_PILLAR, 6), dtype=np.float32)
    for i, lst in enumerate(idxs):
        if lst:
            payload[i, :len(lst)] = pts6[lst]
    cxy = np.stack([gx[first_idx][order], gy[first_idx][order]], axis=1).astype(np.uint16) \
        if mm else np.zeros((0, 2), np.uint16)

    # 自检: 与 torch/spconv 逐柱一致 (集合 + 内容)
    if m:
        d_t = {}
        for i in range(m):
            d_t[(int(xi[i]), int(yi[i]))] = (int(num[i]), voxels[i, :int(num[i])])
        mine_set = {(int(a), int(b)) for a, b in cxy.tolist()}
        if d_t.keys() != mine_set:
            print('[dbg] frame', frame, 'm', m, 'mm', mm, 'npts', len(pts6))
            print('[dbg] torch-only', sorted(set(d_t.keys()) - mine_set)[:10])
            print('[dbg] mine-only', sorted(mine_set - set(d_t.keys()))[:10])
            print('[dbg] torch coords head', coords3[:5].tolist())
            print('[dbg] nan/inf in pts6:', int((~np.isfinite(pts6)).sum()))
            from collections import Counter
            keys_ = [(int(a), int(b)) for a, b in zip(xi.tolist(), yi.tolist())]
            dup = [k for k, c in Counter(keys_).items() if c > 1]
            print('[dbg] dup cells', dup)
            for i in range(m):
                if (int(xi[i]), int(yi[i])) in dup:
                    print('[dbg]   voxel', i, 'coord', coords3[i].tolist(), 'num', int(num[i]),
                          'feat0', voxels[i, 0].tolist())
            sel = np.nonzero((pts6[:, 0] >= 76) & (pts6[:, 0] < 78) & (pts6[:, 1] >= 12) & (pts6[:, 1] < 13))[0]
            for i in sel.tolist():
                print('[dbg]   pt', i, pts6[i].tolist())
            print('[dbg] len mine_set', len(mine_set), 'len d_t', len(d_t),
                  'len set(d_t)', len(set(d_t.keys())))
            print('[dbg] mine sorted', sorted(mine_set))
            print('[dbg] torch sorted', sorted(set(d_t.keys())))
            print('[dbg] gx/gy kept counts', len(gx), 'order', len(order), 'uniq', uniq.size)
            assert False, 'pillarize cell set mismatch'
        for i in range(mm):
            kk = (int(cxy[i, 0]), int(cxy[i, 1]))
            n_t, vv = d_t[kk]
            assert int(counts[i]) == min(n_t, MAX_PTS_PILLAR), f'pillarize count mismatch {kk}'
            assert np.array_equal(payload[i, :int(counts[i])], vv[:int(counts[i])]), 'pillarize points mismatch'

    blob = pillar_blob(mm, payload.reshape(mm, MAX_PTS_PILLAR * 6), cxy, counts.astype(np.uint16))
    n = int(pts6.shape[0])
    meta = meta_common('pillarize', f'real_{frame}', [[1, 6, n, 1]], [1, 1, mm, 19])
    meta += ['voxel 1 0.5 20', 'pc_range 0 -20 -10 200 20 10',
             'max_pts 16', 'max_voxels 3096', 'grid 200 80',
             'order first_occ', f'frame {frame}', f'split {split}', f'n_pillars {mm}']
    files = {'in.bin': pts6, 'out.bin': blob,
             'voxels.bin': voxels, 'coords.bin': coords3.astype(np.uint16),
             'num.bin': num.astype(np.uint16)}
    run_op_case(w, 'pillarize', f'real_{frame}', meta, files)
    stats['pillarize'] += 1


def export_vfe(w, frame, split, model, caps, voxels, coords3, num, wfold, stats):
    m = int(voxels.shape[0])
    vfe_raw = caps['vfe.out']['pillar_features']
    out = np_(vfe_raw).reshape(m, 32).astype(np.float32)
    cxy = np.stack([coords3[:, 2], coords3[:, 1]], axis=1).astype(np.uint16) if m else np.zeros((0, 2), np.uint16)
    blob = pillar_blob(m, voxels.reshape(m, MAX_PTS_PILLAR * 6), cxy, num.astype(np.uint16))

    # 自检: 折叠 linear+BN+ReLU+max == torch 输出
    W, b = wfold
    pts = torch.from_numpy(voxels).cuda()
    nn = torch.from_numpy(num.astype(np.int64)).cuda()
    feats = vfe_features_torch(pts, coords3, nn)
    y = torch.relu(torch.einsum('mkc,oc->mko', feats, W) + b).amax(dim=1)
    check_close('vfe', y, vfe_raw.reshape(m, 32))

    meta = meta_common('vfe', f'real_{frame}', [[1, 6, m, 16]], [1, 32, m, 1])
    meta += ['bn_eps 0.001', 'pad_rows 0', 'relu 1', 'max_include_pad 1',
             'feat_order x y z dop_x_gnd dop_y_gnd rcs cluster_x cluster_y cluster_z center_x center_y center_z',
             f'frame {frame}', f'split {split}']
    wbytes = np.concatenate([np_(W).reshape(-1), np_(b)]).astype(np.float32)
    files = {'in.bin': blob, 'out.bin': out, 'w.bin': wbytes,
             'voxels.bin': voxels, 'coords.bin': coords3.astype(np.uint16), 'num.bin': num.astype(np.uint16)}
    run_op_case(w, 'vfe', f'real_{frame}', meta, files)
    stats['vfe'] += 1


def vfe_features_torch(voxels, coords3, num):
    """torch 语义的 12 维特征: [voxels6, cluster3, center3] * mask."""
    dev = voxels.device
    m, t, _ = voxels.shape
    n = num.to(voxels.dtype)
    pts = voxels[:, :, :3]
    mean = pts.sum(dim=1, keepdim=True) / n.view(-1, 1, 1).clamp(min=1)
    cluster = pts - mean
    xi = torch.from_numpy(coords3[:, 2].astype(np.int64)).to(dev) if m else torch.zeros(0, dtype=torch.long, device=dev)
    yi = torch.from_numpy(coords3[:, 1].astype(np.int64)).to(dev) if m else torch.zeros(0, dtype=torch.long, device=dev)
    zi = torch.from_numpy(coords3[:, 0].astype(np.int64)).to(dev) if m else torch.zeros(0, dtype=torch.long, device=dev)
    cx = (xi.to(voxels.dtype) * VOXEL[0] + (VOXEL[0] / 2 + PC_RANGE[0])).view(-1, 1, 1)
    cy = (yi.to(voxels.dtype) * VOXEL[1] + (VOXEL[1] / 2 + PC_RANGE[1])).view(-1, 1, 1)
    cz = (zi.to(voxels.dtype) * VOXEL[2] + (VOXEL[2] / 2 + PC_RANGE[2])).view(-1, 1, 1)
    center = torch.cat([voxels[:, :, 0:1] - cx, voxels[:, :, 1:2] - cy, voxels[:, :, 2:3] - cz], dim=2)
    feats = torch.cat([voxels, cluster, center], dim=2)
    ar = torch.arange(t, device=dev).view(1, t, 1)
    mask = (ar < num.view(-1, 1, 1)).to(voxels.dtype)
    return feats * mask


def export_attention(w, frame, split, model, caps, stats):
    a_in = np_(caps['attn.in']['pillar_features']).astype(np.float32)
    a_out = np_(caps['attn.out']['pillar_features']).astype(np.float32)
    m, d = a_in.shape
    mha = model.backbone_3d.attn
    ffn = model.backbone_3d.ffn
    ln1, ln2 = model.backbone_3d.norm1, model.backbone_3d.norm2
    wparts = [np_(mha.in_proj_weight), np_(mha.in_proj_bias),
              np_(mha.out_proj.weight), np_(mha.out_proj.bias),
              np_(ln1.weight), np_(ln1.bias),
              np_(ffn[0].weight), np_(ffn[0].bias),
              np_(ffn[2].weight), np_(ffn[2].bias),
              np_(ln2.weight), np_(ln2.bias)]
    wbytes = np.concatenate([p.reshape(-1) for p in wparts]).astype(np.float32)

    # 自检: 手工单头注意力
    x = caps['attn.in']['pillar_features']
    Wq, Wk, Wv = mha.in_proj_weight.chunk(3, dim=0)
    bq, bk, bv = mha.in_proj_bias.chunk(3, dim=0)
    q = x @ Wq.t() + bq
    k = x @ Wk.t() + bk
    v = x @ Wv.t() + bv
    att = torch.softmax((q @ k.t()) / (d ** 0.5), dim=1)
    o = att @ v @ mha.out_proj.weight.t() + mha.out_proj.bias
    x1 = torch.nn.functional.layer_norm(x + o, (d,), ln1.weight, ln1.bias, ln1.eps)
    f = ffn[2](torch.nn.functional.gelu(ffn[0](x1)))
    y = torch.nn.functional.layer_norm(x1 + f, (d,), ln2.weight, ln2.bias, ln2.eps)
    check_close('attention', y, caps['attn.out']['pillar_features'])

    meta = meta_common('attention', f'real_{frame}', [[1, d, m, 1]], [1, d, m, 1])
    meta += [f'ffn {ffn[0].out_features}', 'heads 1', 'ln_eps 1e-05',
             'w_order wqkv bqkv wout bout ln1w ln1b wff1 bff1 wff2 bff2 ln2w ln2b',
             f'frame {frame}', f'split {split}']
    run_op_case(w, 'attention', f'real_{frame}', meta,
                {'in.bin': a_in, 'out.bin': a_out, 'w.bin': wbytes})
    stats['attention'] += 1


def export_scatter(w, frame, split, caps, stats):
    feat = np_(caps['scatter.in']['pillar_features']).astype(np.float32)
    coords = np_(caps['scatter.in']['voxel_coords']).astype(np.int64)
    m, c = feat.shape
    cxy = np.stack([coords[:, 3], coords[:, 2]], axis=1) if m else np.zeros((0, 2), np.int64)
    cnt = np.zeros(m, dtype=np.uint16)
    blob = pillar_blob(m, feat.reshape(m, c), cxy.astype(np.uint16), cnt)
    dense = np_(caps['scatter.out']['spatial_features']).reshape(c, GRID_Y, GRID_X).astype(np.float32)

    # 自检: 非零只在柱位置
    got = np.zeros((c, GRID_Y, GRID_X), dtype=np.float32)
    for i in range(m):
        got[:, cxy[i, 1], cxy[i, 0]] = feat[i]
    assert np.array_equal(got, dense), 'scatter mismatch'

    meta = meta_common('scatter', f'real_{frame}', [[1, c, m, 1]], [1, c, GRID_Y, GRID_X])
    meta += ['grid 80 200', f'frame {frame}', f'split {split}', f'n_pillars {m}']
    run_op_case(w, 'scatter', f'real_{frame}', meta,
                {'in.bin': blob, 'out.bin': dense, 'coords.bin': cxy.astype(np.uint16)})
    stats['scatter'] += 1
# ---------------------------------------------------------------- 卷积类导出

def conv_shape(h, w, k, s, pad):
    return (h + 2 * pad - k) // s + 1, (w + 2 * pad - k) // s + 1


def export_conv_layers(w, model, caps, frame, split, stats):
    for ly in conv_layer_cases(model, caps):
        conv = ly['conv']
        if ly['bn'] is not None:
            W, b = fold_conv_bn(conv, ly['bn'])
            eps = float(ly['bn'].eps)
        else:
            W = conv.weight.detach().contiguous()
            b = conv.bias.detach() if conv.bias is not None else torch.zeros(conv.out_channels, device=W.device)
            eps = 0.0
        k = int(conv.kernel_size[0])
        s = int(conv.stride[0])
        pad = ly['prepad'] + ly['pad']
        x = caps[ly['in_key']]
        y_ref = caps[ly['out_key']]
        with torch.no_grad():
            y = F.conv2d(x, W, b, stride=s, padding=pad)
            if ly['relu']:
                y = torch.relu(y)
        check_close(ly['name'], y, y_ref)
        cin, cout = int(conv.in_channels), int(conv.out_channels)
        xi = np_(x).reshape(cin, x.shape[2], x.shape[3]).astype(np.float32)
        yo = np_(y_ref).reshape(cout, y_ref.shape[2], y_ref.shape[3]).astype(np.float32)
        wb = np.concatenate([np_(W).reshape(-1), np_(b).reshape(-1)]).astype(np.float32)
        meta = meta_common('conv2d', f'real_{ly["name"]}_{frame}',
                           [[1, cin, xi.shape[1], xi.shape[2]]], [1, cout, yo.shape[1], yo.shape[2]])
        meta += [f'k {k}', f's {s}', f'prepad {ly["prepad"]}', f'pad {ly["pad"]}',
                 f'relu {1 if ly["relu"] else 0}', f'bn_eps {eps:.9g}',
                 f'layer {ly["name"]}', f'frame {frame}', f'split {split}']
        run_op_case(w, 'conv2d', f'real_{ly["name"]}_{frame}', meta,
                    {'in.bin': xi, 'out.bin': yo, 'w.bin': wb})
        stats['conv2d'] += 1


def export_deconv_layers(w, model, caps, frame, split, stats):
    for ly in deconv_layer_cases(model):
        conv = ly['conv']
        W, b = fold_deconv_bn(conv, ly['bn'])
        k = int(conv.kernel_size[0])
        x = caps[ly['in_key']]
        y_ref = caps[ly['out_key']]
        with torch.no_grad():
            y = F.conv_transpose2d(x, W, b, stride=k)
            if ly['relu']:
                y = torch.relu(y)
        check_close(ly['name'], y, y_ref)
        cin, cout = int(conv.in_channels), int(conv.out_channels)
        xi = np_(x).reshape(cin, x.shape[2], x.shape[3]).astype(np.float32)
        yo = np_(y_ref).reshape(cout, y_ref.shape[2], y_ref.shape[3]).astype(np.float32)
        if k == 1:
            # deblock0: ConvTranspose2d(k=1,s=1) 等价 1x1 卷积 (spec 5.1)，按 conv2d 导出
            Wc = W.permute(1, 0, 2, 3).contiguous()
            wb = np.concatenate([np_(Wc).reshape(-1), np_(b).reshape(-1)]).astype(np.float32)
            meta = meta_common('conv2d', f'real_{ly["name"]}_{frame}',
                               [[1, cin, xi.shape[1], xi.shape[2]]], [1, cout, yo.shape[1], yo.shape[2]])
            meta += ['k 1', 's 1', 'prepad 0', 'pad 0', f'relu {1 if ly["relu"] else 0}',
                     f'bn_eps {float(ly["bn"].eps):.9g}', f'layer {ly["name"]}',
                     f'frame {frame}', f'split {split}', 'deconv_k1 1']
            run_op_case(w, 'conv2d', f'real_{ly["name"]}_{frame}', meta,
                        {'in.bin': xi, 'out.bin': yo, 'w.bin': wb})
            stats['conv2d'] += 1
            continue
        wb = np.concatenate([np_(W).reshape(-1), np_(b).reshape(-1)]).astype(np.float32)
        meta = meta_common('convtranspose2d', f'real_{ly["name"]}_{frame}',
                           [[1, cin, xi.shape[1], xi.shape[2]]], [1, cout, yo.shape[1], yo.shape[2]])
        meta += [f'k {k}', f's {k}', 'prepad 0', 'pad 0', f'relu {1 if ly["relu"] else 0}',
                 f'bn_eps {float(ly["bn"].eps):.9g}', f'layer {ly["name"]}',
                 f'frame {frame}', f'split {split}']
        run_op_case(w, 'convtranspose2d', f'real_{ly["name"]}_{frame}', meta,
                    {'in.bin': xi, 'out.bin': yo, 'w.bin': wb})
        stats['convtranspose2d'] += 1


# ---------------------------------------------------------------- 合成用例

def synth_conv2d(w, seed, stats):
    cases = [
        (8, 16, 8, 8, 1, 1, 0, 1, True),
        (16, 8, 16, 16, 1, 1, 0, 1, False),
        (8, 8, 8, 16, 3, 1, 0, 1, True),
        (16, 32, 16, 40, 3, 1, 0, 1, True),
        (32, 16, 16, 40, 3, 2, 1, 0, True),
        (8, 8, 8, 8, 3, 2, 1, 0, True),
        (32, 8, 8, 8, 3, 1, 0, 1, False),
        (32, 32, 40, 40, 1, 1, 0, 0, False),
        (16, 16, 40, 16, 3, 2, 1, 0, True),
        (8, 16, 40, 16, 3, 1, 0, 1, True),
        (8, 32, 16, 8, 1, 1, 0, 0, True),
        (32, 32, 40, 40, 3, 2, 1, 0, True),
        (16, 16, 40, 40, 3, 1, 0, 1, True),
        (8, 32, 16, 16, 3, 2, 1, 0, False),
    ]
    for i, (cin, cout, h, wd, k, s, prepad, pad, has_bias) in enumerate(cases):
        rng = np.random.default_rng(seed + i)
        Wt = rng.standard_normal((cout, cin, k, k)).astype(np.float32)
        bt = (rng.standard_normal(cout) * 0.1).astype(np.float32) if has_bias else np.zeros(cout, np.float32)
        x = rng.standard_normal((cin, h, wd)).astype(np.float32)
        pad_all = prepad + pad
        y = F.conv2d(torch.from_numpy(x[None]).cuda(), torch.from_numpy(Wt).cuda(),
                     torch.from_numpy(bt).cuda(), stride=s, padding=pad_all)
        y = torch.relu(y) if True else y
        y = np_(y)[0]
        ho, wo = conv_shape(h, wd, k, s, pad_all)
        case = f'syn_{i:02d}_k{k}s{s}_c{cin}x{cout}_h{h}w{wd}'
        meta = meta_common('conv2d', case, [[1, cin, h, wd]], [1, cout, ho, wo])
        meta += [f'k {k}', f's {s}', f'prepad {prepad}', f'pad {pad}', 'relu 1',
                 'bn_eps 0', f'seed {seed + i}', 'synth 1']
        wb = np.concatenate([Wt.reshape(-1), bt]).astype(np.float32)
        run_op_case(w, 'conv2d', case, meta, {'in.bin': x, 'out.bin': y, 'w.bin': wb})
        stats['conv2d'] += 1


def synth_convtranspose(w, seed, stats):
    cases = []
    for k in (2, 4):
        for i in range(7):
            cin = (8, 16, 32, 16, 8, 32, 16)[i]
            cout = (16, 8, 16, 32, 8, 16, 32)[i]
            h = (8, 16, 40, 8, 16, 40, 24)[i]
            wd = (16, 8, 8, 40, 40, 16, 24)[i]
            cases.append((cin, cout, h, wd, k, i % 3 != 0))
    for i, (cin, cout, h, wd, k, has_bias) in enumerate(cases):
        rng = np.random.default_rng(seed + 100 + i)
        Wt = (rng.standard_normal((cin, cout, k, k)) * 0.15).astype(np.float32)
        bt = (rng.standard_normal(cout) * 0.1).astype(np.float32) if has_bias else np.zeros(cout, np.float32)
        x = rng.standard_normal((cin, h, wd)).astype(np.float32)
        y = F.conv_transpose2d(torch.from_numpy(x[None]).cuda(), torch.from_numpy(Wt).cuda(),
                               torch.from_numpy(bt).cuda(), stride=k)
        y = torch.relu(y)
        y = np_(y)[0]
        case = f'syn_k{k}_c{cin}x{cout}_h{h}w{wd}_{i:02d}'
        meta = meta_common('convtranspose2d', case, [[1, cin, h, wd]], [1, cout, h * k, wd * k])
        meta += [f'k {k}', f's {k}', 'prepad 0', 'pad 0', 'relu 1', 'bn_eps 0',
                 f'seed {seed + 100 + i}', 'synth 1']
        wb = np.concatenate([Wt.reshape(-1), bt]).astype(np.float32)
        run_op_case(w, 'convtranspose2d', case, meta, {'in.bin': x, 'out.bin': y, 'w.bin': wb})
        stats['convtranspose2d'] += 1


def synth_concat(w, seed, stats):
    shapes = [(8, 8, 8, 2), (16, 16, 8, 3), (32, 40, 16, 2), (8, 16, 40, 4),
              (16, 8, 40, 2), (32, 8, 8, 3), (8, 40, 8, 2), (16, 40, 40, 3),
              (32, 16, 40, 2), (8, 8, 16, 4), (16, 16, 16, 2), (32, 40, 8, 3),
              (8, 40, 16, 2), (16, 8, 8, 4)]
    for i, (c, h, wd, nin) in enumerate(shapes):
        rng = np.random.default_rng(seed + 200 + i)
        ins = [rng.standard_normal((c, h, wd)).astype(np.float32) for _ in range(nin)]
        out = np.concatenate(ins, axis=0)
        case = f'syn_{i:02d}_c{c}_h{h}w{wd}_n{nin}'
        meta = meta_common('concat', case, [[1, c, h, wd]] * nin, [1, c * nin, h, wd])
        meta += [f'n_in {nin}', f'seed {seed + 200 + i}', 'synth 1']
        run_op_case(w, 'concat', case, meta,
                    {'in.bin': np.stack(ins, axis=0).reshape(-1), 'out.bin': out})
        stats['concat'] += 1


def synth_add(w, seed, stats):
    shapes = [(8, 8, 8), (16, 16, 8), (32, 40, 16), (8, 16, 40), (16, 8, 40),
              (32, 8, 8), (8, 40, 8), (16, 40, 40), (32, 16, 40), (8, 8, 16),
              (16, 16, 16), (32, 40, 8), (8, 40, 16), (16, 8, 8)]
    for i, (c, h, wd) in enumerate(shapes):
        rng = np.random.default_rng(seed + 300 + i)
        a = rng.standard_normal((c, h, wd)).astype(np.float32)
        b = rng.standard_normal((c, h, wd)).astype(np.float32)
        case = f'syn_{i:02d}_c{c}_h{h}w{wd}'
        meta = meta_common('add', case, [[1, c, h, wd], [1, c, h, wd]], [1, c, h, wd])
        meta += [f'seed {seed + 300 + i}', 'synth 1']
        run_op_case(w, 'add', case, meta,
                    {'in.bin': np.stack([a, b], axis=0).reshape(-1), 'out.bin': a + b})
        stats['add'] += 1


def synth_attention(w, model, seed, stats):
    mha = model.backbone_3d.attn
    ffn = model.backbone_3d.ffn
    ln1, ln2 = model.backbone_3d.norm1, model.backbone_3d.norm2
    wparts = [np_(mha.in_proj_weight), np_(mha.in_proj_bias),
              np_(mha.out_proj.weight), np_(mha.out_proj.bias),
              np_(ln1.weight), np_(ln1.bias),
              np_(ffn[0].weight), np_(ffn[0].bias),
              np_(ffn[2].weight), np_(ffn[2].bias),
              np_(ln2.weight), np_(ln2.bias)]
    wbytes = np.concatenate([p.reshape(-1) for p in wparts]).astype(np.float32)
    Wq, Wk, Wv = mha.in_proj_weight.chunk(3, dim=0)
    bq, bk, bv = mha.in_proj_bias.chunk(3, dim=0)
    cases = [(1, 32), (2, 32)]
    for i, (m, d) in enumerate(cases):
        rng = np.random.default_rng(seed + 400 + i)
        x = torch.from_numpy(rng.standard_normal((m, d)).astype(np.float32)).cuda()
        q = x @ Wq.t() + bq
        k = x @ Wk.t() + bk
        v = x @ Wv.t() + bv
        att = torch.softmax((q @ k.t()) / (d ** 0.5), dim=1)
        o = att @ v @ mha.out_proj.weight.t() + mha.out_proj.bias
        x1 = torch.nn.functional.layer_norm(x + o, (d,), ln1.weight, ln1.bias, ln1.eps)
        f = ffn[2](torch.nn.functional.gelu(ffn[0](x1)))
        y = torch.nn.functional.layer_norm(x1 + f, (d,), ln2.weight, ln2.bias, ln2.eps)
        case = f'syn_m{m}_d{d}'
        meta = meta_common('attention', case, [[1, d, m, 1]], [1, d, m, 1])
        meta += ['ffn 32', 'heads 1', 'ln_eps 1e-05', f'seed {seed + 400 + i}', 'synth 1']
        meta += ['w_order wqkv bqkv wout bout ln1w ln1b wff1 bff1 wff2 bff2 ln2w ln2b']
        run_op_case(w, 'attention', case, meta,
                    {'in.bin': np_(x), 'out.bin': np_(y), 'w.bin': wbytes})
        stats['attention'] += 1


def synth_pillarize(w, seed, stats):
    cases = {}
    pts = np.zeros((5, 6), dtype=np.float32)
    pts[:, 0] = [-5.0, 250.0, 12.0, 199.9999, 0.0]
    pts[:, 1] = [0.0, 0.0, 0.0, 3.0, -20.0001]
    cases['syn_outside'] = pts  # 全部落在范围外
    pts = np.array([[10.5, 3.25, 0.0, -1.0, 0.5, 12.0]], dtype=np.float32)
    cases['syn_m1'] = pts
    b = np.array([
        [0.0, -20.0, 0.0, 1, 2, 3],
        [199.99999, 19.99999, 0.0, 4, 5, 6],
        [200.0, 0.0, 0.0, 7, 8, 9],
        [10.0, 20.0, 0.0, 10, 11, 12],
        [10.5, -19.75, 0.0, 13, 14, 15],
        [10.5, 0.0, 10.0, 16, 17, 18],
        [10.5, 0.0, -10.0, 19, 20, 21],
        [10.5, 0.0, 9.999, 22, 23, 24],
    ], dtype=np.float32)
    cases['syn_boundary'] = b
    dense = np.zeros((25, 6), dtype=np.float32)
    dense[:20, 0] = np.linspace(10.1, 10.9, 20)
    dense[:20, 1] = np.linspace(0.1, 0.4, 20)
    dense[:20, 2] = 0.0
    dense[:20, 3] = np.arange(20)
    dense[20:, 0] = [50.5, 60.5, 70.5, 80.5, 90.5]
    dense[20:, 1] = 1.0
    cases['syn_dense16'] = dense
    ext = np.array([[30.5, 1.0, 0.0, 100.0, -100.0, 100.0],
                    [31.5, 1.0, 0.0, -100.0, 100.0, -100.0]], dtype=np.float32)
    cases['syn_extreme'] = ext
    for name, pts in cases.items():
        # golden via 参考算法
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        keep = (x >= 0) & (x < 200) & (y >= -20) & (y < 20) & (z >= -10) & (z < 10)
        sub = np.nonzero(keep)[0]
        gx = np.floor(x[keep]).astype(np.int64)
        gy = np.floor((y[keep] + 20.0) / 0.5).astype(np.int64)
        ok = (gx >= 0) & (gx < GRID_X) & (gy >= 0) & (gy < GRID_Y)
        sub, gx, gy = sub[ok], gx[ok], gy[ok]
        key = gy * GRID_X + gx
        uniq, first_idx, inv = np.unique(key, return_index=True, return_inverse=True)
        order = np.argsort(first_idx, kind='stable')
        rank = np.empty_like(order); rank[order] = np.arange(order.size)
        vid = rank[inv]
        mm = int(uniq.size)
        idxs = [[] for _ in range(mm)]
        for p, v in zip(sub.tolist(), vid.tolist()):
            if len(idxs[v]) < MAX_PTS_PILLAR:
                idxs[v].append(p)
        counts = np.array([len(v) for v in idxs], dtype=np.int64)
        pl = np.zeros((mm, MAX_PTS_PILLAR, 6), dtype=np.float32)
        for i, lst in enumerate(idxs):
            if lst:
                pl[i, :len(lst)] = pts[lst]
        cxy = np.stack([gx[first_idx][order], gy[first_idx][order]], axis=1).astype(np.uint16) \
            if mm else np.zeros((0, 2), np.uint16)
        blob = pillar_blob(mm, pl.reshape(mm, MAX_PTS_PILLAR * 6), cxy, counts.astype(np.uint16),
                           elem_bytes=MAX_PTS_PILLAR * 6 * 4)
        tol = -1.0 if name == 'syn_extreme' else FP_ATOL
        meta = meta_common('pillarize', name, [[1, 6, pts.shape[0], 1]], [1, 1, mm, 19], tol_abs=tol)
        meta += ['voxel 1 0.5 20', 'pc_range 0 -20 -10 200 20 10', 'max_pts 16', 'max_voxels 3096',
                 'grid 200 80', 'order first_occ', 'synth 1']
        run_op_case(w, 'pillarize', name, meta, {'in.bin': pts, 'out.bin': blob})
        stats['pillarize'] += 1


def synth_vfe(w, model, seed, stats):
    rng = np.random.default_rng(seed + 500)
    specs = [
        ('syn_n1', np.array([[0, 0], [0, 1], [1, 0]], np.int32), np.array([1, 7, 16], np.int32)),
        ('syn_zero', np.array([[10, 5], [20, 6]], np.int32), np.array([16, 5], np.int32)),
        ('syn_extreme', np.array([[30, 7]], np.int32), np.array([16], np.int32)),
    ]
    for name, cells, cnt in specs:
        m = cells.shape[0]
        vox = np.zeros((m, MAX_PTS_PILLAR, 6), dtype=np.float32)
        for i in range(m):
            n = int(cnt[i])
            vox[i, :n] = rng.standard_normal((n, 6)).astype(np.float32)
        if name == 'syn_zero':
            vox[...] = 0.0
        if name == 'syn_extreme':
            vox[...] = rng.choice([-100.0, 100.0], size=vox.shape).astype(np.float32)
        coords3 = np.stack([np.zeros(m, np.int32), cells[:, 1], cells[:, 0]], axis=1)
        with torch.no_grad():
            out = model.vfe({'voxels': torch.from_numpy(vox).cuda(),
                             'voxel_num_points': torch.from_numpy(cnt.astype(np.int64)).cuda(),
                             'voxel_coords': torch.from_numpy(
                                 np.pad(coords3, ((0, 0), (1, 0))).astype(np.int32)).cuda()})
        outp = np_(out['pillar_features']).reshape(m, 32).astype(np.float32)
        blob = pillar_blob(m, vox.reshape(m, MAX_PTS_PILLAR * 6),
                           cells.astype(np.uint16), cnt.astype(np.uint16))
        lin = model.vfe.pfn_layers[0].linear
        bn = model.vfe.pfn_layers[0].norm
        W, b = fold_linear_bn(lin, bn)
        wb = np.concatenate([np_(W).reshape(-1), np_(b)]).astype(np.float32)
        tol = -1.0 if name == 'syn_extreme' else FP_ATOL
        meta = meta_common('vfe', name, [[1, 6, m, 16]], [1, 32, m, 1], tol_abs=tol)
        meta += ['bn_eps 0.001', 'pad_rows 0', 'relu 1', 'max_include_pad 1', 'synth 1']
        meta += ['feat_order x y z dop_x_gnd dop_y_gnd rcs cluster_x cluster_y cluster_z center_x center_y center_z']
        run_op_case(w, 'vfe', name, meta, {'in.bin': blob, 'out.bin': outp, 'w.bin': wb})
        stats['vfe'] += 1


def synth_scatter(w, seed, stats):
    rng = np.random.default_rng(seed + 600)
    c, h, wd = 8, 8, 16
    cells = np.array([[0, 0], [1, 7], [5, 3], [15, 7], [9, 3]], dtype=np.int64)
    m = cells.shape[0]
    feat = rng.standard_normal((m, c)).astype(np.float32)
    dense = np.zeros((c, h, wd), dtype=np.float32)
    for i in range(m):
        dense[:, cells[i, 1], cells[i, 0]] = feat[i]
    blob = pillar_blob(m, feat, cells.astype(np.uint16), np.zeros(m, np.uint16))
    meta = meta_common('scatter', 'syn_grid', [[1, c, m, 1]], [1, c, h, wd])
    meta += [f'grid {h} {wd}', 'synth 1', f'seed {seed + 600}']
    run_op_case(w, 'scatter', 'syn_grid', meta, {'in.bin': blob, 'out.bin': dense})
    stats['scatter'] += 1
# ---------------------------------------------------------------- decode / concat / add

def decode_ref(logits, score_thres=0.2, nms_thres=1.3, wx=1.0, wy=1.0, post_max=POST_MAX,
               x_step=2.0, y_step=1.0, x_min=0.0, y_min=-20.0, lim=(0.0, -20.0, 200.0, 20.0)):
    """nnc_decode_nms 语义的 numpy 参考: 分数降序 + 同分 cell 升序."""
    c, h, w = logits.shape
    hw = h * w
    hm = logits[0].reshape(-1).astype(np.float64)
    reg = logits[1:3].reshape(2, -1).astype(np.float64)
    vel = logits[3:5].reshape(2, -1).astype(np.float64)
    score = 1.0 / (1.0 + np.exp(-hm))
    xx = (np.arange(hw) % w + reg[0]) * x_step + x_min
    yy = (np.arange(hw) // w + reg[1]) * y_step + y_min
    mask = (score > score_thres) & (xx >= lim[0]) & (xx <= lim[2]) & (yy >= lim[1]) & (yy <= lim[3])
    cell = np.nonzero(mask)[0]
    if cell.size == 0:
        return np.zeros((0, 5), dtype=np.float32)
    sc = score[cell]
    order = np.lexsort((cell, -sc))
    order = cell[order]  # 全局 cell 序, 按 (-score, cell)
    suppressed = np.zeros(cell.size, dtype=bool)
    pos = {int(c): i for i, c in enumerate(cell.tolist())}
    out = []
    for c in order.tolist():
        i = pos[int(c)]
        if suppressed[i]:
            continue
        xs = xx[c]
        ys = yy[c]
        out.append([xs, ys, vel[0, c], vel[1, c], score[c]])
        if len(out) >= post_max:
            break
        for c2 in order.tolist():
            j = pos[int(c2)]
            if suppressed[j] or c2 == c:
                continue
            dist = wx * (xs - xx[c2]) ** 2 + wy * (ys - yy[c2]) ** 2
            if dist <= nms_thres:
                suppressed[j] = True
    return np.asarray(out, dtype=np.float32)


def export_decode(w, model, frame, split, caps, stats):
    hm, reg, vel = caps['hm.out'], caps['reg.out'], caps['vel.out']
    logits = np.stack([np_(hm)[0, 0], np_(reg)[0, 0], np_(reg)[0, 1],
                       np_(vel)[0, 0], np_(vel)[0, 1]]).astype(np.float32)
    out = decode_ref(logits)
    old = model.dense_head.model_cfg.NMS_CONFIG.NMS_POST_MAXSIZE
    model.dense_head.model_cfg.NMS_CONFIG.NMS_POST_MAXSIZE = POST_MAX
    try:
        preds = model.dense_head.predict([{'hm': hm, 'reg': reg, 'vel': vel}], {})
    finally:
        model.dense_head.model_cfg.NMS_CONFIG.NMS_POST_MAXSIZE = old
    t = np.concatenate([np_(preds[0]['pred_xyvxvy']),
                        np_(preds[0]['pred_scores'])[:, None]], axis=1).astype(np.float32)
    if t.shape != out.shape:
        raise RuntimeError(f'[decode] {frame}: torch {t.shape} vs ref {out.shape}')
    if out.size:
        d = np.abs(t - out)
        lim = FP_ATOL + FP_RTOL * np.abs(out)
        if (d > lim).any():
            raise RuntimeError(f'[decode] {frame}: torch/ref mismatch max {d.max():.3e}')
    body = np.array([out.shape[0]], dtype='<u4').tobytes() + np.ascontiguousarray(out, '<f4').tobytes()
    meta = meta_common('decode_nms', f'real_{frame}', [[1, 5, logits.shape[1], logits.shape[2]]],
                       [1, 1, out.shape[0], 5])
    meta += ['hm 1', 'score_thres 0.2', 'nms_thres 1.3', 'nms_wx 1', 'nms_wy 1',
             f'post_max {POST_MAX}', 'x_step 2', 'y_step 1', 'x_min 0', 'y_min -20',
             'limit_min 0 -20', 'limit_max 200 20', f'frame {frame}', f'split {split}']
    run_op_case(w, 'decode_nms', f'real_{frame}', meta, {'in.bin': logits, 'out.bin': body})
    stats['decode_nms'] += 1


def synth_decode(w, model, seed, stats):
    h, wd = 40, 100
    rng = np.random.default_rng(seed + 700)
    cases = {}
    cases['syn_none'] = np.full((5, h, wd), -10.0, dtype=np.float32)
    logits = np.full((5, h, wd), -10.0, dtype=np.float32)
    for (yy, xx) in ((10, 20), (10, 21), (30, 80), (5, 5)):
        logits[0, yy, xx] = 3.0
    logits[1, 10, 20] = 0.1
    logits[2, 10, 20] = -0.2
    logits[3, 10, 20] = 1.5
    logits[4, 10, 20] = -1.5
    cases['syn_peaks'] = logits
    cases['syn_rand'] = (rng.standard_normal((5, h, wd)) * 2.0).astype(np.float32)
    for name, lg in cases.items():
        out = decode_ref(lg)
        body = np.array([out.shape[0]], dtype='<u4').tobytes() + np.ascontiguousarray(out, '<f4').tobytes()
        meta = meta_common('decode_nms', name, [[1, 5, h, wd]], [1, 1, out.shape[0], 5])
        meta += ['hm 1', 'score_thres 0.2', 'nms_thres 1.3', 'nms_wx 1', 'nms_wy 1',
                 f'post_max {POST_MAX}', 'x_step 2', 'y_step 1', 'x_min 0', 'y_min -20',
                 'limit_min 0 -20', 'limit_max 200 20', 'synth 1', f'seed {seed + 700}']
        run_op_case(w, 'decode_nms', name, meta, {'in.bin': lg, 'out.bin': body})
        stats['decode_nms'] += 1


def export_concat_real(w, frame, split, caps, stats):
    ins = [caps['db0.r.out'], caps['db1.r.out'], caps['db2.r.out']]
    arrs = [np_(t)[0].astype(np.float32) for t in ins]
    out = np_(caps['backbone2d.out']['spatial_features_2d'])[0].astype(np.float32)
    cat = np.concatenate(arrs, axis=0)
    if not np.array_equal(cat, out):
        raise RuntimeError(f'[concat] {frame}: torch cat mismatch')
    c, h, wd = arrs[0].shape
    meta = meta_common('concat', f'real_{frame}', [[1, c, h, wd]] * len(arrs),
                       [1, c * len(arrs), h, wd])
    meta += [f'n_in {len(arrs)}', f'frame {frame}', f'split {split}']
    run_op_case(w, 'concat', f'real_{frame}', meta,
                {'in.bin': np.stack(arrs, axis=0).reshape(-1), 'out.bin': out})
    stats['concat'] += 1


def export_add_real(w, frame, split, caps, stats):
    a = caps['b0.r6.out']
    b = caps['b0.r9.out']
    out = a + b
    aa = np_(a)[0].astype(np.float32)
    bb = np_(b)[0].astype(np.float32)
    oo = np_(out)[0].astype(np.float32)
    c, h, wd = aa.shape
    meta = meta_common('add', f'real_{frame}', [[1, c, h, wd], [1, c, h, wd]], [1, c, h, wd])
    meta += [f'frame {frame}', f'split {split}']
    run_op_case(w, 'add', f'real_{frame}', meta,
                {'in.bin': np.stack([aa, bb], axis=0).reshape(-1), 'out.bin': oo})
    stats['add'] += 1


# ---------------------------------------------------------------- 稀疏

def coords_xy_from(coords3):
    return np.stack([coords3[:, 2], coords3[:, 1]], axis=1).astype(np.int64)


def build_pairs(coords_xy, H, W, stride=1, pad=1, k=3, subm=False):
    """定义式规则表: 输出行序按 (y*W+x) 升序, pair 指排序后行号."""
    cxy = np.asarray(coords_xy, dtype=np.int64)
    xi = cxy[:, 0]
    yi = cxy[:, 1]
    key = yi * W + xi
    order = np.argsort(key, kind='stable')
    if np.unique(key).size != key.size:
        raise ValueError('duplicate sparse coords')
    xin = xi[order]
    yin = yi[order]
    n = xin.size
    if subm:
        out_x = xin
        out_y = yin
        out_key = out_y * W + out_x
        Hout, Wout = H, W
    else:
        Hout = (H + 2 * pad - k) // stride + 1
        Wout = (W + 2 * pad - k) // stride + 1
    pairs = []
    counts = []
    for ky in range(k):
        for kx in range(k):
            ny = yin + pad - ky
            nx = xin + pad - kx
            if stride == 1:
                oy = ny
                ox = nx
                valid = np.ones(n, dtype=bool)
            else:
                valid = ((ny % stride) == 0) & ((nx % stride) == 0) & (ny >= 0) & (nx >= 0)
                oy = ny // stride
                ox = nx // stride
            valid &= (oy >= 0) & (oy < Hout) & (ox >= 0) & (ox < Wout)
            ii = np.nonzero(valid)[0]
            okey = oy[valid] * Wout + ox[valid]
            if subm:
                pos = np.searchsorted(out_key, okey)
                ok = (pos < out_key.size)
                pos = np.where(ok, pos, 0)
                ok &= (out_key[pos] == okey) if out_key.size else np.zeros(ok.shape, bool)
                ii = ii[ok]
                oi = pos[ok]
            else:
                oi = okey
            pairs.append(np.stack([ii, oi], axis=1).astype(np.int64) if ii.size else np.zeros((0, 2), np.int64))
            counts.append(int(ii.size))
    if subm:
        out_xy = np.stack([out_x, out_y], axis=1)
        all_keys = np.sort(out_key)
    else:
        akey = np.concatenate([p[:, 1] for p in pairs]) if pairs else np.zeros(0, np.int64)
        all_keys = np.unique(akey)
        for kv in range(k * k):
            p = pairs[kv]
            if p.size:
                p[:, 1] = np.searchsorted(all_keys, p[:, 1]).astype(np.int64)
        out_y = all_keys // Wout
        out_x = all_keys % Wout
        out_xy = np.stack([out_x, out_y], axis=1)
    return out_xy, out_key if subm else all_keys, pairs, np.array(counts, dtype=np.int64), (Hout, Wout)


def spconv_pairs_verify(coords_xy, H, W, stride):
    import spconv.pytorch.ops as spops
    from spconv.core import ConvAlgo
    cxy = np.asarray(coords_xy, dtype=np.int64)
    m = cxy.shape[0]
    idx = torch.zeros((m, 3), dtype=torch.int32)
    idx[:, 1] = torch.from_numpy(cxy[:, 1].astype(np.int32))
    idx[:, 2] = torch.from_numpy(cxy[:, 0].astype(np.int32))
    outids, ipairs, inum = spops.get_indice_pairs(
        idx.cuda(), 1, [H, W], ConvAlgo.Native, [3, 3], [stride, stride], [1, 1], [1, 1],
        [0, 0], False, False, -1)
    o = outids.cpu().numpy()
    p = ipairs.cpu().numpy()
    nn = inum.cpu().numpy() if torch.is_tensor(inum) else np.asarray(inum)
    sets = []
    for kv in range(9):
        cnt = int(nn[kv])
        s = set()
        for j in range(cnt):
            i_in = int(p[0, kv, j])
            i_out = int(p[1, kv, j])
            s.add((int(cxy[i_in, 1]), int(cxy[i_in, 0]), int(o[i_out, 1]), int(o[i_out, 2])))
        sets.append(s)
    return sets, o


def sparse_build_case(w, case, coords_xy, H, W, stride, subm, note, stats):
    out_xy, out_key, pairs, counts, (Hout, Wout) = build_pairs(coords_xy, H, W, stride, 1, 3, subm)
    in_xy = np.asarray(coords_xy, dtype=np.int64)
    in_fl = in_xy.astype(np.float32)
    out_fl = out_xy.astype(np.uint16)
    off = np.zeros(10, dtype=np.uint32)
    cat = []
    for kv in range(9):
        off[kv + 1] = off[kv] + pairs[kv].shape[0]
        cat.append(pairs[kv].astype(np.uint32))
    flat = np.concatenate(cat, axis=0) if cat else np.zeros((0, 2), np.uint32)
    meta = meta_common('sparse_build', case, [[1, 2, in_xy.shape[0], 1]],
                       [1, 2, out_xy.shape[0], 1])
    meta += [f'k 3', f'stride {stride}', 'pad 1', f'subm {1 if subm else 0}',
             f'grid {H} {W}', f'grid_out {Hout} {Wout}', 'coord_cols x y',
             'order sorted_yw', 'pair_layout kv_major_sorted',
             f'n_in {in_xy.shape[0]}', f'n_out {out_xy.shape[0]}', note]
    run_op_case(w, 'sparse_build', case, meta,
                {'in.bin': in_fl, 'out_coords.bin': out_fl,
                 'num_per_loc.bin': counts.astype(np.uint32),
                 'pairs.bin': flat, 'pair_off.bin': off})
    stats['sparse_build'] += 1
    return out_xy, counts


def spconv_conv(feats, coords_xy, W, b, H, Wg, stride, subm, relu=True):
    import spconv.pytorch as spconvp
    from spconv.core import ConvAlgo
    cin, cout = int(W.shape[1]), int(W.shape[0])
    cls = spconvp.SubMConv2d if subm else spconvp.SparseConv2d
    conv = cls(cin, cout, 3, stride=stride, padding=1, bias=False, algo=ConvAlgo.Native).cuda()
    with torch.no_grad():
        conv.weight.data.copy_(W.permute(0, 2, 3, 1).contiguous())
    m = coords_xy.shape[0]
    idx = torch.zeros((m, 3), dtype=torch.int32)
    idx[:, 1] = torch.from_numpy(coords_xy[:, 1].astype(np.int32))
    idx[:, 2] = torch.from_numpy(coords_xy[:, 0].astype(np.int32))
    tin = spconvp.SparseConvTensor(torch.from_numpy(np.ascontiguousarray(feats)).cuda(), idx.cuda(), [H, Wg], 1)
    tout = conv(tin)
    feat = tout.features.detach()
    if b is not None:
        feat = feat + b
    if relu:
        feat = torch.relu(feat)
    oc = tout.indices[:, 1:].cpu().numpy().astype(np.int64)  # (y,x)
    return feat.cpu().numpy().astype(np.float32), np.stack([oc[:, 1], oc[:, 0]], axis=1)


def export_sparse(w, model, sparse_frames, seed, stats):
    import spconv
    from spconv.core import ConvAlgo
    from spconv.pytorch import SparseConvTensor  # noqa: F401

    H, W = GRID_Y, GRID_X
    layers = [ly for ly in conv_layer_cases(model, None) if ly['name'].startswith('blk')]
    wmap = {}
    for ly in layers:
        conv = ly['conv']
        Wt, bt = fold_conv_bn(conv, ly['bn'])
        wmap[ly['name']] = (np_(Wt).astype(np.float32), np_(bt).astype(np.float32),
                            int(conv.stride[0]))

    # --- build cases: 真实 8 帧 (subm + strided) + 合成 ---
    for frame, afeat, coords3 in sparse_frames[:8]:
        cxy = coords_xy_from(coords3)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(cxy.shape[0])
        cxy_shuf = cxy[perm]
        srt = np.argsort(cxy_shuf[:, 1] * W + cxy_shuf[:, 0], kind='stable')
        cxy_sorted = cxy_shuf[srt]
        # 自检: 定义式 pair 与 spconv 一致 (非 subm)
        sets_sp, _ = spconv_pairs_verify(cxy_shuf, H, W, 1)
        out_xy, _, pairs, _, _ = build_pairs(cxy_shuf, H, W, 1, 1, 3, False)
        for kv in range(9):
            mine = {(int(cxy_sorted[i, 1]), int(cxy_sorted[i, 0]),
                     int(out_xy[j, 1]), int(out_xy[j, 0])) for i, j in pairs[kv].tolist()}
            if mine != sets_sp[kv]:
                raise RuntimeError(f'[sparse] stride1 build pair mismatch kv{kv} frame {frame}')
        sparse_build_case(w, f'real_s1_{frame}', cxy_shuf, H, W, 1, False, f'frame {frame}', stats)
        sets_sp2, _ = spconv_pairs_verify(cxy_shuf, H, W, 2)
        out_xy2, _, pairs2, _, _ = build_pairs(cxy_shuf, H, W, 2, 1, 3, False)
        for kv in range(9):
            mine = {(int(cxy_sorted[i, 1]), int(cxy_sorted[i, 0]),
                     int(out_xy2[j, 1]), int(out_xy2[j, 0])) for i, j in pairs2[kv].tolist()}
            if mine != sets_sp2[kv]:
                raise RuntimeError(f'[sparse] stride2 build pair mismatch kv{kv} frame {frame}')
        sparse_build_case(w, f'real_s2_{frame}', cxy_shuf, H, W, 2, False, f'frame {frame}', stats)
        sparse_build_case(w, f'real_subm_{frame}', cxy_shuf, H, W, 1, True,
                          f'frame {frame} subm_out_eq_in', stats)

    # --- 合成 build: M = 0/1/8/64/512/1024 + 密集边界 ---
    synth = [('syn_m0', np.zeros((0, 2), dtype=np.int64))]
    for m in (1, 8, 64, 512, 1024):
        rng = np.random.default_rng(seed + m)
        cells = rng.choice(H * W, size=m, replace=False)
        synth.append((f'syn_m{m}', np.stack([cells % W, cells // W], axis=1).astype(np.int64)))
    rng = np.random.default_rng(seed + 7)
    cells = rng.choice(H * W, size=2048, replace=False)
    synth.append(('syn_dense2048', np.stack([cells % W, cells // W], axis=1).astype(np.int64)))
    dense_all = np.stack(np.meshgrid(np.arange(W), np.arange(H)), axis=-1).reshape(-1, 2).astype(np.int64)
    synth.append(('syn_dense_full', dense_all))
    for name, cxy in synth:
        sparse_build_case(w, name + '_s1', cxy, H, W, 1, False, 'synth 1', stats)
        sparse_build_case(w, name + '_s2', cxy, H, W, 2, False, 'synth 1', stats)
        sparse_build_case(w, name + '_subm', cxy, H, W, 1, True, 'synth 1', stats)

    # --- 数值: subm / strided (真实 8 帧, 32->64 block0 L0 权重; raw 无 BN/ReLU) ---
    W0, b0, _ = wmap['blk0_l0']
    for frame, afeat, coords3 in sparse_frames[:8]:
        cxy = coords_xy_from(coords3)
        rng = np.random.default_rng(seed + 11)
        perm = rng.permutation(cxy.shape[0])
        cxy_s = cxy[perm]
        feat = np.ascontiguousarray(afeat[perm])
        out, oc = spconv_conv(feat, cxy_s, torch.from_numpy(W0).cuda(),
                              torch.from_numpy(b0).cuda(), H, W, 1, True)
        export_sparse_numeric(w, 'sparse_subm', f'real_{frame}', feat, cxy_s, out, oc,
                              W0, b0, 1, 1, f'frame {frame}', stats)
        out, oc = spconv_conv(feat, cxy_s, torch.from_numpy(W0).cuda(),
                              torch.from_numpy(b0).cuda(), H, W, 2, False)
        export_sparse_numeric(w, 'sparse_strided', f'real_{frame}', feat, cxy_s, out, oc,
                              W0, b0, 2, 0, f'frame {frame}', stats)
        # raw 版本: 原始 ckpt 权重, 无 bias 无 relu
        rawW = np_(model.backbone_2d.blocks[0][1].weight.detach()).astype(np.float32)
        zero_b = np.zeros(rawW.shape[0], np.float32)
        out, oc = spconv_conv(feat, cxy_s, torch.from_numpy(rawW).cuda(), None, H, W, 1, True, relu=False)
        export_sparse_numeric(w, 'sparse_subm', f'real_raw_{frame}', feat, cxy_s, out, oc,
                              rawW, zero_b, 1, 1, f'frame {frame} raw_conv', stats, relu=0)

    # --- 数值: 合成 M + 密集边界 ---
    synth_feat = []
    for m in (1, 8, 64, 512, 1024):
        rng = np.random.default_rng(seed + 900 + m)
        cells = rng.choice(H * W, size=m, replace=False)
        cxy = np.stack([cells % W, cells // W], axis=1).astype(np.int64)
        feat = rng.standard_normal((m, 32)).astype(np.float32)
        synth_feat.append((f'syn_m{m}', feat, cxy))
    rng = np.random.default_rng(seed + 950)
    cells = rng.choice(H * W, size=2048, replace=False)
    cxy = np.stack([cells % W, cells // W], axis=1).astype(np.int64)
    synth_feat.append(('syn_dense2048', rng.standard_normal((2048, 32)).astype(np.float32), cxy))
    for name, feat, cxy in synth_feat:
        out, oc = spconv_conv(feat, cxy, torch.from_numpy(W0).cuda(), torch.from_numpy(b0).cuda(),
                              H, W, 1, True)
        export_sparse_numeric(w, 'sparse_subm', name, feat, cxy, out, oc, W0, b0, 1, 1, 'synth 1', stats)
        out, oc = spconv_conv(feat, cxy, torch.from_numpy(W0).cuda(), torch.from_numpy(b0).cuda(),
                              H, W, 2, False)
        export_sparse_numeric(w, 'sparse_strided', name, feat, cxy, out, oc, W0, b0, 2, 0, 'synth 1', stats)

    # --- 稀疏 backbone 链: 2 帧 x 16 层 (与稠密 backbone 同形状) ---
    for frame, afeat, coords3 in sparse_frames[13:15]:
        cxy = coords_xy_from(coords3)
        feat = np.ascontiguousarray(afeat)
        for ly in layers:
            Wt, bt, stride = wmap[ly['name']]
            subm = (stride == 1)
            out, oc = spconv_conv(feat, cxy, torch.from_numpy(Wt).cuda(), torch.from_numpy(bt).cuda(),
                                  H, W, stride, subm)
            case = f'real_{frame}_{ly["name"]}'
            export_sparse_numeric(w, 'sparse_chain', case, feat, cxy, out, oc, Wt, bt, stride,
                                  1 if subm else 0, f'frame {frame} layer {ly["name"]}', stats)
            feat, cxy = out, oc

    # --- sparse_to_dense ---
    rng = np.random.default_rng(seed + 990)
    c, h, wd = 8, 8, 16
    cells = np.stack([rng.integers(0, wd, 6), rng.integers(0, h, 6)], axis=1)
    feat = rng.standard_normal((6, c)).astype(np.float32)
    dense = np.zeros((c, h, wd), np.float32)
    for i in range(6):
        dense[:, cells[i, 1], cells[i, 0]] = feat[i]
    meta = meta_common('sparse_to_dense', 'syn_grid', [[1, c, 6, 1]], [1, c, h, wd])
    meta += [f'grid {h} {wd}', 'out_mode dense', 'synth 1']
    run_op_case(w, 'sparse_to_dense', 'syn_grid', meta,
                {'in.bin': feat, 'out.bin': dense, 'coords.bin': cells.astype(np.uint16)})
    stats['sparse_to_dense'] += 1
    # 真实帧: 只存非零位置
    for frame, afeat, coords3 in sparse_frames[:2]:
        cxy = coords_xy_from(coords3)
        feat = np.ascontiguousarray(afeat)
        meta = meta_common('sparse_to_dense', f'real_{frame}', [[1, feat.shape[1], feat.shape[0], 1]],
                           [1, feat.shape[1], H, W])
        meta += [f'grid {H} {W}', 'out_mode sparse', f'frame {frame}']
        run_op_case(w, 'sparse_to_dense', f'real_{frame}', meta,
                    {'in.bin': feat, 'out.bin': feat, 'coords.bin': cxy.astype(np.uint16)})
        stats['sparse_to_dense'] += 1

    # --- sparse_from_dense ---
    c, h, wd = 8, 8, 16
    cells = np.stack([rng.integers(0, wd, 5), rng.integers(0, h, 5)], axis=1)
    dense = np.zeros((c, h, wd), np.float32)
    for i in range(5):
        dense[:, cells[i, 1], cells[i, 0]] = rng.standard_normal(c)
    gathered = np.stack([dense[:, y, x] for x, y in cells.tolist()], axis=0).astype(np.float32)
    meta = meta_common('sparse_from_dense', 'syn_grid', [[1, c, h, wd]], [1, c, len(cells), 1])
    meta += [f'grid {h} {wd}', 'active_from coords', 'synth 1']
    run_op_case(w, 'sparse_from_dense', 'syn_grid', meta,
                {'in.bin': dense, 'out.bin': gathered, 'coords.bin': cells.astype(np.uint16)})
    stats['sparse_from_dense'] += 1


def export_sparse_numeric(w, op, case, feat, cxy, out, oc, Wt, b, stride, subm, note, stats, relu=1):
    meta = meta_common(op, case, [[1, feat.shape[1], feat.shape[0], 1]], [1, out.shape[1], out.shape[0], 1])
    meta += ['k 3', f'stride {stride}', 'pad 1', f'subm {subm}', f'relu {relu}',
             f'grid {GRID_Y} {GRID_X}', 'coord_cols x y', 'order sorted_yw', note]
    wb = np.concatenate([Wt.reshape(-1), b.reshape(-1)]).astype(np.float32)
    run_op_case(w, op, case, meta,
                {'in.bin': feat, 'out.bin': out, 'w.bin': wb,
                 'coords.bin': cxy.astype(np.uint16), 'out_coords.bin': oc.astype(np.uint16)})
    stats[op] += 1
# ---------------------------------------------------------------- main

def main(argv=None):
    import argparse
    import time
    from collections import defaultdict

    ap = argparse.ArgumentParser(description='nn_com golden 导出')
    ap.add_argument('--cfg', default='experiments/MC_DATASET/YAML/msrv2_pp64_ch2d_veltrunk.yaml')
    ap.add_argument('--ckpt', default=DEFAULT_CKPT)
    ap.add_argument('--data-path', default=DEFAULT_DATA_PATH)
    ap.add_argument('--out', default='tracker/nn_com/golden')
    ap.add_argument('--cases', default='tracker/nn_com/verify/cases.txt')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--skip-sparse', action='store_true')
    ap.add_argument('--skip-synth', action='store_true')
    args = ap.parse_args(argv)

    t0 = time.time()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False

    from pcdet.config import cfg, cfg_from_yaml_file
    cfg_from_yaml_file(str(ROOT / args.cfg), cfg)

    print('[setup] dataset ...', flush=True)
    ds = build_dataset(cfg, args.data_path)
    voxelizer = make_voxelizer(cfg)
    print('[setup] model ...', flush=True)
    model = build_model(cfg, ds, ROOT / args.ckpt)
    frame_index = {it['point_cloud']['lidar_idx']: i for i, it in enumerate(ds.msr_infos)}

    out_dir = ROOT / args.out
    cases_path = ROOT / args.cases
    w = GoldenWriter(out_dir, cases_path)
    w.reset_op_dirs()
    stats = defaultdict(int)
    wfold = fold_linear_bn(model.vfe.pfn_layers[0].linear, model.vfe.pfn_layers[0].norm)
    wfold = (wfold[0], wfold[1])

    conv_frame = DEFAULT_FRAMES[-1][1]
    rich_frames = {DEFAULT_FRAMES[-2][1], DEFAULT_FRAMES[-1][1]}
    sparse_data = []

    for split, frame, expect in DEFAULT_FRAMES:
        pts6, pts_masked, voxels, coords3, num = prepare_frame(ds, voxelizer, frame)
        m = int(voxels.shape[0])
        print(f'[frame] {frame} ({split}) pillars={m} expect={expect} pts={pts6.shape[0]}', flush=True)
        if m != expect:
            print(f'[warn] pillar count {m} != expected {expect} for {frame}')
        if split == 'testing':
            d = ds[frame_index[frame]]
            assert np.array_equal(d['points'], pts_masked), f'{frame} points mismatch'
            assert np.array_equal(d['voxels'], voxels), f'{frame} voxels mismatch'
            assert np.array_equal(d['voxel_coords'], coords3), f'{frame} coords mismatch'
            assert np.array_equal(d['voxel_num_points'], num), f'{frame} num mismatch'

        caps, pred = forward_frame(model, voxels, coords3, num)

        export_pillarize(w, frame, split, pts6, voxels, coords3, num, stats)
        export_vfe(w, frame, split, model, caps, voxels, coords3, num, wfold, stats)
        export_attention(w, frame, split, model, caps, stats)
        export_scatter(w, frame, split, caps, stats)
        export_decode(w, model, frame, split, caps, stats)

        sparse_data.append((frame, np_(caps['attn.out']['pillar_features']).astype(np.float32), coords3))

        if frame in rich_frames:
            export_deconv_layers(w, model, caps, frame, split, stats)
            export_concat_real(w, frame, split, caps, stats)
            export_add_real(w, frame, split, caps, stats)
        if frame == conv_frame:
            export_conv_layers(w, model, caps, frame, split, stats)
        del caps

    if not args.skip_synth:
        print('[synth] dense ...', flush=True)
        synth_conv2d(w, args.seed, stats)
        synth_convtranspose(w, args.seed, stats)
        synth_concat(w, args.seed, stats)
        synth_add(w, args.seed, stats)
        synth_attention(w, model, args.seed, stats)
        synth_pillarize(w, args.seed, stats)
        synth_vfe(w, model, args.seed, stats)
        synth_scatter(w, args.seed, stats)
        synth_decode(w, model, args.seed, stats)

    if not args.skip_sparse:
        print('[sparse] ...', flush=True)
        export_sparse(w, model, sparse_data, args.seed, stats)

    w.flush_cases()

    # 汇总
    print('\n===== summary =====')
    total_disk = 0
    for op in DENSE_OPS + SPARSE_OPS:
        d = out_dir / op
        if not d.exists():
            continue
        n = len(list(d.glob('*.meta')))
        b = sum(f.stat().st_size for f in d.rglob('*') if f.is_file())
        total_disk += b
        print(f'{op:18s} cases={n:3d} bytes={b/1024/1024:8.2f} MB')
    print(f'{"logical":18s} bytes={w.logical/1024/1024:8.2f} MB  dedup_saved={w.dedup/1024/1024:8.2f} MB')
    print(f'cases.txt rows: {len(w.rows)}')
    print(f'elapsed: {time.time() - t0:.1f} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
