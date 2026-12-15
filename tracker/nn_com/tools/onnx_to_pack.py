#!/usr/bin/env python3
"""通用 ONNX → nn_com 模型包转换器 (opset 11–17, 静态形状, batch=1).

输出与 tracker C 端一致的三个文件:
    trk_model.cfg   op/seg/layer 行 (与 export_model_pack.py 同格式) + 本工具扩展行:
                    slayer (稀疏层参数) / vfe / attn (前置段参数) / pillar (几何) /
                    tensor (buf 形状与容量) / shape (逐 op 输出形状) / cinit (u16 坐标初值)
                    / input / output
    weights.bin     BN 已折叠的权重与 bias 拼成的 f32 数组, 64 B 对齐
    meta_flat.txt   dims / 阈值 / version / hash (数值键; 字符串 pack_name 单列)

支持:
    Conv2d (k1/3, s1/2, pad0/1, group=1), ConvTranspose2d (k=s∈{1,2,4}),
    BatchNorm (折进前驱 Conv/ConvTranspose/Gemm; 独立 BN 降为 1x1 Conv),
    ReLU (并入前驱 conv 的 relu 位), Concat (axis=1, ≤3 输入), Add (同形),
    Gemm / MatMul (+bias Add) → 1x1 Conv2d, Flatten(axis=1) 后接 Gemm,
    自定义稀疏 op (domain 任意, type):
        SparseSubm(feat, w, b, coords) / SparseStrided(...) / SparseToDense / SparseFromDense
        attrs: grid_h, grid_w, kernel_shape, strides, pads, relu, inherit_coords
    自定义前置 op (domain 任意, type, 见 docs/ONNX_PACK.md):
        Pillarize(pts) -> cells; attrs grid_h/grid_w/max_pts/pcr/voxel
        Vfe(pts, cells, w, gamma, beta, mean, var) -> feat; attr epsilon (Linear+BN 折成 VFE 权重)
        PillarAttention(feat, 12 权重) -> feat; attrs d/f/epsilon (单头自注意力 + FFN + 2×LN)
        Scatter(feat, cells) -> (C,H,W); attrs grid_h/grid_w
    标准 op 链 attention 折叠: Gemm/MatMul+Add → Split → q·kᵀ → Softmax → ·V →
        out_proj+残差+LayerNormalization → FFN(Erf-GELU)+残差+LayerNormalization
        整块折成一个 ATTENTION op; 匹配失败明确报出节点名.
非卷积前置段不在 ONNX 时仍由 C 侧固定负责; --meta-json 注入解码阈值等标量.

用法:
    python tracker/nn_com/tools/onnx_to_pack.py --onnx model.onnx --out pack_dir \
        [--name NAME] [--input NAME[:C,H,W]] [--output NAME] [--layer-names map.json] \
        [--meta-json meta.json] [--report-json report.json]
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

try:
    import onnx
    from onnx import numpy_helper
except ImportError:  # pragma: no cover
    onnx = None
    numpy_helper = None

# nn_com Nnc_OpId_t
OP_PILLARIZE = 0
OP_VFE = 1
OP_ATTENTION = 2
OP_SCATTER = 3
OP_CONV2D = 4
OP_CONVTRANSPOSE2D = 5
OP_CONCAT = 6
OP_ADD = 7
OP_DECODE_NMS = 8
OP_SPARSE_BUILD = 9
OP_SPARSE_SUBM = 10
OP_SPARSE_STRIDED = 11
OP_SPARSE_TO_DENSE = 12
OP_SPARSE_FROM_DENSE = 13
OP_DECODE_NMS_ELLIPSE = 14

PACK_VERSION = 1
ALIGN_BYTES = 64
BUF_PILLAR = 254        # 与 trk_model_pack.h 的 TRK_PACK_BUF_PILLAR 一致: 稀疏首层坐标取自 pillar 表
NONE = 255
NNC_NUM_BUF = 16
NNC_SPARSE_ROWS_MAX = 3096
SPARSE_TYPES = {'SparseSubm', 'SparseStrided', 'SparseToDense', 'SparseFromDense',
                'SparseBuild'}
FRONT_TYPES = {'Pillarize', 'Vfe', 'PillarAttention', 'Scatter'}
NNC_ATTN_SCALE_CHECK_TOL = 1e-6
NNC_ATTN_D = 32          # 与 include/nnc_cfg.h 的编译期常量一致, 改头文件须同步
NNC_ATTN_F = 32
NNC_ATTN_LN_EPS = 1e-5
NNC_ATTN_MAX_M = 512
NNC_VFE_IN = 12
NNC_VFE_OUT = 32
NNC_MAX_PILLARS = 3096
NNC_MAX_PTS_PILLAR = 16
NNC_SPATIAL_C = 32
NNC_SPATIAL_H = 80      # 默认几何 (单支 200x80); 各支以 scatter/pillarize 属性为准
NNC_SPATIAL_W = 200
NNC_MAX_GRID_X = 200    # 与 include/nnc_cfg.h 的 NNC_MAX_GRID_X 一致 (单支 W)
NNC_MAX_GRID_Y = 120    # near H=120 为各支最大 y 向格数
NNC_MAX_CELLS = 200 * 80


class ConvertError(RuntimeError):
    pass


# ---------------------------------------------------------------- ONNX helpers

def _axis(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def node_attrs(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def vi_shape(vi):
    """ValueInfoProto → list[int] (动态维返回 None)."""
    dims = []
    for d in vi.type.tensor_type.shape.dim:
        if d.HasField('dim_value'):
            dims.append(int(d.dim_value))
        else:
            dims.append(None)
    return dims


def elem_dtype(vi):
    return vi.type.tensor_type.elem_type


def np_dtype(elem):
    import onnx.mapping as _m  # noqa: F401  (兼容旧版)
    return onnx.helper.tensor_dtype_to_np_dtype(elem)


def as_np(tensor):
    return np.asarray(numpy_helper.to_array(tensor))


def squeeze_batch(shape, where):
    """ONNX NCHW → nn_com (C,H,W); 只接受 batch=1 或缺失 batch."""
    if shape is None:
        raise ConvertError(f'{where}: 形状未知')
    if len(shape) == 4:
        if shape[0] not in (1, None):
            raise ConvertError(f'{where}: batch={shape[0]} 不支持 (只接受 1)')
        return tuple(shape[1:])
    if len(shape) == 3:
        return tuple(shape)
    raise ConvertError(f'{where}: rank={len(shape)} 不支持')


def f32(x):
    return np.asarray(x, dtype=np.float32)


def f32_bits_hex(x):
    """f32 的位模式 (8 位十六进制); cfg 里用整数文本保逐位往返."""
    return '%08x' % int(np.asarray(x, dtype=np.float32).view(np.uint32))


def product(shape):
    n = 1
    for v in shape:
        n *= int(v)
    return n


class Conversion:
    """一次 ONNX → pack 转换."""

    def __init__(self, model, args, meta=None):
        self.model = model
        self.args = args
        self.meta = meta or {}
        self.graph = model.graph
        self.inits = {}
        self.init_dtype = {}
        for t in self.graph.initializer:
            self.inits[t.name] = as_np(t)
            self.init_dtype[t.name] = t.data_type
        self.consumers = {}
        for idx, node in enumerate(self.graph.node):
            for name in node.input:
                if name:
                    self.consumers.setdefault(name, []).append(idx)
        self.node_of = {}
        for idx, node in enumerate(self.graph.node):
            for name in node.output:
                if name:
                    self.node_of[name] = idx
        self.graph_inputs = {i.name: i for i in self.graph.input if i.name not in self.inits}
        self.graph_outputs = [o.name for o in self.graph.output]
        self.onnx_shape = {}
        for vi in list(self.graph.value_info) + list(self.graph.input) + list(self.graph.output):
            if vi.name not in self.onnx_shape:
                self.onnx_shape[vi.name] = vi_shape(vi)
        for name, arr in self.inits.items():
            self.onnx_shape[name] = list(arr.shape)

        self.alias = {}          # 被折叠节点输出 → 规范张量名
        self.folded = set()      # 不单独产 op 的节点下标
        self.pad_before = {}     # conv 节点下标 → (prepad, pad) 来自前置 Pad
        self.ops = []            # 已生成的 op
        self.coord_inits = {}    # 张量名 → (np int array)
        self.pseudo = set()      # 只存在于 ONNX 数据流、C 侧不落 buf 的张量 (pillar cells)
        self.pillar = None       # pillarize 几何 (grid/max_pts/pcr/voxel)
        self.vfe_params = []     # 前置 VFE 参数块
        self.attn_params = []    # 前置 attention 参数块
        self.attn_blocks = {}    # 入口节点下标 → 标准 op 链 attention 块描述
        self.attn_used = set()   # 已被 attention 块占用的节点下标
        self.cinit_nodes = set()   # 被常量折叠掉的节点 (输出已成 initializer)
        self.unsupported = []
        self.layer_names = {}
        if args.layer_names:
            self.layer_names = json.loads(Path(args.layer_names).read_text())

    # ------------------------------------------------------------ tensors
    def canon(self, name):
        seen = set()
        while name in self.alias:
            if name in seen:
                raise ConvertError(f'别名环: {name}')
            seen.add(name)
            name = self.alias[name]
        return name

    def shape_of(self, name):
        name = self.canon(name)
        if name in self.inits:
            return list(self.inits[name].shape)
        s = self.onnx_shape.get(name)
        if s is None:
            raise ConvertError(f'张量 {name} 形状未知 (需要静态形状或 shape_inference)')
        return s

    def nnc_shape_of(self, name):
        """已登记 activation 的 nn_com 形状 (C,H,W 或特殊布局)."""
        key = self.canon(name)
        if key in self.nnc_shape:
            return self.nnc_shape[key]
        return squeeze_batch(self.shape_of(key), key)

    def single_consumer(self, tensor, where):
        users = self.consumers.get(tensor, [])
        if len(users) != 1:
            raise ConvertError(f'{where}: 张量 {tensor} 有 {len(users)} 个消费者, 无法折叠')
        return users[0]

    def is_graph_output(self, tensor):
        return tensor in self.graph_outputs

    # ------------------------------------------------------------ emit
    def new_op(self, kind, inputs, output, shape, layer=None, sparse=None, weights=None,
               **extra):
        entry = dict(kind=kind, inputs=[self.canon(x) if x else None for x in inputs],
                     output=self.canon(output) if output else None,
                     shape=tuple(shape) if shape else None,
                     layer=layer, sparse=sparse, weights=weights,
                     name=(layer or sparse or {}).get('name', f'op{len(self.ops)}'))
        entry.update(extra)
        self.ops.append(entry)
        if output and shape:
            self.nnc_shape[self.canon(output)] = tuple(shape)

    def emit_conv(self, node, kind, w, b, k, s, prepad, pad, relu, cin, cout,
                  out_shape, in_name):
        """登记一个 conv/convtranspose 层与 op."""
        name = self.layer_names.get(node.name)
        if not name:
            name = self._auto_name(node)
        layer = dict(name=name, kind=kind, k=k, s=s, prepad=prepad, pad=pad, relu=relu,
                     cin=cin, cout=cout)
        wseg = self.add_seg(name + '_w', f32(w))
        bseg = self.add_seg(name + '_b', f32(b).reshape(-1))
        layer['wseg'] = wseg
        layer['bseg'] = bseg
        self.new_op('conv', [in_name], node.output[0], out_shape, layer=layer,
                    weights=(f32(w), f32(b).reshape(-1)))

    def emit_linear(self, node, name, a_name, w, b, m, kdim, ndim, relu):
        """Gemm/MatMul → 1x1 conv: 输入 (M,K) 视作 (c=K,h=1,w=M), 输出 (c=N,h=1,w=M)."""
        layer = dict(name=name, kind=OP_CONV2D, k=1, s=1, prepad=0, pad=0, relu=relu,
                     cin=kdim, cout=ndim)
        # M=1: 输入按 (c=K,h=1,w=1) 解释; 图输入须提前记下这个形状
        if self.canon(a_name) not in self.graph_inputs:
            raise ConvertError(f'{name}: 线性输入必须是图输入 (M=1 且无 reshape op)')
        self.tensor_override[self.canon(a_name)] = (kdim, 1, 1)
        wseg = self.add_seg(name + '_w', f32(w))
        bseg = self.add_seg(name + '_b', f32(b))
        layer['wseg'] = wseg
        layer['bseg'] = bseg
        self.new_op('conv', [a_name], node.output[0], (ndim, 1, m), layer=layer,
                    weights=(f32(w), f32(b)))

    def _auto_name(self, node):
        import re

        base = re.sub(r'[^0-9A-Za-z_.-]+', '_', (node.name or node.op_type)).strip('_')
        if not base:
            base = node.op_type
        base = base[:32]
        used = {ly['name'] for ly in [o['layer'] for o in self.ops if o.get('layer')]}
        used |= {sp['name'] for sp in [o['sparse'] for o in self.ops if o.get('sparse')]}
        name = base
        i = 1
        while name in used:
            name = f'{base}_{i}'
            i += 1
        return name

    def add_seg(self, name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        self.segs.append((name, arr))
        return len(self.segs) - 1

    # ------------------------------------------------------------ patterns
    def fold_bn(self, node, where):
        """BatchNormalization 节点 → (scale, beta, mean, var, eps)."""
        if len(node.input) < 5:
            raise ConvertError(f'{where}: BatchNormalization 参数不足')
        vals = []
        for nm in node.input[1:5]:
            if nm not in self.inits:
                raise ConvertError(f'{where}: BN 参数 {nm} 不是常量, 不支持训练图')
            vals.append(f32(self.inits[nm]).reshape(-1))
        gamma, beta, mean, var = vals[:4]
        eps = float(node_attrs(node).get('epsilon', 1e-5))
        return gamma, beta, mean, var, eps

    def take_chain(self, out_tensor, where):
        """Conv/ConvT 输出后最多接 BN + ReLU, 返回 (bn信息|None, relu, 最终张量)."""
        tensor = out_tensor
        bn = None
        relu = False
        if self.is_graph_output(tensor):
            return bn, relu, tensor, False
        users = self.consumers.get(tensor, [])
        if len(users) == 1:
            nxt = self.graph.node[users[0]]
            if nxt.op_type == 'BatchNormalization':
                # 要求 BN 输出只有一个消费者 (可为图输出)
                bn = self.fold_bn(nxt, where)
                self.folded.add(users[0])
                tensor = nxt.output[0]
                self.alias[nxt.output[0]] = out_tensor
                if not self.is_graph_output(tensor):
                    users = self.consumers.get(tensor, [])
                    if len(users) == 1:
                        nxt = self.graph.node[users[0]]
                        if nxt.op_type == 'Relu':
                            relu = True
                            self.folded.add(users[0])
                            self.alias[nxt.output[0]] = out_tensor
                            tensor = nxt.output[0]
                    elif len(users) == 0:
                        pass
                    else:
                        raise ConvertError(f'{where}: BN 输出有多个消费者, 无法安全融合')
                return bn, relu, tensor, True
            if nxt.op_type == 'Relu':
                relu = True
                self.folded.add(users[0])
                self.alias[nxt.output[0]] = out_tensor
                tensor = nxt.output[0]
        return bn, relu, tensor, False

    # ------------------------------------------------------------ node handlers
    def handle_conv(self, idx, node):
        attrs = node_attrs(node)
        w = self.inits.get(node.input[1])
        if w is None:
            raise ConvertError(f'{node.name}: Conv 权重不是常量')
        if str(attrs.get('auto_pad', 'NOTSET')) not in ('NOTSET', 'VALID'):
            raise ConvertError(f'{node.name}: auto_pad={attrs.get("auto_pad")} 不支持')
        if list(attrs.get('dilations', [1, 1])) != [1, 1]:
            raise ConvertError(f'{node.name}: dilation != 1 不支持')
        group = int(attrs.get('group', 1))
        if group != 1:
            raise ConvertError(f'{node.name}: group={group} 不支持')
        k = list(attrs.get('kernel_shape', w.shape[2:]))
        s = list(attrs.get('strides', [1, 1]))
        pads = list(attrs.get('pads', [0, 0, 0, 0]))
        if len(set(pads)) != 1 or pads[0] not in (0, 1):
            raise ConvertError(f'{node.name}: pads={pads} 不支持 (只接受全 0 或全 1)')
        if k[0] not in (1, 3) or k[0] != k[1]:
            raise ConvertError(f'{node.name}: kernel={k} 不支持 (只接受 1 或 3)')
        if s[0] not in (1, 2) or s[0] != s[1]:
            raise ConvertError(f'{node.name}: stride={s} 不支持 (只接受 1 或 2)')
        prepad, pad = self.pad_before.get(idx, (0, pads[0]))
        prepad = max(prepad, 0)
        bn, relu, final, folded = self.take_chain(node.output[0], node.name)
        cout, cin = int(w.shape[0]), int(w.shape[1])
        w = f32(w)
        b = np.zeros(cout, np.float32)
        if len(node.input) >= 3 and node.input[2]:
            if node.input[2] not in self.inits:
                raise ConvertError(f'{node.name}: Conv bias 不是常量')
            b = f32(self.inits[node.input[2]]).reshape(-1)
        if bn is not None:
            gamma, beta, mean, var, eps = bn
            sc = f32(gamma / np.sqrt(var + eps))
            w = f32(w * sc.reshape(cout, 1, 1, 1))
            b = f32(beta - mean * sc + b * sc)
        in_shape = squeeze_batch(self.shape_of(node.input[0]), node.name)
        hout = (in_shape[1] + 2 * (prepad + pad) - k[0]) // s[0] + 1
        wout = (in_shape[2] + 2 * (prepad + pad) - k[1]) // s[1] + 1
        if hout <= 0 or wout <= 0:
            raise ConvertError(f'{node.name}: 输出 shape 非法 {hout}x{wout}')
        self.emit_conv(node, OP_CONV2D, w, b, k[0], s[0], prepad, pad, relu, cin, cout,
                       (cout, hout, wout), node.input[0])
        return final

    def handle_convtranspose(self, idx, node):
        attrs = node_attrs(node)
        w = self.inits.get(node.input[1])
        if w is None:
            raise ConvertError(f'{node.name}: ConvTranspose 权重不是常量')
        if str(attrs.get('auto_pad', 'NOTSET')) not in ('NOTSET', 'VALID'):
            raise ConvertError(f'{node.name}: auto_pad={attrs.get("auto_pad")} 不支持')
        if list(attrs.get('dilations', [1, 1])) != [1, 1]:
            raise ConvertError(f'{node.name}: dilation != 1 不支持')
        if int(attrs.get('output_padding', 0)) != 0:
            raise ConvertError(f'{node.name}: output_padding != 0 不支持')
        group = int(attrs.get('group', 1))
        if group != 1:
            raise ConvertError(f'{node.name}: group={group} 不支持')
        k = list(attrs.get('kernel_shape', w.shape[2:]))
        s = list(attrs.get('strides', [1, 1]))
        pads = list(attrs.get('pads', [0, 0, 0, 0]))
        if any(p != 0 for p in pads):
            raise ConvertError(f'{node.name}: ConvTranspose pads={pads} 不支持')
        if k[0] != k[1] or s[0] != s[1] or k[0] != s[0]:
            raise ConvertError(f'{node.name}: 只支持 k==s (k={k}, s={s})')
        kk = int(k[0])
        if kk not in (1, 2, 4):
            raise ConvertError(f'{node.name}: k={kk} 不支持 (1/2/4)')
        bn, relu, final, _ = self.take_chain(node.output[0], node.name)
        cin, cout = int(w.shape[0]), int(w.shape[1])
        w = f32(w)
        b = np.zeros(cout, np.float32)
        if len(node.input) >= 3 and node.input[2]:
            if node.input[2] not in self.inits:
                raise ConvertError(f'{node.name}: ConvTranspose bias 不是常量')
            b = f32(self.inits[node.input[2]]).reshape(-1)
        if bn is not None:
            gamma, beta, mean, var, eps = bn
            sc = f32(gamma / np.sqrt(var + eps))
            w = f32(w * sc.reshape(1, cout, 1, 1))
            b = f32(beta - mean * sc + b * sc)
        in_shape = squeeze_batch(self.shape_of(node.input[0]), node.name)
        if kk == 1:
            # deblock0 口径: k=1,s=1 的 ConvTranspose ≡ 1x1 Conv (权重 (Cin,Cout,1,1) 转置)
            w2 = f32(np.transpose(w, (1, 0, 2, 3)))
            self.emit_conv(node, OP_CONV2D, w2, b, 1, 1, 0, 0, relu, cin, cout,
                           (cout, in_shape[1], in_shape[2]), node.input[0])
        else:
            hout = in_shape[1] * kk
            wout = in_shape[2] * kk
            self.emit_conv(node, OP_CONVTRANSPOSE2D, w, b, kk, s[0], 0, 0, relu, cin, cout,
                           (cout, hout, wout), node.input[0])
        return final

    def handle_bn_standalone(self, node):
        gamma, beta, mean, var, eps = self.fold_bn(node, node.name)
        c = int(gamma.size)
        sc = f32(gamma / np.sqrt(var + eps))
        w = np.zeros((c, c, 1, 1), np.float32)
        for i in range(c):
            w[i, i, 0, 0] = sc[i]
        b = f32(beta - mean * sc)
        bn2, relu, final, _ = self.take_chain(node.output[0], node.name)
        if bn2 is not None:
            raise ConvertError(f'{node.name}: 连续 BN 不支持')
        in_shape = squeeze_batch(self.shape_of(node.input[0]), node.name)
        if in_shape[0] != c:
            raise ConvertError(f'{node.name}: BN 通道 {c} 与输入 {in_shape} 不符')
        self.emit_conv(node, OP_CONV2D, w, b, 1, 1, 0, 0, relu, c, c,
                       (c, in_shape[1], in_shape[2]), node.input[0])
        return final

    def handle_concat(self, node):
        attrs = node_attrs(node)
        axis = int(attrs.get('axis', 1))
        if axis != 1:
            raise ConvertError(f'{node.name}: Concat axis={axis} 不支持 (只接受 1)')
        if len(node.input) > 3:
            raise ConvertError(f'{node.name}: Concat 输入 {len(node.input)} > 3 不支持')
        shapes = [self.nnc_shape_of(x) for x in node.input]
        if any(sp[1:] != shapes[0][1:] for sp in shapes):
            raise ConvertError(f'{node.name}: Concat 输入 H/W 不一致 {shapes}')
        out = (sum(sp[0] for sp in shapes),) + shapes[0][1:]
        self.new_op('concat', list(node.input) + [None] * (3 - len(node.input)),
                    node.output[0], out)
        return node.output[0]

    def handle_add(self, node):
        a, b = node.input[0], node.input[1]
        if self.canon(a) == self.canon(b):
            raise ConvertError(f'{node.name}: Add 两输入同名')
        sa = self.nnc_shape_of(a)
        sb = self.nnc_shape_of(b)
        if sa != sb:
            raise ConvertError(f'{node.name}: Add 形状不一致 {sa} vs {sb}')
        self.new_op('add', [a, b], node.output[0], sa)
        return node.output[0]

    def _linear_input(self, name, where):
        """解析 Gemm/MatMul 的 A: 只支持 M=1 (nn_com 无 reshape/transpose op).

        返回 (a_name, K). A 的内存布局在 M=1 时与 nn_com (c=K,h=1,w=1) 一致;
        M>1 需要转置, 明确报错. Flatten(axis=1) 只允许直接作用于图输入.
        """
        key = self.canon(name)
        users = self.consumers.get(name, [])
        if len(users) == 1 and self.graph.node[users[0]].op_type in ('Flatten', 'Reshape'):
            fn = self.graph.node[users[0]]
            if fn.op_type == 'Flatten':
                ax = int(node_attrs(fn).get('axis', 1))
                if ax != 1:
                    raise ConvertError(f'{where}: Flatten axis={ax} 不支持')
                self.folded.add(users[0])
                self.alias[fn.output[0]] = name
                shp = self.shape_of(name)
                if len(shp) != 4 or shp[0] != 1:
                    raise ConvertError(f'{where}: Flatten 输入必须是 (1,C,H,W), 得到 {shp}')
                return key, product(shp[1:])
            shp = self.shape_of(name)
            target = self.shape_of(fn.output[0])
            if len(target) != 2 or target[0] != 1 or product(target) != product(shp):
                raise ConvertError(f'{where}: Reshape 只支持 (1,K) 线性输入, 得到 {target}')
            self.folded.add(users[0])
            self.alias[fn.output[0]] = name
            return key, int(target[1])
        shp = self.shape_of(key)
        if len(shp) == 3 and shp[0] == 1:
            shp = shp[1:]
        if len(shp) == 2 and shp[0] == 1:
            return key, int(shp[1])
        raise ConvertError(f'{where}: Gemm/MatMul M={shp[0] if len(shp) == 2 else shp} != 1; '
                           'M>1 需要 transpose, nn_com 无此 op, 不支持')

    def handle_linear(self, node, is_gemm):
        attrs = node_attrs(node)
        where = node.name
        a_name, kdim = self._linear_input(node.input[0], where)
        m = 1
        b = self.inits.get(node.input[1])
        if b is None:
            raise ConvertError(f'{where}: 权重不是常量')
        b = f32(b)
        if is_gemm:
            if int(attrs.get('transA', 0)) != 0:
                raise ConvertError(f'{where}: transA=1 不支持')
            trans_b = int(attrs.get('transB', 0))
            alpha = float(attrs.get('alpha', 1.0))
            beta = float(attrs.get('beta', 1.0))
        else:
            trans_b = 0
            alpha = 1.0
            beta = 1.0
        if trans_b:
            if b.shape[1] != kdim and b.shape[0] == kdim:
                b = b.T          # 容错: 传入的是 (K,N)
            if b.shape[1] != kdim:
                raise ConvertError(f'{where}: Gemm transB=1 权重 {b.shape} K={kdim} 不符')
            n = int(b.shape[0])
            w = b.reshape(n, kdim, 1, 1)
        else:
            if b.shape[0] != kdim:
                raise ConvertError(f'{where}: MatMul K 不符 {b.shape} vs {kdim}')
            n = int(b.shape[1])
            w = f32(b.T).reshape(n, kdim, 1, 1)
        w = f32(w * alpha)
        bias = np.zeros(n, np.float32)
        c_name = node.input[2] if (is_gemm and len(node.input) > 2 and node.input[2]) else None
        if c_name is not None:
            if c_name not in self.inits:
                raise ConvertError(f'{where}: Gemm C 不是常量')
            cv = f32(self.inits[c_name]).reshape(-1)
            if cv.size != n:
                raise ConvertError(f'{where}: Gemm C 尺寸 {cv.size} != {n}')
            bias = f32(cv * beta)
        relu = False
        final = node.output[0]
        # bias Add (MatMul 的常见形态) 与 ReLU
        users = self.consumers.get(final, [])
        if len(users) == 1 and self.graph.node[users[0]].op_type == 'Add':
            an = self.graph.node[users[0]]
            other = an.input[0] if an.input[1] == final else an.input[1]
            ov = self.inits.get(other)
            if ov is not None and f32(ov).size == n and not self.is_graph_output(final):
                bias = f32(bias + f32(ov).reshape(-1))
                self.folded.add(users[0])
                self.alias[an.output[0]] = final
                final = an.output[0]
            else:
                raise ConvertError(f'{where}: 输出后的 Add 既不是 bias 常量也不能融合')
        if not self.is_graph_output(final):
            users = self.consumers.get(final, [])
            if len(users) == 1 and self.graph.node[users[0]].op_type == 'Relu':
                relu = True
                self.folded.add(users[0])
                self.alias[self.graph.node[users[0]].output[0]] = final
                final = self.graph.node[users[0]].output[0]
        name = self.layer_names.get(node.name) or self._auto_name(node)
        # 先登记 op (输入 shape 改写按 op 下标记录)
        self.emit_linear(node, name, a_name, w, bias, m, kdim, n, relu)
        return final

    def sparse_attrs(self, node):
        a = node_attrs(node)
        grid_h = a.get('grid_h')
        grid_w = a.get('grid_w')
        if grid_h is None or grid_w is None:
            raise ConvertError(f'{node.name}: 缺少 grid_h/grid_w 属性')
        k = list(a.get('kernel_shape', [3, 3]))
        s = list(a.get('strides', [1, 1]))
        if k != [3, 3] or s[0] != s[1] or s[0] not in (1, 2):
            raise ConvertError(f'{node.name}: 稀疏卷积只支持 k3, s∈{{1,2}}, 得到 k={k} s={s}')
        return int(grid_h), int(grid_w), int(s[0]), int(a.get('relu', 0)), \
            int(a.get('inherit_coords', 0)), a

    def coord_of(self, node, slot):
        """取/登记 coords 输入: 返回 (tensor名 | None, num). None 表示继承."""
        if len(node.input) <= slot or not node.input[slot]:
            return None, None
        name = node.input[slot]
        if name not in self.inits:
            # 运行时坐标输入: 由 runner 填
            arr_shape = self.shape_of(name)
            if len(arr_shape) != 2 or arr_shape[1] != 2:
                raise ConvertError(f'{node.name}: coords 形状 {arr_shape} 应为 (num,2)')
            self.coord_inputs.add(name)
            return name, int(arr_shape[0])
        arr = self.inits[name]
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ConvertError(f'{node.name}: coords 形状 {arr.shape} 应为 (num,2)')
        if np.any(arr < 0) or np.any(arr > 65535) or np.any(arr != np.round(arr)):
            raise ConvertError(f'{node.name}: coords 不是 [0,65535] 内整数')
        self.coord_inits[name] = arr.astype(np.int64)
        return name, int(arr.shape[0])

    def _feat_rows(self, feat, where):
        key = self.canon(feat)
        if key in self.nnc_shape:          # 前序 op 产出的 (c,h,w)
            fs = self.nnc_shape[key]
            return int(fs[0]), int(fs[1])
        fs = self.shape_of(feat)
        if len(fs) == 4:      # (1, cin, num, 1)
            return int(fs[1]), int(fs[2])
        if len(fs) == 2:      # (num, cin) 兼容
            return int(fs[1]), int(fs[0])
        if len(fs) == 3:      # (cin, num, 1)
            return int(fs[0]), int(fs[1])
        raise ConvertError(f'{where}: 特征形状 {fs} 不支持')

    def handle_sparse(self, node):
        op_type = node.op_type
        where = node.name
        if op_type == 'SparseBuild':
            raise ConvertError(f'{where}: SparseBuild 是旁路规则表算子, 不能作为值 op 进 pack')
        grid_h, grid_w, stride, relu, inherit, _attrs = self.sparse_attrs(node)
        feat = node.input[0]
        name = self.layer_names.get(node.name) or self._auto_name(node)
        cin, num_f = self._feat_rows(feat, where)

        if op_type in ('SparseSubm', 'SparseStrided'):
            w = self.inits.get(node.input[1])
            if w is None:
                raise ConvertError(f'{where}: 稀疏权重不是常量')
            w = f32(w)
            cout = int(w.shape[0])
            if int(w.shape[1]) != cin or tuple(w.shape[2:]) != (3, 3):
                raise ConvertError(f'{where}: 稀疏权重 {w.shape} 与特征 cin={cin} 不符 '
                                   f'(应为 (cout,cin,3,3))')
            b = np.zeros(cout, np.float32)
            if len(node.input) > 2 and node.input[2]:
                bv = self.inits.get(node.input[2])
                if bv is None:
                    raise ConvertError(f'{where}: 稀疏 bias 不是常量')
                b = f32(bv).reshape(-1)
            coord, num = self.coord_of(node, 3)
            # coords_from_pillar=1: 本层是稀疏链首层, 坐标来自本帧 pillar 表 (行序=柱首现序)
            from_pillar = int(_attrs.get('coords_from_pillar', 0))
            if from_pillar:
                if coord is not None:
                    raise ConvertError(f'{where}: coords_from_pillar 与显式 coords 互斥')
                if num_f > NNC_SPARSE_ROWS_MAX:
                    raise ConvertError(f'{where}: 首层特征行数 {num_f} > 稀疏行上限')
                num = num_f
            elif num is None:
                if not inherit:
                    raise ConvertError(f'{where}: 缺少 coords 且未声明 inherit_coords=1')
                num = num_f
            elif num != num_f:
                raise ConvertError(f'{where}: 特征行数 {num_f} != coords {num}')
            if op_type == 'SparseSubm' and stride != 1:
                raise ConvertError(f'{where}: SparseSubm 要求 stride=1')
            if op_type == 'SparseStrided' and stride != 2:
                raise ConvertError(f'{where}: SparseStrided 要求 stride=2')
            opkind = OP_SPARSE_SUBM if op_type == 'SparseSubm' else OP_SPARSE_STRIDED
            nout = self._sparse_out_rows(op_type, grid_h, grid_w, coord, num, cin, from_pillar,
                                         inherit)
            sparse = dict(name=name, op=opkind, k=3, s=stride, pad=1, relu=relu,
                          subm=1 if op_type == 'SparseSubm' else 0, cin=cin, cout=cout,
                          grid_h=grid_h, grid_w=grid_w, from_pillar=from_pillar)
            sparse['wseg'] = self.add_seg(name + '_w', w)
            sparse['bseg'] = self.add_seg(name + '_b', b)
            self.new_op('sparse', [feat, coord], node.output[0], (cout, nout, 1),
                        sparse=sparse, weights=(w, b))
            return node.output[0]

        coord, num = self.coord_of(node, 1)
        from_pillar = int(_attrs.get('coords_from_pillar', 0))
        if num is None and not (inherit and from_pillar == 0):
            raise ConvertError(f'{where}: {op_type} 需要显式 coords (或 inherit_coords=1 继承前序层)')
        featshape = self.nnc_shape_of(feat)
        if op_type == 'SparseToDense':
            if len(featshape) != 3:
                raise ConvertError(f'{where}: 输入应为 (C,num,1), 得到 {featshape}')
            out_shape = (featshape[0], grid_h, grid_w)
            opkind = OP_SPARSE_TO_DENSE
        elif op_type == 'SparseFromDense':
            if len(featshape) != 3 or featshape[1] != grid_h or featshape[2] != grid_w:
                raise ConvertError(f'{where}: 输入应为 (C,{grid_h},{grid_w}), 得到 {featshape}')
            out_shape = (featshape[0], num, 1)
            opkind = OP_SPARSE_FROM_DENSE
        else:
            raise ConvertError(f'{where}: 未知稀疏 op {op_type}')
        sparse = dict(name=name, op=opkind, k=3, s=1, pad=1, relu=0, subm=1,
                      cin=featshape[0], cout=featshape[0], grid_h=grid_h, grid_w=grid_w,
                      wseg=NONE, bseg=NONE)
        self.new_op('sparse', [feat, coord], node.output[0], out_shape, sparse=sparse)
        return node.output[0]

    # ------------------------------------------------------------ 常量折叠
    # torch 导出会给权重套 Slice/Transpose, 给标量套 Shape/Gather/Div/Mul. 这些节点的输入
    # 全是 initializer, 这里用 numpy 算出常量折掉, 之后的匹配器只面对干净图.
    # 只折"输出形状可静态确定"的算子; 其余 (Pad 等) 留给主循环按原规则处理.
    def fold_constants(self):
        total = 0
        # Constant 节点先登记成 initializer (主循环随后直接跳过), 常量链才有起点
        for idx, node in enumerate(self.graph.node):
            if node.op_type == 'Constant' and node.output[0] not in self.inits:
                self.inits[node.output[0]] = as_np(node.attribute[0].t) if \
                    node.attribute[0].type == onnx.AttributeProto.TENSOR else \
                    numpy_helper.to_array(getattr(node.attribute[0], node.attribute[0].type))
                self.folded.add(idx)
        for name in list(self.inits):
            self.onnx_shape.setdefault(name, list(self.inits[name].shape))
        while True:
            changed = 0
            for idx, node in enumerate(self.graph.node):
                if idx in self.folded:
                    continue
                vals = [self.inits.get(x) for x in node.input]
                if not any(v is not None for v in vals) or not all(
                        x == '' or v is not None for x, v in zip(node.input, vals)):
                    continue
                t = node.op_type
                a = node_attrs(node)
                out = None
                if t == 'Transpose':
                    out = np.transpose(vals[0], a['perm'])
                elif t == 'Slice':
                    # (data, starts, ends[, axes][, steps]); 只折单轴、步长 1 的常见形态
                    arr = vals[0]
                    starts = [int(v) for v in vals[1].reshape(-1)]
                    ends = [int(v) for v in vals[2].reshape(-1)]
                    axes = [int(v) for v in vals[3].reshape(-1)] if len(vals) > 3 and vals[3] is not None \
                        else list(range(len(starts)))
                    steps = [int(v) for v in vals[4].reshape(-1)] if len(vals) > 4 and vals[4] is not None \
                        else [1] * len(starts)
                    if len(starts) != 1 or len(axes) != 1 or steps[0] != 1:
                        continue
                    ax = axes[0] % arr.ndim
                    sl = [slice(None)] * arr.ndim
                    sl[ax] = slice(starts[0], ends[0] if ends[0] is not None else arr.shape[ax])
                    out = arr[tuple(sl)]
                elif t in ('Add', 'Sub', 'Mul', 'Div', 'Max', 'Min') and all(v.size == 1 for v in vals):
                    # dtype 跟随输入: Shape 出来的 int64 链必须按整数除 (torch 的 //), 否则
                    # (96+2)//3 会算成 32.67, Slice 边界错位
                    is_int = all(np.issubdtype(v.dtype, np.integer) for v in vals)
                    dt = np.int64 if is_int else np.float32
                    x, y = dt(vals[0]), dt(vals[1])
                    if t == 'Add':
                        out = x + y
                    elif t == 'Sub':
                        out = x - y
                    elif t == 'Mul':
                        out = x * y
                    elif t == 'Div':
                        if is_int:
                            # ONNX 整数除法向零截断; torch 的 // 对负数是向下取整, 这里只碰非负 shape 算术
                            out = x // y if (x >= 0 and y > 0) else int(float(x) / float(y))
                        else:
                            out = x / y
                    elif t == 'Max':
                        out = max(x, y)
                    else:
                        out = min(x, y)
                    out = np.asarray(out, dtype=dt)
                elif t == 'Gather' and vals[0].ndim == 1 and vals[1].size == 1:
                    out = np.asarray(vals[0][int(vals[1].reshape(-1)[0])])
                elif t == 'Sqrt' and vals[0].size == 1:
                    out = np.asarray(math.sqrt(float(vals[0])), np.float64)
                elif t == 'Cast':
                    out = vals[0].astype(np_dtype(a.get('to', 1)))
                elif t == 'Shape':
                    # 只折"输入是 initializer"的 Shape
                    out = np.asarray(vals[0].shape, np.int64)
                elif t == 'Unsqueeze' and vals[0].ndim == 0:
                    out = vals[0].reshape(1)
                elif t == 'Concat' and int(_axis(a.get('axis', 0))) == 0:
                    out = np.concatenate([v.reshape(-1) for v in vals])
                if out is None:
                    continue
                out = np.ascontiguousarray(out)
                for name in node.output:
                    self.inits[name] = out
                    self.init_dtype[name] = 0
                self.onnx_shape[name] = list(out.shape)
                self.folded.add(idx)
                self.cinit_nodes.add(idx)
                changed += 1
            if changed == 0:
                return total
            total += changed

    # ------------------------------------------------------------ front-end
    def _init_of(self, name, where):
        arr = self.inits.get(name)
        if arr is None:
            raise ConvertError(f'{where}: 张量 {name} 不是常量')
        return f32(arr).reshape(-1) if arr.ndim <= 1 else f32(arr)

    def _producer(self, name):
        idx = self.node_of.get(self.canon(name))
        return (idx, self.graph.node[idx]) if idx is not None else (None, None)

    def _num_consumers(self, name):
        return len(self.consumers.get(name, []))

    def _meta_grid(self, where):
        if 'grid_h' in self.meta and 'grid_w' in self.meta:
            return int(self.meta['grid_h']), int(self.meta['grid_w'])
        grid = self.meta.get('grid')
        if grid is not None and len(grid) >= 2:
            return int(grid[1]), int(grid[0])
        raise ConvertError(f'{where}: 缺 grid_h/grid_w (ONNX 属性或 --meta-json)')

    def _pillar_geometry(self, attrs, where):
        grid_h = attrs.get('grid_h')
        grid_w = attrs.get('grid_w')
        if grid_h is None or grid_w is None:
            grid_h, grid_w = self._meta_grid(where)
        max_pts = attrs.get('max_pts', self.meta.get('max_pts_pillar'))
        pcr = attrs.get('pcr', self.meta.get('pcr'))
        voxel = attrs.get('voxel', self.meta.get('voxel'))
        if max_pts is None or pcr is None or voxel is None:
            raise ConvertError(f'{where}: pillarize 几何不全 (需要 max_pts/pcr[6]/voxel[3])')
        pcr = [float(v) for v in np.asarray(pcr).reshape(-1)]
        voxel = [float(v) for v in np.asarray(voxel).reshape(-1)]
        if len(pcr) != 6 or len(voxel) != 3:
            raise ConvertError(f'{where}: pcr/voxel 长度应为 6/3, 得到 {len(pcr)}/{len(voxel)}')
        return dict(grid_h=int(grid_h), grid_w=int(grid_w), max_pts=int(max_pts),
                    pcr=pcr, voxel=voxel)

    def handle_pillarize(self, node):
        where = node.name or 'Pillarize'
        if len(node.input) < 1 or not node.input[0]:
            raise ConvertError(f'{where}: 缺少点云输入')
        pts = node.input[0]
        pshape = self.shape_of(pts)
        if len(pshape) == 3 and pshape[0] in (1, None):
            pshape = pshape[1:]
        if len(pshape) != 2 or pshape[1] != 6:
            raise ConvertError(f'{where}: 点云输入应为 (num,6), 得到 {pshape}')
        # 点云 buf 按 nn_com 布局 {c=1,h=num,w=6} 存放; num 运行时可变, 这里只定静态形状/容量
        if pshape[0] is None:
            raise ConvertError(f'{where}: 点云数 num 须为静态 (或用 --input-shape 给容量)')
        self.tensor_override.setdefault(self.canon(pts), (1, int(pshape[0]), 6))
        geo = self._pillar_geometry(node_attrs(node), where)
        if self.pillar is not None and self.pillar != geo:
            raise ConvertError(f'{where}: 与既有 pillarize 几何不一致')
        self.pillar = geo
        if node.output and node.output[0]:
            self.pseudo.add(node.output[0])
        self.new_op('pillarize', [pts], None, None, name=where)
        return None

    def handle_vfe(self, node):
        """Vfe(pts, cells, w, gamma, beta, mean, var): Linear(无 bias)+BN 折成 nnc_vfe 的折叠权重.

        nnc_vfe 的真实输入是点云 buf + ctx->pillar (由 PILLARIZE 产出): 第一输入是点云张量,
        第二输入 cells 是 Pillarize 的占位输出 (不落 buf). linear 无 bias 与 PillarVFE(use_norm=True)
        一致; BN 折叠口径与旧 pack 的 fold_linear_bn 逐位一致:
        s = g/sqrt(var+eps), W = w*s, b = beta - mean*s.
        """
        where = node.name or 'Vfe'
        if len(node.input) < 7:
            raise ConvertError(f'{where}: Vfe 需要 7 个输入 (pts, cells, w, gamma, beta, mean, var)')
        w = self.inits.get(node.input[2])
        if w is None or w.ndim != 2:
            raise ConvertError(f'{where}: 权重 {node.input[2]} 应为常量 (cout,cin)')
        w = f32(w)
        cout, cin = int(w.shape[0]), int(w.shape[1])
        if cin != NNC_VFE_IN or cout > NNC_VFE_OUT:
            raise ConvertError(f'{where}: VFE cin/cout={cin}/{cout} 与 nn_com 编译期固定的 '
                               f'{NNC_VFE_IN}/{NNC_VFE_OUT} 不符')
        gamma = self._init_of(node.input[3], where).reshape(-1)
        beta = self._init_of(node.input[4], where).reshape(-1)
        mean = self._init_of(node.input[5], where).reshape(-1)
        var = self._init_of(node.input[6], where).reshape(-1)
        if gamma.size != cout or beta.size != cout or mean.size != cout or var.size != cout:
            raise ConvertError(f'{where}: VFE BN 参数尺寸与 cout={cout} 不符')
        eps = float(np.float32(node_attrs(node).get('epsilon', 1e-3)))
        sc = f32(gamma / np.sqrt(var + f32(eps)))
        wf = f32(w * sc.reshape(cout, 1))
        bf = f32(beta - mean * sc)
        pts = node.input[0]
        if self.canon(node.input[1]) not in self.pseudo:
            raise ConvertError(f'{where}: Vfe 第二输入应为 Pillarize 的占位输出 (cells)')
        # 输出行数运行时 = pillarNum; 静态形状只用于容量下限. 导出图里通常是动态维 (None)
        oshape = self.shape_of(node.output[0])
        if len(oshape) == 3 and oshape[0] in (1, None):
            oshape = oshape[1:]
        if len(oshape) != 2 or oshape[1] not in (None, cout):
            raise ConvertError(f'{where}: VFE 输出应为 (M,{cout}), 得到 {oshape}')
        m = int(oshape[0]) if oshape[0] is not None else NNC_MAX_PILLARS
        param = len(self.vfe_params)
        self.vfe_params.append(dict(cin=cin, cout=cout, m=m,
                                    wseg=self.add_seg(f'{where}_w', wf),
                                    bseg=self.add_seg(f'{where}_b', bf)))
        self.new_op('vfe', [pts], node.output[0], (cout, m, 1), weights=(wf, bf),
                    param=param, name=where)
        return node.output[0]

    def _attn_param(self, where, in_name, out_name, w, d, f, eps):
        if d != NNC_ATTN_D or f != NNC_ATTN_F or \
                np.float32(eps) != np.float32(NNC_ATTN_LN_EPS):
            raise ConvertError(f'{where}: attention 只支持 d/f={NNC_ATTN_D}/{NNC_ATTN_F}, '
                               f'epsilon={NNC_ATTN_LN_EPS}')
        if w['wqkv'].shape != (3 * d, d) or w['bqkv'].size != 3 * d or \
                w['wout'].shape != (d, d) or w['bout'].size != d or \
                w['ln1w'].size != d or w['ln1b'].size != d or \
                w['wff1'].shape != (f, d) or w['bff1'].size != f or \
                w['wff2'].shape != (d, f) or w['bff2'].size != d or \
                w['ln2w'].size != d or w['ln2b'].size != d:
            raise ConvertError(f'{where}: attention 权重视图形状不符 (d={d}, f={f})')
        order = ['wqkv', 'bqkv', 'wout', 'bout', 'ln1w', 'ln1b',
                 'wff1', 'bff1', 'wff2', 'bff2', 'ln2w', 'ln2b']
        segs = [self.add_seg(f'{where}_{k}', w[k]) for k in order]
        param = len(self.attn_params)
        self.attn_params.append(dict(d=d, f=f, eps=eps, segs=segs))
        # 原地: 输出与输入同一 buf, 下游别名回输入. feat (M,d) 在 nn_com 里是 {c=d,h=M,w=1};
        # ONNX 形状 (1,M,d) 或 (M,d), M 在运行时由 pillarNum 决定, 这里只是静态上限/记录
        ish = self.shape_of(in_name)
        if len(ish) == 3 and ish[0] in (1, None):
            ish = ish[1:]
        # 前置段在图里通常是动态维 (M 运行时 = pillarNum): 只在已知时核对通道数
        if len(ish) != 2 or ish[1] not in (None, d):
            raise ConvertError(f'{where}: attention 输入应为 (M,{d}), 得到 {ish}')
        if ish[1] is None:
            ish = (ish[0], d)
        m = int(ish[0]) if ish[0] is not None else NNC_ATTN_MAX_M
        # 图输入 (1,M,d)/(M,d) 在 buf 里按 nn_com 布局 {c=d,h=M,w=1} 存放
        self.tensor_override[self.canon(in_name)] = (d, m, 1)
        self.alias[out_name] = in_name
        self.new_op('attn', [in_name], in_name, (d, m, 1), param=param, name=where)
        return out_name

    def handle_attention_custom(self, node):
        where = node.name or 'PillarAttention'
        attrs = node_attrs(node)
        if len(node.input) < 13:
            raise ConvertError(f'{where}: PillarAttention 需要 feat + 12 个权重输入')
        order = ['wqkv', 'bqkv', 'wout', 'bout', 'ln1w', 'ln1b',
                 'wff1', 'bff1', 'wff2', 'bff2', 'ln2w', 'ln2b']
        if any(n not in self.inits for n in node.input[1:13]):
            raise ConvertError(f'{where}: 12 个权重必须都是常量')
        w = {k: f32(self.inits[n]) for k, n in zip(order, node.input[1:13])}
        wqkv = w['wqkv']
        if wqkv.ndim != 2:
            raise ConvertError(f'{where}: wqkv 应为 (3d,d)')
        d = int(attrs.get('d', wqkv.shape[1]))
        f = int(attrs.get('f', int(w['wff1'].shape[0]) if w['wff1'].ndim == 2 else d * 2))
        if wqkv.shape != (3 * d, d):
            raise ConvertError(f'{where}: wqkv 形状 {wqkv.shape} 与 d={d} 不符')
        scale = attrs.get('scale')
        if scale is not None and abs(float(scale) - 1.0 / math.sqrt(d)) > NNC_ATTN_SCALE_CHECK_TOL:
            raise ConvertError(f'{where}: scale={scale} 与 nnc_attention 固定的 1/sqrt({d}) 不符')
        w['eps'] = float(attrs.get('epsilon', 1e-5))
        return self._attn_param(where, node.input[0], node.output[0], w, d, f, w['eps'])

    def handle_scatter(self, node):
        """Scatter(feat, cells) → (C,H,W): 柱坐标取自 ctx->pillar (PILLARIZE 产出), cells 只是占位.

        nnc_scatter 按 ctx->pillar 的 (y,x) 写入 out (C,H,W); 网格须等于库编译期的 NNC_SPATIAL_*.
        """
        where = node.name or 'Scatter'
        attrs = node_attrs(node)
        if 'grid_h' in attrs and 'grid_w' in attrs:
            grid_h, grid_w = int(attrs['grid_h']), int(attrs['grid_w'])
        else:
            grid_h, grid_w = self._meta_grid(where)
        if self.pillar is not None:
            grid_w, grid_h = self.pillar['grid_w'], self.pillar['grid_h']
        # 网格在运行时由 pack 的 geometry/pillar 行给定; 静态容量须落在库的编译期上限内
        if not (1 <= grid_w <= NNC_MAX_GRID_X and 1 <= grid_h <= NNC_MAX_GRID_Y and
                grid_w * grid_h <= NNC_MAX_CELLS):
            raise ConvertError(f'{where}: scatter 网格 {grid_w}x{grid_h} 超出 nn_com 静态容量 '
                               f'{NNC_MAX_GRID_X}x{NNC_MAX_GRID_Y} (cells {NNC_MAX_CELLS})')
        feat = node.input[0]
        fshape = self.nnc_shape_of(feat)
        cout = int(fshape[0])
        if cout != NNC_SPATIAL_C:
            raise ConvertError(f'{where}: scatter 通道 {cout} != 编译期 {NNC_SPATIAL_C}')
        oshape = self.shape_of(node.output[0])
        if len(oshape) == 4:
            if oshape[0] not in (1, None):
                raise ConvertError(f'{where}: batch={oshape[0]} 不支持')
            oshape = oshape[1:]
        if len(oshape) != 3 or int(oshape[0]) != cout or int(oshape[1]) != grid_h or \
                int(oshape[2]) != grid_w:
            raise ConvertError(f'{where}: 输出应为 ({cout},{grid_h},{grid_w}), 得到 {oshape}')
        self.new_op('scatter', [feat, node.input[1] if len(node.input) > 1 else None],
                    node.output[0], (cout, grid_h, grid_w), name=where)
        return node.output[0]

    # ------------------------------------------------------------ 标准 op 链 attention
    # 识别器只认结构、不发 op/段: 预扫把命中的块记进 self.attn_blocks, 主循环走到块入口时
    # 再按拓扑顺序登记权重段, 保证段序 == op 序. 图先经 fold_constants 折过常量,
    # 这里的权重都已是 initializer.
    def _const(self, name):
        return self.inits.get(self.canon(name))

    def _match_linear(self, out_name, where, used):
        """out = x·Wᵀ + b (MatMul/Gemm, bias Add 可选); 返回 (x, W(N,K), b(N), K)。"""
        idx, node = self._producer(out_name)
        if node is None:
            raise ConvertError(f'{where}: {out_name} 无生产者, 不是线性层')
        bias = None
        if node.op_type == 'Add':
            a, b = node.input[0], node.input[1]
            if self._const(b) is not None and self._const(a) is None:
                lin, bias = a, f32(self._const(b)).reshape(-1)
            elif self._const(a) is not None and self._const(b) is None:
                lin, bias = b, f32(self._const(a)).reshape(-1)
            else:
                raise ConvertError(f'{where}: {node.name}: Add 不是 "线性输出 + 常量 bias"')
            used.add(idx)
            idx, node = self._producer(lin)
            if node is None:
                raise ConvertError(f'{where}: {lin} 无生产者')
        w = self._const(node.input[1]) if len(node.input) > 1 else None
        if node.op_type == 'Gemm':
            attrs = node_attrs(node)
            if int(attrs.get('transA', 0)) != 0 or abs(float(attrs.get('alpha', 1.0)) - 1.0) > 1e-9:
                raise ConvertError(f'{where}: {node.name}: Gemm transA/alpha 不支持')
            if w is None:
                raise ConvertError(f'{where}: {node.name}: Gemm 权重不是常量')
            w = f32(w)
            w = w if int(attrs.get('transB', 0)) != 0 else f32(w.T)     # → (N,K)
            x = node.input[0]
            cb = self._const(node.input[2]) if len(node.input) > 2 and node.input[2] else None
            if len(node.input) > 2 and node.input[2] and cb is None:
                raise ConvertError(f'{where}: {node.name}: Gemm C 不是常量')
            if cb is not None:
                if bias is not None:
                    raise ConvertError(f'{where}: {node.name}: Gemm 自带 C 又接 bias Add, 不支持')
                bias = f32(cb * float(attrs.get('beta', 1.0))).reshape(-1)
        elif node.op_type == 'MatMul':
            if w is None:
                raise ConvertError(f'{where}: {node.name}: MatMul 权重不是常量 '
                                   '(动态双输入不是线性层)')
            w = f32(w)
            if w.ndim != 2:
                raise ConvertError(f'{where}: {node.name}: MatMul 权重应为 2-D')
            w = f32(w.T)                                               # → (N,K)
            x = node.input[0]
        else:
            raise ConvertError(f'{where}: 期望线性层 MatMul/Gemm, {out_name} 由 '
                               f'{node.op_type} @ {node.name} 生产')
        if bias is None:
            bias = np.zeros(int(w.shape[0]), np.float32)
        if bias.size != int(w.shape[0]):
            raise ConvertError(f'{where}: {node.name}: bias 尺寸 {bias.size} != {w.shape[0]}')
        used.add(idx)
        return x, w, bias, int(w.shape[1])

    def _match_layernorm(self, out_name, where, used):
        idx, node = self._producer(out_name)
        if node is None or node.op_type != 'LayerNormalization':
            got = '无生产者' if node is None else f'{node.op_type} @ {node.name}'
            raise ConvertError(f'{where}: {out_name} 不是 LayerNormalization ({got})')
        w = self._const(node.input[1])
        b = self._const(node.input[2])
        if w is None or b is None:
            raise ConvertError(f'{where}: {node.name}: LayerNormalization scale/bias 不是常量')
        attrs = node_attrs(node)
        # 归一化轴须是末轴 (特征维 d): 2-D 输入为 1, 3-D 为 2; -1 也表示末轴
        rank = len(self.shape_of(node.input[0]))
        axis = int(attrs.get('axis', -1)) % rank if rank else -1
        if axis != rank - 1 or int(attrs.get('stash_type', 1)) != 1:
            raise ConvertError(f'{where}: {node.name}: LayerNormalization axis/stash_type 不支持')
        used.add(idx)
        return node.input[0], f32(w).reshape(-1), f32(b).reshape(-1), \
            float(np.float32(attrs.get('epsilon', 1e-5)))

    def _match_add(self, out_name, where, used):
        idx, node = self._producer(out_name)
        if node is None or node.op_type != 'Add':
            got = '无生产者' if node is None else f'{node.op_type} @ {node.name}'
            raise ConvertError(f'{where}: {out_name} 不是 Add ({got})')
        used.add(idx)
        return node.input[0], node.input[1]

    def _match_matmul(self, out_name, where, used):
        idx, node = self._producer(out_name)
        if node is None or node.op_type != 'MatMul':
            got = '无生产者' if node is None else f'{node.op_type} @ {node.name}'
            raise ConvertError(f'{where}: {out_name} 不是 MatMul ({got})')
        used.add(idx)
        return node.input[0], node.input[1]

    def _match_softmax(self, out_name, where, used):
        idx, node = self._producer(out_name)
        if node is None or node.op_type != 'Softmax':
            got = '无生产者' if node is None else f'{node.op_type} @ {node.name}'
            raise ConvertError(f'{where}: {out_name} 不是 Softmax ({got})')
        # softmax 沿 scores 的 key 轴 = 末轴: 2-D (M,M) 为 1, 3-D (1,M,M) 为 2; -1 也表示末轴
        rank = len(self.shape_of(node.input[0]))
        axis = int(node_attrs(node).get('axis', -1)) % rank if rank else -1
        if axis != rank - 1:
            raise ConvertError(f'{where}: {node.name}: Softmax axis 不支持')
        used.add(idx)
        return node.input[0]

    def _match_scale(self, out_name, d, where, used):
        idx, node = self._producer(out_name)
        if node is None or node.op_type not in ('Mul', 'Div'):
            got = '无生产者' if node is None else f'{node.op_type} @ {node.name}'
            raise ConvertError(f'{where}: {out_name} 不是 scale Mul/Div ({got})')
        a, b = node.input[0], node.input[1]
        if any(self._const(n) is not None and self._const(n).size != 1 for n in (a, b)):
            raise ConvertError(f'{where}: {node.name}: attention scale 必须为单个标量')
        if self._const(b) is not None and self._const(a) is None:
            x, c = a, float(f32(self._const(b)).reshape(-1)[0])
            if node.op_type == 'Div' and c == 0.0:
                raise ConvertError(f'{where}: {node.name}: scale 除数不能为 0')
            scale = c if node.op_type == 'Mul' else 1.0 / c
        elif node.op_type == 'Mul' and self._const(a) is not None and self._const(b) is None:
            x, c = b, float(f32(self._const(a)).reshape(-1)[0])
            scale = c
        else:
            raise ConvertError(f'{where}: {node.name}: scale 节点须为 "张量 ⊙ 标量"')
        used.add(idx)
        if abs(scale - 1.0 / math.sqrt(d)) > NNC_ATTN_SCALE_CHECK_TOL:
            raise ConvertError(f'{where}: {node.name}: scale={scale!r} 与 1/sqrt({d}) 不符 '
                               '(nnc_attention 的 scale 编译期固定)')
        return x

    def _slice_axis(self, node):
        """Slice 的轴: opset 13+ 在第 4 个输入 (常量), 旧 opset 是 axes 属性; 末轴 -1 归一到正下标."""
        rank = len(self.shape_of(node.input[0]))
        if len(node.input) > 3 and node.input[3]:
            ax = self._const(node.input[3])
            if ax is None:
                return None
            ax = int(np.asarray(ax).reshape(-1)[0])
        else:
            ax = int(node_attrs(node).get('axes', [0])[0])
        return ax % rank if rank else ax

    def _absorb_shape_chain(self, names, stop, used):
        """把 names 的生产者里 "只算形状/切分边界" 的节点收进 used.

        动态图里 Slice 的 starts/ends 来自 Shape(Gemm 输出) → Gather → Add → Div → Mul 这类链;
        它们不产生数值, 是切分的一部分. 只沿纯 shape 算术回溯, 碰到 stop (块输入/权重) 即停.
        """
        stack = [n for n in names if n and self._const(n) is None]
        seen = set()
        while stack:
            name = self.canon(stack.pop())
            if name in seen or name in stop or name in self.inits:
                continue
            seen.add(name)
            idx = self.node_of.get(name)
            if idx is None:
                continue
            node = self.graph.node[idx]
            if node.op_type not in ('Shape', 'Gather', 'Div', 'Mul', 'Add', 'Sub', 'Unsqueeze',
                                    'Squeeze', 'Cast', 'Concat', 'Slice', 'ConstantOfShape'):
                raise ConvertError(f'shape 链上有非算术节点 {node.op_type} @ {node.name}')
            used.add(idx)
            stack.extend([x for x in node.input if x])

    def _match_split3(self, out_name, where, used):
        """QKV 切分: Split(3 等份) 或 chunk(3) 导出的 3 个 Slice; 返回 (qkv 张量, (q,k,v) 输出名).

        Slice 的 starts/ends 可由 Shape(Gemm 输出) 算出; QKV 末维固定为 3D,
        对 shape 链求值后核对三片同源、末轴、区间 [0,D)/[D,2D)/[2D,3D).
        动态 M 不影响末轴切分; 非三等份明确拒绝.
        """
        idx, node = self._producer(out_name)
        if node is None:
            raise ConvertError(f'{where}: {out_name} 无生产者, 不是 QKV 切分')
        if node.op_type == 'Split':
            attrs = node_attrs(node)
            axis = int(attrs.get('axis', 0))
            rank = len(self.shape_of(node.input[0]))
            sizes = attrs.get('split')
            if len(node.input) > 1 and node.input[1]:
                sizes = self._const(node.input[1])
                if sizes is None:
                    raise ConvertError(f'{where}: {node.name}: Split 长度必须为常量')
            if len(node.output) != 3 or axis % rank != rank - 1 or \
                    (sizes is not None and list(np.asarray(sizes).reshape(-1)) != [NNC_ATTN_D] * 3):
                raise ConvertError(f'{where}: {node.name}: Split 必须沿末轴等分为 Q/K/V')
            used.add(idx)
            return node.input[0], tuple(node.output)
        if node.op_type == 'Slice':
            axis = self._slice_axis(node)
            rank = len(self.shape_of(node.input[0]))
            if axis is None or axis != rank - 1:
                raise ConvertError(f'{where}: {node.name}: Slice 必须沿 QKV 末轴切分')
            src = node.input[0]
            outs = []
            for j, cand in enumerate(self.graph.node):
                if cand.op_type != 'Slice' or cand.input[0] != src:
                    continue
                if self._slice_axis(cand) != axis:
                    continue
                outs.append(cand.output[0])
                used.add(j)
            if len(outs) != 3:
                raise ConvertError(f'{where}: QKV 的 Slice 数 {len(outs)} != 3')
            # 动态 chunk 的边界只依赖 QKV 的末维 (固定 3D), 不依赖运行时 M.
            # 用 ONNX ReferenceEvaluator 在该已知形状下求 shape 链, 再核对切分区间; 不能只信节点顺序.
            from onnx.reference import ReferenceEvaluator
            for i, out in enumerate(outs):
                cand = self.graph.node[self.node_of[out]]
                boundary = [n for n in cand.input[1:] if n]
                chain = set()
                self._absorb_shape_chain(boundary, {self.canon(src)}, chain)
                if any(self.graph.node[j].op_type == 'Shape' and
                       self.graph.node[j].input[0] != src for j in chain):
                    raise ConvertError(f'{where}: QKV Slice 边界只能依赖同源 QKV Shape')
                try:
                    graph = onnx.helper.make_graph(
                        [self.graph.node[j] for j in sorted(chain) if j not in self.folded],
                        'qkv_boundaries',
                        [onnx.helper.make_tensor_value_info(src, onnx.TensorProto.FLOAT,
                                                           [1] * (rank - 1) + [3 * NNC_ATTN_D])],
                        [onnx.helper.make_tensor_value_info(n, onnx.TensorProto.INT64, [1])
                         for n in boundary],
                        [numpy_helper.from_array(np.asarray(arr), n) for n, arr in self.inits.items()])
                    model = onnx.helper.make_model(graph, opset_imports=list(self.model.opset_import))
                    values = ReferenceEvaluator(model).run(
                        None, {src: np.zeros([1] * (rank - 1) + [3 * NNC_ATTN_D], np.float32)})
                    if any(np.asarray(v).size != 1 for v in values):
                        raise ValueError('Slice 参数必须为单轴标量')
                    starts, ends = (int(np.asarray(v).reshape(-1)[0]) for v in values[:2])
                    step = int(np.asarray(values[3]).reshape(-1)[0]) if len(values) > 3 else 1
                    actual = slice(starts, ends, step).indices(3 * NNC_ATTN_D)
                    if actual != (i * NNC_ATTN_D, (i + 1) * NNC_ATTN_D, 1):
                        raise ValueError(f'Slice 区间 {actual} 不是第 {i} 个 QKV 等分')
                except Exception as err:
                    raise ConvertError(f'{where}: {cand.name}: 无法证明 QKV 三等分: {err}') from err
                used |= chain
            return src, tuple(outs)
        raise ConvertError(f'{where}: {out_name} 由 {node.op_type} @ {node.name} 生产, '
                           '不是 Split/Slice')

    def _match_transpose(self, out_name, where, used):
        # kᵀ: 3-D (1,M,d) 用 perm [0,2,1]; 2-D (M,d) 用 [1,0]. batch=1 时两者等价
        idx, node = self._producer(out_name)
        if node is None or node.op_type != 'Transpose' or \
                list(node_attrs(node).get('perm', [])) not in ([0, 2, 1], [1, 0]):
            got = '无生产者' if node is None else f'{node.op_type} @ {node.name}'
            raise ConvertError(f'{where}: {out_name} 不是 kᵀ Transpose ({got})')
        used.add(idx)
        return node.input[0]

    def _match_gelu(self, out_name, where, used):
        """精确 GELU: 0.5 * (x * (1 + Erf(x / √2))), 或 Gelu(approximate=none).

        返回链的输入张量 (ffn1 的 bias Add 输出); Mul/Add 的两输入顺序任意.
        """
        used.add(self.node_of[self.canon(out_name)])

        def scal(name):
            c = self._const(name)
            return None if c is None or c.size != 1 else float(c.reshape(-1)[0])

        def two(op, name, pred_a, pred_b):
            """name 由 op 生产, 两输入分别满足 pred_a/pred_b (顺序任意); 返回 (a, b)."""
            idx, node = self._producer(name)
            if node is None or node.op_type != op:
                raise ConvertError(f'{where}: {name} 不是 {op} '
                                   f'({node.op_type if node else "无生产者"})')
            used.add(idx)
            for x, y in ((node.input[0], node.input[1]), (node.input[1], node.input[0])):
                try:
                    if pred_a(x) and pred_b(y):
                        return x, y
                except ConvertError:
                    continue
            raise ConvertError(f'{where}: {node.name}: {op} 两输入不符合 GELU 结构')

        def is_one(name):
            return scal(name) == 1.0

        def is_half(name):
            return scal(name) == 0.5

        def is_sqrt2(name):
            return scal(name) is not None and abs(scal(name) - math.sqrt(2.0)) <= 4e-7 * math.sqrt(2.0)

        def erf_arg(name):
            idx, node = self._producer(name)
            if node is None or node.op_type != 'Erf':
                raise ConvertError(f'{where}: {name} 不是 Erf')
            used.add(idx)
            return node.input[0]

        def div_by(name, pred):
            idx, node = self._producer(name)
            if node is None or node.op_type != 'Div' or not pred(node.input[1]):
                raise ConvertError(f'{where}: {name} 不是除以 √2 的 Div')
            used.add(idx)
            return node.input[0]

        def one_plus(name):
            """name = 1 + t 或 t + 1; 返回 t."""
            idx, node = self._producer(name)
            if node is None or node.op_type != 'Add':
                raise ConvertError(f'{where}: {name} 不是 Add')
            used.add(idx)
            if is_one(node.input[0]):
                return node.input[1]
            if is_one(node.input[1]):
                return node.input[0]
            raise ConvertError(f'{where}: {node.name}: Add 的一侧不是常量 1')

        def erf_of(name):
            """name = 1 + Erf(x/√2); 返回该 Div 的输入 (即 x)."""
            return div_by(erf_arg(one_plus(name)), is_sqrt2)

        idx, node = self._producer(out_name)
        if node is None or node.op_type == 'Gelu':
            pass
        elif node.op_type == 'Mul' and is_half(node.input[0]):
            used.add(idx)
            inner = node.input[1]
        elif node.op_type == 'Mul' and is_half(node.input[1]):
            used.add(idx)
            inner = node.input[0]
        else:
            raise ConvertError(f'{where}: {out_name} 不是精确 erf-GELU 链 '
                               f'({node.op_type if node else "无生产者"})')

        def body(name):
            """inner = x * (1 + Erf(x/√2)), 两输入顺序任意; 返回 x."""
            i2, n2 = self._producer(name)
            if n2 is None or n2.op_type != 'Mul':
                raise ConvertError(f'{where}: {name} 不是 GELU 的内层 Mul')
            used.add(i2)
            for cand, other in ((n2.input[0], n2.input[1]), (n2.input[1], n2.input[0])):
                try:
                    if self.canon(erf_of(other)) == self.canon(cand):
                        return cand
                except ConvertError:
                    continue
            raise ConvertError(f'{where}: {n2.name}: GELU 的 Erf 输入与外层 x 不是同一张量')

        if node.op_type == 'Gelu':
            if int(node_attrs(node).get('approximate', 0)) != 0:
                raise ConvertError(f'{where}: {node.name}: GELU approximate=tanh 与 nnc_gelu 不符')
            used.add(idx)
            return node.input[0]
        return body(inner)

    def fold_attention_std(self):
        """预扫: 把标准 op 链的单头自注意力块登记为 self.attn_blocks (入口节点下标 → 块描述)."""
        self.attn_blocks = {}
        for idx, node in enumerate(self.graph.node):
            if node.op_type != 'LayerNormalization':
                continue
            used = set()
            where = node.name or f'attention@node{idx}'
            try:
                blk = self._match_attention_block(node.output[0], where, used)
            except ConvertError:
                continue      # 不是可折叠的 attention 块: 留给主循环按未知 op 报错
            first = min(used)
            self.attn_blocks[first] = blk
            for u in used:
                if u in self.attn_used:
                    raise ConvertError(f'{where}: attention 块与已折叠的块重叠')
            self.attn_used |= used
            self.folded |= used
        return self

    def _match_attention_block(self, final, where, used):
        x2, ln2w, ln2b, eps2 = self._match_layernorm(final, where, used)
        r2a, r2b = self._match_add(x2, where, used)

        def pick(a, b, fn):
            """两支各试一次 (Add 输入顺序不定), 返回能匹配上的那支与另一支."""
            last = None
            for branch, other in ((a, b), (b, a)):
                snap = set(used)
                try:
                    return branch, other, fn(branch)
                except ConvertError as err:
                    used.clear()
                    used.update(snap)
                    last = err
            raise last

        f2_out, ln1_out, (f2_in, wff2, bff2, f_in) = pick(r2a, r2b, lambda t: self._match_linear(t, where, used))
        ln1_in, ln1w, ln1b, eps1 = self._match_layernorm(ln1_out, where, used)
        g = self._match_gelu(f2_in, where, used)
        f1_out, wff1, bff1, _ = self._match_linear(g, where, used)
        if self.canon(f1_out) != self.canon(ln1_out):
            raise ConvertError(f'{where}: FFN 第一层输入不是 LN1 输出')
        r1a, r1b = self._match_add(ln1_in, where, used)
        o_out, x_in, (o_in, wout, bout, d) = pick(r1a, r1b, lambda t: self._match_linear(t, where, used))
        p, v = self._match_matmul(o_in, where, used)
        p_in = self._match_softmax(p, where, used)
        kt = self._match_scale(p_in, d, where, used)
        q_or_k, k_t_in = self._match_matmul(kt, where, used)
        k = self._match_transpose(k_t_in, where, used)
        # 形态 A (torch F.linear + chunk): 一次投影后切三份, q/k/v 就是 Slice/Split 的输出
        # 形态 B: 三个独立投影, 各自是线性层; 拼成一个 (3d,d) 的 wqkv
        #         (与 nn.MultiheadAttention 的 in_proj 同布局: [Wq; Wk; Wv])
        base = set(used)
        try:
            qkv_name, (sq, sk, sv) = self._match_split3(q_or_k, where, used)
            if not (self.canon(sq) == self.canon(q_or_k) and self.canon(sk) == self.canon(k)
                    and self.canon(sv) == self.canon(v)):
                raise ConvertError(f'{where}: QKV 切分顺序与使用点不一致')
            qkv_in, wqkv, bqkv, _kdim = self._match_linear(qkv_name, where, used)
        except ConvertError:
            used.clear()
            used.update(base)
            q_name, wq, bq, _ = self._match_linear(q_or_k, where, used)
            k_name, wk, bk, _ = self._match_linear(k, where, used)
            v_name, wv, bv, _ = self._match_linear(v, where, used)
            if not (self.canon(q_name) == self.canon(k_name) == self.canon(v_name)):
                raise ConvertError(f'{where}: Q/K/V 投影输入不是同一张量')
            if not (wq.shape == wk.shape == wv.shape == (d, d)):
                raise ConvertError(f'{where}: Q/K/V 独立投影形状 {wq.shape}/{wk.shape}/{wv.shape} '
                                   f'!= ({d},{d})')
            qkv_in = q_name
            wqkv = f32(np.concatenate([wq, wk, wv], axis=0))
            bqkv = f32(np.concatenate([bq, bk, bv], axis=0))
        # wqkv 是 (N,K): N 须为 3d (Q|K|V 拼接), K 须为 d
        if wqkv.shape != (3 * d, d) or bqkv.size != 3 * d:
            raise ConvertError(f'{where}: QKV 权重 {wqkv.shape}/{bqkv.shape} != ({3 * d},{d})')
        if self.canon(qkv_in) != self.canon(x_in):
            raise ConvertError(f'{where}: QKV 输入与残差输入不是同一张量')
        if eps1 != eps2:
            raise ConvertError(f'{where}: 两个 LayerNorm eps 不同 ({eps1!r} vs {eps2!r}), 不支持')
        # eps 以 f32 进 nnc_layer_norm, 逐位相同即等价 (ONNX 里的 1e-5 是 f32 近似)
        if eps1 != float(np.float32(NNC_ATTN_LN_EPS)):
            raise ConvertError(f'{where}: LayerNorm eps={eps1!r} 与 nnc_attention 固定的 '
                               f'{NNC_ATTN_LN_EPS} 不符')
        if d != int(NNC_ATTN_D) or f_in != int(NNC_ATTN_F):
            raise ConvertError(f'{where}: attention d/f={d}/{f_in} 与 nn_com 编译期固定的 '
                               f'{NNC_ATTN_D}/{NNC_ATTN_F} 不符')
        # 原地折叠的边界: 块输入不得由块内节点生产; 块内中间结果不得外泄
        if self.node_of.get(self.canon(x_in)) in used:
            raise ConvertError(f'{where}: attention 输入由块内节点生产, 无法原地折叠')
        for u in used:
            for name in self.graph.node[u].output:
                if not name or self.canon(name) == self.canon(final):
                    continue
                for c in self.consumers.get(name, []):
                    if c not in used:
                        raise ConvertError(f'{where}: 块内张量 {name} 被块外节点消费, 无法折叠')
        # 恒等映射: 第一个残差 = x_in + out_proj(..), 第二个残差 = LN1 输出 + ffn2(..)
        for r in (r1a, r1b):
            if self.canon(r) == self.canon(o_out):
                continue
            if self.canon(r) != self.canon(x_in):
                raise ConvertError(f'{where}: 残差分支与 attention 输入不一致')
        for r in (r2a, r2b):
            if self.canon(r) == self.canon(f2_out):
                continue
            if self.canon(r) != self.canon(ln1_out):
                raise ConvertError(f'{where}: 第二个残差分支与 LN1 输出不一致')
        return dict(in_name=x_in, out_name=final, d=d, f=f_in, eps=eps1, used=sorted(used),
                    w=dict(wqkv=wqkv, bqkv=bqkv, wout=wout, bout=bout, ln1w=ln1w, ln1b=ln1b,
                           wff1=wff1, bff1=bff1, wff2=wff2, bff2=bff2, ln2w=ln2w, ln2b=ln2b))

    def _sparse_out_rows(self, op_type, grid_h, grid_w, coord, num, cin, from_pillar=0,
                         inherit=0):
        if op_type == 'SparseSubm':
            return num
        if from_pillar or (inherit and (coord is None or coord not in self.coord_inits)):
            # 坐标运行时才知 (首层取柱表 / 继承前序层): 活跃集无法静态推导; 记录行数只作静态容量,
            # net_run 要求 cap/cout >= NNC_SPARSE_ROWS_MAX, 故取该上限, 运行时再回写真实 numOut
            return NNC_SPARSE_ROWS_MAX
        if coord is None or coord not in self.coord_inits:
            raise ConvertError('SparseStrided 需要常量 coords 以静态推导 numOut')
        arr = self.coord_inits[coord]
        hout = (grid_h + 2 - 3) // 2 + 1
        wout = (grid_w + 2 - 3) // 2 + 1
        if hout <= 0 or wout <= 0:
            raise ConvertError('SparseStrided 输出网格非法')
        active = bytearray(hout * wout)
        for x, y in arr:
            for ky in range(3):
                for kx in range(3):
                    ny = int(y) + 1 - ky
                    nx = int(x) + 1 - kx
                    if ny < 0 or nx < 0 or ny % 2 or nx % 2:
                        continue
                    oy, ox = ny // 2, nx // 2
                    if oy < hout and ox < wout:
                        active[oy * wout + ox] = 1
        return sum(active)

    def emit_attention_block(self, blk):
        """标准 op 链 attention 块 → ATTENTION op; 权重段在此按拓扑顺序登记."""
        where = self.layer_names.get(blk['out_name']) or \
            self.layer_names.get(self.canon(blk['in_name'])) or f'attn{len(self.attn_params)}'
        self._attn_param(where, blk['in_name'], blk['out_name'], blk['w'], blk['d'], blk['f'],
                         blk['eps'])

    def handle_front(self, node):
        """自定义前置 op (domain=nnc) 分派."""
        if node.op_type == 'Pillarize':
            return self.handle_pillarize(node)
        if node.op_type == 'Vfe' or node.op_type == 'VFE':
            return self.handle_vfe(node)
        if node.op_type == 'PillarAttention':
            return self.handle_attention_custom(node)
        if node.op_type == 'Scatter':
            return self.handle_scatter(node)
        raise ConvertError(f'{node.name}: 未知前置 op {node.op_type} (domain={node.domain})')

    def _unsupported_hint(self, node):
        """未支持 op 的报错补充: 图里有 Softmax/LayerNorm 时提示可能是没折成的 attention."""
        if any(n.op_type in ('Softmax', 'LayerNormalization', 'Erf') for n in self.graph.node):
            return ('; 图含 Softmax/LayerNormalization/Erf 但未折叠成 attention, '
                    '请检查是否符合 docs/ONNX_PACK.md 的标准 attention 结构')
        return ''

    # ------------------------------------------------------------ main loop
    def run(self):
        self.segs = []
        self.nnc_shape = {}
        self.coord_inputs = set()
        self.shape_before = {}
        self.tensor_override = {}
        self.out_alias = None
        out_name = self.args.output
        if out_name is None:
            if len(self.graph_outputs) != 1:
                raise ConvertError(f'图有 {len(self.graph_outputs)} 个输出, 用 --output 指定一个')
            out_name = self.graph_outputs[0]
        if out_name not in self.consumers and out_name not in self.node_of:
            raise ConvertError(f'输出 {out_name} 不存在')

        # 常量折叠 (Slice/Transpose/Shape 算术等) 与标准 op 链 attention 预扫:
        # 两者都只标记节点, 真正发 op/段在下面的主循环按拓扑顺序进行
        self.fold_constants()
        self.fold_attention_std()

        # 前置静态 Pad (常量 pads, 全 1/全 0) 记到后继 Conv 上
        for idx, node in enumerate(self.graph.node):
            if node.op_type != 'Pad':
                continue
            pads = self.inits.get(node.input[1])
            cval = self.inits.get(node.input[2]) if len(node.input) > 2 else np.array(0)
            if pads is None or np.any(cval != 0):
                raise ConvertError(f'{node.name}: 只支持常量零 Pad; 动态 Pad 请先在导出侧折成 Conv padding')
            pads = [int(v) for v in np.asarray(pads).reshape(-1)]
            if len(pads) != 8 or any(pads[i] != 1 for i in pads[2:6]) or \
                    any(pads[i] != 0 for i in (0, 1, 6, 7)):
                raise ConvertError(f'{node.name}: Pad={pads} 不支持 (只接受 H/W 各 +1)')
            users = self.consumers.get(node.output[0], [])
            if len(users) != 1 or self.graph.node[users[0]].op_type != 'Conv':
                raise ConvertError(f'{node.name}: Pad 后继不是 Conv')
            self.pad_before[users[0]] = (1, 0)
            self.folded.add(idx)

        for idx, node in enumerate(self.graph.node):
            if idx in self.attn_blocks:
                self.emit_attention_block(self.attn_blocks[idx])
                continue
            if idx in self.folded or node.op_type in ('Constant',):
                continue
            if node.op_type == 'Identity':
                self.alias[node.output[0]] = node.input[0]
                continue
            if node.op_type in ('Unsqueeze', 'Squeeze'):
                # batch 维的增删是纯视图: nn_com 布局本就不含 batch, 等价于别名.
                # Unsqueeze 只认 axes=[0]; Squeeze 还要求输入第 0 维确为 1
                axes = node_attrs(node).get('axes')
                if axes is None and len(node.input) > 1:
                    ax = self._const(node.input[1])
                    axes = list(np.asarray(ax).reshape(-1)) if ax is not None else None
                ok = (axes is not None and list(axes) == [0])
                if ok and node.op_type == 'Squeeze':
                    shp = self.shape_of(node.input[0])
                    ok = len(shp) > 0 and shp[0] == 1
                if ok:
                    self.alias[node.output[0]] = node.input[0]
                    continue
            if node.op_type == 'Conv':
                self.handle_conv(idx, node)
            elif node.op_type == 'ConvTranspose':
                self.handle_convtranspose(idx, node)
            elif node.op_type == 'BatchNormalization':
                self.handle_bn_standalone(node)
            elif node.op_type == 'Relu':
                raise ConvertError(f'{node.name}: 独立 ReLU 无对应 nn_com op (仅支持并进前驱 conv)')
            elif node.op_type == 'Concat':
                self.handle_concat(node)
            elif node.op_type == 'Add':
                self.handle_add(node)
            elif node.op_type in ('Gemm', 'MatMul'):
                self.handle_linear(node, node.op_type == 'Gemm')
            elif node.op_type in SPARSE_TYPES:
                self.handle_sparse(node)
            elif node.op_type in FRONT_TYPES and node.domain not in ('', 'ai.onnx'):
                self.handle_front(node)
            elif node.op_type in ('Flatten', 'Reshape'):
                # 仅作为 Gemm/MatMul 的输入被 _linear_input 消费; 单独出现则报错
                users = self.consumers.get(node.output[0], [])
                if len(users) == 1 and self.graph.node[users[0]].op_type in ('Gemm', 'MatMul'):
                    continue
                raise ConvertError(f'{node.name}: 独立 {node.op_type} 不支持')
            else:
                self.unsupported.append(f'{node.op_type} ({node.name})')
                hint = self._unsupported_hint(node)
                raise ConvertError(f'不支持的 op: {node.op_type} @ {node.name}{hint}')

        out_canon = self.canon(out_name)
        if out_canon not in self.nnc_shape:
            # 原地 op 的输出别名回图输入 (如 attention 原地覆写 feat): 形状沿用图输入
            if out_canon in self.graph_inputs or out_canon in self.pseudo:
                self.nnc_shape[out_canon] = self.nnc_shape_of(out_canon)
            else:
                raise ConvertError(f'输出 {out_name} 未产出 (可能被融合/别名链断了)')
        self.out_name = out_canon
        return self

    # ------------------------------------------------------------ buffers
    def assign_buffers(self):
        acts = []
        for name in self.graph_inputs:
            acts.append(name)
        for n in self.coord_inputs:
            acts.append(n)
        for op in self.ops:
            acts.append(op['output'])
        for n in self.coord_inits:
            if n not in acts:
                acts.append(n)
        last = {a: -1 for a in acts}
        out = self.canon(self.out_name)
        for i, op in enumerate(self.ops):
            for x in op['inputs']:
                if x is None:
                    continue
                if x not in last:
                    last[x] = i
                else:
                    last[x] = max(last[x], i)
        for a in acts:
            if a == out:
                last[a] = len(self.ops) + 10
        # 每个 buffer 当前占用者与最后使用
        buf_owner = {}
        buf_of = {}
        next_buf = 0
        # 图输入 buf 在 C 侧由调用方直写 (每帧点数可变), 其容量/形状契约不能被后续输出复用改写
        input_bufs = set()

        def alloc(shape, op_idx, fresh=False):
            nonlocal next_buf
            need = product(shape)
            # 最低可用 buffer: 已死且容量够, 或从未用过的空位
            dead_best = None
            free_best = None
            for b in range(NNC_NUM_BUF):
                owner = buf_owner.get(b)
                if owner is None:
                    if free_best is None:
                        free_best = b
                    continue
                if b in input_bufs:
                    continue
                if (fresh == 0) and (last.get(owner, -1) < op_idx) and \
                        (self.cap.get(b, 0) >= need):
                    if dead_best is None:
                        dead_best = b
            if dead_best is not None and (free_best is None or dead_best < free_best):
                return dead_best
            if free_best is not None:
                if free_best >= next_buf:
                    next_buf = free_best + 1
                self.cap.setdefault(free_best, need)
                return free_best
            if next_buf >= NNC_NUM_BUF:
                raise ConvertError(f'buffer 不足: 需要 >{NNC_NUM_BUF - 1} 个 (NNC_NUM_BUF={NNC_NUM_BUF})')
            b = next_buf
            next_buf += 1
            self.cap[b] = need
            return b

        self.cap = {}
        self.first_shape = {}
        # 输入张量
        self.tensor_entry = {}
        for name in list(self.graph_inputs) + list(self.coord_inputs) + list(self.coord_inits):
            if name in buf_of:
                continue
            if name in self.coord_inputs or name in self.coord_inits:
                shape = (1, product(self.shape_of(name)) // 2, 2)
                b = next_buf
                next_buf += 1
                self.cap[b] = product(shape)
                self.tensor_entry[name] = (b, 'u16', shape)
            else:
                shape = self.tensor_override.get(name)
                if shape is None:
                    shape = squeeze_batch(self.shape_of(name), name)
                b = next_buf
                next_buf += 1
                self.cap[b] = product(shape)
                self.tensor_entry[name] = (b, 'f32', shape)
            buf_of[name] = b
            buf_owner[b] = name
            input_bufs.add(b)
            self.first_shape[b] = shape
        if self.args.input_shape:
            name = list(self.graph_inputs)[0]
            b, dt, _ = self.tensor_entry[name]
            self.tensor_entry[name] = (b, dt, tuple(self.args.input_shape))
            self.first_shape[b] = tuple(self.args.input_shape)

        self.shape_events = []
        for i, op in enumerate(self.ops):
            if i in self.shape_before:
                name, shp = self.shape_before[i]
                self.shape_events.append((i, buf_of[name], tuple(shp)))
            out = op['output']
            if out is None:
                # 无输出 op (pillarize: 结果在 ctx->pillar, 不占 buf); 输入须已是图输入
                op['buf'] = NONE
                op['in_buf'] = [buf_of.get(x, NONE) if x is not None else NONE for x in op['inputs']]
                continue
            if out in buf_of:
                # 输出复用已有 buffer (例如 in-place 图输出)
                b = buf_of[out]
            else:
                # ADD 不推导输出形状, 必须独占 buffer, 由 tensor 行预置
                b = alloc(op['shape'], i, fresh=(op['kind'] == 'add'))
                buf_of[out] = b
                buf_owner[b] = out
                self.cap[b] = max(self.cap.get(b, 0), product(op['shape']))
            self.first_shape.setdefault(b, tuple(op['shape']))
            op['buf'] = b
            # pseudo 张量 (pillar cells) 只存在于 ONNX 数据流, C 侧不落 buf
            op['in_buf'] = [buf_of.get(x, NONE) if (x is not None and x not in self.pseudo) else NONE
                            for x in op['inputs']]
            self.shape_events.append((i, b, tuple(op['shape'])))
        self.buf_of = buf_of
        # 稀疏输出容量受 net_run 约束: cap/cout >= NNC_SPARSE_ROWS_MAX
        for op in self.ops:
            if op['kind'] == 'sparse' and op['sparse']['op'] in (OP_SPARSE_SUBM, OP_SPARSE_STRIDED):
                b = op['buf']
                self.cap[b] = max(self.cap.get(b, 0), NNC_SPARSE_ROWS_MAX * op['sparse']['cout'])
        # 前置段: 柱数运行时才知 (<= NNC_MAX_PILLARS), pillar 特征 buf (vfe 输出 = attn/scatter 输入)
        # 的容量按上限给; 否则 net_run 的 "pillarNum*cout > cap" 校验会在柱多时失败
        for op in self.ops:
            if op['kind'] == 'vfe':
                self.cap[op['buf']] = max(self.cap.get(op['buf'], 0),
                                          NNC_MAX_PILLARS * op['shape'][0])
        return self

    # ------------------------------------------------------------ write
    def write(self, out_dir, elapsed, meta_extra):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        segs = self.segs
        # coords 段追加在权重段之后
        for name, arr in self.coord_inits.items():
            self.add_seg('coords_' + name.replace('/', '_'), arr.reshape(-1).astype(np.float32))
        blob = np.concatenate([s[1] for s in segs]) if segs else np.zeros(0, np.float32)
        pad = (-blob.nbytes) % ALIGN_BYTES
        wbytes = blob.tobytes() + bytes(pad)
        (out / 'weights.bin').write_bytes(wbytes)
        sha = hashlib.sha256(wbytes).hexdigest()

        lines = ['# nn_com 模型包 (BN 已折叠); 由 onnx_to_pack.py 生成, 勿手改',
                 '# op <序号> <op> <in0> <in1> <in2> <out> <param>   (buf 255 = 无)',
                 '# seg <段号> <off> <cnt>  (weights.bin 内 f32 偏移/长度)',
                 '# layer <名> <op> <k> <s> <prepad> <pad> <relu> <cin> <cout> <bufIn> <bufOut> <wSeg> <bSeg>',
                 '# slayer <名> <op> <k> <s> <pad> <relu> <subm> <cin> <cout> <gridH> <gridW> <bufIn> <bufCoord> <bufOut> <wSeg> <bSeg>',
                 '# tensor <buf> <f32|u16> <c> <h> <w> <cap>; shape <op> <buf> <c> <h> <w>; cinit <buf> <seg> <cnt>',
                 '# vfe <idx> <cin> <cout> <wSeg> <bSeg>; attn <idx> <d> <f> <lnEpsHex> <12 个 seg>',
                 '# pillar <gridX> <gridY> <voxelX> <voxelY> <voxelZ> <pcr0..5> <maxPts>']
        conv_idx = 0
        sparse_idx = 0
        for i, op in enumerate(self.ops):
            k = op['kind']
            if k == 'conv':
                ly = op['layer']
                lines.append(f'op {i} {ly["kind"]} {op["in_buf"][0]} 255 255 {op["buf"]} {conv_idx}')
                lines.append('layer %s %d %d %d %d %d %d %d %d %d %d %d %d' % (
                    ly['name'], ly['kind'], ly['k'], ly['s'], ly['prepad'], ly['pad'], ly['relu'],
                    ly['cin'], ly['cout'], op['in_buf'][0], op['buf'], ly['wseg'], ly['bseg']))
                conv_idx += 1
            elif k == 'sparse':
                sp = op['sparse']
                in0, in1 = op['in_buf'][0], op['in_buf'][1]
                if sp.get('from_pillar'):
                    in1 = BUF_PILLAR   # 254: 坐标由本帧 pillar 表生成
                lines.append(f'op {i} {sp["op"]} {in0} {in1} 255 {op["buf"]} {sparse_idx}')
                lines.append('slayer %s %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d' % (
                    sp['name'], sp['op'], sp['k'], sp['s'], sp['pad'], sp['relu'], sp['subm'],
                    sp['cin'], sp['cout'], sp['grid_h'], sp['grid_w'], in0, in1, op['buf'],
                    sp['wseg'], sp['bseg']))
                sparse_idx += 1
            elif k == 'concat':
                ins = op['in_buf']
                lines.append(f'op {i} {OP_CONCAT} {ins[0]} {ins[1]} {ins[2]} {op["buf"]} 0')
            elif k == 'add':
                ins = op['in_buf']
                lines.append(f'op {i} {OP_ADD} {ins[0]} {ins[1]} 255 {op["buf"]} 0')
            elif k == 'attn':
                # 原地: 输出与输入同一 buf
                lines.append('op %d %d %d 255 255 %d %d' % (
                    i, OP_ATTENTION, op['in_buf'][0], op['buf'], op['param']))
            elif k == 'vfe':
                lines.append('op %d %d %d 255 255 %d %d' % (
                    i, OP_VFE, op['in_buf'][0], op['buf'], op['param']))
            elif k == 'scatter':
                lines.append('op %d %d %d 255 255 %d 0' % (
                    i, OP_SCATTER, op['in_buf'][0], op['buf']))
            elif k == 'pillarize':
                lines.append('op %d %d %d 255 255 255 0' % (i, OP_PILLARIZE, op['in_buf'][0]))
            else:
                raise ConvertError(f'内部错误: 未知 op kind {k}')
        for j, vp in enumerate(self.vfe_params):
            lines.append('vfe %d %d %d %d %d' % (j, vp['cin'], vp['cout'], vp['wseg'], vp['bseg']))
        for j, ap in enumerate(self.attn_params):
            lines.append('attn %d %d %d %s %s' % (
                j, ap['d'], ap['f'], f32_bits_hex(ap['eps']),
                ' '.join(str(s) for s in ap['segs'])))
        if self.pillar is not None:
            g = self.pillar
            lines.append('pillar %d %d %s %d' % (
                g['grid_w'], g['grid_h'],
                ' '.join('%.9g' % v for v in g['voxel'] + g['pcr']), g['max_pts']))
            # geometry <gridH> <gridW> <maxPts> <voxel0..2> <pcr0..5>: 运行时柱几何 (各支不同)
            lines.append('geometry %d %d %d %s' % (
                g['grid_h'], g['grid_w'], g['max_pts'],
                ' '.join('%.9g' % v for v in g['voxel'] + g['pcr'])))
        off = 0
        for i, (name, arr) in enumerate(self.segs):
            lines.append(f'seg {i} {off} {int(arr.size)}')
            off += int(arr.size)
        tensor_shapes = {}
        for name, (b, dt, shp) in self.tensor_entry.items():
            tensor_shapes[b] = (dt, shp)
        for b in range(NNC_NUM_BUF):
            if b in tensor_shapes:
                dt, shp = tensor_shapes[b]
            elif b in self.first_shape:
                dt, shp = 'f32', tuple(self.first_shape[b])
            elif b in self.cap:
                dt, shp = 'f32', (1, 1, self.cap[b])
            else:
                continue
            cap = self.cap.get(b, product(shp))
            lines.append('tensor %d %s %d %d %d %d' % (b, dt, shp[0], shp[1], shp[2], cap))
        for i, b, shp in self.shape_events:
            lines.append('shape %d %d %d %d %d' % (i, b, shp[0], shp[1], shp[2]))
        for name, arr in self.coord_inits.items():
            b = self.buf_of[name]
            seg = next(j for j, (sn, sa) in enumerate(self.segs) if sn == 'coords_' + name.replace('/', '_'))
            lines.append('cinit %d %d %d' % (b, seg, arr.size))
        for name, (b, dt, shp) in self.tensor_entry.items():
            if name in self.graph_inputs:
                lines.append(f'input {b} {dt}')
        out_buf = self.buf_of[self.canon(self.out_name)]
        lines.append(f'output {out_buf}')
        (out / 'trk_model.cfg').write_text('\n'.join(lines) + '\n', newline='\n')

        meta = ['# nn_com 模型包元数据; onnx_to_pack.py 生成',
                f'pack_version {PACK_VERSION}',
                f'weights_bytes {len(wbytes)}',
                f'weights_f32 {int(blob.size)}',
                f'weights_sha256 {sha}',
                f'n_ops {len(self.ops)}',
                f'n_segs {len(self.segs)}',
                f'n_layers {conv_idx}',
                f'n_slayers {sparse_idx}',
                f'n_bufs {len(self.cap)}',
                f'conv_time_ms {elapsed * 1e3:.3f}']
        meta.append(f'pack_name {self.args.name}')
        if self.graph_inputs:
            name = next(iter(self.graph_inputs))
            shp = self.tensor_entry[name][2]
            meta.append('input_shape %d %d %d' % (shp[0], shp[1], shp[2]))
        oshp = self.nnc_shape[self.canon(self.out_name)]
        meta.append('output_shape %d %d %d' % (oshp[0], oshp[1], oshp[2]))
        for key, val in meta_extra.items():
            if isinstance(val, (list, tuple)):
                meta.append(key + ' ' + ' '.join('%.9g' % float(v) for v in val))
            else:
                meta.append(f'{key} %.9g' % float(val))
        (out / 'meta_flat.txt').write_text('\n'.join(meta) + '\n', newline='\n')
        report = dict(generator='onnx_to_pack.py', pack_version=PACK_VERSION,
                      onnx=self.args.onnx, out=str(out), weights_bytes=len(wbytes),
                      weights_f32=int(blob.size), weights_sha256=sha,
                      n_ops=len(self.ops), n_segs=len(self.segs), n_layers=conv_idx,
                      n_slayers=sparse_idx, n_bufs=len(self.cap),
                      convert_time_ms=round(elapsed * 1e3, 3),
                      tensors={name: dict(buf=v[0], dtype=v[1], shape=list(v[2]))
                               for name, v in self.tensor_entry.items()},
                      layers=[o['layer'] for o in self.ops if o['kind'] == 'conv'])
        if self.args.report_json:
            Path(self.args.report_json).write_text(json.dumps(report, indent=2) + '\n')
        return report


def build_meta(args):
    meta = {}
    if args.meta_json:
        raw = json.loads(Path(args.meta_json).read_text())
        for k, v in raw.items():
            meta[k] = v
    for kv in (args.meta or []):
        k, _, v = kv.partition('=')
        parts = [float(x) for x in v.split(',')] if v else [1.0]
        meta[k] = parts if len(parts) > 1 else parts[0]
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description='ONNX → nn_com 模型包')
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default=None)
    ap.add_argument('--input', default=None, help='输入名 (默认第一个)')
    ap.add_argument('--input-shape', default=None, help='C,H,W; 动态输入时必填')
    ap.add_argument('--output', default=None, help='输出名 (默认唯一图输出)')
    ap.add_argument('--layer-names', default=None, help='JSON: ONNX 节点名 → 层名')
    ap.add_argument('--meta-json', default=None, help='JSON: 额外数值标量')
    ap.add_argument('--meta', action='append', default=[], help='key=v1[,v2...]')
    ap.add_argument('--report-json', default=None)
    ap.add_argument('--quant-manifest', default=None, help='冻结 PTQ manifest，生成 typed v2')
    ap.add_argument('--int-sparse-spec', default=None,
                    help='v1 扩展整型稀疏量化 spec JSON (稀疏/稠密量化链, 见 int_sparse_pack.py)')
    ap.add_argument('--int-sparse-dtype', default=None, choices=('u8', 's8', 'u16', 's16'))
    args = ap.parse_args(argv)
    if onnx is None:
        raise SystemExit('需要 onnx 包: /home/admin/anaconda3/bin/python -m pip install onnx')
    if args.name is None:
        args.name = Path(args.onnx).stem
    if args.input_shape:
        args.input_shape = tuple(int(x) for x in args.input_shape.split(','))

    t0 = time.time()
    model = onnx.load(args.onnx)
    vers = [o.version for o in model.opset_import if o.domain in ('', 'ai.onnx')]
    if vers and not (11 <= max(vers) <= 17):
        raise ConvertError(f'ONNX opset {max(vers)} 不在支持范围 11–17')
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as err:  # noqa: BLE001
        print(f'[warn] shape_inference 失败: {err}', file=sys.stderr)
    meta = build_meta(args)
    conv = Conversion(model, args, meta)
    if args.input:
        if args.input not in conv.graph_inputs:
            raise ConvertError(f'输入 {args.input} 不在图输入 {list(conv.graph_inputs)}')
        order = list(conv.graph_inputs)
        order.remove(args.input)
        conv.graph_inputs = {args.input: conv.graph_inputs[args.input], **{k: conv.graph_inputs[k] for k in order}}
    conv.run()
    if args.quant_manifest:
        from quant_pack import write_quant_pack
        report = write_quant_pack(conv, args.quant_manifest, args.out)
    elif args.int_sparse_spec:
        from int_sparse_pack import build_from_conversion
        spec = json.loads(Path(args.int_sparse_spec).read_text())
        conv.assign_buffers()
        report = build_from_conversion(
            conv, spec, args.out,
            dtype=args.int_sparse_dtype or spec.get('dtype', 'u8'), name=args.name)
    else:
        conv.assign_buffers()
        report = conv.write(args.out, time.time() - t0, meta)
    print('[pack] %s ops=%d segs=%d layers=%d slayers=%d bufs=%d weights=%d B (%.3f ms)' % (
        args.out, report['n_ops'], report['n_segs'], report['n_layers'],
        report['n_slayers'], report['n_bufs'], report['weights_bytes'],
        report['convert_time_ms']))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except ConvertError as err:
        print(f'[error] {err}', file=sys.stderr)
        sys.exit(2)
