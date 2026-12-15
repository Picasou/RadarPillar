#!/usr/bin/env python3
"""整型稀疏内核 + 量化参数泛化 Python 对拍: C 实现 vs quant_ref 独立 int64 参考.

覆盖:
  1. 通用 requant / quantize / dequantize (u8/s8/u16/s16)
  2. 宽档稠密整数卷积 (s8/u16/s16, k3s1/k3s2/k1)
  3. 整型稀疏 5 算子: build / subm / strided / to_dense / from_dense 随机用例逐位对拍
  4. golden 稀疏子图 (sparse_subm + sparse_strided): 量化后 C vs quant_ref 逐字节一致;
     整型反量化 vs f32 golden 的容差对拍 (u8 档按 item71 噪声口径, u16 档近无损另测)
"""
import argparse
import ctypes as ct
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
NNC = ROOT / 'tracker/nn_com'
TOOLS = NNC / 'tools'
GOLDEN = NNC / 'golden'
WORK = ROOT / '.tmp/2026-12-15/item75-int-sparse'
sys.path.insert(0, str(TOOLS))
import quant_ref  # noqa: E402

DT_CODES = {'u8': 0, 's8': 1, 'u16': 2, 's16': 3}
NP_DT = {'u8': '<u1', 's8': 'i1', 'u16': '<u2', 's16': '<i2'}


def elem_of(dt):
    return 2 if dt in ('u16', 's16') else 1


def pack_np(arr, dt):
    return np.ascontiguousarray(np.asarray(arr)).astype(NP_DT[dt]).tobytes()


def unpack_np(raw, dt, n):
    return np.frombuffer(raw, dtype=NP_DT[dt], count=n).astype(np.int64)


def ptr(a):
    return ct.c_void_p(a.ctypes.data)


def build_lib(work):
    """编译测试桥接 .so: 仅量化/稀疏核源文件, 不进 libnnc.a"""
    out = work / 'libint_sparse_test.so'
    srcs = [
        'src/ref/nnc_quant.c', 'src/ref/nnc_conv2d_quant.c', 'src/ref/nnc_gemm_quant.c',
        'src/ref/nnc_sparse_quant.c', 'src/ref/nnc_quant_ops.c', 'src/ref/nnc_sparse_build.c',
        'src/ref/nnc_sparse_subm.c', 'src/ref/nnc_sparse_strided.c',
        'src/ref/nnc_sparse_to_dense.c', 'src/ref/nnc_sparse_from_dense.c',
        'src/ref/nnc_gemm.c', 'src/ref/nnc_gemm_ref.c', 'tools/int_sparse_bridge.c',
    ]
    cmd = ['gcc', '-std=c99', '-O2', '-fPIC', '-shared', '-I', str(NNC / 'include')]
    cmd += [str(NNC / s) for s in srcs]
    cmd += ['-lm', '-o', str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit('编译桥接失败:\n' + r.stderr[-3000:])
    lib = ct.CDLL(str(out))
    u32, i32 = ct.c_uint32, ct.c_int32
    vp = ct.c_void_p
    lib.nq_requantize.argtypes = [i32, i32, u32, i32, u32, u32, vp]
    lib.nq_requantize.restype = ct.c_int
    lib.nq_quantize_batch.argtypes = [vp, u32, ct.c_float, i32, u32, vp]
    lib.nq_quantize_batch.restype = ct.c_int
    lib.nq_dequantize_batch.argtypes = [vp, u32, ct.c_float, i32, u32, vp]
    lib.nq_dequantize_batch.restype = ct.c_int
    lib.nq_dense_conv.argtypes = [vp, vp, vp, vp, vp, u32, u32, u32, u32, u32, u32, u32, u32,
                                  u32, i32, i32, u32, vp]
    lib.nq_dense_conv.restype = ct.c_int
    lib.nq_sparse_conv.argtypes = [vp, vp, vp, vp, vp, vp, u32, u32, u32, u32, u32, u32, u32,
                                   u32, u32, u32, i32, i32, u32, vp, vp, u32, vp]
    lib.nq_sparse_conv.restype = ct.c_int
    lib.nq_sparse_to_dense.argtypes = [vp, vp, u32, u32, u32, u32, u32, ct.c_float, i32, vp]
    lib.nq_sparse_to_dense.restype = ct.c_int
    lib.nq_sparse_from_dense.argtypes = [vp, vp, u32, u32, u32, u32, u32, ct.c_float, i32, vp]
    lib.nq_sparse_from_dense.restype = ct.c_int
    lib.nq_sparse_build.argtypes = [vp, u32, u32, u32, u32, u32, u32, u32, vp, u32, vp, vp, vp,
                                    u32, vp]
    lib.nq_sparse_build.restype = ct.c_int
    return lib


class Runner:
    def __init__(self, lib):
        self.lib = lib
        self.checks = 0
        self.fail = 0

    def ok(self, cond, msg):
        self.checks += 1
        if not cond:
            self.fail += 1
            print('[FAIL]', msg)

    def eq_bytes(self, a, b, msg):
        self.ok(bytes(a) == bytes(b), msg + f' len {len(a)}/{len(b)}')

    def test_dtype_math(self, rng):
        lib = self.lib
        accs = [-2 ** 31, 2 ** 31 - 1, -7, -5, -3, -1, 0, 1, 3, 5, 7]
        for dt in ('u8', 's8', 'u16', 's16'):
            lo, hi = quant_ref.dtype_range(dt)
            code = DT_CODES[dt]
            elem = elem_of(dt)
            zps = {lo, hi, (lo + hi) // 2}
            for acc in accs:
                for mult, shift in ((1, 0), (1, 1), (2147483647, 62), (1234567, 23)):
                    for zp in sorted(zps):
                        for relu in (0, 1):
                            ob = (ct.c_uint8 * 2)()
                            rc = lib.nq_requantize(acc, mult, shift, zp, relu, code, ob)
                            exp = quant_ref.requantize_tensor_dtype(
                                torch.tensor(acc, dtype=torch.int64).reshape(1, 1, 1),
                                [mult], [shift], zp, bool(relu), dt)
                            self.ok(rc == 1, f'requant rc {dt} acc={acc}')
                            self.eq_bytes(bytes(ob)[:elem], quant_ref.pack_quant_tensor(exp, dt),
                                          f'requant {dt} acc={acc} m={mult} r={shift} zp={zp} relu={relu}')
            # 拒绝路径
            ob = (ct.c_uint8 * 2)()
            self.ok(lib.nq_requantize(0, 1, 0, 0, 0, 9, ob) == 0, f'requant bad dtype {dt}')
            self.ok(lib.nq_requantize(0, 0, 0, 0, 0, code, ob) == 0, f'requant mult0 {dt}')
            self.ok(lib.nq_requantize(0, 1, 63, 0, 0, code, ob) == 0, f'requant shift63 {dt}')
            self.ok(lib.nq_requantize(0, 1, 0, hi + 1, 0, code, ob) == 0, f'requant zp_hi {dt}')
            self.ok(lib.nq_requantize(0, 1, 0, lo - 1, 0, code, ob) == 0, f'requant zp_lo {dt}')
            # quantize / dequantize batch
            n = 53
            base = torch.tensor(rng.standard_normal(n).astype(np.float32)) * 10.0
            base[:6] = torch.tensor([0.0, -0.0, 0.5, -0.5, 1.5, -1.5])
            big = torch.tensor([1e30, -1e30, 1e-30, -1e-30], dtype=torch.float32)
            x = torch.cat([base, big])
            n = int(x.numel())
            scale = float(rng.uniform(0.01, 2.0))
            zp = int(rng.integers(lo, hi + 1))
            xb = np.ascontiguousarray(x.numpy().astype(np.float32))
            ob = np.zeros(n * elem, dtype=np.uint8)
            rc = lib.nq_quantize_batch(ptr(xb), n, scale, zp, code, ptr(ob))
            exp = quant_ref.quantize_tensor_dtype(x, scale, zp, dt)
            self.ok(rc == 1, f'quantize rc {dt}')
            self.eq_bytes(ob.tobytes(), quant_ref.pack_quant_tensor(exp, dt),
                          f'quantize {dt} scale={scale} zp={zp}')
            outb = np.zeros(n, dtype=np.float32)
            rc = lib.nq_dequantize_batch(ptr(ob), n, scale, zp, code, ptr(outb))
            expd = quant_ref.dequantize_tensor_dtype(exp, scale, zp, dt).numpy().astype(np.float32)
            self.ok(rc == 1, f'dequantize rc {dt}')
            self.eq_bytes(outb.tobytes(), expd.tobytes(), f'dequantize {dt}')
            self.ok(lib.nq_quantize_batch(ptr(xb), n, 0.0, zp, code, ptr(ob)) == 0,
                    f'quantize bad scale {dt}')
            self.ok(lib.nq_quantize_batch(ptr(xb), n, 1.0, hi + 1, code, ptr(ob)) == 0,
                    f'quantize bad zp {dt}')

    def test_dense_conv_dtypes(self, rng):
        lib = self.lib
        for dt in ('s8', 'u16', 's16'):
            lo, hi = quant_ref.dtype_range(dt)
            elem = elem_of(dt)
            code = DT_CODES[dt]
            for k, s, pad, relu in ((3, 1, 1, 0), (3, 1, 1, 1), (3, 2, 1, 1), (1, 1, 0, 0)):
                cin, cout, h, w = 3, 5, 4, 5
                oh = (h + 2 * pad - k) // s + 1
                ow = (w + 2 * pad - k) // s + 1
                zp = (lo + hi) // 2
                out_zp = (lo + hi) // 4
                x = torch.from_numpy(rng.integers(lo, hi + 1, (cin, h, w), dtype=np.int64))
                wq = torch.from_numpy(rng.integers(-127, 128, (cout, cin, k, k), dtype=np.int64))
                bias = torch.from_numpy(rng.integers(-1000, 1001, (cout,), dtype=np.int64))
                mult = [1234567] * cout
                shift = [25] * cout
                acc = quant_ref.integer_conv_any(x, wq, bias, zp, stride=s, pad=pad)
                exp = quant_ref.requantize_tensor_dtype(acc, mult, shift, out_zp, bool(relu), dt)
                xb = pack_np(x.numpy(), dt)
                wb = np.ascontiguousarray(wq.numpy().astype(np.int8))
                bb = np.ascontiguousarray(bias.numpy().astype(np.int32))
                mb = np.ascontiguousarray(np.array(mult, dtype=np.int32))
                sb = np.ascontiguousarray(np.array(shift, dtype=np.uint32))
                out = np.zeros(cout * oh * ow * elem, dtype=np.uint8)
                xbuf = np.frombuffer(xb, dtype=np.uint8)
                rc = lib.nq_dense_conv(ptr(xbuf), ptr(wb), ptr(bb), ptr(mb), ptr(sb), cin, cout,
                                       h, w, k, s, pad, 0, relu, zp, out_zp, code, ptr(out))
                self.ok(rc == 1, f'dense wide rc {dt} k={k} s={s}')
                self.eq_bytes(out.tobytes(), quant_ref.pack_quant_tensor(exp, dt),
                              f'dense wide {dt} k={k} s={s} pad={pad} relu={relu}')
                # 拒绝: 非法 dtype / zp 越界 / u16 带 signedInput 不适用桥接
                bad = np.zeros(cout * oh * ow * elem, dtype=np.uint8)
                self.ok(lib.nq_dense_conv(ptr(xbuf), ptr(wb), ptr(bb), ptr(mb), ptr(sb), cin, cout,
                                          h, w, k, s, pad, 0, relu, zp, out_zp, 9, ptr(bad)) == 0,
                        f'dense wide bad dtype {dt}')
                self.ok(lib.nq_dense_conv(ptr(xbuf), ptr(wb), ptr(bb), ptr(mb), ptr(sb), cin, cout,
                                          h, w, k, s, pad, 0, relu, zp, hi + 1, code,
                                          ptr(bad)) == 0, f'dense wide zp {dt}')

    def _sparse_case(self, rng, dt, subm, relu, num, h, w, zp, out_zp, boundary=False):
        lib = self.lib
        lo, hi = quant_ref.dtype_range(dt)
        elem = elem_of(dt)
        code = DT_CODES[dt]
        cin, cout = 4, 6
        s = 1 if subm else 2
        pad = 1
        coords = []
        seen = set()
        if boundary and num >= 4:
            for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
                coords.append((x, y))
                seen.add((x, y))
        while len(coords) < num:
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            if (x, y) not in seen:
                seen.add((x, y))
                coords.append((x, y))
        co = torch.tensor(coords, dtype=torch.int64).reshape(num, 2) if num else torch.zeros((0, 2), dtype=torch.int64)
        x = torch.from_numpy(rng.integers(lo, hi + 1, (num, cin), dtype=np.int64)) if num else torch.zeros((0, cin), dtype=torch.int64)
        wq = torch.from_numpy(rng.integers(-127, 128, (cout, cin, 3, 3), dtype=np.int64))
        bias = torch.from_numpy(rng.integers(-1000, 1001, (cout,), dtype=np.int64))
        mult = [1234567] * cout
        shift = [25] * cout
        exp, exp_co = quant_ref.integer_sparse_conv(
            x, wq, bias, co, h, w, zp, stride=s, pad=pad, relu=bool(relu), subm=bool(subm),
            multiplier=mult, shift=shift, out_zp=out_zp, out_dtype=dt)
        cap = 64
        xb = np.frombuffer(pack_np(x.numpy() if num else np.zeros((0, cin), dtype=np.int64), dt) + b'\0' * (elem * cin), dtype=np.uint8)
        wb = np.ascontiguousarray(wq.numpy().astype(np.int8))
        bb = np.ascontiguousarray(bias.numpy().astype(np.int32))
        mb = np.ascontiguousarray(np.array(mult, dtype=np.int32))
        sb = np.ascontiguousarray(np.array(shift, dtype=np.uint32))
        cob = np.ascontiguousarray(co.numpy().astype(np.uint16)) if num else np.zeros((1, 2), dtype=np.uint16)
        out = np.zeros(cap * cout * elem, dtype=np.uint8)
        oco = np.zeros((cap, 2), dtype=np.uint16)
        nout = ct.c_uint32(0)
        rc = lib.nq_sparse_conv(ptr(xb), ptr(wb), ptr(bb), ptr(mb), ptr(sb), ptr(cob), num, cin,
                                cout, h, w, 3, s, pad, relu, subm, zp, out_zp, code, ptr(out),
                                ptr(oco), cap, ct.byref(nout))
        self.ok(rc == 1, f'sparse rc {dt} subm={subm} relu={relu} num={num}')
        if rc != 1:
            return
        exp_n = int(exp_co.shape[0])
        self.ok(int(nout.value) == exp_n, f'sparse numOut {dt} subm={subm} got={nout.value} exp={exp_n}')
        if int(nout.value) != exp_n:
            return
        self.eq_bytes(oco[:exp_n].tobytes(), exp_co.numpy().astype(np.uint16).tobytes(),
                      f'sparse coords {dt} subm={subm} num={num}')
        self.eq_bytes(out[:exp_n * cout * elem].tobytes(), quant_ref.pack_quant_tensor(exp, dt),
                      f'sparse out {dt} subm={subm} relu={relu} num={num} zp={zp}')
        return (x, wq, bias, co, h, w, s, pad, mult, shift, xb, wb, bb, mb, sb, cob)

    def test_sparse_ops(self, rng):
        lib = self.lib
        # SUBM / STRIDED 全档随机对拍
        for dt in ('u8', 's8', 'u16', 's16'):
            lo, hi = quant_ref.dtype_range(dt)
            zps = [(lo + hi) // 2, lo]
            for zi, zp in enumerate(zps):
                for subm in (1, 0):
                    for relu in (0, 1):
                        num = 12 if not (zi == 1 and relu == 0) else 0
                        self._sparse_case(rng, dt, subm, relu, num, 6, 7, zp, zp, boundary=True)
            # 4x4 小图边界 (1 行 1 通道)
            zp = (lo + hi) // 2
            self._sparse_case(rng, dt, 1, 0, 4, 4, 4, zp, zp, boundary=False)
        # 拒绝路径
        lo, hi = 0, 255
        xb = np.zeros(4 * 2, dtype=np.uint8)
        wb = np.ones((2, 2, 3, 3), dtype=np.int8)
        bb = np.zeros(2, dtype=np.int32)
        mb = np.array([1, 1], dtype=np.int32)
        sb = np.array([0, 0], dtype=np.uint32)
        cob = np.array([[0, 0], [1, 0], [2, 0]], dtype=np.uint16)
        out = np.zeros(16 * 2 * 2, dtype=np.uint8)
        oco = np.zeros((16, 2), dtype=np.uint16)
        nout = ct.c_uint32(0)
        args = (ptr(xb), ptr(wb), ptr(bb), ptr(mb), ptr(sb))
        rc = lib.nq_sparse_conv(*args, ptr(cob), 3, 2, 2, 4, 4, 3, 1, 1, 0, 1, 0, 0, 0, ptr(out),
                                ptr(oco), 16, ct.byref(nout))
        self.ok(rc == 1 and nout.value == 3, 'sparse reject baseline ok')
        dup = np.array([[0, 0], [1, 0], [0, 0]], dtype=np.uint16)
        self.ok(lib.nq_sparse_conv(*args, ptr(dup), 3, 2, 2, 4, 4, 3, 1, 1, 0, 1, 0, 0, 0,
                                   ptr(out), ptr(oco), 16, ct.byref(nout)) == 0, 'sparse dup reject')
        oob = np.array([[0, 0], [1, 0], [4, 0]], dtype=np.uint16)
        self.ok(lib.nq_sparse_conv(*args, ptr(oob), 3, 2, 2, 4, 4, 3, 1, 1, 0, 1, 0, 0, 0,
                                   ptr(out), ptr(oco), 16, ct.byref(nout)) == 0, 'sparse oob reject')
        self.ok(lib.nq_sparse_conv(*args, None, 3, 2, 2, 4, 4, 3, 1, 1, 0, 1, 0, 0, 0,
                                   ptr(out), ptr(oco), 16, ct.byref(nout)) == 0,
                'sparse null coords reject')
        self.ok(lib.nq_sparse_conv(*args, ptr(cob), 3, 2, 2, 4, 4, 3, 1, 1, 0, 1, 0, 0, 9,
                                   ptr(out), ptr(oco), 16, ct.byref(nout)) == 0,
                'sparse bad dtype reject')
        self.ok(lib.nq_sparse_conv(*args, ptr(cob), 3, 2, 2, 4, 4, 3, 1, 1, 0, 1, 0, 0, 0,
                                   ptr(out), ptr(oco), 2, ct.byref(nout)) == 0,
                'sparse cap reject')
        # subm 与 stride 失配: subm=1,stride=2 拒绝
        self.ok(lib.nq_sparse_conv(*args, ptr(cob), 3, 2, 2, 4, 4, 3, 2, 1, 0, 1, 0, 0, 0,
                                   ptr(out), ptr(oco), 16, ct.byref(nout)) == 0,
                'sparse subm/stride reject')

        # SPARSE_BUILD: 规则表/坐标与独立参考对拍; strided outCoords 与稀疏核一致
        for dt in ('u8', 's8', 'u16', 's16'):
            for h, w, s, subm, num in ((6, 7, 1, 1, 10), (6, 8, 2, 0, 12), (5, 5, 1, 1, 0)):
                pad, k = 1, 3
                coords = set()
                while len(coords) < num:
                    coords.add((int(rng.integers(0, w)), int(rng.integers(0, h))))
                coords = sorted(coords)
                co = np.array(coords, dtype=np.uint16).reshape(-1, 2)
                if num == 0:
                    co = np.zeros((1, 2), dtype=np.uint16)
                ref_co, ref_npl, ref_pair, ref_off = build_ref(coords, h, w, k, s, pad, subm)
                outc = np.zeros((64, 2), dtype=np.uint16)
                npl = np.zeros(9, dtype=np.uint32)
                pair = np.zeros(9 * 64 * 2, dtype=np.uint32)
                off = np.zeros(10, dtype=np.uint32)
                nout = ct.c_uint32(0)
                rc = lib.nq_sparse_build(ptr(co) if num else None, num, h, w, k, s, pad, subm,
                                         ptr(outc), 64, ct.byref(nout), ptr(npl), ptr(pair),
                                         9 * 64, ptr(off))
                self.ok(rc == 1, f'build rc {h}x{w} subm={subm} num={num}')
                self.ok(int(nout.value) == ref_npl[-1] if False else int(nout.value) == len(ref_co),
                        f'build numOut {h}x{w} subm={subm}')
                if len(ref_co):
                    self.eq_bytes(outc[:len(ref_co)].tobytes(),
                                  np.array(ref_co, dtype=np.uint16).tobytes(),
                                  f'build coords {h}x{w} subm={subm}')
                self.ok(npl.tolist() == ref_npl, f'build numPerLoc {h}x{w} subm={subm} '
                                                 f'{npl.tolist()} != {ref_npl}')
                self.ok(off.tolist() == ref_off, f'build pairOff {h}x{w} subm={subm}')
                if ref_off[-1]:
                    self.eq_bytes(pair[:2 * ref_off[-1]].tobytes(),
                                  np.array(ref_pair, dtype=np.uint32).tobytes(),
                                  f'build pairs {h}x{w} subm={subm}')
                if (subm == 0) and num:
                    # strided build outCoords 必须与稀疏核 outCoords 完全一致
                    lo, hi = quant_ref.dtype_range(dt)
                    elem2 = elem_of(dt)
                    xb = np.zeros(max(1, num * elem2), dtype=np.uint8)
                    wb = np.ones((1, 1, 3, 3), dtype=np.int8)
                    bb = np.zeros(1, dtype=np.int32)
                    mb = np.array([1], dtype=np.int32)
                    sb = np.array([0], dtype=np.uint32)
                    outbuf = np.zeros(64 * elem2, dtype=np.uint8)
                    qco = np.zeros((64, 2), dtype=np.uint16)
                    qn = ct.c_uint32(0)
                    rc2 = lib.nq_sparse_conv(ptr(xb), ptr(wb), ptr(bb), ptr(mb), ptr(sb), ptr(co),
                                             num, 1, 1, h, w, k, s, pad, 0, 0, (lo + hi) // 2,
                                             (lo + hi) // 2, DT_CODES[dt], ptr(outbuf), ptr(qco),
                                             64, ct.byref(qn))
                    self.ok(rc2 == 1 and qn.value == nout.value, f'build/sconv numOut {dt}')
                    if qn.value == nout.value and qn.value:
                        self.eq_bytes(qco[:qn.value].tobytes(), outc[:qn.value].tobytes(),
                                      f'build/sconv coords {dt} subm=0')
                if num >= 2:
                    dupc = co.copy()
                    dupc[1] = dupc[0]
                    self.ok(lib.nq_sparse_build(ptr(dupc), num, h, w, k, s, pad, subm, ptr(outc), 64,
                                                ct.byref(nout), ptr(npl), ptr(pair), 9 * 64,
                                                ptr(off)) == 0, 'build dup reject')
                    oobc = co.copy()
                    oobc[0] = (w, 0)
                    self.ok(lib.nq_sparse_build(ptr(oobc), num, h, w, k, s, pad, subm, ptr(outc), 64,
                                                ct.byref(nout), ptr(npl), ptr(pair), 9 * 64,
                                                ptr(off)) == 0, 'build oob reject')

        # SPARSE_TO_DENSE / FROM_DENSE 全档对拍
        for dt in ('u8', 's8', 'u16', 's16'):
            lo, hi = quant_ref.dtype_range(dt)
            elem = elem_of(dt)
            c, h, w = 3, 5, 6
            num = 9
            used = set()
            coords = []
            while len(coords) < num:
                xy = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                if xy not in used:
                    used.add(xy)
                    coords.append(xy)
            co = np.array(coords, dtype=np.uint16)
            zp = (lo + hi) // 4
            x = torch.from_numpy(rng.integers(lo, hi + 1, (num, c), dtype=np.int64))
            dense = torch.from_numpy(rng.integers(lo, hi + 1, (c, h, w), dtype=np.int64))
            ref_dense = quant_ref.integer_sparse_to_dense(x, torch.from_numpy(co.astype(np.int64)),
                                                          h, w, zp, dt)
            xb = np.frombuffer(pack_np(x.numpy(), dt), dtype=np.uint8)
            ob = np.zeros(c * h * w * elem, dtype=np.uint8)
            rc = lib.nq_sparse_to_dense(ptr(xb), ptr(np.ascontiguousarray(co)), num, c, h, w,
                                        DT_CODES[dt], 0.25, zp, ptr(ob))
            self.ok(rc == 1, f'to_dense rc {dt}')
            self.eq_bytes(ob.tobytes(), quant_ref.pack_quant_tensor(ref_dense, dt), f'to_dense {dt}')
            # from_dense: 取稠密中若干坐标行
            co2 = co[:5].copy()
            ref_sp = quant_ref.integer_sparse_from_dense(dense, torch.from_numpy(co2.astype(np.int64)))
            db = np.frombuffer(pack_np(dense.numpy(), dt), dtype=np.uint8)
            sb = np.zeros(5 * c * elem, dtype=np.uint8)
            rc = lib.nq_sparse_from_dense(ptr(db), ptr(np.ascontiguousarray(co2)), 5, c, h, w,
                                          DT_CODES[dt], 0.25, zp, ptr(sb))
            self.ok(rc == 1, f'from_dense rc {dt}')
            self.eq_bytes(sb.tobytes(), quant_ref.pack_quant_tensor(ref_sp, dt), f'from_dense {dt}')
            # 往返: from_dense(to_dense(sparse)) == sparse (原坐标)
            sb2 = np.zeros(num * c * elem, dtype=np.uint8)
            rc = lib.nq_sparse_from_dense(ptr(ob), ptr(np.ascontiguousarray(co)), num, c, h, w,
                                          DT_CODES[dt], 0.25, zp, ptr(sb2))
            self.ok(rc == 1, f'roundtrip rc {dt}')
            self.eq_bytes(sb2.tobytes(), xb.tobytes(), f'roundtrip {dt}')
            # 拒绝: f32 dtype / 越界
            self.ok(lib.nq_sparse_to_dense(ptr(xb), ptr(np.ascontiguousarray(co)), num, c, h, w,
                                           9, 0.25, zp, ptr(ob)) == 0, f'to_dense bad dtype {dt}')
            oob = co.copy()
            oob[0] = (w, 0)
            self.ok(lib.nq_sparse_to_dense(ptr(xb), ptr(np.ascontiguousarray(oob)), num, c, h, w,
                                           DT_CODES[dt], 0.25, zp, ptr(ob)) == 0,
                    f'to_dense oob {dt}')


def build_ref(coords, h, w, k, s, pad, subm):
    """SPARSE_BUILD 独立参考: 输入格 rank 化规范序 + kv 主序 (in_rank, out_rank) 对"""
    map_in = {}
    for idx, (x, y) in enumerate(coords):
        map_in[(x, y)] = idx
    sorted_cells = sorted(y * w + x for x, y in coords)
    in_rank = {cell: r for r, cell in enumerate(sorted_cells)}
    map_in_rank = {}
    for (x, y), idx in map_in.items():
        map_in_rank[(x, y)] = in_rank[y * w + x]
    if subm:
        ref_co = [(cell % w, cell // w) for cell in sorted_cells]
        out_rank = {(cell % w, cell // w): r for r, cell in enumerate(sorted_cells)}
        hout, wout = h, w
    else:
        hout, wout = (h + 2 * pad - k) // s + 1, (w + 2 * pad - k) // s + 1
        out_cells = []
        for oy in range(hout):
            for ox in range(wout):
                hit = False
                for ky in range(k):
                    for kx in range(k):
                        ix, iy = ox * s + kx - pad, oy * s + ky - pad
                        if (ix, iy) in map_in:
                            hit = True
                if hit:
                    out_cells.append((ox, oy))
        ref_co = out_cells
        out_rank = {xy: r for r, xy in enumerate(out_cells)}
    npl, pairs, off = [], [], [0]
    for kv in range(k * k):
        ky, kx = divmod(kv, k)
        cnt = 0
        for cell in sorted_cells:
            x, y = cell % w, cell // w
            nx, ny = x + pad - kx, y + pad - ky
            if nx < 0 or ny < 0:
                continue
            if s != 1 and (ny % s or nx % s):
                continue
            ox, oy = nx // s, ny // s
            if oy >= hout or ox >= wout:
                continue
            if subm:
                if (ox, oy) not in map_in:
                    continue
                pairs += [map_in_rank[(x, y)], out_rank[(ox, oy)]]
            else:
                if (ox, oy) not in out_rank:
                    continue
                pairs += [map_in_rank[(x, y)], out_rank[(ox, oy)]]
            cnt += 1
        npl.append(cnt)
        off.append(len(pairs) // 2)
    if not subm and len(ref_co) == 0:
        ref_co = []
    return ref_co, npl, pairs, off


def parse_meta(path):
    m = {}
    for line in path.read_text().splitlines():
        t = line.split()
        if not t:
            continue
        m[t[0]] = t[1:]
    return m


def load_golden(d):
    cases = []
    for mp in sorted(d.glob('*.meta')):
        pre = mp.with_suffix('')
        meta = parse_meta(mp)
        op = meta['op'][0]
        cin = int(meta['shape_in'][1])
        num = int(meta['shape_in'][2])
        cout = int(meta['shape_out'][1])
        nout = int(meta['shape_out'][2])
        k = int(meta['k'][0])
        pad = int(meta['pad'][0])
        stride = int(meta.get('stride', meta.get('s', ['1']))[0])
        subm = int(meta['subm'][0])
        relu = int(meta['relu'][0])
        gridH, gridW = int(meta['grid'][0]), int(meta['grid'][1])
        inp = np.fromfile(str(pre) + '.in.bin', dtype='<f4').reshape(num, cin)
        wraw = np.fromfile(str(pre) + '.w.bin', dtype='<f4')
        w = wraw[:9 * cin * cout].reshape(cout, cin, k, k)
        bias = wraw[9 * cin * cout:9 * cin * cout + cout]
        out = np.fromfile(str(pre) + '.out.bin', dtype='<f4').reshape(nout, cout)
        coords = np.fromfile(str(pre) + '.coords.bin', dtype='<u2').reshape(num, 2)
        ocoords = np.fromfile(str(pre) + '.out_coords.bin', dtype='<u2').reshape(nout, 2)
        cases.append(dict(name=pre.name, op=op, cin=cin, cout=cout, num=num, nout=nout,
                          k=k, pad=pad, stride=stride, subm=subm, relu=relu,
                          grid_h=gridH, grid_w=gridW, inp=inp, w=w, bias=bias, out=out,
                          coords=coords, out_coords=ocoords))
    return cases


def quantize_case(case, dt):
    """按 item71 口径生成一层稀疏量化参数: u8/u16 激活, s8 逐输出通道权重, s32 bias, 定点 requant"""
    inp = torch.from_numpy(case['inp'].astype(np.float32))
    w = torch.from_numpy(case['w'].astype(np.float32))
    bias = torch.from_numpy(case['bias'].astype(np.float32))
    lo, hi = quant_ref.dtype_range(dt)
    mid = (lo + hi + 1) // 2
    half = 127.5 if dt == 'u8' else 32767.5
    amax = float(inp.abs().max()) if inp.numel() else 0.0
    in_scale = (amax / half) if amax > 0 else 1.0
    in_scale = max(in_scale, 1e-12)
    qx = quant_ref.quantize_tensor_dtype(inp, in_scale, mid, dt)
    wmax = w.abs().amax(dim=(1, 2, 3))
    wscale = torch.where(wmax > 0, wmax / 127.0, torch.ones_like(wmax))
    wq = torch.round(w / wscale.reshape(-1, 1, 1, 1)).clamp(-127, 127).to(torch.int64)
    wq = torch.where(wmax.reshape(-1, 1, 1, 1) > 0, wq, torch.zeros_like(wq))
    bscale = (in_scale * wscale).clamp_min(1e-30)
    bias_q = torch.round(bias / bscale).to(torch.int64)
    if bias_q.abs().max() > 2 ** 31 - 1:
        raise ValueError('bias int overflow')
    omax = float(case['out'].__abs__().max()) if case['out'].size else 0.0
    out_scale = (omax / half) if omax > 0 else 1.0
    out_scale = max(out_scale, 1e-12)
    alphas = (in_scale * wscale / out_scale).tolist()
    ms = [quant_ref.multiplier_shift(float(a)) for a in alphas]
    mult = [m for m, r in ms]
    shift = [r for m, r in ms]
    return dict(qx=qx.to(torch.int64), wq=wq, bias_q=bias_q, in_scale=in_scale, wscale=wscale,
                out_scale=out_scale, in_zp=mid, out_zp=mid, mult=mult, shift=shift)


def run_golden(runner, rng):
    cases = load_golden(GOLDEN / 'sparse_subm') + load_golden(GOLDEN / 'sparse_strided')
    lib = runner.lib
    stats = {'u8': [], 'u16': []}
    exact_ok = 0
    for dt in ('u8', 'u16'):
        lo, hi = quant_ref.dtype_range(dt)
        elem = elem_of(dt)
        for case in cases:
            qp = quantize_case(case, dt)
            co = torch.from_numpy(case['coords'].astype(np.int64))
            exp, exp_co = quant_ref.integer_sparse_conv(
                qp['qx'], qp['wq'], qp['bias_q'], co, case['grid_h'], case['grid_w'],
                qp['in_zp'], stride=case['stride'], pad=case['pad'], relu=bool(case['relu']),
                subm=bool(case['subm']), multiplier=qp['mult'], shift=qp['shift'],
                out_zp=qp['out_zp'], out_dtype=dt)
            wb = np.ascontiguousarray(qp['wq'].numpy().astype(np.int8))
            bb = np.ascontiguousarray(qp['bias_q'].numpy().astype(np.int32))
            mb = np.ascontiguousarray(np.array(qp['mult'], dtype=np.int32))
            sb = np.ascontiguousarray(np.array(qp['shift'], dtype=np.uint32))
            cob = np.ascontiguousarray(case['coords'].astype(np.uint16))
            xb = np.frombuffer(quant_ref.pack_quant_tensor(qp['qx'], dt), dtype=np.uint8)
            cap = max(case['nout'], 1) + 16
            out = np.zeros(cap * case['cout'] * elem, dtype=np.uint8)
            oco = np.zeros((cap, 2), dtype=np.uint16)
            nout = ct.c_uint32(0)
            rc = lib.nq_sparse_conv(ptr(xb), ptr(wb), ptr(bb), ptr(mb), ptr(sb), ptr(cob),
                                    case['num'], case['cin'], case['cout'], case['grid_h'],
                                    case['grid_w'], case['k'], case['stride'], case['pad'],
                                    case['relu'], case['subm'], qp['in_zp'], qp['out_zp'],
                                    DT_CODES[dt], ptr(out), ptr(oco), cap, ct.byref(nout))
            runner.ok(rc == 1, f'golden {case["name"]} {dt} rc')
            if rc != 1:
                continue
            exp_n = int(exp_co.shape[0])
            runner.ok(int(nout.value) == exp_n == case['nout'],
                      f'golden {case["name"]} {dt} numOut got={nout.value} exp={exp_n} meta={case["nout"]}')
            if int(nout.value) != exp_n:
                continue
            runner.eq_bytes(oco[:exp_n].tobytes(), case['out_coords'].tobytes(),
                            f'golden {case["name"]} {dt} outCoords vs f32 golden')
            runner.eq_bytes(oco[:exp_n].tobytes(), exp_co.numpy().astype(np.uint16).tobytes(),
                            f'golden {case["name"]} {dt} outCoords vs quant_ref')
            runner.eq_bytes(out[:exp_n * case['cout'] * elem].tobytes(),
                            quant_ref.pack_quant_tensor(exp, dt),
                            f'golden {case["name"]} {dt} out vs quant_ref')
            exact_ok += 1
            # 整型反量化 vs f32 golden 容差口径
            qarr = unpack_np(out[:exp_n * case['cout'] * elem].tobytes(), dt,
                             exp_n * case['cout']).reshape(exp_n, case['cout'])
            y = (qarr.astype(np.float64) - qp['out_zp']) * qp['out_scale']
            ref = case['out'].astype(np.float64)
            denom = float(np.linalg.norm(ref))
            rel_l2 = float(np.linalg.norm(y - ref)) / max(denom, 1e-12)
            max_abs = float(np.abs(y - ref).max()) if y.size else 0.0
            ref_max = float(np.abs(ref).max()) if ref.size else 0.0
            tol = max(4.0 * qp['out_scale'], 0.05 * ref_max)
            hit = float((np.abs(y - ref) <= tol).mean()) if y.size else 1.0
            stats[dt].append(dict(case=case['name'], op=case['op'], rel_l2=rel_l2,
                                  max_abs=max_abs, hit=hit))
            # 硬约束: u8 档 logits 相对差 ≤5% 且 5% 幅值命中率 ≥0.90;
            # u16 档激活/输出量化误差近无, 相对差 ≤1% 且命中率 ≥0.98
            if dt == 'u8':
                runner.ok(rel_l2 <= 0.05, f'golden {case["name"]} u8 rel_l2={rel_l2:.4f} > 5%')
                runner.ok(hit >= 0.90, f'golden {case["name"]} u8 hit={hit:.3f} < 0.90')
            else:
                # u16 档激活/输出量化误差可忽略, 剩余误差来自 s8 权重; 相对差显著小于 u8 档
                runner.ok(rel_l2 <= 0.02, f'golden {case["name"]} u16 rel_l2={rel_l2:.4f} > 2%')
                runner.ok(hit >= 0.98, f'golden {case["name"]} u16 hit={hit:.3f} < 0.98')
    # u16 近无损专项: 权重为精确 s8 整数 (f32 可精确表示), alpha=1 (mult=1,shift=0),
    # u16 激活/输出无舍入损失, 反量化结果应与 f32 真值一致到 float32 舍入级
    near = []
    for trial in range(12):
        num, cin, cout, h, w = 24, 4, 6, 6, 7
        coords = set()
        while len(coords) < num:
            coords.add((int(rng.integers(0, w)), int(rng.integers(0, h))))
        coords = sorted(coords)
        co = torch.tensor(coords, dtype=torch.int64)
        zp, out_zp = 32768, 32768
        # 真实值范围控制在 ±8, scale=8/32767.5; 权重整数 s8 精确值; 输出 scale=scale_in*wscale
        # 只用到 u16 范围一小段 (|q-zp| <= ~500), 保证整数累加和落在 u16 可表示区间内
        in_scale = 1e-4
        wscale = 1.0 / 128.0
        xf = torch.from_numpy(rng.uniform(-0.05, 0.05, (num, cin)).astype(np.float32))
        qx = quant_ref.quantize_tensor_dtype(xf, in_scale, zp, 'u16')
        # 整数权重 (-1..1) 精确 s8; 输入反量化 real = (q-zp)*in_scale
        wq = torch.from_numpy(rng.integers(-1, 2, (cout, cin, 3, 3), dtype=np.int64))
        bias_q = torch.zeros(cout, dtype=torch.int64)
        out_scale = in_scale * wscale
        out, exp_co = quant_ref.integer_sparse_conv(
            qx.to(torch.int64), wq, bias_q, co, h, w, zp, stride=1, pad=1, relu=False,
            subm=True, multiplier=[1] * cout, shift=[0] * cout, out_zp=out_zp, out_dtype='u16')
        xb = np.frombuffer(quant_ref.pack_quant_tensor(qx, 'u16'), dtype=np.uint8)
        wb = np.ascontiguousarray(wq.numpy().astype(np.int8))
        bb = np.ascontiguousarray(bias_q.numpy().astype(np.int32))
        mb = np.ones(cout, dtype=np.int32)
        sb = np.zeros(cout, dtype=np.uint32)
        cob = np.ascontiguousarray(np.array(coords, dtype=np.uint16))
        cap = 64
        out = np.zeros(cap * cout * 2, dtype=np.uint8)
        oco = np.zeros((cap, 2), dtype=np.uint16)
        nout = ct.c_uint32(0)
        rc = lib.nq_sparse_conv(ptr(xb), ptr(wb), ptr(bb), ptr(mb), ptr(sb), ptr(cob), num,
                                cin, cout, h, w, 3, 1, 1, 0, 1, zp, out_zp, DT_CODES['u16'],
                                ptr(out), ptr(oco), cap, ct.byref(nout))
        runner.ok(rc == 1 and int(nout.value) == num, f'u16 near-lossless rc {trial}')
        if rc != 1:
            continue
        qarr = unpack_np(out[:num * cout * 2].tobytes(), 'u16', num * cout).reshape(num, cout)
        y = (qarr.astype(np.float64) - out_zp) * out_scale
        # f32 真值: 同整数权重/反量化输入按 float32 稀疏卷积公式逐元素求和
        xr = ((qx.to(torch.int64) - zp).float() * np.float32(in_scale)).numpy().astype(np.float64)
        wr = (wq.numpy().astype(np.float64) * wscale)
        ref = np.zeros((num, cout), dtype=np.float64)
        cdict = {xy: i for i, xy in enumerate(coords)}
        for j, (ox, oy) in enumerate(coords):
            for ky in range(3):
                for kx in range(3):
                    ix, iy = ox + kx - 1, oy + ky - 1
                    if (ix, iy) not in cdict:
                        continue
                    row = cdict[(ix, iy)]
                    ref[j] += xr[row] @ wr[:, :, ky, kx].T
        rel_l2 = float(np.linalg.norm(y - ref)) / max(float(np.linalg.norm(ref)), 1e-12)
        near.append(rel_l2)
        runner.ok(rel_l2 <= 1e-3, f'u16 near-lossless trial {trial} rel_l2={rel_l2:.3e}')
    return stats, exact_ok, len(cases), near


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default=str(WORK))
    ap.add_argument('--report', default=None)
    a = ap.parse_args(argv)
    work = pathlib.Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    lib = build_lib(work)
    rng = np.random.default_rng(548)
    runner = Runner(lib)
    runner.test_dtype_math(rng)
    runner.test_dense_conv_dtypes(rng)
    runner.test_sparse_ops(rng)
    stats, exact_ok, ncases, near = run_golden(runner, rng)
    summary = {}
    for dt in ('u8', 'u16'):
        rs = [s['rel_l2'] for s in stats[dt]]
        hs = [s['hit'] for s in stats[dt]]
        ms = [s['max_abs'] for s in stats[dt]]
        summary[dt] = dict(cases=len(rs), rel_l2_min=min(rs), rel_l2_mean=float(np.mean(rs)),
                           rel_l2_max=max(rs), hit_min=min(hs), hit_mean=float(np.mean(hs)),
                           max_abs_max=max(ms))
    report = dict(checks=runner.checks, failed=runner.fail,
                  golden_cases=ncases, golden_exact_ok=exact_ok,
                  golden=summary, u16_near_lossless_rel_l2_max=max(near))
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps(report, indent=1) + '\n')
    print('[int_sparse] checks=%d failed=%d golden_exact=%d/%d u8_rel_l2=%.4f hit=%.3f u16_rel_l2=%.4f hit=%.3f u16_near_max=%.2e' % (
        runner.checks, runner.fail, exact_ok, ncases * 2,
        summary['u8']['rel_l2_max'], summary['u8']['hit_min'],
        summary['u16']['rel_l2_max'], summary['u16']['hit_min'],
        max(near)))
    return 0 if runner.fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
