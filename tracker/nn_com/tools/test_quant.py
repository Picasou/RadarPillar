#!/usr/bin/env python3
import argparse
import ctypes as ct
from fractions import Fraction
import importlib.util
import pathlib
import random
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
NNC = ROOT / 'tracker/nn_com'


class QuantMathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = __import__('quant_ref')

    def test_rne_wide_oracle(self):
        rng = random.Random(548)
        for shift in range(63):
            values = [-2**62 + 1, -7, -5, -3, -1, 0, 1, 3, 5, 7, 2**62 - 1]
            values += [rng.randrange(-2**61, 2**61) for _ in range(50)]
            for value in values:
                self.assertEqual(self.ref.rne_pow2(value, shift), round(Fraction(value, 2**shift)))

    def test_quant_ties_and_zero(self):
        import torch
        x = torch.tensor([-1000., -2.5, -1.5, -.5, 0., .5, 1.5, 2.5, 1000.])
        self.assertEqual(self.ref.quantize_f32(x, 1., 128).tolist(), [0, 126, 126, 128, 128, 128, 130, 130, 255])
        for scale, zp in [(0., 0), (-1., 0), (float('inf'), 0), (1., -1), (1., 256)]:
            with self.assertRaises(ValueError):
                self.ref.quantize_f32(x, scale, zp)
        with self.assertRaises(ValueError):
            self.ref.quantize_f32(torch.tensor([float('nan')]), 1., 0)

    def test_requant_and_overflow(self):
        for acc in [-2147483648, -7, -5, -3, -1, 0, 1, 3, 5, 7, 2147483647]:
            for mult, shift in [(1, 1), (2147483647, 62), (1234567, 23), (1, 0)]:
                expected = max(0, min(255, round(Fraction(acc * mult, 2**shift)) + 128))
                self.assertEqual(self.ref.requantize_scalar(acc, mult, shift, 128), expected)
        for acc, mult, shift in [(2**31, 1, 0), (0, 0, 0), (0, 1, 63)]:
            with self.assertRaises(ValueError):
                self.ref.requantize_scalar(acc, mult, shift, 0)

    def test_quant_large_finite_saturates_before_integer_cast(self):
        import torch
        x=torch.tensor([-1e30,1e30],dtype=torch.float32)
        self.assertEqual(self.ref.quantize_f32(x,1e-30,128).tolist(),[0,255])

    def test_integer_conv_python_oracle(self):
        import torch
        rng = random.Random(548)
        for transposed in [False, True]:
            for tile in [1, 7, 64]:
                for zp in [0, 128, 255]:
                    x = torch.tensor([rng.randrange(256) for _ in range(3*3*5)], dtype=torch.uint8).reshape(3, 3, 5)
                    shape = (3, 5, 2, 2) if transposed else (5, 3, 3, 3)
                    w = torch.tensor([rng.randrange(-127,128) for _ in range(__import__('math').prod(shape))], dtype=torch.int8).reshape(shape)
                    bias = torch.tensor([19,-23,0,110,-80], dtype=torch.int64)
                    actual = self.ref.integer_conv(x, w, bias, zp, stride=2, pad=0 if transposed else 1, transposed=transposed, tile=tile)
                    oh, ow = actual.shape[1:]
                    expected = torch.zeros_like(actual)
                    for o in range(5):
                        for y in range(oh):
                            for xx in range(ow):
                                acc = int(bias[o])
                                if transposed:
                                    for c in range(3):
                                        acc += (int(x[c,y//2,xx//2])-zp)*int(w[c,o,y%2,xx%2])
                                else:
                                    for c in range(3):
                                        for ky in range(3):
                                            for kx in range(3):
                                                iy, ix = y*2+ky-1, xx*2+kx-1
                                                q = int(x[c,iy,ix]) if 0<=iy<3 and 0<=ix<5 else zp
                                                acc += (q-zp)*int(w[o,c,ky,kx])
                                expected[o,y,xx] = acc
                    self.assertTrue(torch.equal(actual, expected))
        with self.assertRaises(OverflowError):
            self.ref.integer_conv(torch.full((1,1,1),255,dtype=torch.uint8), torch.full((1,1,1,1),127,dtype=torch.int8), torch.tensor([2147483647]), 0)


class QuantKernelTest(unittest.TestCase):
    def test_c_kernels_match_torch_int64(self):
        import os
        import numpy as np
        import torch
        import quant_ref
        work = ROOT / '.tmp/2026-12-09/uint8-item51'
        libpath = work / 'libquant_test.so'
        cmd = ['gcc', '-std=c99', '-Wall', '-Wextra', '-Werror', '-O2', '-shared', '-fPIC', '-I', str(NNC/'include'), str(NNC/'src/ref/nnc_quant.c'), str(NNC/'src/ref/nnc_conv2d_quant.c'), str(NNC/'src/ref/nnc_gemm_quant.c'), str(NNC/'src/neon/nnc_gemm_quant_neon.c'), '-lm', '-o', str(libpath)]
        subprocess.run(cmd,check=True)
        lib = ct.CDLL(str(libpath))
        class Param(ct.Structure):
            _fields_=[('cin',ct.c_uint32),('cout',ct.c_uint32),('h',ct.c_uint32),('w',ct.c_uint32),('k',ct.c_uint32),('stride',ct.c_uint32),('pad',ct.c_uint32),('transposed',ct.c_uint32),('signedInput',ct.c_uint32),('zeroPoint',ct.c_int32),('outZeroPoint',ct.c_int32),('relu',ct.c_uint32),('weight',ct.c_void_p),('bias',ct.c_void_p),('multiplier',ct.c_void_p),('shift',ct.c_void_p),('dtype',ct.c_uint32)]
        lib.nnc_qworkspace_bytes.argtypes=[ct.c_uint32,ct.c_uint32,ct.c_uint32]
        lib.nnc_qworkspace_bytes.restype=ct.c_size_t
        lib.nnc_qconv_run.argtypes=[ct.POINTER(Param),ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_uint32,ct.c_uint32,ct.c_uint32,ct.c_uint32,ct.c_uint32]
        rng=np.random.default_rng(548)
        for transposed in [0,1]:
            for signed in [0,1]:
                for zp in ([-128,0,127] if signed else [0,128,255]):
                    x=rng.integers(-128 if signed else 0,128 if signed else 256,(3,4,5),dtype=np.int8 if signed else np.uint8)
                    w=rng.integers(-127,128,(3,7,2,2) if transposed else (7,3,3,3),dtype=np.int8)
                    b=np.arange(7,dtype=np.int32)*19-55
                    m=np.full(7,1234567,dtype=np.int32)
                    r=np.full(7,25,dtype=np.uint32)
                    acc=quant_ref.integer_conv(torch.from_numpy(x),torch.from_numpy(w),torch.from_numpy(b),zp,stride=2,pad=0 if transposed else 1,transposed=bool(transposed))
                    expected=quant_ref.requantize_tensor(acc,m.tolist(),r.tolist(),129).numpy()
                    p=Param(3,7,4,5,2 if transposed else 3,2,0 if transposed else 1,transposed,signed,zp,129,0,w.ctypes.data,b.ctypes.data,m.ctypes.data,r.ctypes.data,0)
                    for tn,to,tk in [(1,1,1),(7,3,5),(16,8,32)]:
                        size=lib.nnc_qworkspace_bytes(tn,to,tk)
                        for cores in [1,2,3,4]:
                            actual=np.zeros_like(expected)
                            for core in range(cores):
                                scratch=(ct.c_uint8*(size+128))()
                                ct.memset(scratch,0xa5,size+128)
                                ptr=ct.addressof(scratch)+64
                                self.assertEqual(lib.nnc_qconv_run(ct.byref(p),x.ctypes.data,actual.ctypes.data,ptr,size,tn,to,tk,core,cores),1)
                                self.assertEqual(bytes(scratch[:64]),b'\xa5'*64)
                                self.assertEqual(bytes(scratch[size+64:]),b'\xa5'*64)
                            np.testing.assert_array_equal(actual,expected)
                        self.assertEqual(lib.nnc_qconv_run(ct.byref(p),x.ctypes.data,actual.ctypes.data,ptr,size-1,tn,to,tk,0,1),0)


class QuantArenaTest(unittest.TestCase):
    def test_live_intervals_reuse_only_dead_tensors(self):
        from quant_pack import plan_arena, validate_arena
        tensors=[dict(name='a',bytes=128,first=-1,last=1),dict(name='b',bytes=64,first=0,last=3),dict(name='c',bytes=128,first=2,last=4)]
        plan=plan_arena(tensors)
        self.assertEqual(plan[0]['offset'],plan[2]['offset'])
        validate_arena(plan)
        bad=[dict(t) for t in plan]
        bad[1]['offset']=bad[0]['offset']
        with self.assertRaises(ValueError): validate_arena(bad)

    def test_alias_group_plan(self):
        from quant_pack import plan_arena, validate_pack_plan
        tensors=[
            dict(name='vfe',id=0,dtype='f32',c=1,h=1,w=112,shape=[1,1,112],bytes=448,first=1,last=3),
            dict(name='scatter',id=1,dtype='f32',c=1,h=1,w=512,shape=[1,1,512],bytes=2048,first=3,last=4),
            dict(name='scatter_q',id=2,dtype='u8',c=1,h=1,w=512,shape=[1,1,512],bytes=512,first=4,last=5),
        ]
        info={}
        plan=plan_arena(tensors,info,aliases=[(2,1)])
        self.assertEqual(plan[1]['offset'],plan[2]['offset'])
        self.assertEqual(info['lower_bound_bytes'],2048+448)
        self.assertEqual(info['arena_bytes'],2496)
        validate_pack_plan(plan,None,[(2,1)])
        # 未声明的同址重叠必须拒绝
        bad=[dict(t) for t in plan]
        bad[2]['offset']=bad[1]['offset']
        with self.assertRaises(ValueError): validate_pack_plan(bad)
        # 显式别名但物理地址不一致/尺寸越界必须拒绝
        bad=[dict(t) for t in plan]
        bad[2]['offset']+=64
        with self.assertRaises(ValueError): validate_pack_plan(bad,None,[(2,1)])
        bad=[dict(t) for t in plan]
        bad[2]['bytes']=4096
        with self.assertRaises(ValueError): validate_pack_plan(bad,None,[(2,1)])
        # 只允许 Quantize 输入/输出成对别名
        with self.assertRaises(ValueError): validate_pack_plan(
            plan,None,[(2,1)],ops=[(3,4,[1],2,0)])

    def test_concat_alias_group_plan(self):
        from quant_pack import plan_arena, validate_pack_plan
        tensors=[
            dict(name='a',id=0,dtype='u8',c=64,h=40,w=100,shape=[64,40,100],bytes=256000,first=8,last=24),
            dict(name='b',id=1,dtype='u8',c=64,h=40,w=100,shape=[64,40,100],bytes=256000,first=15,last=24),
            dict(name='c',id=2,dtype='u8',c=64,h=40,w=100,shape=[64,40,100],bytes=256000,first=23,last=24),
            dict(name='cat',id=3,dtype='u8',c=192,h=40,w=100,shape=[192,40,100],bytes=768000,first=24,last=25),
        ]
        ops=[(24,6,[0,1,2],3,0)]
        ca=[dict(dst=3,srcs=[0,1,2])]
        info={}
        plan=plan_arena(tensors,info,concat_aliases=ca)
        off={t['id']:t['offset'] for t in plan}
        self.assertEqual(off[3],min(off.values()))
        self.assertEqual(off[0],off[3])
        self.assertEqual(off[1],off[3]+256000)
        self.assertEqual(off[2],off[3]+512000)
        self.assertEqual(info['lower_bound_bytes'],768000)
        self.assertEqual(info['arena_bytes'],768000)
        validate_pack_plan(plan,None,None,ops=ops,concat_aliases=ca)
        # 顺序/连续/寿命/边 任一不符都必须拒绝
        bad=[dict(t) for t in plan]
        bad[1]['offset'],bad[2]['offset']=bad[2]['offset'],bad[1]['offset']
        with self.assertRaises(ValueError):
            validate_pack_plan(bad,None,None,ops=ops,concat_aliases=ca)
        bad=[dict(t) for t in plan]
        bad[2]['offset']+=64
        with self.assertRaises(ValueError):
            validate_pack_plan(bad,None,None,ops=ops,concat_aliases=ca)
        bad=[dict(t) for t in plan]
        bad[2]['last']=23
        bad[3]['first']=24
        with self.assertRaises(ValueError):
            validate_pack_plan(bad,None,None,ops=ops,concat_aliases=ca)
        with self.assertRaises(ValueError):
            validate_pack_plan(plan,None,None,ops=[(24,3,[0,1,2],3,0)],concat_aliases=ca)
        with self.assertRaises(ValueError):
            validate_pack_plan(plan,None,None,ops=ops,concat_aliases=[dict(dst=3,srcs=[0,1])])

    def test_scratch_liveness_plan(self):
        from quant_pack import plan_arena, validate_pack_plan
        tensors=[
            dict(name='vfe',id=0,dtype='f32',c=1,h=1,w=112,bytes=448,first=1,last=3),
            dict(name='big',id=1,dtype='f32',c=1,h=1,w=512,bytes=2048,first=3,last=5),
        ]
        scratch=dict(name='attn',bytes=320,first=2,last=2)
        info={}
        plan=plan_arena(tensors,info,scratch=scratch)
        self.assertEqual(info['lower_bound_bytes'],2048+448)
        self.assertEqual(info['arena_bytes'],2496)
        validate_pack_plan(plan,info['scratch'])
        # scratch 与活跃张量重叠必须拒绝
        bad=dict(info['scratch'])
        bad['offset']=plan[0]['offset']
        with self.assertRaises(ValueError): validate_pack_plan(plan,bad)
        # scratch 寿命必须覆盖 attention op
        with self.assertRaises(ValueError): validate_pack_plan(
            plan,info['scratch'],ops=[(0,0,[],255,0),(1,1,[0],0,0),(2,3,[1],1,0)])


class QuantExportTest(unittest.TestCase):
    def test_real_schema_reader(self):
        import quantize_gt548 as exporter
        data=pathlib.Path('/mnt/d/DataSet/548/DataSet/train_548_dataset/gt548_normal')
        points=exporter.read_points(data,'00002401')
        self.assertEqual(points.shape[1],6)
        self.assertGreater(len(points),0)

    def test_calibration_rejects_sequence_overlap(self):
        import quantize_gt548 as exporter
        with self.assertRaises(ValueError):
            exporter.validate_lists([{'frame':'a','sequence':'one'}], [{'frame':'b','sequence':'one'}])
        with self.assertRaises(ValueError):
            exporter.validate_lists([], [{'frame':'b','sequence':'two'}])
        exporter.validate_lists([{'frame':'a','sequence':'one'}], [{'frame':'b','sequence':'two'}])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--math-only', action='store_true')
    args, other = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *other])


if __name__ == '__main__':
    main()
