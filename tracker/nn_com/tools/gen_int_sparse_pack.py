#!/usr/bin/env python3
"""生成 v1 扩展整型稀疏量化测试包 (随机权重) + quant_ref 独立期望输出.

用法:
  python gen_int_sparse_pack.py --out-dir <dir> [--mode chain|single] [--dtype u8|s8|u16|s16]
                                [--seed 548] [--name NAME]
产物:
  trk_model.cfg / meta_flat.txt / weights.bin   生产 C 可加载的 v1 扩展包
  input_feat.bin / input_coords.bin             两路输入 (量化特征 + u16 坐标)
  expected/opXX_bufYY.bin (+.txt/.shape, coords.bin)  独立 int64 参考输出
  expected/manifest.json
"""
import argparse
import json
import pathlib
import sys

import numpy as np

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import int_sparse_pack as isp  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--mode', choices=('chain', 'single'), default='chain')
    ap.add_argument('--dtype', choices=isp.QTYPES, default='u8')
    ap.add_argument('--seed', type=int, default=548)
    ap.add_argument('--name', default=None)
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out_dir)
    if a.mode == 'chain':
        name = a.name or 'int_sparse_chain'
        info, inputs, extra = isp.build_chain_pack(out, dtype=a.dtype, seed=a.seed, name=name)
    else:
        name = a.name or 'int_sparse_single'
        info, inputs, extra = isp.build_single_pack(out, dtype=a.dtype, seed=a.seed, name=name)
    feat = isp.quant_ref.pack_quant_tensor(inputs['feat'], inputs['dtype'])
    (out / 'input_feat.bin').write_bytes(feat)
    coords = inputs['coords'].numpy().astype(np.uint16)
    (out / 'input_coords.bin').write_bytes(coords.tobytes())
    (out / 'pack_info.json').write_text(json.dumps(
        dict(mode=a.mode, dtype=a.dtype, seed=a.seed, info=info,
             feat_shape=[inputs['cin'], inputs['num'], 1], rows=inputs['num'],
             coord_rows=int(coords.shape[0])), indent=1) + '\n')
    print('[gen] %s %s ops=%d layers=%d slayers=%d bufs=%d weights=%d B' % (
        a.mode, a.dtype, info['n_ops'], info['n_layers'], info['n_slayers'],
        info['n_bufs'], info['weights_bytes']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
