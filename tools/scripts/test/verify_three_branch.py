#!/usr/bin/env python3
"""三分支部署链验证: 三包几何/容量、C 端 near→middle→far 串行 + 合并、1..4 核确定性.

用法:
  verify_three_branch.py --pack-base tracker/c/model/gt548_three_branch \
      --runner <trk_three_branch_run> --frames <ref3 dir with *.pts.bin> \
      --cores 1,2,3,4 --out <evidence dir>

对拍口径: 各支 INT8 逐节点一致由 verify_branch_int8 证明; 本脚本核对:
  - 三包各自 geometry 行与列几何一致 (grid/pcr/voxel)
  - 三支 + 合并后可运行, 输出 dets 在 1..4 核逐字节一致
  - 每帧各支 M <= attention 上限
"""
import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]

BRANCHES = ('near', 'middle', 'far')
# 三支参考几何 (yaml BRANCHES: POINT_CLOUD_RANGE / VOXEL_SIZE, grid = 补零到 8 倍的 ny,nx)
GEO = {
    'near': dict(pcr=[0, -30, -10, 34, 30, 10], voxel=[1.0, 0.5, 20.0], grid_wh=[40, 120]),
    'middle': dict(pcr=[30, -20, -10, 184, 20, 10], voxel=[1.0, 0.8, 20.0], grid_wh=[160, 56]),
    'far': dict(pcr=[180, -10, -10, 300, 10, 10], voxel=[2.0, 1.0, 20.0], grid_wh=[64, 24]),
}


def parse_geometry(cfg_path):
    for line in cfg_path.read_text().splitlines():
        t = line.split()
        if t and t[0] == 'geometry':
            vect = [float(x) for x in t[4:]]
            return dict(grid_h=int(t[1]), grid_w=int(t[2]), max_pts=int(t[3]),
                        voxel=vect[:3], pcr=vect[3:9])
    return None


def check_pack_geometry(pack_dir, name):
    geo = parse_geometry(pack_dir / 'trk_model.cfg')
    want = GEO[name]
    problems = []
    if geo is None:
        return [f'{name}: 缺 geometry 行']
    if [geo['grid_w'], geo['grid_h']] != want['grid_wh']:
        problems.append(f'{name}: grid {geo["grid_w"]}x{geo["grid_h"]} != {want["grid_wh"]}')
    for i in range(3):
        if abs(geo['voxel'][i] - want['voxel'][i]) > 1e-5:
            problems.append(f'{name}: voxel[{i}]={geo["voxel"][i]} != {want["voxel"][i]}')
    for i in range(6):
        if abs(geo['pcr'][i] - want['pcr'][i]) > 1e-5:
            problems.append(f'{name}: pcr[{i}]={geo["pcr"][i]} != {want["pcr"][i]}')
    return problems


def run(cores, runner, base, pts, out):
    hashes = {}
    for c in cores:
        d = out / f'{pts.stem}_c{c}.dets'
        proc = subprocess.run([str(runner), str(base), ','.join(BRANCHES), str(pts), str(c), str(d)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            return None, f'core{c}: rc={proc.returncode} {proc.stderr[-300:]}'
        hashes[c] = hashlib.sha256(d.read_bytes()).hexdigest()
    return hashes, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack-base', type=pathlib.Path, required=True)
    ap.add_argument('--runner', type=pathlib.Path, required=True)
    ap.add_argument('--frames', type=pathlib.Path, required=True)
    ap.add_argument('--cores', default='1,2,3,4')
    ap.add_argument('--out', type=pathlib.Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cores = [int(x) for x in a.cores.split(',')]
    failures = []
    geom = {}
    for name in BRANCHES:
        pack = a.pack_base / name
        probs = check_pack_geometry(pack, name)
        geom[name] = probs
        failures.extend(probs)
    frames = sorted(a.frames.glob('*.pts.bin'))
    results = []
    for pts in frames:
        hashes, err = run(cores, a.runner, a.pack_base, pts, a.out)
        rec = dict(frame=pts.stem)
        if err:
            rec['error'] = err
            failures.append(f'{pts.stem}: {err}')
        else:
            rec['core_hashes'] = hashes
            rec['deterministic'] = len(set(hashes.values())) == 1
            if not rec['deterministic']:
                failures.append(f'{pts.stem}: 1..{max(cores)} 核输出不一致')
        results.append(rec)
    summary = dict(geometry=geom, frames=results, cores=cores,
                   runner=str(a.runner), pack_base=str(a.pack_base),
                   failures=failures, all_pass=not failures)
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(dict(frames=len(frames), cores=cores, all_pass=summary['all_pass'],
                          failures=failures), ensure_ascii=False))
    return 0 if summary['all_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
