#!/usr/bin/env python3
"""完整模型部署对拍: 生产 loader 与 nn_com host runner，双架构与四种核数分开记数。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
SYSROOT='/home/admin/sdk_axu4ev/sysroots/cortexa72-cortexa53-xilinx-linux'


def run(cmd, cwd, log):
    """
    串行执行并保存证据: 命令/cwd/log → returncode
    """
    r=subprocess.run([str(x) for x in cmd],cwd=cwd,capture_output=True,text=True)
    log.write_text(json.dumps([str(x) for x in cmd],ensure_ascii=False)+'\n'+r.stdout+r.stderr+f'\nexit={r.returncode}\n')
    return r.returncode


def prefix(arch):
    """
    架构运行前缀: arch → 本机或 QEMU 参数
    """
    return [] if arch=='x86_64' else ['qemu-aarch64-static','-cpu','cortex-a53','-L',SYSROOT]


def main():
    """
    全帧及合成回归: 显式只读资产路径 → 独立覆盖计数/退出码
    """
    ap=argparse.ArgumentParser()
    ap.add_argument('--golden',required=True)
    ap.add_argument('--cases',required=True,help='已验收 ONNX pack/cases 所在目录')
    ap.add_argument('--workdir',required=True)
    ap.add_argument('--arch',default='x86_64,aarch64')
    ap.add_argument('--cores',default='1,2,3,4')
    ap.add_argument('--replay',action='store_true')
    ap.add_argument('--baseline',help='修改前 baseline.json 所在目录')
    ap.add_argument('--attn-max-m',type=int,choices=[512,1024],default=512)
    ap.add_argument('--replay-only',action='store_true')
    args=ap.parse_args()
    work=Path(args.workdir).resolve(); work.mkdir(parents=True,exist_ok=True)
    golden=Path(args.golden).resolve(); cases=Path(args.cases).resolve()
    pack=ROOT/'tracker/c/model/gt548_full'; old=ROOT/'tracker/c/model/gt548_normal'
    cores=[int(x) for x in args.cores.split(',')]
    if (not cores) or any(c not in (1,2,3,4) for c in cores): ap.error('cores必须为1..4')
    if args.replay_only and not args.replay: ap.error('replay-only须同时指定replay')
    if args.replay and not args.baseline: ap.error('replay须提供baseline')
    suffix='' if args.attn_max_m==512 else '_m1024'
    summary=[]; failures=[]
    for arch in ([] if args.replay_only else args.arch.split(',')):
        runner=prefix(arch)+[ROOT/f'tracker/c/build/{arch}{suffix}/trk_model_parity_test']
        nnrunner=prefix(arch)+[ROOT/f'tracker/nn_com/build/{arch}{suffix}/nnc_pack_run']
        counts={'arch':arch,'normal_frames':0,'expected_fault':0,'golden_close':0,'legacy_dets':0,'core_bits':{str(c):0 for c in cores},'synthetic':0,'synthetic_coords':0}
        frames=sorted((golden/'net').glob('frame_*.pts.bin'))
        if len(frames)!=23: raise RuntimeError(f'golden帧清单 {len(frames)} !=23')
        for pts in frames:
            name=pts.name[6:-8]; n=pts.stat().st_size//24
            out=work/f'{arch}_{name}_host.bin'; co=work/'unused.coords'
            cmd=nnrunner+[pack,'--in',pts,'--in-shape',f'1,{n},6','--out',out]
            rc=run(cmd,ROOT,work/f'{arch}_{name}_host.log')
            over='over_capacity' in name
            if over:
                expected=(rc==1)
                for core in cores:
                    rc2=run(runner+[pack,pts,1,n,6,core,work/'fault.bin',co,work/'fault.dets'],ROOT,work/f'{arch}_{name}_c{core}.log')
                    expected &= rc2==1
                counts['expected_fault']+=int(expected)
                if not expected: failures.append(f'{arch}/{name}/容量负测')
                continue
            if rc: failures.append(f'{arch}/{name}/host exit{rc}'); continue
            host=out.read_bytes(); baseline_det=None
            for core in cores:
                got=work/f'{arch}_{name}_c{core}.bin'; det=got.with_suffix('.dets')
                rc2=run(runner+[pack,pts,1,n,6,core,got,co,det],ROOT,got.with_suffix('.log'))
                equal=rc2==0 and got.read_bytes()==host
                counts['core_bits'][str(core)]+=int(equal)
                if not equal: failures.append(f'{arch}/{name}/c{core}位模式')
                if core==cores[0] and rc2==0: baseline_det=det.read_bytes()
                if rc2==0 and baseline_det!=det.read_bytes(): failures.append(f'{arch}/{name}/c{core}检测排序')
            oldout=work/f'{arch}_{name}_legacy.bin'; olddet=oldout.with_suffix('.dets')
            rc3=run(runner+[old,pts,1,n,6,1,oldout,co,olddet],ROOT,oldout.with_suffix('.log'))
            equal=rc3==0 and baseline_det==olddet.read_bytes()
            counts['legacy_dets']+=int(equal)
            if not equal: failures.append(f'{arch}/{name}/legacy detections')
            meta=(golden/'net'/f'frame_{name}.meta').read_text().splitlines()
            shape=next([int(v) for v in x.split()[2:6]] for x in meta if x.startswith('node logits '))
            off,c,h,w=shape
            ref=np.fromfile(golden/'net'/f'frame_{name}.ref.bin',dtype=np.float32)[off:off+c*h*w]
            got=np.frombuffer(host,dtype=np.float32)
            close=got.shape==ref.shape and bool(np.all(np.isfinite(got)) and np.all(np.abs(got-ref)<=1e-4+1e-4*np.abs(ref)))
            counts['golden_close']+=int(close); counts['normal_frames']+=1
            if not close: failures.append(f'{arch}/{name}/PyTorch容差')
            print(f'{arch}/{name}: normal={counts["normal_frames"]} failures={len(failures)}',flush=True)
            (work/'progress.json').write_text(json.dumps({'arch':arch,'frame':name,'counts':counts,'failures':failures},ensure_ascii=False,indent=2))
        manifest=json.loads((cases/'cases/case_manifest.json').read_text())
        for case in manifest['cases']:
            name=case['name']; cp=cases/(name+'_pack'); inp=Path(case['inp'])
            shape=case['shape']; shape=shape+[1] if len(shape)==2 else shape
            host=work/f'{arch}_{name}_host.bin'; hc=host.with_suffix('.coords')
            rc=run(nnrunner+[cp,'--in',inp,'--out',host,'--out-coords',hc],ROOT,host.with_suffix('.log'))
            for core in cores:
                out=work/f'{arch}_{name}_c{core}.bin'; coords=out.with_suffix('.coords')
                rc2=run(runner+[cp,inp,*shape,core,out,coords],ROOT,out.with_suffix('.log'))
                good=rc==0 and rc2==0 and out.read_bytes()==host.read_bytes()
                counts['synthetic']+=int(good)
                if not good: failures.append(f'{arch}/{name}/c{core}/synthetic')
                if 'ref_coords' in case:
                    equal=good and coords.read_bytes()==hc.read_bytes()
                    counts['synthetic_coords']+=int(equal)
                    if not equal: failures.append(f'{arch}/{name}/c{core}/coords')
            print(f'{arch}/{name}: synthetic={counts["synthetic"]} failures={len(failures)}',flush=True)
        summary.append(counts)
    if args.replay:
        base=Path(args.baseline).resolve()
        ref=json.loads((base/'baseline.json').read_text())
        for core in cores:
            for packname in ['gt548_normal','gt548_full']:
                cfg=(ROOT/'tracker/c/trk.cfg').read_text().replace('platform.core_num = 1',f'platform.core_num = {core}').replace('platform.core_mask = 0x1','platform.core_mask = 0').replace('./model/gt548_normal',f'./model/{packname}')
                cfgp=work/f'replay_{packname}_c{core}.cfg'; cfgp.write_text(cfg)
                for row in ref:
                    if row['core']!=core: continue
                    name=row['sequence']; seq=base/'replay'/name
                    log=work/f'replay_{packname}_c{core}_{name[:19]}.log'
                    rc=run([ROOT/f'tracker/c/build/x86_64{suffix}/trk_replay',cfgp,'--seq',seq],ROOT/'tracker/c',log)
                    good=rc==0
                    for stream in ['0200','0201']:
                        data=(seq/'radar.default'/f'{stream}.00002.bin').read_bytes()
                        good &= hashlib.sha256(data).hexdigest()==row[stream]['sha256']
                    summary.append({'replay':name,'core':core,'pack':packname,'exit':rc,'byte_equal':good})
                    if not good: failures.append(f'replay/{packname}/c{core}/{name}')
                    print(f'replay/{packname}/c{core}/{name}: {good}',flush=True)
    result={'attn_max_m':args.attn_max_m,'summary':summary,'failures':failures}
    (work/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return int(bool(failures))


if __name__=='__main__':
    sys.exit(main())
