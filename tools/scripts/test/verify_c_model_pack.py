#!/usr/bin/env python3
"""模型包负测: 真实完整包与畸形描述均经生产 loader，不修改 golden。"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def main():
    """
    执行加载边界测试: runner/pack 路径 → 成功数与非零失败码
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--runner', required=True)
    ap.add_argument('--pack', required=True)
    ap.add_argument('--legacy', default=str(ROOT/'tracker/c/model/gt548_normal'))
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--before', action='store_true')
    ap.add_argument('--sparse', help='可选稀疏slayer/cinit正负测包')
    ap.add_argument('--arch', default='x86_64')
    ap.add_argument('--v2-pack', help='可选 v2 typed 包: 追加 v2 负测')
    args = ap.parse_args()
    work = Path(args.workdir); work.mkdir(parents=True, exist_ok=True)
    pack = Path(args.pack)
    cfg = (pack/'trk_model.cfg').read_text()
    meta = (pack/'meta_flat.txt').read_text()
    cases = [('legacy', Path(args.legacy), True), ('完整包', pack, not args.before)]
    mutations = {
        '未知行': (cfg+'mystery 1 2 3\n',meta),
        '重复op': (cfg+'op 0 0 0 255 255 255 0\n',meta),
        '坏版本': (cfg,meta.replace('pack_version 1','pack_version 99')),
        '权重越界': (cfg.replace('seg 0 0 384','seg 0 9999999 384'),meta),
        '容量不足': (cfg.replace('tensor 2 f32 32 80 200 512000','tensor 2 f32 32 80 200 1'),meta),
        '重复tensor': (cfg+'tensor 0 f32 1 65535 6 393210\n',meta),
        '缺tensor': ('\n'.join(x for x in cfg.splitlines() if not x.startswith('tensor '))+'\n',meta),
        '缺vfe': ('\n'.join(x for x in cfg.splitlines() if not x.startswith('vfe '))+'\n',meta),
        '参数越界': (cfg.replace('op 1 1 0 255 255 1 0','op 1 1 0 255 255 1 99'),meta),
        '坏dtype': (cfg.replace('input 0 f32','input 0 u16'),meta),
        '坏数字': (cfg.replace('seg 0 0 384','seg 0 0oops 384'),meta),
        '缺shape': ('\n'.join(x for x in cfg.splitlines() if not x.startswith('shape 4 '))+'\n',meta),
        '形状不符': (cfg.replace('shape 4 0 64 40 100','shape 4 0 32 40 100'),meta),
        'epsilon错误': (cfg.replace('3727c5ac','7fc00000'),meta),
        '几何不符': (cfg.replace('pillar 200 80','pillar 201 80'),meta),
        '缺阈值': (cfg,'\n'.join(x for x in meta.splitlines() if not x.startswith('ell_wid '))+'\n'),
        '重复meta': (cfg,meta+'pack_version 1\n'),
        '字节数不符': (cfg,meta.replace('weights_bytes 3253696','weights_bytes 3253692')),
        '权重hash不符': (cfg,meta.replace('6a5a89db','0a5a89db')),
        '负参数': (cfg.replace('op 0 0 0 255 255 255 0','op 0 0 -1 255 255 255 0'),meta),
        '输入dtype不符': (cfg.replace('tensor 0 f32','tensor 0 u16'),meta),
        '残缺拓扑': (cfg.replace('op 0 0 0 255 255 255 0\n',''),meta),
        '缺输出': (cfg.replace('output 2\n',''),meta),
        '超额token': (cfg+'output 2 extra\n',meta),
        '前置额外输入': (cfg.replace('op 1 1 0 255 255 1 0','op 1 1 0 0 255 1 0'),meta),
        '未知meta': (cfg,meta+'unknown_metadata 1\n'),
        '多余阈值': (cfg,meta.replace('ell_wid 2','ell_wid 2 3')),
        'meta形状错误': (cfg,meta.replace('output_shape 5 40 100','output_shape 4 40 100')),
        '重复attn': (cfg+next(x for x in cfg.splitlines() if x.startswith('attn '))+'\n',meta),
        '重复vfe': (cfg+'vfe 0 12 32 0 1\n',meta),
        '重复seg': (cfg+'seg 0 0 384\n',meta),
        '坏层大整数': (cfg.replace('layer blk0_l0 4 3 2','layer blk0_l0 4 4294967295 2'),meta),
    }
    with tempfile.TemporaryDirectory(prefix='loader-',dir=work) as td:
        for name,(c,m) in mutations.items():
            p=Path(td)/name; p.mkdir()
            (p/'trk_model.cfg').write_text(c); (p/'meta_flat.txt').write_text(m)
            (p/'weights.bin').symlink_to((pack/'weights.bin').resolve())
            cases.append((name,p,False))
        if args.sparse:
            sparse=Path(args.sparse); sc=(sparse/'trk_model.cfg').read_text()
            sm=(sparse/'meta_flat.txt').read_text()
            cases.append(('稀疏链',sparse,not args.before))
            variants={
                '稀疏缺cinit':'\n'.join(x for x in sc.splitlines() if not x.startswith('cinit '))+'\n',
                '稀疏重复cinit':sc+'cinit 1 4 516\n',
                '稀疏cinit越界':sc.replace('cinit 1 4 516','cinit 1 4 999999'),
                '稀疏错误dtype':sc.replace('tensor 1 u16','tensor 1 f32'),
                '稀疏缺slayer':'\n'.join(x for x in sc.splitlines() if not x.startswith('slayer SparseSubm '))+'\n',
                '稀疏未知行':sc+'unknown_sparse 1\n',
                '稀疏重复slayer':sc+next(x for x in sc.splitlines() if x.startswith('slayer '))+'\n',
                '稀疏缺前序coord':sc.replace('op 0 11 0 1 255 2 0','op 0 11 0 255 255 2 0').replace('80 200 0 1 2','80 200 0 255 2'),
            }
            for name,c in variants.items():
                p=Path(td)/name; p.mkdir()
                (p/'trk_model.cfg').write_text(c); (p/'meta_flat.txt').write_text(sm)
                (p/'weights.bin').symlink_to((sparse/'weights.bin').resolve())
                cases.append((name,p,False))
        # v2 typed 包负测: dtype/scale/zp/axis/长度/偏移/别名/量化参数/qws 计划
        if args.v2_pack:
            pack2=Path(args.v2_pack)
            cfg2=(pack2/'trk_model.cfg').read_text()
            meta2=(pack2/'meta_flat.txt').read_text()
            assert 'format 2' in cfg2
            NL=chr(10)
            lines=cfg2.splitlines()
            def without2(prefix, nth=0):
                out=[]; seen=0
                for x in lines:
                    if x.startswith(prefix):
                        if seen==nth:
                            seen+=1; continue
                        seen+=1
                    out.append(x)
                return NL.join(out)+NL
            def repl2(prefix, old, new, nth=0):
                out=[]; seen=0
                for x in lines:
                    if x.startswith(prefix) and seen==nth and old in x:
                        x=x.replace(old,new); seen+=1
                    out.append(x)
                return NL.join(out)+NL
            # tensor2 字段: id dtype c h w bytes offset first last scaleBits zp
            plan=json.loads((pack2/'memory_plan.json').read_text())
            byname={t['name']:t for t in plan['tensors']}
            def field2(text, tid, field, value):
                out=[]
                for x in text.splitlines():
                    t=x.split()
                    if t and t[0]=='tensor2' and t[1]==str(tid):
                        t[field]=str(value)
                        x=' '.join(t)
                    out.append(x)
                return NL.join(out)+NL
            def swap2(text, tid, a, b):
                out=[]
                for x in text.splitlines():
                    t=x.split()
                    if t and t[0]=='tensor2' and t[1]==str(tid):
                        t[a],t[b]=t[b],t[a]
                        x=' '.join(t)
                    out.append(x)
                return NL.join(out)+NL
            tq=byname['scatter_q']; tb=byname['blk0_l0']; t3=byname['blk0_l3']
            vfe=byname['/Vfe_output_0']; pts=byname['pts']
            byid={t['id']:t for t in plan['tensors']}
            ops2=[dict(idx=int(t[1]),op=int(t[2]),ins=[int(v) for v in t[3:6]],out=int(t[6]),
                       param=int(t[7]))
                  for t in (x.split() for x in lines) if t and t[0]=='op']
            qops=[o for o in ops2 if o['op']==15]
            fops=[o for o in ops2 if o['op']==17]
            layer_lines=[x.split() for x in lines if x.startswith('layer ')]
            convt_layer=next((i for i,t in enumerate(layer_lines) if int(t[2])==5),None)
            first_layer=layer_lines[0]
            first_conv=next(o for o in ops2 if o['out']==int(first_layer[11]) and o['op']==4)
            def repl_op(idx,field,value):
                out=[]
                for x in lines:
                    t=x.split()
                    if t and t[0]=='op' and t[1]==str(idx):
                        t[field]=str(value); x=' '.join(t)
                    out.append(x)
                return NL.join(out)+NL
            def repl_op_line(idx,newline):
                return NL.join(newline if (x.split() and x.split()[0]=='op' and
                                           x.split()[1]==str(idx)) else x for x in lines)+NL
            scr=next((x.split() for x in lines if x.startswith('scratch ')),None)
            alias_line=next((x for x in lines if x.startswith('alias ')),None)
            ca_line=next((x for x in lines if x.startswith('alias_concat ')),None)
            def repl_scratch(vals):
                line=' '.join(map(str,['scratch']+vals))
                return NL.join(line if x.startswith('scratch ') else x for x in lines)+NL
            def repl_alias(dst,src):
                line='alias %d %d'%(dst,src)
                return NL.join(line if x.startswith('alias ') else x for x in lines)+NL
            qc_line=next((x for x in lines if x.startswith('qconcat ')),None)
            seg2_line=next((x for x in lines if x.startswith('seg2 ')),None)
            v2={
                'v2坏dtype': (field2(cfg2,tq['id'],2,9),meta2),
                'v2 scale0': (field2(cfg2,tq['id'],10,'00000000'),meta2),
                'v2 scaleNaN': (field2(cfg2,tq['id'],10,'7fc00000'),meta2),
                'v2 zp越界': (field2(cfg2,tq['id'],11,300),meta2),
                'v2 ConvT axis错': (
                    repl2('qlayer %d '%convt_layer,'1 ','0 ') if convt_layer is not None else cfg2,
                    meta2),
                'v2 缺qlayer': (without2('qlayer ',0),meta2),
                'v2 缺qconcat': (without2('qconcat '),meta2),
                'v2 qconcat mult0': (
                    NL.join((' '.join(qc_line.split()[:2]+['0']+qc_line.split()[3:]))
                            if x==qc_line else x for x in lines)+NL,meta2),
                'v2 qconcat shift超界': (
                    NL.join((' '.join(qc_line.split()[:3]+['63']+qc_line.split()[4:]))
                            if x==qc_line else x for x in lines)+NL,meta2),
                'v2 字节数不符': (field2(cfg2,tq['id'],6,tq['bytes']-1),meta2),
                'v2 offset未对齐': (field2(cfg2,tq['id'],7,tq['offset']+1),meta2),
                'v2 offset越界': (field2(cfg2,tq['id'],7,plan['arena_bytes']),meta2),
                'v2 活跃区间别名': (field2(cfg2,tb['id'],7,tq['offset']),meta2),
                'v2 first-last倒置': (swap2(cfg2,tq['id'],8,9),meta2),
                'v2 寿命结束后读': (field2(cfg2,t3['id'],9,t3['first']+2),meta2),
                'v2 定义前使用': (field2(cfg2,tb['id'],8,tb['first']+2),meta2),
                'v2 生命周期断点': (
                    NL.join(lines+['tensor2 %d 0 1 1 1 4 %d 1 1 3f800000 0'
                                   % (len(plan['tensors']),plan['arena_bytes']-64)])+NL,
                    meta2.replace('n_bufs %d'%len(plan['tensors']),
                                  'n_bufs %d'%(len(plan['tensors'])+1))),
                'v2 arena不符': (cfg2,meta2.replace('arena_bytes %d'%plan['arena_bytes'],
                                                   'arena_bytes %d'%(plan['arena_bytes']+1))),
                'v2 hash不符': (cfg2,meta2.replace('weights_sha256 50be','weights_sha256 40be')),
                'v2 n_bufs不符': (cfg2,meta2.replace('n_bufs %d'%len(plan['tensors']),
                                                    'n_bufs %d'%(len(plan['tensors'])-1))),
                'v2 math版本': (cfg2,meta2.replace('quant_math_version 1','quant_math_version 2')),
                'v2 缺qws计划': (cfg2,NL.join(x for x in meta2.splitlines() if not x.startswith('qws_positions '))+NL),
                'v2 qws越界': (cfg2,meta2.replace('qws_positions 64','qws_positions 0')),
                'v2 conv输入f32': (repl_op(first_conv['idx'],3,vfe['id']),meta2),
                'v2 非Concat带qconcat': (cfg2+'qconcat %d 1073741824 30'%first_conv['idx']+NL,meta2),
                'v2 seg2长度不符': (
                    NL.join((' '.join(seg2_line.split()[:4]+[str(int(seg2_line.split()[4])-1)]+
                                      seg2_line.split()[5:])) if x==seg2_line else x
                            for x in lines)+NL if seg2_line else cfg2, meta2),
            }
            if qops:
                qop=qops[0]
                v2['v2 Q输入非f32']=(repl_op(qop['idx'],3,tq['id']),meta2)
            if fops:
                f=fops[0]
                v2.update({
                    'v2 融合输入非f32': (repl_op(f['idx'],3,tq['id']),meta2),
                    'v2 融合非VFE边': (repl_op(f['idx'],3,pts['id']),meta2),
                    'v2 融合输出f32': (field2(cfg2,tq['id'],2,0),meta2),
                    'v2 融合输出错形': (field2(cfg2,tq['id'],3,31),meta2),
                    'v2 融合输出错buf': (repl_op(f['idx'],6,tb['id']),meta2),
                    'v2 融合移位': (repl_op_line(first_conv['idx'],
                                               'op %d 17 %d 255 255 %d 0'%
                                               (first_conv['idx'],f['ins'][0],f['out'])),meta2),
                })
            if alias_line is not None and '/Scatter_output_0' in byname:
                tsrc=byname['/Scatter_output_0']
                v2.update({
                    'v2 缺alias同址重叠': (without2('alias '),meta2),
                    'v2 alias方向反': (repl_alias(tsrc['id'],tq['id']),meta2),
                    'v2 alias无Q边': (repl_alias(tb['id'],tsrc['id']),meta2),
                    'v2 alias偏移不符': (field2(cfg2,tq['id'],7,tq['offset']+64),meta2),
                    'v2 alias重复声明': (cfg2+alias_line+NL,meta2),
                })
            if ca_line is not None:
                ct=ca_line.split(); cdst=int(ct[1]); cn=int(ct[2]); csrc=[int(v) for v in ct[3:]]
                concat_op=next(o for o in ops2 if o['out']==cdst and o['op']==6)
                def repl_ca(newline):
                    return NL.join(newline if x.startswith('alias_concat ') else x for x in lines)+NL
                v2.update({
                    'v2 concat别名缺失': (without2('alias_concat '),meta2),
                    'v2 concat别名逆序': (repl_ca('alias_concat %d %d %s'%(
                        cdst,cn,' '.join(map(str,csrc[::-1])))),meta2),
                    'v2 concat别名计数': (repl_ca('alias_concat %d %d %s'%(
                        cdst,cn-1,' '.join(map(str,csrc[:cn-1])))),meta2),
                    'v2 concat别名dst错': (repl_ca('alias_concat %d %d %s'%(
                        csrc[0],cn,' '.join(map(str,[cdst]+csrc[1:])))),meta2),
                    'v2 concat别名src偏移': (field2(cfg2,csrc[-1],7,byid[csrc[-1]]['offset']+64),meta2),
                    'v2 concat别名寿命': (field2(cfg2,cdst,8,byid[cdst]['first']+2),meta2),
                    'v2 concat别名边错': (repl_op(concat_op['idx'],3,csrc[1]),meta2),
                    'v2 concat别名重复': (cfg2+ca_line+NL,meta2),
                })
            if scr is not None:
                sbytes,sfirst,slast,soff=scr[2],scr[3],scr[4],scr[5]
                v2.update({
                    'v2 scratch越界': (repl_scratch([0,sbytes,sfirst,slast,plan['arena_bytes']]),meta2),
                    'v2 scratch未对齐': (repl_scratch([0,sbytes,sfirst,slast,int(soff)+1]),meta2),
                    'v2 scratch尺寸0': (repl_scratch([0,0,sfirst,slast,soff]),meta2),
                    'v2 scratch寿命不符': (repl_scratch([0,sbytes,11,11,soff]),meta2),
                    'v2 scratch与活跃张量重叠': (
                        repl_scratch([0,sbytes,sfirst,slast,
                                      next(t['offset'] for t in plan['tensors']
                                           if t['name']=='/Vfe_output_0')]),meta2),
                    'v2 scratch重复声明': (cfg2+' '.join(scr)+NL,meta2),
                })
            for name,(c,m) in v2.items():
                q=Path(td)/name; q.mkdir()
                (q/'trk_model.cfg').write_text(c); (q/'meta_flat.txt').write_text(m)
                (q/'weights.bin').symlink_to((pack2/'weights.bin').resolve())
                cases.append((name,q,False))
        fail=0
        pre=[] if args.arch=='x86_64' else ['qemu-aarch64-static','-cpu','cortex-a53','-L','/home/admin/sdk_axu4ev/sysroots/cortexa72-cortexa53-xilinx-linux']
        for name,p,expect in cases:
            r=subprocess.run(pre+[args.runner,str(p)],capture_output=True,text=True)
            good=(r.returncode==0)==expect
            fail+=not good
            print(f'{"PASS" if good else "FAIL"} {name}: exit={r.returncode} expected={0 if expect else 1} {r.stdout.strip()}')
    print(f'加载测试: {len(cases)-fail}/{len(cases)}, FAIL={fail}')
    return int(fail>0)


if __name__ == '__main__':
    raise SystemExit(main())
