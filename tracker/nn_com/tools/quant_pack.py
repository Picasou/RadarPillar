"""typed 量化 IR 与 arena: 转换器规范图的 v2 序列化。"""
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

DTYPES={'f32':0,'u8':1,'s8':2,'s32':3,'u32':4,'u16':5}

# 共享 attention 工作区: 与 nnc_workspace.c 的 WS_ATTN_SHARED_BYTES 同源 (4 段 64B 对齐, f32)
ATTN_MAX_M=512
ATTN_D=32
ATTN_F=32
ATTN_WT_MAX=3*ATTN_D*ATTN_D+ATTN_D*ATTN_D+2*ATTN_D*ATTN_F


def _align64(value):
    """
    64B 上取整: 原始字节数 → 对齐字节数
    """
    return (value+63)//64*64


ATTN_SCRATCH_BYTES=(_align64(4*ATTN_MAX_M*3*ATTN_D)+_align64(4*ATTN_D*ATTN_MAX_M)+
                    _align64(4*ATTN_MAX_M*ATTN_D)+_align64(4*ATTN_WT_MAX))


def validate_arena(plan):
    """
    校验共享 arena: 对齐、字节范围与所有同时活跃区间不得相交
    """
    for i,a in enumerate(plan):
        if a['offset']<0 or a['offset']%64 or a['bytes']<0 or a['last']<a['first']:
            raise ValueError('invalid arena interval')
        for b in plan[:i]:
            live=max(a['first'],b['first'])<=min(a['last'],b['last'])
            overlap=max(a['offset'],b['offset'])<min(a['offset']+a['bytes'],b['offset']+b['bytes'])
            if live and overlap:
                raise ValueError('simultaneously live tensors overlap')


def validate_pack_plan(tensors, scratch=None, aliases=None, ops=None, concat_aliases=None):
    """
    v2 计划终检: 显式别名只放行声明对, scratch 与活跃张量不得重叠
    """
    byid={t['id']:t for t in tensors if 'id' in t}
    pairs=set()
    for dst,src in aliases or []:
        if dst==src or dst not in byid or src not in byid:
            raise ValueError('invalid alias ids')
        key=frozenset((dst,src))
        if key in pairs:
            raise ValueError('duplicate alias')
        pairs.add(key)
    for ca in concat_aliases or []:
        dst=ca['dst']; srcs=list(ca['srcs'])
        if dst not in byid or not (2<=len(srcs)<=3) or dst in srcs or len(set(srcs))!=len(srcs):
            raise ValueError('invalid concat alias ids')
        for src in srcs:
            if src not in byid or src==dst:
                raise ValueError('invalid concat alias ids')
            key=frozenset((dst,src))
            if key in pairs:
                raise ValueError('duplicate alias')
            pairs.add(key)
    for i,a in enumerate(tensors):
        if a['offset']<0 or a['offset']%64 or a['bytes']<0 or a['last']<a['first']:
            raise ValueError('invalid arena interval')
        for b in tensors[:i]:
            live=max(a['first'],b['first'])<=min(a['last'],b['last'])
            overlap=max(a['offset'],b['offset'])<min(a['offset']+a['bytes'],b['offset']+b['bytes'])
            declared=(a.get('id') is not None and b.get('id') is not None and
                      frozenset((a.get('id'),b.get('id'))) in pairs)
            if live and overlap and not declared:
                raise ValueError('simultaneously live tensors overlap')
    for dst,src in aliases or []:
        a,b=byid[dst],byid[src]
        if a.get('dtype')!='u8':
            raise ValueError('alias dst must be u8')
        if b.get('dtype')!='f32':
            raise ValueError('alias src must be f32')
        if tuple(a['shape'])!=tuple(b['shape']):
            raise ValueError('alias shape mismatch')
        if a['offset']!=b['offset'] or a['bytes']>b['bytes']:
            raise ValueError('alias storage mismatch')
        if a['first']!=b['last']:
            raise ValueError('alias must start when src dies')
        if ops is not None:
            # 只允许 Quantize 的输入/输出成对别名, 且该边存在
            if not any(code==15 and ins[0]==src and out==dst and len(ins)==1
                       for _,code,ins,out,_ in ops):
                raise ValueError('alias without quantize edge')
    # concat 就地复用: 输出 u8 覆盖各输入按通道顺序排列的连续区间
    for ca in concat_aliases or []:
        dst=ca['dst']; srcs=list(ca['srcs'])
        d=byid[dst]; ss=[byid[s] for s in srcs]
        if d.get('dtype')!='u8' or any(s.get('dtype')!='u8' for s in ss):
            raise ValueError('concat alias must be u8')
        if any(tuple(s['shape'][1:])!=tuple(d['shape'][1:]) for s in ss):
            raise ValueError('concat alias shape mismatch')
        if sum(int(s['shape'][0]) for s in ss)!=int(d['shape'][0]):
            raise ValueError('concat alias channel mismatch')
        if sum(s['bytes'] for s in ss)!=d['bytes']:
            raise ValueError('concat alias bytes mismatch')
        if any(s['last']!=d['first'] for s in ss):
            raise ValueError('concat alias must start when inputs die')
        prefix=0
        for s in ss:
            if prefix%64 or s['offset']!=d['offset']+prefix:
                raise ValueError('concat alias storage mismatch')
            prefix+=s['bytes']
        if prefix!=d['bytes']:
            raise ValueError('concat alias storage mismatch')
        if ops is not None:
            match=[o for o in ops if o[0]==d['first']]
            if len(match)!=1 or match[0][1]!=6 or list(match[0][2])!=srcs \
               or match[0][3]!=dst:
                raise ValueError('concat alias without concat edge')
    if scratch is not None:
        if scratch['offset']<0 or scratch['offset']%64 or scratch['bytes']<=0 or \
           scratch['last']<scratch['first']:
            raise ValueError('invalid scratch interval')
        for t in tensors:
            live=max(scratch['first'],t['first'])<=min(scratch['last'],t['last'])
            overlap=max(scratch['offset'],t['offset'])<min(
                scratch['offset']+scratch['bytes'],t['offset']+t['bytes'])
            if live and overlap:
                raise ValueError('scratch overlaps live tensor')
        if ops is not None:
            attn=[idx for idx,code,_,_,_ in ops if code==2]
            if len(attn)!=1 or not (scratch['first']<=attn[0]<=scratch['last']):
                raise ValueError('scratch lifetime must cover attention op')


ALIGN=64


def _align_up(value):
    """
    64B 对齐: 字节数 → 向上取整后的地址
    """
    return (value+ALIGN-1)//ALIGN*ALIGN


def _merge_ranges(ranges):
    """
    合并物理字节区间: 区间表 → 按起点排序的不相交区间
    """
    merged=[]
    for lo,hi in sorted(ranges):
        if merged and lo<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],hi))
        else:
            merged.append((lo,hi))
    return merged


def _forbidden(item, placed):
    """
    禁止区间: 与 item 寿命相交的已放置 tensor 的物理字节范围并集
    """
    return _merge_ranges([(o['offset'],o['offset']+o['bytes']) for o in placed
                          if item['first']<=o['last'] and o['first']<=item['last']])


def _fit_lowest(forbidden, size):
    """
    最低合法地址: 跳过分段禁止区间, 取首个能放下的 64B 对齐空洞
    """
    off=0
    for lo,hi in forbidden:
        if off+size<=lo:
            return off
        off=max(off,_align_up(hi))
    return off


def _fit_best(forbidden, size):
    """
    最小空洞适配: 取能放下的最小 waste 空洞, 无空洞可放则接在禁止区间尾部
    """
    best=None
    prev=0
    for lo,hi in forbidden:
        start=_align_up(prev)
        if start+size<=lo:
            waste=lo-start-size
            if best is None or waste<best[0]:
                best=(waste,start)
        prev=max(prev,hi)
    return _align_up(prev) if best is None else best[1]


def _place(order, tensors, fit):
    """
    按给定顺序与适配策略放置: 张量表/顺序/适配器 → 各 tensor offset
    """
    placed=[]
    offsets=[0]*len(tensors)
    for idx in order:
        item=tensors[idx]
        offset=fit(_forbidden(item,placed),item['bytes'])
        offsets[idx]=offset
        placed.append(dict(item,offset=offset))
    return offsets


def _squeeze(plan):
    """
    压紧 pass: 从高地址到低地址逐个尝试下移, 直到不再变化
    """
    result=[dict(t) for t in plan]
    for _ in range(8):
        moved=False
        for idx in sorted(range(len(result)),key=lambda i:-result[i]['offset']):
            item=result[idx]
            others=result[:idx]+result[idx+1:]
            offset=_fit_lowest(_forbidden(item,others),item['bytes'])
            if offset<item['offset']:
                item['offset']=offset
                moved=True
        if not moved:
            break
    return result


def plan_arena(tensors, info=None, scratch=None, aliases=None, concat_aliases=None):
    """
    规划字节生命周期: 别名组/scratch 与张量一起装箱, 多顺序 × 多适配 + 压紧
    """
    ts=[dict(t) for t in tensors]
    aliases=list(aliases or [])
    concat_aliases=list(concat_aliases or [])
    pos_by_id={t['id']:i for i,t in enumerate(ts) if 'id' in t}
    member=set()
    groups=[]
    for dst,src in aliases:
        if dst not in pos_by_id or src not in pos_by_id or dst==src:
            raise ValueError('invalid alias ids')
        di,si=pos_by_id[dst],pos_by_id[src]
        if di in member or si in member:
            raise ValueError('duplicate alias member')
        member.update((di,si))
        # 物理别名: 生命周期取并集, 尺寸取大者; 各成员偏移在展开时同址
        groups.append(dict(name='%s@%s'%(ts[di]['name'],ts[si]['name']),
                           bytes=max(ts[di]['bytes'],ts[si]['bytes']),
                           first=min(ts[di]['first'],ts[si]['first']),
                           last=max(ts[di]['last'],ts[si]['last']),members=[si,di],
                           layout={di:0,si:0}))
    for ca in concat_aliases:
        dst=ca['dst']; srcs=list(ca['srcs'])
        if dst not in pos_by_id or not (2<=len(srcs)<=3) or dst in srcs:
            raise ValueError('invalid concat alias ids')
        idxs=[pos_by_id[dst]]+[pos_by_id[s] for s in srcs]
        if len(set(idxs))!=(1+len(srcs)) or any(i in member for i in idxs):
            raise ValueError('duplicate alias member')
        member.update(idxs)
        # 物理连续段: dst 覆盖 [base,base+dst.bytes); src 按通道顺序依次排在其后
        layout={idxs[0]:0}
        prefix=0
        for src,si in zip(srcs,idxs[1:]):
            layout[si]=prefix
            prefix+=ts[si]['bytes']
        groups.append(dict(name='%s@concat'%ts[idxs[0]]['name'],bytes=ts[idxs[0]]['bytes'],
                           first=min(ts[i]['first'] for i in idxs),
                           last=max(ts[i]['last'] for i in idxs),members=idxs,layout=layout))
    items=groups+[dict(t,_idx=i) for i,t in enumerate(ts) if i not in member]
    scr=None
    if scratch is not None:
        scr=dict(scratch)
        if scr['bytes']<=0 or scr['last']<scr['first']:
            raise ValueError('invalid scratch interval')
        scr['name']=scr.get('name','scratch')
        scr['kind']='scratch'
        items.append(scr)
    n=len(items)
    first=min((t['first'] for t in items),default=0)
    last=max((t['last'] for t in items),default=0)

    def live_bytes(item,op):
        if 'members' in item:
            # 物理组按整块计: 任一成员存活即占用整段连续/同址区间
            live=any(ts[m]['first']<=op<=ts[m]['last'] for m in item['members'])
            return item['bytes'] if live else 0
        return item['bytes'] if item['first']<=op<=item['last'] else 0

    # 下界: 同一物理别名组按当时存活成员的最大字节计一次
    peak=max(sum(live_bytes(t,op) for t in items) for op in range(first,last+1))
    keys={
        'size': lambda i:(-items[i]['bytes'],items[i]['first'],i),
        'size_life': lambda i:(-items[i]['bytes'],-(items[i]['last']-items[i]['first']),i),
        'life': lambda i:(-(items[i]['last']-items[i]['first']),-items[i]['bytes'],i),
        'start': lambda i:(items[i]['first'],-items[i]['bytes'],i),
        'end': lambda i:(items[i]['last'],-items[i]['bytes'],i),
    }
    fits={'lowest': _fit_lowest, 'best': _fit_best}
    best=None
    tries=[]
    for order_name,key in keys.items():
        order=sorted(range(n),key=key)
        for fit_name,fit in fits.items():
            offsets=_place(order,items,fit)
            plan=_squeeze([dict(t,offset=o) for t,o in zip(items,offsets)])
            validate_arena(plan)
            arena=_align_up(max((t['offset']+t['bytes'] for t in plan),default=0))
            score=(arena,sum(t['offset'] for t in plan))
            tries.append(dict(order=order_name,fit=fit_name,arena=arena))
            if best is None or score<best[0]:
                best=(score,plan,order_name,fit_name)
    offs=[0]*len(ts)
    scratch_out=None
    for item in best[1]:
        if item.get('kind')=='scratch':
            scratch_out=dict(item)
            scratch_out.pop('kind',None)
        elif 'layout' in item:
            for m,delta in item['layout'].items():
                if delta%64:
                    raise ValueError('alias member offset unaligned')
                offs[m]=item['offset']+delta
        elif 'members' in item:
            for m in item['members']:
                offs[m]=item['offset']
        else:
            offs[item['_idx']]=item['offset']
    plan=[dict(t,offset=offs[i]) for i,t in enumerate(ts)]
    arena=_align_up(max((t['offset']+t['bytes'] for t in plan),default=0))
    if scratch_out is not None:
        arena=_align_up(max(arena,scratch_out['offset']+scratch_out['bytes']))
    validate_pack_plan(plan,scratch_out,aliases,concat_aliases=concat_aliases)
    if info is not None:
        info.update(lower_bound_bytes=peak,order=best[2],fit=best[3],arena_bytes=arena,
                    tries=tries,scratch=scratch_out,
                    aliases=[dict(dst=d,src=s) for d,s in aliases],
                    concat_aliases=[dict(dst=c['dst'],srcs=list(c['srcs']))
                                    for c in concat_aliases])
    return plan


def write_quant_pack(conv, manifest_path, out_dir):
    """
    规范 IR 转 typed v2: 显式 Q/DQ、24层整数参数和 logical tensor arena
    """
    import torch
    from quantize_gt548 import digest
    manifest_path=Path(manifest_path)
    manifest=json.loads(manifest_path.read_text())
    spec=torch.load(manifest_path.parent/'quant_spec.pt',map_location='cpu',weights_only=False)
    if manifest['math_version']!=1 or manifest['quantized_layers']!=24 or digest(manifest_path.parent/'quant_spec.pt')!=manifest['spec_sha256']:
        raise ValueError('invalid quant manifest')
    if digest(conv.args.onnx)!=manifest.get('onnx_sha256',digest(conv.args.onnx)):
        raise ValueError('ONNX hash mismatch')
    out=Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError('refuse overwriting model artifacts')
    out.mkdir(parents=True,exist_ok=True)
    ops=[]
    tensors=[]
    byname={}
    segments=[]
    blob=bytearray()
    def seg(arr,dtype):
        a=np.asarray(arr,dtype=dtype)
        blob.extend(bytes((-len(blob))%64))
        off=len(blob)
        blob.extend(a.tobytes())
        sid=len(segments)
        segments.append((sid,off,a.size,a.nbytes,DTYPES[{'<f4':'f32','|i1':'s8','<i4':'s32','<u4':'u32'}[a.dtype.str]]))
        return sid
    def tensor(name,shape,dtype='f32',q=None):
        if name in byname:
            return byname[name]
        tid=len(tensors)
        item=dict(name=name,id=tid,shape=list(shape),dtype=dtype,bytes=int(np.prod(shape))*(4 if dtype=='f32' else 1),first=-1,last=-1,scale=(q or {}).get('scale',1.),zp=(q or {}).get('zp',0))
        tensors.append(item)
        byname[name]=tid
        return tid
    def op(code,ins,output,param=0):
        idx=len(ops)
        ops.append((idx,code,ins,output,param))
        for inp in ins:
            tensors[inp]['last']=idx
        if output!=255:
            if tensors[output]['first']==-1 and output!=0:
                tensors[output]['first']=idx
            tensors[output]['last']=idx
        return idx
    first=next(iter(conv.graph_inputs))
    # 输入容量: --input-shape 显式覆盖优先, 否则 ONNX 静态形状 (默认 65535); 每帧点数运行时仍可变
    pts_shape=conv.tensor_override.get(first)
    if conv.args.input_shape:
        pts_shape=tuple(conv.args.input_shape)
    tensor(first,pts_shape or (1,65535,6))
    # 支几何取自转换器解析出的 pillar (各支 grid 不同); 缺省落 200x80 单支
    g = conv.pillar or dict(grid_w=200, grid_h=80, max_pts=16,
                            voxel=[1.,.5,20.], pcr=[0.,-20.,-10.,200.,20.,10.])
    grid_w, grid_h = int(g['grid_w']), int(g['grid_h'])
    feat_rows = int(spec.get('feat_rows', 3096))
    front=[]
    for original in conv.ops[:4]:
        kind=original['kind']
        if kind=='pillarize':
            op(0,[byname[original['inputs'][0]]],255)
        elif kind=='vfe':
            # VFE 输出行容量 = 该支 MAX_NUMBER_OF_VOXELS (>= attention 上限); 运行时行数 = pillarNum
            tid=tensor(original['output'],(32,feat_rows,1))
            op(1,[0],tid)
        elif kind=='attn':
            tid=byname[original['inputs'][0]]
            byname[original['output']]=tid
            op(2,[tid],tid)
        elif kind=='scatter':
            # 融合 Scatter→QuantizeLinear: 填图时直接按 scatter_q 的 qparams 量化写 u8,
            # 不再产生 f32 填图缓冲; 空格写 zp (与先散 f32 再逐元素 Q 逐位相同)
            tid=tensor('scatter_q',(32,grid_h,grid_w),'u8',spec['edges']['scatter_q'])
            byname[original['output']]=tid
            op(17,[byname[original['inputs'][0]]],tid)
    for name,arr in conv.segs[:14]:
        front.append(seg(arr,'<f4'))
    layers=[]
    qlayers=[]
    qconcats=[]
    original_layers=[o for o in conv.ops if o['kind']=='conv']
    quant_layers=[o for o in spec['ops'] if o['kind']!='concat']
    if [o['layer']['name'] for o in original_layers]!=[o['name'] for o in quant_layers]:
        raise ValueError('normalized graph/quant layer names mismatch')
    for qo in spec['ops']:
        ins=[byname[n] for n in qo['inputs']]
        if qo['kind']=='concat':
            shape=(sum(tensors[i]['shape'][0] for i in ins),*tensors[ins[0]]['shape'][1:])
            tid=tensor(qo['name'],shape,'u8',spec['edges'][qo['name']])
            # 比例对齐参数与 PyTorch 参考同源: 同一 multiplier_shift, 同一 scale 比值, 板端不重算
            from quant_ref import multiplier_shift
            oq=spec['edges'][qo['name']]
            pairs=[multiplier_shift(spec['edges'][src]['scale']/oq['scale']) for src in qo['inputs']]
            op_idx=len(ops)
            op(6,ins,tid)
            qconcats.append(f'qconcat {op_idx} '+' '.join(f'{m} {r}' for m,r in pairs))
            continue
        i=len(layers)
        old=original_layers[i]['layer']
        cin=tensors[ins[0]]['shape'][0]
        hi,wi=tensors[ins[0]]['shape'][1:]
        k=qo['weight'].shape[-1]
        cout=qo['weight'].shape[1 if qo['kind']=='convt' else 0]
        shape=(cout,hi*k,wi*k) if qo['kind']=='convt' else (cout,(hi+2*qo['pad']-k)//qo['stride']+1,(wi+2*qo['pad']-k)//qo['stride']+1)
        tid=tensor(qo['name'],shape,'u8',spec['edges'][qo['name']])
        code=5 if qo['kind']=='convt' else 4
        op(code,ins,tid,i)
        sw=seg(qo['weight'].numpy(),'i1')
        sb=seg(qo['bias'].numpy(),'<i4')
        sm=seg(qo['multiplier'],'<i4')
        sr=seg(qo['shift'],'<u4')
        ss=seg(qo['weight_scale'].numpy(),'<f4')
        layers.append(f'layer {qo["name"]} {code} {k} {qo["stride"]} 0 {qo["pad"]} {int(qo["relu"])} {cin} {cout} {ins[0]} {tid} {sw} {sb}')
        qlayers.append(f'qlayer {i} {qo["axis"]} {sm} {sr} {ss}')
    dq=[]
    for head in ('hm','reg','vel'):
        src=byname['head_'+head]
        tid=tensor(head+'_dq',tensors[src]['shape'])
        op(16,[src],tid)
        dq.append(tid)
    # logits 网格 = backbone 出口 (scatter 网格 / out_size_factor=2), 各支不同
    output=tensor('logits',(5,grid_h//2,grid_w//2))
    op(6,dq,output)
    tensors[output]['last']=len(ops)
    # 共享 attention 工作区作为带寿命的 scratch 纳入 arena; 量化 concat 就地复用连续输入区间
    attn_op=next(idx for idx,code,_,_,_ in ops if code==2)
    scratch=dict(name='attn_scratch',bytes=ATTN_SCRATCH_BYTES,first=attn_op,last=attn_op)
    aliases=[]
    concat_aliases=[]
    for op_idx,code,ins,out_id,_ in ops:
        if code!=6 or out_id==255 or tensors[out_id]['dtype']!='u8' or not (2<=len(ins)<=3):
            continue
        srcs=list(ins)
        if any(tensors[s]['dtype']!='u8' for s in srcs):
            continue
        if sum(tensors[s]['bytes'] for s in srcs)!=tensors[out_id]['bytes']:
            continue
        if any(tensors[s]['last']!=tensors[out_id]['first'] for s in srcs):
            continue
        prefix=0; aligned=True
        for s in srcs:
            aligned=aligned and prefix%64==0
            prefix+=tensors[s]['bytes']
        if aligned:
            concat_aliases.append(dict(dst=out_id,srcs=srcs))
    plan_info={}
    plan=plan_arena(tensors,plan_info,scratch=scratch,aliases=aliases,
                    concat_aliases=concat_aliases)
    validate_pack_plan(plan,plan_info['scratch'],aliases,ops=ops,
                       concat_aliases=concat_aliases)
    arena=plan_info['arena_bytes']
    scr=plan_info['scratch']
    lines=['format 2',f'arena {arena}',
           f'scratch 0 {scr["bytes"]} {scr["first"]+1} {scr["last"]+1} {scr["offset"]}']
    for idx,code,ins,output,param in ops:
        padded=ins+[255]*(3-len(ins))
        lines.append(f'op {idx} {code} '+ ' '.join(map(str,padded))+f' {output} {param}')
    lines+=layers+qlayers+qconcats
    lines.append('vfe 0 12 32 0 1')
    lines.append('attn 0 32 32 3727c5ac '+ ' '.join(map(str,range(2,14))))
    lines.append('pillar %d %d %s %d'%(g['grid_w'],g['grid_h'],' '.join('%.9g'%v for v in g['voxel']+g['pcr']),g['max_pts']))
    # geometry <gridH> <gridW> <maxPts> <voxel0..2> <pcr0..5>: 与 FP32 包同格式, 运行期柱几何
    lines.append('geometry %d %d %d %s'%(g['grid_h'],g['grid_w'],g['max_pts'],
                                        ' '.join('%.9g'%v for v in g['voxel']+g['pcr'])))
    for sid,off,count,length,dtype in segments:
        lines.append(f'seg2 {sid} {off} {count} {length} {dtype}')
    for t in plan:
        bits=struct.unpack('<I',struct.pack('<f',t['scale']))[0]
        lines.append(f'tensor2 {t["id"]} {DTYPES[t["dtype"]]} '+ ' '.join(map(str,t['shape']))+f' {t["bytes"]} {t["offset"]} {t["first"]+1} {t["last"]+1} {bits:08x} {t["zp"]}')
    for dst,src in aliases:
        lines.append(f'alias {dst} {src}')
    for ca in concat_aliases:
        lines.append('alias_concat %d %d %s'%(ca['dst'],len(ca['srcs']),
                                             ' '.join(map(str,ca['srcs']))))
    lines+=['input 0 f32',f'output {output}']
    blob.extend(bytes((-len(blob))%64))
    (out/'weights.bin').write_bytes(blob)
    (out/'trk_model.cfg').write_text('\n'.join(lines)+'\n')
    meta=['pack_version 2','quant_math_version 1',f'arena_bytes {arena}',f'weights_bytes {len(blob)}',f'weights_sha256 {hashlib.sha256(blob).hexdigest()}',f'n_ops {len(ops)}',f'n_layers {len(layers)}',f'n_segs {len(segments)}','n_slayers 0',f'n_bufs {len(plan)}','input_shape '+' '.join(map(str,tensors[0]['shape'])),f'output_shape 5 {grid_h//2} {grid_w//2}',
          'qws_positions 64','qws_channels 8','qws_reduction 64']
    for key,value in conv.meta.items():
        meta.append(key+' '+(' '.join('%.9g'%float(v) for v in value) if isinstance(value,(list,tuple)) else '%.9g'%float(value)))
    (out/'meta_flat.txt').write_text('\n'.join(meta)+'\n')
    report=dict(pack_version=2,n_ops=len(ops),n_segs=len(segments),n_layers=len(layers),n_slayers=0,n_bufs=len(plan),weights_bytes=len(blob),convert_time_ms=0,arena_bytes=arena,tensors=plan,scratch=scr,aliases=[dict(dst=d,src=s) for d,s in aliases],concat_aliases=[dict(dst=c['dst'],srcs=list(c['srcs'])) for c in concat_aliases],planner=plan_info,manifest_sha256=digest(manifest_path),onnx_sha256=digest(conv.args.onnx))
    (out/'memory_plan.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
