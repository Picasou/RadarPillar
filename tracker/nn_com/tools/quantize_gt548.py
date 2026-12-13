#!/usr/bin/env python3
"""真实 checkpoint PTQ: CPU 折叠、校准与独立整数参考，禁止训练。"""
import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from quant_ref import quantize_f32, multiplier_shift, run_integer_graph, dequantize_u8

ROOT = pathlib.Path(__file__).resolve().parents[3]
# VFE 输出行容量: 单支 200x80 为 3096; 三分支各支写入 (默认 3096 保持旧行为)
FEAT_ROWS = [3096]


def digest(path):
    """
    文件身份: 返回 SHA256
    """
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def folded_hash(ops):
    """
    折叠权重身份: 24 层 weight/bias 的确定性 SHA256
    """
    h = hashlib.sha256()
    for op in ops:
        if op['kind'] == 'concat':
            continue
        h.update(op['name'].encode())
        h.update(op['weight'].numpy().tobytes())
        h.update(op['bias'].numpy().tobytes())
    return h.hexdigest()


def validate_lists(calib, evaluation):
    """
    校验隔离: 非空且帧和源序列不得重叠
    """
    if not calib or not evaluation:
        raise ValueError('calibration/evaluation lists must be nonempty')
    for key in ('frame', 'sequence'):
        if {x[key] for x in calib} & {x[key] for x in evaluation}:
            raise ValueError('calibration/evaluation overlap: '+key)


def read_points(dataset, frame):
    """
    原始数据准备: 复用 MSR schema/特征实现，输出真实 PFE 六列
    """
    spec = importlib.util.spec_from_file_location('quant_msr_utils', ROOT/'pcdet/datasets/msr/msr_utils.py')
    util = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(util)
    dt, _, names = util.load_struct_dtype(dataset/'POINTS/struct.json')
    raw = np.fromfile(dataset/'POINTS'/f'{frame}.bin', dtype=dt)
    scaled = np.zeros(len(raw), dtype=[(n, '<f8') for n in names])
    fields = json.loads((dataset/'POINTS/struct.json').read_text())['structures'][0]['fields']
    scales = {f.get('output_name',f['name']): f.get('scale',1.) for f in fields}
    for n in names:
        scaled[n] = raw[n].astype(np.float64) * (scales[n] if n in ('range_m','doppler_mps','ang_rad','elv_rad') else 1.)
    dtp, _, _ = util.load_struct_dtype(dataset/'PARAMS_DYNAMIC/radar_dynamic.struct.json')
    params = np.fromfile(dataset/'PARAMS_DYNAMIC'/f'{frame}.bin', dtype=dtp)
    ego = float(params['ego_speed'][0]) if len(params) else 0.
    yaw = float(params['ego_yawrate'][0]) if len(params) else 0.
    return np.ascontiguousarray(util.build_msr_features(scaled,names,ego,yaw)[:, [0,1,2,16,17,7]])


def folded(state, conv, bn=None, axis=0, eps=1e-3):
    """
    BN 折叠: 真实 checkpoint tensor 生成规范权重和 bias
    """
    w = state[conv+'.weight'].clone()
    b = state.get(conv+'.bias', torch.zeros(w.shape[axis])).clone()
    if bn:
        scale = state[bn+'.weight']/torch.sqrt(state[bn+'.running_var']+eps)
        shape = [1]*w.ndim
        shape[axis] = len(scale)
        w *= scale.reshape(shape)
        b = (b-state[bn+'.running_mean'])*scale+state[bn+'.bias']
    return w.contiguous(), b.contiguous()


def build_graph(state):
    """
    checkpoint 规范图: 对应已批准 gt548 的24个卷积类层与分支
    """
    ops = []
    def add(name, source, conv, bn, stride=1, pad=1, kind='conv', relu=True, eps=1e-3):
        w,b = folded(state, conv,bn,1 if kind=='convt' else 0,eps)
        ops.append(dict(name=name,inputs=[source],weight=w,bias=b,stride=stride,pad=pad,kind=kind,relu=relu))
    prev = 'scatter_q'
    for block, count in enumerate([4,6,6]):
        for index in range(count):
            name = f'blk{block}_l{index}'
            add(name, prev, f'backbone_2d.blocks.{block}.{1+index*3}',f'backbone_2d.blocks.{block}.{2+index*3}',2 if index==0 else 1)
            prev=name
        saved=prev
        add(f'deblock{block}',prev,f'backbone_2d.deblocks.{block}.0',f'backbone_2d.deblocks.{block}.1',2**block,0,'convt' if block else 'conv')
        prev=saved
    ops.append(dict(name='neck_concat',kind='concat',inputs=['deblock0','deblock1','deblock2']))
    add('head_shared','neck_concat','dense_head.shared_conv.0','dense_head.shared_conv.1',eps=1e-5)
    add('head_trunk','head_shared','dense_head.tasks.0.trunk.conv.conv','dense_head.tasks.0.trunk.norm',eps=1e-5)
    for head in ('hm','reg','vel'):
        add('head_'+head,'head_trunk','dense_head.tasks.0.'+head,None,pad=0,relu=False)
    return ops


def front_f32(points, state, max_pillars=512, geo=None):
    """
    独立 CPU 前置: 首现顺序体素化、原 VFE/Attention 数学与 Scatter; geo 给定支几何
    """
    if geo is None:
        geo = dict(voxel=[1.,0.5,20.], pcr=[0.,-20.,-10.,200.,20.,10.], grid=[200,80,1])
    voxel=geo['voxel']; pcr=geo['pcr']
    grid_w,grid_h=int(geo['grid'][0]),int(geo['grid'][1])
    groups = {}
    for row in points:
        x,y,z = row[:3]
        if pcr[0]<=x<pcr[3] and pcr[1]<=y<pcr[4] and pcr[2]<=z<pcr[5]:
            key=(int(np.floor((y-pcr[1])/voxel[1])),int(np.floor((x-pcr[0])/voxel[0])))
            if key not in groups:
                groups[key]=[]
            if len(groups[key])<16:
                groups[key].append(row)
    if len(groups)>max_pillars:
        raise OverflowError(f'attention capacity M={len(groups)} > {max_pillars}')
    bev=torch.zeros(32,grid_h,grid_w)
    if not groups:
        return bev,0
    coords=list(groups)
    vox=torch.zeros(len(groups),16,6)
    nums=torch.tensor([len(g) for g in groups.values()])
    for i,g in enumerate(groups.values()):
        vox[i,:len(g)]=torch.from_numpy(np.asarray(g))
    mean=vox[:,:,:3].sum(1,keepdim=True)/nums[:,None,None]
    center=vox[:,:,:3].clone()
    # 柱中心 = voxel/2 + pcr_min, 与 PillarVFE.x_offset/y_offset 同口径
    center[:,:,0]-=torch.tensor([xi*voxel[0]+voxel[0]/2+pcr[0] for (yi,xi) in coords])[:,None]
    center[:,:,1]-=torch.tensor([yi*voxel[1]+voxel[1]/2+pcr[1] for (yi,xi) in coords])[:,None]
    features=torch.cat([vox,vox[:,:,:3]-mean,center],-1)
    features*= (torch.arange(16)[None,:]<nums[:,None])[:,:,None]
    w,b=folded(state,'vfe.pfn_layers.0.linear','vfe.pfn_layers.0.norm')
    feat=F.relu(F.linear(features,w,b)).amax(1)
    q,k,v=F.linear(feat,state['backbone_3d.attn.in_proj_weight'],state['backbone_3d.attn.in_proj_bias']).chunk(3,-1)
    attn=torch.softmax((q*(32**-.5))@k.t(),-1)@v
    feat=F.layer_norm(feat+F.linear(attn,state['backbone_3d.attn.out_proj.weight'],state['backbone_3d.attn.out_proj.bias']),(32,),state['backbone_3d.norm1.weight'],state['backbone_3d.norm1.bias'],1e-5)
    ff=F.linear(F.gelu(F.linear(feat,state['backbone_3d.ffn.0.weight'],state['backbone_3d.ffn.0.bias'])),state['backbone_3d.ffn.2.weight'],state['backbone_3d.ffn.2.bias'])
    feat=F.layer_norm(feat+ff,(32,),state['backbone_3d.norm2.weight'],state['backbone_3d.norm2.bias'],1e-5)
    for i,(y,x) in enumerate(coords):
        bev[:,y,x]=feat[i]
    return bev,len(groups)


def float_graph(bev, ops):
    """
    折叠浮点图: 仅用于 PTQ observer 与相对 FP32 精度，不作为整数 oracle
    """
    values={'scatter_q':bev}
    for op in ops:
        x=values[op['inputs'][0]]
        if op['kind']=='concat':
            y=torch.cat([values[s] for s in op['inputs']],0)
        elif op['kind']=='convt':
            y=F.conv_transpose2d(x[None],op['weight'],op['bias'],stride=op['stride'])[0]
        else:
            y=F.conv2d(x[None],op['weight'],op['bias'],stride=op['stride'],padding=op['pad'])[0]
        if op.get('relu'):
            y=F.relu(y)
        values[op['name']]=y
    return values


def make_qparams(lo, hi):
    """
    Minmax 参数: 含真实零的范围生成 f32 scale 和 UINT8 zero_point
    """
    lo,hi=min(float(lo),0.),max(float(hi),0.)
    scale=float(np.float32(max((hi-lo)/255.,1e-12)))
    return dict(scale=scale,zp=max(0,min(255,round(-lo/scale))))


def freeze_quant(ops, ranges):
    """
    冻结 PTQ: 逐输出通道 INT8、INT32 bias 与定点 requant 参数
    """
    edges={name:make_qparams(*bounds) for name,bounds in ranges.items()}
    qops=[]
    for op in ops:
        qop=dict(op)
        if op['kind']!='concat':
            axis=1 if op['kind']=='convt' else 0
            reduce=tuple(i for i in range(4) if i!=axis)
            sw=(op['weight'].abs().amax(reduce)/127.).clamp_min(1e-12)
            shape=[1]*4
            shape[axis]=len(sw)
            wq=torch.round(op['weight']/sw.reshape(shape)).clamp(-127,127).to(torch.int8)
            sx=edges[op['inputs'][0]]['scale']
            sy=edges[op['name']]['scale']
            bs=sw.double()*sx
            bq=torch.round(op['bias'].double()/bs).to(torch.int64)
            k=op['weight'].shape[0] if axis==1 else op['weight'][0].numel()
            bound=k*max(edges[op['inputs'][0]]['zp'],255-edges[op['inputs'][0]]['zp'])*127+bq.abs()
            if torch.any(bound>=2**31):
                raise OverflowError('conservative INT32 bound: '+op['name'])
            mr=[multiplier_shift(float(sx*v/sy)) for v in sw.double()]
            qop.update(weight=wq,bias=bq.to(torch.int32),weight_scale=sw,axis=axis,multiplier=[p[0] for p in mr],shift=[p[1] for p in mr])
        qops.append(qop)
    return dict(math_version=1,mixed=True,ops=qops,edges=edges,tile=256,feat_rows=FEAT_ROWS[0])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cfg',type=pathlib.Path,required=True)
    parser.add_argument('--ckpt',type=pathlib.Path,required=True)
    parser.add_argument('--calib-list',type=pathlib.Path,required=True)
    parser.add_argument('--eval-list',type=pathlib.Path,required=True)
    parser.add_argument('--out',type=pathlib.Path,required=True)
    parser.add_argument('--dataset',type=pathlib.Path,default=pathlib.Path('/mnt/d/DataSet/548/DataSet/train_548_dataset/gt548_normal'))
    parser.add_argument('--eval-limit',type=int,default=1)
    parser.add_argument('--onnx',type=pathlib.Path,help='可选: 绑定量化图来源ONNX的hash')
    parser.add_argument('--branch',type=int,default=None,help='三分支 ckpt: 取 branches.<i> 的权重')
    parser.add_argument('--geometry-json',type=pathlib.Path,default=None,
                        help='三分支几何: {voxel,pcr,grid} (不传则单支 200x80)')
    args=parser.parse_args()
    calib=json.loads(args.calib_list.read_text())
    evaluation=json.loads(args.eval_list.read_text())
    validate_lists(calib,evaluation)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('refusing to overwrite existing PTQ artifacts')
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    state=torch.load(args.ckpt,map_location='cpu',weights_only=False)['model_state']
    if args.branch is not None:
        # 三分支 ckpt: 每支权重前缀 branches.<i>., 取出后剥前缀并映射回单支模块名,
        # 供 build_graph/front_f32 原样复用
        prefix=f'branches.{args.branch}.'
        raw={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
        if not raw:
            raise ValueError(f'ckpt 无 {prefix} 前缀权重, 不是三分支 ckpt')
        remap=(('backbone.','backbone_2d.'),('head.','dense_head.'),('attention.','backbone_3d.'))
        state={}
        for k,v in raw.items():
            for a,b in remap:
                if k.startswith(a):
                    k=b+k[len(a):]
                    break
            state[k]=v
    geo=json.loads(args.geometry_json.read_text()) if args.geometry_json else None
    # 每支 VFE 输出行容量 = 该支 MAX_NUMBER_OF_VOXELS['test'] (quant_pack 读 spec['feat_rows'])
    feat_rows = int(geo['feat_rows']) if (geo and 'feat_rows' in geo) else 3096
    FEAT_ROWS[0] = feat_rows
    ops=build_graph(state)
    ranges={}
    with torch.no_grad():
        for item in calib:
            points=read_points(args.dataset,item['frame'])
            bev,m=front_f32(points,state,geo=geo)
            values=float_graph(bev,ops)
            for name,value in values.items():
                lo,hi=float(value.min()),float(value.max())
                old=ranges.get(name,(lo,hi))
                ranges[name]=(min(lo,old[0]),max(hi,old[1]))
            print(f'calibration frame={item["frame"]} M={m}',flush=True)
        quant=freeze_quant(ops,ranges)
        torch.save(quant,args.out/'quant_spec.pt')
        manifest=dict(math_version=1,mixed=True,quantized_layers=sum(op['kind']!='concat' for op in ops),folded_weights_sha256=folded_hash(quant['ops']),checkpoint_sha256=digest(args.ckpt),cfg_sha256=digest(args.cfg),calibration_sha256=digest(args.calib_list),evaluation_sha256=digest(args.eval_list),spec_sha256=digest(args.out/'quant_spec.pt'),edges=quant['edges'],layers=[])
        for op in quant['ops']:
            manifest['layers'].append({k:(v.tolist() if torch.is_tensor(v) and k=='weight_scale' else v) for k,v in op.items() if k not in ('weight','bias')})
        (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        for item in evaluation[:args.eval_limit]:
            points=np.fromfile(item['points'],np.float32).reshape(-1,6) if 'points' in item else read_points(args.dataset,item['frame'])
            bev,m=front_f32(points,state,geo=geo)
            qin=quantize_f32(bev,**dict(scale=quant['edges']['scatter_q']['scale'],zp=quant['edges']['scatter_q']['zp']))
            start=time.monotonic()
            heads,outputs=run_integer_graph(qin,quant,capture=True)
            f32=float_graph(bev,ops)
            target=args.out/item['frame']
            target.mkdir()
            bev.numpy().tofile(target/'scatter.f32.bin')
            qin.numpy().tofile(target/'scatter_q.u8.bin')
            errors={}
            for name,value in outputs.items():
                value.numpy().tofile(target/(name+'.u8.bin'))
                qp=quant['edges'][name]
                diff=dequantize_u8(value,qp['scale'],qp['zp'])-f32[name]
                errors[name]={'shape':list(value.shape),'max_abs':float(diff.abs().max()),'rmse':float(diff.square().mean().sqrt())}
            (target/'fp32_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
            print(f'integer frame={item["frame"]} M={m} layers=24 elapsed={time.monotonic()-start:.3f}s',flush=True)


if __name__=='__main__':
    main()
