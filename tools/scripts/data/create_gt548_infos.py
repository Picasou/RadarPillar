#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
548_DATASETv3 gt548_normal infos pkl 生成(item71 阶段 0)。

与 create_msr_data.py 的差别:
  - 数据根 = /mnt/d/DataSet/548/548_DATASETv3/dataset/gt548_normal(23,125 帧, 公盘只读)
  - 每帧 info 额外校验 FREESPACE/<id>.bin 存在性(freespace 双头训练的数据前提)
  - gt_database 跳过(gt_sampling 禁用口径, 同 create_msr_data_gt548.sh)
用法:
  python tools/scripts/data/create_gt548_infos.py --data_path <gt548_normal 根> [--workers N]
产物: <data_path>/{msr_infos_training,msr_infos_testing,msr_infos_val,msr_infos_trainval}.pkl
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

# LABELS 记录体 27B(gt548 LABELS/struct.json 的固化版; 生成时仍优先读盘上 struct.json,
# 不一致时以盘上为准并打印, 此表只做缺文件兜底)
_FALLBACK_LABELS_FIELDS = [
    ('id', '<u2'), ('x_m', '<i2'), ('y_m', '<i2'), ('z_m', '<i2'),
    ('vx_mps', '<i2'), ('vy_mps', '<i2'), ('heading_deg', '<i2'),
    ('width_m', '<u2'), ('length_m', '<u2'), ('height_m', '<u2'),
    ('type', 'u1'), ('type_confi', 'u1'), ('is_ghost', 'u1'),
    ('is_unpassable', 'u1'), ('is_attention', 'u1'),
    ('point_count', 'u1'), ('point_quality', 'u1'),
]


def load_labels_dtype(root):
    """
    LABELS 记录体 dtype: 优先读 <root>/LABELS/struct.json, 缺文件时回落 27B 固化表
    """
    import json
    json_path = root / 'LABELS' / 'struct.json'
    if json_path.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from pcdet.datasets.msr.msr_utils import load_struct_dtype
        return load_struct_dtype(str(json_path))[0]
    return np.dtype(_FALLBACK_LABELS_FIELDS)


def parse_labels_bin(path, dtype):
    """
    LABELS/<id>.bin → (gt_boxes(N,7) [x,y,z,l,w,h,heading_rad], names(N) str(type), vel(N,2))

    几何量 ×0.01(cm→m)、heading ×0.01 度→弧度、vx/vy ×0.01(cm/s→m/s),
    与 pcdet.datasets.msr.msr_utils.parse_label_boxes 同口径。
    """
    raw = np.fromfile(str(path), dtype=dtype)
    if raw.shape[0] == 0:
        return (np.zeros((0, 7), np.float32), np.array([], dtype=np.str_),
                np.zeros((0, 2), np.float32))
    x = raw['x_m'].astype(np.float64) * 0.01
    y = raw['y_m'].astype(np.float64) * 0.01
    z = raw['z_m'].astype(np.float64) * 0.01
    w = raw['width_m'].astype(np.float64) * 0.01
    l = raw['length_m'].astype(np.float64) * 0.01
    h = raw['height_m'].astype(np.float64) * 0.01
    heading = raw['heading_deg'].astype(np.float64) * 0.01 * np.pi / 180.0
    vx = raw['vx_mps'].astype(np.float64) * 0.01
    vy = raw['vy_mps'].astype(np.float64) * 0.01
    boxes = np.stack([x, y, z, l, w, h, heading], axis=1).astype(np.float32)
    names = np.array([str(int(t)) for t in raw['type']])
    vel = np.stack([vx, vy], axis=1).astype(np.float32)
    return boxes, names, vel


def read_ego_params(path, dtype):
    """
    PARAMS_DYNAMIC/<id>.bin → (ego_speed m/s, yaw_rate rad/s); 单条 84B 结构体直读物理量
    """
    if not path.exists():
        return 0.0, 0.0
    raw = np.fromfile(str(path), dtype=dtype)
    if raw.shape[0] == 0:
        return 0.0, 0.0
    rec = raw[0]
    ego_speed = float(rec['ego_speed'])
    yaw_rate = float(rec['ego_yawrate']) if ego_speed >= 0.5 else 0.0
    return ego_speed, yaw_rate


def main():
    parser = argparse.ArgumentParser(description='Generate gt548_normal dataset infos (with freespace check)')
    parser.add_argument('--data_path', type=str,
                        default='/mnt/d/DataSet/548/548_DATASETv3/dataset/gt548_normal',
                        help='gt548_normal dataset root (POINTS/LABELS/FREESPACE/PARAMS_DYNAMIC/IMAGES/IMAGESETS)')
    parser.add_argument('--workers', type=int, default=8, help='thread workers for info generation')
    parser.add_argument('--count_inside_pts', action='store_true', default=False,
                        help='also count points inside each gt box (slow; off by default, not needed by training)')
    args = parser.parse_args()

    root = Path(args.data_path)
    assert root.exists(), 'data root missing: %s' % root
    for sub in ('POINTS', 'LABELS', 'IMAGESETS', 'PARAMS_DYNAMIC', 'FREESPACE'):
        assert (root / sub).is_dir(), 'missing subdir: %s' % (root / sub)

    import json
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from pcdet.datasets.msr.msr_utils import load_struct_dtype

    labels_dtype = load_labels_dtype(root)
    params_dtype, _, _ = load_struct_dtype(str(root / 'PARAMS_DYNAMIC' / 'radar_dynamic.struct.json'))

    # 图片尺寸: 相机输出固定, 读首帧 PNG header 后全数据集复用(同 MsrDataset.get_image_shape)
    from PIL import Image
    image_shape = np.array([0, 0], dtype=np.int32)
    first_png = sorted(root.glob('IMAGES/*.png'))
    if first_png:
        with Image.open(str(first_png[0])) as im:
            w, h = im.size
        image_shape = np.array([h, w], dtype=np.int32)

    def build_split(split, has_label=True):
        ids_file = root / 'IMAGESETS' / ('%s.txt' % split)
        ids = [x.strip() for x in ids_file.read_text().splitlines() if x.strip()]
        infos = []
        n_missing_fs = 0
        n_missing_pts = 0
        for i, sample_id in enumerate(ids):
            pts_ok = (root / 'POINTS' / ('%s.bin' % sample_id)).exists()
            fs_ok = (root / 'FREESPACE' / ('%s.bin' % sample_id)).exists()
            if not pts_ok:
                n_missing_pts += 1
                print('WARN: POINTS missing, skip %s %s' % (split, sample_id))
                continue
            if not fs_ok:
                n_missing_fs += 1
            info = {
                'point_cloud': {'num_features': 6, 'lidar_idx': sample_id},
                'image': {'image_idx': sample_id, 'image_shape': image_shape.copy()},
            }
            ego_speed, yaw_rate = read_ego_params(root / 'PARAMS_DYNAMIC' / ('%s.bin' % sample_id), params_dtype)
            info['param'] = {'ego_speed': ego_speed, 'yaw_rate': yaw_rate}
            info['freespace'] = {'file': 'FREESPACE/%s.bin' % sample_id, 'exists': bool(fs_ok)}
            if has_label:
                boxes, names, vel = parse_labels_bin(root / 'LABELS' / ('%s.bin' % sample_id), labels_dtype)
                info['annos'] = {
                    'name': names,
                    'gt_boxes_lidar': boxes,
                    'gt_velocities': vel,
                    'score': np.ones((boxes.shape[0],), dtype=np.float32),
                }
            infos.append(info)
            if (i + 1) % 2000 == 0:
                print('%s: %d/%d' % (split, i + 1, len(ids)), flush=True)
        print('%s: %d infos (%d POINTS missing, %d FREESPACE missing)' %
              (split, len(infos), n_missing_pts, n_missing_fs))
        return infos

    print('=== create_gt548_infos ===')
    print('root   :', root)
    out = {}
    for split in ('training', 'testing'):
        infos = build_split(split, has_label=True)   # testing 也有标注(v3 交付口径), 与 MSRv2 同
        out[split] = infos
        with open(root / ('msr_infos_%s.pkl' % split), 'wb') as f:
            pickle.dump(infos, f)
        print('saved msr_infos_%s.pkl (%d frames)' % (split, len(infos)))

    # val 空表 + trainval 合表(与 create_msr_infos 产物布局一致, 训练配置 INFO_PATH 只用前两个)
    with open(root / 'msr_infos_val.pkl', 'wb') as f:
        pickle.dump([], f)
    with open(root / 'msr_infos_trainval.pkl', 'wb') as f:
        pickle.dump(out['training'] + out['testing'], f)

    total = len(out['training']) + len(out['testing'])
    assert total == 23125, 'expect 23125 frames, got %d' % total
    print('total %d frames == IMAGESETS rows OK' % total)
    print('=== done ===')


if __name__ == '__main__':
    main()
