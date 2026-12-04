"""MSR dataset utils: 动态 schema 解析 + 结构体 dtype 构建 + 特征加工。

核心机制:
- `load_struct_dtype` 运行时读 `<目录>/struct.json` 动态构建 np.dtype,以 total_size
  为准对齐磁盘(fields 累加不足则末尾补 `_pad` 数组字段,如 LABELS 27→28 补 1B)。
- scale 规则:
    POINTS  的 scale 字段可信(range×0.01, azi/elv×0.0001745, doppler×0.01),
           由调用处(msr_dataset.get_radar)应用,本模块的 `build_msr_features`
           接收的 points_raw 已是物理量。
    LABELS  几何量(x/y/z/w/l/h/heading)json scale=1.0 不准(实测),
           一律强制 ×0.01;heading 再 ×π/180 转弧度。
"""

import json
import warnings

import numpy as np

# json type name -> (numpy dtype string, size_in_bytes)
_TYPE_INFO = {
    'uint8': ('u1', 1),
    'int8': ('i1', 1),
    'uint16': ('<u2', 2),
    'int16': ('<i2', 2),
    'uint32': ('<u4', 4),
    'int32': ('<i4', 4),
    'float': ('<f4', 4),
    'double': ('<f8', 8),
}

# 18 列 src_feature_list 顺序(get_radar 产出, PointFeatureEncoder 选列)
# 前 3 列强制 xyz(满足基类 PointFeatureEncoder 的 src_feature_list[0:3]==['x','y','z'] 断言,
# 也是 voxel 取 points[:,0:3] 的契约)。原始直传列名以 json output_name 为准。
MSR_FEATURE_ORDER = [
    'x', 'y', 'z',                                                                # 前 3 强制 xyz
    'range_m', 'doppler_mps', 'ang_rad', 'elv_rad', 'rcs', 'snr',
    'doppler_anti_amb_confi', 'exist_confidence', 'frame', 'beam', 'extra_cnt',  # 原始直传 11
    'dop_x', 'dop_y',                                                            # 速度分解-雷达系 2
    'dop_x_gnd', 'dop_y_gnd',                                                    # 速度分解-地面系 2
]


def load_struct_dtype(json_path):
    """动态读 struct.json 构建 np.dtype。

    Returns:
        (dtype, total_size, output_names):
            dtype         : np.dtype,itemsize == total_size(以 total_size 为准补 padding)
            total_size    : 选中结构体(字段最多者)的 total_size
            output_names  : list[str],按 fields 顺序的 output_name(缺则 fallback 到 name)
    """
    with open(json_path) as f:
        spec = json.load(f)
    # schema 2.0 起 structures 可能先声明 header 再声明记录体(如 LABELS: gt_radar_target_header
    # 8B + gt_radar_target_info 27B,但每帧 bin 落盘仍是纯记录体无 header);选字段最多的结构体,
    # 单结构 spec 行为与旧版 structures[0] 完全一致
    st = max(spec['structures'], key=lambda s: len(s['fields']))
    total_size = st['total_size']
    fields = st['fields']

    np_fields = []
    output_names = []
    # 用 type_mapping 的 size 精确累加(不依赖 json 的 offset)
    # dtype 字段名直接用 output_name(契约名),与 build/parse 的取列名对齐
    field_sum = 0
    for fld in fields:
        np_type, size = _TYPE_INFO[fld['type']]
        out_name = fld.get('output_name', fld['name'])
        np_fields.append((out_name, np_type))
        output_names.append(out_name)
        field_sum += size

    pad = total_size - field_sum
    if pad > 0:
        # 子数组字段对齐磁盘:用 (dtype, shape) 形式避免 numpy 弃用警告
        np_fields.append(('_pad', 'u1', (pad,)))
    elif pad < 0:
        raise ValueError(
            f"fields size {field_sum} > total_size {total_size} in {json_path}")

    dtype = np.dtype(np_fields)
    assert dtype.itemsize == total_size, \
        f"dtype {dtype.itemsize} != total_size {total_size}"
    return dtype, total_size, output_names


def build_msr_features(points_raw, output_names, ego_speed=0.0, yaw_rate=0.0):
    """从原始解包点数组产出 18 列 src_feature_list(按 MSR_FEATURE_ORDER 顺序)。

    Args:
        points_raw   : np.ndarray(结构化 dtype),已应用 POINTS scale(物理量)
        output_names : list[str],与 points_raw.dtype.names 顺序对齐(契约存在性判定)
        ego_speed    : 自车纵向速度(m/s),静止时 0
        yaw_rate     : 自车横摆角速度(rad/s)

    Returns:
        np.ndarray shape=(N,18) dtype=float32

    缺 output_name 的列 warning + 补 0。
    """
    N = points_raw.shape[0]
    out = np.zeros((N, 18), dtype=np.float32)

    def col(name):
        # 按 output_name 契约判定存在性;取数直接用字段名(output_names 仅作 in 判定)
        if name in output_names:
            return points_raw[name].astype(np.float32)
        warnings.warn(
            f"MSR: output_name '{name}' missing in json, filled with 0")
        return np.zeros(N, dtype=np.float32)

    rg = col('range_m'); azi = col('ang_rad'); elv = col('elv_rad')
    doppler = col('doppler_mps')

    # 极坐标 → 笛卡尔(azi/elv 已是弧度)
    x = rg * np.cos(azi) * np.cos(elv)
    y = rg * np.sin(azi) * np.cos(elv)
    z = rg * np.sin(elv)

    # 径向速度投影到雷达系 x/y
    dop_x = doppler * np.cos(azi)
    dop_y = doppler * np.sin(azi)
    # 地面系补偿(简化:ego 沿 x 前进;ego_speed=0 时等于 dop_x/dop_y)
    dop_x_gnd = dop_x - ego_speed
    dop_y_gnd = dop_y + ego_speed * np.tan(yaw_rate)

    # 按 MSR_FEATURE_ORDER 顺序拼接:前 3 是 xyz,然后原始 11 列,然后 dop_*
    feats = [
        x, y, z,                                                                    # 前 3 强制 xyz
        rg, doppler, azi, elv, col('rcs'), col('snr'),
        col('doppler_anti_amb_confi'), col('exist_confidence'),
        col('frame'), col('beam'), col('extra_cnt'),                               # 原始直传 11
        dop_x, dop_y,                                                               # 速度分解-雷达系
        dop_x_gnd, dop_y_gnd,                                                       # 速度分解-地面系
    ]

    assert len(feats) == 18
    for i, f in enumerate(feats):
        out[:, i] = f
    return out


def parse_label_boxes(label_raw, output_names):
    """解 LABELS 结构体 → (gt_boxes, gt_names, gt_vel)。

    LABELS 几何量(json scale=1.0 不准,实测)一律强制 ×0.01:cm→m。
    heading 再 ×π/180 转弧度(raw×0.01 = 度)。
    vx/vy 同 ×0.01(cm/s→m/s),口径为车体系对地速度(静止物实测≈0)。

    Args:
        label_raw    : np.ndarray(结构化 dtype)
        output_names : list[str],契约存在性判定

    Returns:
        gt_boxes : np.ndarray shape=(N,7) [x,y,z,dx=l,dy=w,dz=h,heading(rad)] float32
        gt_names : np.ndarray shape=(N,) str(type)
        gt_vel   : np.ndarray shape=(N,2) [vx,vy](m/s, 车体系对地) float32
    """
    def col(name):
        if name in output_names:
            return label_raw[name].astype(np.float64)
        warnings.warn(f"MSR label: '{name}' missing, filled 0")
        return np.zeros(len(label_raw), dtype=np.float64)

    # 几何量 ×0.01(cm → m);heading ×0.01 → 度,再 ×π/180 → 弧度
    x = col('x_m') * 0.01
    y = col('y_m') * 0.01
    z = col('z_m') * 0.01
    w = col('width_m') * 0.01
    l = col('length_m') * 0.01
    h = col('height_m') * 0.01
    heading = col('heading_deg') * 0.01 * np.pi / 180.0
    vx = col('vx_mps') * 0.01
    vy = col('vy_mps') * 0.01

    type_col = col('type').astype(np.int32)
    # gt_boxes 顺序: [x,y,z, dx=l, dy=w, dz=h, heading]
    gt_boxes = np.stack([x, y, z, l, w, h, heading], axis=1).astype(np.float32)
    gt_names = np.array([str(t) for t in type_col])
    gt_vel = np.stack([vx, vy], axis=1).astype(np.float32)
    return gt_boxes, gt_names, gt_vel


def boxes_lidar_to_pseudo_camera(boxes_lidar):
    """
    lidar 框 → camera 风格字段: (N,7)[x,y,z,dx,dy,dz,heading] → (location(N,3)[x右,y底心,z前], dimensions(N,3)[l,h,w], rotation_y(N))

    免 calib 纯轴变换,与 boxes3d_lidar_to_kitti_camera 在单位 calib 下逐元素一致;
    GT/pred 同变换,BEV/3D IoU 与 lidar 系严格等价。
    """
    boxes = np.asarray(boxes_lidar, dtype=np.float64)
    x, y, z, dx, dy, dz, heading = [boxes[:, i:i + 1] for i in range(7)]
    location = np.concatenate([-y, -(z - dz / 2), x], axis=1)
    dimensions = np.concatenate([dx, dz, dy], axis=1)
    rotation_y = (-heading - np.pi / 2)[:, 0]
    return location, dimensions, rotation_y
