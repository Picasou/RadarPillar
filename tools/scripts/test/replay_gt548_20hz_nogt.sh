#!/usr/bin/env bash
# gt548 三模型 × 10 序列 10Hz 回灌 (test_548 无 GT, 跳过评估只做结构校验)
#
# 用法: bash tools/scripts/test/replay_gt548_20hz_nogt.sh [--no-skip] [--limit N] [model_filter]
#   --no-skip     忽略 done 标记重跑
#   --limit N     每模型只跑前 N 条序列 (冒烟用)
#   model_filter  只跑 tag 含该子串的模型
#
# 副本根: /mnt/d/DataSet/548/DataSet/.test/<model>/<seq>   (ros2bag 硬链接, 不重复占盘)
# 工作目录: .tmp/gt548-fullchain/replay            (cfg/log/done/summary)
set -uo pipefail
cd /home/admin/projects/RadarPillar   # 工程根

SEL=.tmp/gt548-fullchain/selection.json
MODELS=.tmp/gt548-fullchain/models.json
LOGDIR=.tmp/gt548-fullchain/replay
DST=/mnt/d/DataSet/548/DataSet/.test
CFGDIR=$LOGDIR/cfg; LOGS=$LOGDIR/logs; DONE=$LOGDIR/done
VERIFY=tools/scripts/test/verify_replay_nogt.py
BASE_CFG=tracker/checker_py/cfg_checker_py.yaml
PYTHONPATH_VAL="$PWD:$PWD/tools/utils/visual_utils"
mkdir -p "$CFGDIR" "$LOGS" "$DONE"

NO_SKIP=0; LIMIT=0; MODEL_FILTER=""
while [ $# -gt 0 ]; do
    case "$1" in
        --no-skip) NO_SKIP=1; shift ;;
        --limit)   LIMIT="$2"; shift 2 ;;
        *)         MODEL_FILTER="$1"; shift ;;
    esac
done

[ -f "$SEL" ]    || { echo "[replay] 缺抽样清单 $SEL"; exit 1; }
[ -f "$MODELS" ] || { echo "[replay] 缺模型清单 $MODELS"; exit 1; }

python3 - "$SEL" "$MODELS" "$LOGDIR" "$DST" "$NO_SKIP" "$LIMIT" "$MODEL_FILTER" \
        "$VERIFY" "$BASE_CFG" "$PYTHONPATH_VAL" <<'PY'
import copy, json, os, subprocess, sys, time
from pathlib import Path
import yaml

(sel_p, models_p, logdir_p, dst_p, no_skip, limit, model_filter,
 verify_p, base_cfg_p, py_path) = sys.argv[1:11]

sel = json.loads(Path(sel_p).read_text(encoding='utf-8'))
units = sel['units']
if int(limit) > 0:
    units = units[:int(limit)]
models = json.loads(Path(models_p).read_text(encoding='utf-8'))
if model_filter:
    models = [m for m in models if model_filter in m['tag']]
    if not models:
        raise SystemExit(f'--model-filter={model_filter} 未匹配')

logdir = Path(logdir_p); dst_root = Path(dst_p)
base = yaml.safe_load(Path(base_cfg_p).read_text(encoding='utf-8'))
HZ = 10                                            # 10Hz: 与训练数据 / AUTOSIL struct 契约一致
CYCLE = 1.0 / HZ


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def link_or_copy(src: Path, dst: Path):
    """文件硬链接 (跨盘/不支持时回退拷贝): 省盘, 源只读不动."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil as sh
        sh.copy2(src, dst)


def prepare_copy(src: Path, dst: Path) -> str:
    """副本就绪: 数据流逐文件复制 (跨盘硬链接退化为拷贝).

    旧副本存在但缺 radar.default (上一轮清空/残留) 时清掉重建, 不阻断;
    只有「非空且含无法删除的内容」才报错。
    """
    if dst.is_dir() and (dst / 'radar.default').is_dir():
        return 'reuse'
    if dst.is_dir():
        import shutil as _sh
        for p in sorted(dst.iterdir(), reverse=True):
            try:
                _sh.rmtree(p) if p.is_dir() else p.unlink()
            except OSError as e:
                raise RuntimeError(f'副本残留无法清理, 需人工核实: {p} ({e})') from e
        dst.rmdir()
    for p in src.rglob('*'):
        if p.is_file():
            link_or_copy(p, dst / p.relative_to(src))
    return 'link'


def build_cfg(model, seq_path, out_cfg):
    """单次回灌 cfg: 只改数据源/模型/落盘/10Hz 口径, 滤波关联参数沿用基线."""
    cfg = copy.deepcopy(base)
    cfg['DATA']['paths'] = [seq_path]
    cfg['DATA']['source'] = 'rosbag'
    cfg['DATA']['rosbag_native_hz'] = HZ
    cfg['MODEL']['cfg'] = model['cfg']
    cfg['MODEL']['ckpt'] = model['ckpt']
    cfg['MODEL']['device'] = model.get('device', 'cuda')
    cfg['RUN']['mode'] = 2
    cfg['RUN']['save'] = 1
    cfg['RUN']['overlap'] = 1
    cfg['RUN']['save_det'] = 1                   # 另存模型检测输出 0300/0301 (与 0200/0201 航迹独立)
    cfg['RUN']['vds']['cycle_s'] = CYCLE        # 10Hz 帧轴 (AUTOSIL struct 契约)
    cfg.setdefault('MANAGER', {})['dt'] = CYCLE  # 评估/速度估计口径同步
    cfg['EVALUATE']['type'] = 0                  # 无 GT, 关闭评估
    cfg['LOG'] = dict(enable=1, level='full', dir='')
    cfg.setdefault('MANAGER', {}).update(
        merge_method='mahalanobis', merge_dist=2.2, merge_len_m=5.0, merge_wid_m=2.0)
    cfg.setdefault('MATCH', {}).update(gap_type=1, gap_dim=2, thresh=4.0)
    cfg['MODEL']['score_thresh'] = float(model.get('score_thresh') or 0.1)
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')


def expected_frames(seq: Path) -> int:
    """期望帧数: 2021 ego 记录数.

    tracker 侧 resample_100ms 先把 20Hz 收敛到 100ms 网格, 再由
    fit_native_count 向原生流收敛; test_548 无 GT, 唯一基准是 2021 的条数。
    实测 650 帧 rosbag → 网格 329 槽 == 2021 的 329 条, 故直接用 2021 计数。
    """
    vdd = seq / 'radar.default' / '2021.00000.bin'
    return vdd.stat().st_size // 84 if vdd.exists() else 0


total = len(models) * len(units)
log(f'开始: {len(models)} 模型 × {len(units)} 序列 = {total} 次回灌  (10Hz, 无 GT)')
log(f'  模型: {", ".join(m["tag"] for m in models)}')
log(f'  副本根: {dst_root}')

rows, idx = [], 0
for model in models:
    for unit in units:
        idx += 1
        seq_name = unit['name']
        run_id = f'{model["tag"]}__{seq_name}'
        row = {'model': model['tag'], 'seq': seq_name, 'run_id': run_id,
               'status': 'FAIL', 'reason': ''}
        marker = Path(logdir_p) / 'done' / f'{run_id}.ok'
        if not int(no_skip) and marker.is_file():
            log(f'[{idx}/{total}] {run_id} 已完成, 跳过')
            row.update(status='PASS', reason='skip(done)')
            rows.append(row); continue

        log(f'[{idx}/{total}] {run_id}')
        src = Path(unit['path'])
        dst = dst_root / model['tag'] / seq_name
        try:
            row['copy'] = prepare_copy(src, dst)
        except Exception as e:
            row['reason'] = f'副本准备失败: {e}'
            rows.append(row); log(f"  FAIL  {row['reason']}"); continue

        cfg_path = Path(logdir_p) / 'cfg' / f'checker_{run_id}.yaml'
        build_cfg(model, str(dst), cfg_path)

        run_log = Path(logdir_p) / 'logs' / f'{run_id}.log'
        env = dict(os.environ, PYTHONPATH=py_path)
        with open(run_log, 'w', encoding='utf-8') as fh:
            p = subprocess.run([sys.executable, '-m', 'tracker.checker_py.tracker',
                                '--cfg', str(cfg_path)], cwd=os.getcwd(), env=env,
                               stdout=fh, stderr=subprocess.STDOUT)
        row['returncode'] = p.returncode
        if p.returncode != 0:
            row['reason'] = f'tracker 退出码 {p.returncode}'
            rows.append(row); log(f"  FAIL  {row['reason']}"); continue

        expect = expected_frames(src)
        vcmd = [sys.executable, verify_p, '--copy', str(dst), '--src', str(src),
                '--axis', 'grid', '--frames', str(expect)]
        if not model.get('classless', True):
            vcmd.append('--no-classless')
        v = subprocess.run(vcmd, cwd=os.getcwd(), capture_output=True, text=True)
        with open(run_log, 'a', encoding='utf-8') as fh:
            fh.write('\n' + v.stdout + v.stderr)
        row['returncode'] = v.returncode
        row['expect_frames'] = expect
        row['status'] = 'PASS' if v.returncode == 0 else 'FAIL'
        row['reason'] = '' if v.returncode == 0 else '结构校验未通过'
        rows.append(row)
        log(f"  {'PASS' if v.returncode == 0 else 'FAIL'}  副本={row.get('copy')}  期望帧={expect}")
        if v.returncode == 0:
            marker.touch()

summary = {
    'selection': sel_p, 'models': [m['tag'] for m in models],
    'source': 'rosbag', 'rosbag_native_hz': HZ, 'cycle_s': CYCLE,
    'gt': 'test_548 无 GT, 跳过评估',
    'dst': str(dst_root),
    'passed': sum(1 for r in rows if r['status'] == 'PASS'),
    'failed': sum(1 for r in rows if r['status'] != 'PASS'),
    'total': len(rows), 'rows': rows,
}
out = Path(logdir_p) / 'summary.json'
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
log(f"汇总: {summary['passed']}/{summary['total']} 通过, 失败 {summary['failed']} -> {out}")
sys.exit(0 if summary['failed'] == 0 else 1)
PY
