#!/usr/bin/env bash
# 检测 ID 回归: 每帧重新编号, 0300/0301 与 log 一致; 无需模型或 GPU。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
PY=/home/admin/anaconda3/bin/python
[ -x "$PY" ] || PY=python3
"$PY" - <<'PYEOF'
import ast
import io
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tracker.checker_py.schemas import Obj, Trk
from tracker.checker_py.frame_logger import FrameLogger
from tracker.checker_py.utils.rw_struct import Raw_Trk, Raw_TrkHead, struct_write, struct_read

# 提取实际方法, 避免导入模型/CUDA 依赖。
from tracker.python.modules import manager
ns = dict(Obj=Obj, Trk=Trk, List=list, np=np, Path=Path, manager=manager,
          Raw_Trk=Raw_Trk, Raw_TrkHead=Raw_TrkHead,
          struct_write=struct_write, wrap180=lambda x: (x + 180) % 360 - 180)
for filename, classname, selected in [
    ('tracker/python/modules/detector.py', 'Detector', {'_to_objs'}),
    ('tracker/python/modules/output.py', 'Output', {'write_det', '_paths', '_dump_rows', '_obj_to_raw'}),
]:
    tree = ast.parse(Path(filename).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == classname)
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in selected:
            exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), ns)
head = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_trk_head')
exec(compile(ast.Module(body=[head], type_ignores=[]), filename, 'exec'), ns)

# numpy 包装模拟 tensor 的只读转换接口, 不新增测试函数。
class Tensor:
    detach = cpu = lambda self: self
    numpy = lambda self: self.value

with tempfile.TemporaryDirectory() as tmp:
    writer = SimpleNamespace(relpath='', label2src={})   # Output 接口: 直接读 relpath/overlap/mode
    for name in ('_dump_rows', '_obj_to_raw', 'write_det', '_paths'):   # Output.write_det 经 _paths 定位落盘文件
        setattr(writer, name, ns[name].__get__(writer))
    detector = SimpleNamespace(score_thresh=0.5)
    rows = []
    for frame, scores in enumerate(([0.9, 0.1, 0.8, 0.7], [], [0.8, 0.9])):
        pred = {}
        for key, value in [('pred_scores', np.array(scores)),
                           ('pred_xyvxvy', np.zeros((len(scores), 4)))]:
            tensor = Tensor()
            tensor.value = value
            pred[key] = tensor
        objs = ns['_to_objs'](detector, pred)
        assert [o.id for o in objs] == list(range(len(objs)))
        rows.append((frame, objs))
        logger = FrameLogger.__new__(FrameLogger)
        logger.enabled, logger.level, logger.dt = True, 'full', 0.1
        logger._fh = io.StringIO()
        logger._seq_frames = 0
        logger._cls = str
        logger.log_frame(frame, [], objs, [], [], [],
                         events=dict(births=[], drops=[], deletes=[], merges=[]))
        logged = [int(x) for x in re.findall(r'obj#\s*(\d+)', logger._fh.getvalue())]
        assert logged == [o.id for o in objs], logged
    for mode in (1, 2):
        for overlap in (0, 1):
            writer.mode = mode
            writer.overlap = overlap
            ns['write_det'](writer, tmp, rows)
            suffix = '00000' if overlap else '0000%d' % mode
            heads = struct_read(str(Path(tmp) / ('0300.%s.bin' % suffix)), Raw_TrkHead)
            records = struct_read(str(Path(tmp) / ('0301.%s.bin' % suffix)), Raw_Trk)
            assert [h.trk_num for h in heads] == [3, 0, 2]
            assert [h.frame_cnt for h in heads] == [0, 1, 2]
            assert [r.id for r in records] == [0, 1, 2, 0, 1]
print('PASS: 帧内连续 ID、空帧、逐帧重置、log 一致、mode/overlap 全组合')
PYEOF
