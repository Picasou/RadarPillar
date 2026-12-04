#!/usr/bin/env bash
# ============================================================================
# frame_log 生命周期事件回归: manager 决策现场记录 → frame_logger 渲染一致性
# ----------------------------------------------------------------------------
# [1/2] pytest tracker/tests/test_manager_merge.py, 覆盖:
#   - 同帧 birth→merge: NEW+MERGE+DEAD merged 同现, 源观测不落 DROP; birth→出界删除
#   - 多新生轨迹 + 重复坐标观测 (近轨抑制, 源观测对应关系无矛盾)
#   - 出界优先于断粮 (决策时刻原因/位置/断粮数现场记录); 匹配轨作为 young 被合并; 多级 merge
#   - 近距/近轨/ID 池满三类 DROP; 近轨抑制依赖轨随后删除/合并, 原因仍正确
#   - 空帧 / 关闭 merge / 连续两帧事件清空 / 跨帧 ID 复用 / merge 恢复 COAST (帧末真实断粮)
#   - full/slim 逐帧计数同口径, post=pre+new-dead 守恒, 观测 matched/create/drop 完整互斥
#   - 无真实事件源 / 事件不守恒: 显式报错, 不静默回退推断
# [2/2] 串联模板格式验证 verify_frame_log_format.sh (模板逐行一致 + 语法编译)
# 用法: bash tools/scripts/test/verify_frame_log_events.sh
# ============================================================================
set -uo pipefail

# ---- 工程根: 按脚本路径定位 (不依赖调用方 cwd) ----
SD=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || exit 1
ROOT=$(cd "$SD/../../.." && pwd) || exit 1
cd "$ROOT" || exit 1

PY=/home/admin/anaconda3/bin/python
[ -x "$PY" ] || PY=$(command -v python3) || { echo "[FATAL] 无可用 python"; exit 1; }

echo "[1/2] pytest 生命周期事件回归: tracker/tests/test_manager_merge.py"
"$PY" -m pytest tracker/tests/test_manager_merge.py -q
if [ $? -ne 0 ]; then echo "[FATAL] 事件回归失败"; exit 1; fi

echo "[2/2] 串联模板格式验证: tools/scripts/test/verify_frame_log_format.sh"
bash "$SD/verify_frame_log_format.sh"
if [ $? -ne 0 ]; then echo "[FATAL] 模板格式验证失败"; exit 1; fi

echo "[done] frame_log 事件回归与格式验证全部通过"
