#!/usr/bin/env python3
"""
item 39 峰值内存分析: 权重静态 + 中间 buffer 生命周期复用
解析 trk_model.cfg / nnc_net_plan.h / nnc_cfg.h, 输出 buffer 容量核对、
31 op 的 live interval、三种峰值与空间分块估算。只读, 不修改任何生产代码。

用法: python3 tracker/c/tools/mem_analysis.py [--m 1024] [--k 1 2 4 8 100]
"""
import argparse
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CFG_PATH = ROOT / "tracker/c/model/gt548_normal/trk_model.cfg"
PLAN_PATH = ROOT / "tracker/nn_com/verify/nnc_net_plan.h"
CFG_H_PATH = ROOT / "tracker/nn_com/include/nnc_cfg.h"
WEIGHTS_PATH = ROOT / "tracker/c/model/gt548_normal/weights.bin"

EXPECTED_STATIC_BYTES = 13_404_288          # PERF.md 第 4 步: 16 buf 静态总和 (buf0 为外部点云, 实为 15 个)
CTX_BYTES = {1024: 1_786_048, 512: 1_456_320}   # .tmp/item39_ctx_probe.c 实测 sizeof(Nnc_Ctx_t)
F32 = 4
MIB = 1 << 20
NONE = 255

# plan.h 的 buf 宏名 → 容量宏名 (PTS 为外部点云, 不分配)
CAP_OF_BUF = {
    "PTS": None, "FEAT": "FEAT", "SCATTER": "SCATTER",
    "B0A": "B0", "B0B": "B0", "B0C": "B0",
    "B1A": "B1", "B1B": "B1", "B2A": "B2", "B2B": "B2",
    "DB0": "DB0", "DB1": "DB1", "DB2": "DB2",
    "CAT": "CAT", "LOGITS": "LOGITS", "HSH": "HSH",
}


def parse_int_defines(path):
    """解析 C 头文件的整数宏: #define NAME (123u)"""
    env = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"#define\s+(NNC_\w+)\s+\((\d+)u?\)", line.strip())
        if m:
            env[m.group(1)] = int(m.group(2))
    return env


def parse_plan(path):
    """解析 nnc_net_plan.h: NET_BUF_* 的 buf id 与 NET_CAP_* 的元素容量表达式"""
    text = path.read_text(encoding="utf-8", errors="replace")
    buf_id = {m.group(1): int(m.group(2))
              for m in re.finditer(r"#define\s+NET_BUF_(\w+)\s+\((\d+)u\)", text)}
    cap_expr = {m.group(1): m.group(2)
                for m in re.finditer(r"#define\s+NET_CAP_(\w+)\s+\(([^)\n]+)\)", text)}
    return buf_id, cap_expr


def eval_cap(expr, env):
    clean = re.sub(r"(\d+)[uU]", r"\1", expr)
    return int(eval(clean, {"__builtins__": {}}, env))


def parse_cfg(path):
    """解析 trk_model.cfg 的 op/layer/seg 行"""
    ops, layers, segs = [], [], []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        tok = raw.split()
        if not tok or tok[0].startswith("#"):
            continue
        if tok[0] == "op":
            idx, kind, i0, i1, i2, out, param = map(int, tok[1:8])
            ops.append({"i": idx, "kind": kind, "in": [i0, i1, i2], "out": out, "param": param})
        elif tok[0] == "layer":
            layers.append({"name": tok[1], "kind": int(tok[2]), "k": int(tok[3]), "s": int(tok[4]),
                           "prepad": int(tok[5]), "pad": int(tok[6]), "relu": int(tok[7]),
                           "cin": int(tok[8]), "cout": int(tok[9]), "buf_in": int(tok[10]),
                           "buf_out": int(tok[11]), "wseg": int(tok[12]), "bseg": int(tok[13])})
        elif tok[0] == "seg":
            segs.append((int(tok[1]), int(tok[2]), int(tok[3])))
    return ops, layers, segs


def conv_out_size(inp, k, s, pad_total):
    return (inp + 2 * pad_total - k) // s + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=1024,
                    help="VFE/attention 实际柱数 (默认 1024 = attention 硬上限)")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 4, 8, 100])
    args = ap.parse_args()

    env = parse_int_defines(CFG_H_PATH)
    buf_id, cap_expr = parse_plan(PLAN_PATH)
    ops, layers, segs = parse_cfg(CFG_PATH)

    assert len(ops) == 31, f"op 数 {len(ops)} != 31"
    assert len(layers) == 24, f"layer 行数 {len(layers)} != 24"
    assert env["NNC_NUM_BUF"] == 16

    # op 表与 layer 行交叉核对 (conv 类 op 的 in/out 必须与 layer 行一致)
    for op in ops:
        if op["kind"] in (4, 5):
            lay = layers[op["param"]]
            assert op["kind"] == lay["kind"], f"op{op['i']} kind 与 layer 不符"
            assert op["in"][0] == lay["buf_in"] and op["out"] == lay["buf_out"], \
                f"op{op['i']} in/out 与 layer {lay['name']} 不符"

    # ---------- buffer 容量核对 ----------
    caps = {}
    for suffix, bid in buf_id.items():
        cap_name = CAP_OF_BUF[suffix]
        caps[bid] = 0 if cap_name is None else eval_cap(cap_expr[cap_name], env)
    static_el = sum(caps.values())
    static_bytes = static_el * F32
    names = {v: k for k, v in buf_id.items()}

    print("=" * 100)
    print("0. 输入核对")
    print("=" * 100)
    print(f"cfg: ops={len(ops)} layers={len(layers)} segs={len(segs)}; plan 中 buf 数={len(buf_id)}; "
          f"NNC_MAX_PILLARS={env['NNC_MAX_PILLARS']}")
    print(f"静态容量合计: {static_el:,} f32 = {static_bytes:,} B = {static_bytes / MIB:.2f} MiB")
    print(f"期望 {EXPECTED_STATIC_BYTES:,} B -> "
          f"{'MATCH' if static_bytes == EXPECTED_STATIC_BYTES else 'MISMATCH'}")
    print("buf | 名称   | 容量(元素) | 字节")
    for bid in sorted(caps):
        if caps[bid] == 0:
            print(f"{bid:3d} | {names[bid]:6s} | 外部数据 (点云 N x 6) | -")
            continue
        print(f"{bid:3d} | {names[bid]:6s} | {caps[bid]:10,d} | {caps[bid] * F32:10,d}")

    wbytes = WEIGHTS_PATH.stat().st_size if WEIGHTS_PATH.exists() else 0
    wf32 = None
    meta_path = CFG_PATH.parent / "meta_flat.txt"
    if meta_path.exists():
        m = re.search(r"^weights_f32\s+(\d+)", meta_path.read_text(encoding="utf-8"), re.M)
        wf32 = int(m.group(1)) if m else None
    print(f"weights.bin = {wbytes:,} B; meta weights_f32 = {wf32:,}; "
          f"INT8 权重下限 = {wf32:,} B (+ 每通道 scale 约 5.4 KB)")

    # ---------- 前向: 逐 op 推导张量形状, 建 tensor 图 ----------
    M = args.m
    tensors = []       # {name, buf, gen, c, h, w, el, consumers, last}

    def new_tensor(name, buf, gen, c, h, w):
        tensors.append({"name": name, "buf": buf, "gen": gen, "c": c, "h": h, "w": w,
                        "el": c * h * w, "consumers": [], "last": gen})
        return len(tensors) - 1

    cur = {}           # buf -> 当前 tensor 下标
    op_out = {}        # op idx -> out tensor 下标 (无输出为 None)
    op_ins = {}        # op idx -> [in tensor 下标]

    # buf0 点云为外部数据 (N x 6, N 由帧决定), 计入 live 图但元素数记 0, 不计模型占用
    pts_ti = new_tensor("buf0_pts(external)", 0, -1, 1, 0, 6)
    cur[0] = pts_ti

    for op in ops:
        i, kind = op["i"], op["kind"]
        ins = []
        for b in op["in"]:
            if b == NONE:
                continue
            if b not in cur:
                raise SystemExit(f"op {i}: buf {b} 无生产者")
            ins.append(cur[b])
        op_ins[i] = ins
        for t in ins:
            tensors[t]["consumers"].append(i)

        out = op["out"]
        if out == NONE:
            op_out[i] = None
            continue
        if kind == 1:                                   # VFE: (32, M, 1)
            ti = new_tensor(f"op{i}_vfe", out, i, env["NNC_VFE_OUT"], M, 1)
        elif kind == 3:                                 # SCATTER: (32, 80, 200)
            ti = new_tensor(f"op{i}_scatter", out, i, env["NNC_SPATIAL_C"],
                            env["NNC_SPATIAL_H"], env["NNC_SPATIAL_W"])
        elif kind in (4, 5):                            # CONV / CONVT
            lay = layers[op["param"]]
            src = tensors[ins[0]]
            if kind == 4:
                oh = conv_out_size(src["h"], lay["k"], lay["s"], lay["prepad"] + lay["pad"])
                ow = conv_out_size(src["w"], lay["k"], lay["s"], lay["prepad"] + lay["pad"])
            else:
                oh, ow = src["h"] * lay["k"], src["w"] * lay["k"]
            ti = new_tensor(f"op{i}_{lay['name']}", out, i, lay["cout"], oh, ow)
        elif kind == 6:                                 # CONCAT
            c = sum(tensors[t]["c"] for t in ins)
            h, w = tensors[ins[0]]["h"], tensors[ins[0]]["w"]
            ti = new_tensor(f"op{i}_concat", out, i, c, h, w)
        else:
            raise SystemExit(f"op {i}: 未支持 kind {kind}")
        cur[out] = ti
        op_out[i] = ti
        if caps[out] and tensors[ti]["el"] > caps[out]:
            print(f"  !! op {i}: 输出 {tensors[ti]['el']:,} el > buf{out} 容量 {caps[out]:,}")

    for t in tensors:
        t["last"] = max(t["consumers"]) if t["consumers"] else t["gen"]
        assert t["last"] >= t["gen"]
    logits_t = op_ins[30][0]      # decode 的输入即 logits (op29 concat 产出)

    print()
    print("=" * 100)
    print(f"1. 张量 live interval (M = {M} 柱)")
    print("=" * 100)
    print("产出op | buf | 形状(c,h,w)      | 元素     | live [gen,last] | 名称")
    for t in tensors:
        print(f"{t['gen']:6d} | {t['buf']:3d} | {t['c']:4d},{t['h']:3d},{t['w']:4d} | "
              f"{t['el']:8,d} | [{t['gen']:2d}, {t['last']:2d}]     | {t['name']}")

    # ---------- 三种峰值 ----------
    def live_at(i, el, inplace_concat):
        spanning = sum(el[t] for t in range(len(tensors)) if tensors[t]["gen"] < i < tensors[t]["last"])
        dying = sum(el[t] for t in range(len(tensors)) if tensors[t]["last"] == i)
        newborn = sum(el[t] for t in range(len(tensors)) if tensors[t]["gen"] == i)
        if inplace_concat and ops[i]["kind"] == 6:
            return spanning + max(dying, newborn)
        return spanning + dying + newborn

    size_el = [t["el"] for t in tensors]
    rows = [(i, live_at(i, size_el, False), live_at(i, size_el, True)) for i in range(len(ops))]
    max_live = max(rows, key=lambda r: r[1])
    min_peak = max(rows, key=lambda r: r[2])

    print()
    print("=" * 100)
    print("2. 峰值")
    print("=" * 100)
    print(f"[静态] 15 个内部 buf 全分配              : {static_el:,} el = {static_bytes:,} B = "
          f"{static_bytes / MIB:.2f} MiB (buf0 点云外部, 不计)")
    print(f"[live] 最大同时活跃 (concat 不原地)     : op{max_live[0]} {max_live[1]:,} el = "
          f"{max_live[1] * F32:,} B = {max_live[1] * F32 / MIB:.2f} MiB")
    print(f"[复用] 最小峰值 (dead alias, concat 原地): op{min_peak[0]} {min_peak[2]:,} el = "
          f"{min_peak[2] * F32:,} B = {min_peak[2] * F32 / MIB:.2f} MiB")
    print()
    print("op | live(不原地)  | live(concat 原地) | 说明")
    for i, a, b in rows:
        what = ops[i]["kind"]
        note = {0: "pillarize", 1: "vfe", 2: "attention(原地)", 3: "scatter",
                4: "conv", 5: "deconv", 6: "concat", 14: "decode"}[what]
        mark = ""
        if i == max_live[0]:
            mark += " <-- max live"
        if i == min_peak[0]:
            mark += " <-- min peak"
        print(f"{i:2d} | {a:12,d} | {b:16,d} | {note}{mark}")

    # ---------- 组合: 权重 / ctx / 预算 ----------
    print()
    print("=" * 100)
    print("3. 总占用组合 vs 预算")
    print("=" * 100)
    budgets = {"模型预算 1.9 MiB": int(1.9 * MIB), "应用区 2452 KiB": 2452 * 1024,
               "10 MB SRAM": 10 * MIB}
    map_options = {"static 12.78MiB": static_bytes, "reuse min-peak": min_peak[2] * F32}
    w_options = {f"fp32 {wbytes / MIB:.2f}MiB": wbytes, "int8": wf32}
    c_options = {f"ctx{m} {b / MIB:.2f}MiB": b for m, b in sorted(CTX_BYTES.items())}
    print(f"{'maps':18s} | {'weights':14s} | {'ctx':20s} | {'total B':>12s} | {'MiB':>6s} | >1.9MiB")
    for mn, mb in map_options.items():
        for wn, wb in w_options.items():
            for cn, cb in c_options.items():
                tot = mb + wb + cb
                print(f"{mn:18s} | {wn:14s} | {cn:20s} | {tot:12,d} | {tot / MIB:6.2f} | "
                      f"{'YES' if tot > budgets['模型预算 1.9 MiB'] else 'no'}")
    print()
    print("预算参照: " + ", ".join(f"{k}={v:,}B ({v / MIB:.2f}MiB)" for k, v in budgets.items()))
    print(f"仅 INT8 权重 + ctx512 = {wf32 + CTX_BYTES[512]:,} B = "
          f"{(wf32 + CTX_BYTES[512]) / MIB:.2f} MiB (零 map 也不进 1.9 MiB)")

    # ---------- 空间分块 (沿 x/w 轴, 40x100 尺度) ----------
    def strip_req(W):
        """反向传播: 产出最终 W 列 logits 时每个张量至少需要的列数 (40x100 尺度)"""
        req = {ti: None for ti in range(len(tensors))}
        req[logits_t] = W
        for op in reversed(ops):
            i, kind = op["i"], op["kind"]
            ti = op_out.get(i)
            if ti is None:
                continue
            Wo = req[ti]
            if Wo is None:
                continue
            if kind in (1, 3):              # VFE/SCATTER 输入为 1D 特征, 无空间宽度
                continue
            srcs = op_ins.get(i, [])
            if kind == 6:                   # CONCAT: 同尺度直传
                for s in srcs:
                    req[s] = Wo if req[s] is None else max(req[s], Wo)
                continue
            lay = layers[op["param"]]
            k, s = lay["k"], lay["s"]
            if kind == 5:                   # convtranspose k==s 不重叠
                wi = math.ceil(Wo / k)
            elif k == 1:
                wi = Wo
            elif k == 3 and s == 2:
                wi = 2 * Wo + 1
            elif k == 3 and s == 1:
                wi = Wo + 2
            else:
                raise SystemExit(f"op {i}: 未支持几何 k={k} s={s}")
            wi = min(wi, tensors[srcs[0]]["w"])
            req[srcs[0]] = wi if req[srcs[0]] is None else max(req[srcs[0]], wi)
        return req

    def strip_sizes(req):
        return [t["c"] * t["h"] * (t["w"] if req[ti] is None else min(t["w"], req[ti]))
                for ti, t in enumerate(tensors)]

    def peak_chunked(el):
        best, at = 0, -1
        for i in range(len(ops)):
            v = live_at(i, el, True)
            if v > best:
                best, at = v, i
        return best, at

    def conv_macs(op, wout):
        lay = layers[op["param"]]
        t = tensors[op_out[op["i"]]]
        return lay["cout"] * lay["cin"] * lay["k"] * lay["k"] * t["h"] * wout

    full_macs = sum(conv_macs(op, tensors[op_out[op["i"]]]["w"])
                    for op in ops if op["kind"] in (4, 5))

    def conv_work(K):
        base, rem = 100 // K, 100 % K
        total = 0
        for s in range(K):
            w_here = base + 1 if s < rem else base
            r = strip_req(w_here)
            for op in ops:
                if op["kind"] in (4, 5):
                    t = tensors[op_out[op["i"]]]
                    wo = t["w"] if r[op_out[op["i"]]] is None else min(t["w"], r[op_out[op["i"]]])
                    total += conv_macs(op, wo)
        return total / full_macs

    key_tensors = ["op3_scatter", "op4_blk0_l0", "op7_blk0_l3", "op13_blk1_l5", "op19_blk2_l5",
                   "op22_deblock2", "op23_concat", "op25_head_trunk"]
    key_ti = {t["name"]: ti for ti, t in enumerate(tensors)}

    print()
    print("=" * 100)
    print("4. 空间分块估算 (沿 x/w 轴, 40x100 尺度切 K 条, 高度不切, 边界 halo 不裁剪=保守)")
    print("=" * 100)
    print(f"{'K':>3s} | {'条宽':>4s} | {'峰值 op':>7s} | {'峰值(元素)':>12s} | {'峰值(MiB)':>9s} | "
          f"{'重算倍率':>8s}")
    for K in sorted(set(args.k)):
        strip_w = math.ceil(100 / K)
        req = strip_req(strip_w)
        pk, at = peak_chunked(strip_sizes(req))
        print(f"{K:3d} | {strip_w:4d} | {at:7d} | {pk:12,d} | {pk * F32 / MIB:9.2f} | "
              f"{conv_work(K):7.2f}x")
    print(f"全图 conv MAC = {full_macs / 1e9:.2f} GMAC; 重算倍率 = 分块后全部 conv MAC / 全图 MAC")

    print()
    print("关键张量在每条 strip 里的宽度 (列数, 40x100 尺度; 括号内为全宽):")
    print("K  | " + " | ".join(f"{k.split('_', 1)[1]:>13s}" for k in key_tensors))
    for K in sorted(set(args.k)):
        strip_w = math.ceil(100 / K)
        req = strip_req(strip_w)
        cells = []
        for k in key_tensors:
            ti = key_ti[k]
            w = tensors[ti]["w"] if req[ti] is None else min(tensors[ti]["w"], req[ti])
            cells.append(f"{w:>4d} ({tensors[ti]['w']:>3d})")
        print(f"{K:>3d}| " + " | ".join(f"{c:>13s}" for c in cells))

    print()
    print("=" * 100)
    print("5. 分块峰值位置与主要 live 张量")
    print("=" * 100)
    for K in [2, 4, 8]:
        strip_w = math.ceil(100 / K)
        req = strip_req(strip_w)
        sizes = strip_sizes(req)
        pk, at = peak_chunked(sizes)
        live = [(ti, t) for ti, t in enumerate(tensors) if t["gen"] <= at <= t["last"]]
        print(f"K={K} (条宽 {strip_w}): 峰值 op{at} = {pk:,} el = {pk * F32:,} B = "
              f"{pk * F32 / MIB:.2f} MiB")
        for ti, t in sorted(live, key=lambda x: -sizes[x[0]]):
            if sizes[ti] > 20000:
                w = t["w"] if req[ti] is None else min(t["w"], req[ti])
                print(f"    {t['name']:16s} buf{t['buf']:2d} {t['c']:3d}x{t['h']:3d}x{w:4d} = "
                      f"{t['c'] * t['h'] * w:>8,d} el")


if __name__ == "__main__":
    main()
