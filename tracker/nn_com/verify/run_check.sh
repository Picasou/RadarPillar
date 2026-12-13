#!/bin/bash
###################################################################################
# nn_com 一条命令全量验证 (make check)
#   双架构净构建(零警告) → 301 对拍 → NEON vs ref → 指令扫描 → 无动态内存 → 整网对拍
# 任一步失败立即非零退出. aarch64 经 qemu -cpu cortex-a53, 整网只跑前 NET_FRAMES_ARM 帧.
# golden 的 *.bin 不入库: 新工作树未重导/硬链接时 nnc_test 全 SKIP、nnc_net_test 记 SKIP 并非零退出, 均判失败.
###################################################################################
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2

NET_FRAMES_ARM="${NET_FRAMES_ARM:-3}"
XILINX_BIN=/home/admin/sdk_axu4ev/sysroots/x86_64-petalinux-linux/usr/bin/aarch64-xilinx-linux
PASS=0
FAIL=0

step() {   # step <名称>
    echo
    echo "==== [check] $1"
}

ok() { echo "[check] PASS  $1"; PASS=$((PASS + 1)); }
bad() { echo "[check] FAIL  $1"; FAIL=$((FAIL + 1)); }

# 净构建并统计告警: build <arch>
build() {
    local arch="$1" out warns
    make clean "ARCH=$arch" > /dev/null 2>&1
    if ! out="$(make "ARCH=$arch" 2>&1)"; then
        printf '%s\n' "$out"
        bad "构建 $arch (退出码非零)"
        return 1
    fi
    if echo "$out" | grep -q -E '\berror\b'; then
        echo "$out" | grep -E -B2 -A6 '\berror\b' | head -40
        bad "构建 $arch (编译错误)"
        return 1
    fi
    warns="$(echo "$out" | grep -c -i 'warning')"
    if [ "$warns" != "0" ]; then
        echo "$out" | grep -i -A4 'warning' | head -40
        bad "构建 $arch ($warns 条告警)"
        return 1
    fi
    ok "构建 $arch 零告警"
    return 0
}

# 跑 301 用例并核对汇总行: golden <arch> <期望汇总正则> <期望NEON行或空>
golden() {
    local arch="$1" re="$2" neon="$3" log
    if ! log="$(make "ARCH=$arch" run 2>&1)"; then
        printf '%s\n' "$log"
        bad "301 对拍 $arch (退出码非零)"
        return 1
    fi
    if ! echo "$log" | grep -q -E "$re"; then
        echo "$log" | tail -8
        bad "301 对拍 $arch"
        return 1
    fi
    if [ -n "$neon" ] && ! echo "$log" | grep -q -E "$neon"; then
        echo "$log" | tail -8
        bad "NEON vs ref $arch"
        return 1
    fi
    echo "$log" | grep -E '汇总|neon vs ref'
    ok "301 对拍 $arch"
    return 0
}

###################################################################################
step "构建 x86_64 / aarch64 (净构建, 零告警)"
build x86_64 || exit 1
build aarch64 || exit 1

###################################################################################
step "x86_64: 301 用例对拍"
golden x86_64 'PASS 301, FAIL 0, SKIP 0' '' || exit 1

###################################################################################
# 整网汇总行形如 "# 汇总: 用例 N, PASS N, FAIL 0, SKIP 0"; 同时要求 FAIL 0 与 SKIP 0 并锚定行尾:
# SKIP = golden 文件缺失, 不得当作通过 (宽松匹配 'FAIL 0' 会放过 "FAIL 0, SKIP 22")
step "x86_64: 整网对拍 (全部帧)"
if make ARCH=x86_64 runnet NET_FRAMES=0 2>&1 | tee /tmp/nnc_check_net_x86.log | grep -E 'FAIL 0, SKIP 0$' >/dev/null; then
    grep '汇总' /tmp/nnc_check_net_x86.log
    ok "整网对拍 x86_64"
else
    grep -E 'FAIL|SKIP' /tmp/nnc_check_net_x86.log | head -20
    bad "整网对拍 x86_64"
    exit 1
fi

###################################################################################
step "aarch64: 301 用例对拍 + NEON vs ref (qemu -cpu cortex-a53)"
golden aarch64 'PASS 301, FAIL 0, SKIP 0' 'PASS 164, FAIL 0' || exit 1

###################################################################################
step "aarch64: 禁用指令扫描"
if make ARCH=aarch64 scan 2>&1 | tee /tmp/nnc_check_scan.log | grep '扫描零命中' >/dev/null; then
    ok "指令扫描零命中"
else
    cat /tmp/nnc_check_scan.log | head -20
    bad "指令扫描"
    exit 1
fi

###################################################################################
step "库内无动态内存分配 (malloc/free/calloc/realloc)"
if make ARCH=x86_64 noalloc 2>&1 | grep '无动态内存分配' >/dev/null && \
   make ARCH=aarch64 noalloc 2>&1 | grep '无动态内存分配' >/dev/null; then
    ok "libnnc.a 无动态内存分配 (x86_64 + aarch64)"
else
    bad "库内出现动态内存分配"
    exit 1
fi

###################################################################################
step "aarch64: 整网对拍 (qemu, 前 ${NET_FRAMES_ARM} 帧; 其余各节全跑)"
if make ARCH=aarch64 runnet "NET_FRAMES=${NET_FRAMES_ARM}" 2>&1 | tee /tmp/nnc_check_net_arm.log | grep -E 'FAIL 0, SKIP 0$' >/dev/null; then
    grep '汇总' /tmp/nnc_check_net_arm.log
    ok "整网对拍 aarch64"
else
    grep -E 'FAIL|SKIP' /tmp/nnc_check_net_arm.log | head -20
    bad "整网对拍 aarch64"
    exit 1
fi

###################################################################################
echo
echo "==== [check] 全部通过: $PASS 步, 失败 $FAIL 步"
echo "报告: verify/report_x86_64.txt  verify/report_aarch64.txt  verify/report_net_x86_64.txt  verify/report_net_aarch64.txt"
exit "$FAIL"
