###################################################################################
# nn_com 构建规则: 顶层 makefile include 本文件
#   ARCH=x86_64  gcc 11, 对拍 + 基准
#   ARCH=aarch64 Xilinx GCC 12.2, 交叉编译 + qemu 运行 + 指令扫描
###################################################################################
.PHONY: nncom nncomClean run runnet scan check

###################################################################################
# 工具链
###################################################################################
XILINX_BIN = /home/admin/sdk_axu4ev/sysroots/x86_64-petalinux-linux/usr/bin/aarch64-xilinx-linux
SYSROOT    = /home/admin/sdk_axu4ev/sysroots/cortexa72-cortexa53-xilinx-linux

ifeq ($(ARCH),x86_64)
CC           = gcc
AR           = ar
CROSS        =
ARCH_CFLAGS  = -O2
ARCH_LDFLAGS =
QEMU         =
else ifeq ($(ARCH),aarch64)
CC           = $(XILINX_BIN)/aarch64-xilinx-linux-gcc
AR           = $(XILINX_BIN)/aarch64-xilinx-linux-ar
CROSS        = $(XILINX_BIN)/aarch64-xilinx-linux-
# 两处工具链适配:
#   - 关 outline atomics 的 GCC 12 拼写是 -mno-outline-atomics (-moutline-atomics=none 只在更新的 GCC 上接受)
#   - -fcf-protection 只关 x86 CET; aarch64 的 paciasp/bti 由 -mbranch-protection 控制, Xilinx GCC 默认开
ARCH_CFLAGS  = -O2 -march=armv8-a -mcpu=cortex-a53 -mstrict-align -mno-outline-atomics -mbranch-protection=none -fcf-protection=none --sysroot=$(SYSROOT)
ARCH_LDFLAGS = --sysroot=$(SYSROOT)
QEMU         = qemu-aarch64-static -cpu cortex-a53 -L $(SYSROOT)
else
$(error 不支持的 ARCH=$(ARCH), 只接受 x86_64 或 aarch64)
endif

WARN        = -Wall -Wextra -Werror=sign-compare -Werror=old-style-declaration
BASE_CFLAGS = -std=c99 -D_POSIX_C_SOURCE=200809L $(WARN) $(ARCH_CFLAGS) -I./include
REF_CFLAGS  = -ffp-contract=off

###################################################################################
# 产物目录
###################################################################################
BUILD_DIR     = ./build/$(ARCH)
OBJ_DIR       = $(BUILD_DIR)/obj
NNC_LIB       = $(BUILD_DIR)/libnnc.a
NNC_TEST      = $(BUILD_DIR)/nnc_test
NNC_BENCH     = $(BUILD_DIR)/nnc_bench
# 整网对拍程序: 必须在 nncom 的先决条件之前定义 (先决条件在读取该行时立即展开, 之后才定义则为空串)
NNC_NET_TEST  = $(BUILD_DIR)/nnc_net_test
NNC_NET_SRCS  = $(wildcard verify/nnc_net_*.c)
NNC_NET_OBJS  = $(addprefix $(OBJ_DIR)/, $(NNC_NET_SRCS:.c=.o))

###################################################################################
# 源文件
###################################################################################
NNC_SOURCES = \
    src/ref/nnc_gemm.c \
    src/ref/nnc_gemm_ref.c \
    src/ref/nnc_pillarize.c \
    src/ref/nnc_vfe.c \
    src/ref/nnc_attention.c \
    src/ref/nnc_scatter.c \
    src/ref/nnc_conv2d.c \
    src/ref/nnc_convtranspose2d.c \
    src/ref/nnc_concat.c \
    src/ref/nnc_add.c \
    src/ref/nnc_decode_nms.c \
    src/ref/nnc_decode_nms_ellipse.c \
    src/ref/nnc_sparse_build.c \
    src/ref/nnc_sparse_subm.c \
    src/ref/nnc_sparse_strided.c \
    src/ref/nnc_sparse_to_dense.c \
    src/ref/nnc_sparse_from_dense.c \
    src/ref/nnc_net_run.c \
    src/neon/nnc_gemm_neon.c \
    src/neon/nnc_conv2d_neon.c \
    src/neon/nnc_convtranspose2d_neon.c \
    src/neon/nnc_vfe_neon.c \
    src/neon/nnc_attention_neon.c \
    src/port/nnc_time.c

NNC_OBJECTS = $(addprefix $(OBJ_DIR)/, $(NNC_SOURCES:.c=.o))

###################################################################################
# 构建
###################################################################################
nncom: $(NNC_LIB) $(NNC_TEST) $(NNC_BENCH) $(NNC_NET_TEST)

$(OBJ_DIR)/src/ref/%.o: src/ref/%.c
	@mkdir -p $(dir $@)
	@echo '[nnc $(ARCH)] ref $(notdir $<)'
	@$(CC) -c $(BASE_CFLAGS) $(REF_CFLAGS) "$<" -o $@

$(OBJ_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	@echo '[nnc $(ARCH)] $(notdir $<)'
	@$(CC) -c $(BASE_CFLAGS) "$<" -o $@

$(NNC_LIB): $(NNC_OBJECTS)
	@mkdir -p $(dir $@)
	@echo '[nnc $(ARCH)] ar $(notdir $@)'
	@$(AR) -cr $@ $(NNC_OBJECTS)

$(NNC_TEST): $(OBJ_DIR)/verify/nnc_test.o $(NNC_LIB)
	@mkdir -p $(dir $@)
	@echo '[nnc $(ARCH)] link $(notdir $@)'
	@$(CC) $(ARCH_LDFLAGS) $(OBJ_DIR)/verify/nnc_test.o $(NNC_LIB) -o $@ -lm

$(NNC_BENCH): $(OBJ_DIR)/verify/nnc_bench.o $(NNC_LIB)
	@mkdir -p $(dir $@)
	@echo '[nnc $(ARCH)] link $(notdir $@)'
	@$(CC) $(ARCH_LDFLAGS) $(OBJ_DIR)/verify/nnc_bench.o $(NNC_LIB) -o $@ -lm

# 第 4 步: ellipse 解码 + 稠密整网 + 稀疏链走表 + 调度/健壮性 + 资源审计
$(NNC_NET_TEST): $(NNC_NET_OBJS) $(NNC_LIB)
	@mkdir -p $(dir $@)
	@echo '[nnc $(ARCH)] link $(notdir $@)'
	@$(CC) $(ARCH_LDFLAGS) -I./include -I./verify $(NNC_NET_OBJS) $(NNC_LIB) -o $@ -lm

$(OBJ_DIR)/verify/nnc_net_%.o: verify/nnc_net_%.c verify/nnc_net_common.h verify/nnc_net_plan.h
	@mkdir -p $(dir $@)
	@echo '[nnc $(ARCH)] net $(notdir $<)'
	@$(CC) -c $(BASE_CFLAGS) -I./verify "$<" -o $@

###################################################################################
# 运行与扫描
###################################################################################
run: $(NNC_TEST)
ifeq ($(ARCH),aarch64)
	$(QEMU) $(NNC_TEST) verify/report_aarch64.txt
else
	$(NNC_TEST) verify/report_x86_64.txt
endif

# 整网对拍: 跑 nnc_net_test, 输出 verify/report_net_<arch>.txt; 任一用例失败非零退出
# NET_FRAMES: 整网对拍的帧数上限, 0=全部; qemu 上整网很慢, aarch64 默认只跑 3 帧
#            (ellipse/稀疏/调度/健壮性/审计各节与帧数无关, 两架构都全跑)
NET_FRAMES ?= $(if $(filter aarch64,$(ARCH)),3,0)
runnet: $(NNC_NET_TEST)
	@echo '[nnc $(ARCH)] nnc_net_test (整网帧数上限 $(NET_FRAMES)) ...'
ifeq ($(ARCH),aarch64)
	$(QEMU) $(NNC_NET_TEST) verify/report_net_aarch64.txt $(NET_FRAMES)
else
	$(NNC_NET_TEST) verify/report_net_x86_64.txt $(NET_FRAMES)
endif

# 库内不得出现动态内存分配 (无全局大数组, 工作区全在 Nnc_Ctx_t 内)
noalloc: $(NNC_LIB)
	@echo '[nnc $(ARCH)] 检查 libnnc.a 无 malloc/free/calloc/realloc ...'
	@if $(CROSS)nm -u $(NNC_LIB) 2>/dev/null | grep -E '\b(malloc|free|calloc|realloc|aligned_alloc|posix_memalign)\b'; then \
		echo '[nnc] 库内引用了动态内存分配, 失败'; \
		exit 1; \
	else \
		echo '[nnc] 库内无动态内存分配'; \
	fi

# 一条命令全量验证: 双架构净构建(零警告) + 301 对拍 + NEON 对拍 + 指令扫描 + 无动态内存 + 整网对拍
check:
	@bash verify/run_check.sh

# qemu 的 cortex-a53 模型不拦 FP16 与指针鉴权, 指令扫描兜底
# 只扫本库产物: sysroot 的 crt 启动代码(_init/_fini)自带 paciasp/bti, 不属于本库
scan: $(NNC_TEST)
ifeq ($(ARCH),aarch64)
	@echo '[nnc] 扫描 aarch64 禁用指令 ...'
	@if $(CROSS)objdump -d $(NNC_LIB) $(OBJ_DIR)/verify/nnc_test.o $(OBJ_DIR)/verify/nnc_bench.o $(NNC_NET_OBJS) | grep -E '\b(sdot|udot|fadd\.8h|fmul\.8h|fmla\.8h|fcmla|fjcvtz|paciasp|bti)\b'; then \
		echo '[nnc] 命中禁用指令, 失败'; \
		exit 1; \
	else \
		echo '[nnc] 扫描零命中'; \
	fi
else
	@echo '[nnc] scan 只对 ARCH=aarch64 生效'
endif

###################################################################################
# 清理
###################################################################################
nncomClean:
	@echo '[nnc] 清理 build/$(ARCH)'
	@rm -rf ./build/$(ARCH)
