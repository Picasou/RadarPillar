###################################################################################
# tracker C: 单核端到端跟踪 (回放 → 特征 → nn_com 推理 → 跟踪 → 0200/0201)
#   ARCH=x86_64   gcc 11, 主机构建 + 回放
#   ARCH=aarch64  Xilinx GCC 12.2 交叉构建 (依赖 ../nn_com/build/$(ARCH)/libnnc.a)
# 产物: build/$(ARCH)/{libtrk.a, trk_replay, trk_contract_test, trk_api_test}
###################################################################################
.PHONY: all clean run contract apitest test help

ARCH ?= x86_64
export ARCH

# 默认部署512; 1024仅host兼容性验证, 使用独立对象/库/runner避免上下文布局混链
ATTN_MAX_M ?= 512
export ATTN_MAX_M
ifneq ($(filter $(ATTN_MAX_M),512 1024),$(ATTN_MAX_M))
$(error ATTN_MAX_M只接受512或1024)
endif
PROFILE_SUFFIX = $(if $(filter 512,$(ATTN_MAX_M)),,_m$(ATTN_MAX_M))

XILINX_BIN = /home/admin/sdk_axu4ev/sysroots/x86_64-petalinux-linux/usr/bin/aarch64-xilinx-linux
SYSROOT    = /home/admin/sdk_axu4ev/sysroots/cortexa72-cortexa53-xilinx-linux

ifeq ($(ARCH),x86_64)
CC           = gcc
AR           = ar
ARCH_CFLAGS  = -O2
ARCH_LDFLAGS =
else ifeq ($(ARCH),aarch64)
CC           = $(XILINX_BIN)/aarch64-xilinx-linux-gcc
AR           = $(XILINX_BIN)/aarch64-xilinx-linux-ar
# 与 nn_com.mak 同款工具链适配 (GCC 12 拼写; 关 pac/bti)
ARCH_CFLAGS  = -O2 -march=armv8-a -mcpu=cortex-a53 -mstrict-align -mno-outline-atomics -mbranch-protection=none -fcf-protection=none --sysroot=$(SYSROOT)
ARCH_LDFLAGS = --sysroot=$(SYSROOT)
else
$(error 不支持的 ARCH=$(ARCH), 只接受 x86_64 或 aarch64)
endif

WARN        = -Wall -Wextra -Werror=sign-compare -Werror=old-style-declaration
BASE_CFLAGS = -std=c99 -D_POSIX_C_SOURCE=200809L -pthread $(WARN) $(ARCH_CFLAGS) -DNNC_ATTN_MAX_M=$(ATTN_MAX_M) -I./inc -I../nn_com/include

###################################################################################
# 产物与依赖
###################################################################################
BUILD_DIR  = ./build/$(ARCH)$(PROFILE_SUFFIX)
OBJ_DIR    = $(BUILD_DIR)/obj
TRK_LIB    = $(BUILD_DIR)/libtrk.a
TRK_MAIN   = $(BUILD_DIR)/trk_replay
TRK_TEST   = $(BUILD_DIR)/trk_contract_test
TRK_APITST = $(BUILD_DIR)/trk_api_test
NNC_LIB    = ../nn_com/build/$(ARCH)$(PROFILE_SUFFIX)/libnnc.a
MODEL_DIR ?= ./model/gt548_normal

###################################################################################
# 源文件 (库: 不含 main; 应用: 回放驱动)
###################################################################################
TRK_SOURCES = \
    src/trk_util.c \
    src/trk_cfg.c \
    src/trk_model_pack.c \
    src/trk_postprocess.c \
    src/trk_platform.c \
    src/trk_sched.c \
    src/trk_replay.c \
    src/trk_feature.c \
    src/trk_model.c \
    src/trk_hist.c \
    src/trk_filter.c \
    src/trk_match.c \
    src/trk_update.c \
    src/trk_manage.c \
    src/trk_output.c \
    src/trk_api.c

TRK_OBJECTS = $(addprefix $(OBJ_DIR)/, $(TRK_SOURCES:.c=.o))

###################################################################################
# 构建
###################################################################################
all: $(TRK_LIB) $(TRK_MAIN) $(TRK_TEST) $(TRK_APITST) $(BUILD_DIR)/trk_model_pack_test $(BUILD_DIR)/trk_model_parity_test $(BUILD_DIR)/trk_postprocess_test $(BUILD_DIR)/trk_model_runtime_test $(BUILD_DIR)/trk_sparse_runtime_test $(BUILD_DIR)/trk_replay_pillars $(BUILD_DIR)/trk_model_quant_test $(BUILD_DIR)/trk_int_sparse_test $(BUILD_DIR)/trk_three_branch_run $(BUILD_DIR)/trk_three_branch_bench

$(BUILD_DIR)/trk_three_branch_run: $(OBJ_DIR)/test/trk_three_branch_run.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(BUILD_DIR)/trk_three_branch_bench: $(OBJ_DIR)/test/trk_three_branch_bench.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(BUILD_DIR)/trk_model_quant_test: $(OBJ_DIR)/test/trk_model_quant_test.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(BUILD_DIR)/trk_int_sparse_test: $(OBJ_DIR)/test/trk_int_sparse_test.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(BUILD_DIR)/trk_replay_pillars: $(OBJ_DIR)/test/trk_replay_pillars.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(BUILD_DIR)/trk_sparse_runtime_test: $(OBJ_DIR)/test/trk_sparse_runtime_test.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(BUILD_DIR)/trk_postprocess_test: $(OBJ_DIR)/test/trk_postprocess_test.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(BUILD_DIR)/trk_model_runtime_test: $(OBJ_DIR)/test/trk_model_runtime_test.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(TRK_OBJECTS) $(OBJ_DIR)/src/trk_main.o $(OBJ_DIR)/test/trk_api_test.o $(OBJ_DIR)/test/trk_model_parity_test.o $(OBJ_DIR)/test/trk_model_pack_test.o $(OBJ_DIR)/test/trk_postprocess_test.o $(OBJ_DIR)/test/trk_model_runtime_test.o $(OBJ_DIR)/test/trk_sparse_runtime_test.o $(OBJ_DIR)/test/trk_replay_pillars.o $(OBJ_DIR)/test/trk_model_quant_test.o $(OBJ_DIR)/test/trk_int_sparse_test.o $(OBJ_DIR)/test/trk_three_branch_run.o $(OBJ_DIR)/test/trk_three_branch_bench.o: $(wildcard inc/*.h) $(wildcard ../nn_com/include/*.h)

$(BUILD_DIR)/trk_model_pack_test: $(OBJ_DIR)/test/trk_model_pack_test.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(BUILD_DIR)/trk_model_parity_test: $(OBJ_DIR)/test/trk_model_parity_test.o $(TRK_LIB) $(NNC_LIB)
	@$(CC) $(ARCH_LDFLAGS) $^ -o $@ -lm -pthread

$(OBJ_DIR)/src/%.o: src/%.c
	@mkdir -p $(dir $@)
	@echo '[trk $(ARCH)] $(notdir $<)'
	@$(CC) -c $(BASE_CFLAGS) "$<" -o $@

$(OBJ_DIR)/test/%.o: test/%.c
	@mkdir -p $(dir $@)
	@echo '[trk $(ARCH)] $(notdir $<)'
	@$(CC) -c $(BASE_CFLAGS) "$<" -o $@

$(TRK_LIB): $(TRK_OBJECTS)
	@mkdir -p $(dir $@)
	@echo '[trk $(ARCH)] ar $(notdir $@)'
	@$(AR) -cr $@ $(TRK_OBJECTS)

# nn_com 库须先于本库构建: cd ../nn_com && make ARCH=$(ARCH)
$(TRK_MAIN): $(OBJ_DIR)/src/trk_main.o $(TRK_LIB) $(NNC_LIB)
	@mkdir -p $(dir $@)
	@echo '[trk $(ARCH)] link $(notdir $@)'
	@$(CC) $(ARCH_LDFLAGS) $(OBJ_DIR)/src/trk_main.o $(TRK_LIB) $(NNC_LIB) -o $@ -lm -pthread

$(TRK_TEST): $(OBJ_DIR)/test/trk_contract_test.o $(TRK_LIB)
	@mkdir -p $(dir $@)
	@echo '[trk $(ARCH)] link $(notdir $@)'
	@$(CC) $(ARCH_LDFLAGS) $(OBJ_DIR)/test/trk_contract_test.o $(TRK_LIB) -o $@ -lm -pthread

# API 边界测试: 单核约束 / 后端白名单 / 空指针 (需真实模型包)
$(TRK_APITST): $(OBJ_DIR)/test/trk_api_test.o $(TRK_LIB) $(NNC_LIB)
	@mkdir -p $(dir $@)
	@echo '[trk $(ARCH)] link $(notdir $@)'
	@$(CC) $(ARCH_LDFLAGS) $(OBJ_DIR)/test/trk_api_test.o $(TRK_LIB) $(NNC_LIB) -o $@ -lm -pthread

###################################################################################
# 运行
###################################################################################
# 回放 (CFG / SEQ 可覆盖; 缺省读 trk.cfg). 回放只在 x86_64 或板端执行
CFG ?= ./trk.cfg
SEQ ?=
run: $(TRK_MAIN)
ifeq ($(ARCH),aarch64)
	@echo '[trk] 回放请在 x86_64 或板端执行 (aarch64 产物仅做交叉构建验证)'
else
	$(TRK_MAIN) $(CFG) $(if $(SEQ),--seq $(SEQ),)
endif

# ABI 契约测试: 24B/64B + 全部字段偏移
contract: $(TRK_TEST)
ifeq ($(ARCH),aarch64)
	qemu-aarch64-static -cpu cortex-a53 -L $(SYSROOT) $(TRK_TEST)
else
	$(TRK_TEST)
endif

apitest: $(TRK_APITST)
ifeq ($(ARCH),aarch64)
	qemu-aarch64-static -cpu cortex-a53 -L $(SYSROOT) $(TRK_APITST) $(MODEL_DIR)
else
	$(TRK_APITST) $(MODEL_DIR)
endif

test: contract apitest

###################################################################################
# 清理
###################################################################################
clean:
	@echo '[trk] 清理 build/$(ARCH)'
	@rm -rf $(BUILD_DIR)

help:
	@echo '********************************************************************************'
	@echo '* tracker C Makefile'
	@echo '* all                    -> libtrk.a + trk_replay + trk_contract_test + trk_api_test'
	@echo '* ARCH=x86_64 (默认)     -> 主机构建;  ARCH=aarch64 -> Xilinx 交叉构建'
	@echo '* run CFG=<cfg> SEQ=<dir> -> 回放落盘 0200/0201'
	@echo '* contract               -> ABI 契约测试 (24B/64B + 偏移)'
	@echo '* apitest / test         -> API 边界测试 (单核约束/后端白名单/空指针) / 全部测试'
	@echo '* clean                  -> 清理 build/$(ARCH)'
	@echo '********************************************************************************'
