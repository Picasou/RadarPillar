###################################################################################
# nn_com: 纯 C 推理算子库 (x86_64 对拍 / aarch64 交叉构建)
###################################################################################
.PHONY: help clean all nncom

ARCH ?= x86_64
export ARCH

all: nncom

clean: nncomClean

help:
	@echo '****************************************************************************************'
	@echo '* nn_com Makefile'
	@echo '* all            -> 构建 libnnc.a + nnc_test + nnc_bench + nnc_net_test'
	@echo '* ARCH=x86_64    -> gcc 主机构建 (默认)'
	@echo '* ARCH=aarch64   -> Xilinx 交叉构建'
	@echo '* run            -> 跑 nnc_test, 输出 verify/report_$$ARCH.txt'
	@echo '* runnet         -> 跑 nnc_net_test (整网对拍), 输出 verify/report_net_$$ARCH.txt'
	@echo '* check          -> 一条命令全量验证 (双架构净构建 + 301 + NEON + scan + 整网)'
	@echo '* scan           -> aarch64 禁用指令扫描'
	@echo '* clean          -> 清理 build/<ARCH>'
	@echo '****************************************************************************************'

include ./nn_com.mak
