#include <stdarg.h>
#include <string.h>

#include "nnc_net_test.h"

// 资源审计: sizeof(Nnc_Ctx_t) 与各区占比、最坏情况下的工作区需求、张量/参数容量上限

/*____________________ function _____________________*/
static void audit_row(Nnc_NetSum_t* sum, const char* name, size_t bytes, size_t total)
{
    fprintf(sum->rep, "audit %-30s %10lu B  %10.1f KiB  %5.1f%%\n", name,
            (unsigned long)bytes, (double)bytes / 1024.0, (total > 0u) ? (100.0 * (double)bytes / (double)total) : 0.0);
    printf("audit %-30s %10lu B  %10.1f KiB  %5.1f%%\n", name,
           (unsigned long)bytes, (double)bytes / 1024.0, (total > 0u) ? (100.0 * (double)bytes / (double)total) : 0.0);
}

static void audit_check(Nnc_NetSum_t* sum, const char* name, int ok, const char* fmt, ...)
{
    va_list ap;
    char msg[256];

    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    net_line(sum, "audit", name, ok, "%s", msg);
}

/*____________________ interface ______________________*/
u32_t net_test_audit(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum)
{
    size_t total = sizeof(Nnc_Ctx_t);
    Nnc_Ctx_t probe;

    (void)ctx;
    fprintf(sum->rep, "# 资源审计: sizeof(Nnc_Ctx_t) = %lu B (%.2f MiB), 64 B 对齐=%lu\n",
            (unsigned long)total, (double)total / 1048576.0, (unsigned long)(((size_t)&probe) & 63u));
    printf("audit sizeof(Nnc_Ctx_t) = %lu B (%.2f MiB)\n", (unsigned long)total,
           (double)total / 1048576.0);
    audit_row(sum, "ops[]", sizeof(probe.ops), total);
    audit_row(sum, "param (conv+vfe+attn+dec+ell+sparse)", sizeof(probe.param), total);
    audit_row(sum, "buf[16]", sizeof(probe.buf), total);
    audit_row(sum, "pillar[3096]", sizeof(probe.pillar), total);
    audit_row(sum, "det+cand", sizeof(probe.det) + sizeof(probe.cand), total);
    audit_row(sum, "cellToPillar", sizeof(probe.cellToPillar), total);
    // 阶段 scratch 不再内嵌: 共享 attention 一份, 每核 stage union + 量化 tile
    memset(&probe, 0, sizeof(probe));
    probe.ws.capacity = 11264u;   // standalone 标准 tile 计划 (64/8/64)
    probe.ws.positions = 64u;
    probe.ws.channels = 8u;
    probe.ws.reduction = 64u;
    audit_row(sum, "工作区-共享(attention)", nnc_workspace_shared_bytes(&probe), total);
    audit_row(sum, "工作区-每核(stage union+tile)", nnc_workspace_core_bytes(&probe), total);
    audit_row(sum, "sparseMapIn/Out", sizeof(probe.sparseMapIn) + sizeof(probe.sparseMapOut), total);
    audit_row(sum, "sparse 坐标双缓冲", sizeof(probe.sparseCoordBuf), total);
    audit_row(sum, "sparse 规则表 (pair+off+npl)", sizeof(probe.sparsePair) + sizeof(probe.sparsePairOff) +
                                                    sizeof(probe.sparseNumPerLoc), total);
    audit_row(sum, "suppressed", sizeof(probe.suppressed), total);

    // ---- 最坏情况工作区够不够 (编译期常量关系)
    audit_check(sum, "attn_max_m_note", 1,
                "NNC_ATTN_MAX_M=%u vs NNC_MAX_PILLARS=%u: 柱数超过 %u 时 attention 拒绝 (已知限制)",
                (u32_t)NNC_ATTN_MAX_M, (u32_t)NNC_MAX_PILLARS, (u32_t)NNC_ATTN_MAX_M);
    audit_check(sum, "im2col_fits_largest_conv",
                ((192u * 9u) <= (NNC_IM2COL_CIN_MAX * NNC_IM2COL_K_MAX * NNC_IM2COL_K_MAX)) ? 1 : 0,
                "最大层 cin*k*k=1728 <= im2col 行容量 %u",
                (u32_t)(NNC_IM2COL_CIN_MAX * NNC_IM2COL_K_MAX * NNC_IM2COL_K_MAX));
    audit_check(sum, "sparse_rows_ge_pillars", (NNC_SPARSE_ROWS_MAX >= NNC_MAX_PILLARS) ? 1 : 0,
                "NNC_SPARSE_ROWS_MAX=%u >= NNC_MAX_PILLARS=%u", (u32_t)NNC_SPARSE_ROWS_MAX,
                (u32_t)NNC_MAX_PILLARS);
    audit_check(sum, "sparse_pair_cap",
                (NNC_SPARSE_PAIR_MAX == (9u * NNC_SPARSE_ROWS_MAX)) ? 1 : 0,
                "规则表 pair 容量 = 9*%u = %u", (u32_t)NNC_SPARSE_ROWS_MAX, (u32_t)NNC_SPARSE_PAIR_MAX);
    audit_check(sum, "sparse_cell_cap",
                (NNC_SPARSE_CELL_MAX == (NNC_GRID_Y * NNC_GRID_X)) ? 1 : 0,
                "格映射 %u 格 = 80x200", (u32_t)NNC_SPARSE_CELL_MAX);
    audit_check(sum, "net_ops_fit", (NET_N_OPS <= NNC_MAX_OPS) ? 1 : 0,
                "整网 %u 个 op <= NNC_MAX_OPS=%u", (u32_t)NET_N_OPS, (u32_t)NNC_MAX_OPS);
    audit_check(sum, "net_conv_params_fit", (24u <= NNC_MAX_CONV_PARAM) ? 1 : 0,
                "整网 24 个 conv 类参数 <= NNC_MAX_CONV_PARAM=%u", (u32_t)NNC_MAX_CONV_PARAM);
    audit_check(sum, "net_bufs_fit", (NET_BUF_HSH < NNC_NUM_BUF) ? 1 : 0,
                "整网用到 buf 0..%u < NNC_NUM_BUF=%u", (u32_t)NET_BUF_HSH, (u32_t)NNC_NUM_BUF);

    // ---- 整网 buf 外部内存需求 (最坏: 3096 柱)
    {
        size_t need = (size_t)(NET_CAP_FEAT + NET_CAP_SCATTER + 3u * NET_CAP_B0 + 2u * NET_CAP_B1 +
                                2u * NET_CAP_B2 + NET_CAP_DB0 + NET_CAP_DB1 + NET_CAP_DB2 +
                                NET_CAP_CAT + NET_CAP_LOGITS + NET_CAP_HSH) * 4u;

        audit_row(sum, "整网 buf 外部内存(最坏)", need, total);
        audit_check(sum, "net_buf_mem", need > 0u ? 1 : 0, "整网 16 个 buf 共需 %.1f KiB (f32)",
                    (double)need / 1024.0);
        // 权重包大小
        audit_check(sum, "weights_bytes", 1, "整网权重包 = conv/vfe/attn 折叠后 f32, 见 golden/net/weights.bin");
    }
    return 0u;
}
