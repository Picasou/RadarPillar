#include <stdarg.h>

#include "nnc_net_test.h"

// nnc_net_test: 第 4 步整网对拍主程序
//   ellipse 解码用例 → 稠密整网多帧 (分段 + 整网一次跑完) → 稀疏链走表 → 调度/健壮性 → 资源审计
// 用法: nnc_net_test <report路径> [整网最多帧数, 0=全部]
// 任一用例 FAIL 或 SKIP (golden 文件缺失) 退出码非零; 文件缺失只 SKIP 不崩溃

static NNC_ALIGNED Nnc_Ctx_t gCtx;

/*____________________ interface ______________________*/
void net_line(Nnc_NetSum_t* sum, const char* sect, const char* name, int ok, const char* fmt, ...)
{
    va_list ap;
    char msg[256];

    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    sum->cases++;
    if (ok != 0)
    {
        sum->pass++;
    }
    else
    {
        sum->fail++;
    }
    fprintf(sum->rep, "%-10s %-34s %s  %s\n", sect, name, msg, (ok != 0) ? "PASS" : "FAIL");
    printf("%-10s %-34s %s  %s\n", sect, name, msg, (ok != 0) ? "PASS" : "FAIL");
}

void net_skip(Nnc_NetSum_t* sum, const char* sect, const char* name, const char* fmt, ...)
{
    va_list ap;
    char msg[256];

    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    sum->cases++;
    sum->skip++;
    fprintf(sum->rep, "%-10s %-34s SKIP %s\n", sect, name, msg);
    printf("%-10s %-34s SKIP %s\n", sect, name, msg);
}

int main(int argc, char** argv)
{
    const char* reportPath = (argc > 1) ? argv[1] : "verify/report_net_x86_64.txt";
    u32_t maxFrames = (argc > 2) ? (u32_t)atoi(argv[2]) : 0u;
    Nnc_NetSum_t sum;
    FILE* rep;

    rep = fopen(reportPath, "w");
    if (rep == NULL)
    {
        printf("[nnc_net_test] 报告打不开: %s\n", reportPath);
        return 2;
    }
    memset(&sum, 0, sizeof(sum));
    sum.rep = rep;
    fprintf(rep, "# nn_com 整网对拍报告\n");
    fprintf(rep, "# 判定: 逐节点/logits |d| <= 1e-5 + 1e-4*|ref|; 检测框数量相等且同序逐项在容差内\n");
    printf("[nnc_net_test] 报告 %s, 整网帧数上限 %u\n", reportPath, maxFrames);

    nnc_init_std(&gCtx);
    (void)net_test_ellipse(&gCtx, &sum);
    nnc_init_std(&gCtx);
    (void)net_test_dense(&gCtx, &sum, maxFrames);
    net_bufs_free();
    nnc_init_std(&gCtx);
    (void)net_test_sparse_chain(&gCtx, &sum);
    net_sp_free();
    nnc_init_std(&gCtx);
    (void)net_test_schedule(&gCtx, &sum);
    nnc_init_std(&gCtx);
    (void)net_test_robust(&gCtx, &sum);
    rb_free();
    nnc_init_std(&gCtx);
    (void)net_test_robust_ops(&gCtx, &sum);
    r2_free();
    nnc_init_std(&gCtx);
    (void)net_test_audit(&gCtx, &sum);

    fprintf(rep, "# 汇总: 用例 %u, PASS %u, FAIL %u, SKIP %u\n", sum.cases, sum.pass, sum.fail, sum.skip);
    printf("[nnc_net_test] 汇总: 用例 %u, PASS %u, FAIL %u, SKIP %u\n", sum.cases, sum.pass, sum.fail, sum.skip);
    if (sum.skip != 0u)
    {
        printf("[nnc_net_test] 有 %u 个用例 SKIP: golden 文件缺失 (新工作树须重导或硬链接 golden/*.bin)\n",
               sum.skip);
    }
    fclose(rep);
    return ((sum.fail == 0u) && (sum.skip == 0u)) ? 0 : 1;
}
