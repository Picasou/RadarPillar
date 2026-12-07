#ifndef NNC_NET_COMMON_H_
#define NNC_NET_COMMON_H_

// 整网对拍程序的公共工具: 文件读取 / 扁平 meta 解析 / 容差比较
// 只被 verify/ 下的测试程序包含, 不属于库本体; 函数一律 static inline, 多单元包含不告警

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>

#include "nnc.h"

/*____________________ struct _________________________*/
// 扁平 meta: 每行 key + 至多 15 个数值参数, 字符串值取整行剩余部分
#define NNC_META_MAX_ROWS 512
#define NNC_META_MAX_VAL 15

typedef struct
{
    u32_t n;
    char key[NNC_META_MAX_ROWS][40];
    char line[NNC_META_MAX_ROWS][256];
    double val[NNC_META_MAX_ROWS][NNC_META_MAX_VAL];   // 统一按 double 解析, 整数字段由调用方截取
    u32_t nVal[NNC_META_MAX_ROWS];
} Nnc_Meta_t;

typedef struct
{
    unsigned char* data;
    size_t bytes;
} Nnc_File_t;

/*____________________ function _____________________*/
// 用例文件存在性: 任一 path 打不开返回 TRUE (调用方据此 SKIP, 不得再解引用)
static inline u8_t net_files_missing(int n, ...)
{
    va_list ap;
    int i;
    u8_t missing = FALSE;

    va_start(ap, n);
    for (i = 0; i < n; i++)
    {
        const char* path = va_arg(ap, const char*);
        FILE* fp = fopen(path, "rb");

        if (fp == NULL)
        {
            missing = TRUE;
            break;
        }
        fclose(fp);
    }
    va_end(ap);
    return missing;
}

static inline u8_t net_read_file(const char* path, Nnc_File_t* f)
{
    FILE* fp = fopen(path, "rb");
    long n;

    f->data = NULL;
    f->bytes = 0u;
    if (fp == NULL)
    {
        return FALSE;
    }
    if ((fseek(fp, 0, SEEK_END) != 0) || ((n = ftell(fp)) < 0) || (fseek(fp, 0, SEEK_SET) != 0))
    {
        fclose(fp);
        return FALSE;
    }
    f->bytes = (size_t)n;
    if (n == 0)
    {
        fclose(fp);
        f->data = (unsigned char*)malloc(1u);   // 空文件也返回非 NULL, 便于判别"存在但空"
        return (f->data != NULL) ? TRUE : FALSE;
    }
    f->data = (unsigned char*)malloc(f->bytes);
    if (f->data == NULL)
    {
        fclose(fp);
        return FALSE;
    }
    if (fread(f->data, 1u, f->bytes, fp) != f->bytes)
    {
        free(f->data);
        f->data = NULL;
        fclose(fp);
        return FALSE;
    }
    fclose(fp);
    return TRUE;
}

static inline void net_free_file(Nnc_File_t* f)
{
    free(f->data);
    f->data = NULL;
    f->bytes = 0u;
}

// 已读文件是否至少 need 字节: 不足即视为 golden 损坏 (0 字节/截断), 调用方不得再按声明大小读 data
// (文件存在但为空时 net_read_file 返回 TRUE, 下游若按 meta 声明的大小 memcpy/比较会读越界)
static inline u8_t net_file_enough(const Nnc_File_t* f, size_t need)
{
    return ((f->data != NULL) && (f->bytes >= need)) ? TRUE : FALSE;
}

static inline void* net_alloc64(size_t bytes)
{
    void* p = NULL;

    if (bytes == 0u)
    {
        bytes = 64u;
    }
    if (posix_memalign(&p, 64u, bytes) != 0)
    {
        return NULL;
    }
    memset(p, 0, bytes);
    return p;
}

// 解析扁平 meta: '#' 开头整行注释; 其余按首个空格切成 key 与 value 列表
static inline u8_t net_meta_load(const char* path, Nnc_Meta_t* m)
{
    FILE* fp = fopen(path, "r");
    char buf[256];

    memset(m, 0, sizeof(Nnc_Meta_t));
    if (fp == NULL)
    {
        return FALSE;
    }
    while ((fgets(buf, sizeof(buf), fp) != NULL) && (m->n < NNC_META_MAX_ROWS))
    {
        char* save = NULL;
        char* key = strtok_r(buf, " \t\r\n", &save);
        char* rest;
        char* tok;
        u32_t row = m->n;

        if ((key == NULL) || (key[0] == '#'))
        {
            continue;
        }
        snprintf(m->key[row], sizeof(m->key[row]), "%s", key);
        rest = save;
        if (rest != NULL)
        {
            snprintf(m->line[row], sizeof(m->line[row]), "%s", rest);
            tok = strtok_r(rest, " \t\r\n", &save);
            while ((tok != NULL) && (m->nVal[row] < NNC_META_MAX_VAL))
            {
                m->val[row][m->nVal[row]] = strtod(tok, NULL);
                m->nVal[row]++;
                tok = strtok_r(NULL, " \t\r\n", &save);
            }
        }
        m->n++;
    }
    fclose(fp);
    return TRUE;
}

// 取第 occurrence 个名为 key 的行号, 找不到返回 -1
static inline s32_t net_meta_find(const Nnc_Meta_t* m, const char* key, u32_t occurrence)
{
    u32_t i;
    u32_t seen = 0u;

    for (i = 0u; i < m->n; i++)
    {
        if (strcmp(m->key[i], key) == 0)
        {
            if (seen == occurrence)
            {
                return (s32_t)i;
            }
            seen++;
        }
    }
    return -1;
}

// 比较两段 f32: |d| <= atol + rtol*|ref|; 回填最大/平均绝对误差与超限个数
static inline u8_t net_cmp_f32(const f32_t* got, const f32_t* ref, size_t n, double atol, double rtol,
                        double* maxAbs, double* meanAbs, size_t* bad)
{
    size_t i;
    double sum = 0.0;
    double mx = 0.0;
    size_t nb = 0u;

    for (i = 0u; i < n; i++)
    {
        double r = (double)ref[i];
        double g = (double)got[i];
        double d = fabs(g - r);

        if (!(d <= atol + (rtol * fabs(r))))
        {
            nb++;
        }
        if (d > mx)
        {
            mx = d;
        }
        sum += d;
    }
    *maxAbs = mx;
    *meanAbs = (n > 0u) ? (sum / (double)n) : 0.0;
    *bad = nb;
    return (nb == 0u) ? TRUE : FALSE;
}

#endif
