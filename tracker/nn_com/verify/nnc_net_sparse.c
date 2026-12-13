#include "nnc_net_test.h"

// 稀疏链走表: sparse_chain golden 的 4 层 (l0 strided, l1..l3 subm) 经 nnc_net_run 调度,
// 坐标在层间自动继承; 另含 BUILD / TO_DENSE / FROM_DENSE 走表用例

#define SP_BUF_FEAT_A   (1u)
#define SP_BUF_FEAT_B   (2u)
#define SP_BUF_COORD    (3u)   // 显式坐标 {c=1,h=num,w=2}
#define SP_BUF_DENSE    (4u)
#define SP_CAP_ROWS     (NNC_SPARSE_ROWS_MAX)
#define SP_CAP_C        (64u)

static f32_t* spFeatA;
static f32_t* spFeatB;
static f32_t* spDense;
static u16_t* spCoord;

// 稀疏用例文件: 特征 / 坐标 / 权重 / 输出 / 输出坐标
typedef struct
{
    Nnc_File_t in;
    Nnc_File_t coords;
    Nnc_File_t w;
    Nnc_File_t out;
    Nnc_File_t outCoords;
    Nnc_Meta_t meta;
    u32_t cin;
    u32_t cout;
    u32_t num;
    u32_t numOut;
    u32_t k;
    u32_t s;
    u32_t subm;
    u32_t relu;
    u32_t gridH;
    u32_t gridW;
} Nnc_SpCase_t;

/*____________________ function _____________________*/
// 读 "<suffix>" 并在失败时释放已读的部分
static u8_t net_sp_read(const char* prefix, const char* suffix, Nnc_File_t* f)
{
    char path[512];

    snprintf(path, sizeof(path), "%s%s", prefix, suffix);
    return net_read_file(path, f);
}

static void net_sp_unload(Nnc_SpCase_t* c)
{
    net_free_file(&c->in);
    net_free_file(&c->out);
    net_free_file(&c->w);
    net_free_file(&c->coords);
    net_free_file(&c->outCoords);
}

static u8_t net_sp_load(const char* prefix, Nnc_SpCase_t* c)
{
    char path[512];
    s32_t r;

    memset(c, 0, sizeof(Nnc_SpCase_t));
    snprintf(path, sizeof(path), "%s.meta", prefix);
    if (net_meta_load(path, &c->meta) == FALSE)
    {
        return FALSE;
    }
    r = net_meta_find(&c->meta, "shape_in", 0u);
    if ((r < 0) || (c->meta.nVal[r] < 3u))
    {
        return FALSE;
    }
    c->cin = (u32_t)c->meta.val[r][1];
    c->num = (u32_t)c->meta.val[r][2];
    r = net_meta_find(&c->meta, "shape_out", 0u);
    if ((r < 0) || (c->meta.nVal[r] < 3u))
    {
        return FALSE;
    }
    c->cout = (u32_t)c->meta.val[r][1];
    c->numOut = (u32_t)c->meta.val[r][2];
    // 形状须非负且不超测试 buf 容量: 负数转 u32 回绕、超容量的值让下方字节数乘法溢出, 都会使内容校验失效
    if ((c->cin == 0u) || (c->cout == 0u) || (c->cin > SP_CAP_C) || (c->cout > SP_CAP_C) ||
        (c->num > SP_CAP_ROWS) || (c->numOut > SP_CAP_ROWS))
    {
        return FALSE;
    }
    r = net_meta_find(&c->meta, "k", 0u);
    if (r >= 0)
    {
        c->k = (u32_t)c->meta.val[r][0];
    }
    r = net_meta_find(&c->meta, "stride", 0u);
    if (r >= 0)
    {
        c->s = (u32_t)c->meta.val[r][0];
    }
    r = net_meta_find(&c->meta, "subm", 0u);
    if (r >= 0)
    {
        c->subm = (u32_t)c->meta.val[r][0];
    }
    r = net_meta_find(&c->meta, "relu", 0u);
    if (r >= 0)
    {
        c->relu = (u32_t)c->meta.val[r][0];
    }
    r = net_meta_find(&c->meta, "grid", 0u);
    if ((r < 0) || (c->meta.nVal[r] < 2u))
    {
        return FALSE;
    }
    c->gridH = (u32_t)c->meta.val[r][0];
    c->gridW = (u32_t)c->meta.val[r][1];
    if ((net_sp_read(prefix, ".in.bin", &c->in) == FALSE) ||
        (net_sp_read(prefix, ".out.bin", &c->out) == FALSE) ||
        (net_sp_read(prefix, ".w.bin", &c->w) == FALSE) ||
        (net_sp_read(prefix, ".coords.bin", &c->coords) == FALSE) ||
        (net_sp_read(prefix, ".out_coords.bin", &c->outCoords) == FALSE))
    {
        net_sp_unload(c);
        return FALSE;
    }
    // 内容校验: 各文件须够 meta 声明的大小, 否则下游按声明大小 memcpy/比较会读越界 (0 字节或截断的 golden)
    if ((net_file_enough(&c->in, (size_t)c->num * c->cin * 4u) == FALSE) ||
        (net_file_enough(&c->coords, (size_t)c->num * 4u) == FALSE) ||
        (net_file_enough(&c->out, (size_t)c->numOut * c->cout * 4u) == FALSE) ||
        (net_file_enough(&c->outCoords, (size_t)c->numOut * 4u) == FALSE) ||
        (net_file_enough(&c->w, ((size_t)c->cout * c->cin * c->k * c->k) + ((size_t)c->cout * 4u)) == FALSE))
    {
        net_sp_unload(c);
        return FALSE;
    }
    return TRUE;
}


// 分配稀疏测试的 buf 内存 (只分配一次)
static u8_t net_sp_alloc(Nnc_Ctx_t* ctx)
{
    if (spFeatA == NULL)
    {
        spFeatA = (f32_t*)net_alloc64(sizeof(f32_t) * SP_CAP_ROWS * SP_CAP_C);
        spFeatB = (f32_t*)net_alloc64(sizeof(f32_t) * SP_CAP_ROWS * SP_CAP_C);
        spDense = (f32_t*)net_alloc64(sizeof(f32_t) * SP_CAP_C * NNC_SPARSE_CELL_MAX);
        spCoord = (u16_t*)net_alloc64(sizeof(u16_t) * 2u * SP_CAP_ROWS);
        if ((spFeatA == NULL) || (spFeatB == NULL) || (spDense == NULL) || (spCoord == NULL))
        {
            return FALSE;
        }
    }
    ctx->buf[SP_BUF_FEAT_A].data = spFeatA;
    ctx->buf[SP_BUF_FEAT_A].cap = SP_CAP_ROWS * SP_CAP_C;
    ctx->buf[SP_BUF_FEAT_B].data = spFeatB;
    ctx->buf[SP_BUF_FEAT_B].cap = SP_CAP_ROWS * SP_CAP_C;
    ctx->buf[SP_BUF_COORD].data = (f32_t*)spCoord;
    ctx->buf[SP_BUF_COORD].cap = 2u * SP_CAP_ROWS;
    ctx->buf[SP_BUF_DENSE].data = spDense;
    ctx->buf[SP_BUF_DENSE].cap = SP_CAP_C * NNC_SPARSE_CELL_MAX;
    return TRUE;
}

void net_sp_free(void)
{
    free(spFeatA);
    free(spFeatB);
    free(spDense);
    free(spCoord);
    spFeatA = NULL;
    spFeatB = NULL;
    spDense = NULL;
    spCoord = NULL;
}

// 填稀疏参数块
static void net_sp_fill(Nnc_SparseParam_t* sp, const Nnc_SpCase_t* c)
{
    sp->cin = c->cin;
    sp->cout = c->cout;
    sp->h = c->gridH;
    sp->w = c->gridW;
    sp->k = c->k;
    sp->s = c->s;
    sp->pad = 1u;
    sp->relu = (u8_t)c->relu;
    sp->subm = (u8_t)c->subm;
    sp->wgt = (const f32_t*)c->w.data;
    sp->bias = (const f32_t*)c->w.data + ((size_t)c->cout * c->cin * c->k * c->k);
}

static void net_sp_set_op(Nnc_Ctx_t* ctx, u32_t i, Nnc_OpId_t kind, u16_t feat, u16_t coords,
                          u16_t out, u16_t param)
{
    ctx->ops[i].op = kind;
    ctx->ops[i].in[0] = feat;
    ctx->ops[i].in[1] = coords;
    ctx->ops[i].in[2] = NNC_BUF_NONE;
    ctx->ops[i].out = out;
    ctx->ops[i].param = param;
}

// 坐标逐位比 (num 行 x/y)
static u8_t net_sp_cmp_coords(const u16_t* got, const unsigned char* refBin, size_t refBytes,
                              u32_t num, u32_t* firstDiff)
{
    u32_t i;

    *firstDiff = 0u;
    if (refBytes < ((size_t)num * 4u))
    {
        return FALSE;
    }
    for (i = 0u; i < num; i++)
    {
        const u16_t* r = (const u16_t*)(const void*)(refBin + (i * 4u));

        if ((got[i * 2u] != r[0u]) || (got[i * 2u + 1u] != r[1u]))
        {
            *firstDiff = i + 1u;
            return FALSE;
        }
    }
    return TRUE;
}

// 一层单独走表 (1 个 op, 坐标显式给): 特征与坐标都对拍 golden
static u8_t net_sp_one_layer(Nnc_Ctx_t* ctx, const Nnc_SpCase_t* c, u16_t inBuf, u16_t outBuf)
{
    Nnc_SparseParam_t* sp = &ctx->param.sparse[0];
    double mx = 0.0;
    double ma = 0.0;
    size_t nb = 0u;
    u32_t diffAt = 0u;

    nnc_init_std(ctx);
    if (net_sp_alloc(ctx) == FALSE)
    {
        return FALSE;
    }
    net_sp_fill(sp, c);
    memcpy(ctx->buf[inBuf].data, c->in.data, (size_t)c->num * c->cin * 4u);
    ctx->buf[inBuf].c = c->cin;
    ctx->buf[inBuf].h = c->num;
    ctx->buf[inBuf].w = 1u;
    memcpy(spCoord, c->coords.data, (size_t)c->num * 4u);
    ctx->buf[SP_BUF_COORD].c = 1u;
    ctx->buf[SP_BUF_COORD].h = c->num;
    ctx->buf[SP_BUF_COORD].w = 2u;
    ctx->buf[outBuf].c = c->cout;
    ctx->buf[outBuf].h = 0u;
    ctx->buf[outBuf].w = 0u;
    net_sp_set_op(ctx, 0u, (c->subm != 0u) ? NNC_OP_SPARSE_SUBM : NNC_OP_SPARSE_STRIDED, inBuf,
                  SP_BUF_COORD, outBuf, 0u);
    ctx->opNum = 1u;
    if (nnc_net_run(ctx) == FALSE)
    {
        return FALSE;
    }
    if ((ctx->buf[outBuf].h != c->numOut) || (ctx->buf[outBuf].c != c->cout))
    {
        return FALSE;
    }
    net_cmp_f32(ctx->buf[outBuf].data, (const f32_t*)c->out.data, (size_t)c->numOut * c->cout,
                1e-5, 1e-4, &mx, &ma, &nb);
    if (nb != 0u)
    {
        return FALSE;
    }
    // 该层输出坐标在 sparseSel^1 槽 (层后已翻转)
    return net_sp_cmp_coords(ctx->sparseCoordBuf[ctx->sparseSel ^ 1u], c->outCoords.data,
                             c->outCoords.bytes, c->numOut, &diffAt);
}

// 4 层链一次走表: l0 坐标显式, l1..l3 的 in[1]=NONE 自动继承上一层坐标
static u8_t net_sp_chain_once(Nnc_Ctx_t* ctx, const Nnc_SpCase_t* c, double* maxAbs, u32_t* diffAt)
{
    double ma = 0.0;
    size_t nb = 0u;
    u32_t i;

    nnc_init_std(ctx);
    if (net_sp_alloc(ctx) == FALSE)
    {
        return FALSE;
    }
    for (i = 0u; i < 4u; i++)
    {
        net_sp_fill(&ctx->param.sparse[i], &c[i]);
    }
    // 输入: l0 的特征与坐标
    memcpy(ctx->buf[SP_BUF_FEAT_A].data, c[0].in.data, (size_t)c[0].num * c[0].cin * 4u);
    ctx->buf[SP_BUF_FEAT_A].c = c[0].cin;
    ctx->buf[SP_BUF_FEAT_A].h = c[0].num;
    ctx->buf[SP_BUF_FEAT_A].w = 1u;
    memcpy(spCoord, c[0].coords.data, (size_t)c[0].num * 4u);
    ctx->buf[SP_BUF_COORD].c = 1u;
    ctx->buf[SP_BUF_COORD].h = c[0].num;
    ctx->buf[SP_BUF_COORD].w = 2u;
    ctx->buf[SP_BUF_FEAT_B].c = 0u;
    ctx->buf[SP_BUF_FEAT_B].h = 0u;
    ctx->buf[SP_BUF_FEAT_B].w = 0u;
    // A --l0--> B --l1--> A --l2--> B --l3--> A
    net_sp_set_op(ctx, 0u, NNC_OP_SPARSE_STRIDED, SP_BUF_FEAT_A, SP_BUF_COORD, SP_BUF_FEAT_B, 0u);
    net_sp_set_op(ctx, 1u, NNC_OP_SPARSE_SUBM, SP_BUF_FEAT_B, NNC_BUF_NONE, SP_BUF_FEAT_A, 1u);
    net_sp_set_op(ctx, 2u, NNC_OP_SPARSE_SUBM, SP_BUF_FEAT_A, NNC_BUF_NONE, SP_BUF_FEAT_B, 2u);
    net_sp_set_op(ctx, 3u, NNC_OP_SPARSE_SUBM, SP_BUF_FEAT_B, NNC_BUF_NONE, SP_BUF_FEAT_A, 3u);
    ctx->opNum = 4u;
    if ((nnc_net_run(ctx) == FALSE) || (ctx->buf[SP_BUF_FEAT_A].h != c[3].numOut) ||
        (ctx->buf[SP_BUF_FEAT_A].c != c[3].cout))
    {
        return FALSE;
    }
    net_cmp_f32(ctx->buf[SP_BUF_FEAT_A].data, (const f32_t*)c[3].out.data,
                (size_t)c[3].numOut * c[3].cout, 1e-5, 1e-4, maxAbs, &ma, &nb);
    if (nb != 0u)
    {
        return FALSE;
    }
    return net_sp_cmp_coords(ctx->sparseCoordBuf[ctx->sparseSel ^ 1u], c[3].outCoords.data,
                             c[3].outCoords.bytes, c[3].numOut, diffAt);
}

// BUILD 走表 (旁路): 输出坐标 / numPerLoc / pairOff 对拍 sparse_build golden
// 返回 TRUE=通过, FALSE=失配, 2=golden 文件缺失 (调用方记 SKIP)
static u8_t net_sp_build_case(Nnc_Ctx_t* ctx, const char* prefix, u32_t* numOut, u32_t stride,
                              u32_t subm)
{
    Nnc_File_t in;
    Nnc_File_t oc;
    Nnc_File_t np;
    Nnc_File_t po;
    Nnc_Meta_t m;
    char path[512];
    char pIn[512];
    char pOc[512];
    char pNp[512];
    char pPo[512];
    u32_t n = 0u;
    u32_t i;
    u8_t ok = TRUE;

    // 读取前先查存在性; 4 个 Nnc_File_t 先清零, 保证任何提前返回时 net_free_file 都只 free 合法指针
    memset(&in, 0, sizeof(in));
    memset(&oc, 0, sizeof(oc));
    memset(&np, 0, sizeof(np));
    memset(&po, 0, sizeof(po));
    snprintf(path, sizeof(path), "%s.meta", prefix);
    snprintf(pIn, sizeof(pIn), "%s.in.bin", prefix);
    snprintf(pOc, sizeof(pOc), "%s.out_coords.bin", prefix);
    snprintf(pNp, sizeof(pNp), "%s.num_per_loc.bin", prefix);
    snprintf(pPo, sizeof(pPo), "%s.pair_off.bin", prefix);
    if (net_files_missing(5, path, pIn, pOc, pNp, pPo) != FALSE)
    {
        return 2u;
    }
    if ((net_meta_load(path, &m) == FALSE) || (net_sp_read(prefix, ".in.bin", &in) == FALSE) ||
        (net_sp_read(prefix, ".out_coords.bin", &oc) == FALSE) ||
        (net_sp_read(prefix, ".num_per_loc.bin", &np) == FALSE) ||
        (net_sp_read(prefix, ".pair_off.bin", &po) == FALSE))
    {
        net_free_file(&in);
        net_free_file(&oc);
        net_free_file(&np);
        net_free_file(&po);
        return FALSE;
    }
    {
        s32_t r = net_meta_find(&m, "shape_in", 0u);

        if (r >= 0)
        {
            n = (u32_t)m.val[r][2];
        }
    }
    // 内容校验: 下游按 meta 的 n 读 in, 并固定读 num_per_loc[9] / pair_off[10]; 文件不够长即读越界
    if ((net_file_enough(&in, (size_t)n * 8u) == FALSE) || (np.bytes < 36u) || (po.bytes < 40u))
    {
        ok = FALSE;
    }
    if (n > SP_CAP_ROWS)
    {
        ok = FALSE;
    }
    nnc_init_std(ctx);
    if ((ok != FALSE) && (net_sp_alloc(ctx) == TRUE))
    {
        for (i = 0u; i < n; i++)
        {
            spCoord[i * 2u] = (u16_t)(s32_t)((const f32_t*)in.data)[i * 2u];
            spCoord[i * 2u + 1u] = (u16_t)(s32_t)((const f32_t*)in.data)[i * 2u + 1u];
        }
        ctx->buf[SP_BUF_COORD].c = 1u;
        ctx->buf[SP_BUF_COORD].h = n;
        ctx->buf[SP_BUF_COORD].w = 2u;
        ctx->param.sparse[0].h = NNC_GRID_Y;
        ctx->param.sparse[0].w = NNC_GRID_X;
        ctx->param.sparse[0].k = 3u;
        ctx->param.sparse[0].s = stride;
        ctx->param.sparse[0].pad = 1u;
        ctx->param.sparse[0].subm = (u8_t)subm;
        net_sp_set_op(ctx, 0u, NNC_OP_SPARSE_BUILD, SP_BUF_COORD, NNC_BUF_NONE, NNC_BUF_NONE, 0u);
        ctx->opNum = 1u;
        if (nnc_net_run(ctx) == FALSE)
        {
            ok = FALSE;
        }
    }
    else
    {
        ok = FALSE;
    }
    if (ok != FALSE)
    {
        const u16_t* refOc = (const u16_t*)oc.data;
        const u32_t* refNp = (const u32_t*)np.data;
        const u32_t* refPo = (const u32_t*)po.data;
        u32_t refN = (u32_t)(oc.bytes / 4u);

        *numOut = refN;
        if (refN > SP_CAP_ROWS)
        {
            ok = FALSE;
        }
        for (i = 0u; (i < refN * 2u) && (ok != FALSE); i++)
        {
            if (ctx->sparseCoordBuf[ctx->sparseSel][i] != refOc[i])
            {
                ok = FALSE;
            }
        }
        for (i = 0u; (i < 9u) && (ok != FALSE); i++)
        {
            if (ctx->sparseNumPerLoc[i] != refNp[i])
            {
                ok = FALSE;
            }
        }
        for (i = 0u; (i < 10u) && (ok != FALSE); i++)
        {
            if (ctx->sparsePairOff[i] != refPo[i])
            {
                ok = FALSE;
            }
        }
    }
    net_free_file(&in);
    net_free_file(&oc);
    net_free_file(&np);
    net_free_file(&po);
    return ok;
}

// TO_DENSE / FROM_DENSE 走表: 合成 8ch 8x16 网格, 与 golden 逐位比 (纯拷贝算子)
// 返回 TRUE=通过, FALSE=失配, 2=golden 文件缺失 (调用方记 SKIP)
static u8_t net_sp_dense_case(Nnc_Ctx_t* ctx, int toDense)
{
    const char* dir = (toDense != 0) ? "golden/sparse_to_dense/syn_grid" : "golden/sparse_from_dense/syn_grid";
    Nnc_File_t in;
    Nnc_File_t coords;
    Nnc_File_t out;
    char pIn[512];
    char pCo[512];
    char pOut[512];
    double mx = 0.0;
    double ma = 0.0;
    size_t nb = 0u;
    u32_t n = (toDense != 0) ? 6u : 5u;   // 两个 golden 的坐标数
    u8_t ok;

    // 读取前先查存在性; 3 个 Nnc_File_t 先清零, 任何提前返回都只 free 合法指针
    memset(&in, 0, sizeof(in));
    memset(&coords, 0, sizeof(coords));
    memset(&out, 0, sizeof(out));
    snprintf(pIn, sizeof(pIn), "%s.in.bin", dir);
    snprintf(pCo, sizeof(pCo), "%s.coords.bin", dir);
    snprintf(pOut, sizeof(pOut), "%s.out.bin", dir);
    if (net_files_missing(3, pIn, pCo, pOut) != FALSE)
    {
        return 2u;
    }
    if ((net_sp_read(dir, ".in.bin", &in) == FALSE) ||
        (net_sp_read(dir, ".coords.bin", &coords) == FALSE) ||
        (net_sp_read(dir, ".out.bin", &out) == FALSE))
    {
        net_free_file(&in);
        net_free_file(&coords);
        net_free_file(&out);
        return FALSE;
    }
    // 内容校验: 坐标按 n 行读; 输入/输出须是 f32 整数倍 (0 字节或截断的 golden 不进入对拍)
    if ((net_file_enough(&coords, (size_t)n * 4u) == FALSE) || ((in.bytes % 4u) != 0u) ||
        ((out.bytes % 4u) != 0u))
    {
        net_free_file(&in);
        net_free_file(&coords);
        net_free_file(&out);
        return FALSE;
    }
    nnc_init_std(ctx);
    ok = net_sp_alloc(ctx);
    if (ok != FALSE)
    {
        memcpy(spCoord, coords.data, (size_t)n * 4u);
        ctx->buf[SP_BUF_COORD].c = 1u;
        ctx->buf[SP_BUF_COORD].h = n;
        ctx->buf[SP_BUF_COORD].w = 2u;
        if (toDense != 0)
        {
            // 稀疏 (6,8) → 稠密 (8,8,16); out 的 c/h/w 描述目标网格
            memcpy(ctx->buf[SP_BUF_FEAT_A].data, in.data, in.bytes);
            ctx->buf[SP_BUF_FEAT_A].c = 8u;
            ctx->buf[SP_BUF_FEAT_A].h = 6u;
            ctx->buf[SP_BUF_FEAT_A].w = 1u;
            ctx->buf[SP_BUF_DENSE].c = 8u;
            ctx->buf[SP_BUF_DENSE].h = 8u;
            ctx->buf[SP_BUF_DENSE].w = 16u;
            net_sp_set_op(ctx, 0u, NNC_OP_SPARSE_TO_DENSE, SP_BUF_FEAT_A, SP_BUF_COORD, SP_BUF_DENSE, 0u);
        }
        else
        {
            // 稠密 (8,8,16) → 稀疏 (5,8); 输出行数由坐标行数决定, 回写 out->h
            memcpy(ctx->buf[SP_BUF_DENSE].data, in.data, in.bytes);
            ctx->buf[SP_BUF_DENSE].c = 8u;
            ctx->buf[SP_BUF_DENSE].h = 8u;
            ctx->buf[SP_BUF_DENSE].w = 16u;
            ctx->buf[SP_BUF_FEAT_A].c = 8u;
            ctx->buf[SP_BUF_FEAT_A].h = 0u;
            ctx->buf[SP_BUF_FEAT_A].w = 0u;
            net_sp_set_op(ctx, 0u, NNC_OP_SPARSE_FROM_DENSE, SP_BUF_DENSE, SP_BUF_COORD, SP_BUF_FEAT_A, 0u);
        }
        ctx->opNum = 1u;
        {
            u32_t wantH = ((toDense != 0) ? 8u : n);
            u16_t wantBuf = (u16_t)((toDense != 0) ? SP_BUF_DENSE : SP_BUF_FEAT_A);

            if ((nnc_net_run(ctx) == FALSE) || (ctx->buf[wantBuf].h != wantH) ||
                (ctx->buf[wantBuf].w != ((toDense != 0) ? 16u : 1u)))
            {
                ok = FALSE;
            }
        }
    }
    if (ok != FALSE)
    {
        net_cmp_f32((toDense != 0) ? spDense : spFeatA, (const f32_t*)out.data, out.bytes / 4u,
                    1e-5, 1e-4, &mx, &ma, &nb);
        ok = (nb == 0u) ? TRUE : FALSE;
    }
    net_free_file(&in);
    net_free_file(&coords);
    net_free_file(&out);
    return ok;
}

/*____________________ data _________________________*/
// sparse_chain 走表用例: 4 层 (l0 strided, l1..l3 subm), 同一真实帧 real_00039549 的 blk0
static const char* const spChainNames[4] = {"real_00039549_blk0_l0", "real_00039549_blk0_l1",
                                            "real_00039549_blk0_l2", "real_00039549_blk0_l3"};

/*____________________ function _____________________*/
// sparse_chain 的 4 层用例是否齐全 (每层 6 个文件); 齐全返回 FALSE, 否则把首个缺失路径写进 missing
static u8_t sp_chain_files_missing(char* missing, size_t cap)
{
    static const char* suffix[6] = {".meta", ".in.bin", ".out.bin", ".w.bin", ".coords.bin", ".out_coords.bin"};
    u32_t i;
    u32_t j;

    for (i = 0u; i < 4u; i++)
    {
        for (j = 0u; j < 6u; j++)
        {
            char path[512];

            snprintf(path, sizeof(path), "golden/sparse_chain/%s%s", spChainNames[i], suffix[j]);
            if (net_files_missing(1, path) != FALSE)
            {
                snprintf(missing, cap, "%s", path);
                return TRUE;
            }
        }
    }
    return FALSE;
}

/*____________________ interface ______________________*/
u32_t net_test_sparse_chain(Nnc_Ctx_t* ctx, Nnc_NetSum_t* sum)
{
    Nnc_SpCase_t c[4];
    char prefix[256];
    char missing[512];
    u32_t i;
    u32_t nFail = 0u;
    u8_t loaded = TRUE;
    double maxAbs = 0.0;
    u32_t diffAt = 0u;
    u32_t numOut = 0u;

    // 4 个用例结构先整体清零: 加载中途 break 时, 未被加载的 c[i+1..3] 的 data 也为 NULL,
    // 末尾无条件 unload 不会 free 到栈上的野指针 (新工作树未硬链接 golden/sparse_chain 时曾因此段错误)
    memset(c, 0, sizeof(c));
    // 读取前先查存在性: 任一文件缺失则该节各用例记 SKIP 并跳过本节 (后续 BUILD / TO_DENSE 节照常),
    // 不进入读取与解引用; SKIP 计入汇总并使退出码非零 (golden 缺失不得当作通过)
    if (sp_chain_files_missing(missing, sizeof(missing)) != FALSE)
    {
        for (i = 0u; i < 4u; i++)
        {
            net_skip(sum, "sparse", spChainNames[i], "golden 缺失: %s", missing);
        }
        net_skip(sum, "sparse", "chain_l0-l3_inherit", "golden 缺失: %s", missing);
        net_skip(sum, "sparse", "golden_l0out==l1in", "golden 缺失: %s", missing);
        goto build;
    }
    for (i = 0u; i < 4u; i++)
    {
        snprintf(prefix, sizeof(prefix), "golden/sparse_chain/%s", spChainNames[i]);
        if (net_sp_load(prefix, &c[i]) == FALSE)
        {
            loaded = FALSE;
            break;
        }
    }
    // 逐层单独走表 (坐标显式); 加载失败 (文件在但内容不符) 时 4 个单层用例逐条记 FAIL, 汇总行保持自洽
    for (i = 0u; (i < 4u) && (loaded != FALSE); i++)
    {
        u8_t ok = net_sp_one_layer(ctx, &c[i], SP_BUF_FEAT_A, SP_BUF_FEAT_B);

        net_line(sum, "sparse", spChainNames[i], (ok != FALSE) ? 1 : 0,
                 "rows %u->%u ch %u->%u %s max_abs 0", c[i].num, c[i].numOut, c[i].cin, c[i].cout,
                 (c[i].subm != 0u) ? "subm" : "strided");
        if (ok == FALSE)
        {
            nFail++;
        }
    }
    if (loaded == FALSE)
    {
        for (i = 0u; i < 4u; i++)
        {
            net_line(sum, "sparse", spChainNames[i], 0, "golden 读取失败 (文件在但内容不符)");
            nFail++;
        }
    }
    // 4 层链一次走表 (坐标继承)
    if (loaded != FALSE)
    {
        u8_t ok = net_sp_chain_once(ctx, c, &maxAbs, &diffAt);

        net_line(sum, "sparse", "chain_l0-l3_inherit", (ok != FALSE) ? 1 : 0,
                 "rows %u->%u coords_diff_at %u", c[0].num, c[3].numOut, diffAt);
        if (ok == FALSE)
        {
            nFail++;
        }
    }
    else
    {
        net_line(sum, "sparse", "chain_l0-l3_inherit", 0, "golden 读取失败 (文件在但内容不符)");
        nFail++;
    }
    for (i = 0u; i < 4u; i++)
    {
        net_sp_unload(&c[i]);
    }
    // 继承依据: l1 的输入坐标应逐位等于 l0 的输出坐标 (golden 自洽性)
    {
        Nnc_File_t a;
        Nnc_File_t b;
        u8_t okA;
        u8_t okB;
        u8_t same = FALSE;

        memset(&a, 0, sizeof(a));
        memset(&b, 0, sizeof(b));
        okA = net_sp_read("golden/sparse_chain/real_00039549_blk0_l0", ".out_coords.bin", &a);
        okB = net_sp_read("golden/sparse_chain/real_00039549_blk0_l1", ".coords.bin", &b);
        if ((okA != FALSE) && (okB != FALSE))
        {
            same = (u8_t)(((a.bytes == b.bytes) &&
                           (memcmp(a.data, b.data, a.bytes) == 0)) ? TRUE : FALSE);
        }
        net_free_file(&a);
        net_free_file(&b);
        net_line(sum, "sparse", "golden_l0out==l1in", (same != FALSE) ? 1 : 0,
                 "l0.out_coords 逐位等于 l1.coords: %u", (u32_t)same);
        if (same == FALSE)
        {
            nFail++;
        }
    }
build:
    // BUILD 旁路 (strided / subm 各一例, 真实帧坐标); golden 缺失记 SKIP, 失配记 FAIL
#define SP_BUILD_CASE(name_, prefix_, stride_, subm_)                          \
    do                                                                        \
    {                                                                         \
        u8_t r_ = net_sp_build_case(ctx, prefix_, &numOut, stride_, subm_);   \
        if (r_ == 2u)                                                         \
        {                                                                     \
            net_skip(sum, "sparse", name_, "golden 缺失: %s.*", prefix_);     \
        }                                                                     \
        else                                                                  \
        {                                                                     \
            net_line(sum, "sparse", name_, (r_ != FALSE) ? 1 : 0, "num_out %u", numOut); \
            if (r_ == FALSE)                                                  \
            {                                                                 \
                nFail++;                                                      \
            }                                                                 \
        }                                                                     \
    } while (0)
    SP_BUILD_CASE("build_strided_real_00009244", "golden/sparse_build/real_s2_00009244", 2u, 0u);
    SP_BUILD_CASE("build_subm_real_00009244", "golden/sparse_build/real_subm_00009244", 1u, 1u);
#undef SP_BUILD_CASE
    // TO_DENSE / FROM_DENSE: golden 缺失记 SKIP, 失配记 FAIL
#define SP_DENSE_CASE(name_, toDense_)                                           \
    do                                                                           \
    {                                                                            \
        u8_t r_ = net_sp_dense_case(ctx, toDense_);                              \
        if (r_ == 2u)                                                            \
        {                                                                        \
            net_skip(sum, "sparse", name_, "golden 缺失: golden/sparse_%s/syn_grid.*", \
                     ((toDense_) != 0) ? "to_dense" : "from_dense");             \
        }                                                                        \
        else                                                                     \
        {                                                                        \
            net_line(sum, "sparse", name_, (r_ != FALSE) ? 1 : 0, "%s",          \
                     ((toDense_) != 0) ? "6x8 -> 8x8x16" : "8x8x16 -> 5x8");      \
            if (r_ == FALSE)                                                     \
            {                                                                    \
                nFail++;                                                         \
            }                                                                    \
        }                                                                        \
    } while (0)
    SP_DENSE_CASE("to_dense_syn_grid", 1);
    SP_DENSE_CASE("from_dense_syn_grid", 0);
#undef SP_DENSE_CASE
    net_sp_free();
    return nFail;
}
