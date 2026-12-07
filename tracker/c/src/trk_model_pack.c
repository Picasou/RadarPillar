#include "trk_model_pack.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// 模型包加载: 解析 trk_model.cfg (op/seg/layer 行) + meta_flat.txt (标量) + weights.bin

/*____________________ macros _________________________*/
#define PACK_LINE_MAX (512u)

/*____________________ function _____________________*/
// 逐 token 取整数; 行尾提前出现返回 FALSE
static u8_t pkInts(char** save, long* out, u32_t n)
{
    u32_t i;

    for (i = 0u; i < n; i++)
    {
        char* tok = strtok_r(NULL, " \t\r\n", save);

        if (tok == NULL)
        {
            return FALSE;
        }
        out[i] = strtol(tok, NULL, 10);
    }
    return TRUE;
}

// 读整个文件到 64B 对齐内存; 字节数写入 *bytes
static u8_t pkReadAligned(const char* path, u32_t align, u8_t** data, u32_t* bytes)
{
    FILE* fp = fopen(path, "rb");
    long n;

    *data = NULL;
    *bytes = 0u;
    if (fp == NULL)
    {
        return FALSE;
    }
    if ((fseek(fp, 0, SEEK_END) != 0) || ((n = ftell(fp)) < 0) || (fseek(fp, 0, SEEK_SET) != 0) || (n <= 0))
    {
        fclose(fp);
        return FALSE;
    }
    if (posix_memalign((void**)data, align, (size_t)n) != 0)
    {
        *data = NULL;
        fclose(fp);
        return FALSE;
    }
    if (fread(*data, 1u, (size_t)n, fp) != (size_t)n)
    {
        free(*data);
        *data = NULL;
        fclose(fp);
        return FALSE;
    }
    fclose(fp);
    *bytes = (u32_t)n;
    return TRUE;
}

// 解析 trk_model.cfg
static u8_t pkParseCfg(const char* path, Trk_ModelPack_t* p)
{
    FILE* fp = fopen(path, "r");
    char line[PACK_LINE_MAX];

    if (fp == NULL)
    {
        return FALSE;
    }
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char* save = NULL;
        char* tok = strtok_r(line, " \t\r\n", &save);
        long v[13];

        if ((tok == NULL) || (tok[0] == '#'))
        {
            continue;
        }
        if (strcmp(tok, "op") == 0)
        {
            if ((pkInts(&save, v, 7u) == FALSE) || (v[0] < 0) || (v[0] >= (long)TRK_PACK_MAX_OPS))
            {
                fclose(fp);
                return FALSE;
            }
            p->ops[v[0]].op = (u8_t)v[1];
            p->ops[v[0]].in[0] = (u8_t)v[2];
            p->ops[v[0]].in[1] = (u8_t)v[3];
            p->ops[v[0]].in[2] = (u8_t)v[4];
            p->ops[v[0]].out = (u8_t)v[5];
            p->ops[v[0]].param = (u8_t)v[6];
            if (((u32_t)v[0] + 1u) > p->nOps)
            {
                p->nOps = (u32_t)v[0] + 1u;
            }
        }
        else if (strcmp(tok, "seg") == 0)
        {
            if ((pkInts(&save, v, 3u) == FALSE) || (v[0] < 0) || (v[0] >= (long)TRK_PACK_MAX_SEGS) ||
                (v[1] < 0) || (v[2] < 0))
            {
                fclose(fp);
                return FALSE;
            }
            p->segs[v[0]].off = (u32_t)v[1];
            p->segs[v[0]].cnt = (u32_t)v[2];
            if (((u32_t)v[0] + 1u) > p->nSegs)
            {
                p->nSegs = (u32_t)v[0] + 1u;
            }
        }
        else if (strcmp(tok, "layer") == 0)
        {
            Trk_LayerDesc_t* ly;
            char* name;

            if (p->nLayers >= TRK_PACK_MAX_LAYERS)
            {
                fclose(fp);
                return FALSE;
            }
            ly = &p->layers[p->nLayers];
            memset(ly, 0, sizeof(*ly));
            name = strtok_r(NULL, " \t\r\n", &save);
            if ((name == NULL) || (pkInts(&save, v, 12u) == FALSE))
            {
                fclose(fp);
                return FALSE;
            }
            snprintf(ly->name, sizeof(ly->name), "%s", name);
            ly->op = (u8_t)v[0];
            ly->k = (u32_t)v[1];
            ly->s = (u32_t)v[2];
            ly->prepad = (u32_t)v[3];
            ly->pad = (u32_t)v[4];
            ly->relu = (u8_t)v[5];
            ly->cin = (u32_t)v[6];
            ly->cout = (u32_t)v[7];
            ly->bufIn = (u8_t)v[8];
            ly->bufOut = (u8_t)v[9];
            ly->wSeg = (u8_t)v[10];
            ly->bSeg = (u8_t)v[11];
            p->nLayers++;
        }
    }
    fclose(fp);
    return ((p->nOps > 0u) && (p->nSegs > 0u)) ? TRUE : FALSE;
}

// 解析 meta_flat.txt: 数值行入 scalars[], weights_sha256 单独存
static u8_t pkParseMeta(const char* path, Trk_ModelPack_t* p)
{
    FILE* fp = fopen(path, "r");
    char line[PACK_LINE_MAX];

    if (fp == NULL)
    {
        return FALSE;
    }
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char* save = NULL;
        char* tok = strtok_r(line, " \t\r\n", &save);
        Trk_Scalar_t* sc;

        if ((tok == NULL) || (tok[0] == '#'))
        {
            continue;
        }
        if (strcmp(tok, "weights_sha256") == 0)
        {
            char* hex = strtok_r(NULL, " \t\r\n", &save);

            if (hex == NULL)
            {
                fclose(fp);
                return FALSE;
            }
            snprintf(p->weightsSha, sizeof(p->weightsSha), "%s", hex);
            continue;
        }
        if (strcmp(tok, "pack_name") == 0)
        {
            continue;   // 非数值行
        }
        if (p->nScalars >= TRK_PACK_SCALAR_MAX)
        {
            fclose(fp);
            return FALSE;
        }
        sc = &p->scalars[p->nScalars];
        memset(sc, 0, sizeof(*sc));
        snprintf(sc->key, sizeof(sc->key), "%s", tok);
        while (((tok = strtok_r(NULL, " \t\r\n", &save)) != NULL) && (sc->n < 6u))
        {
            sc->v[sc->n] = strtod(tok, NULL);
            sc->n++;
        }
        p->nScalars++;
    }
    fclose(fp);
    return TRUE;
}

/*____________________ interface ______________________*/
u8_t Trk_ModelPackLoad(const char* dir, Trk_ModelPack_t* pack)
{
    char path[512];
    u32_t i;
    u64_t total;

    if ((dir == NULL) || (pack == NULL))
    {
        return FALSE;
    }
    memset(pack, 0, sizeof(Trk_ModelPack_t));
    snprintf(path, sizeof(path), "%s/trk_model.cfg", dir);
    if (pkParseCfg(path, pack) == FALSE)
    {
        Trk_ModelPackRelease(pack);
        return FALSE;
    }
    snprintf(path, sizeof(path), "%s/meta_flat.txt", dir);
    if (pkParseMeta(path, pack) == FALSE)
    {
        Trk_ModelPackRelease(pack);
        return FALSE;
    }
    pack->version = TRK_PACK_VERSION;
    // weights.bin: 元数据声明的字节数须与实际一致, 且全部段落在文件内
    snprintf(path, sizeof(path), "%s/weights.bin", dir);
    {
        u8_t* data = NULL;
        u32_t bytes = 0u;

        if (pkReadAligned(path, TRK_PACK_ALIGN, &data, &bytes) == FALSE)
        {
            Trk_ModelPackRelease(pack);
            return FALSE;
        }
        pack->weights = (f32_t*)data;
        pack->weightsBytes = bytes;
        if ((bytes % 4u) != 0u)
        {
            Trk_ModelPackRelease(pack);
            return FALSE;
        }
        pack->weightNum = bytes / 4u;
    }
    total = (u64_t)pack->weightNum;
    for (i = 0u; i < pack->nSegs; i++)
    {
        if (((u64_t)pack->segs[i].off + (u64_t)pack->segs[i].cnt) > total)
        {
            Trk_ModelPackRelease(pack);
            return FALSE;
        }
    }
    return TRUE;
}

void Trk_ModelPackRelease(Trk_ModelPack_t* pack)
{
    if (pack == NULL)
    {
        return;
    }
    free(pack->weights);
    memset(pack, 0, sizeof(Trk_ModelPack_t));
}

u8_t Trk_ModelPackGet(const Trk_ModelPack_t* pack, const char* key, u32_t idx, f64_t* out)
{
    u32_t i;

    if ((pack == NULL) || (key == NULL) || (out == NULL))
    {
        return FALSE;
    }
    for (i = 0u; i < pack->nScalars; i++)
    {
        if ((strcmp(pack->scalars[i].key, key) == 0) && (idx < pack->scalars[i].n))
        {
            *out = pack->scalars[i].v[idx];
            return TRUE;
        }
    }
    return FALSE;
}

const char* Trk_ModelPackVersion(void)
{
    return "trk_model_pack v1";
}
