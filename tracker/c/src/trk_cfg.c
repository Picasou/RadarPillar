#include "trk_internal.h"
#include <stdlib.h>

// 配置: 默认值 + ini 解析 (key = value, # 注释)

/*____________________ function _____________________*/
// 去字符串首尾空白 (含 \r\n), 原地改写
static void cfgTrim(char* s, char** head)
{
    char* e;

    while ((*s == ' ') || (*s == '\t') || (*s == '\r') || (*s == '\n'))
    {
        s++;
    }
    e = s + strlen(s);
    while ((e > s) && ((e[-1] == ' ') || (e[-1] == '\t') || (e[-1] == '\r') || (e[-1] == '\n')))
    {
        e--;
        *e = '\0';
    }
    *head = s;
}

// 解析一行 key/value; 未知键返回 FALSE
static u8_t cfgParseLine(Trk_Cfg_t* c, const char* key, char* val)
{
    if (strcmp(key, "source") == 0)
    {
        c->source = (u8_t)((strcmp(val, "online") == 0) ? TRK_SOURCE_ONLINE : TRK_SOURCE_REPLAY);
    }
    else if (strcmp(key, "input.path") == 0)
    {
        snprintf(c->inputPath, TRK_PATH_MAX, "%s", val);
    }
    else if (strcmp(key, "model.backend") == 0)
    {
        if (strcmp(val, "native") == 0) { c->modelBackend = TRK_MODEL_NATIVE; }
        else if (strcmp(val, "onnx") == 0) { c->modelBackend = TRK_MODEL_ONNX; }
        else if (strcmp(val, "vart") == 0) { c->modelBackend = TRK_MODEL_VART; }
        else if (strcmp(val, "trt") == 0) { c->modelBackend = TRK_MODEL_TRT; }
        else { return FALSE; }
    }
    else if (strcmp(key, "model.dir") == 0)
    {
        snprintf(c->modelDir, TRK_PATH_MAX, "%s", val);
    }
    else if (strcmp(key, "model.path") == 0)
    {
        snprintf(c->modelPath, TRK_PATH_MAX, "%s", val);
    }
    else if (strcmp(key, "model.branches") == 0)
    {
        // 逗号分隔的分支包目录名; 相对名相对 model.dir, 绝对路径原样使用
        char* save = NULL;
        char* tok = strtok_r(val, ",", &save);
        u32_t n = 0u;

        while ((tok != NULL) && (n < TRK_CFG_MAX_BRANCH))
        {
            while ((*tok == ' ') || (*tok == '\t'))
            {
                tok++;
            }
            if (*tok == '\0')
            {
                break;
            }
            if ((tok[0] == '/') || (strstr(tok, ":/") != NULL))
            {
                snprintf(c->branchDir[n], TRK_PATH_MAX, "%s", tok);
            }
            else
            {
                snprintf(c->branchDir[n], TRK_PATH_MAX, "%s/%s", c->modelDir, tok);
            }
            n++;
            tok = strtok_r(NULL, ",", &save);
        }
        c->branchNum = (u8_t)n;
    }
    else if (strcmp(key, "inference.score_thres") == 0)
    {
        c->scoreThres = (f32_t)strtod(val, NULL);
    }
    else if (strcmp(key, "inference.nms_thres") == 0)
    {
        c->nmsThres = (f32_t)strtod(val, NULL);
    }
    else if (strcmp(key, "tracker.match_thresh") == 0)
    {
        c->matchThresh = (f32_t)strtod(val, NULL);
    }
    else if (strcmp(key, "tracker.filter_type") == 0)
    {
        c->filterType = (u8_t)atoi(val);
    }
    else if (strcmp(key, "tracker.max_trks") == 0)
    {
        c->maxTrks = (u16_t)atoi(val);
    }
    else if (strcmp(key, "tracker.point_cloud_range") == 0)
    {
        char* save = NULL;
        char* tok = strtok_r(val, ",", &save);
        u32_t i;

        for (i = 0u; (i < 6u) && (tok != NULL); i++)
        {
            c->pointCloudRange[i] = (f32_t)strtod(tok, NULL);
            tok = strtok_r(NULL, ",", &save);
        }
    }
    else if (strcmp(key, "platform.core_num") == 0)
    {
        c->coreNum = (u16_t)atoi(val);
    }
    else if (strcmp(key, "platform.core_mask") == 0)
    {
        c->coreMask = (u16_t)strtoul(val, NULL, 0);
    }
    else if (strcmp(key, "output.enable") == 0)
    {
        c->outputEnable = (u8_t)atoi(val);
    }
    else if (strcmp(key, "output.suffix") == 0)
    {
        snprintf(c->outputSuffix, sizeof(c->outputSuffix), "%s", val);
    }
    else if (strcmp(key, "log.enable") == 0)
    {
        c->logEnable = (u8_t)atoi(val);
    }
    else
    {
        return FALSE;
    }
    return TRUE;
}

/*____________________ interface ______________________*/
void Trk_CfgDefault(Trk_Cfg_t* cfg)
{
    if (cfg == NULL)
    {
        return;
    }
    memset(cfg, 0, sizeof(Trk_Cfg_t));
    cfg->source = TRK_SOURCE_REPLAY;
    cfg->modelBackend = TRK_MODEL_NATIVE;
    cfg->scoreThres = 0.1f;
    cfg->nmsThres = 0.2f;
    cfg->matchThresh = 2.0f;
    cfg->filterType = TRK_FILTER_KF;
    cfg->maxTrks = TRK_MAX_TRKS;
    cfg->pointCloudRange[0] = 0.f;
    cfg->pointCloudRange[1] = -20.f;
    cfg->pointCloudRange[2] = -10.f;
    cfg->pointCloudRange[3] = 200.f;
    cfg->pointCloudRange[4] = 20.f;
    cfg->pointCloudRange[5] = 10.f;
    cfg->coreNum = 1u;
    cfg->coreMask = 0u;   // 0 = 自动取低 coreNum 位
    cfg->outputEnable = 1u;
    memcpy(cfg->outputSuffix, "00002", 6u);
    cfg->logEnable = 0u;
}

u8_t Trk_CfgLoad(const char* path, Trk_Cfg_t* cfg)
{
    FILE* fp;
    char line[512];
    u32_t nUnknown = 0u;

    if ((path == NULL) || (cfg == NULL))
    {
        return FALSE;
    }
    Trk_CfgDefault(cfg);
    fp = fopen(path, "r");
    if (fp == NULL)
    {
        return FALSE;
    }
    while (fgets(line, sizeof(line), fp) != NULL)
    {
        char* hash = strchr(line, '#');
        char* eq;
        char* key;
        char* val;

        if (hash != NULL)
        {
            *hash = '\0';
        }
        eq = strchr(line, '=');
        if (eq == NULL)
        {
            continue;
        }
        *eq = '\0';
        cfgTrim(line, &key);
        cfgTrim(eq + 1, &val);
        if ((*key == '\0') || (*val == '\0'))
        {
            continue;
        }
        if (cfgParseLine(cfg, key, val) == FALSE)
        {
            nUnknown++;
        }
    }
    fclose(fp);
    if (nUnknown != 0u)
    {
        Trk_Log(TRK_LOG_INFO, "cfg: %u 个未知键已忽略", nUnknown);
    }
    return TRUE;
}
