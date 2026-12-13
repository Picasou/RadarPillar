#include "trk_model_pack.h"
#include <stdio.h>

int main(int argc, char **argv)
{
    Trk_ModelPack_t pack = {0};
    u8_t ok;

    if (argc != 2)
    {
        return 2;
    }
    ok = Trk_ModelPackLoad(argv[1], &pack);
    if (ok && !Trk_ModelPackLoad(argv[1], &pack))
    {
        return 1;
    }
    printf("load=%u ops=%u layers=%u segs=%u\n", ok, pack.nOps, pack.nLayers, pack.nSegs);
    Trk_ModelPackRelease(&pack);
    Trk_ModelPackRelease(&pack);
    return ok ? 0 : 1;
}
