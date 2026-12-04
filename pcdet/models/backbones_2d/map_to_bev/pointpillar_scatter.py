import torch
import torch.nn as nn


class PointPillarScatter(nn.Module):
    def __init__(self, model_cfg, grid_size, **kwargs):
        super().__init__()

        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES
        self.nx, self.ny, self.nz = grid_size
        assert self.nz == 1

    def forward(self, batch_dict, **kwargs):
        pillar_features, coords = batch_dict['pillar_features'], batch_dict['voxel_coords']
        batch_spatial_features = []
        # 空批次守卫: 整帧无回波(如 MSR_548_1027 testing 有 48 帧空 POINTS) → 0 pillar,
        # 空张量上 coords[:, 0].max() 会 RuntimeError; 直接输出全零 BEV 特征, 该帧合理无检出
        if pillar_features.numel() == 0:
            batch_size = batch_dict.get('batch_size', 1)
            batch_dict['spatial_features'] = torch.zeros(
                batch_size, self.num_bev_features * self.nz, self.ny, self.nx,
                dtype=pillar_features.dtype, device=pillar_features.device)
            return batch_dict
        batch_size = batch_dict.get('batch_size')
        if batch_size is None:
            batch_size = coords[:, 0].max().int().item() + 1
        for batch_idx in range(batch_size):
            spatial_feature = torch.zeros(
                self.num_bev_features,
                self.nz * self.nx * self.ny,
                dtype=pillar_features.dtype,
                device=pillar_features.device)

            batch_mask = coords[:, 0] == batch_idx
            this_coords = coords[batch_mask, :]
            indices = this_coords[:, 1] + this_coords[:, 2] * self.nx + this_coords[:, 3]
            indices = indices.type(torch.long)
            pillars = pillar_features[batch_mask, :]
            pillars = pillars.t()
            spatial_feature[:, indices] = pillars
            batch_spatial_features.append(spatial_feature)

        batch_spatial_features = torch.stack(batch_spatial_features, 0)
        batch_spatial_features = batch_spatial_features.view(batch_size, self.num_bev_features * self.nz, self.ny, self.nx)
        batch_dict['spatial_features'] = batch_spatial_features
        return batch_dict
