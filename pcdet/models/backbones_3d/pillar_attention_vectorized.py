"""Vectorized batch PillarAttention for the transform backbone."""
import torch
import torch.nn as nn


class PillarAttentionVectorized(nn.Module):
    def __init__(self, model_cfg, input_channels, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_point_features = model_cfg.get('ATTN_CHANNELS', input_channels)
        self.attn_channels = self.num_point_features
        self.pre_mlp = nn.Linear(input_channels, self.attn_channels) if input_channels != self.attn_channels else nn.Identity()
        self.attn = nn.MultiheadAttention(
            self.attn_channels, model_cfg.NUM_HEADS,
            dropout=model_cfg.get('DROPOUT', 0.0), batch_first=True)
        hidden = model_cfg.get('FFN_CHANNELS', self.attn_channels * 2)
        self.norm1 = nn.LayerNorm(self.attn_channels)
        self.ffn = nn.Sequential(nn.Linear(self.attn_channels, hidden), nn.GELU(),
                                 nn.Linear(hidden, self.attn_channels))
        self.norm2 = nn.LayerNorm(self.attn_channels)

    def forward(self, batch_dict):
        """
        Vectorized pillar attention: padded batch attention without sample loops or scalar extraction.
        """
        features = batch_dict['pillar_features']
        coords = batch_dict['voxel_coords']
        if features.numel() == 0:
            return batch_dict
        batch_size = int(batch_dict['batch_size'])
        order = torch.argsort(coords[:, 0])
        sorted_coords = coords[order]
        sorted_features = features[order]
        counts = torch.bincount(sorted_coords[:, 0].long(), minlength=batch_size)
        max_count = int(counts.max().detach().cpu())
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        slots = torch.arange(max_count, device=features.device).view(1, -1)
        valid = slots < counts.to(features.device).view(-1, 1)
        gather = offsets[:-1].to(features.device).view(-1, 1) + slots
        gather = gather.clamp(max=max(sorted_features.shape[0] - 1, 0))
        padded = sorted_features[gather]
        x = self.pre_mlp(padded)
        # 空样本(0 pillar)整行被 pad, softmax 全 -inf 会出 NaN 并经反向污染梯度;
        # 给这类样本放开第 0 个 slot 作占位, 其输出稍后被 valid 丢弃, 不影响真实 pillar
        attn_mask = ~valid
        attn_mask[attn_mask.all(dim=1), 0] = False
        x = self.norm1(x + self.attn(x, x, x, key_padding_mask=attn_mask)[0])
        x = self.norm2(x + self.ffn(x))
        restored = x[valid]
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        batch_dict['pillar_features'] = restored[inverse]
        return batch_dict
