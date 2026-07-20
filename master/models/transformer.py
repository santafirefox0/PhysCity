import torch
import torch.nn as nn


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, mlp_ratio=4.0):
        super().__init__()
        mlp_hidden = int(hidden * mlp_ratio)
        self.temporal_norm = nn.LayerNorm(hidden)
        self.temporal_attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.temporal_fc = nn.Linear(hidden, hidden)

        self.norm1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden * 2))

    def _modulate(self, x, cond):
        scale, shift = self.ada(cond).chunk(2, dim=-1)
        return x * (1 + scale[:, None]) + shift[:, None]

    def forward(
        self,
        x,
        temb,
        token_shape,
        pms,
    ):
        b, _, d = x.shape
        tp, spatial_tokens = token_shape

        x_t = x.reshape(b, tp, spatial_tokens, d)
        x_t = x_t.permute(0, 2, 1, 3).reshape(b * spatial_tokens, tp, d)
        temporal_cond = temb[:, None, :].expand(b, spatial_tokens, d).reshape(b * spatial_tokens, d)
        h = self.temporal_norm(x_t)
        h = self._modulate(h, temporal_cond)
        h, _ = self.temporal_attn(h, h, h, need_weights=False)
        x_t = x_t + self.temporal_fc(h)

        x = x_t.reshape(b, spatial_tokens, tp, d).permute(0, 2, 1, 3)
        x_s = x.reshape(b * tp, spatial_tokens, d)
        x_s_input = torch.cat([pms.reshape(b * tp, 1, d), x_s], dim=1)

        spatial_cond = temb[:, None, :].expand(b, tp, d).reshape(b * tp, d)
        h = self.norm1(x_s_input)
        h = self._modulate(h, spatial_cond)
        h, _ = self.attn(h, h, h, need_weights=False)
        h = h[:, 1:]
        x_s = x_s + h

        x = x_s.reshape(b, tp, spatial_tokens, d).reshape(b, tp * spatial_tokens, d)
        h = self.norm2(x)
        h = self._modulate(h, temb)
        x = x + self.mlp(h)
        return x
