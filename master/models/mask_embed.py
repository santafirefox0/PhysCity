"""Mask-only embedding used by the transformer backbone."""

import torch
import torch.nn as nn


class SequenceTokenizer(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.norm = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)

    def forward(self, x):
        query = self.query.expand(x.shape[0], -1, -1)
        x = self.norm(x)
        out, _ = self.attn(query, x, x, need_weights=False)
        return out[:, 0]


class UnifiedPrompt(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        heads = 4 if hidden % 4 == 0 else 1

        self.mask_token_proj = nn.Linear(1, hidden)
        self.mask_spatial_encoder = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.mask_spatial_tokenizer = SequenceTokenizer(hidden, heads)

    def _patch_mask(self, mask, token_grid, data_type):
        data_type = str(data_type).lower()
        b = mask.shape[0]

        if data_type == "grid":
            tp, hp, wp = token_grid
            _, t, _, h, w = mask.shape
            pt = t // tp
            ph = h // hp
            pw = w // wp
            mask = mask.float().amax(dim=2)
            mask = mask.reshape(b, tp, pt, hp, ph, wp, pw)
            mask = mask.amax(dim=(2, 4, 6))
            return mask.reshape(b, tp, hp * wp, 1)

        if data_type == "region":
            tp, rp = token_grid
            _, t, _, n = mask.shape
            pt = t // tp
            pr = n // rp
            mask = mask.float().amax(dim=2)
            mask = mask.reshape(b, tp, pt, rp, pr)
            mask = mask.amax(dim=(2, 4))
            return mask.unsqueeze(-1)

        tp, n = token_grid
        _, t, _, _ = mask.shape
        pt = t // tp
        mask = mask.float().amax(dim=2)
        mask = mask.reshape(b, tp, pt, n)
        mask = mask.amax(dim=2)
        return mask.unsqueeze(-1)

    def forward(self, mask, token_grid, data_type):
        mask_tokens = self._patch_mask(mask, token_grid, data_type)
        b, tp, spatial_tokens, _ = mask_tokens.shape
        mask_tokens = self.mask_token_proj(mask_tokens)
        mask_tokens = mask_tokens.reshape(b * tp, spatial_tokens, -1)
        prompt, _ = self.mask_spatial_encoder(
            mask_tokens,
            mask_tokens,
            mask_tokens,
            need_weights=False,
        )
        return self.mask_spatial_tokenizer(prompt).reshape(b, tp, -1)
