import math, torch
import torch.nn as nn
import torch.nn.functional as F

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.SiLU(), nn.Linear(dim*4, dim))
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        emb = t.float()[:, None] * freqs[None]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)

class GridPatchEmbedding(nn.Module):
    def __init__(self, in_ch, hidden, ps=2, pt=2):
        super().__init__()
        self.ps, self.pt = ps, pt
        self.proj = nn.Conv3d(in_ch, hidden, kernel_size=(pt, ps, ps), stride=(pt, ps, ps))

    def forward(self, x):
        # B,T,C,H,W -> B,C,T,H,W
        x = x.permute(0, 2, 1, 3, 4)
        y = self.proj(x)
        return y.flatten(2).transpose(1, 2)

class ST3DPatchEmbedding(GridPatchEmbedding):
    pass

class GraphEmbedding(nn.Module):
    def __init__(self, in_ch, hidden, pt=2):
        super().__init__()
        self.pt = pt
        self.proj = nn.Conv2d(in_ch, hidden, kernel_size=(pt, 1), stride=(pt, 1))

    def forward(self, x):
        # B,T,C,N -> B,C,T,N
        x = x.permute(0, 2, 1, 3)
        y = self.proj(x)
        return y.flatten(2).transpose(1, 2)

class RegionPatchEmbedding(nn.Module):
    def __init__(self, in_ch, hidden, ps=5, pt=2):
        super().__init__()
        self.ps, self.pt = ps, pt
        self.proj = nn.Conv2d(in_ch, hidden, kernel_size=(pt, ps), stride=(pt, ps))

    def forward(self, x):
        # B,T,C,R -> B,C,T,R
        x = x.permute(0, 2, 1, 3)
        y = self.proj(x)
        return y.flatten(2).transpose(1, 2)

class RegionPatchDecoder(nn.Module):
    def __init__(self, hidden, out_ch, ps=5, pt=2):
        super().__init__()
        self.ps, self.pt = ps, pt
        self.proj = nn.ConvTranspose2d(
            hidden,
            out_ch,
            kernel_size=(pt, ps),
            stride=(pt, ps),
        )

    def forward(self, tokens, batch_size, hidden, token_grid, target_t, target_r):
        tp, rp = token_grid
        h = tokens.transpose(1, 2).contiguous().reshape(batch_size, hidden, tp, rp)
        y = self.proj(h)
        y = y[:, :, :target_t, :target_r]
        return y.permute(0, 2, 1, 3).contiguous()

class GCNEmbedding(nn.Module):
    def __init__(self, in_ch, hidden):
        super().__init__()
        self.lin = nn.Linear(in_ch, hidden)

    def forward(self, x, adj):
        # x: B,T,C,N -> B,T,N,C
        x = x.permute(0, 1, 3, 2)

        h = self.lin(x)

        if adj.dim() == 2:
            h = torch.einsum("nm,btmd->btnd", adj, h)
        else:
            h = torch.einsum("bnm,btmd->btnd", adj, h)

        # B,T,N,D -> B,T,D,N
        return h.permute(0, 1, 3, 2)
