import torch
import torch.nn as nn
import torch.nn.functional as F


class AverageNeighborFFTFeatures(nn.Module):
    def __init__(self, data_type, freq_keep=None, graph_hops=1):
        super().__init__()
        self.data_type = data_type
        self.freq_keep = None if freq_keep is None or int(freq_keep) <= 0 else int(freq_keep)
        self.graph_hops = max(0, int(graph_hops))
        if data_type not in {"grid", "graph", "region"}:
            raise ValueError(f"Unknown data_type: {data_type}")

    @staticmethod
    def _known_mask(mask, x):
        if mask is None:
            return torch.ones_like(x)
        known = ~mask.bool()
        if known.shape[2] == 1 and x.shape[2] != 1:
            known = known.expand(-1, -1, x.shape[2], *([-1] * (x.dim() - 3)))
        return known.to(dtype=x.dtype)

    @staticmethod
    def _graph_average(x, adj):
        if adj is None or adj.numel() == 0:
            return x
        if adj.dim() == 2:
            denom = adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            adj_norm = adj / denom
            return torch.einsum("nm,btcm->btcn", adj_norm, x)
        denom = adj.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        adj_norm = adj / denom
        return torch.einsum("bnm,btcm->btcn", adj_norm, x)

    def spatial_average(self, x, adj=None):
        if self.data_type == "grid":
            return F.avg_pool3d(
                x.permute(0, 2, 1, 3, 4),
                kernel_size=(1, 3, 3),
                stride=1,
                padding=(0, 1, 1),
                count_include_pad=False,
            ).permute(0, 2, 1, 3, 4)

        if self.data_type == "region":
            return x

        states = [x]
        x_prop = x
        for _ in range(self.graph_hops):
            x_prop = self._graph_average(x_prop, adj)
            states.append(x_prop)
        return torch.stack(states, dim=0).mean(dim=0)

    def pool_frequency_bands(self, spectrum):
        if self.freq_keep is None or self.freq_keep >= spectrum.shape[1]:
            return spectrum

        bands = []
        edges = torch.linspace(
            0,
            spectrum.shape[1],
            self.freq_keep + 1,
            device=spectrum.device,
        ).round().long()
        for idx in range(self.freq_keep):
            start = int(edges[idx].item())
            end = int(edges[idx + 1].item())
            if end <= start:
                end = min(start + 1, spectrum.shape[1])
            bands.append(spectrum[:, start:end].mean(dim=1))
        return torch.stack(bands, dim=1)

    def forward(self, x, adj=None, mask=None):
        x_avg = self.spatial_average(x, adj)
        known = self._known_mask(mask, x_avg)
        denom = known.sum(dim=1, keepdim=True).clamp_min(1.0)
        spectrum = torch.fft.rfft((x_avg * known).float(), dim=1) / denom.float()
        spectrum = self.pool_frequency_bands(spectrum)
        return torch.cat([spectrum.real, spectrum.imag], dim=2).to(dtype=x.dtype)
