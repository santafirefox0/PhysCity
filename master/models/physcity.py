import torch
import torch.nn as nn
import torch.nn.functional as F
from .embeddings import (
    GCNEmbedding,
    GraphEmbedding,
    GridPatchEmbedding,
    RegionPatchDecoder,
    RegionPatchEmbedding,
    TimeEmbedding,
)
from .mask_embed import UnifiedPrompt
from .stfft import AverageNeighborFFTFeatures
from .transformer import DiTBlock


def _as_bool(value):
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _operator_ablation(value):
    if value is None:
        return "none"
    value = str(value).lower().replace("-", "_").strip()
    if value in {"", "0", "false", "no", "off", "none"}:
        return "none"
    allowed = {
        "temporal",
        "first_order_spatial",
        "second_order_spatial",
        "nonlocal",
    }
    if value not in allowed:
        raise ValueError(
            f"Unknown OperatorAblation value: {value}. "
            f"Expected one of: {sorted(allowed)}"
        )
    return value


class PhysCity(nn.Module):
    def __init__(
        self,
        in_channels=1,
        hidden_size=256,
        depth=4,
        heads=4,
        mlp_ratio=4.0,
        operator=False,
        operator_type="PAT",
        operator_ablation=None,
        fft=False,
        fft_type="SAM-FT",
        stfft_freqs=0,
        stfft_hops=2,
        physical_modulation=False,
    ):
        super().__init__()
        self.hidden = hidden_size
        self.use_operator = operator
        self.operator_type = str(operator_type).lower()
        if self.operator_type != "pat":
            raise ValueError(f"Only OperatorType=PAT is supported, got {operator_type}")
        self.operator_ablation = _operator_ablation(operator_ablation)
        self.use_fft = _as_bool(fft)
        self.fft_type = str(fft_type).lower()
        if self.fft_type != "sam-ft":
            raise ValueError(f"Only FFTType=SAM-FT is supported, got {fft_type}")
        self.stfft_freqs = stfft_freqs
        self.stfft_hops = int(stfft_hops)
        self.use_physical_modulation = physical_modulation
        self.grid_embeds = nn.ModuleDict()
        self.grid_simple_fft_embeds = nn.ModuleDict()
        self.average_stfft_nopool_modules = nn.ModuleDict()
        self.graph_gcns = nn.ModuleDict()
        self.graph_embeds = nn.ModuleDict()
        self.graph_fft_lins = nn.ModuleDict()
        self.graph_simple_fft_gcns = nn.ModuleDict()
        self.graph_simple_fft_embeds = nn.ModuleDict()
        self.region_embeds = nn.ModuleDict()
        self.region_fft_embeds = nn.ModuleDict()
        self.physics_adapters = nn.ModuleDict()

        # 新增：输出恢复到原始空间的 decoder
        self.grid_decoders = nn.ModuleDict()
        self.graph_decoders = nn.ModuleDict()
        self.region_decoders = nn.ModuleDict()

        self.time_embed = TimeEmbedding(hidden_size)
        self.prompt = UnifiedPrompt(hidden_size)
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_size, heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.head = nn.Linear(hidden_size, hidden_size)

    def embed_time_condition(self, t):
        if isinstance(t, (tuple, list)):
            return sum(self.time_embed(item) for item in t)
        return self.time_embed(t)

    def operator_channels(self, in_channels, data_type):
        if not self.use_operator:
            return in_channels
        return self.operator_feature_channels(in_channels, data_type)

    @staticmethod
    def operator_basis_channels(in_channels, data_type):
        if data_type == "grid":
            return in_channels * 13
        if data_type == "region":
            return in_channels * 7
        return in_channels * 10

    @staticmethod
    def is_node_data(data_type):
        return data_type in {"graph", "region"}

    def operator_feature_channels(self, in_channels, data_type):
        return self.operator_basis_channels(in_channels, data_type)

    @staticmethod
    def fft_feature_channels(in_channels):
        return in_channels * 2

    def add_dataset_adapter(self, name, data_type, in_channels, spatial_patch, temporal_patch):
        data_type = str(data_type).lower()
        embed_in_channels = self.operator_channels(in_channels, data_type)
        if self.use_physical_modulation:
            cond_in_channels = self.operator_feature_channels(in_channels, data_type) * 2
            self.physics_adapters[name] = nn.Sequential(
                nn.LayerNorm(cond_in_channels),
                nn.Linear(cond_in_channels, self.hidden),
                nn.SiLU(),
                nn.Linear(self.hidden, self.hidden),
            )
            nn.init.constant_(self.physics_adapters[name][-1].weight, 0)
            nn.init.constant_(self.physics_adapters[name][-1].bias, 0)

        if data_type == "grid":
            self.grid_embeds[name] = GridPatchEmbedding(
                in_ch=embed_in_channels,
                hidden=self.hidden,
                ps=spatial_patch,
                pt=temporal_patch,
            )
            if self.use_operator and self.use_fft:
                self.average_stfft_nopool_modules[name] = AverageNeighborFFTFeatures(
                    data_type=data_type,
                    freq_keep=self.stfft_freqs,
                    graph_hops=self.stfft_hops,
                )
                self.grid_simple_fft_embeds[name] = GridPatchEmbedding(
                    in_ch=self.fft_feature_channels(in_channels),
                    hidden=self.hidden,
                    ps=spatial_patch,
                    pt=temporal_patch,
                )
            self.grid_decoders[name] = nn.ConvTranspose3d(
                self.hidden,
                in_channels,
                kernel_size=(temporal_patch, spatial_patch, spatial_patch),
                stride=(temporal_patch, spatial_patch, spatial_patch),
            )

        elif self.is_node_data(data_type):
            if data_type == "graph":
                self.graph_gcns[name] = GCNEmbedding(
                    in_ch=embed_in_channels,
                    hidden=self.hidden,
                )
                self.graph_embeds[name] = GraphEmbedding(
                    in_ch=self.hidden,
                    hidden=self.hidden,
                    pt=temporal_patch,
                )
            else:
                self.region_embeds[name] = RegionPatchEmbedding(
                    in_ch=embed_in_channels,
                    hidden=self.hidden,
                    ps=spatial_patch,
                    pt=temporal_patch,
                )
            if self.use_operator and self.use_fft:
                self.average_stfft_nopool_modules[name] = AverageNeighborFFTFeatures(
                    data_type=data_type,
                    freq_keep=self.stfft_freqs,
                    graph_hops=self.stfft_hops,
                )
                if data_type == "graph":
                    self.graph_simple_fft_gcns[name] = GCNEmbedding(
                        in_ch=self.fft_feature_channels(in_channels),
                        hidden=self.hidden,
                    )
                else:
                    self.graph_fft_lins[name] = nn.Linear(
                        self.fft_feature_channels(in_channels),
                        self.hidden,
                    )
                if data_type == "graph":
                    self.graph_simple_fft_embeds[name] = GraphEmbedding(
                        in_ch=self.hidden,
                        hidden=self.hidden,
                        pt=temporal_patch,
                    )
                else:
                    self.region_fft_embeds[name] = RegionPatchEmbedding(
                        in_ch=self.hidden,
                        hidden=self.hidden,
                        ps=spatial_patch,
                        pt=temporal_patch,
                    )
            self.graph_decoders[name] = nn.ConvTranspose2d(
                self.hidden,
                in_channels,
                kernel_size=(temporal_patch, 1),
                stride=(temporal_patch, 1),
            )
            if data_type == "region":
                self.region_decoders[name] = RegionPatchDecoder(
                    self.hidden,
                    in_channels,
                    ps=spatial_patch,
                    pt=temporal_patch,
                )
        else:
            raise ValueError(f"Unknown data_type: {data_type}")

    @staticmethod
    def _diff(x, dim):
        if x.shape[dim] <= 1:
            return torch.zeros_like(x)

        out = 0.5 * (torch.roll(x, shifts=-1, dims=dim) - torch.roll(x, shifts=1, dims=dim))

        first = [slice(None)] * x.dim()
        second = [slice(None)] * x.dim()
        first[dim] = 0
        second[dim] = 1
        out[tuple(first)] = x[tuple(second)] - x[tuple(first)]

        last = [slice(None)] * x.dim()
        prev = [slice(None)] * x.dim()
        last[dim] = -1
        prev[dim] = -2
        out[tuple(last)] = x[tuple(last)] - x[tuple(prev)]
        return out

    def grid_operator_features(self, x):
        dt = self._diff(x, 1)
        dtt = self._diff(dt, 1)
        dy = self._diff(x, 3)
        dx = self._diff(x, 4)
        dyy = self._diff(dy, 3)
        dxx = self._diff(dx, 4)
        dxy = self._diff(dx, 3)
        lap = dxx + dyy
        div = dx + dy
        curl = dx - dy
        mixed = self._diff(dt, 3) + self._diff(dt, 4)

        local_mean = F.avg_pool3d(
            x.permute(0, 2, 1, 3, 4),
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False,
        ).permute(0, 2, 1, 3, 4)
        nonlocal_op = x - local_mean

        if self.operator_ablation == "temporal":
            dt = torch.zeros_like(dt)
            dtt = torch.zeros_like(dtt)
        elif self.operator_ablation == "first_order_spatial":
            dy = torch.zeros_like(dy)
            dx = torch.zeros_like(dx)
            div = torch.zeros_like(div)
            curl = torch.zeros_like(curl)
        elif self.operator_ablation == "second_order_spatial":
            lap = torch.zeros_like(lap)
            dxx = torch.zeros_like(dxx)
            dyy = torch.zeros_like(dyy)
            dxy = torch.zeros_like(dxy)
        elif self.operator_ablation == "nonlocal":
            nonlocal_op = torch.zeros_like(nonlocal_op)

        return torch.cat(
            [x, dt, dtt, dy, dx, div, curl, lap, dxx, dyy, dxy, mixed, nonlocal_op],
            dim=2,
        )

    def graph_laplacian(self, x, adj):
        if adj is None or adj.numel() == 0:
            return torch.zeros_like(x)
        if adj.dim() == 2:
            neigh = torch.einsum("nm,btcm->btcn", adj, x)
        else:
            neigh = torch.einsum("bnm,btcm->btcn", adj, x)
        return neigh - x

    def graph_operator_features(self, x, adj):
        dt = self._diff(x, 1)
        dtt = self._diff(dt, 1)
        grad = self.graph_laplacian(x, adj)
        div = -grad
        curl = torch.zeros_like(x)
        lap = grad
        hessian = self.graph_laplacian(lap, adj)
        mixed = self.graph_laplacian(dt, adj)
        nonlocal_op = x - x.mean(dim=-1, keepdim=True)
        return torch.cat(
            [x, dt, dtt, grad, div, curl, lap, hessian, mixed, nonlocal_op],
            dim=2,
        )

    def region_operator_features(self, x):
        dt = self._diff(x, 1)
        dtt = self._diff(dt, 1)
        dr = self._diff(x, 3)
        drr = self._diff(dr, 3)
        mixed = self._diff(dt, 3)

        b, t, c, r = x.shape
        local_mean = F.avg_pool1d(
            x.reshape(b * t * c, 1, r),
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False,
        ).reshape(b, t, c, r)
        nonlocal_op = x - local_mean

        return torch.cat(
            [x, dt, dtt, dr, drr, mixed, nonlocal_op],
            dim=2,
        )

    def pad_fft_features_for_patch(self, features, dataset_name, data_type):
        if data_type == "grid":
            _, T, _, H, W = features.shape
            emb = self.grid_simple_fft_embeds[dataset_name]
            pad_t = self._pad_size(T, emb.pt)
            pad_h = self._pad_size(H, emb.ps)
            pad_w = self._pad_size(W, emb.ps)
            if pad_t or pad_h or pad_w:
                features = F.pad(features, (0, pad_w, 0, pad_h, 0, 0, 0, pad_t))
            return features

        _, T, _, _ = features.shape
        if data_type == "region":
            emb = self.region_fft_embeds[dataset_name]
            pad_t = self._pad_size(T, emb.pt)
            pad_n = self._pad_size(features.shape[-1], emb.ps)
            if pad_t or pad_n:
                features = F.pad(features, (0, pad_n, 0, 0, 0, pad_t))
            return features

        emb = self.graph_simple_fft_embeds[dataset_name]
        pad_t = self._pad_size(T, emb.pt)
        if pad_t:
            features = F.pad(features, (0, 0, 0, 0, 0, pad_t))
        return features

    def operator_features(self, x_cond, data_type, adj=None):
        if data_type == "grid":
            features = self.grid_operator_features(x_cond)
        elif data_type == "region":
            features = self.region_operator_features(x_cond)
        else:
            features = self.graph_operator_features(x_cond, adj)
        return features

    def apply_operator_features(self, x_cond, data_type, adj=None):
        if not self.use_operator:
            return x_cond
        return self.operator_features(x_cond, data_type, adj)

    def physical_condition(self, x_cond, dataset_name, data_type, adj=None):
        if not self.use_physical_modulation:
            return None
        features = self.operator_features(x_cond, data_type, adj)
        if data_type == "grid":
            pooled = features.mean(dim=(1, 3, 4))
            pooled_abs = features.abs().mean(dim=(1, 3, 4))
        else:
            pooled = features.mean(dim=(1, 3))
            pooled_abs = features.abs().mean(dim=(1, 3))
        return self.physics_adapters[dataset_name](torch.cat([pooled, pooled_abs], dim=-1))

    def patch_embed(self, x_cond, dataset_name, data_type, adj=None):
        x_cond = self.apply_operator_features(x_cond, data_type, adj)
        if data_type == "grid":
            return self.grid_embeds[dataset_name](x_cond)
        if data_type == "region":
            return self.region_embeds[dataset_name](x_cond)

        h = self.graph_gcns[dataset_name](x_cond, adj)
        return self.graph_embeds[dataset_name](h)

    def patch_embed_fft(self, x_cond, dataset_name, data_type, adj=None, mask=None, temporal_tokens=1):
        features = self.average_stfft_nopool_modules[dataset_name](
            x_cond,
            adj=adj,
            mask=mask,
        )
        features = self.pad_fft_features_for_patch(features, dataset_name, data_type)
        if data_type == "grid":
            return self.grid_simple_fft_embeds[dataset_name](features)
        if data_type == "region":
            h = self.graph_fft_lins[dataset_name](features.permute(0, 1, 3, 2))
            h = h.permute(0, 1, 3, 2)
            return self.region_fft_embeds[dataset_name](h)

        h = self.graph_simple_fft_gcns[dataset_name](features, adj)
        return self.graph_simple_fft_embeds[dataset_name](h)

    @staticmethod
    def append_token_group(tokens, extra_tokens, token_shape, current_spatial_tokens):
        b, _, d = tokens.shape
        tp, _ = token_shape
        if extra_tokens.shape[1] % tp != 0:
            pad_tokens = tp - extra_tokens.shape[1] % tp
            extra_tokens = F.pad(extra_tokens, (0, 0, 0, pad_tokens))
        extra_spatial_tokens = extra_tokens.shape[1] // tp
        tokens = tokens.reshape(b, tp, current_spatial_tokens, d)
        extra_tokens = extra_tokens.reshape(b, tp, extra_spatial_tokens, d)
        tokens = torch.cat([tokens, extra_tokens], dim=2)
        current_spatial_tokens += extra_spatial_tokens
        return tokens.reshape(b, tp * current_spatial_tokens, d), current_spatial_tokens, extra_spatial_tokens

    @staticmethod
    def first_token_group(tokens, token_shape, current_spatial_tokens):
        tp, spatial_tokens = token_shape
        if current_spatial_tokens == spatial_tokens:
            return tokens
        b, _, d = tokens.shape
        tokens = tokens.reshape(b, tp, current_spatial_tokens, d)
        return tokens[:, :, :spatial_tokens].reshape(b, tp * spatial_tokens, d)

    @staticmethod
    def _pad_size(size, patch):
        return (patch - size % patch) % patch

    def pad_for_patch(self, x_cond, task_mask, dataset_name, data_type):
        if data_type == "grid":
            _, T, _, H, W = x_cond.shape
            emb = self.grid_embeds[dataset_name]
            pt, ps = emb.pt, emb.ps
            pad_t = self._pad_size(T, pt)
            pad_h = self._pad_size(H, ps)
            pad_w = self._pad_size(W, ps)

            if pad_t or pad_h or pad_w:
                pad = (0, pad_w, 0, pad_h, 0, 0, 0, pad_t)
                x_cond = F.pad(x_cond, pad)
                task_mask = F.pad(task_mask, pad)

            return x_cond, task_mask, (
                (T + pad_t) // pt,
                (H + pad_h) // ps,
                (W + pad_w) // ps,
            )

        _, T, _, N = x_cond.shape
        if data_type == "region":
            emb = self.region_embeds[dataset_name]
            pt, ps = emb.pt, emb.ps
            pad_t = self._pad_size(T, pt)
            pad_n = self._pad_size(N, ps)

            if pad_t or pad_n:
                pad = (0, pad_n, 0, 0, 0, pad_t)
                x_cond = F.pad(x_cond, pad)
                task_mask = F.pad(task_mask, pad)

            return x_cond, task_mask, ((T + pad_t) // pt, (N + pad_n) // ps)

        emb = self.graph_embeds[dataset_name]
        pt = emb.pt
        pad_t = self._pad_size(T, pt)

        if pad_t:
            pad = (0, 0, 0, 0, 0, pad_t)
            x_cond = F.pad(x_cond, pad)
            task_mask = F.pad(task_mask, pad)

        return x_cond, task_mask, ((T + pad_t) // pt, N)

    def block_token_shape(self, token_grid, data_type):
        if data_type == "grid":
            tp, hp, wp = token_grid
            return (tp, hp * wp)
        return token_grid

    def forward(self, x_t, x0, value_mask, task_mask, t, dataset_name, data_type="grid", adj=None):
        data_type = str(data_type).lower()
        x_cond = torch.where(value_mask, x_t, x0)
        x_cond, padded_task_mask, token_grid = self.pad_for_patch(
            x_cond,
            task_mask,
            dataset_name,
            data_type,
        )
        tokens = self.patch_embed(
            x_cond,
            dataset_name,
            data_type,
            adj,
        )
        phy_cond = self.physical_condition(
            x_cond,
            dataset_name,
            data_type,
            adj,
        )

        raw_token_shape = self.block_token_shape(token_grid, data_type)
        token_shape = raw_token_shape
        mask_prompt = self.prompt(padded_task_mask, token_grid, data_type)
        current_spatial_tokens = raw_token_shape[1]
        if self.use_operator and self.use_fft:
            fft_tokens = self.patch_embed_fft(
                x_cond,
                dataset_name,
                data_type,
                adj,
                mask=padded_task_mask,
                temporal_tokens=raw_token_shape[0],
            )
            tokens, current_spatial_tokens, _ = self.append_token_group(
                tokens,
                fft_tokens,
                raw_token_shape,
                current_spatial_tokens,
            )
        if current_spatial_tokens != raw_token_shape[1]:
            token_shape = (raw_token_shape[0], current_spatial_tokens)

        temb = self.embed_time_condition(t)
        if phy_cond is not None:
            temb = temb + phy_cond
        for blk in self.blocks:
            tokens = blk(
                tokens,
                temb,
                token_shape=token_shape,
                pms=mask_prompt,
            )
        tokens = self.head(tokens)  # [B, Ntokens, hidden]
        tokens = self.first_token_group(tokens, raw_token_shape, current_spatial_tokens)
        return self.decode_tokens(tokens, x0, dataset_name, data_type, token_grid)

    def decode_tokens(self, tokens, x0, dataset_name, data_type, token_grid):
        """
        tokens: [B, Ntokens, hidden]
        x0:
          grid  -> [B, T, C, H, W]
          graph -> [B, T, C, N]
        return:
          same shape as x0
        """
        B = x0.shape[0]

        if data_type == "grid":
            T, C, H, W = x0.shape[1], x0.shape[2], x0.shape[3], x0.shape[4]
            Tp, Hp, Wp = token_grid

            h = tokens.transpose(1, 2).contiguous().reshape(B, self.hidden, Tp, Hp, Wp)
            y = self.grid_decoders[dataset_name](h)  # [B, C, T, H, W]
            y = y[:, :, :T, :H, :W]
            y = y.permute(0, 2, 1, 3, 4).contiguous()  # [B, T, C, H, W]
            return y

        elif data_type == "region":
            T, N = x0.shape[1], x0.shape[3]
            return self.region_decoders[dataset_name](
                tokens,
                batch_size=B,
                hidden=self.hidden,
                token_grid=token_grid,
                target_t=T,
                target_r=N,
            )

        elif data_type == "graph":
            T, C, N = x0.shape[1], x0.shape[2], x0.shape[3]
            Tp, _ = token_grid

            h = tokens.transpose(1, 2).contiguous().reshape(B, self.hidden, Tp, N)
            y = self.graph_decoders[dataset_name](h)  # [B, C, T, N]
            y = y[:, :, :T, :N]
            y = y.permute(0, 2, 1, 3).contiguous()  # [B, T, C, N]
            return y

        else:
            raise ValueError(f"Unknown data_type: {data_type}")
