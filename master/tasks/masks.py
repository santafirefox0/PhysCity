import torch


TASKS = {
    "pred": "forward prediction",
    "back": "backward prediction",
    "interp": "temporal interpolation",
    "extra": "spatial extrapolation",
    "impute": "ST imputation",
}

def make_mask(shape, task, input_len=None, horizon=None, missing_ratio=0.5, device=None):
    # shape uses BTCHW for grid and BTCN for graph.
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    T = shape[1]
    if input_len is None:
        input_len = T // 2
    if horizon is None:
        horizon = max(1, T - input_len)

    if task == "forward prediction":
        mask[:, input_len:] = True
    elif task == "backward prediction":
        mask[:, :horizon] = True
    elif task == "temporal interpolation":
        mask[:, 1::2] = True
    elif task == "spatial extrapolation":
        if len(shape) == 5:  # B,T,C,H,W
            H, W = shape[3], shape[4]
            rows = torch.arange(H, device=device).view(H, 1)
            cols = torch.arange(W, device=device).view(1, W)
            spatial_mask = (rows + cols) % 2 == 0
            mask |= spatial_mask.view(1, 1, 1, H, W)
        elif len(shape) == 4:  # B,T,C,N
            N = shape[3]
            node_mask = torch.zeros(N, dtype=torch.bool, device=device)
            node_mask[::2] = True
            mask |= node_mask.view(1, 1, 1, N)
        else:
            raise ValueError(f"Unsupported spatial mask shape: {shape}")
    elif task == "ST imputation":
        mask = torch.rand(shape, device=device) < missing_ratio
    else:
        raise ValueError(f"Unknown task {task}")
    return mask
