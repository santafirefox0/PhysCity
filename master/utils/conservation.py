import torch


def conservation_enabled(model_cfg):
    return bool(model_cfg.get("Conservation", model_cfg.get("conservation", False)))


def _context_text(dataset_name=None, task=None):
    parts = []
    if dataset_name is not None:
        parts.append(f"dataset={dataset_name}")
    if task is not None:
        parts.append(f"task={task}")
    return f" ({', '.join(parts)})" if parts else ""


def conservation_project(x_raw, data_type):
    # context = _context_text(dataset_name=dataset_name, task=task)
    if data_type != "grid" or x_raw.dim() != 5 or x_raw.shape[2] != 2:
        return x_raw

    in_mass = x_raw[:, :, 0:1].sum(dim=(-1, -2), keepdim=True)
    out_mass = x_raw[:, :, 1:2].sum(dim=(-1, -2), keepdim=True)
    correction = (out_mass - in_mass) / (2 * x_raw.shape[-2] * x_raw.shape[-1])

    x_proj = x_raw.clone()
    x_proj[:, :, 0:1] = x_proj[:, :, 0:1] + correction
    x_proj[:, :, 1:2] = x_proj[:, :, 1:2] - correction
    return x_proj


def projected_conservation_rmse(
    x_pred_raw,
    x_true_raw,
    data_type,
    task_mask=None,
    eps=1e-12,
    dataset_name=None,
    task=None,
):
    if data_type != "grid" or x_pred_raw.dim() != 5 or x_pred_raw.shape[2] != 2:
        return x_pred_raw.new_tensor(0.0)

    x_proj = conservation_project(x_pred_raw, data_type)
    diff = x_proj - x_true_raw
    if task_mask is not None:
        diff = diff[task_mask.expand_as(diff).bool()]
    return torch.sqrt((diff ** 2).mean() + eps)
