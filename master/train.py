import argparse
import math
import os
import random
import time
import yaml
import torch
import numpy as np
import torch.distributed as dist
from datetime import datetime

from utils.dist import (
    init_distributed,
    is_dist,
    is_main_process,
    MetricLogger,
    broadcast_bool,
)
from utils.conservation import conservation_enabled, projected_conservation_rmse
from utils.logger import mark_log_good, setup_logger
from data.registry import build_specs
from data.dataset import make_loader
from tasks.masks import TASKS, make_mask
from models.physcity import PhysCity
from models.ema import EMA
from imf import IMFObjective


def disable_torch_mha_fastpath():
    mha_backend = getattr(torch.backends, "mha", None)
    if mha_backend is not None and hasattr(mha_backend, "set_fastpath_enabled"):
        mha_backend.set_fastpath_enabled(False)


def broadcast_object(obj, src=0):
    objs = [obj]
    if is_dist():
        dist.broadcast_object_list(objs, src=src)
    return objs[0]


def next_batch(train_iters, train_loaders, dataset_name):
    try:
        batch = next(train_iters[dataset_name])
    except StopIteration:
        loader = train_loaders[dataset_name]
        if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
            next_epoch = getattr(loader, "_ddp_epoch", 0) + 1
            loader._ddp_epoch = next_epoch
            loader.sampler.set_epoch(next_epoch)
        train_iters[dataset_name] = iter(loader)
        batch = next(train_iters[dataset_name])
    return batch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def move_batch(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


def normalize_name_list(value):
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def select_specs(specs, names):
    names = normalize_name_list(names)
    if names is None:
        return specs
    missing = [name for name in names if name not in specs]
    if missing:
        raise KeyError(
            f"Unknown train_datasets entries: {missing}. "
            f"Available datasets: {sorted(specs)}"
        )
    return {name: specs[name] for name in names}


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def barrier_if_dist(device):
    if is_dist():
        dist.barrier(device_ids=[device.index])


def sync_gradients(model):
    if not is_dist():
        return

    raw = unwrap_model(model)
    world = dist.get_world_size()
    for p in raw.parameters():
        if not p.requires_grad:
            continue

        has_grad = torch.tensor(
            1 if p.grad is not None else 0,
            device=p.device,
            dtype=torch.int32,
        )
        dist.all_reduce(has_grad, op=dist.ReduceOp.SUM)
        if has_grad.item() == 0:
            continue

        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(world)


def format_ema_decay(decay):
    return f"{float(decay):.12g}"


def ema_label(decay):
    return f"ema_{format_ema_decay(decay)}"


def get_ema_decays(cfg):
    value = cfg.get("ema_decay", 0.999)
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value]
    return [float(value)]


def get_scheduler_name(cfg):
    return str(cfg.get("scheduler", cfg.get("lr_scheduler", "none"))).lower()


def get_warmup_epochs(cfg):
    return int(cfg.get("warmup_epochs", cfg.get("lr_warmup_epochs", 0)) or 0)


def get_current_lr(opt):
    return float(opt.param_groups[0]["lr"])


def set_optimizer_lr(opt, lr):
    for group in opt.param_groups:
        group["lr"] = lr


def compute_warmup_lr(base_lr, warmup_start_lr, warmup_epochs, epoch):
    if warmup_epochs <= 0 or epoch > warmup_epochs:
        return base_lr
    alpha = max(0.0, min(1.0, epoch / float(warmup_epochs)))
    return warmup_start_lr + alpha * (base_lr - warmup_start_lr)


def apply_epoch_lr(opt, cfg, epoch, max_epochs):
    scheduler_name = get_scheduler_name(cfg)
    base_lr = float(cfg.get("lr", 1e-4))
    min_lr = float(cfg.get("min_lr", 0.0))
    warmup_epochs = get_warmup_epochs(cfg)
    warmup_start_lr = float(cfg.get("warmup_start_lr", 0.0))

    if scheduler_name in {"none", "constant", ""}:
        lr = compute_warmup_lr(base_lr, warmup_start_lr, warmup_epochs, epoch)
    elif scheduler_name in {"cosine", "warmup_cosine", "cosine_decay"}:
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            lr = compute_warmup_lr(base_lr, warmup_start_lr, warmup_epochs, epoch)
        else:
            decay_epochs = max(1, max_epochs - warmup_epochs)
            progress = (epoch - warmup_epochs) / float(decay_epochs)
            progress = max(0.0, min(1.0, progress))
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    elif scheduler_name in {"plateau", "reduce_on_plateau", "reduce_lr_on_plateau"}:
        lr = compute_warmup_lr(base_lr, warmup_start_lr, warmup_epochs, epoch)
        if warmup_epochs > 0 and epoch > warmup_epochs:
            lr = get_current_lr(opt)
    else:
        raise ValueError(
            f"Unsupported scheduler={scheduler_name!r}. "
            "Use one of: none, cosine, plateau."
        )

    set_optimizer_lr(opt, lr)
    return lr


def build_plateau_scheduler(opt, cfg):
    scheduler_name = get_scheduler_name(cfg)
    if scheduler_name not in {"plateau", "reduce_on_plateau", "reduce_lr_on_plateau"}:
        return None
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=float(cfg.get("plateau_factor", cfg.get("lr_plateau_factor", 0.5))),
        patience=int(cfg.get("plateau_patience", cfg.get("lr_plateau_patience", 3))),
        threshold=float(cfg.get("plateau_threshold", cfg.get("lr_plateau_threshold", 1e-4))),
        min_lr=float(cfg.get("min_lr", 0.0)),
    )


def make_emas(model, decays):
    return {ema_label(decay): EMA(model, decay) for decay in decays}


def update_emas(emas, model):
    for ema in emas.values():
        ema.update(model)


def ema_state_dicts(emas):
    return {name: ema.state_dict() for name, ema in emas.items()}


def is_model_state_dict(obj):
    return isinstance(obj, dict) and bool(obj) and all(torch.is_tensor(v) for v in obj.values())


def save_ckpt(path, model, opt, emas, step, cfg, epoch=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw = unwrap_model(model)
    torch.save(
        {
            "model": raw.state_dict(),
            "opt": opt.state_dict() if opt is not None else None,
            "ema": ema_state_dicts(emas) if emas else None,
            "ema_decays": {name: ema.decay for name, ema in emas.items()} if emas else None,
            "step": step,
            "epoch": epoch,
            "cfg": cfg,
        },
        path,
    )


def load_single_ema_state(ema_obj, ema_sd, label):
    current_ema_sd = ema_obj.ema.state_dict()
    filtered_ema_sd = {}
    skipped = []

    for k, v in ema_sd.items():
        if k not in current_ema_sd:
            skipped.append((f"{label}.{k}", "missing_in_ema", tuple(v.shape)))
            continue
        if current_ema_sd[k].shape != v.shape:
            skipped.append(
                (
                    f"{label}.{k}",
                    f"shape_mismatch_ema={tuple(current_ema_sd[k].shape)}",
                    tuple(v.shape),
                )
            )
            continue
        filtered_ema_sd[k] = v

    ema_obj.ema.load_state_dict(filtered_ema_sd, strict=False)
    return skipped


def load_checkpoint(
    ckpt_path,
    model,
    opt=None,
    ema=None,
    device="cpu",
    logger=None,
    load_opt=False,
    adapter_remap=None,
):
    ckpt_suffix = os.path.splitext(str(ckpt_path))[1].lower()
    if ckpt_suffix in {".log", ".txt", ".yaml", ".yml", ".json"}:
        raise ValueError(
            f"resume_ckpt must point to a PyTorch checkpoint file, not {ckpt_path!r}. "
            "Use best.pt, last.pt, or ckpt_epoch_*.pt."
        )
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # PyTorch 2.6 defaults torch.load to weights_only=True, but these checkpoints
    # store full training state dictionaries.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_model = unwrap_model(model)

    model_sd = raw_model.state_dict()
    ckpt_sd = ckpt["model"]
    if adapter_remap:
        ckpt_sd = remap_dataset_adapter_state(ckpt_sd, adapter_remap)

    filtered_sd = {}
    skipped = []

    for k, v in ckpt_sd.items():
        if k not in model_sd:
            skipped.append((k, "missing_in_model", tuple(v.shape)))
            continue
        if model_sd[k].shape != v.shape:
            skipped.append((k, f"shape_mismatch_model={tuple(model_sd[k].shape)}", tuple(v.shape)))
            continue
        filtered_sd[k] = v

    missing_keys, unexpected_keys = raw_model.load_state_dict(filtered_sd, strict=False)

    ema_skipped = []
    ckpt_ema = ckpt.get("ema", None)
    if adapter_remap and ckpt_ema is not None:
        if is_model_state_dict(ckpt_ema):
            ckpt_ema = remap_dataset_adapter_state(ckpt_ema, adapter_remap)
        elif isinstance(ckpt_ema, dict):
            ckpt_ema = {
                label: remap_dataset_adapter_state(state, adapter_remap)
                for label, state in ckpt_ema.items()
            }
    if ema is not None and ckpt_ema is not None:
        if isinstance(ema, dict):
            if is_model_state_dict(ckpt_ema):
                for label, ema_obj in ema.items():
                    ema_skipped.extend(load_single_ema_state(ema_obj, ckpt_ema, label))
            else:
                for label, ema_obj in ema.items():
                    if label in ckpt_ema:
                        ema_skipped.extend(load_single_ema_state(ema_obj, ckpt_ema[label], label))
                    else:
                        ema_skipped.append((label, "missing_ema_label_in_checkpoint", ()))
                        ema_obj.ema.load_state_dict(raw_model.state_dict(), strict=False)
        elif hasattr(ema, "ema"):
            if is_model_state_dict(ckpt_ema):
                ema_skipped.extend(load_single_ema_state(ema, ckpt_ema, "ema"))
            elif isinstance(ckpt_ema, dict) and ckpt_ema:
                label, ema_sd = next(iter(ckpt_ema.items()))
                ema_skipped.extend(load_single_ema_state(ema, ema_sd, label))
    elif ema is not None:
        if isinstance(ema, dict):
            for label, ema_obj in ema.items():
                ema_skipped.append((label, "missing_ema_in_checkpoint", ()))
                ema_obj.ema.load_state_dict(raw_model.state_dict(), strict=False)
        elif hasattr(ema, "ema"):
            ema_skipped.append(("ema", "missing_ema_in_checkpoint", ()))
            ema.ema.load_state_dict(raw_model.state_dict(), strict=False)

    if load_opt and opt is not None and ckpt.get("opt", None) is not None and len(skipped) == 0:
        opt.load_state_dict(ckpt["opt"])
    elif load_opt and opt is not None and logger is not None and is_main_process():
        logger.info("Skip loading optimizer state because model parameters changed.")

    step = int(ckpt.get("step", 0))

    if logger is not None and is_main_process():
        logger.info(f"Loaded checkpoint from {ckpt_path}, step={step}, load_opt={load_opt}")
        if skipped:
            logger.info("Skipped model params:")
            for item in skipped:
                logger.info(f"  {item[0]} | ckpt_shape={item[2]} | reason={item[1]}")
        if ema_skipped:
            logger.info("Skipped EMA params:")
            for item in ema_skipped:
                logger.info(f"  {item[0]} | ckpt_shape={item[2]} | reason={item[1]}")
        if missing_keys:
            logger.info(f"Missing keys after partial load: {missing_keys}")
        if unexpected_keys:
            logger.info(f"Unexpected keys after partial load: {unexpected_keys}")

    return ckpt, step


def remap_dataset_adapter_state(state_dict, adapter_remap):
    """Copy source dataset adapter weights to an isomorphic target dataset."""
    remapped = dict(state_dict)
    for target, source in adapter_remap.items():
        source_token = f".{source}."
        target_token = f".{target}."
        for key, value in state_dict.items():
            if source_token in key:
                remapped[key.replace(source_token, target_token)] = value
    return remapped


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad_count = 0

    def step(self, value):
        improved = value < self.best - self.min_delta
        if improved:
            self.best = value
            self.bad_count = 0
        else:
            self.bad_count += 1
        return improved, self.bad_count >= self.patience


def get_mask_shape(x0, data_type):
    if data_type == "grid":
        return (x0.shape[0], x0.shape[1], 1, x0.shape[3], x0.shape[4])
    else:
        return (x0.shape[0], x0.shape[1], 1, x0.shape[3])


def get_target_channels(dataset, total_channels):
    target_channels = getattr(dataset.spec, "target_channels", None)
    if target_channels is None:
        return None

    channels = tuple(dict.fromkeys(int(ch) for ch in target_channels))
    if not channels:
        raise ValueError(f"{dataset.spec.name}: target_channels 不能为空")

    invalid = [ch for ch in channels if ch < 0 or ch >= total_channels]
    if invalid:
        raise ValueError(
            f"{dataset.spec.name}: target_channels={channels} 超出通道范围 "
            f"[0, {total_channels - 1}]"
        )
    return channels


def expand_task_mask_for_channels(task_mask, x0, target_channels=None):
    if target_channels is None:
        return task_mask.expand_as(x0)

    mask = torch.zeros_like(x0, dtype=torch.bool)
    index = torch.as_tensor(target_channels, device=x0.device, dtype=torch.long)
    selected_mask = task_mask.expand(
        x0.shape[0],
        x0.shape[1],
        len(target_channels),
        *x0.shape[3:],
    ).bool()
    mask.index_copy_(2, index, selected_mask)
    return mask


def inverse_to_raw(x, dataset):
    x_np = x.detach().float().cpu().numpy()
    raw_np = dataset.normalizer.inverse(x_np)
    return torch.from_numpy(raw_np).to(x.device)


def inverse_to_raw_torch(x, dataset):
    normalizer = dataset.normalizer
    if hasattr(normalizer, "mean") and hasattr(normalizer, "std"):
        mean = torch.as_tensor(normalizer.mean, device=x.device, dtype=x.dtype)
        std = torch.as_tensor(normalizer.std, device=x.device, dtype=x.dtype)
        return x * std + mean
    if hasattr(normalizer, "mn") and hasattr(normalizer, "mx"):
        mn = torch.as_tensor(normalizer.mn, device=x.device, dtype=x.dtype)
        mx = torch.as_tensor(normalizer.mx, device=x.device, dtype=x.dtype)
        return x * (mx - mn + normalizer.eps) + mn
    raise ValueError(f"Unsupported normalizer for torch inverse: {type(normalizer).__name__}")


def masked_regression_stats(x_pred_raw, x_true_raw, task_mask, device):
    mask = task_mask.expand_as(x_true_raw).bool()
    diff = x_pred_raw[mask] - x_true_raw[mask]

    se = (diff ** 2).sum()
    ae = diff.abs().sum()
    count = torch.tensor(diff.numel(), device=device, dtype=torch.float64)
    return se.double(), ae.double(), count


def masked_reconstruction_loss(pred, target, task_mask):
    mask = task_mask.expand_as(target).bool()
    diff = pred[mask] - target[mask]
    return (diff ** 2).mean()


def build_objective(cfg):
    mcfg = cfg.get("model", {})
    name = str(mcfg.get("objective", "IMF")).lower()
    if name != "imf":
        raise ValueError(f"Only model.objective=imf is supported, got {mcfg.get('objective')}")

    sample_steps = mcfg.get("meanflow_steps", cfg.get("meanflow_steps"))
    if sample_steps is None:
        sample_steps = mcfg.get("imf_steps", cfg.get("imf_steps"))
    if sample_steps is None:
        sample_steps = mcfg.get("sample_steps", cfg.get("sample_steps", 1))
    return "imf", IMFObjective(
        norm_eps=mcfg.get("imf_norm_eps", cfg.get("imf_norm_eps", 1e-3)),
        norm_p=mcfg.get("imf_norm_p", cfg.get("imf_norm_p", 0.5)),
        ratio=mcfg.get("ratio", cfg.get("imf_ratio", 0.75)),
        P_mean_t=mcfg.get("P_mean_t", cfg.get("P_mean_t", 2.0)),
        P_std_t=mcfg.get("P_std_t", cfg.get("P_std_t", 2.0)),
        P_mean_r=mcfg.get("P_mean_r", cfg.get("P_mean_r", 2.0)),
        P_std_r=mcfg.get("P_std_r", cfg.get("P_std_r", 2.0)),
        sample_steps=sample_steps,
    )


def objective_training_loss(
    objective_name,
    objective,
    model,
    x0,
    value_mask,
    task_mask,
    dataset_name,
    data_type,
    adj=None,
    loss_mask=None,
):
    model = unwrap_model(model)
    return objective.training_loss(
        model=model,
        x0=x0,
        value_mask=value_mask,
        task_mask=task_mask,
        dataset_name=dataset_name,
        data_type=data_type,
        adj=adj,
        loss_mask=loss_mask,
    )


def objective_predict_x0(
    objective_name,
    objective,
    model,
    x0,
    value_mask,
    task_mask,
    dataset_name,
    data_type,
    adj=None,
):
    model = unwrap_model(model)
    return objective.predict_x0(
        model=model,
        x0=x0,
        value_mask=value_mask,
        task_mask=task_mask,
        dataset_name=dataset_name,
        data_type=data_type,
        adj=adj,
    )


def validate(
    model,
    loaders,
    tasks,
    device,
    logger,
    step,
    objective_name,
    objective,
    split_name="val",
    model_label="raw",
    eval_plan=None,
    return_plan=False,
    use_conservation=False,
    conservation_weight=1.0,
    num_noise=1,
    noise_seed_base=None,
):
    num_noise = int(num_noise)
    if num_noise < 1:
        raise ValueError(f"num_noise must be >= 1, got {num_noise}")
    if split_name not in {"test", "final_test"}:
        num_noise = 1

    was_training = model.training
    model.eval()
    generated_plan = []
    plan_idx = 0

    total_loss = torch.zeros(1, device=device, dtype=torch.float64)
    total_loss_batches = torch.zeros(1, device=device, dtype=torch.float64)
    total_se = torch.zeros(1, device=device, dtype=torch.float64)
    total_ae = torch.zeros(1, device=device, dtype=torch.float64)
    total_count = torch.zeros(1, device=device, dtype=torch.float64)
    dataset_time = {}
    dataset_samples = {}

    for _, loader in loaders.items():
        ds = loader.dataset

        for i, batch in enumerate(loader):
            batch = move_batch(batch, device)
            x0 = batch["x"]

            if eval_plan is None:
                if is_main_process():
                    task = random.choice(tasks)
                else:
                    task = None
            else:
                task = eval_plan[plan_idx]
            task = broadcast_object(task, src=0)
            if eval_plan is None:
                generated_plan.append(task)
            plan_idx += 1

            data_type = (
                batch["data_type"][0]
                if isinstance(batch["data_type"], list)
                else batch["data_type"]
            )
            dataset_name = batch["dataset"][0]

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_start_time = time.perf_counter()

            mask_shape = get_mask_shape(x0, data_type)
            task_mask = make_mask(
                mask_shape,
                task,
                input_len=ds.spec.input_len,
                horizon=ds.spec.horizon,
                device=device,
            )
            target_channels = get_target_channels(ds, x0.shape[2])
            value_mask = expand_task_mask_for_channels(task_mask, x0, target_channels)
            loss_mask = value_mask

            with torch.no_grad():
                fast_eval_loss = use_fast_eval_loss(model, objective_name)
                if not fast_eval_loss:
                    objective_out = objective_training_loss(
                        objective_name,
                        objective,
                        model,
                        x0=x0,
                        value_mask=value_mask,
                        task_mask=task_mask,
                        dataset_name=dataset_name,
                        data_type=data_type,
                        adj=batch["adj"],
                        loss_mask=loss_mask,
                    )
                    batch_loss_tensor = objective_out["loss"].detach().double()
                    del objective_out

                predictions = []
                for noise_idx in range(num_noise):
                    if noise_seed_base is not None and num_noise > 1:
                        noise_seed = (
                            int(noise_seed_base)
                            + (plan_idx - 1) * 10_000
                            + noise_idx
                        )
                        torch.manual_seed(noise_seed)
                        if device.type == "cuda":
                            torch.cuda.manual_seed_all(noise_seed)
                    prediction = objective_predict_x0(
                        objective_name,
                        objective,
                        model,
                        x0=x0,
                        value_mask=value_mask,
                        task_mask=task_mask,
                        dataset_name=dataset_name,
                        data_type=data_type,
                        adj=batch["adj"],
                    )
                    predictions.append(prediction)
                x0_hat = (
                    predictions[0]
                    if num_noise == 1
                    else torch.stack(predictions, dim=0).mean(dim=0)
                )

                if fast_eval_loss:
                    batch_loss_tensor = masked_reconstruction_loss(
                        x0_hat,
                        x0,
                        loss_mask,
                    ).detach().double()

            x_pred_raw = inverse_to_raw(x0_hat, ds)
            x_true_raw = inverse_to_raw(x0, ds)

            loss_cons_value = None
            if use_conservation:
                loss_cons = conservation_weight * projected_conservation_rmse(
                    x_pred_raw,
                    x_true_raw,
                    data_type,
                    task_mask=task_mask,
                    dataset_name=dataset_name,
                    task=task,
                )
                batch_loss_tensor = batch_loss_tensor + loss_cons.detach().double()
                loss_cons_value = loss_cons.item()

            total_loss += batch_loss_tensor
            total_loss_batches += 1

            se, ae, count = masked_regression_stats(
                x_pred_raw, x_true_raw, loss_mask, device
            )
            total_se += se
            total_ae += ae
            total_count += count

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_time = time.perf_counter() - batch_start_time
            dataset_time[dataset_name] = dataset_time.get(dataset_name, 0.0) + batch_time
            dataset_samples[dataset_name] = dataset_samples.get(dataset_name, 0) + x0.shape[0]

            batch_loss = batch_loss_tensor.item()
            if is_main_process():
                loss_log = (
                    f"loss={batch_loss:.3f}({loss_cons_value:.3f}) "
                    if loss_cons_value is not None
                    else f"loss={batch_loss:.3f} "
                )
                logger.info(
                    f"model={model_label} "
                    f"{loss_log}"
                    f"task={task:^23} "
                    f"dataset={dataset_name}"
                )

    if is_dist():
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_loss_batches, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_se, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_ae, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_count, op=dist.ReduceOp.SUM)

    avg_loss = (total_loss / total_loss_batches.clamp_min(1)).item()
    rmse = torch.sqrt(total_se / total_count).item()
    mae = (total_ae / total_count).item()

    metrics = {
        f"{split_name}_loss": avg_loss,
        f"{split_name}_rmse": rmse,
        f"{split_name}_mae": mae,
    }

    if is_main_process():
        logger.info(
            f"model={model_label} "
            f"{split_name}_loss={metrics[f'{split_name}_loss']:.6f} "
            f"{split_name}_rmse={metrics[f'{split_name}_rmse']:.6f} "
            f"{split_name}_mae={metrics[f'{split_name}_mae']:.6f}"
        )
        for dataset_name in sorted(dataset_time):
            sec_per_sample = dataset_time[dataset_name] / max(dataset_samples[dataset_name], 1)
            logger.info(
                f"model={model_label} "
                f"{split_name}_speed "
                f"dataset={dataset_name} "
                f"sec_per_sample={sec_per_sample:.6f} "
                f"samples={dataset_samples[dataset_name]}"
            )

    model.train(was_training)
    if return_plan:
        return metrics, (generated_plan if eval_plan is None else eval_plan)
    return metrics


def eval_model_variants(model, emas):
    yield "raw", model
    for label, ema in emas.items():
        yield label, ema.ema


def use_fast_eval_loss(model, objective_name):
    raw_model = unwrap_model(model)
    return objective_name == "imf" and (
        bool(getattr(raw_model, "use_stfft", False))
        or bool(getattr(raw_model, "use_simple_stfft", False))
        or bool(getattr(raw_model, "use_average_stfft_nopool", False))
        or bool(getattr(raw_model, "use_reconstruction_fft", False))
    )


def evaluate_all_variants(
    model,
    emas,
    loaders,
    tasks,
    device,
    logger,
    step,
    objective_name,
    objective,
    split_name="test",
    use_conservation=False,
    conservation_weight=1.0,
    num_noise=1,
    noise_seed_base=None,
):
    results = {}
    eval_plan = None
    effective_num_noise = (
        int(num_noise) if split_name in {"test", "final_test"} else 1
    )
    if is_main_process():
        logger.info(
            f"{split_name} noise ensemble: num_noise={effective_num_noise}"
        )

    for model_label, eval_model in eval_model_variants(model, emas):
        if device.type == "cuda":
            torch.cuda.empty_cache()
        metrics, eval_plan = validate(
            eval_model,
            loaders,
            tasks,
            device,
            logger,
            step,
            objective_name,
            objective,
            split_name=split_name,
            model_label=model_label,
            eval_plan=eval_plan,
            return_plan=True,
            use_conservation=use_conservation,
            conservation_weight=conservation_weight,
            num_noise=num_noise,
            noise_seed_base=noise_seed_base,
        )
        results[model_label] = metrics

        if is_main_process():
            logger.info(
                f"{split_name}_summary: "
                f"model={model_label}, "
                f"loss={metrics[f'{split_name}_loss']:.6f}, "
                f"rmse={metrics[f'{split_name}_rmse']:.6f}, "
                f"mae={metrics[f'{split_name}_mae']:.6f}"
            )

    return results


def main():
    disable_torch_mha_fastpath()

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg_text = f.read()
    cfg = yaml.safe_load(cfg_text)
    config_name = os.path.splitext(os.path.basename(args.config))[0]

    mode = cfg.get("mode", "train")
    resume_ckpt = cfg.get("resume_ckpt", None)
    test_num_noise = int(cfg.get("num_noise", 1))
    if test_num_noise < 1:
        raise ValueError(f"num_noise must be >= 1, got {test_num_noise}")
    test_noise_seed_base = int(
        cfg.get("noise_seed_base", int(cfg.get("seed", 42)) + 700000)
    )
    save_last_ckpt = cfg.get("save_last_ckpt", True)

    if mode not in {"train", "test"}:
        raise ValueError(f"Unsupported mode: {mode}")

    rank, world, device = init_distributed()
    if is_main_process():
        output_dir = os.path.join(
            "runs",
            "experiments",
            f"{config_name}_{datetime.now().strftime('%Y%m%d_%H%M')}",
        )
    else:
        output_dir = None
    output_dir = broadcast_object(output_dir, src=0)

    seed_all(cfg.get("seed", 42) + rank)
    logger = setup_logger(output_dir=output_dir, rank=rank)
    if is_main_process():
        logger.info(f"Config path: {args.config}")
        logger.info(f"Output dir: {output_dir}")
        logger.info("Full config yaml:\n%s", cfg_text.rstrip())

    specs = select_specs(build_specs(cfg), cfg.get("train_datasets", None))

    transfer_cfg = cfg.get("transfer", {})
    transfer_enabled = bool(transfer_cfg.get("enabled", False))
    adapter_remap = {}
    if transfer_enabled:
        adapter_source = transfer_cfg.get("adapter_source", None)
        if adapter_source is not None:
            if len(specs) != 1:
                raise ValueError(
                    "transfer.adapter_source currently requires exactly one target dataset"
                )
            adapter_remap[next(iter(specs))] = str(adapter_source)

    train_loaders = {
        n: make_loader(s, "train", is_dist(), cfg.get("num_workers", 2))
        for n, s in specs.items()
    }
    val_loaders = {
        n: make_loader(s, "val", False, cfg.get("num_workers", 2))
        for n, s in specs.items()
    }
    test_loaders = {
        n: make_loader(s, "test", False, cfg.get("num_workers", 2))
        for n, s in specs.items()
    }

    if is_main_process():
        logger.info(f"Active datasets: {list(specs)}")
        logger.info("Dataset summary:")
        for name in specs.keys():
            tr_ds = train_loaders[name].dataset
            va_ds = val_loaders[name].dataset
            te_ds = test_loaders[name].dataset

            logger.info(
                f"{name}: "
                f"type={tr_ds.data_type}, "
                f"raw_shape={tr_ds.raw_shape}, "
                f"in_channels={tr_ds.in_channels}, "
                f"train={len(tr_ds)}, "
                f"val={len(va_ds)}, "
                f"test={len(te_ds)}, "
                f"batch_size={specs[name].batch_size}, "
                f"spatial_patch={specs[name].spatial_patch}, "
                f"temporal_patch={specs[name].temporal_patch}"
                f", train_fraction={specs[name].train_fraction:.6g}"
            )

    dataset_names = list(train_loaders.keys())
    train_iters = {name: iter(loader) for name, loader in train_loaders.items()}
    dataset_sampling = cfg.get(
        "dataset_sampling",
        cfg.get("MultiDatasetSamplePolicy", "sqrt"),
    )

    if dataset_sampling == "uniform":
        dataset_weights = [1 / len(dataset_names)] * len(dataset_names)
    elif dataset_sampling == "proportional":
        sizes = [len(train_loaders[k].dataset) for k in dataset_names]
        total = sum(sizes)
        dataset_weights = [s / total for s in sizes]
    elif dataset_sampling == "sqrt":
        sizes = [len(train_loaders[k].dataset) ** 0.5 for k in dataset_names]
        total = sum(sizes)
        dataset_weights = [s / total for s in sizes]
    else:
        raise ValueError(dataset_sampling)

    mcfg = cfg["model"]
    use_conservation = conservation_enabled(mcfg)
    conservation_weight = float(mcfg.get("ConservationWeight", 0.001))
    objective_name, objective = build_objective(cfg)

    backbone = str(mcfg.get("Backbone", mcfg.get("backbone", "transformer"))).lower()
    if backbone == "transformer":
        model = PhysCity(
            hidden_size=mcfg.get("hidden_size", 256),
            depth=mcfg.get("depth", 4),
            heads=mcfg.get("heads", 4),
            mlp_ratio=mcfg.get("mlp_ratio", 4.0),
            operator=mcfg.get("Operator", mcfg.get("operator", False)),
            operator_type=mcfg.get("OperatorType", mcfg.get("operator_type", "PAT")),
            operator_ablation=mcfg.get(
                "OperatorAblation",
                mcfg.get("operator_ablation", None),
            ),
            fft=mcfg.get("FFT", mcfg.get("fft", False)),
            fft_type=mcfg.get("FFTType", mcfg.get("fft_type", "SAM-FT")),
            stfft_freqs=mcfg.get("STFFTFrequencies", mcfg.get("stfft_freqs", 0)),
            stfft_hops=mcfg.get("STFFTHops", mcfg.get("stfft_hops", 2)),
            physical_modulation=mcfg.get(
                "PhysicalModulation",
                mcfg.get("physical_modulation", False),
            ),
        )
    else:
        raise ValueError(f"Only model.Backbone=transformer is supported, got {backbone}")

    early_cfg = cfg.get("early_stop", {})
    early_stopper = EarlyStopping(
        patience=early_cfg.get("patience", 10),
        min_delta=early_cfg.get("min_delta", 0.0),
    )
    use_early_stop = early_cfg.get("enabled", False)

    for name, loader in train_loaders.items():
        ds = loader.dataset
        model.add_dataset_adapter(
            name=name,
            data_type=ds.data_type,
            in_channels=ds.in_channels,
            spatial_patch=specs[name].spatial_patch,
            temporal_patch=specs[name].temporal_patch,
        )

    model = model.to(device)

    for p in model.parameters():
        if not p.data.is_contiguous():
            p.data = p.data.contiguous()

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.get("lr", 1e-4),
        weight_decay=cfg.get("weight_decay", 0.01),
    )
    plateau_scheduler = build_plateau_scheduler(opt, cfg)
    ema_decays = get_ema_decays(cfg)
    emas = make_emas(unwrap_model(model), ema_decays)
    tasks = cfg["tasks"]
    valid_tasks = set(TASKS.values())
    invalid_tasks = [task for task in tasks if task not in valid_tasks]
    if invalid_tasks:
        raise ValueError(
            f"Invalid tasks in config: {invalid_tasks}. "
            f"Valid tasks are: {sorted(valid_tasks)}"
        )

    if is_main_process():
        logger.info(f"Using model backbone: {backbone}")
        logger.info(f"Using model objective: {objective_name}")
        logger.info(f"EMA decays: {[format_ema_decay(d) for d in ema_decays]}")
        logger.info(
            "LR schedule: "
            f"scheduler={get_scheduler_name(cfg)}, "
            f"lr={float(cfg.get('lr', 1e-4)):.6g}, "
            f"min_lr={float(cfg.get('min_lr', 0.0)):.6g}, "
            f"warmup_epochs={get_warmup_epochs(cfg)}"
        )
        if is_dist():
            logger.info("IMF objective uses raw model with manual gradient all-reduce because torch.func.jvp is incompatible with DDP wrapper.")

    start_step = 0
    resume_epoch = cfg.get("resume_epoch", cfg.get("start_epoch", None))
    loaded_ckpt = None
    if resume_ckpt:
        loaded_ckpt, start_step = load_checkpoint(
            resume_ckpt,
            model,
            opt=opt,
            ema=emas,
            device=device,
            logger=logger,
            load_opt=False,
            adapter_remap=adapter_remap,
        )

    if mode == "test":
        if resume_ckpt is None:
            if is_main_process():
                logger.info("mode=test without resume_ckpt: evaluating randomly initialized weights.")

        evaluate_all_variants(
            model,
            emas,
            test_loaders,
            tasks,
            device,
            logger,
            start_step,
            objective_name,
            objective,
            split_name="test",
            use_conservation=use_conservation,
            conservation_weight=conservation_weight,
            num_noise=test_num_noise,
            noise_seed_base=test_noise_seed_base,
        )

        barrier_if_dist(device)
        if is_dist():
            dist.destroy_process_group()
        return

    model.train()

    steps_per_epoch = sum(len(loader) for loader in train_loaders.values())
    if resume_epoch is not None:
        start_epoch = int(resume_epoch)
        start_epoch_source = "config.resume_epoch"
    elif loaded_ckpt is not None and loaded_ckpt.get("epoch") is not None:
        start_epoch = int(loaded_ckpt["epoch"])
        start_epoch_source = "checkpoint.epoch"
    else:
        start_epoch = start_step // steps_per_epoch
        start_epoch_source = "step_div_steps_per_epoch"
    global_step = start_step
    max_epochs = int(cfg["max_epochs"])
    scheduler_max_epochs = int(cfg.get("scheduler_max_epochs", max_epochs))
    additional_epochs = cfg.get("additional_epochs", cfg.get("extra_epochs_after_resume", None))
    if additional_epochs is not None:
        additional_epochs = int(additional_epochs)
        if additional_epochs < 0:
            raise ValueError("additional_epochs must be >= 0")
        max_epochs = start_epoch + additional_epochs

    if is_main_process():
        logger.info(
            f"Training started: max_epochs={max_epochs}, "
            f"scheduler_max_epochs={scheduler_max_epochs}, "
            f"additional_epochs={additional_epochs}, "
            f"steps_per_epoch={steps_per_epoch}, "
            f"world_size={world}, start_step={start_step}, "
            f"start_epoch={start_epoch}, start_epoch_source={start_epoch_source}"
        )

    stop_training = False

    for epoch in range(start_epoch + 1, max_epochs + 1):
        epoch_lr = apply_epoch_lr(opt, cfg, epoch, scheduler_max_epochs)
        if is_main_process() and (
            epoch == start_epoch + 1 or epoch % cfg.get("val_interval", 1) == 0
        ):
            logger.info(f"epoch={epoch} lr={epoch_lr:.6g}")

        meters = MetricLogger()

        for step_in_epoch in range(1, steps_per_epoch + 1):
            global_step += 1

            if is_main_process():
                dataset_name = random.choices(dataset_names, weights=dataset_weights, k=1)[0]
                task = random.choice(tasks)
            else:
                dataset_name = None
                task = None

            dataset_name = broadcast_object(dataset_name, src=0)
            task = broadcast_object(task, src=0)

            batch = next_batch(train_iters, train_loaders, dataset_name)
            batch = move_batch(batch, device)
            x0 = batch["x"]

            data_type = (
                batch["data_type"][0]
                if isinstance(batch["data_type"], list)
                else batch["data_type"]
            )
            mask_shape = get_mask_shape(x0, data_type)

            task_mask = make_mask(
                mask_shape,
                task,
                input_len=train_loaders[dataset_name].dataset.spec.input_len,
                horizon=train_loaders[dataset_name].dataset.spec.horizon,
                device=device,
            )
            ds = train_loaders[dataset_name].dataset
            target_channels = get_target_channels(ds, x0.shape[2])
            value_mask = expand_task_mask_for_channels(task_mask, x0, target_channels)
            loss_mask = value_mask

            objective_out = objective_training_loss(
                objective_name,
                objective,
                model,
                x0=x0,
                value_mask=value_mask,
                task_mask=task_mask,
                dataset_name=dataset_name,
                data_type=data_type,
                adj=batch["adj"],
                loss_mask=loss_mask,
            )
            loss = objective_out["loss"]
            loss_cons_value = None
            if use_conservation:
                x_pred_raw = inverse_to_raw_torch(objective_out["x0_hat"], ds)
                x_true_raw = inverse_to_raw_torch(x0, ds)
                loss_cons = conservation_weight * projected_conservation_rmse(
                    x_pred_raw,
                    x_true_raw,
                    data_type,
                    task_mask=task_mask,
                    dataset_name=dataset_name,
                    task=task,
                )
                loss = loss + loss_cons
                loss_cons_value = loss_cons.detach().item()

            opt.zero_grad(set_to_none=True)
            loss.backward()

            sync_gradients(model)

            if cfg.get("grad_clip", 0) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])

            opt.step()
            update_emas(emas, unwrap_model(model))
            opt.zero_grad(set_to_none=True)
            meters.update(loss=loss)
            if loss_cons_value is not None:
                meters.update(loss_cons=loss_cons_value)

            # 训练 info 格式保持不变，只是 log_interval 仍按 step_in_epoch 触发
            if step_in_epoch % cfg.get("log_interval_step", 100) == 0:
                avg = meters.averages(device)

                if is_main_process():
                    loss_log = (
                        f"loss={avg['loss']:.3f}({avg['loss_cons']:.3f}) "
                        if "loss_cons" in avg
                        else f"loss={avg['loss']:.3f} "
                    )
                    logger.info(
                        f"epoch={epoch}[{step_in_epoch:^4}/{steps_per_epoch:^4}] "
                        f"step={global_step:^4} "
                        f"lr={get_current_lr(opt):.3e} "
                        f"{loss_log}"
                        f"task={task:^23} "
                        f"dataset={batch['dataset'][0]}"
                    )

                meters = MetricLogger()

        # 以下改成按 epoch
        if epoch % cfg.get("val_interval", 1) == 0:
            val_results = evaluate_all_variants(
                model,
                emas,
                val_loaders,
                tasks,
                device,
                logger,
                global_step,
                objective_name,
                objective,
                split_name="val",
                use_conservation=use_conservation,
                conservation_weight=conservation_weight,
            )
            val_metrics = val_results["raw"]
            val_rmse = val_metrics["val_rmse"]

            should_stop = False
            if is_main_process():
                improved, should_stop = early_stopper.step(val_rmse)

                if improved:
                    logger.info(
                        f"epoch={epoch} best val_rmse improved to {val_rmse:.6f}, saving best.pt"
                    )
                    save_ckpt(
                        os.path.join(output_dir, "best.pt"),
                        model,
                        opt,
                        emas,
                        global_step,
                        cfg,
                        epoch=epoch,
                    )

                if use_early_stop and should_stop:
                    logger.info(
                        f"Early stopping at epoch={epoch}. "
                        f"best_val_rmse={early_stopper.best:.6f}, "
                        f"patience={early_stopper.patience}"
                    )

            if plateau_scheduler is not None:
                old_lr = get_current_lr(opt)
                if epoch > get_warmup_epochs(cfg):
                    plateau_scheduler.step(val_rmse)
                new_lr = get_current_lr(opt)
                if is_main_process() and new_lr != old_lr:
                    logger.info(
                        f"plateau scheduler reduced lr: "
                        f"val_rmse={val_rmse:.6f}, lr={new_lr:.6g}"
                    )

            should_stop = broadcast_bool(
                use_early_stop and should_stop,
                src=0,
                device=device,
            )

            if should_stop:
                stop_training = True

        if epoch % cfg.get("save_interval", 1) == 0 and is_main_process():
            save_ckpt(
                os.path.join(output_dir, f"ckpt_epoch_{epoch}.pt"),
                model,
                opt,
                emas,
                global_step,
                cfg,
                epoch=epoch,
            )

        if stop_training:
            break

    barrier_if_dist(device)

    best_path = os.path.join(output_dir, "best.pt")
    if os.path.exists(best_path):
        load_checkpoint(
            best_path,
            model,
            opt=None,
            ema=emas,
            device=device,
            logger=logger,
            load_opt=False,
        )

    evaluate_all_variants(
        model,
        emas,
        test_loaders,
        tasks,
        device,
        logger,
        global_step,
        objective_name,
        objective,
        split_name="final_test",
        use_conservation=use_conservation,
        conservation_weight=conservation_weight,
        num_noise=test_num_noise,
        noise_seed_base=test_noise_seed_base,
    )

    if is_main_process() and save_last_ckpt:
        save_ckpt(
            os.path.join(output_dir, "last.pt"),
            model,
            opt,
            emas,
            global_step,
            cfg,
            epoch=epoch if "epoch" in locals() else start_epoch,
        )

    barrier_if_dist(device)
    if is_main_process():
        logger.info("Training completed successfully; renaming log to good_train.log")
        mark_log_good(logger, output_dir)

    barrier_if_dist(device)
    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    finally:
        if is_dist():
            dist.destroy_process_group()
