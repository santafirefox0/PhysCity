import os, torch
import torch.distributed as dist
import torch
import torch.distributed as dist
def init_distributed():
    if "RANK" not in os.environ:
        print(f"Using CUDA VERSION {torch.version.cuda}, found {torch.cuda.device_count()} gpu device:")
        if not torch.cuda.is_available():
            print("CUDA not available. Using CPU.")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    device=torch.device("cuda", local_rank)

    return rank, world, device

def is_dist():
    return dist.is_available() and dist.is_initialized()
def broadcast_bool(value, src=0, device=None):
    if not is_dist():
        return bool(value)

    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    flag = torch.tensor([1 if value else 0], device=device, dtype=torch.int64)
    dist.broadcast(flag, src=src)
    return bool(flag.item())
def is_main_process():
    return (not is_dist()) or dist.get_rank() == 0

@torch.no_grad()
def all_reduce_mean(x):
    if not is_dist():
        return x
    if not torch.is_tensor(x):
        x = torch.tensor(float(x), device="cuda")
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    x /= dist.get_world_size()
    return x

class MetricLogger:
    def __init__(self):
        self.totals = {}
        self.counts = {}

    def update(self, **kwargs):
        for k, v in kwargs.items():
            v = float(v.detach().cpu()) if torch.is_tensor(v) else float(v)
            self.totals[k] = self.totals.get(k, 0.0) + v
            self.counts[k] = self.counts.get(k, 0) + 1

    def averages(self, device=None):
        out = {}
        for k in self.totals:
            val = self.totals[k] / max(1, self.counts[k])
            t = torch.tensor(val, device=device or ("cuda" if torch.cuda.is_available() else "cpu"))
            out[k] = float(all_reduce_mean(t).cpu())
        return out
