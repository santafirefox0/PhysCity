import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from .normalization import make_normalizer
from .indexing import build_sequence_indices
from .topology import  knn_adjacency, normalize_adj
import pickle
from pathlib import Path
import pandas as pd


class UrbanDataset(Dataset):
    def __init__(self, spec, split="train"):
        self.spec = spec
        x, raw = load_data_file(spec.path, spec.data_key)
        self.reading_method = getattr(spec, "reading_method", "Continuous")
        if self.reading_method not in {"Continuous", "Cutting"}:
            raise ValueError(f"Reading_method 应为 Continuous 或 Cutting，当前为 {self.reading_method}")

        if self.reading_method == "Continuous":
            # grid 默认: T,C,H,W
            # graph 默认: T,C,N
            # region 默认: T,N 或 T,N,1；spatial_patch 表示模型里的 region_patch。
            if spec.data_type == "graph":
                if x.ndim == 2:
                    # METR-LA: T,N -> T,1,N
                    x = x[:, None, :]
                elif not x.ndim == 3:
                    raise ValueError(f"graph 数据应为 [T,N] 或 [T,C,N]，当前 shape={x.shape}")

            elif spec.data_type == "region":
                if x.ndim == 3 and x.shape[-1] == 1:
                    x = x[..., 0]
                if x.ndim == 2:
                    x = x[:, None, :]
                elif x.ndim != 3:
                    raise ValueError(f"region 数据应为 [T,N]、[T,N,1] 或 [T,C,N]，当前 shape={x.shape}")

            elif spec.data_type == "grid":
                if x.ndim == 3:
                    x = x[:, None, :, :]
                elif x.ndim != 4:
                    raise ValueError(f"grid 数据应为 [T,C,H,W]，当前 shape={x.shape}")

        else:
            # Cutting 数据默认: grid=[N,T,H,W] 或 [N,T,C,H,W]，graph=[N,T,V] 或 [N,T,C,V]
            if spec.data_type == "graph":
                if x.ndim == 3:
                    x = x[:, :, None, :]
                elif x.ndim != 4:
                    raise ValueError(f"Cutting graph 数据应为 [N,T,V] 或 [N,T,C,V]，当前 shape={x.shape}")

            elif spec.data_type == "region":
                if x.ndim == 4 and x.shape[-1] == 1:
                    x = x[..., 0]
                if x.ndim == 3:
                    x = x[:, :, None, :]
                elif x.ndim != 4:
                    raise ValueError(f"Cutting region 数据应为 [N,T,V]、[N,T,V,1] 或 [N,T,C,V]，当前 shape={x.shape}")

            elif spec.data_type == "grid":
                if x.ndim == 4:
                    x = x[:, :, None, :, :]
                elif x.ndim != 5:
                    raise ValueError(f"Cutting grid 数据应为 [N,T,H,W] 或 [N,T,C,H,W]，当前 shape={x.shape}")

        self.raw_shape = x.shape
        self.data_type = spec.data_type

        window = spec.input_len + spec.horizon
        if self.reading_method == "Continuous":
            self.in_channels = x.shape[1]
            indices = build_sequence_indices(x.shape[0], spec.input_len, spec.horizon, spec.stride)
            train_x = np.concatenate([x[s:s+window] for s in indices["train"]], axis=0)
        else:
            if x.shape[1] < window:
                raise ValueError(f"Cutting 数据时间长度应至少为 input_len+horizon={window}，当前 shape={x.shape}")
            self.in_channels = x.shape[2]
            sample_indices = np.arange(x.shape[0])
            n = len(sample_indices)
            n_train = int(n * 0.6)
            n_val = int(n * 0.2)
            indices = {
                "train": sample_indices[:n_train],
                "val": sample_indices[n_train:n_train+n_val],
                "test": sample_indices[n_train+n_val:],
            }
            train_x = x[indices["train"], :window].reshape(-1, *x.shape[2:])

        for field in ("target_channels", "covariate_channels"):
            channels = getattr(spec, field, None)
            if channels is None:
                continue
            invalid = [ch for ch in channels if ch < 0 or ch >= self.in_channels]
            if invalid:
                raise ValueError(
                    f"{spec.name}: {field}={channels} 超出通道范围 "
                    f"[0, {self.in_channels - 1}]"
                )
        self.normalizer = make_normalizer(spec.normalizer).fit(train_x)
        self.x = self.normalizer.transform(x).astype(np.float32)
        self.starts = indices[split]
        if split == "train" and spec.train_fraction < 1.0:
            n_fewshot = max(1, int(len(self.starts) * spec.train_fraction))
            rng = np.random.default_rng(spec.fewshot_seed)
            chosen = np.sort(
                rng.choice(len(self.starts), size=n_fewshot, replace=False)
            )
            self.starts = np.asarray(self.starts)[chosen].tolist()

        if self.data_type in {"grid", "region"}:
            self.adj = np.empty((0, 0), dtype=np.float32)
        else:
            if getattr(spec, "adj_path", None):
                self.adj = load_adj(spec.adj_path)
            elif raw is not None and "adj" in raw:
                self.adj = normalize_adj(raw["adj"])
            elif raw is not None and "coords" in raw:
                self.adj = knn_adjacency(raw["coords"], 8)
            else:
                self.adj = np.eye(x.shape[-1], dtype=np.float32)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        window = self.spec.input_len + self.spec.horizon
        if self.reading_method == "Continuous":
            e = s + window
            x = self.x[s:e]
        else:
            x = self.x[s, :window]
        return {
            "x": torch.from_numpy(x),
            "adj": torch.from_numpy(self.adj),
            "dataset": self.spec.name,
            "data_type": self.data_type,
            "start": int(s),
            "spatial_patch": self.spec.spatial_patch,
            "temporal_patch": self.spec.temporal_patch,
        }

def make_loader(spec, split, distributed=False, num_workers=2):
    ds = UrbanDataset(spec, split)
    sampler = torch.utils.data.distributed.DistributedSampler(ds, shuffle=(split=="train")) if distributed else None
    return DataLoader(ds, batch_size=spec.batch_size, shuffle=(sampler is None and split=="train"),
                      sampler=sampler, num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=(split=="train"))

class MultiDatasetSampler:
    def __init__(self, loaders, sampling="uniform"):
        import random
        self.random = random
        self.loaders = loaders
        self.iters = {k: iter(v) for k, v in loaders.items()}
        self.names = list(loaders.keys())

        if sampling == "uniform":
            self.weights = [1 / len(self.names)] * len(self.names)
        elif sampling == "proportional":
            sizes = [len(loaders[k].dataset) for k in self.names]
            total = sum(sizes)
            self.weights = [s / total for s in sizes]
        elif sampling == "sqrt":
            sizes = [len(loaders[k].dataset) ** 0.5 for k in self.names]
            total = sum(sizes)
            self.weights = [s / total for s in sizes]
        else:
            raise ValueError(sampling)

    def next(self):
        name = self.random.choices(self.names, weights=self.weights, k=1)[0]
        try:
            batch = next(self.iters[name])
        except StopIteration:
            self.iters[name] = iter(self.loaders[name])
            batch = next(self.iters[name])
        return name, batch



def load_data_file(path, data_key=None):
    path = str(path)

    if path.endswith(".npz"):
        raw = np.load(path, allow_pickle=True)
        if data_key is None:
            candidates = ["x", "data", "X", "arr_0", "flow", "speed", "demand"]
            data_key = next((k for k in candidates if k in raw.files), None)
        if data_key is None:
            raise KeyError(f"找不到数据数组，当前 npz keys={raw.files}")
        return raw[data_key].astype(np.float32), raw

    if path.endswith(".npy"):
        return np.load(path, allow_pickle=True).astype(np.float32), None

    if path.endswith(".h5") or path.endswith(".hdf5"):
        try:
            df = pd.read_hdf(path)
            return df.values.astype(np.float32), None
        except (ImportError, TypeError, ValueError) as exc:
            x = _load_hdf5_array(path, data_key=data_key, read_error=exc)
            return x.astype(np.float32), None

    raise ValueError(f"不支持的数据文件格式: {path}")


def _load_hdf5_array(path, data_key=None, read_error=None):
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            f"读取 HDF5 文件失败: {path}. pandas.read_hdf 报错为 {read_error!r}，"
            "且当前环境缺少 h5py，无法使用兼容读取。请安装 h5py 或使用 Python 3.10 "
            "+ pandas<2 的环境。"
        ) from exc

    def dataset_value(node):
        if isinstance(node, h5py.Dataset):
            return node[()]
        if isinstance(node, h5py.Group):
            for key in ("block0_values", "values", "data", "x", "X"):
                if key in node and isinstance(node[key], h5py.Dataset):
                    return node[key][()]
        return None

    with h5py.File(path, "r") as f:
        if data_key:
            key = str(data_key).strip("/")
            if key in f:
                value = dataset_value(f[key])
                if value is not None:
                    return np.asarray(value)

        for key in ("data", "x", "X", "arr_0", "flow", "speed", "demand", "values"):
            if key in f:
                value = dataset_value(f[key])
                if value is not None:
                    return np.asarray(value)

        for key in ("df", "table"):
            if key in f:
                value = dataset_value(f[key])
                if value is not None:
                    return np.asarray(value)

        def visit_first_dataset(group):
            for key in group:
                node = group[key]
                value = dataset_value(node)
                if value is not None:
                    return value
                if isinstance(node, h5py.Group):
                    value = visit_first_dataset(node)
                    if value is not None:
                        return value
            return None

        value = visit_first_dataset(f)
        if value is not None:
            return np.asarray(value)

    raise KeyError(f"找不到 HDF5 数据数组: {path}")


def load_adj(path):
    with open(path, "rb") as f:
        obj = pickle.load(f, encoding="latin1")

    # METR-LA / PEMS-BAY 常见格式:
    # [sensor_ids, sensor_id_to_ind, adj_mx] 或 tuple(...)
    if isinstance(obj, (list, tuple)) and len(obj) == 3:
        adj = obj[2]
    else:
        adj = obj

    adj = np.asarray(adj, dtype=np.float32)

    if adj.ndim != 2:
        raise ValueError(f"adj 应该是二维矩阵，但读取到 shape={adj.shape}")

    return normalize_adj(adj)
