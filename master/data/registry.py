from dataclasses import dataclass


def _parse_channels(value):
    if value is None:
        return None
    if isinstance(value, int):
        return (int(value),)
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
        return tuple(int(item) for item in items)
    return tuple(int(item) for item in value)


@dataclass
class DatasetSpec:
    name: str
    path: str
    data_type: str
    batch_size: int
    spatial_patch: int
    temporal_patch: int
    input_len: int
    horizon: int
    stride: int = 1
    reading_method: str = "Continuous"
    normalizer: str = "zscore"
    data_key: str | None = None
    graph: dict | None = None
    adj_path: str | None = None
    target_channels: tuple[int, ...] | None = None
    covariate_channels: tuple[int, ...] | None = None
    train_fraction: float = 1.0
    fewshot_seed: int = 42

def build_specs(cfg):
    specs = {}
    for name, d in cfg["datasets"].items():
        specs[name] = DatasetSpec(
            name=name,
            path=d["path"],
            data_type=d["type"],
            batch_size=int(d.get("batch_size", 16)),
            spatial_patch=int(d.get("spatial_patch", 2)),
            temporal_patch=int(d.get("temporal_patch", 2)),
            input_len=int(d.get("input_len", 24)),
            horizon=int(d.get("horizon", 12)),
            stride=int(d.get("stride", 1)),
            reading_method=d.get("Reading_method", "Continuous"),
            normalizer=d.get("normalizer", "zscore"),
            data_key=d.get("data_key", None),
            graph=d.get("graph", None),
            adj_path=d.get("adj_path", None),
            target_channels=_parse_channels(d.get("target_channels", None)),
            covariate_channels=_parse_channels(d.get("covariate_channels", None)),
            train_fraction=float(d.get("train_fraction", 1.0)),
            fewshot_seed=int(d.get("fewshot_seed", cfg.get("seed", 42))),
        )
        if not 0.0 < specs[name].train_fraction <= 1.0:
            raise ValueError(
                f"{name}: train_fraction must be in (0, 1], got "
                f"{specs[name].train_fraction}"
            )
    return specs
