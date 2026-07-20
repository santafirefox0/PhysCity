import json
from pathlib import Path

def build_sequence_indices(total_time, input_len, horizon, stride=1, split=(0.6, 0.2, 0.2)):
    window = input_len + horizon
    all_starts = list(range(0, total_time - window + 1, stride))
    n = len(all_starts)
    n_train = int(n * split[0])
    n_val = int(n * split[1])
    return {
        "train": all_starts[:n_train],
        "val": all_starts[n_train:n_train+n_val],
        "test": all_starts[n_train+n_val:],
    }

def save_indices(path, indices):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(indices, indent=2))

def load_indices(path):
    return json.loads(Path(path).read_text())
