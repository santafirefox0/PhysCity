# PhysCity

## Installation

```bash
cd master
pip install -r require.txt
```

## Project Structure

```text
master/
├── train.py
├── README.md
├── require.txt
├── configs/
│   ├── test.yaml
│   └── experiment/
│       └── final_average_stfft_nopool_medium.yaml
├── data/                 # Data loading, splitting, normalization, and graph utilities
├── datasets/
│   └── BikeDC/
│       └── BikeDC_smoke.npy
├── imf/                  # IMF objective and time sampling
├── models/
│   ├── physcity.py       # PhysCity model
│   ├── transformer.py    # Spatio-temporal Transformer block
│   ├── stfft.py          # SAM-FT features
│   ├── mask_embed.py     # Mask embedding
│   ├── embeddings.py     # Grid, graph, and region embeddings
│   └── ema.py
├── tasks/                # Mask generation for the five supported tasks
└── utils/                # Logging, distributed training, and conservation utilities
```

## Quick Smoke Test

All relative paths are resolved from the `master` directory. Run the smoke test with:

```bash
cd master
torchrun --standalone --nproc_per_node=1 train.py --config configs/test.yaml
```

`configs/test.yaml` uses the included `BikeDC_smoke.npy` dataset and performs:

1. One training epoch.
2. One validation pass.
3. Best-checkpoint loading.
4. Final testing.

This configuration verifies the code, CUDA environment, data loader, and complete training workflow. It is not intended to reproduce formal experimental results.

## Data Sources

The complete urban spatio-temporal datasets are available from:

- [CoST datasets](https://github.com/tsinghua-fib-lab/CoST/blob/main/dataset/data)
- [UniST datasets](https://github.com/tsinghua-fib-lab/UniST/tree/main/dataset)

After downloading and organizing the datasets, set the corresponding `path` values and any required graph `adj_path` values in the YAML configuration.

An all-in-one data ZIP archive will also be uploaded later.


## Distributed Training

Use `--standalone --nproc_per_node=1` for a single GPU. For example, run on two GPUs with:

```bash
cd master
torchrun --standalone --nproc_per_node=2 train.py --config configs/experiment/final_average_stfft_nopool_medium.yaml
```

IMF uses the raw model with manual gradient synchronization instead of wrapping the model with DDP.
