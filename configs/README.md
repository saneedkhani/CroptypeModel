# configs/ - YAML / JSON configuration

| File | Read by | Content |
|---|---|---|
| `train_config.yaml` | everything | **all defaults**: data / split rules (`data:`), training (`train:`, `optim:`, `scheduler:`, `loss:`), CPU runtime (`runtime:`), checkpoint policy, per-model architecture and starting hyperparameters (`models:`) |
| `train_10gb.yaml` | train / hpo / validate / test | runtime for a GPU with ~10 GB VRAM: evaluation batch 16,384, largest HPO batch 2,048 |
| `train_20gb.yaml` | train / hpo / validate / test | runtime for a GPU with ~20 GB VRAM (e.g. RTX 4000 Ada): evaluation batch 32,768, largest HPO batch 4,096 |
| `HPO_config.yaml` | `src/code/hpo.py` | Optuna study (TPE, seed, pruner, heartbeat), trial budget per model, smoke settings, search spaces |
| `reference_testA.json` | `processing1.py`, `processing2.py`, tests | frozen classes and per-class counts of the earlier Kaggle / Colab tests; do not edit |

## How a training configuration is built

```
train_config.yaml  <-  runtime file  <-  models.<name>  <-  HPO best params  <-  --set key=value
```

* The runtime file is chosen automatically from the GPU memory (>= 16 GB: `train_20gb.yaml`, >= 6 GB:
  `train_10gb.yaml`, otherwise `train_config.yaml`), or with `--config FILE`. Runtime files change only memory / speed
  settings, never hyperparameters, so a run gives the same result on both machines.
* `--set` takes dotted keys, e.g. `--set optim.lr=0.0005 --set train.batch_size=256`.
* The resolved configuration of every run is saved in `outputs/model/<run>/run_config.json` and inside `latest.pt`.
* Everything that changes the trained weights is hashed (`training_hash`); a run only resumes with the same hash.
  The epoch budget, patience and runtime settings are not part of the hash, so a run can be extended or moved.

## Changing the data settings

The `data:` section must stay equal to the reference to keep results comparable with the earlier runs;
`processing2.py` reports any difference. YAML note: write floats as `1.0e-4` (dot and signed exponent), otherwise
PyYAML reads them as strings.
