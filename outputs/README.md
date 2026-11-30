# outputs/ - everything the pipeline produces

| Folder | Content | Committed |
|---|---|---|
| `model/` | runs: training checkpoints, epoch weights, validated exports, production package (see `model/README.md`) | JSON / CSV only |
| `hpo/` | Optuna studies per model (see `hpo/README.md`) | JSON / CSV only |
| `logs/` | logs and result files of every stage (see `logs/README.md`) | JSON / CSV only (`*.log` stay local) |
| `figs/` | figures; `figs/reproduction/` = plots of the earlier Kaggle final tests | small PNG / SVG |
| `embeddings/` | reserved for model embeddings (`embeddings/reproduction/` for paper models); arrays stay local, manifests are committed | manifests only |

`reproduction/` subfolders hold the results of the paper reproductions and earlier final tests
(`baselineReproduction/`), next to the results of this repository's own pipeline.

Large binary files (`*.pt`, `*.db`, `*.npy`, `*.zip`, ...) never go into Git (`.gitignore`); they are the expensive
state of the project - back them up, do not delete them.
