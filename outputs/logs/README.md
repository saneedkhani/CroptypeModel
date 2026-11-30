# outputs/logs/ - logs and result files

Every CLI writes `<stage>/<name>_<time>.log` (local only) plus JSON / CSV results (committed):

| Folder | Written by | Results |
|---|---|---|
| `setup/` | `setup/setup_env.*`, `setup/check_env.py` | `env_report.json`: Python, PyTorch, CUDA, GPU, VRAM, CPU, RAM, disk, packages |
| `data/` | `processing1.py`, `processing2.py`, `download_data.*` | `inspect_report.json`: per-file checks and fingerprints |
| `train/` | `train.py`, `hpo.py` | `smoke_<model>_<time>_report.json`: smoke-test checks (PASSED / FAILED) |
| `validate/<run>/` | `validate.py` | `epoch_metrics.csv` (every epoch re-scored), `export_manifest.json` |
| `test/<run>/` | `test.py testa`, `test.py loao` | `testA_metrics.json`, `testA_per_class.csv`, `testA_confusion.csv`, `testB_area<N>.json`, `testB_summary.csv/.json` |
| `test/` | `test.py compare` | `ranking.csv`, `ranking.md`, `production_pick.json` |
| `inference/` | `inference.py` | logs of predictions and packaging |
| `reproduction/` | copied from the earlier Kaggle final tests | `results_long.csv`, `classes_testA.csv`, `run_config.json`, `per_class/*.json`, Test B tables |
| (root) | `setup/run_pipeline.*` | `pipeline_<time>.log` |
