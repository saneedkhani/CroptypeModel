# src/code/ - training, HPO, validation, testing and inference

Every module is importable and is also a CLI: `python -m src.code.<module> <command> [options]` from the repository
root (or `python src/code/<module>.py ...`). Every CLI accepts `--repo-root PATH` and logs to `outputs/logs/<stage>/`.

| Module | Commands | Purpose |
|---|---|---|
| `common.py` | - | data contract (`FEATURES`, months, bands), paths, configuration merge and hash, runtime report, device, seeds, logging, atomic writes, backups |
| `dataset.py` | - | `PixelData`: read-only access to `src/data/processed/` (memory-mapped features, labels, splits, smoke subsets) |
| `models.py` | - | the six architectures, `build_model`, `count_parameters`, `InferenceWrapper` (raw features -> probabilities) |
| `engine.py` | - | `fit` (resumable training, guards, early stopping), metrics, exports (unfrozen + frozen), `Predictor` with the cropland gate |
| `train.py` | `smoke`, `train`, `final` | real-data smoke test; Test A training (resumes); production fit on the final split |
| `hpo.py` | `run`, `best`, `status` | Optuna TPE studies (SQLite, resumable, `--fresh` keeps the old one) |
| `validate.py` | `--run R` / `--all` | re-score every saved epoch on validation, export the best (`epoch_validated_XXX.pt` + `_frozen.pt`) |
| `test.py` | `testa`, `loao`, `compare` | Test A (400,000 px), Test B (8 folds), ranking + bootstrap ties + production pick |
| `inference.py` | `predict`, `raster`, `package` | pixel tables, composite GeoTIFFs, self-contained production package |

## Inputs and outputs

| Step | Input | Output |
|---|---|---|
| `train.py train --model M` | `src/data/processed/`, `configs/` (+ `outputs/hpo/M/best_params.json` with `--from-hpo`) | `outputs/model/M_A_<hpo|default|custom>/`: `latest.pt`, `best.pt`, `checkpoints/epoch_trained_XXX.pt`, `history.csv`, `status.json`, `run_config.json`, `train_summary.json` |
| `hpo.py run --model M` | as above | `outputs/hpo/M/study.db`, `trial_NNNN/`, `best_params.json`, `trials.csv` |
| `validate.py --run R` | `outputs/model/R/checkpoints/` | `outputs/model/R/epoch_validated_XXX.pt`, `..._frozen.pt`, `export_manifest.json`; `outputs/logs/validate/R/epoch_metrics.csv` |
| `test.py testa --run R` | validated export | `outputs/logs/test/R/testA_metrics.json`, `testA_per_class.csv`, `testA_confusion.csv` |
| `test.py loao --run R` | `R/latest.pt` (settings) | `outputs/model/R__B<N>/` fold runs; `outputs/logs/test/R/testB_area<N>.json`, `testB_summary.csv/.json` |
| `test.py compare` | all test results + `outputs/logs/reproduction/` | `outputs/logs/test/ranking.csv`, `ranking.md`, `production_pick.json` |
| `train.py final --from-run R` | `R/latest.pt` (settings) | `outputs/model/final_R/` |
| `inference.py package --run final_R --metrics-run R` | validated export of `final_R` | `outputs/model/production/croptype_model/` + `croptype_model.zip` + `croptype_model_manifest.json` |

## Prediction interface

```python
from src.code.engine import Predictor
pr = Predictor("outputs/model/final_tempcnn_A_hpo/epoch_validated_041_frozen.pt")   # or the unfrozen .pt
out = pr.predict(X, cropland_prob=p, threshold=0.35)   # X: (N, 77) raw features in the order of common.FEATURES
out["cdl_code"], out["class_name"], out["confidence"], out["used"], out["topk_index"], out["topk_prob"]
```

Pixels whose cropland probability is below the threshold (or missing) get `cdl_code` 0 and `used = False`.
