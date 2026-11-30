# Methodology - crop-type model selection and training

This document describes the current method. Earlier designs (Kaggle notebooks with the authors' code) are kept in
`baselineReproduction/` as a historical record; their results are the reference rows of the ranking.

## 1. Task and place in the GeoCrop pipeline

```
monthly Sentinel-2 composite (77 bands)
   -> cropland model (separate package, predict_cropland.py): cropland probability per pixel
   -> cropland gate: probability >= 0.35 ?  no -> code 0 (ignored)
   -> crop-type model (this repository): one of 34 classes (33 CDL crops + "Other crops", code 9999)
```

The crop-type model is trained and tested on cropland pixels only (CDL crop classes, `label == 1`), because it is only
applied after the cropland model. The gate threshold 0.35 is a deployment rule: it is applied in
`src/code/engine.Predictor.predict`, `src/code/inference.py` and the production package, never during training.

## 2. Data

| Item | Value |
|---|---|
| Source | Kaggle dataset `saneedullah/geocrop-2022-dataset`: `train_aoi1.parquet` ... `train_aoi8.parquet` |
| Areas | 8 US areas of interest, 300,000 uniformly sampled 30 m pixels each |
| Labels | CDL 2022 class (`cdl_code`); `label` = 1 for CDL crop classes (cropland) |
| Features | 7 monthly median composites (April-October 2022) x 11 values (B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 reflectance 0-1, NDVI -1..1) = 77 values, month-major (`FEATURES` in `src/code/common.py`) |
| Spatial unit | `block_id`: 256 x 256 px block inside an area (`block = aoi * 100000 + block_id`) |
| Cropland pixels | 1,821,669 in 80 CDL classes (`configs/reference_testA.json`) |

`src/data/processing1.py` checks every raw file (85 columns, dtypes, row counts, missing values, non-finite values,
duplicated pixels, label values, coordinate and value ranges, sha256 fingerprints) and writes the cropland pixels to
`src/data/processed/X_cropland.npy` (float32, N x 77) and `meta_cropland.csv` in the original row order.

## 3. Classes

* **Test A / production (34 classes):** each CDL crop with at least 2,000 cropland pixels is its own class (33 crops);
  all other crops are merged into "Other crops" (code 9999).
* **Test B (11 classes):** crops with at least 1,000 pixels in at least 3 areas (Soybeans, Corn, Winter Wheat, Canola,
  Spring Wheat, Alfalfa, Fallow/Idle Cropland, Other Hay/Non Alfalfa, Peas, Triticale) + "Other crops".

The class order is frozen in `configs/reference_testA.json` so that class indices and the per-class sampling are
identical to every earlier test.

## 4. Splits (`src/data/processing2.py`, all seeds fixed)

| Split | Train | Validation | Test |
|---|---|---|---|
| **Test A** (decides the winner) | per area, shuffled blocks until 70 % of the pixels; <= 10,000 px per class (265,015 px) | next 10 % of the pixels by blocks; <= 2,000 px per class (46,363 px) | last 20 %; 400,000 px drawn at random |
| **Test B** (generalisation, 8 folds) | the other 7 areas, train + test blocks; <= 4,000 px per class | the other 7 areas' validation blocks; <= 2,000 px per class | 100,000 px of the held-out area |
| **final** (production fit) | all train + test blocks; <= 20,000 px per class (465,918 px) | validation blocks (46,363 px) | - |

Blocks, not pixels, are split, so neighbouring pixels of one field do not appear on both sides. `processing2.py`
checks that the classes and the per-class train / test counts equal the reference; a mismatch is reported and the
results are then not comparable with the earlier runs.

## 5. Leakage rules

1. Normalisation (per-band mean / std over pixels and months) is computed from the **training split only** and stored
   in every checkpoint and export.
2. HPO and early stopping use the **validation split only**; the Test A test pixels are used once per run, after
   validation and export (`test.py testa`).
3. The production fit uses the test blocks for training, so its quality is reported from the Test A run with the
   same settings (`--metrics-run` in the package model card).
4. Test B fold models are trained from scratch with the run's settings; the held-out area is never seen.

## 6. Models (`src/code/models.py`)

| Name | Architecture | Default size (34 classes) |
|---|---|---|
| `ltae` | per-date embedding (pixel-set encoder for one pixel) + L-TAE (master query per head) + MLP decoder | 31,746 |
| `inceptiontime` | 6 inception modules (kernels 7 / 5 / 3), residual every 3 | 158,050 |
| `transformer` | linear embedding + day-of-year encoding + 5-layer encoder + max pool | 170,594 |
| `msresnet` | stem + 3 residual branches (kernels 3 / 5 / 7) | 541,698 |
| `tempcnn` | 3 temporal convolutions + dense layer | 718,114 |
| `lstm` | LayerNorm + 4-layer bidirectional LSTM (or GRU) | 1,367,096 |

All take (B, 7, 11) and return logits; sizes change with HPO.

## 7. Training (`src/code/engine.fit`)

AdamW / Adam, cross-entropy (optional label smoothing) or focal loss, optional class weights, gradient clipping,
optional Gaussian jitter, cosine schedule with warm-up / plateau / none, early stopping on validation macro F1. After
every epoch: `latest.pt` (full training state, atomic write), `checkpoints/epoch_trained_XXX.pt`, `best.pt`,
`history.csv`, `status.json`. Running the same command again resumes; an interrupted and resumed run gives exactly
the same weights as an uninterrupted run (tested in `tests/test_engine.py`). Non-finite inputs, losses, logits or
metrics stop the run with the last good checkpoint kept.

## 8. Hyperparameter optimisation (`src/code/hpo.py`, `configs/HPO_config.yaml`)

Optuna TPE (multivariate, 10 random start-up trials), median pruner (after 5 trials, from epoch 5), objective = best
validation macro F1 within 30 epochs (patience 8), 25-40 trials per model, one SQLite study per model that resumes
automatically. Non-finite or out-of-memory trials are pruned with the reason recorded and never reported as a value.

## 9. Validation, testing and ranking

1. `validate.py` re-scores every saved epoch on the validation split and exports the best epoch (unfrozen state dict
   and frozen TorchScript, checked to give identical probabilities).
2. `test.py testa`: macro F1 (primary: every crop counts the same), overall accuracy, Cohen's kappa, weighted F1,
   per-class precision / recall / F1, confusion matrix, prediction speed.
3. `test.py loao`: Test B, macro F1 per held-out area (over the classes present in that area), mean and worst area.
4. `test.py compare`: ranks all runs and the reference results by Test A macro F1. For each model the per-class F1
   difference to the best model is bootstrapped over the 34 classes (20,000 resamples); a model is "tied with the best"
   when the 95 % interval contains 0.
5. **Production rule** (`--rule lightest_tied`, default): the repository run with the fewest parameters among the runs
   tied with the best; `--rule best` takes the top score.
6. `train.py final` re-trains the pick on the final split; `inference.py package` writes the self-contained package
   (frozen model, unfrozen fallback, classes, model card, raster CLI with the cropland gate) and self-tests it.

## 10. Known limitations

* Pixel-level classification of one season (2022); no field objects, no multi-year training.
* Many crops occur in one or two areas, so Test B (a new region) is low for every model (about 0.3 macro F1 in the
  earlier runs); Test A measures new fields in known regions.
* "Other crops" mixes 47 rare CDL classes.
* The cropland gate threshold (0.35) comes from the cropland model's operating point and is not tuned here.
