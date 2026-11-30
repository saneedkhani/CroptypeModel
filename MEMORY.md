# MEMORY - project facts, decisions and history

Read this before working in the repository (AGENTS.md: inspect first). It records what cannot be read quickly from
the code: why things are the way they are, what was tried, what is pending. Add new entries with an absolute date;
move superseded facts to "History" instead of deleting them.

## Project

* GeoCrop final-year project. Two-stage mapping: **cropland model** (finished, separate package `cropland_model.zip`,
  LSTM-64 with class weights; output band 1 = cropland probability) -> **crop-type model** (this repository).
* Method set by the instructor: collect crop-type papers with public code **and** public data, reproduce them, test all
  models on our own 2022 dataset, select the best for production. Reproductions: `baselineReproduction/`.
* Deployment rule from the project owner (2026-11-29): a pixel gets a crop type only if its cropland probability is
  **>= 0.35**; below that it is ignored (code 0). Implemented in `engine.apply_cropland_gate`, `inference.py`, the
  package and the app. It is not used during training (training data are cropland pixels only).

## Data facts

* Kaggle dataset `saneedullah/geocrop-2022-dataset`: `train_aoi1..8.parquet`, 300,000 pixels x 85 columns each.
* 1,821,669 cropland pixels, 80 CDL crop classes; Test A 34 classes, Test B 11 classes; frozen in
  `configs/reference_testA.json` (generated from the light final test results zip, run 1).
* Crops are strongly regional (Almonds, Durum Wheat, Rye, Rice, Pistachios, Tomatoes, Lentils ... occur in one area),
  which is why Test A (spatial blocks inside all areas) decides and Test B (leave one area out, 11 classes) is extra.
* Policy since the Kaggle phase: data is never committed; on the development laptop it was also never downloaded by
  scripts (the existing local copy was used read-only for verification).

## Decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-11-28 | macro F1 on Test A is the primary metric | every crop counts the same; OA is dominated by Soybeans / Corn |
| 2026-11-29 | production pick = lightest model statistically tied with the best (bootstrap over classes) | top models differ by < 0.01 macro F1; the lighter one is cheaper to deploy on CPU |
| 2026-11-29 | only one Random Forest in the final comparison (500 trees, depth 25) | the five paper RF variants were all clearly below the deep models |
| 2026-11-30 | own PyTorch implementations in `src/` instead of the authors' code at run time | no network / commit pinning at training time, consistent interface, HPO and exact resume; BreizhCrops is GPL-3.0 so its code is not copied into `src/` |
| 2026-11-30 | normalisation per band from the training split; HPO on validation only; test used once per run | leakage safety |
| 2026-11-30 | runtime config files (10 GB / 20 GB) change only memory settings | results must not depend on the machine |

## Results of `src/` on the GPU (Test A macro F1, 400,000 held-out pixels, 34 classes)

| Run (2026-11-30) | Parameters | Validation macro F1 | Test A macro F1 | Earlier Kaggle score |
|---|---|---|---|---|
| `tempcnn_A_hpo` | 649,762 | 0.7099 (epoch 13) | **0.6986** | 0.6835 |
| `inceptiontime_A_hpo` | 158,050 | 0.6958 (epoch 12) | 0.6912 | never finished |
| `transformer_A_hpo` | 422,114 | 0.7005 (epoch 21) | 0.6877 | never finished |
| `msresnet_A_hpo` | 2,127,842 | 0.6921 (epoch 8) | 0.6831 | 0.6865 |
| `lstm_A_hpo` | 423,224 | 0.7006 (epoch 14) | 0.6811 | 0.6708 (CropHarvest LSTM) |
| `ltae_A_hpo` | 40,066 | 0.7033 (epoch 8) | 0.6767 | 0.6732 |

Observations to keep in mind: every run hit early stopping (patience 15) after 23-36 of 100 epochs, so the budget is
not the limit; HPO prefers larger architectures than the defaults (Transformer 422k vs 171k, MS-ResNet 2.1M vs 542k)
without a better score, which strengthens the "lightest statistically tied model" rule; validation macro F1 is about
0.01-0.03 above Test A for every model; L-TAE predicts 1.05 M pixels/s against 160 k for MS-ResNet. TempCNN leads on
Test A (0.6986) at 855 k pixels/s, and the bootstrap tie test then decided between TempCNN and InceptionTime (below)
rather than the raw ranking. HPO also chose a **bidirectional GRU** for `lstm` (423k parameters) over the default LSTM
(1.37M), so the `cell` option earns its place in the search space.

**Production pick (2026-11-30 16:48, `outputs/logs/test/production_pick.json`): `inceptiontime_A_hpo`.** TempCNN and
InceptionTime are the only repository runs tied with the best (InceptionTime gap 0.0073, bootstrap CI
[-0.004, +0.021] includes zero), so the lightest-tied rule takes InceptionTime: 158,050 against 649,762 parameters.
The earlier Kaggle MS-ResNet (0.6865) is tied too but cannot be packaged, as it is not a repository run.

Test B of the picked run: mean macro F1 0.3329, mean OA 0.6006, per area 0.1272 (area 8) to 0.5793 (area 5), eight
folds each retrained on seven areas. Area 5 has 5 classes in its test set and reaches 0.9725 OA, area 8 has 10 and
falls to 0.2398 - the regional distribution again, and about 0.3 as in every earlier reproduction. It does not change
the pick.

## Results of the earlier Kaggle runs (Test A macro F1, same splits)

MS-ResNet 0.6865, TempCNN 0.6835, PSE + L-TAE 9k 0.6732, CropHarvest LSTM 0.6708, RF 0.6680, Extra Trees 0.6603,
QUANT 0.6583, ELECTS 0.6521, Hydra 0.5219. TempCNN and L-TAE 9k are tied with MS-ResNet (bootstrap); Test B about
0.3 for all. Details: `baselineReproduction/README.md`, `outputs/logs/reproduction/`.

## Environment facts

* Development laptop (2026-11-30): Windows 10, 4 CPU cores, 7.9 GB RAM, **no GPU**, Python 3.12.7, PyTorch 2.12.1+cpu,
  Optuna 5.1.0; disks almost full (keep large files off it).
* GPU PC (2026-11-30, `outputs/logs/setup/env_report.json`): university Linux machine (kernel 7.0.0-38-generic),
  Python 3.12.3 in `.venv`, 20 physical cores, 31 GB RAM, one **NVIDIA RTX 4000 Ada Generation** (19.55 GB VRAM,
  capability 8.9, bf16), PyTorch 2.11.0+cu128, cuDNN 9.19, Optuna 5.1.0 -> `configs/train_20gb.yaml` is chosen
  automatically (>= 16 GB). **Only 4.6 GB of disk were free**: the Kaggle archive lives in the repository root
  (`archive.zip` + `archive/`, both ignored since 2026-11-30) and large artifacts must be moved off this disk.
* Kaggle sessions stop at 12 h and often had no GPU; that is why InceptionTime / OmniScaleCNN / Presto fine-tuning /
  CONUS Transformer were never finished there.

## Pitfalls already solved (do not reintroduce)

* BreizhCrops InceptionTime (commit 6de796e) keeps its layers in plain Python lists -> not moved to GPU, not trained
  (the earlier notebooks patched it with `nn.ModuleList`; `src/` has its own implementation).
* L-TAE repository: GRU / TempCNN read the date table at positions 1..T (off by one) -> fixed in the light notebooks
  with `[0] + DOY`; `src/` uses its own L-TAE.
* `torch.load(weights_only=True)` rejects `torch.__version__` (TorchVersion) -> stored as `str`.
* Optuna resumed with the same sampler seed replays the random start-up trials -> seed offset by the number of trials.
* `RetryFailedTrialCallback` is deprecated since Optuna 4.9 (works until 6) -> requirements pin `optuna<6`.
* LambdaLR resets the lr when it is constructed -> the saved lrs are re-applied on resume (exact-resume test).
* Windows PowerShell 5.1: native stderr + `$ErrorActionPreference = "Stop"` throws -> scripts check `$LASTEXITCODE`.
* `predict_croptype.py` in the package must add its own folder to `sys.path` (works with `python -I`).

## Pending

1. Test B of the other five runs was not computed; add it if the pick is ever questioned. The GPU pipeline itself is
   finished: six models, ranking, pick, Test B of the picked run, production fit and self-tested package
   (2026-11-30 16:51).
2. Add the Colab final-test results (`colab_final_results.zip` on Google Drive, run 2026-11-29/30) to
   `outputs/logs/reproduction/` when available - it trains InceptionTime, OmniScaleCNN, LSTM, StarRNN, Transformer,
   DuPLO, Presto and the CONUS Transformer on the same splits.
3. Optional reruns: light final test with the GRU 15k / TempCNN 14k fix; the light paper notebooks (never run).
4. Hand the production package to the web app (`geocrop` Django project) together with the cropland package. The
   package is built and self-tested: `outputs/model/production/croptype_model.zip` (local, 1.2 MB, sha256 in
   `croptype_model_manifest.json`), InceptionTime from `final_inceptiontime_A_hpo`, epoch 20. Interface: 77 values
   per pixel (7 months x 11 bands, month-major, reflectance 0-1) -> CDL code, 9999 other crops, 0 gated out.

## History

* 2026-11-16: crop-type papers collected (instructor's list). 2026-11-26: screening (Paper 1 removed: data not public).
* 2026-11-27/29: Kaggle notebooks for Papers 2-5 and the final test; 12 h guards, resume from result zips.
* 2026-11-29: light-model search (`3_Croptype_Light`, 4 papers) and light final test; Colab and local final notebooks.
* 2026-11-30: this repository: own pipeline with HPO, exact resume, validation exports, Test A / B, ranking, package.
  Verified on the laptop CPU with the real data (see README.md "Status").
* 2026-11-30 (GPU PC, 13:50-16:20): data inspected (1,821,669 cropland pixels, matches the reference), then HPO ->
  train -> validate -> Test A for all six models (13:50-16:47), then Test B of the picked run, the ranking over 19
  models and the production pick (16:48): best TempCNN 0.6986, picked InceptionTime 0.6912 by the lightest-tied rule.
  16:48-16:51: production fit of the pick and the self-tested package (max probability difference to the repository
  predictor 7.75e-7). First complete end-to-end GPU run of the repository.
