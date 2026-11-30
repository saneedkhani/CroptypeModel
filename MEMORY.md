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

## Results so far (Test A macro F1, earlier Kaggle runs, same splits)

MS-ResNet 0.6865, TempCNN 0.6835, PSE + L-TAE 9k 0.6732, CropHarvest LSTM 0.6708, RF 0.6680, Extra Trees 0.6603,
QUANT 0.6583, ELECTS 0.6521, Hydra 0.5219. TempCNN and L-TAE 9k are tied with MS-ResNet (bootstrap); Test B about
0.3 for all. Details: `baselineReproduction/README.md`, `outputs/logs/reproduction/`. No GPU result of `src/` yet.

## Environment facts

* Development laptop (2026-11-30): Windows 10, 4 CPU cores, 7.9 GB RAM, **no GPU**, Python 3.12.7, PyTorch 2.12.1+cpu,
  Optuna 5.1.0; disks almost full (keep large files off it).
* GPU PC: university machine, OS not known yet. The project's earlier remote GPU was an NVIDIA RTX 4000 Ada (~20 GB)
  -> `configs/train_20gb.yaml` is chosen automatically for >= 16 GB. Record the real machine here after the first
  `python setup/check_env.py --write`.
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

1. GPU run of `setup/run_pipeline.sh` (HPO + training of the six models, Test B, production package).
2. Add the Colab final-test results (`colab_final_results.zip` on Google Drive, run 2026-11-29/30) to
   `outputs/logs/reproduction/` when available - it trains InceptionTime, OmniScaleCNN, LSTM, StarRNN, Transformer,
   DuPLO, Presto and the CONUS Transformer on the same splits.
3. Optional reruns: light final test with the GRU 15k / TempCNN 14k fix; the light paper notebooks (never run).
4. Hand the production package to the web app (`geocrop` Django project) together with the cropland package.

## History

* 2026-11-16: crop-type papers collected (instructor's list). 2026-11-26: screening (Paper 1 removed: data not public).
* 2026-11-27/29: Kaggle notebooks for Papers 2-5 and the final test; 12 h guards, resume from result zips.
* 2026-11-29: light-model search (`3_Croptype_Light`, 4 papers) and light final test; Colab and local final notebooks.
* 2026-11-30: this repository: own pipeline with HPO, exact resume, validation exports, Test A / B, ranking, package.
  Verified on the laptop CPU with the real data (see README.md "Status").
