> **Copied record** from the FYP folder `Cropland_Croptype/3_Croptype_Light/Final_Test/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Light crop-type models - final test on our 2022 dataset

Notebook: `Notebook/GeoCrop_Light_Models_Final_Test_Kaggle.ipynb`

## What it does
Same test as `2_Croptype/Final_Test` (same cropland pixels, 34 classes, same splits), so the results can be ranked together:
- **Test A (decides the winner):** spatial blocks 70 / 10 / 20 % in all 8 areas, up to 10,000 train pixels per class; main metric macro F1 (also OA, kappa, per-class F1, time).
- **Test B:** leave one area out (crops in >= 3 areas); top 4 light models + the Random Forest.

Models (light only, authors' code): CropHarvest LSTM (L1), PSE+L-TAE 9k, PSE+GRU 15k, PSE+TempCNN 14k (L2), ELECTS-LSTM with earliness (L3), Extra Trees, QUANT, Hydra (L4), and the 2_Croptype Random Forest (500 trees, depth 25) as the common baseline.

## How to run (Kaggle)
1. Input: the GeoCrop 2022 dataset (8 `train_aoiN.parquet`). Optional: also your `croptype_final_results.zip` from the 2_Croptype test - those results (MS-ResNet, TempCNN, RF ...) then appear in the same ranking without re-running.
2. Accelerator **None** is enough (all models are light); Internet **On**; Save & Run All.
3. Download `light_final_results.zip` and put it in `Result/`.
- 12 h safety and resume as before. Optional parallel sessions: `GROUP = 1, 2, 3` (first line of the setup cell), then `GROUP = 4` with all group zips as inputs (merge + Test B).

## Status
Syntax-checked; data, split, results and time-limit code are the same as the tested 2_Croptype final test. The light-model part was **not run locally** (blocked by the safety check). The first Kaggle run is the real test.
