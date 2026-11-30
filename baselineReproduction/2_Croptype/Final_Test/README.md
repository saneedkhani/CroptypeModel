> **Copied record** from the FYP folder `Cropland_Croptype/2_Croptype/Final_Test/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Crop-type final test - every paper model on our 2022 dataset

Notebook: `Notebook/GeoCrop_CropType_Final_Test_Kaggle.ipynb`

## How to run (Kaggle)
1. Input: the 8 `train_aoiN.parquet` files (`1_Cropland/Project_Dataset_2022/Upload_to_Kaggle/geocrop-2022-dataset/`, the same Kaggle dataset as the cropland test) or the 8 `geocrop_2022_areaN.zip`.
2. Accelerator **GPU T4 x2**, Internet **On**. Save Version -> Save & Run All.
3. Download `croptype_final_results.zip` and put it in `Result/`.
- **12 h safety:** a model starts only if its expected time (from earlier runs, else a safe guess) ends before 10 h; the results zip is rewritten after every model, so a stopped run still has all finished results.
- If some models are listed as "not started", add this version's output as an input and run again; finished models are skipped.
- Test B: top 4 models of Test A + the best Random Forest, 4,000 train px per class, model by model (all 8 areas each).

## What it does
- Only cropland pixels (1.82 M). 33 CDL crops with >= 2,000 px + "Other crops".
- **Test A (decides the winner):** 256 px blocks of every area split 70 / 10 / 20 % (train / val / test); up to 10,000 train px per class.
- **Test B (extra):** leave one area out, crops present in >= 3 areas; top 4 models of Test A + the Random Forests.
- Models: Paper 2 (7 deep models + RF), Paper 3 (DuPLO + RF random search), Paper 4 (Presto + LR / + RF / fine-tuned / random init), Paper 5 (authors' Transformer trained on our data), Papers 6-8 (their Random Forests).
- Main metric: macro F1. Also OA, kappa, weighted F1, per-class F1, time.

## Tested locally
Full run on our real data with tiny settings (300 px per class, 1 epoch): every part runs - all Random Forests, all 8 deep models, all 4 Presto models, Test B on 8 areas, tables, plots, zip (0.23 h). Paper 5 not tested locally (no TensorFlow here); if its setup fails on Kaggle it is skipped, the rest continues.
Smoke-test scores are not meaningful (deep models had 1 epoch).
