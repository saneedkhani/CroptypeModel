> **Copied record** from the FYP folder `Cropland_Croptype/Croptype_Final_Colab/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Crop-type final test on Colab - lightest to heaviest, ranking, production model

Notebook: `Notebook/GeoCrop_CropType_Final_Colab.ipynb`

## What it does
1. Downloads the GeoCrop 2022 dataset from **Kaggle** (Kaggle API) and uses the same cropland pixels, 34 classes and splits as all earlier final tests.
2. Measures every model's size (learned parameters) and runs Test A **from the lightest to the heaviest**, independent of the paper.
3. Uses **one Random Forest** only (500 trees, depth 25).
4. Ranks the models (macro F1), checks which are statistically tied with the best (bootstrap over the 34 classes), and runs Test B (leave one area out) for the top 4 and the production pick.
5. **Production pick** (`PROD_RULE = "lightest_tied"`): the lightest model tied with the best. `PROD_RULE = "best"` takes the top score instead.
6. Re-trains the pick on all labelled pixels and writes the package `croptype_model/` + `croptype_model.zip`, then tests that the package loads and predicts the same as the notebook.

Models: Hydra; PSE + L-TAE 9k, GRU 15k, TempCNN 14k; ELECTS-LSTM; CropHarvest LSTM; LSTM, StarRNN, TempCNN, Transformer, MS-ResNet, InceptionTime, OmniScaleCNN; DuPLO; Extra Trees; QUANT; Random Forest; Presto (+ logistic regression, fine-tuned); CONUS Transformer. The exact size order is printed in cell 5 (`model_order_by_size.csv`).

## Production package (`croptype_model.zip`)
- `croptype_model.py`: `load_model().predict(X, cropland_prob=..., cropland_threshold=0.35)` -> CDL codes + confidence. X = (N, 77) = 7 months x 11 values, month-major, reflectance 0-1.
- `predict_croptype.py`: composite GeoTIFF (77 bands, as for the cropland package) + cropland map -> crop-type GeoTIFF.
- **Cropland gate:** a pixel gets a crop type only if the cropland model's probability is **at least 0.35**; pixels below are ignored (code 0). Change it with `--cropland-threshold`.
- `model/` (weights, classes.json, meta), `src/` (authors' model code), `model_card.json`, `README_DEPLOY.md`, `requirements.txt`. Runs on CPU.
- Pipeline: `predict_cropland.py` (cropland package) -> `predict_croptype.py --cropland cropland.tif`.

## How to run (Colab)
1. In the first code cell set `KAGGLE_DATASET = "your-kaggle-username/geocrop-2022-dataset"` (owner/slug from the dataset URL on Kaggle).
2. Kaggle API token: kaggle.com -> Settings -> API -> generate a token. In Colab open **Secrets** (key icon), add a secret named `KAGGLE_API_TOKEN` with the token as its value and switch on Notebook access. Never paste the token into the notebook, a file in the project, or a chat. (The older `kaggle.json` key also works: secrets `KAGGLE_USERNAME` + `KAGGLE_KEY`.)
3. Optional: put earlier result zips in `MyDrive/geocrop/input/`; models that already finished are skipped.
4. Runtime -> **T4 GPU** -> Run all. Results are saved to `MyDrive/geocrop/final_outputs/`. If Colab disconnects, run all again and it resumes.
5. Download `MyDrive/geocrop/colab_final_results.zip` and `MyDrive/geocrop/croptype_model.zip` into `Result/`.

## Status
Syntax-checked. The data, split, results and time-limit cells are the same as the tested Kaggle final tests. The Kaggle download, size ordering, ranking and packaging cells are new and **not run yet**; the first Colab run is the real test.
