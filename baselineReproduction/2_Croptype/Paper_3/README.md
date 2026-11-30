> **Copied record** from the FYP folder `Cropland_Croptype/2_Croptype/Paper 3/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Paper 3 - Russwurm & Korner 2020 - Self-attention

Paper: Russwurm & Korner (2020). Self-attention for raw optical Satellite Time Series Classification. ISPRS Journal of Photogrammetry and Remote Sensing 169, 421-435 (arXiv 1910.10536).
Link: https://arxiv.org/abs/1910.10536 · Code: https://github.com/MarcCoru/crop-type-mapping (commit fcc0401, clone in `Notebook/crop-type-mapping` for reference)
PDF: Papers/03_Russwurm2020_SelfAttention_SITS.pdf

## Data
BavarianCrops (Zenodo 5707142), downloaded inside the Kaggle notebook (nothing stored locally): raw Sentinel-2 L1C time series (13 bands) of 121,496 field parcels in three Bavarian regions (Hollfeld, Krumbach, Bavarian Forest); 23-class and 12-class mappings; spatial block split train / valid / test (4:1:1). The tuning results and the authors' trained models come from `models.zip` on the same record.
The paper's "pre" rows use a commercial preprocessed dataset (GAF) that is not public; only the "raw" rows are reproduced.

## What is reproduced (paper Table 1, raw rows)

| Model | 23 classes: kappa / OA / class-mean F1 | 12 classes: kappa / OA / F1 |
|---|---|---|
| Random Forest | 0.53 / 0.71 / 0.18 | 0.62 / 0.80 / 0.34 |
| LSTM-RNN | 0.71 / 0.81 / 0.43 | 0.83 / 0.90 / 0.63 |
| Transformer | 0.71 / 0.80 / 0.45 | 0.82 / 0.89 / 0.64 |
| DuPLO | 0.68 / 0.79 / 0.34 | 0.78 / 0.87 / 0.51 |
| MS-ResNet | 0.69 / 0.79 / 0.44 | 0.78 / 0.87 / 0.55 |
| TempCNN | 0.67 / 0.79 / 0.36 | 0.71 / 0.83 / 0.41 |

Deep models: mean of 3 runs (best, 2nd and 3rd hyperparameter sets from the authors' tuning tables, seeds 0, 1, 2); reported epoch = best test kappa (authors' `parse_run`).

## How it is reproduced
The authors' whole `src/` folder is written into the notebook and imported unchanged: data loading and cleaning (`BavarianCropsDataset`), models, hyperparameters, optimisers (Transformer with warm-up), `Trainer` (up to 150 epochs, early stopping), DuPLO (`train_duplo.py`) and the Random Forest search (`random_forest.py`, `utils/data2numpy.py`).

Compatibility fixes only (library changes since 2019; data and method unchanged), listed in `PATCHES` in the notebook:
- numpy >= 1.24: uneven-length series saved with `dtype=object`.
- pandas 2: `DataFrame.append` -> `pd.concat`.
- scikit-learn >= 1.3: `max_features='auto'` -> `'sqrt'` (identical for classifiers).
- DuPLO falls back to CPU without a GPU; `visdom` (live plots) replaced by an empty stand-in.

Other notes:
- DuPLO: the authors' script trains one batch per "epoch" (1,500 iterations) and keeps the model with the lowest validation loss; the notebook then scores that model on the test partition (the script itself stops at validation).
- Random Forest: the authors' 300-setting random search (3-fold CV, macro F1) on up to 500 series per class, scored on a uniform test sample (their code); the full test set is reported as an extra.
- Optional, off by default: the authors' released trained models on the same test parcels. Loading them needs `torch.load(weights_only=False)`, which runs code stored in the file (old pandas objects inside), so it is opt-in (`RUN_AUTHORS_MODELS=True`).

## Notebooks and how to run (start both at the same time; no manual steps)
1. `Notebook/SelfAttention_Russwurm2020_Kaggle.ipynb` - Accelerator **GPU T4 x2**, Internet **On**: 24 deep-model runs + DuPLO, two at a time (one per GPU) -> `selfattention_paper3_results.zip` (estimated 7-9 h).
2. `Notebook/SelfAttention_Russwurm2020_RF_CPU_Kaggle.ipynb` - Accelerator **None** (CPU), Internet **On**: the authors' 300-setting Random Forest search for 23 and 12 classes -> `selfattention_paper3_rf_results.zip` (estimated several hours per class set).
- Each downloads the data itself; no input dataset; Save Version -> Save & Run All. Nothing new starts after 10.5 h; anything that did not fit is listed as "not run". Put both zips in `Result/`.

Tested locally on 360 real parcel files from the record (tiny settings: 2 epochs, 5 DuPLO iterations, 2 RF settings): all models, DuPLO, the Random Forest and the results zip run end to end for both class sets. Run times on Kaggle are estimates.

- **12 h safety:** a run starts only if its expected time ends before 11.2 h, and training stops at 11.2 h (patch in `utils/trainer.py`). The Random Forest search uses the authors' 300 random settings (same sampling, 3-fold CV, macro F1) but evaluates them one by one for at most `RF_HOURS` = 4.5 h per class set (all 300 would take far more than 12 h); the number of settings tried is saved. Resume: add an earlier output as an input.

## Results
(to fill after the Kaggle runs)
