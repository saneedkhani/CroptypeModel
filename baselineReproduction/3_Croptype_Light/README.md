> **Copied record** from the FYP folder `Cropland_Croptype/3_Croptype_Light/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# GeoCrop - Crop type, light models: research summary

_Last updated: 2026-11-29_

## 1. Goal
Second crop-type search (after `2_Croptype`), **light models only**: LSTM / GRU / very small temporal networks (9k-15k weights) and machine-learning classifiers (Random Forest, Extra Trees, ridge). Heavier models in these papers (ConvTran, TAE and the ~150k-weight versions, the deep models of MONSTER) are left out on purpose. The rule is the same as before: a paper is kept only if its **code and its dataset are both public**; each kept paper gets a Kaggle notebook that reproduces its models on its own data, and the models then join the final test on our 2022 dataset.

## 2. Folder format (same as `2_Croptype`)
```
3_Croptype_Light/
|-- README.md               this file
|-- BEST_MODEL_SUMMARY.md   best model per paper (filled after the Kaggle runs)
|-- Papers/                 paper PDFs
|-- Paper_1/ ... Paper_4/  one folder per kept paper
|   |-- README.md           paper, link, data, models, paper results, how to run
|   |-- Datasets/           (data is downloaded inside the Kaggle notebooks)
|   |-- Notebook/           Kaggle notebook
|   `-- Result/             results zip downloaded from Kaggle
```

## 3. Paper screening (checked 2026-11-29)
| # | Paper | Light models | Code | Dataset | Decision |
|---|---|---|---|---|---|
| 1 | Tseng et al. 2021 - CropHarvest (NeurIPS Datasets & Benchmarks) | Random Forest, LSTM (random / pre-trained / MAML) | Yes - [nasaharvest/cropharvest](https://github.com/nasaharvest/cropharvest) `benchmarks/` | Yes - CropHarvest (Zenodo, via the package) | **Kept** |
| 2 | Sainte Fare Garnot & Landrieu 2020 - L-TAE (ECML-PKDD AALTD) | L-TAE 9k, GRU 15k, TempCNN 14k (smallest configurations), Random Forest | Yes - [VSainteuf/lightweight-temporal-attention-pytorch](https://github.com/VSainteuf/lightweight-temporal-attention-pytorch) | Yes - S2-Agri Pixel-Set, [Zenodo 5815488](https://zenodo.org/records/5815488) (10.8 GB) | **Kept** |
| 3 | Russwurm et al. 2023 - ELECTS (ISPRS JPRS 196) | LSTM with early-stopping head | Yes - [MarcCoru/elects](https://github.com/MarcCoru/elects) | Yes - BreizhCrops, BavarianCrops (authors' S3 downloads) | **Kept** |
| 4 | Dempster et al. 2025 - MONSTER benchmark (arXiv 2502.15122) | Extra Trees, QUANT, Hydra (ridge) - machine learning only | Yes - [Navidfoumani/monster](https://github.com/Navidfoumani/monster) | Yes - TimeSen2Crop on [Hugging Face](https://huggingface.co/datasets/monster-monash/TimeSen2Crop) | **Kept** |
| 5 | Weikmann et al. 2021 - TimeSen2Crop (IEEE JSTARS) | LSTM, TempCNN, Transformer | **No** | Yes - [Zenodo 4715631](https://zenodo.org/records/4715631) | Removed (no code); its dataset is used through Paper 4 |
| 6 | Kondmann et al. 2021 - DENETHOR (NeurIPS Datasets & Benchmarks) | Random Forest, PSE-LTAE | Yes - [lukaskondmann/DENETHOR](https://github.com/lukaskondmann/DENETHOR) | Yes - [Source Cooperative](https://source.coop/esa/fusion-competition) | Candidate - the data is now stored per date, the code expects the old zip files; needs a data rebuild first (not done) |

## 4. Models and paper results
- **Paper 1 (CropHarvest, Table 3, AUC ROC / F1, 10 seeds):** Kenya RF 0.578/0.559, LSTM random 0.329/0.782, pre-trained 0.694/0.819, MAML 0.729/0.828; Brazil RF 0.941/0.000, random 0.898/0.764, pre-trained 0.820/0.619, MAML 0.831/0.496; Togo RF 0.892/0.756, random 0.861/0.720, pre-trained 0.894/0.713, MAML 0.878/0.662.
- **Paper 2 (S2-Agri, Table 1, OA / mIoU, 5-fold CV, ~150k weights):** PSE+L-TAE 94.3/51.7, PSE+TAE 94.2/50.9, GRU 93.8/48.1, TempCNN 93.3/47.5, Random Forest 91.6/32.5; L-TAE with 9k weights beats TAE 110k, TempCNN 700k and GRU 3M in mIoU (Fig. 2).
- **Paper 3 (ELECTS, BreizhCrops test FRH04):** ELECTS-LSTM accuracy 0.80, kappa 0.74, earliness 0.68 (decision ~June 7); baselines RF 0.78/0.69, TempCNN 0.79/0.73, LSTM 0.80/0.74. BavarianCrops (alpha 0.4-0.6): accuracy 0.80-0.85.
- **Paper 4 (MONSTER, TimeSen2Crop accuracy, 5 folds):** ConvTran 0.959, TempCNN 0.928, HInceptionTime 0.907, FCN 0.864, QUANT 0.790, Extra Trees 0.784, Hydra 0.591.

Light-model picture from the papers: on small and medium data a Random Forest or an LSTM is competitive (Papers 1, 3); small attention models (L-TAE 9k, ConvTran) give the best accuracy per weight (Papers 2, 4); tree ensembles on raw series (ET, QUANT) are fast but clearly behind the deep models on the large TimeSen2Crop set.

## 5. Notebooks (Kaggle, one run each, results zip at the end)
| Paper | Notebook | Kaggle settings | Expected time |
|---|---|---|---|
| 1 | `Paper_1/Notebook/CropHarvest_Tseng2021_Light_Kaggle.ipynb` | Accelerator None, Internet On | a few hours (MAML is the longest) |
| 2 | `Paper_2/Notebook/LTAE_Garnot2020_Light_Kaggle.ipynb` | GPU T4 x2, Internet On | 3 light models x 5 folds: ~15-20 h, 2 sessions (fold 1 of every model first; `FOLDS=[1]` = one session) |
| 3 | `Paper_3/Notebook/ELECTS_Russwurm2023_Light_Kaggle.ipynb` | GPU T4 x2, Internet On | BreizhCrops a few hours, BavarianCrops minutes |
| 4 | `Paper_4/Notebook/MONSTER_Dempster2025_Light_Kaggle.ipynb` | GPU T4 x1, Internet On | ET + Hydra ~3 h; QUANT ~2-4 h per fold -> all 5 folds 1-2 sessions |

All four have the same 12 h protection as before: a job starts only if it can finish, a stopped job is not recorded, and a run is resumed by adding its output as an input.

**Testing status:** checked for syntax and against the authors' code; **not run locally** (running the downloaded code locally was blocked by the safety check, and the D: drive is full). The first Kaggle run of each notebook is the real test - send me any error.

## 6. Next
1. Run the 4 notebooks on Kaggle and put each zip in its `Result/` folder.
2. Add the light models (L-TAE 9k, GRU 15k, TempCNN 14k, ELECTS-LSTM, CropHarvest LSTM, QUANT / ET, Hydra) to the crop-type final test on our 2022 dataset.
