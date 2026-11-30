> **Copied record** from the FYP folder `Cropland_Croptype/2_Croptype/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# GeoCrop - Crop type model selection: research summary

_Last updated: 2026-11-26_

## 1. Goal

GeoCrop FYP: choose the best **crop type classification model**.

Method given by our instructor:
1. Collect 7-8 papers that predict crop type.
2. Keep only papers whose **code and dataset are both publicly available**.
3. Extract the models each paper uses and reproduce them (Kaggle notebooks).
4. Store everything in the folder format below (same layout as `1_Cropland`).
5. At the end, run all the extracted models on **our own dataset** and confirm which one suits crop type mapping best.

## 2. Folder format

```
2_Croptype/
|-- README.md               this file: all research in one place
|-- BEST_MODEL_SUMMARY.md   best model per paper dataset (one section per paper)
|-- Papers/                 paper PDFs: 02_...pdf to 08_...pdf
|-- Paper_2/ ... Paper_5/  one folder per paper (Papers 6-8: Random Forest settings only, see section 4)
|   |-- README.md           paper, link, data used, deviations, results
|   |-- Datasets/           data files (CSV, extracted features)
|   |-- Notebook/           scripts and Kaggle notebooks
|   `-- Result/             results zip downloaded from Kaggle
```

Paper numbers follow the instructor's PDF list. Paper 1 was removed (see section 3), so the folders run from Paper 2 to Paper 8.

## 3. Paper screening (code and dataset availability)

Checked online on 2026-11-26.

| # | Paper | Code | Dataset | Decision |
|---|---|---|---|---|
| 1 | Pelletier 2019 - TempCNN ([doi](https://doi.org/10.3390/rs11050523)) | Yes - [charlotte-pel/temporalCNN](https://github.com/charlotte-pel/temporalCNN) | **No** - 46 Formosat-2 images (2006, Toulouse) with French farmer-declaration labels; the authors state the data "cannot be distributed" (only a small subsample is in the repo) | **REMOVED** |
| 2 | Russwurm 2019 - BreizhCrops ([arXiv](https://arxiv.org/abs/1905.11893)) | Yes - [dl4sits/BreizhCrops](https://github.com/dl4sits/BreizhCrops) | Yes - BreizhCrops (Sentinel-2, Brittany), downloaded by the `breizhcrops` Python package | Kept |
| 3 | Russwurm & Korner 2020 - Self-attention ([arXiv](https://arxiv.org/abs/1910.10536)) | Yes - [MarcCoru/crop-type-mapping](https://github.com/MarcCoru/crop-type-mapping) | Yes - BavarianCrops on [Zenodo 5707142](https://zenodo.org/record/5707142) (`bash download.sh dataset`) | Kept |
| 4 | Tseng 2023 - Presto ([arXiv](https://arxiv.org/abs/2304.14065)) | Yes - [nasaharvest/presto](https://github.com/nasaharvest/presto) (pretrained weights included) | Yes - CropHarvest, S2-Agri and other public benchmarks | Kept |
| 5 | Zhang 2025 - CONUS Transformer ([doi](https://doi.org/10.1016/j.rse.2025.114950)) | Yes - [hankui/In-season-crop-type-mapper](https://github.com/hankui/In-season-crop-type-mapper) (TensorFlow) | Yes - model + training data on [Zenodo 14715402](https://zenodo.org/records/14715402) (about 8.4 GB) | Kept |
| 6 | Li 2024 - In-season CDL, RF ([doi](https://doi.org/10.1109/TGRS.2024.3361895)) | Yes - [huiliterry/AutomatedMapping](https://github.com/huiliterry/AutomatedMapping) (Google Earth Engine + Python) | Rebuilt from public sources - the code builds training labels from public CDL "trusted pixels" + Sentinel-2/Landsat 8-9 on GEE; no ready-made training set is shared | Kept (with note) |
| 7 | Li 2026 - 10 m in-season CDL ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13184328/)) | Yes - same repo as Paper 6 | Yes - output maps on Zenodo ([17456018](https://zenodo.org/records/17456018), [17457566](https://zenodo.org/records/17457566), [17494692](https://zenodo.org/records/17494692)); training data rebuilt from public CDL + imagery | Kept |
| 8 | Tran 2022 - 10 m crop type S2 + CDL ([doi](https://doi.org/10.1016/j.jag.2022.102692)) | Yes - [khuonghtran/CropMapping_RandomForest](https://github.com/khuonghtran/CropMapping_RandomForest) | Rebuilt from public sources - 2019 Sentinel-2 + 30 m CDL; no ready-made training set is shared | Kept (with note) |

Notes:
- If a downloadable, ready-made dataset is required, Papers 6 and 8 would also have to go (5 papers left).
- Papers 6 and 7 validated their maps with Nebraska/Iowa ground-truth fields that are not public; their training data can still be rebuilt.
- Paper 8's download script uses the old SciHub API, which has shut down; use Copernicus Data Space or GEE instead.
- Papers 5 and 7 have very large files (8-14 GB); use a subset on Kaggle.

## 4. Models used in each paper

Numbers are those reported in the papers, not our reproduction.

### Paper 1 - TempCNN (removed, for reference)
Compared RF, MLP, RNN, two CNN variants and TempCNN. Best: **TempCNN, OA 93.45 %** (Table 3; the RF and MLP rows were unclear in the PDF layout).

### Paper 2 - BreizhCrops
| Model | Type | OA (paper) |
|---|---|---|
| Random Forest | ML | 0.77-0.78 |
| TempCNN | CNN | 0.79 |
| MS-ResNet | CNN | 0.77-0.78 |
| InceptionTime | CNN | 0.77-0.79 |
| OmniScaleCNN | CNN | 0.73-0.77 |
| LSTM | RNN | 0.80 |
| StarRNN | RNN | 0.79 |
| **Transformer** | Attention | **0.80**, highest average accuracy (0.58-0.59); 0.80-0.81 in cross-region tests |

Best: **Transformer** (LSTM very close).

### Paper 3 - Self-attention (raw data, 23 classes)
| Model | OA | Kappa | Class-mean F1 |
|---|---|---|---|
| Random Forest | 0.71 | 0.53 | 0.18 |
| LSTM-RNN | 0.81 | 0.71 | 0.43 |
| **Transformer** | 0.80 | 0.71 | **0.45** |
| DuPLO | 0.79 | 0.68 | 0.34 |
| MS-ResNet | 0.79 | 0.69 | 0.44 |
| TempCNN | 0.79 | 0.67 | 0.36 |

Best: **Transformer / LSTM** on raw data (Transformer has the best F1: 0.45 for 23 classes, 0.64 for 12 classes). On preprocessed data all models are close (OA 0.83-0.86).

### Paper 4 - Presto (CropHarvest: maize Kenya, coffee Brazil, cropland Togo)
| Model | Mean F1 |
|---|---|
| Random Forest | 0.441 |
| MOSAIKS-1D + regression | 0.738 |
| TIML (meta-learning) | 0.802 |
| **Presto** (pretrained transformer + linear head) | **0.835** |

Also compared with SITS-Former on S2-Agri100 crop types.

### Paper 5 - CONUS Transformer
**Transformer** (time-series transformer based on CRIT), trained on more than 1 million HLS time series labelled from CDL 2016-2022, 37 crop types. The other models it was compared with are not confirmed yet (paper is paywalled; check the PDF).

### Paper 6 - Li 2024
**Random Forest only** (no comparison). Corn F1 0.911 (Nebraska) / 0.845 (Iowa); soybean F1 0.959 / 0.969 (end of July 2022).

### Paper 7 - Li 2026
**Random Forest only** (100 trees, 1,000 samples per class per tile). Improved 10 m version of the Paper 6 pipeline.

### Paper 8 - Tran 2022
**Random Forest only**. OA 94 % (South Dakota), 83 % (California), as cited by Paper 7.

## 5. Combined model list (duplicates removed)

| Model | Type | Papers | Code source |
|---|---|---|---|
| Random Forest | ML | 2, 3, 4, 6, 7, 8 | scikit-learn |
| TempCNN | CNN | 2, 3 (and 1) | BreizhCrops package |
| MS-ResNet | CNN | 2, 3 | BreizhCrops package |
| InceptionTime | CNN | 2 | BreizhCrops package |
| OmniScaleCNN | CNN | 2 | BreizhCrops package |
| LSTM | RNN | 2, 3 | BreizhCrops package |
| StarRNN | RNN | 2 | BreizhCrops package |
| Transformer | Attention | 2, 3, 5 | BreizhCrops package; CRIT version in Paper 5 repo |
| DuPLO | CNN + RNN | 3 | Paper 3 repo |
| Presto | Pretrained transformer | 4 | Paper 4 repo |

Across the papers, the **Transformer** comes out best or tied for best (Papers 2, 3, 5), with **LSTM** close behind; **Presto** is best on CropHarvest. Random Forest is the most common baseline.

## 6. Final step: run all models on our own dataset

### How to run them
- **BreizhCrops package** (`pip install breizhcrops`): 7 models (TempCNN, MS-ResNet, InceptionTime, OmniScaleCNN, LSTM, StarRNN, Transformer) with the same input shape `(time steps x bands)`. If our data is in that shape, all 7 can be trained in one notebook.
- **Random Forest**: scikit-learn on the same data, flattened.
- **Presto**: needs its expected Sentinel-1/Sentinel-2 bands and months; fine-tune it, or train a small classifier on its embeddings.
- **Paper 5 Transformer (CRIT)**: built for HLS data; use only if our data is HLS. Otherwise the BreizhCrops Transformer covers the same idea.

### Rules for a fair comparison
1. Same train / validation / test split for every model, preferably split by region or field (no neighbouring pixels in both train and test).
2. Same input bands and dates for every model.
3. Same metrics: overall accuracy, macro F1, kappa, and F1 per crop class (macro F1 matters most when some crops are rare).
4. Same tuning effort for each model; 3 runs with different random seeds, report mean +/- standard deviation.
5. Also record training time and number of parameters (Kaggle GPU limits).

### Shortlist if Kaggle time is limited
**Random Forest, TempCNN, LSTM, Transformer, Presto**: covers every model family and includes the best models from the papers.

### Our dataset (answers to the open questions)
- **Sensor:** Sentinel-2 L2A, 10 bands (B02 B03 B04 B05 B06 B07 B08 B8A B11 B12) + NDVI, monthly median of cloud-masked observations, April-October 2022 = **7 time steps x 11 values** (the `(time steps x bands)` shape the BreizhCrops models take).
- **Samples:** pixel level, 30 m CDL grid; 8 US areas x 300,000 uniformly sampled pixels; each pixel has `cdl_code` (the CDL 2022 class) and `block_id` (256 x 256 px spatial block) for spatial splits.
- **Classes:** 1,821,669 cropland pixels in 80 CDL crop classes. The top 5 classes cover 60 % of them, the top 10 cover 81 %, the top 15 cover 90 %.
- **Format:** Parquet tables `train_aoiN.parquet` (the same files as the cropland test) + 77-band GeoTIFF composites per area.

Main classes (pixels in the sample, and in how many of the 8 areas the class has at least 1,000 pixels):

| CDL class | Pixels | Share of cropland | Areas with >= 1,000 px |
|---|---|---|---|
| Soybeans | 358,588 | 19.7 % | 5 |
| Corn | 332,585 | 18.3 % | 6 |
| Winter Wheat | 158,934 | 8.7 % | 3 |
| Canola | 126,974 | 7.0 % | 3 |
| Cotton | 115,665 | 6.3 % | 2 |
| Spring Wheat | 96,966 | 5.3 % | 3 |
| Almonds | 79,593 | 4.4 % | 1 |
| Alfalfa | 77,744 | 4.3 % | 5 |
| Durum Wheat | 73,955 | 4.1 % | 1 |
| Fallow/Idle Cropland | 52,750 | 2.9 % | 5 |
| Rye | 46,114 | 2.5 % | 1 |
| Rice | 36,512 | 2.0 % | 1 |
| Other Hay/Non Alfalfa | 30,169 | 1.7 % | 4 |

**Consequence for the final test:** crop types are regional. Almonds, Durum Wheat, Rye, Rice and Potatoes each occur in only one area, so a leave-one-area-out test (as used for cropland) cannot score them: the model never sees them in training. Two options:
1. Spatial-block split inside all 8 areas (train / validation / test on different 256 px blocks): every class can be scored; tests new fields in known regions.
2. Leave-one-area-out restricted to classes found in at least 3 areas (Soybeans, Corn, Winter Wheat, Canola, Spring Wheat, Alfalfa, Fallow, Other Hay, Peas, Triticale) plus an "other crop" class: tests new regions.

## 7. Open items
- Download the PDFs into `Papers/` (Papers 7 and 8 must be fetched by hand).
- Paper 5: fill in the other models it compared, from its PDF.
- Paper 8: read its data availability statement in the PDF (publisher page blocked automated access).
- Fill the reproduction results in each `Paper N/README.md` and in `BEST_MODEL_SUMMARY.md`.

## 8. Sources
- Paper pages and repositories linked in section 3.
- [Zenodo 14715402 - CONUS crop type mapper model and training data](https://zenodo.org/records/14715402)
- [Zenodo 5707142 - BavarianCrops](https://zenodo.org/record/5707142)
- [Paper 7 full text on PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13184328/)
- [GMU JSSR version of Paper 6](https://journals.gmu.edu/jssr/article/view/3876)
- [Paper 8 record on DOAJ](https://doaj.org/article/d7eaa73c11504f89a6945666a96ca420)
- [TempCNN arXiv version](https://arxiv.org/abs/1811.10166)
