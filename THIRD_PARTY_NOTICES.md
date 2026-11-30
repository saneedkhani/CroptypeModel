# Third-party notices

## Code included in this repository

| Where | Third-party code | Licence | Licence text |
|---|---|---|---|
| `baselineReproduction/2_Croptype/Paper_2/Notebook/BreizhCrops_Russwurm2019_Kaggle.ipynb` | model files of BreizhCrops (`dl4sits/BreizhCrops`, Russwurm et al.), embedded as strings | GNU GPL v3.0 | `baselineReproduction/2_Croptype/Paper_2/Notebook/THIRD_PARTY_LICENSE_BreizhCrops_GPL-3.0.txt` |
| `baselineReproduction/2_Croptype/Paper_3/Notebook/SelfAttention_Russwurm2020_*.ipynb` | source of `MarcCoru/crop-type-mapping` (Copyright (c) 2019 Marc Russwurm), embedded as strings | MIT | `baselineReproduction/2_Croptype/Paper_3/Notebook/THIRD_PARTY_LICENSE_crop-type-mapping_MIT.txt` |

## Code downloaded at run time (not distributed here)

The other reproduction notebooks fetch the authors' code from their public repositories when they run, for example
`nasaharvest/presto` (MIT), `nasaharvest/cropharvest`, `hankui/In-season-crop-type-mapper`,
`VSainteuf/lightweight-temporal-attention-pytorch`, `MarcCoru/elects` and `Navidfoumani/monster`, each under its own licence.

## This repository's model code

`src/code/models.py` contains implementations written for this repository from the papers' descriptions (TempCNN,
MS-ResNet, LSTM/GRU, Transformer encoder, InceptionTime, PSE + L-TAE). No third-party model code is copied into `src/`.
Some default hyperparameter values in `configs/train_config.yaml` are the published values of BreizhCrops and L-TAE.

## Data

Labels: USDA NASS Cropland Data Layer 2022. Imagery: Copernicus Sentinel-2 L2A. Both are used through the project's
Kaggle dataset `saneedullah/geocrop-2022-dataset`, which is downloaded locally and never committed.
