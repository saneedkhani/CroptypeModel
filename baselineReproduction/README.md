# baselineReproduction/ - paper reproductions and the earlier final tests

These notebooks follow the instructor's method: collect crop-type papers whose **code and dataset are both public**,
reproduce each paper's models on its own data, then test every model on our 2022 dataset and select the best. They
were written for Kaggle / Colab (data is downloaded inside the notebooks, never stored locally) and are kept here as the
record of that work. The repository's own production pipeline (`src/`) re-implements the strongest architectures and
trains them with HPO, checkpoints and the same Test A / Test B splits.

## Contents

| Folder | Paper / purpose | Models | Notebook |
|---|---|---|---|
| `2_Croptype/Paper_2` | Russwurm et al. 2019, BreizhCrops | TempCNN, MS-ResNet, InceptionTime, OmniScaleCNN, LSTM, StarRNN, Transformer, Random Forest | `BreizhCrops_Russwurm2019_Kaggle.ipynb` |
| `2_Croptype/Paper_3` | Russwurm & Koerner 2020, self-attention (BavarianCrops) | Transformer, LSTM, MS-ResNet, TempCNN, DuPLO, Random Forest | `SelfAttention_Russwurm2020_Kaggle.ipynb`, `..._RF_CPU_Kaggle.ipynb` |
| `2_Croptype/Paper_4` | Tseng et al. 2023, Presto | pretrained Presto + linear / RF head, fine-tuned | `Presto_Tseng2023_Kaggle.ipynb` |
| `2_Croptype/Paper_5` | Zhang et al. 2025, CONUS Transformer | Transformer (TensorFlow) | `Zhang2025_CONUS_Transformer_Kaggle.ipynb` |
| `2_Croptype` Papers 6-8 | Li 2024, Li 2026, Tran 2022 | Random Forest settings only (see `2_Croptype/README.md`, section 4) | - |
| `2_Croptype/Final_Test` | all models of Papers 2-8 on our 2022 dataset | | `GeoCrop_CropType_Final_Test_Kaggle.ipynb` (+ `_CONTINUE_`) |
| `3_Croptype_Light/Paper_1` | Tseng et al. 2021, CropHarvest | Random Forest, LSTM | `CropHarvest_Tseng2021_Light_Kaggle.ipynb` |
| `3_Croptype_Light/Paper_2` | Garnot & Landrieu 2020, L-TAE | PSE + L-TAE 9k, GRU 15k, TempCNN 14k, Random Forest | `LTAE_Garnot2020_Light_Kaggle.ipynb` |
| `3_Croptype_Light/Paper_3` | Russwurm et al. 2023, ELECTS | early-classification LSTM | `ELECTS_Russwurm2023_Light_Kaggle.ipynb` |
| `3_Croptype_Light/Paper_4` | Dempster et al. 2025, MONSTER | Extra Trees, QUANT, Hydra | `MONSTER_Dempster2025_Light_Kaggle.ipynb` |
| `3_Croptype_Light/Final_Test` | the light models on our 2022 dataset | | `GeoCrop_Light_Models_Final_Test_Kaggle.ipynb` |
| `Croptype_Final_Colab` | every model lightest to heaviest, one Random Forest, ranking, production package (Colab + Drive) | | `GeoCrop_CropType_Final_Colab.ipynb` |
| `Croptype_Final_Local` | the same test for a local GPU PC (no session limit) | | `GeoCrop_CropType_Final_Local.ipynb` |

Each copied README starts with a note on where it came from; their contents are the records written at the time.

## Results on our dataset so far (Test A macro F1, 400,000 held-out pixels, 34 classes)

Full tables, per-class F1 and Test B: `outputs/logs/reproduction/` (CSV / JSON) and `outputs/figs/reproduction/`.

| Model | Source run | Test A macro F1 | OA | Test B mean macro F1 |
|---|---|---|---|---|
| MS-ResNet (BreizhCrops) | 2_Croptype final, Kaggle run 1 | 0.6865 | 0.8472 | - |
| TempCNN (BreizhCrops) | 2_Croptype final, Kaggle run 1 | 0.6835 | 0.8493 | - |
| PSE + L-TAE 9k | 3_Croptype_Light final, Kaggle run 1 | 0.6732 | 0.8438 | 0.3198 |
| CropHarvest LSTM | 3_Croptype_Light final, Kaggle run 1 | 0.6708 | 0.8375 | 0.3225 |
| Random Forest (500 trees, depth 25) | both runs | 0.6680 | 0.8385 | 0.2911 |
| Extra Trees (MONSTER) | 3_Croptype_Light final | 0.6603 | 0.8364 | 0.2909 |
| QUANT (MONSTER) | 3_Croptype_Light final | 0.6583 | 0.8365 | 0.2953 |
| ELECTS-LSTM | 3_Croptype_Light final | 0.6521 | 0.8310 | - |
| Random Forest (Tran 2022) | 2_Croptype final | 0.6473 | 0.8225 | - |
| Random Forest (random search, Paper 3) | 2_Croptype final | 0.6141 | 0.7968 | - |
| Random Forest (Paper 7) | 2_Croptype final | 0.6126 | 0.7943 | - |
| Random Forest (Paper 6) | 2_Croptype final | 0.5997 | 0.7862 | - |
| Hydra (MONSTER) | 3_Croptype_Light final | 0.5219 | 0.7462 | - |

Bootstrap over the 34 classes (`python -m src.code.test compare`): TempCNN (95 % interval of the gap
[-0.010, +0.015]) and PSE + L-TAE 9k ([-0.002, +0.030]) are statistically tied with MS-ResNet; the CropHarvest LSTM
is just outside ([+0.000, +0.033]); all tree models and ELECTS are significantly lower. Test B (a new region) is about 0.3 for every model because
many crops occur in only one or two areas. Not yet run on our data: InceptionTime, OmniScaleCNN, LSTM, StarRNN,
Transformer, DuPLO, Presto, CONUS Transformer (CPU time limits on Kaggle) and GRU 15k / TempCNN 14k (fixed after run 1).
The Colab / local final notebooks run them on a GPU; `src/` covers TempCNN, MS-ResNet, LSTM/GRU, Transformer,
InceptionTime and L-TAE natively.

## Third-party code

`2_Croptype/Paper_2` embeds the BreizhCrops model files (GPL-3.0) and `2_Croptype/Paper_3` embeds the authors'
`crop-type-mapping` code (MIT); their licence texts are next to the notebooks. The other notebooks download the
authors' code at run time. See `THIRD_PARTY_NOTICES.md` in the repository root.
