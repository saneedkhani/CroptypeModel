# researchPapers/ - papers and methodology

| Document | Content |
|---|---|
| [methodology.md](methodology.md) | how the crop-type model is selected and trained: data, cropland gate, Test A / Test B, metrics, ranking, HPO, production fit, leakage rules, limitations |
| [../baselineReproduction/README.md](../baselineReproduction/README.md) | the paper reproductions and the results of the earlier final tests |
| `croptype/` and `croptype_light/` | the paper PDFs (**local only** - not committed, see below) |

## Paper list

The PDFs are kept on the local machine only: `*.pdf` is in `.gitignore` because most papers may not be redistributed
and they are not needed for training. The links below point to the official pages.

### Crop-type papers (`croptype/`, instructor's list; screening in `baselineReproduction/2_Croptype/README.md`)

| File | Paper | Code | Used in |
|---|---|---|---|
| `01_Pelletier2019_TempCNN.pdf` | Pelletier, Webb & Petitjean 2019, TempCNN, Remote Sensing 11(5) 523 - [doi:10.3390/rs11050523](https://doi.org/10.3390/rs11050523) | [charlotte-pel/temporalCNN](https://github.com/charlotte-pel/temporalCNN) | removed from the reproductions (dataset not public); TempCNN architecture in `src/` |
| `02_Russwurm2019_BreizhCrops.pdf` | Russwurm et al., BreizhCrops - [arXiv:1905.11893](https://arxiv.org/abs/1905.11893) | [dl4sits/BreizhCrops](https://github.com/dl4sits/BreizhCrops) | Paper 2; TempCNN, MS-ResNet, LSTM, Transformer, InceptionTime defaults |
| `03_Russwurm2020_SelfAttention_SITS.pdf` | Russwurm & Koerner 2020, self-attention for raw satellite time series - [arXiv:1910.10536](https://arxiv.org/abs/1910.10536) | [MarcCoru/crop-type-mapping](https://github.com/MarcCoru/crop-type-mapping) | Paper 3 |
| `04_Tseng2023_Presto.pdf` | Tseng et al. 2023, Presto - [arXiv:2304.14065](https://arxiv.org/abs/2304.14065) | [nasaharvest/presto](https://github.com/nasaharvest/presto) | Paper 4 |
| `05_Zhang2025_CONUS_Transformer.pdf` | Zhang et al. 2025, CONUS in-season crop-type Transformer, Remote Sensing of Environment - [doi:10.1016/j.rse.2025.114950](https://doi.org/10.1016/j.rse.2025.114950) | [hankui/In-season-crop-type-mapper](https://github.com/hankui/In-season-crop-type-mapper) | Paper 5 |
| `06_Li2024_TGRS_InSeason_CDL.pdf` | Li et al. 2024, in-season CDL with Random Forest, IEEE TGRS - [doi:10.1109/TGRS.2024.3361895](https://doi.org/10.1109/TGRS.2024.3361895) | [huiliterry/AutomatedMapping](https://github.com/huiliterry/AutomatedMapping) | Paper 6 (RF settings) |
| (no PDF) | Li et al. 2026, 10 m in-season CDL - [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13184328/) | same as Paper 6 | Paper 7 (RF settings) |
| (no PDF) | Tran et al. 2022, 10 m crop type from Sentinel-2 + CDL, JAG - [doi:10.1016/j.jag.2022.102692](https://doi.org/10.1016/j.jag.2022.102692) | [khuonghtran/CropMapping_RandomForest](https://github.com/khuonghtran/CropMapping_RandomForest) | Paper 8 (RF settings) |
| `Croptype_Papers_and_Folder_Format.pdf` | the instructor's paper list and folder format | - | method |

### Light crop-type papers (`croptype_light/`; screening in `baselineReproduction/3_Croptype_Light/README.md`)

| File | Paper | Code | Used in |
|---|---|---|---|
| `01_Tseng2021_CropHarvest.pdf` | Tseng et al. 2021, CropHarvest, NeurIPS Datasets & Benchmarks | [nasaharvest/cropharvest](https://github.com/nasaharvest/cropharvest) | light Paper 1 |
| `02_Garnot2020_LTAE.pdf` | Sainte Fare Garnot & Landrieu 2020, lightweight temporal attention (L-TAE), ECML-PKDD AALTD | [VSainteuf/lightweight-temporal-attention-pytorch](https://github.com/VSainteuf/lightweight-temporal-attention-pytorch) | light Paper 2; L-TAE in `src/` |
| `03_Weikmann2021_TimeSen2Crop.pdf` | Weikmann et al. 2021, TimeSen2Crop, IEEE JSTARS | none | removed (no code); its dataset is used through MONSTER |
| `04_Russwurm2023_ELECTS.pdf` | Russwurm et al., ELECTS early classification (ISPRS JPRS 196, 2023); the file was replaced on 2026-11-29 with arXiv:1901.10681 by the same authors - check it is the version you want to cite | [MarcCoru/elects](https://github.com/MarcCoru/elects) | light Paper 3 |
| `05_Dempster2025_MONSTER.pdf` | Dempster et al. 2025, MONSTER benchmark - [arXiv:2502.15122](https://arxiv.org/abs/2502.15122) | [Navidfoumani/monster](https://github.com/Navidfoumani/monster) | light Paper 4 |

To commit the PDFs anyway (only if their licences allow it and the repository is private), force-add them:
`git add -f researchPapers/croptype/*.pdf researchPapers/croptype_light/*.pdf` (`.gitattributes` already marks `*.pdf` as binary).
