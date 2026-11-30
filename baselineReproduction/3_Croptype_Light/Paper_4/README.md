> **Copied record** from the FYP folder `Cropland_Croptype/3_Croptype_Light/Paper 4/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Paper 4 - Dempster 2025 - MONSTER (TimeSen2Crop)

Paper: A. Dempster, N. M. Foumani, C. W. Tan, L. Miller, A. Mishra, M. Salehi, C. Pelletier, D. F. Schmidt, G. I. Webb (2025). MONSTER: Monash Scalable Time Series Evaluation Repository. arXiv 2502.15122.

Link: https://arxiv.org/abs/2502.15122

PDF: Papers/05_Dempster2025_MONSTER.pdf

## Notebook
`Notebook/MONSTER_Dempster2025_Light_Kaggle.ipynb` - Kaggle: GPU T4 x1 (for Hydra), Internet On; Save & Run All. It downloads the code and the data itself and ends with one results zip (put it in `Result/`). If it stops early, add its output as an input and run again.

## Details
- Code: Navidfoumani/monster commit accc5b5 (`models/non_deep/` QUANT, Hydra, ridge; `experiments/demo.py` ConvTran).
- Data: TimeSen2Crop from Hugging Face (15 GB, 1.1 M series, 9 bands x 365 days, 16 classes), authors' 5 location-based folds.
- Models (light, machine learning only): Extra Trees (QuantClassifier without the transform, as in the paper), QUANT, Hydra + ridge (GPU). The paper's deep models (ConvTran, TempCNN, FCN, HInceptionTime) are left out on purpose.
- Targets: accuracy QUANT 0.790, ET 0.784, Hydra 0.591.

## Status
Not run yet (checked for syntax and against the authors' code only).

## Results
(to fill after the Kaggle run)
