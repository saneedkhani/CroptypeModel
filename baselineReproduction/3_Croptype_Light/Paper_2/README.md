> **Copied record** from the FYP folder `Cropland_Croptype/3_Croptype_Light/Paper 2/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Paper 2 - Garnot 2020 - Lightweight Temporal Attention (L-TAE)

Paper: V. Sainte Fare Garnot, L. Landrieu (2020). Lightweight Temporal Self-Attention for Classifying Satellite Images Time Series. ECML-PKDD AALTD (arXiv 2007.00586).

Link: https://arxiv.org/abs/2007.00586

PDF: Papers/02_Garnot2020_LTAE.pdf

## Notebook
`Notebook/LTAE_Garnot2020_Light_Kaggle.ipynb` - Kaggle: GPU T4 x2, Internet On; Save & Run All. It downloads the code and the data itself and ends with one results zip (put it in `Result/`). If it stops early, add its output as an input and run again.

## Details
- Code: VSainteuf/lightweight-temporal-attention-pytorch commit d8f99bd (`train.py`, `config_fig2.json`).
- Data: S2-Agri Pixel-Set (Zenodo 5815488, 10.8 GB 7z), unpacked straight from Zenodo; 20 classes; 5-fold CV as in train.py.
- Models (light only): L-TAE 9k, GRU 15k, TempCNN 14k - the smallest configuration of each in the authors' Fig. 2 (`config_fig2.json`), all with the Pixel-Set Encoder - + Random Forest of 100 trees on the parcel mean / std (paper text; no code released). The ~150k versions and TAE are left out on purpose.
- Changes: torchnet stand-in if it does not install; fold selection and time check in train.py; the mean / std file is computed only if the archive has none.
- Targets: Fig. 2 (L-TAE 9k beats much larger models in mIoU) and Table 1 Random Forest 91.6 / 32.5. About 15-20 h for all 5 folds (2 sessions; fold 1 of every model first).

## Status
Not run yet (checked for syntax and against the authors' code only).

## Results
(to fill after the Kaggle run)
