> **Copied record** from the FYP folder `Cropland_Croptype/3_Croptype_Light/Paper 3/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Paper 3 - Russwurm 2023 - ELECTS (early LSTM)

Paper: M. Russwurm, N. Courty, R. Emonet, S. Lefevre, D. Tuia, R. Tavenard (2023). End-to-end learned early classification of time series for in-season crop type mapping. ISPRS JPRS 196, 445-456.

Link: https://doi.org/10.1016/j.isprsjprs.2022.12.016

PDF: Papers/04_Russwurm2023_ELECTS.pdf

## Notebook
`Notebook/ELECTS_Russwurm2023_Light_Kaggle.ipynb` - Kaggle: GPU T4 x2, Internet On; Save & Run All. It downloads the code and the data itself and ends with one results zip (put it in `Result/`). If it stops early, add its output as an input and run again.

## Details
- Code: MarcCoru/elects commit a11a993 (`train.py`, `earlyrnn.py`, `loss.py`).
- Data: BreizhCrops L1C (train FRH01+02, validation FRH03, test FRH04) and BavarianCrops (authors' S3), downloaded by the authors' loaders.
- Model: ELECTS-LSTM (2 x 64 LSTM + classification and stopping heads), alpha 0.5, AdamW 0.001, batch 256, 100 epochs, patience 30; 1 run on BreizhCrops, 3 on BavarianCrops.
- Changes: visdom logger -> empty stand-in; time check; the test region is scored afterwards with the authors' test_epoch.
- Targets: BreizhCrops accuracy 0.80, kappa 0.74, earliness 0.68.

## Status
Not run yet (checked for syntax and against the authors' code only).

## Results
(to fill after the Kaggle run)
