> **Copied record** from the FYP folder `Cropland_Croptype/2_Croptype/Paper 5/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Paper 5 - Zhang 2025 - CONUS Transformer

Paper: Zhang et al. (2025). Robust and timely within-season conterminous United States crop type mapping using Landsat Sentinel-2 time series and the transformer architecture. Remote Sensing of Environment 329, 114950.

Link: https://doi.org/10.1016/j.rse.2025.114950

PDF: Papers/05_Zhang2025_CONUS_Transformer.pdf  (PDF in folder)

## Notebook and how to run
`Notebook/Zhang2025_CONUS_Transformer_Kaggle.ipynb` - Kaggle, GPU T4 x2, Internet On; Save & Run All -> `zhang2025_paper5_results.zip`.
- No training script is released, and retraining (920k series x 704 dates, 30 epochs) does not fit in 12 h. So the notebook runs the **authors' trained model** on the **authors' 262,588 held-out evaluation samples**.
- Reports full-season scores per year (2016-2023), and a 2023 within-season simulation (data up to each month end): OA, crop OA, mean F1 of the 37 crops, and the number of crops with F1 > 0.8.
- Paper targets (2023): OA > 0.9 from May; mean crop F1 0.7741 at the end of the season; 15 / 20 / 23 crops with F1 > 0.8 by Jun / Jul / Aug.
- Checked on the real files: the model has standard Keras 2.15 layers and input 704 x 12; the data stores DOY as year index + day/366, with the year per date.
- One patch: `from keras import backend` -> `tf.keras` backend (Keras 2/3). Not run locally (no TensorFlow; disk full).
- Final test on our data: the authors' architecture would be retrained on our features (our data is not two-year HLS).

- **12 h safety:** the 2023 month-by-month part always gets time; the all-years part stops early if needed and the samples done are scored.

## Results
(to fill after the Kaggle run)
