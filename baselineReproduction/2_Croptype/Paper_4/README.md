> **Copied record** from the FYP folder `Cropland_Croptype/2_Croptype/Paper 4/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Paper 4 - Tseng 2023 - Presto

Paper: Tseng, Cartuyvels, Zvonkov, Purohit, Rolnick, Kerner (2023). Lightweight, Pre-trained Transformers for Remote Sensing Timeseries (Presto). arXiv.

Link: https://arxiv.org/abs/2304.14065

PDF: Papers/04_Tseng2023_Presto.pdf  (PDF in folder)

## Notebook and how to run
`Notebook/Presto_Tseng2023_Kaggle.ipynb` - Kaggle, GPU T4 x2 (CPU also works, slower), Internet On, no input dataset; Save & Run All -> `presto_paper4_results.zip` (put it in `Result/`).
- Authors' code cloned at commit 11e207a; pretrained weights `data/default_model.pt`; seeds 0, 42, 84.
- CropHarvest Kenya / Brazil / Togo without Dynamic World (paper "no DW" target F1: 0.861 / 0.888 / 0.760, mean 0.836). Dynamic World files are in a private bucket.
- S2-Agri100 (Table 6 target: pretrained OA 68.89, kappa 0.58, F1 40.41; random init 45.98 / 0.35 / 27.45): patch sizes 1 and 5; fine-tune, Regression and Random Forest heads.
- The 10.8 GB S2-Agri archive is unpacked as a stream; only the authors' 5x5 window per patch is kept (the full 98 GB would not fit).
- 13 compatibility patches, listed in the notebook and saved as `patches.diff`. One of them fixes a bug in the authors' own code at this commit (`astuple` unpacks 5 of 6 fields).
- Tested locally on synthetic S2-Agri data (archive streaming, split, workers). The CropHarvest part and the real-data run are not tested.

- **12 h safety:** a job starts only if its expected time (from finished seeds of the same task) ends before 11.2 h. Resume: add an earlier output as an input.

## Results
(to fill after the Kaggle run)
