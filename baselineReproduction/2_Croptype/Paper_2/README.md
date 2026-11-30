> **Copied record** from the FYP folder `Cropland_Croptype/2_Croptype/Paper 2/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Paper 2 - Russwurm 2019 - BreizhCrops

Paper: Russwurm, Pelletier, Zollner, Lefevre, Korner (2019/2020). BreizhCrops: A Time Series Dataset for Crop Type Mapping. ISPRS Archives XLIII-B2-2020; arXiv 1905.11893.
Link: https://arxiv.org/abs/1905.11893 · Code: https://github.com/dl4sits/BreizhCrops (commit 6de796e, clone in `Notebook/BreizhCrops` for reference)
PDF: Papers/02_Russwurm2019_BreizhCrops.pdf

## Data
BreizhCrops 2017, downloaded inside the Kaggle notebook from the authors' S3 bucket (nothing stored locally): 608,489 field parcels, 4 regions of Brittany (FRH01-FRH04), 9 classes (barley, wheat, rapeseed, corn, sunflower, orchards, nuts, permanent meadows, temporary meadows), Sentinel-2 L1C (13 bands, ~5.7 GB) and L2A (10 bands, ~1.4 GB).

## What is reproduced (paper Table 2)
- 7 deep models with the authors' model files unchanged: TempCNN, MS-ResNet, InceptionTime, OmniscaleCNN, LSTM, StarRNN, Transformer.
- Authors' data handling: class mapping, 45-step random sub-sampling, ×1e-4 scaling; authors' `evaluate.py` epochs / learning rate / weight decay; Adam, cross-entropy, batch 256.
- Random Forest as described in the paper (no code released): cloud-free observations interpolated on a 5-day grid (71 dates), 500 trees, depth 25, √features.
- Train on 3 regions, test on the 4th: FRH04 (top of Table 2) and mean ± sd over FRH01, FRH02, FRH04 (bottom), for L1C and L2A.

Paper targets (overall accuracy, test FRH04): L1C RF 0.77, TempCNN 0.79, MS-ResNet 0.78, InceptionTime 0.79, OmniscaleCNN 0.77, LSTM 0.80, StarRNN 0.79, Transformer 0.80. L2A: 0.78, 0.79, 0.77, 0.77, 0.73, 0.80, 0.79, 0.80.

## Deviations
- Released code used where the paper text differs (e.g. Transformer: code 5 layers / 2 heads, text 3 layers / 1 head).
- **InceptionTime bug fix:** in the released `InceptionTime.py` the layers are kept in plain Python lists, so they are not moved to the GPU (crash: "Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor)") and not trained (only 1,161 of ~528,000 weights were registered). They are wrapped in `nn.ModuleList` (standard InceptionTime); nothing else changed.
- Resume: add an earlier version's output as an input - its finished jobs (`rows/*.json`) are skipped.
- Series held in RAM (speed only). One seed per run (paper states none).
- The small `belle-ile` test region has 1 parcel listed in its index but missing from its file; the loader skips missing parcels and reports the count (none expected in FRH01-04).

## Notebook and how to run (one run, no manual steps)
`Notebook/BreizhCrops_Russwurm2019_Kaggle.ipynb` - Kaggle, Accelerator **GPU T4 x2**, Internet **On**, no input dataset; Save Version -> Save & Run All.
- The notebook downloads the data itself, then trains **two models at a time** (one per GPU) while the Random Forest runs on the CPU, and ends with one zip: `breizhcrops_paper2_results.zip` (all 7 models + RF, both levels, 3 test regions, paper vs ours). Put it in `Result/`.
- Estimated 8-9 h (not timed on Kaggle). Nothing new starts after 10.5 h, so the zip is always written; anything that did not fit is listed as "not run".
- With one GPU (P100) it still works, one model at a time (slower).

Tested locally on the small `belle-ile` region (1 epoch, 2 parallel workers + RF worker): all 16 jobs finished, the workers shared the jobs, and the scores were identical to a one-at-a-time run.

- **12 h safety:** a job starts only if its expected time (measured on finished jobs) ends before 11.2 h; training also stops at 11.2 h; the Random Forest grows its 500 trees 50 at a time and stops in time. Anything not finished is listed as "not run" - run again with this output as an input to finish it.

## Results
(to fill after the Kaggle run)
