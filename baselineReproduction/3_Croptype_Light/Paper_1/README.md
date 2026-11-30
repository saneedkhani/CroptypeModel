> **Copied record** from the FYP folder `Cropland_Croptype/3_Croptype_Light/Paper 1/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Paper 1 - Tseng 2021 - CropHarvest (RF + LSTM)

Paper: Tseng, Zvonkov, Nakalembe, Kerner (2021). CropHarvest: A global dataset for crop-type classification. NeurIPS Datasets and Benchmarks.

Link: https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/54229abfcfa5649e7003b83dd4755294-Abstract-round2.html

PDF: Papers/01_Tseng2021_CropHarvest.pdf

## Notebook
`Notebook/CropHarvest_Tseng2021_Light_Kaggle.ipynb` - Kaggle: Accelerator **None**, Internet On; Save & Run All. It downloads the code and the data itself and ends with one results zip (put it in `Result/`). If it stops early, add its output as an input and run again.

## Details
- Code: nasaharvest/cropharvest commit aa3c94a, `benchmarks/` (random_forest.py, deep_learning.py, dl/).
- Data: CropHarvest via the package (Zenodo); tasks Kenya maize, Brazil coffee, Togo crop; 10 seeds; Togo also with 11 training sizes.
- Models: Random Forest (scikit-learn defaults); LSTM (1 unrolled layer, 128 units) random / pre-trained / MAML, fine-tuned 250 SGD steps.
- Change: pre-training uses pytorch-lightning 0.7.1, which does not install today -> the same loop written out (Adam 0.001, batch 64, early stopping patience 10). The MAML loop gets a time check.
- Targets: paper Table 3 (see the top-level README).

## Status
Not run yet (checked for syntax and against the authors' code only).

## Results
(to fill after the Kaggle run)
