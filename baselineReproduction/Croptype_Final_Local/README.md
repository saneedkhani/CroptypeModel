> **Copied record** from the FYP folder `Cropland_Croptype/Croptype_Final_Local/README.md` (Kaggle / Colab era). In this repository the paper folders are named `Paper_N/` (no spaces), paper PDFs are in `researchPapers/` (local only), and the downloaded result zips are summarised as CSV / JSON in `outputs/logs/reproduction/`. The repository's own training pipeline is in `src/`.

# Crop-type final test on a local PC (GPU) - saves the top model

Notebook: `Notebook/GeoCrop_CropType_Final_Local.ipynb`. It is the same test as the Colab version (`Croptype_Final_Colab`), without Colab or Drive and without the 12 h limit.

## Setup (once, on the university PC)
1. Copy the `Notebook/` folder to the PC.
2. Create a Python 3.10-3.12 environment:
   ```
   python -m venv geocrop_env
   geocrop_env\Scripts\activate        (Linux: source geocrop_env/bin/activate)
   ```
3. Install PyTorch **with CUDA**. Pick the command on https://pytorch.org/get-started/locally, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121`.
4. Install the rest: `pip install numpy pandas scikit-learn scipy matplotlib pyarrow joblib tqdm jupyter kaggle rasterio`
5. Data, one of:
   - copy the 8 `train_aoiN.parquet` files into `geocrop_input/` next to the notebook, **or**
   - save your Kaggle API token as the file `C:\Users\<you>\.kaggle\access_token` (Linux: `~/.kaggle/access_token`). The notebook then downloads `saneedullah/geocrop-2022-dataset`. Never put the token in the notebook.
6. Optional: put earlier result zips in `geocrop_input/`; finished models are skipped.
7. Optional: install `git` (needed for Presto; without it Presto is skipped).

## Run
`jupyter notebook` -> open the notebook -> Run All. The first cell prints the GPU name. If it says `NONE`, the CUDA build of PyTorch is missing.

## Outputs (`geocrop_outputs/`)
- `final_outputs/` (`final_ranking.csv`, `model_order_by_size.csv`, all scores, plots) and `colab_final_results.zip`
- `croptype_model_top/` + `croptype_model_top.zip`: the **top-scoring model**
- `croptype_model/` + `croptype_model.zip`: the **production pick**, the lightest model tied with the top. Written only if it differs from the top model.
- `saved_models.json`: which model is in which package

Each package contains the model, its code, the class list, `croptype_model.py` and `predict_croptype.py` (with the cropland gate: cropland probability >= 0.35), a model card, and a self-test result.

## Notes
- The 17 M-weight CONUS Transformer (TensorFlow) is skipped on native Windows, because TensorFlow cannot use the GPU there. To include it, run under WSL2 or Linux.
- If the run is interrupted, run all cells again; finished models are kept.
- Status: syntax-checked; the data, split and model cells are the same as the tested Kaggle versions. This local version has not been run yet.
