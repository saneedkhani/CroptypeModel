# src/data/raw/ - downloaded data (local only, never committed)

Put the 8 files of the Kaggle dataset `saneedullah/geocrop-2022-dataset` here (subfolders are fine):

```
train_aoi1.parquet ... train_aoi8.parquet      300,000 pixels x 85 columns each, ~55 MB each
```

* Download: `bash setup/download_data.sh` (Windows: `setup\download_data.ps1`).
* From a USB drive: `bash setup/download_data.sh --from-dir /path/to/folder`.
* Or leave them anywhere and pass `--raw-dir PATH` to `python -m src.data.processing1 build`.

Columns: `aoi, row, col, lon, lat, block_id, cdl_code, label` + 77 features `B02_m04 ... NDVI_m10`
(see `src/code/common.py`, `FEATURES`). Do not edit or delete these files: `src/data/processed/manifest.json` stores
their sha256 fingerprints.
