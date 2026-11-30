# src/data/ - data processing

```
src/data/raw/train_aoi1..8.parquet          (Kaggle download, local only)
   -> processing1.py inspect | build
src/data/processed/X_cropland.npy           float32 (1,821,669 x 77), month-major features of the cropland pixels
src/data/processed/meta_cropland.csv        idx, aoi, row, col, lon, lat, block_id, block, cdl_code
src/data/processed/manifest.json            raw sha256 fingerprints, counts, feature statistics, checks
   -> processing2.py build
src/data/processed/splits/                  labels.npz, classes_A.json, classes_B.json, split_A.npz,
                                            split_B1..B8.npz, split_final.npz, classes_testA.csv, splits_manifest.json
```

| Command | What it checks / does |
|---|---|
| `python -m src.data.processing1 inspect` | per raw file: the 85 columns, dtypes, 300,000 rows, missing values, non-finite features, duplicated (aoi, row, col), label values, coordinate and value ranges, sha256; comparison with `configs/reference_testA.json`. Report: `outputs/logs/data/inspect_report.json`. Exit code 1 on errors |
| `python -m src.data.processing1 build` | inspect, then keeps `label == 1` (cropland) pixels in area / file order; skipped when the processed data was built from the same raw files; `--fresh` rebuilds and moves the old files to `processed/_backup_<time>/`; `--raw-dir PATH` reads the parquet files from another folder |
| `python -m src.data.processing2 build` | classes (Test A 34, Test B 11), block split, Test A / Test B / final splits with the fixed seeds, overlap checks, reference check (same classes and per-class train / test counts as the earlier tests); `--fresh` keeps the old splits folder |
| `python -m src.data.processing2 inspect` | prints the saved class table and split sizes |

The rules are explained in `researchPapers/methodology.md` (sections 2-5). Nothing in this folder except the code and
the READMEs is committed.
