# src/data/processed/ - processed arrays and splits (local only, never committed)

Built by `python -m src.data.processing1 build` and `python -m src.data.processing2 build` (about 1 minute, ~650 MB):

| File | Content |
|---|---|
| `X_cropland.npy` | float32 (1,821,669 x 77): features of the cropland pixels, month-major (reshape to (N, 7, 11)) |
| `meta_cropland.csv` | one row per pixel: `idx, aoi, row, col, lon, lat, block_id, block, cdl_code` |
| `manifest.json` | raw-file sha256, counts per area, shape / dtype / sha256 of the arrays, per-feature min / max / mean / std |
| `splits/labels.npz` | `yA` (34-class index), `yB` (11-class index), `part` (block split 0 train / 1 val / 2 test) |
| `splits/classes_A.json`, `classes_B.json` | class index -> CDL code (9999 = Other crops) and name, pixel counts |
| `splits/split_A.npz`, `split_B1..8.npz`, `split_final.npz` | pixel indices `tr`, `va`, `te` |
| `splits/classes_testA.csv` | class table: pixels, train, val, test, areas |
| `splits/splits_manifest.json` | settings, counts, sha256 of every index array, reference check |

Rebuild with `--fresh`; the old version is moved aside, never deleted.
