"""Data stage 1: inspect the raw Kaggle files and build the cropland pixel arrays.

Input  (src/data/raw/, local only - never committed)
    train_aoi1.parquet ... train_aoi8.parquet   Kaggle dataset `saneedullah/geocrop-2022-dataset`
    each file: 300,000 sampled pixels x 85 columns
        aoi, row, col, lon, lat, block_id, cdl_code, label  +  77 features FEATURES = <band>_m<month>
        (11 values B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 NDVI x 7 monthly composites April..October 2022)

Output (src/data/processed/, local only)
    X_cropland.npy     float32 (N, 77)  features of the cropland pixels (label == 1), areas 1..8, file row order
    meta_cropland.csv  N rows           idx, aoi, row, col, lon, lat, block_id, block, cdl_code   (block = aoi*100000 + block_id)
    manifest.json                       raw-file fingerprints (sha256), counts, per-feature statistics, check results

The row order (areas ascending, rows in file order, label == 1 kept) is exactly the order used by every earlier
Kaggle / Colab / local final test, so the splits built by processing2.py reproduce those tests pixel for pixel.

CLI (from the repository root)
    python -m src.data.processing1 inspect            # checks only -> outputs/logs/data/inspect_report.json
    python -m src.data.processing1 build              # inspect + build (skipped when up to date)
    python -m src.data.processing1 build --fresh      # rebuild; the old files are moved to processed/_backup_<time>/
    --raw-dir PATH   read the parquet files from another folder (no copy needed)
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.code.common import (FEATURES, LOG, META_COLUMNS, Paths, add_common_args, git_commit, now_iso,  # noqa: E402
                             read_json, setup_logging, sha256_file, timestamp, write_json)

EXPECTED_ROWS_PER_FILE = 300_000
REFLECTANCE_FEATURES = [f for f in FEATURES if not f.startswith("NDVI")]
NDVI_FEATURES = [f for f in FEATURES if f.startswith("NDVI")]


def find_raw_files(raw_dir: Path) -> dict[int, Path]:
    files: dict[int, Path] = {}
    for p in sorted(raw_dir.rglob("train_aoi*.parquet")):
        m = re.search(r"train_aoi(\d+)\.parquet$", p.name)
        if not m:
            continue
        a = int(m.group(1))
        if a in files:
            raise RuntimeError(f"area {a} found twice: {files[a]} and {p} - keep one copy")
        files[a] = p
    return dict(sorted(files.items()))


def inspect_file(area: int, path: Path, with_hash: bool = True) -> dict:
    """All checks of SKILLS.md Skill 4 for one raw file. Returns a JSON-ready report; 'errors' empty = usable."""
    import pyarrow.parquet as pq

    t0 = time.time()
    rep: dict = dict(area=area, file=str(path), size_mb=round(path.stat().st_size / 1e6, 2), errors=[], warnings=[])
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    cols = list(schema.names)
    rep["rows"] = int(pf.metadata.num_rows)
    rep["n_columns"] = len(cols)
    missing = [c for c in META_COLUMNS + FEATURES if c not in cols]
    rep["missing_columns"] = missing
    rep["extra_columns"] = [c for c in cols if c not in META_COLUMNS + FEATURES]
    rep["dtypes"] = {c: str(schema.field(c).type) for c in META_COLUMNS if c in cols}
    feat_types = sorted({str(schema.field(c).type) for c in FEATURES if c in cols})
    rep["feature_dtypes"] = feat_types
    if missing:
        rep["errors"].append(f"missing columns: {missing}")
        return rep
    if rep["rows"] != EXPECTED_ROWS_PER_FILE:
        rep["warnings"].append(f"{rep['rows']} rows (expected {EXPECTED_ROWS_PER_FILE})")
    if any(t not in ("float", "float32", "double") for t in feat_types):
        rep["errors"].append(f"feature columns must be floating point, found {feat_types}")
    d = pd.read_parquet(path, columns=META_COLUMNS + FEATURES)
    nulls = d.isna().sum()
    rep["null_values"] = {c: int(n) for c, n in nulls.items() if n}
    if rep["null_values"]:
        rep["errors"].append(f"missing values in {len(rep['null_values'])} columns")
    X = d[FEATURES].to_numpy(np.float32)
    nonfinite = int((~np.isfinite(X)).sum())
    rep["nonfinite_feature_values"] = nonfinite
    if nonfinite:
        rep["errors"].append(f"{nonfinite} non-finite feature values")
    dup = int(d.duplicated(subset=["aoi", "row", "col"]).sum())
    rep["duplicate_pixels"] = dup
    if dup:
        rep["errors"].append(f"{dup} duplicated (aoi, row, col) pixels")
    aois = sorted(int(a) for a in d["aoi"].unique())
    rep["aoi_values"] = aois
    if aois != [area]:
        rep["errors"].append(f"column aoi = {aois}, file name says area {area}")
    labels = sorted(int(v) for v in d["label"].unique())
    rep["label_values"] = labels
    if not set(labels) <= {0, 1}:
        rep["errors"].append(f"label must be 0/1, found {labels}")
    crop = d["label"].to_numpy() == 1
    rep["cropland_pixels"] = int(crop.sum())
    rep["cdl_codes_cropland"] = int(d.loc[crop, "cdl_code"].nunique())
    rep["blocks"] = int(d["block_id"].nunique())
    rep["blocks_cropland"] = int(d.loc[crop, "block_id"].nunique())
    rep["lon_range"] = [float(d["lon"].min()), float(d["lon"].max())]
    rep["lat_range"] = [float(d["lat"].min()), float(d["lat"].max())]
    if not (-125 <= rep["lon_range"][0] and rep["lon_range"][1] <= -66 and 24 <= rep["lat_range"][0] and rep["lat_range"][1] <= 50):
        rep["warnings"].append(f"coordinates outside the contiguous US: lon {rep['lon_range']} lat {rep['lat_range']}")
    refl = d[REFLECTANCE_FEATURES].to_numpy(np.float32)
    ndvi = d[NDVI_FEATURES].to_numpy(np.float32)
    rep["reflectance_range"] = [float(np.nanmin(refl)), float(np.nanmax(refl))]
    rep["ndvi_range"] = [float(np.nanmin(ndvi)), float(np.nanmax(ndvi))]
    if rep["reflectance_range"][1] > 5:
        rep["errors"].append(f"reflectance up to {rep['reflectance_range'][1]:.1f}: expected 0-1 (scaled x10000?)")
    if rep["ndvi_range"][0] < -1.001 or rep["ndvi_range"][1] > 1.001:
        rep["warnings"].append(f"NDVI outside [-1, 1]: {rep['ndvi_range']}")
    if with_hash:
        rep["sha256"] = sha256_file(path)
    rep["seconds"] = round(time.time() - t0, 1)
    return rep


def run_inspect(paths: Paths, raw_dir: Path, expect_areas: int, with_hash: bool = True) -> dict:
    files = find_raw_files(raw_dir)
    LOG.info("raw folder: %s | files found: %s", raw_dir, {a: p.name for a, p in files.items()})
    report = dict(time=now_iso(), raw_dir=str(raw_dir), areas=list(files), files=[], errors=[], warnings=[])
    if len(files) < expect_areas:
        report["errors"].append(f"found {len(files)} train_aoiN.parquet files, expected {expect_areas} "
                                f"(download: bash setup/download_data.sh)")
    for a, p in files.items():
        r = inspect_file(a, p, with_hash)
        report["files"].append(r)
        report["errors"] += [f"area {a}: {e}" for e in r["errors"]]
        report["warnings"] += [f"area {a}: {w}" for w in r["warnings"]]
        LOG.info("area %d: %s rows, %s cropland px, %s CDL crops, %s blocks, refl %s, NDVI %s, nulls %d, dup %d, non-finite %d%s",
                 a, f"{r.get('rows', 0):,}", f"{r.get('cropland_pixels', 0):,}", r.get("cdl_codes_cropland"), r.get("blocks"),
                 np.round(r.get("reflectance_range", [np.nan, np.nan]), 3).tolist(), np.round(r.get("ndvi_range", [np.nan, np.nan]), 3).tolist(),
                 len(r.get("null_values", {})), r.get("duplicate_pixels", -1), r.get("nonfinite_feature_values", -1),
                 "" if not r["errors"] else f" | ERRORS {r['errors']}")
    report["total_cropland_pixels"] = int(sum(r.get("cropland_pixels", 0) for r in report["files"]))
    ref_file = paths.configs / "reference_testA.json"
    if ref_file.exists():
        ref = read_json(ref_file)
        exp = {int(k): v for k, v in ref["cropland_pixels_per_area"].items()}
        got = {r["area"]: r.get("cropland_pixels") for r in report["files"]}
        report["matches_reference_dataset"] = got == exp
        if got != exp:
            report["warnings"].append(f"cropland pixels per area {got} differ from the reference dataset {exp}: "
                                      "results are not comparable with the earlier runs")
    out = write_json(paths.log_dir("data") / "inspect_report.json", report)
    LOG.info("total cropland pixels: %s | reference dataset: %s | report: %s", f"{report['total_cropland_pixels']:,}",
             report.get("matches_reference_dataset"), out)
    for w in report["warnings"]:
        LOG.warning(w)
    for e in report["errors"]:
        LOG.error(e)
    return report


def run_build(paths: Paths, raw_dir: Path, expect_areas: int, fresh: bool) -> dict:
    proc = paths.processed
    proc.mkdir(parents=True, exist_ok=True)
    x_path, meta_path, man_path = proc / "X_cropland.npy", proc / "meta_cropland.csv", proc / "manifest.json"
    files = find_raw_files(raw_dir)
    if man_path.exists() and x_path.exists() and meta_path.exists() and not fresh:
        man = read_json(man_path)
        cur = {str(a): sha256_file(p) for a, p in files.items()}
        if man.get("raw_sha256") == cur:
            LOG.info("processed data is up to date (raw fingerprints unchanged) - nothing to do (use --fresh to rebuild)")
            return man
        raise RuntimeError("processed data was built from different raw files (sha256 mismatch). "
                           "Re-run with --fresh to rebuild (the old files are kept in a backup folder).")
    report = run_inspect(paths, raw_dir, expect_areas)
    if report["errors"]:
        raise RuntimeError(f"raw data checks failed ({len(report['errors'])} errors) - see outputs/logs/data/inspect_report.json")
    if fresh and any(p.exists() for p in (x_path, meta_path, man_path)):
        bdir = proc / f"_backup_{timestamp()}"
        bdir.mkdir()
        for p in (x_path, meta_path, man_path):
            if p.exists():
                shutil.move(str(p), str(bdir / p.name))
        LOG.warning("old processed files moved to %s (delete it yourself when no longer needed)", bdir)
    counts = {r["area"]: r["cropland_pixels"] for r in report["files"]}
    n = int(sum(counts.values()))
    tmp_x = proc / "X_cropland.npy.tmp"
    X = np.lib.format.open_memmap(tmp_x, mode="w+", dtype=np.float32, shape=(n, len(FEATURES)))
    metas, pos = [], 0
    s1 = np.zeros(len(FEATURES)); s2 = np.zeros(len(FEATURES))
    mn = np.full(len(FEATURES), np.inf); mx = np.full(len(FEATURES), -np.inf)
    for a, p in files.items():
        d = pd.read_parquet(p, columns=META_COLUMNS + FEATURES)
        d = d[d["label"] == 1]
        assert len(d) == counts[a], (a, len(d), counts[a])
        xa = d[FEATURES].to_numpy(np.float32)
        X[pos:pos + len(d)] = xa
        s1 += xa.sum(0, dtype=np.float64); s2 += (xa.astype(np.float64) ** 2).sum(0)
        mn = np.minimum(mn, xa.min(0)); mx = np.maximum(mx, xa.max(0))
        m = d[["aoi", "row", "col", "lon", "lat", "block_id", "cdl_code"]].copy()
        m["aoi"] = a
        m["block"] = a * 100000 + m["block_id"].astype(np.int64)
        metas.append(m)
        pos += len(d)
        LOG.info("area %d: %s cropland pixels written", a, f"{len(d):,}")
    X.flush()
    del X
    meta = pd.concat(metas, ignore_index=True)
    meta.insert(0, "idx", np.arange(n, dtype=np.int64))
    meta = meta[["idx", "aoi", "row", "col", "lon", "lat", "block_id", "block", "cdl_code"]]
    tmp_meta = proc / "meta_cropland.csv.tmp"
    meta.to_csv(tmp_meta, index=False, float_format="%.6f")
    Xr = np.load(tmp_x, mmap_mode="r")
    finite = bool(np.isfinite(Xr).all())
    if not finite:
        raise RuntimeError("non-finite values in the built feature array - not saved")
    shape, dtype = list(Xr.shape), str(Xr.dtype)
    del Xr
    tmp_x.replace(x_path)
    tmp_meta.replace(meta_path)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean**2, 0))
    man = dict(created=now_iso(), git_commit=git_commit(paths.root), raw_dir=str(raw_dir),
               raw_sha256={str(a): r["sha256"] for a, r in zip(files, report["files"])},
               cropland_pixels_per_area={str(a): c for a, c in counts.items()}, n_pixels=n,
               X=dict(file=x_path.name, shape=shape, dtype=dtype, all_finite=finite, sha256=sha256_file(x_path),
                      layout="month-major: reshape(N, 7, 11) = (month Apr..Oct, band B02..B12, NDVI)"),
               meta=dict(file=meta_path.name, rows=len(meta), columns=list(meta.columns), sha256=sha256_file(meta_path)),
               features=FEATURES, feature_stats=dict(min=mn.round(6).tolist(), max=mx.round(6).tolist(),
                                                     mean=mean.round(6).tolist(), std=std.round(6).tolist()),
               cdl_codes=int(meta["cdl_code"].nunique()), matches_reference_dataset=report.get("matches_reference_dataset"),
               note="feature statistics are over all cropland pixels and are informational only; models are normalised "
                    "with statistics of their own training split (src/code/dataset.py)")
    write_json(man_path, man)
    LOG.info("built %s (%s, %s) and %s (%s rows) | manifest: %s", x_path, shape, dtype, meta_path, f"{len(meta):,}", man_path)
    return man


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["inspect", "build"])
    add_common_args(ap)
    ap.add_argument("--raw-dir", default=None, help="folder with the train_aoiN.parquet files (default: src/data/raw)")
    ap.add_argument("--expect-areas", type=int, default=8)
    ap.add_argument("--fresh", action="store_true", help="build: rebuild even if up to date (old files are backed up)")
    ap.add_argument("--no-hash", action="store_true", help="inspect: skip the sha256 fingerprints (faster)")
    a = ap.parse_args(argv)
    paths = Paths(a.repo_root)
    setup_logging(paths, "data", f"processing1_{a.command}")
    raw_dir = Path(a.raw_dir).expanduser().resolve() if a.raw_dir else paths.raw
    if a.command == "inspect":
        rep = run_inspect(paths, raw_dir, a.expect_areas, with_hash=not a.no_hash)
        return 1 if rep["errors"] else 0
    run_build(paths, raw_dir, a.expect_areas, a.fresh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
