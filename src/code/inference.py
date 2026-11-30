"""Inference CLI: predict crop types for pixel tables or composite GeoTIFFs, and build the production package.

    python -m src.code.inference predict --model tempcnn_A_hpo --input pixels.csv --out preds.csv [--jsonl preds.jsonl]
            [--cropland-col cropland_prob] [--threshold 0.35]
    python -m src.code.inference raster  --model final_tempcnn_A_hpo --composite aoi_composite.tif --cropland cropland.tif
            --out crop_type.tif [--threshold 0.35]
    python -m src.code.inference package --run final_tempcnn_A_hpo --metrics-run tempcnn_A_hpo

--model: a run name (its validated export from export_manifest.json; the frozen TorchScript file when available) or a
path to an epoch_validated_XXX(.pt | _frozen.pt) file.

Cropland gate: a pixel gets a crop type only if its cropland probability (output of the cropland model, band 1 of
predict_cropland.py) is >= 0.35; pixels below the threshold are ignored (CDL code 0). Without a cropland input every
valid pixel gets a crop type (a warning is printed).

Pixel tables (CSV / parquet): must contain the 77 feature columns of src/code/common.FEATURES (B02_m04 ... NDVI_m10,
reflectance 0-1, NDVI -1..1); all other columns are copied to the output. Output columns: used, cdl_code, crop_name,
confidence, top1..top3 (name, probability). Rows with missing / non-finite features are rejected with a count.

Composite GeoTIFF: 77 bands = 7 months (Apr..Oct) x 11 values (B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 NDVI), month-
major, int16 = value x 10000, nodata -32768 (the format of the cropland package). Output GeoTIFF: band 1 CDL crop code
(0 = ignored / no data, 9999 = other crops), band 2 confidence (-1 none), band 3 cropland probability used (-1 none).
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import shutil
import sys
import textwrap
import time
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.code.common import (FEATURES, LOG, Paths, add_common_args, backup_path, get_device, now_iso, read_json,  # noqa: E402
                             setup_logging, sha256_file, write_json)
from src.code.engine import DEFAULT_CROPLAND_THRESHOLD, Predictor  # noqa: E402

NODATA = -32768


def resolve_model_path(paths: Paths, model: str, prefer_frozen: bool = True, device: str = "auto") -> Path:
    """A .pt path as given, or the validated export of a run: the frozen TorchScript file for CPU inference, the
    unfrozen export when the prediction runs on a GPU (frozen files are CPU-only, see engine.Predictor)."""
    p = Path(model)
    if p.suffix == ".pt" and p.exists():
        return p
    man_p = paths.run_dir(model) / "export_manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(f"{model!r} is neither a .pt file nor a validated run (missing {man_p}; run validate.py first)")
    man = read_json(man_p)
    on_gpu = get_device(device).type == "cuda"
    key = "frozen" if prefer_frozen and not on_gpu and man["export"].get("frozen") else "export"
    return paths.run_dir(model) / man["export"][key]


# ------------------------------------------------------------------------------------------------ raster helpers
# These two functions are copied verbatim into the production package (predict_croptype.py) - keep them standalone.
def fill_months(f, ok):
    """f: (N, T, B) values, ok: (N, T) valid months. Missing months are filled by linear interpolation between the
    nearest valid months (or copied from the nearest one at the ends)."""
    t_ = f.shape[1]
    idx = ok.astype(np.int64) @ (1 << np.arange(t_))
    for pat in np.unique(idx):
        v = [m for m in range(t_) if (pat >> m) & 1]
        if len(v) == t_ or not v:
            continue
        rows = np.where(idx == pat)[0]
        for m in range(t_):
            if m in v:
                continue
            left = [x for x in v if x < m]
            right = [x for x in v if x > m]
            if not left:
                f[rows, m] = f[rows, right[0]]
            elif not right:
                f[rows, m] = f[rows, left[-1]]
            else:
                lo, hi = left[-1], right[0]
                w = (m - lo) / (hi - lo)
                f[rows, m] = (1 - w) * f[rows, lo] + w * f[rows, hi]
    return f


def predict_raster(predict_fn, composite, out, cropland=None, cropland_threshold=0.35, rows=256, min_valid_months=6,
                   n_months=7, n_values=11, nodata=-32768):
    """predict_fn(X (N, 77) float32) -> (codes (N,), confidence (N,)). Writes a 3-band float32 GeoTIFF."""
    import rasterio
    from rasterio.windows import Window

    t0, n, n_ignored = time.time(), 0, 0
    if cropland is None:
        print("WARNING: no cropland map given -> every valid pixel gets a crop type")
    with rasterio.open(composite) as src:
        if src.count != n_months * n_values:
            raise ValueError(f"expected {n_months * n_values} bands, found {src.count}")
        crop = rasterio.open(cropland) if cropland else None
        if crop is not None and (crop.width, crop.height, crop.transform) != (src.width, src.height, src.transform):
            raise ValueError("cropland map and composite must be on the same grid (size and transform)")
        prof = src.profile.copy()
        prof.update(count=3, dtype="float32", nodata=-1, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
        prof.pop("predictor", None)
        with rasterio.open(out, "w", **prof) as dst:
            for b, d in enumerate(["cdl_crop_code_0_ignored", "croptype_confidence", "cropland_probability"], 1):
                dst.set_band_description(b, d)
            for r0 in range(0, src.height, rows):
                h = min(rows, src.height - r0)
                win = Window(0, r0, src.width, h)
                X = src.read(window=win).reshape(n_months, n_values, h * src.width)
                ok = (X != nodata).all(1)                                       # (months, pixels)
                use = ok.sum(0) >= min_valid_months
                cp = crop.read(1, window=win).reshape(-1).astype(np.float32) if crop is not None else np.full(h * src.width, -1, np.float32)
                if crop is not None:
                    gate = np.isfinite(cp) & (cp >= cropland_threshold)
                    n_ignored += int((use & ~gate & (cp >= 0)).sum())
                    use &= gate
                code = np.zeros(h * src.width, np.float32)
                conf = np.full(h * src.width, -1, np.float32)
                if use.any():
                    f = np.transpose(X[:, :, use], (2, 0, 1)).astype(np.float32) / 10000.0
                    f = fill_months(f, ok[:, use].T).reshape(-1, n_months * n_values)
                    c, p = predict_fn(f)
                    code[use], conf[use] = c, np.nan_to_num(p, nan=-1)
                    n += len(c)
                dst.write(code.reshape(h, src.width), 1, window=win)
                dst.write(conf.reshape(h, src.width), 2, window=win)
                dst.write(cp.reshape(h, src.width), 3, window=win)
        if crop is not None:
            crop.close()
    print(f"crop type for {n:,} pixels, {n_ignored:,} ignored (cropland probability < {cropland_threshold}) "
          f"in {time.time() - t0:.0f} s -> {out}")
    return dict(predicted=n, ignored=n_ignored)


# ------------------------------------------------------------------------------------------------ commands
def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def cmd_predict(paths: Paths, a) -> int:
    mp = resolve_model_path(paths, a.model, not a.unfrozen, a.device)
    pr = Predictor(mp, a.device)
    df = read_table(Path(a.input))
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"{a.input}: {len(missing)} feature columns missing, e.g. {missing[:5]} (expected src/code/common.FEATURES)")
    X = df[FEATURES].to_numpy(np.float32)
    bad = ~np.isfinite(X).all(1)
    if bad.any():
        raise ValueError(f"{a.input}: {int(bad.sum())} rows with missing / non-finite features (rows {np.where(bad)[0][:10].tolist()} ...)")
    cp = None
    if a.cropland_col:
        if a.cropland_col not in df.columns:
            raise ValueError(f"column {a.cropland_col!r} not in {a.input}")
        cp = df[a.cropland_col].to_numpy(np.float32)
    else:
        LOG.warning("no --cropland-col: every pixel gets a crop type (no cropland gate)")
    out = pr.predict(X, cp, a.threshold)
    res = df[[c for c in df.columns if c not in FEATURES]].copy()
    res["used"] = out["used"]
    res["cdl_code"] = out["cdl_code"]
    res["crop_name"] = out["class_name"]
    res["confidence"] = np.round(out["confidence"], 6)
    for k in range(out["topk_index"].shape[1]):
        res[f"top{k + 1}_name"] = [pr.names[i] if i >= 0 else "" for i in out["topk_index"][:, k]]
        res[f"top{k + 1}_prob"] = np.round(out["topk_prob"][:, k], 6)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    if a.jsonl:
        res.to_json(a.jsonl, orient="records", lines=True)
    LOG.info("%s pixels -> %s | used %s, ignored by the cropland gate %s | model %s (%s)", f"{len(df):,}", a.out,
             f"{int(out['used'].sum()):,}", f"{int((~out['used']).sum()):,}", mp.name, pr.meta.get("model_name"))
    return 0


def cmd_raster(paths: Paths, a) -> int:
    mp = resolve_model_path(paths, a.model, not a.unfrozen, a.device)
    pr = Predictor(mp, a.device)

    def predict_fn(X):
        o = pr.predict(X)
        return o["cdl_code"], o["confidence"]

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    predict_raster(predict_fn, a.composite, a.out, a.cropland, a.threshold)
    return 0


PKG_MODEL_PY = '''
"""GeoCrop crop-type model package: load the model and predict CDL crop codes for pixels.

    from croptype_model import load_model
    m = load_model()                                     # CPU by default; load_model("cuda") on a GPU
    codes, confidence = m.predict(X, cropland_prob=p)    # X (N, 77) = 7 months x 11 values, month-major
Pixels with cropland probability < 0.35 get code 0 (ignored). codes: CDL crop code, 9999 = other crops.
Only numpy and torch are needed (the model is a frozen TorchScript file; model/model_export.pt + croptype_src/ are the
unfrozen fallback).
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = __FEATURES__
T, NB = 7, 11
CROPLAND_THRESHOLD = 0.35


class CropTypeModel:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        frozen = os.path.join(HERE, "model", "model_frozen.pt")
        if os.path.exists(frozen) and self.device.type == "cpu":    # frozen TorchScript = CPU format; GPU -> unfrozen
            extra = {"croptype_meta.json": ""}
            self.ts = torch.jit.load(frozen, map_location=self.device, _extra_files=extra)
            self.meta = json.loads(extra["croptype_meta.json"])
            self._fwd = self.ts
        else:                                                    # fallback: unfrozen export + bundled architecture code
            sys.path.insert(0, HERE)
            from croptype_src.models import InferenceWrapper, build_model
            rec = torch.load(os.path.join(HERE, "model", "model_export.pt"), map_location="cpu", weights_only=True)
            net = build_model(rec["model_name"], int(rec["num_classes"]), rec["model_params"])
            net.load_state_dict(rec["model_state"])
            self._fwd = InferenceWrapper(net, rec["normaliser"]["mu"], rec["normaliser"]["sd"]).to(self.device).eval()
            self.meta = {k: rec[k] for k in ("model_name", "class_codes", "class_names", "num_classes")}
        self.codes = np.asarray(self.meta["class_codes"], np.int64)
        self.names = list(self.meta["class_names"])

    @torch.no_grad()
    def predict_proba(self, X, batch=20000):
        X = np.asarray(X, np.float32)
        if X.ndim != 2 or X.shape[1] != T * NB:
            raise ValueError(f"expected (N, {T * NB}) features, got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("non-finite features")
        out = [self._fwd(torch.from_numpy(X[s:s + batch]).to(self.device)).float().cpu() for s in range(0, len(X), batch)]
        return (torch.cat(out) if out else torch.zeros(0, len(self.names))).numpy()

    def predict(self, X, cropland_prob=None, cropland_threshold=CROPLAND_THRESHOLD, batch=20000):
        X = np.asarray(X, np.float32)
        if cropland_prob is None:
            keep = np.ones(len(X), bool)
        else:
            p = np.asarray(cropland_prob, np.float32)
            keep = np.isfinite(p) & (p >= 0) & (p >= cropland_threshold)
        codes = np.zeros(len(X), np.int64)
        conf = np.full(len(X), np.nan, np.float32)
        if keep.any():
            P = self.predict_proba(X[keep], batch)
            i = P.argmax(1)
            codes[keep], conf[keep] = self.codes[i], P[np.arange(len(P)), i]
        return codes, conf


def load_model(device="cpu"):
    return CropTypeModel(device)
'''

PKG_PREDICT_PY = '''
"""predict_croptype.py - crop-type map from a 77-band monthly composite GeoTIFF (same input as the cropland package).

    python predict_croptype.py --composite aoi_composite.tif --cropland cropland.tif --out crop_type.tif [--cropland-threshold 0.35]
INPUT  composite: 77 bands = 7 months (Apr..Oct) x 11 (B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 NDVI), int16 = value x 10000,
       nodata -32768. --cropland: output of predict_cropland.py (band 1 = cropland probability, nodata -1).
OUTPUT GeoTIFF: band 1 CDL crop code (0 = ignored / no data, 9999 = other crops), band 2 confidence (-1 none),
       band 3 cropland probability used for the gate (-1 none).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))          # croptype_model.py next to this file
from croptype_model import load_model  # noqa: E402

__FUNCS__

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--composite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cropland", help="output of predict_cropland.py (band 1 = cropland probability)")
    ap.add_argument("--cropland-threshold", type=float, default=0.35, help="ignore pixels with cropland probability below this")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    m = load_model(a.device)
    predict_raster(lambda X: m.predict(X), a.composite, a.out, a.cropland, a.cropland_threshold)
'''


def cmd_package(paths: Paths, a) -> int:
    run_dir = paths.run_dir(a.run)
    man_p = run_dir / "export_manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(f"{man_p} missing - run: python -m src.code.validate --run {a.run}")
    man = read_json(man_p)
    name = a.name or "croptype_model"
    pkg = paths.model / "production" / name
    if pkg.exists():
        backup_path(pkg)
    (pkg / "model").mkdir(parents=True)
    (pkg / "croptype_src").mkdir()
    shutil.copy2(run_dir / man["export"]["export"], pkg / "model" / "model_export.pt")
    if man["export"].get("frozen"):
        shutil.copy2(run_dir / man["export"]["frozen"], pkg / "model" / "model_frozen.pt")
    src_models = (_ROOT / "src" / "code" / "models.py").read_text(encoding="utf-8")
    assert src_models.count("from src.code.common import DOY, NB, T") == 1
    (pkg / "croptype_src" / "models.py").write_text(src_models.replace("from src.code.common import DOY, NB, T",
                                                                       "from croptype_src.common import DOY, NB, T"), encoding="utf-8")
    (pkg / "croptype_src" / "common.py").write_text("DOY = [105, 135, 166, 196, 227, 258, 288]\nT, NB = 7, 11\n", encoding="utf-8")
    (pkg / "croptype_src" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "croptype_model.py").write_text(PKG_MODEL_PY.lstrip().replace("__FEATURES__", repr(FEATURES)), encoding="utf-8")
    funcs = inspect.getsource(fill_months) + "\n\n" + inspect.getsource(predict_raster)
    (pkg / "predict_croptype.py").write_text(PKG_PREDICT_PY.lstrip().replace("__FUNCS__", funcs.rstrip()), encoding="utf-8")
    write_json(pkg / "model" / "classes.json", dict(index_to_cdl_code=man["class_codes"], index_to_name=man["class_names"], other_crops_code=9999))
    test_dir = paths.logs / "test" / (a.metrics_run or a.run)
    tA = read_json(test_dir / "testA_metrics.json") if (test_dir / "testA_metrics.json").exists() else None
    tB = read_json(test_dir / "testB_summary.json") if (test_dir / "testB_summary.json").exists() else None
    pick = read_json(paths.logs / "test" / "production_pick.json") if (paths.logs / "test" / "production_pick.json").exists() else None
    card = dict(package=name, built=now_iso(), run=a.run, metrics_run=a.metrics_run or a.run, model=man["model"], parameters=man["n_params"],
                split_trained=man["split"], best_epoch=man["best_epoch"], val_metrics=man["val_metrics"],
                test_A=None if tA is None else tA["metrics"], test_B=None if tB is None else {k: tB[k] for k in ("mean_macro_F1", "worst_macro_F1", "areas")},
                production_pick=pick, cropland_gate=f"crop type only where cropland probability >= {DEFAULT_CROPLAND_THRESHOLD}",
                input="77 values per pixel = 7 months (Apr..Oct) x 11 (B02 B03 B04 B05 B06 B07 B08 B8A B11 B12 NDVI), month-major, reflectance 0-1",
                output="CDL crop code (model/classes.json; 9999 = other crops; 0 = ignored by the cropland gate)",
                frozen=man["export"].get("frozen") is not None, export_sha256=sha256_file(pkg / "model" / "model_export.pt"))
    write_json(pkg / "model_card.json", card)
    (pkg / "requirements.txt").write_text("numpy\ntorch\nrasterio\n", encoding="utf-8")
    (pkg / "README_DEPLOY.md").write_text(textwrap.dedent(f"""
        # GeoCrop crop-type model ({man['model']}, {man['n_params']:,} parameters)

        Built {card['built']} from run `{a.run}` of the CroptypeModel repository. Test A macro F1:
        {None if tA is None else round(tA['metrics']['macro_F1'], 4)} (run `{card['metrics_run']}`); Test B mean macro F1:
        {None if tB is None else round(tB['mean_macro_F1'], 4)}. Runs on CPU; a GPU is optional.

        Cropland gate: a pixel gets a crop type only if the cropland model gives it a probability of at least 0.35;
        other pixels get code 0. Change it with `cropland_threshold` / `--cropland-threshold`.

        Python:
            from croptype_model import load_model
            m = load_model()
            codes, confidence = m.predict(X, cropland_prob=p_cropland)   # X: (N, 77), month-major, reflectance 0-1

        Map (run the cropland model first):
            python predict_croptype.py --composite aoi_composite.tif --cropland cropland.tif --out crop_type.tif

        Output GeoTIFF: band 1 CDL crop code (0 = ignored / no data, 9999 = other crops; names in model/classes.json),
        band 2 confidence, band 3 cropland probability used. Details: model_card.json.
        """).lstrip(), encoding="utf-8")
    # self-test: the package (loaded like a user would) must reproduce the repository predictor on real pixels
    spec = importlib.util.spec_from_file_location("croptype_model_pkg_selftest", pkg / "croptype_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pm = mod.load_model("cpu")
    selftest = dict(ok=None, note="processed data not found - skipped")
    try:
        from src.code.dataset import PixelData

        data = PixelData(paths)
        X, y, _ = data.get("A", "va", limit=2000, seed=0)
        ref = Predictor(run_dir / man["export"]["export"], "cpu").predict_proba(X)
        got = pm.predict_proba(X)
        diff = float(np.abs(ref - got).max())
        codes, conf = pm.predict(X, cropland_prob=np.where(np.arange(len(X)) % 2 == 0, 0.9, 0.1))
        gate_ok = bool((codes[1::2] == 0).all() and (codes[0::2] > 0).all())
        selftest = dict(ok=bool(diff < 1e-4 and gate_ok), pixels=int(len(X)), max_abs_diff=diff, cropland_gate_ok=gate_ok,
                        same_class=float((ref.argmax(1) == got.argmax(1)).mean()))
    except FileNotFoundError as e:
        selftest["note"] = str(e)
    write_json(pkg / "selftest.json", selftest)
    if selftest["ok"] is False:
        raise RuntimeError(f"package self-test failed: {selftest}")
    zp = pkg.parent / f"{name}.zip"
    if zp.exists():
        backup_path(zp)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(pkg.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, Path(name) / f.relative_to(pkg))
    write_json(pkg.parent / f"{name}_manifest.json", dict(card, zip=zp.name, zip_sha256=sha256_file(zp), selftest=selftest))
    LOG.info("package %s (%s, frozen %s) -> %s | self-test %s", name, man["model"], card["frozen"], zp, selftest)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for cmd in ("predict", "raster"):
        p = sub.add_parser(cmd)
        add_common_args(p)
        p.add_argument("--model", required=True, help="run name or path to an epoch_validated_XXX(.pt|_frozen.pt) file")
        p.add_argument("--out", required=True)
        p.add_argument("--threshold", type=float, default=DEFAULT_CROPLAND_THRESHOLD, help="cropland gate (default 0.35)")
        p.add_argument("--device", default="auto")
        p.add_argument("--unfrozen", action="store_true", help="use the unfrozen export even if a frozen one exists")
        if cmd == "predict":
            p.add_argument("--input", required=True, help="CSV or parquet with the 77 feature columns")
            p.add_argument("--cropland-col", default=None, help="column with the cropland probability")
            p.add_argument("--jsonl", default=None, help="also write the predictions as JSON lines")
        else:
            p.add_argument("--composite", required=True)
            p.add_argument("--cropland", default=None, help="cropland probability GeoTIFF (predict_cropland.py output)")
    p = sub.add_parser("package")
    add_common_args(p)
    p.add_argument("--run", required=True, help="validated run to package (usually final_<run>)")
    p.add_argument("--metrics-run", default=None, help="Test A run whose test scores go into the model card")
    p.add_argument("--name", default=None, help="package name (default croptype_model)")
    a = ap.parse_args(argv)
    paths = Paths(a.repo_root)
    setup_logging(paths, "inference", a.command)
    return {"predict": cmd_predict, "raster": cmd_raster, "package": cmd_package}[a.command](paths, a)


if __name__ == "__main__":
    sys.exit(main())
