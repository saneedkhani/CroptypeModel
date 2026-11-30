"""Data stage 2: crop classes and the fixed splits of Test A, Test B and the production fit.

Input
    src/data/processed/meta_cropland.csv + manifest.json   (processing1.py)
    configs/train_config.yaml, section data:               (class rule, split shares, caps, seed)
    configs/reference_testA.json                           (classes and counts of the earlier Kaggle/Colab tests)

Output (src/data/processed/splits/, local only)
    labels.npz           yA (N,) int16 Test A class index | yB (N,) int16 Test B class index | part (N,) int8 0/1/2
    classes_A.json       Test A: 33 CDL crops with >= 2000 cropland pixels + "Other crops" (code 9999) = 34 classes
    classes_B.json       Test B: crops with >= 1000 pixels in >= 3 areas + "Other crops" = 11 classes
    split_A.npz          tr / va / te pixel indices of Test A
    split_B1.npz .. B8   Test B (leave one area out): train on 7 areas, test on area N
    split_final.npz      production fit: tr = train + test blocks (cap per class), va = validation blocks
    classes_testA.csv    class table: pixels, train, val, test, areas
    splits_manifest.json counts, sha256 of every index array, comparison with the reference

Split rules (unchanged from the earlier tests, so results stay comparable):
    Test A  in each area the 256 x 256 px blocks are shuffled (seed*100 + area) and assigned 70 / 10 / 20 % of the
            area's pixels to train / val / test. Train <= 10,000 px per class (seed 1), val <= 2,000 per class (seed 2),
            test 400,000 px drawn at random from the test blocks (seed 3).
    Test B  for area a: train = other areas' train+test blocks (<= 4,000 px per class, seed 10+a), val = other areas'
            validation blocks (<= 2,000 per class, seed 20+a), test = 100,000 px of area a (seed 30+a).
    final   train = all train+test blocks (<= 20,000 px per class, seed 101), val = validation blocks (seed 102).

CLI
    python -m src.data.processing2 build [--fresh]
    python -m src.data.processing2 inspect
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.code.common import (LOG, OTHER_CROPS_CODE, Paths, add_common_args, backup_path, config_hash,  # noqa: E402
                             git_commit, load_yaml, now_iso, read_json, setup_logging, sha256_array, write_json)

CDL_NAMES = {
    1: "Corn", 2: "Cotton", 3: "Rice", 4: "Sorghum", 5: "Soybeans", 6: "Sunflower", 10: "Peanuts", 11: "Tobacco",
    12: "Sweet Corn", 13: "Pop or Orn Corn", 14: "Mint", 21: "Barley", 22: "Durum Wheat", 23: "Spring Wheat",
    24: "Winter Wheat", 25: "Other Small Grains", 26: "Dbl Crop WinWht/Soybeans", 27: "Rye", 28: "Oats", 29: "Millet",
    30: "Speltz", 31: "Canola", 32: "Flaxseed", 33: "Safflower", 34: "Rape Seed", 35: "Mustard", 36: "Alfalfa",
    37: "Other Hay/Non Alfalfa", 38: "Camelina", 39: "Buckwheat", 41: "Sugarbeets", 42: "Dry Beans", 43: "Potatoes",
    44: "Other Crops", 45: "Sugarcane", 46: "Sweet Potatoes", 47: "Misc Vegs & Fruits", 48: "Watermelons", 49: "Onions",
    50: "Cucumbers", 51: "Chick Peas", 52: "Lentils", 53: "Peas", 54: "Tomatoes", 55: "Caneberries", 56: "Hops",
    57: "Herbs", 58: "Clover/Wildflowers", 59: "Sod/Grass Seed", 60: "Switchgrass", 61: "Fallow/Idle Cropland",
    66: "Cherries", 67: "Peaches", 68: "Apples", 69: "Grapes", 70: "Christmas Trees", 71: "Other Tree Crops",
    72: "Citrus", 74: "Pecans", 75: "Almonds", 76: "Walnuts", 77: "Pears", 204: "Pistachios", 205: "Triticale",
    206: "Carrots", 207: "Asparagus", 208: "Garlic", 209: "Cantaloupes", 210: "Prunes", 211: "Olives", 212: "Oranges",
    213: "Honeydew Melons", 214: "Broccoli", 215: "Avocados", 216: "Peppers", 217: "Pomegranates", 218: "Nectarines",
    219: "Greens", 220: "Plums", 221: "Strawberries", 222: "Squash", 223: "Apricots", 224: "Vetch",
    225: "Dbl Crop WinWht/Corn", 226: "Dbl Crop Oats/Corn", 227: "Lettuce", 228: "Dbl Crop Triticale/Corn",
    229: "Pumpkins", 230: "Dbl Crop Lettuce/Durum Wht", 231: "Dbl Crop Lettuce/Cantaloupe", 232: "Dbl Crop Lettuce/Cotton",
    233: "Dbl Crop Lettuce/Barley", 234: "Dbl Crop Durum Wht/Sorghum", 235: "Dbl Crop Barley/Sorghum",
    236: "Dbl Crop WinWht/Sorghum", 237: "Dbl Crop Barley/Corn", 238: "Dbl Crop WinWht/Cotton",
    239: "Dbl Crop Soybeans/Cotton", 240: "Dbl Crop Soybeans/Oats", 241: "Dbl Crop Corn/Soybeans", 242: "Blueberries",
    243: "Cabbage", 244: "Cauliflower", 245: "Celery", 246: "Radishes", 247: "Turnips", 248: "Eggplants", 249: "Gourds",
    250: "Cranberries", 254: "Dbl Crop Barley/Soybeans"}


# ---------------------------------------------------------------------------------------------- split primitives
def class_map(cdl: np.ndarray, codes: list[int]) -> tuple[np.ndarray, list[str]]:
    other = len(codes)
    y = pd.Series(cdl).map({c: i for i, c in enumerate(codes)}).fillna(other).astype(np.int64).to_numpy()
    names = [CDL_NAMES.get(c, str(c)) for c in codes]
    if (y == other).any():
        names.append("Other crops")
    return y, names


def block_split(area: np.ndarray, block: np.ndarray, shares, seed: int) -> np.ndarray:
    """Per area: shuffle the blocks, assign them to train / val / test until the pixel shares are reached."""
    part = np.full(len(area), -1)
    for a in np.unique(area):
        ia = np.where(area == a)[0]
        blocks = np.unique(block[ia])
        rng = np.random.default_rng(seed * 100 + int(a))
        rng.shuffle(blocks)
        c = pd.Series(block[ia]).value_counts().reindex(blocks).to_numpy().cumsum() / len(ia)
        lab = np.where(c <= shares[0], 0, np.where(c <= shares[0] + shares[1], 1, 2))
        lab[0] = 0                                                       # at least one train block per area
        part[ia] = pd.Series(lab, index=blocks).reindex(block[ia]).to_numpy()
    assert (part >= 0).all()
    return part


def cap_per_class(idx: np.ndarray, y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(y[idx]):
        ic = idx[y[idx] == c]
        out.append(rng.choice(ic, min(cap, len(ic)), replace=False))
    return np.sort(np.concatenate(out)).astype(np.int64)


def cap_total(idx: np.ndarray, cap: int, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(idx, min(cap, len(idx)), replace=False)).astype(np.int64)


def frozen_codes(computed: list[int], ref_codes: list[int] | None, what: str, allow_new: bool) -> list[int]:
    """Use the reference class order when the class set is the same (keeps class indices and sampling identical)."""
    if ref_codes is None:
        return computed
    if computed == ref_codes:
        return computed
    if set(computed) == set(ref_codes):
        LOG.warning("%s: same classes as the reference, different order (count ties) -> reference order used", what)
        return list(ref_codes)
    msg = (f"{what}: classes differ from configs/reference_testA.json\n  only here: {sorted(set(computed) - set(ref_codes))}"
           f"\n  only in reference: {sorted(set(ref_codes) - set(computed))}")
    if not allow_new:
        raise RuntimeError(msg + "\n  -> different dataset? Use --allow-new-classes to continue (results not comparable).")
    LOG.warning(msg)
    return computed


# ---------------------------------------------------------------------------------------------- build
def run_build(paths: Paths, fresh: bool, allow_new: bool) -> dict:
    cfg = load_yaml(paths.configs / "train_config.yaml")["data"]
    seed = int(load_yaml(paths.configs / "train_config.yaml")["seed"])
    man_p = paths.processed / "manifest.json"
    if not man_p.exists():
        raise FileNotFoundError("src/data/processed/manifest.json missing - run: python -m src.data.processing1 build")
    man = read_json(man_p)
    out = paths.splits
    sm_p = out / "splits_manifest.json"
    key = dict(meta_sha256=man["meta"]["sha256"], data_cfg=config_hash(cfg), seed=seed)
    if sm_p.exists() and not fresh:
        old = read_json(sm_p)
        if old.get("key") == key:
            LOG.info("splits are up to date (same processed data and data settings) - nothing to do (--fresh to rebuild)")
            return old
        raise RuntimeError("splits were built from other data or data settings - run with --fresh (old splits are kept)")
    if fresh:
        backup_path(out)
    out.mkdir(parents=True, exist_ok=True)
    ref_p = paths.configs / "reference_testA.json"
    ref = read_json(ref_p) if ref_p.exists() else None

    meta = pd.read_csv(paths.processed / man["meta"]["file"], usecols=["idx", "aoi", "block", "cdl_code"])
    assert (meta["idx"].to_numpy() == np.arange(len(meta))).all(), "meta_cropland.csv rows out of order"
    area, block, cdl = meta["aoi"].to_numpy(), meta["block"].to_numpy(np.int64), meta["cdl_code"].to_numpy(np.int64)
    n = len(meta)
    LOG.info("cropland pixels: %s | areas %s | CDL crops %d", f"{n:,}", sorted(np.unique(area).tolist()), len(np.unique(cdl)))

    cnt = pd.Series(cdl).value_counts()
    codes_a = frozen_codes([int(c) for c in cnt.index if cnt[c] >= cfg["min_class_px"]], ref and ref["codes_A"], "Test A", allow_new)
    ya, names_a = class_map(cdl, codes_a)
    pa = pd.crosstab(cdl, area)
    codes_b = [int(c) for c in cnt.index if (pa.loc[c] >= cfg["loao_min_px_area"]).sum() >= cfg["loao_min_areas"]]
    codes_b = frozen_codes(codes_b, ref and ref["codes_B"], "Test B", allow_new)
    yb, names_b = class_map(cdl, codes_b)
    part = block_split(area, block, cfg["split"], seed)
    LOG.info("block split: train %.3f | val %.3f | test %.3f of the pixels", *[(part == k).mean() for k in range(3)])

    splits: dict[str, dict[str, np.ndarray]] = {}
    ia = {k: np.where(part == k)[0] for k in range(3)}
    splits["A"] = dict(tr=cap_per_class(ia[0], ya, cfg["train_cap"], 1), va=cap_per_class(ia[1], ya, cfg["val_cap"], 2),
                       te=cap_total(ia[2], cfg["test_cap"], 3))
    for a in sorted(np.unique(area).tolist()):
        tr_pool, te_pool = np.where(area != a)[0], np.where(area == a)[0]
        splits[f"B{a}"] = dict(tr=cap_per_class(tr_pool[part[tr_pool] != 1], yb, cfg["loao_train_cap"], 10 + a),
                               va=cap_per_class(tr_pool[part[tr_pool] == 1], yb, cfg["val_cap"], 20 + a),
                               te=cap_total(te_pool, cfg["loao_test_cap"], 30 + a))
    splits["final"] = dict(tr=cap_per_class(np.where(part != 1)[0], ya, cfg["final_cap"], 101),
                           va=cap_per_class(np.where(part == 1)[0], ya, cfg["val_cap"], 102), te=np.zeros(0, np.int64))
    for k, s in splits.items():
        if k != "final":
            assert not (set(s["tr"].tolist()) & set(s["te"].tolist())), f"{k}: train/test overlap"
        assert not (set(s["tr"].tolist()) & set(s["va"].tolist())), f"{k}: train/val overlap"

    np.savez(out / "labels.npz", yA=ya.astype(np.int16), yB=yb.astype(np.int16), part=part.astype(np.int8))
    for k, s in splits.items():
        np.savez(out / f"split_{k}.npz", **s)
    codes_a_out = codes_a + ([OTHER_CROPS_CODE] if len(names_a) > len(codes_a) else [])
    codes_b_out = codes_b + ([OTHER_CROPS_CODE] if len(names_b) > len(codes_b) else [])
    nc_a, nc_b = len(names_a), len(names_b)
    write_json(out / "classes_A.json", dict(scheme="A", index_to_cdl_code=codes_a_out, index_to_name=names_a,
                                             other_crops_code=OTHER_CROPS_CODE, pixels=np.bincount(ya, minlength=nc_a).tolist(),
                                             rule=f"CDL crop with >= {cfg['min_class_px']} cropland pixels, others merged"))
    write_json(out / "classes_B.json", dict(scheme="B", index_to_cdl_code=codes_b_out, index_to_name=names_b,
                                             other_crops_code=OTHER_CROPS_CODE, pixels=np.bincount(yb, minlength=nc_b).tolist(),
                                             rule=f">= {cfg['loao_min_px_area']} pixels in >= {cfg['loao_min_areas']} areas, others merged"))
    tab = pd.DataFrame({"class": names_a, "cdl_code": codes_a_out, "pixels": np.bincount(ya, minlength=nc_a),
                        "train": np.bincount(ya[splits["A"]["tr"]], minlength=nc_a),
                        "val": np.bincount(ya[splits["A"]["va"]], minlength=nc_a),
                        "test": np.bincount(ya[splits["A"]["te"]], minlength=nc_a),
                        "areas": [len(np.unique(area[ya == k])) for k in range(nc_a)]})
    tab.to_csv(out / "classes_testA.csv", index=False)
    LOG.info("Test A classes:\n%s", tab.to_string())
    LOG.info("Test B classes (%d): %s", nc_b, names_b)

    checks: dict = {}
    if ref:
        checks = dict(classes_A=codes_a_out == ref["codes_A"] + [OTHER_CROPS_CODE], classes_B=codes_b_out == ref["codes_B"] + [OTHER_CROPS_CODE],
                      pixels_per_class=tab["pixels"].tolist() == ref["testA_pixels"],
                      train_per_class=tab["train"].tolist() == ref["testA_train"],
                      test_per_class=tab["test"].tolist() == ref["testA_test"])
        checks["all"] = all(checks.values())
        (LOG.info if checks["all"] else LOG.warning)(
            "reference check (same classes and per-class train/test counts as the earlier Kaggle/Colab tests): %s %s",
            "PASSED" if checks["all"] else "FAILED - results are not comparable with the earlier runs", checks)
    sm = dict(created=now_iso(), git_commit=git_commit(paths.root), key=key, data_cfg=cfg, seed=seed, n_pixels=n,
              classes=dict(A=nc_a, B=nc_b), reference_check=checks,
              splits={k: {p: dict(n=int(len(v)), sha256=sha256_array(v)) for p, v in s.items()} for k, s in splits.items()},
              block_shares=[float((part == k).mean()) for k in range(3)])
    write_json(sm_p, sm)
    for k, s in splits.items():
        LOG.info("split %-6s train %8s | val %7s | test %8s", k, f"{len(s['tr']):,}", f"{len(s['va']):,}", f"{len(s['te']):,}")
    LOG.info("written: %s", out)
    return sm


def run_inspect(paths: Paths) -> int:
    sm_p = paths.splits / "splits_manifest.json"
    if not sm_p.exists():
        LOG.error("no splits yet - run: python -m src.data.processing2 build")
        return 1
    sm = read_json(sm_p)
    LOG.info("splits built %s | pixels %s | classes %s | reference check %s", sm["created"], f"{sm['n_pixels']:,}", sm["classes"],
             sm.get("reference_check", {}).get("all"))
    for k, s in sm["splits"].items():
        LOG.info("split %-6s %s", k, {p: v["n"] for p, v in s.items()})
    LOG.info("\n%s", pd.read_csv(paths.splits / "classes_testA.csv").to_string())
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "inspect"])
    add_common_args(ap)
    ap.add_argument("--fresh", action="store_true", help="rebuild; the old splits folder is renamed, not deleted")
    ap.add_argument("--allow-new-classes", action="store_true", help="continue when the classes differ from the reference")
    a = ap.parse_args(argv)
    paths = Paths(a.repo_root)
    setup_logging(paths, "data", f"processing2_{a.command}")
    if a.command == "inspect":
        return run_inspect(paths)
    run_build(paths, a.fresh, a.allow_new_classes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
