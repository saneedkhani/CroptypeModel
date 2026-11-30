"""Testing CLI: Test A (held-out spatial blocks), Test B (leave one area out), ranking and production pick.

    python -m src.code.test testa --run tempcnn_A_hpo             # 400,000 Test A test pixels, validated export
    python -m src.code.test testa --run tempcnn_A_hpo --frozen    # same with the frozen TorchScript export
    python -m src.code.test loao --run tempcnn_A_hpo              # Test B: 8 folds, each trained with the run's settings
    python -m src.code.test compare                               # ranking of every tested run + the reference results
    python -m src.code.test compare --rule best                   # production pick = top score instead of lightest tied

Outputs (outputs/logs/test/)
    <run>/testA_metrics.json, testA_per_class.csv, testA_confusion.csv
    <run>/testB_area<N>.json, testB_summary.csv, testB_summary.json      (fold models: outputs/model/<run>__B<N>/)
    ranking.csv, ranking.md, production_pick.json
Ranking: macro F1 on Test A (primary metric; every crop counts the same). "tied_with_best": the 95 % bootstrap
interval (20,000 resamples over the 34 classes) of the per-class F1 difference to the best model includes 0.
Production pick (rule lightest_tied, default): the run of this repository with the fewest parameters among the runs
tied with the best model (the reference results of the earlier Kaggle runs take part in the ranking, but cannot be
picked: their models are not in this repository).
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src.code.common import (LOG, Paths, add_common_args, backup_path, get_device, load_train_config, now_iso,  # noqa: E402
                             read_json, setup_logging, write_json)
from src.code.dataset import PixelData  # noqa: E402
from src.code.engine import Predictor, classification_metrics, confusion, fit, per_class_table, predict_proba  # noqa: E402


def _eval_batch(paths: Paths) -> int:
    return int(load_train_config(paths)["runtime"].get("eval_batch_size", 4096))


def test_a(paths: Paths, run: str, data: PixelData, frozen: bool = False, device: str = "auto") -> dict:
    run_dir = paths.run_dir(run)
    mp = run_dir / "export_manifest.json"
    if not mp.exists():
        raise FileNotFoundError(f"{mp} missing - run: python -m src.code.validate --run {run}")
    man = read_json(mp)
    if man["split"] != "A":
        raise RuntimeError(f"run {run} was trained on split {man['split']!r}; Test A needs a run trained on split A "
                           "(the production fit 'final' uses the test blocks for training)")
    key = "frozen" if frozen else "export"
    if not man["export"].get(key):
        raise RuntimeError(f"{run}: no {key} export ({man['export'].get('frozen_error')})")
    exp = run_dir / man["export"][key]
    pr = Predictor(exp, device, _eval_batch(paths))
    Xte, yte, _ = data.get("A", "te")
    cls = data.classes("A")
    t0 = time.time()
    P = pr.predict_proba(Xte)
    if pr.device.type == "cuda":
        torch.cuda.synchronize()
    pred_s = time.time() - t0
    pred = P.argmax(1)
    C = len(cls["index_to_name"])
    m = classification_metrics(yte, pred, C)
    pc = per_class_table(yte, pred, cls["index_to_name"], cls["index_to_cdl_code"])
    conf = P.max(1)
    out = paths.log_dir("test") / run
    out.mkdir(parents=True, exist_ok=True)
    res = dict(run=run, model=man["model"], n_params=man["n_params"], best_epoch=man["best_epoch"], export=exp.name, frozen=frozen,
               export_sha256=man["export"].get(f"{key}_sha256"), smoke=bool(man.get("meta", {}).get("smoke")), test="A",
               test_pixels=int(len(yte)), classes=C, metrics=m, val_metrics=man["val_metrics"], predict_seconds=round(pred_s, 2),
               pixels_per_second=round(len(yte) / max(pred_s, 1e-9)), device=str(pr.device),
               mean_confidence=float(conf.mean()), share_confidence_below_0_5=float((conf < 0.5).mean()), created=now_iso())
    write_json(out / ("testA_metrics_frozen.json" if frozen else "testA_metrics.json"), res)
    if not frozen:
        pc.to_csv(out / "testA_per_class.csv", index=False)
        pd.DataFrame(confusion(yte, pred, C), index=cls["index_to_name"], columns=cls["index_to_name"]).to_csv(out / "testA_confusion.csv")
    LOG.info("Test A %s (%s%s): macro F1 %.4f | OA %.4f | kappa %.4f | weighted F1 %.4f | %s px in %.1f s on %s | worst classes: %s",
             run, man["model"], ", frozen" if frozen else "", m["macro_F1"], m["OA"], m["kappa"], m["weighted_F1"], f"{len(yte):,}",
             pred_s, pr.device, pc.nsmallest(3, "f1")[["class_name", "f1"]].round(3).values.tolist())
    return res


def loao(paths: Paths, run: str, data: PixelData, areas: list[int], fresh: bool = False, device: str = "auto") -> pd.DataFrame:
    latest = paths.run_dir(run) / "latest.pt"
    if not latest.exists():
        raise FileNotFoundError(f"{latest} missing - train the run first")
    rcfg = torch.load(latest, map_location="cpu", weights_only=True)["rcfg"]
    if rcfg.get("model_name") is None:
        raise RuntimeError(f"{latest}: no resolved config stored")
    cur = load_train_config(paths)
    rcfg["runtime"], rcfg["checkpoint"] = cur["runtime"], cur["checkpoint"]
    if device != "auto":
        rcfg["runtime"]["device"] = device
    out = paths.log_dir("test") / run
    out.mkdir(parents=True, exist_ok=True)
    dev = get_device(rcfg["runtime"]["device"])
    rows = []
    for a in areas:
        split, js = f"B{a}", out / f"testB_area{a}.json"
        if js.exists() and not fresh:
            r = read_json(js)
            rows.append({k: v for k, v in r.items() if k not in ("per_class_f1", "class_names")})
            LOG.info("Test B area %d: already done (macro F1 %.4f) - skipped", a, r["macro_F1"])
            continue
        fold_run = f"{run}__B{a}"
        if fresh:
            backup_path(paths.run_dir(fold_run))
        Xtr, ytr, _ = data.get(split, "tr")
        Xva, yva, _ = data.get(split, "va")
        cls = data.classes(split)
        LOG.info("Test B area %d: train on the other 7 areas (%s px), test on area %d", a, f"{len(ytr):,}", a)
        res = fit(rcfg, Xtr, ytr, Xva, yva, cls, paths.run_dir(fold_run), meta=dict(run=fold_run, split=split, source_run=run))
        Xte, yte, _ = data.get(split, "te")
        P = predict_proba(res["model"], Xte, res["mu"], res["sd"], dev, int(rcfg["runtime"].get("eval_batch_size", 4096)))
        if not np.isfinite(P).all():
            raise RuntimeError(f"Test B area {a}: non-finite probabilities")
        pred = P.argmax(1)
        C = len(cls["index_to_name"])
        m = classification_metrics(yte, pred, C)
        pc = per_class_table(yte, pred, cls["index_to_name"], cls["index_to_cdl_code"])
        row = dict(run=run, area=a, **m, n_train=int(len(ytr)), n_test=int(len(yte)), classes_in_test=int(len(np.unique(yte))),
                   best_epoch=res["best_epoch"], epochs_run=res["epochs_run"], fold_run=fold_run, created=now_iso())
        write_json(js, dict(row, per_class_f1=pc.f1.tolist(), class_names=cls["index_to_name"]))
        rows.append(row)
        LOG.info("Test B area %d: macro F1 %.4f | OA %.4f", a, m["macro_F1"], m["OA"])
    df = pd.DataFrame(rows).sort_values("area")
    df.to_csv(out / "testB_summary.csv", index=False)
    summ = dict(run=run, areas=[int(a) for a in df.area], mean_macro_F1=float(df.macro_F1.mean()), worst_macro_F1=float(df.macro_F1.min()),
                mean_OA=float(df.OA.mean()), complete=len(df) == 8, created=now_iso())
    write_json(out / "testB_summary.json", summ)
    LOG.info("Test B %s: mean macro F1 %.4f | worst area %.4f | mean OA %.4f | areas %s", run, summ["mean_macro_F1"],
             summ["worst_macro_F1"], summ["mean_OA"], summ["areas"])
    return df


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s)


def compare(paths: Paths, rule: str = "lightest_tied", n_boot: int = 20000) -> dict:
    names = read_json(paths.splits / "classes_A.json")["index_to_name"] if (paths.splits / "classes_A.json").exists() else \
        read_json(paths.configs / "reference_testA.json")["names_A"]
    rows, f1s = [], {}
    for js in sorted((paths.logs / "test").glob("*/testA_metrics.json")):
        m = read_json(js)
        if m.get("smoke"):
            continue
        pc = pd.read_csv(js.parent / "testA_per_class.csv").set_index("class_name")["f1"]
        tb = read_json(js.parent / "testB_summary.json") if (js.parent / "testB_summary.json").exists() else {}
        rows.append(dict(name=m["run"], source="this repository", model=m["model"], parameters=m["n_params"], **m["metrics"],
                         testB_mean_macro_F1=tb.get("mean_macro_F1"), testB_worst_area=tb.get("worst_macro_F1"),
                         testB_areas=len(tb.get("areas", [])) or None, predict_s_400k=m["predict_seconds"], packable=True))
        f1s[m["run"]] = pc.reindex(names).to_numpy(float)
    for d in sorted((paths.logs / "reproduction").glob("*")):
        rl = d / "results_long.csv"
        if not rl.exists():
            continue
        df = pd.read_csv(rl)
        tb = df[df.test == "B"].groupby("model").macro_F1.agg(["mean", "min", "count"]) if "test" in df else pd.DataFrame()
        for _, r in df[df.split == "A"].iterrows():
            nm = f"{r.model} [{d.name}]"
            pj = d / "per_class" / f"A__{_slug(r.model)}.json"
            if pj.exists():
                j = read_json(pj)
                f1s[nm] = pd.Series(j["f1"], index=j["names"]).reindex(names).to_numpy(float)
            rows.append(dict(name=nm, source=f"reference: {d.name}", model=r.model, parameters=None, macro_F1=r.macro_F1, OA=r.OA,
                             kappa=r.kappa, weighted_F1=r.weighted_F1,
                             testB_mean_macro_F1=float(tb.loc[r.model, "mean"]) if r.model in tb.index else None,
                             testB_worst_area=float(tb.loc[r.model, "min"]) if r.model in tb.index else None,
                             testB_areas=int(tb.loc[r.model, "count"]) if r.model in tb.index else None,
                             predict_s_400k=r.get("pred_s"), packable=False))
    if not rows:
        raise RuntimeError("nothing to compare: run `test.py testa` first (or add reference results in outputs/logs/reproduction)")
    R = pd.DataFrame(rows)
    # the same reference model can appear in two reference result files -> keep one; repository runs are never merged
    R["_k"] = np.where(R["packable"].astype(bool), R["name"], R["model"] + "|" + R["macro_F1"].round(4).astype(str))
    R = R.drop_duplicates("_k").drop(columns="_k").sort_values("macro_F1", ascending=False).reset_index(drop=True)
    best = R["name"].iloc[0]
    fb = f1s.get(best)
    rng = np.random.default_rng(0)
    gaps, cis, tied = [], [], []
    for nm in R["name"]:
        f = f1s.get(nm)
        if nm == best:
            gaps.append(0.0), cis.append("[+0.000, +0.000]"), tied.append(True)
        elif f is None or fb is None or np.isnan(f).any() or np.isnan(fb).any():
            gaps.append(np.nan), cis.append(""), tied.append(False)
        else:
            dlt = fb - f
            bs = dlt[rng.integers(0, len(dlt), (n_boot, len(dlt)))].mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            gaps.append(float(dlt.mean())), cis.append(f"[{lo:+.3f}, {hi:+.3f}]"), tied.append(bool(lo <= 0))
    R.insert(0, "rank", np.arange(1, len(R) + 1))
    R["gap_to_best"], R["gap_CI95"], R["tied_with_best"] = np.round(gaps, 4), cis, tied
    ours = R[R["packable"].astype(bool)]
    pick, why = None, ""
    if len(ours):
        if rule == "lightest_tied":
            t = ours[ours["tied_with_best"].astype(bool)]
            if len(t):
                pick = t.sort_values(["parameters", "macro_F1"], ascending=[True, False]).iloc[0]
                why = f"fewest parameters among the {len(t)} repository run(s) tied with the best model ({best})"
            else:
                pick = ours.iloc[0]
                why = f"no repository run is tied with the best model ({best}); highest-scoring repository run"
        elif rule == "best":
            pick = ours.iloc[0]
            why = "highest Test A macro F1 among the repository runs"
        else:
            raise ValueError("rule must be lightest_tied | best")
    R["production_pick"] = R["name"] == (pick["name"] if pick is not None else None)
    out = paths.log_dir("test")
    R.to_csv(out / "ranking.csv", index=False)
    cols = ["rank", "name", "parameters", "macro_F1", "OA", "kappa", "gap_CI95", "tied_with_best", "testB_mean_macro_F1", "production_pick"]
    md = ["# Crop-type ranking (Test A macro F1)", "", f"Generated {now_iso()} by `python -m src.code.test compare --rule {rule}`.", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in R.iterrows():
        md.append("| " + " | ".join("" if pd.isna(r[c]) else (f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])) for c in cols) + " |")
    (out / "ranking.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    res = dict(rule=rule, best_overall=best, production_run=None if pick is None else pick["name"], reason=why,
               production=None if pick is None else {k: (None if pd.isna(v) else v) for k, v in pick.to_dict().items()}, created=now_iso())
    write_json(out / "production_pick.json", res)
    LOG.info("ranking (Test A macro F1):\n%s", R[cols].to_string(index=False))
    LOG.info("best overall: %s | production pick (%s): %s - %s", best, rule, res["production_run"], why)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("testa")
    add_common_args(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--all", action="store_true", help="every validated split-A run (smoke runs excluded)")
    p.add_argument("--frozen", action="store_true", help="use the frozen TorchScript export")
    p.add_argument("--device", default="auto")
    p = sub.add_parser("loao")
    add_common_args(p)
    p.add_argument("--run", required=True)
    p.add_argument("--areas", default="1,2,3,4,5,6,7,8")
    p.add_argument("--fresh", action="store_true", help="redo finished folds (old fold runs are kept as backups)")
    p.add_argument("--device", default="auto")
    p = sub.add_parser("compare")
    add_common_args(p)
    p.add_argument("--rule", default="lightest_tied", choices=["lightest_tied", "best"])
    a = ap.parse_args(argv)
    paths = Paths(a.repo_root)
    setup_logging(paths, "test", f"{a.command}_{getattr(a, 'run', None) or 'all'}")
    if a.command == "compare":
        compare(paths, a.rule)
        return 0
    data = PixelData(paths)
    if a.command == "testa":
        runs = [a.run] if a.run else sorted(p.parent.name for p in paths.model.glob("*/export_manifest.json")
                                            if read_json(p)["split"] == "A" and not read_json(p).get("meta", {}).get("smoke"))
        for r in runs:
            test_a(paths, r, data, a.frozen, a.device)
        return 0
    loao(paths, a.run, data, [int(x) for x in a.areas.split(",")], a.fresh, a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
