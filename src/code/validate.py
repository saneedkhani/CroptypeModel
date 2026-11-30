"""Validation CLI: re-evaluate every saved epoch of a run on its validation split, pick the best epoch and export it.

    python -m src.code.validate --run tempcnn_A_hpo
    python -m src.code.validate --all                       # every run folder that has epoch checkpoints

For a run in outputs/model/<run>/ it
  1. loads every checkpoints/epoch_trained_XXX.pt and scores it on the run's validation pixels (the same split and
     subset the run was trained with) -> outputs/logs/validate/<run>/epoch_metrics.csv
  2. selects the epoch with the highest validation macro F1 (ties: earliest epoch) and checks that the re-evaluated
     score equals the score logged during training
  3. writes the inference exports
        outputs/model/<run>/epoch_validated_XXX.pt          unfrozen (state dict + architecture + classes + normaliser)
        outputs/model/<run>/epoch_validated_XXX_frozen.pt   frozen TorchScript (raw 77 features -> probabilities)
     and outputs/model/<run>/export_manifest.json (sha256, sizes, parity check frozen vs unfrozen on real pixels)
The Test A TEST split is not touched here (src/code/test.py).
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

from src.code.common import LOG, Paths, add_common_args, get_device, load_train_config, now_iso, setup_logging, write_json  # noqa: E402
from src.code.dataset import PixelData  # noqa: E402
from src.code.engine import classification_metrics, export_inference, load_record, model_from_record, predict_proba  # noqa: E402


def validate_run(paths: Paths, run_dir: Path, data: PixelData | None = None, device: str = "auto") -> dict:
    run_dir = Path(run_dir)
    files = sorted((run_dir / "checkpoints").glob("epoch_trained_*.pt"))
    if not files:
        best = run_dir / "best.pt"
        if not best.exists():
            raise FileNotFoundError(f"no epoch checkpoints in {run_dir / 'checkpoints'} - train the run first")
        files = [best]
    data = data or PixelData(paths)
    rec0 = load_record(files[-1])
    meta = rec0.get("meta", {})
    split = meta.get("split", "A")
    Xva, yva, _ = data.get(split, "va", per_class=meta.get("per_class_val"), seed=meta.get("subset_seed", 0))
    C = int(rec0["num_classes"])
    if C != len(data.classes(split)["index_to_name"]):
        raise RuntimeError(f"{run_dir.name}: {C} classes in the checkpoint, {len(data.classes(split)['index_to_name'])} in split {split}")
    dev = get_device(device)
    bs = int(load_train_config(paths)["runtime"].get("eval_batch_size", 4096))
    rows = []
    for f in files:
        rec = load_record(f)
        model, mu, sd = model_from_record(rec, dev)
        P = predict_proba(model, Xva, mu, sd, dev, bs)
        if not np.isfinite(P).all():
            LOG.error("%s: non-finite probabilities - epoch skipped", f.name)
            continue
        m = classification_metrics(yva, P.argmax(1), C)
        logged = rec.get("val_metrics", {}).get("val_macro_F1")
        rows.append(dict(epoch=int(rec["epoch"]), file=f.name, macro_F1=round(m["macro_F1"], 6), OA=round(m["OA"], 6),
                         kappa=round(m["kappa"], 6), weighted_F1=round(m["weighted_F1"], 6),
                         val_loss=round(float(-np.log(np.clip(P[np.arange(len(yva)), yva], 1e-12, None)).mean()), 6),
                         logged_macro_F1=logged, matches_training_log=None if logged is None else bool(abs(logged - m["macro_F1"]) < 1e-4)))
    if not rows:
        raise RuntimeError(f"{run_dir.name}: no usable epoch")
    df = pd.DataFrame(rows).sort_values("epoch")
    out_dir = paths.log_dir("validate") / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "epoch_metrics.csv", index=False)
    best = df.sort_values(["macro_F1", "epoch"], ascending=[False, True]).iloc[0]
    rec = load_record(run_dir / "checkpoints" / best.file if (run_dir / "checkpoints" / best.file).exists() else run_dir / best.file)
    ep = int(best.epoch)
    info = export_inference(rec, run_dir / f"epoch_validated_{ep:03d}.pt", run_dir / f"epoch_validated_{ep:03d}_frozen.pt",
                            parity_X=Xva[:2048])
    man = dict(run=run_dir.name, model=rec["model_name"], split=split, best_epoch=ep, selected_by="max validation macro F1 (ties: earliest epoch)",
               val_metrics={k: float(best[k]) for k in ("macro_F1", "OA", "kappa", "weighted_F1", "val_loss")},
               val_pixels=int(len(yva)), epochs_evaluated=int(len(df)), matches_training_log=bool(df.matches_training_log.fillna(True).all()),
               n_params=int(rec["n_params"]), num_classes=C, class_codes=rec["class_codes"], class_names=rec["class_names"],
               meta=meta, export=info, created=now_iso())
    write_json(run_dir / "export_manifest.json", man)
    write_json(out_dir / "export_manifest.json", man)
    LOG.info("%s: %d epochs evaluated | best epoch %d val macro F1 %.4f OA %.4f | re-evaluation matches training log: %s | "
             "export %s | frozen %s", run_dir.name, len(df), ep, best.macro_F1, best.OA, man["matches_training_log"], info["export"],
             info.get("frozen") or f"FAILED ({info.get('frozen_error')})")
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="run name (folder in outputs/model/)")
    g.add_argument("--all", action="store_true", help="validate every run with checkpoints (smoke runs excluded)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    paths = Paths(a.repo_root)
    setup_logging(paths, "validate", a.run or "all")
    data = PixelData(paths)
    runs = [paths.run_dir(a.run)] if a.run else sorted({p.parent.parent for p in paths.model.glob("*/checkpoints/epoch_trained_*.pt")})
    if not runs:
        LOG.error("no runs found in %s", paths.model)
        return 1
    for r in runs:
        validate_run(paths, r, data, a.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
