"""Training CLI: real-data smoke test, resumable training, production fit.

    python -m src.code.train smoke --model tempcnn                     # tiny real subset, 2 epochs, resume + export + predict
    python -m src.code.train train --model tempcnn --from-hpo          # Test A training with the HPO best parameters
    python -m src.code.train train --model tempcnn                     # Test A training with the defaults of train_config.yaml
    python -m src.code.train train --model ltae --set train.epochs=150 --run-name ltae_A_long
    python -m src.code.train final --from-run tempcnn_A_hpo            # production fit (all train + test blocks)

Run folder: outputs/model/<run-name>/ (default run name <model>_<split>_<hpo|default|custom>).
Running the same command again RESUMES from latest.pt (it never silently restarts). --fresh moves the old run folder
to <run-name>.bak-<time> and starts over. --epochs N extends (or limits) the epoch budget of a run.
Options: --config FILE (runtime file; default chosen by GPU memory), --device auto|cpu|cuda, --params best_params.json,
         --set key=value (dotted config keys, repeatable), --repo-root PATH.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.code.common import (LOG, Paths, add_common_args, backup_path, load_train_config, now_iso, parse_set_args,  # noqa: E402
                             read_json, resolve_model_config, runtime_report, setup_logging, timestamp, write_json)
from src.code.dataset import PixelData  # noqa: E402
from src.code.engine import Predictor, fit  # noqa: E402
from src.code.models import MODELS  # noqa: E402


def build_rcfg(paths: Paths, model: str, args) -> tuple[dict, str]:
    cfg = load_train_config(paths, args.config)
    overrides: dict = {}
    source = "default"
    if getattr(args, "from_hpo", False):
        bp = paths.hpo / model / "best_params.json"
        if not bp.exists():
            raise FileNotFoundError(f"{bp} missing - run: python -m src.code.hpo run --model {model}")
        overrides.update(read_json(bp)["params"])
        source = "hpo"
    if getattr(args, "params", None):
        p = read_json(args.params)
        overrides.update(p.get("params", p))
        source = "params" if source == "default" else source + "+params"
    sets = parse_set_args(getattr(args, "set", None))
    if sets:
        overrides.update(sets)
        source = "custom" if source == "default" else source + "+set"
    if getattr(args, "epochs", None):
        overrides["train.epochs"] = int(args.epochs)
    if getattr(args, "device", None):
        overrides["runtime.device"] = args.device
    return resolve_model_config(cfg, model, overrides), source


def _log_runtime(paths: Paths) -> dict:
    rep = runtime_report(paths)
    LOG.info("runtime: python %s | torch %s (CUDA build %s) | CUDA available %s | GPUs %s | CPUs %s | RAM %s GB | disk free %s GB | git %s",
             rep.get("python"), rep.get("torch"), rep.get("torch_cuda_build"), rep.get("cuda_available"),
             [f"{g['name']} {g['vram_total_gb']} GB" for g in rep.get("gpus", [])], rep.get("cpu_count"), rep.get("ram_total_gb"),
             rep.get("disk_free_gb"), rep.get("git_commit"))
    return rep


def train_run(paths: Paths, rcfg: dict, split: str, run_name: str, data: PixelData, fresh: bool, meta: dict,
              session_epochs: int | None = None) -> dict:
    run_dir = paths.run_dir(run_name)
    if fresh:
        backup_path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, _ = data.get(split, "tr")
    Xva, yva, _ = data.get(split, "va")
    meta = dict(meta, run=run_name, split=split)
    write_json(run_dir / "run_config.json", dict(run=run_name, split=split, resolved_config=rcfg, meta=meta, written=now_iso()))
    res = fit(rcfg, Xtr, ytr, Xva, yva, data.classes(split), run_dir, meta=meta, session_epochs=session_epochs)
    summary = {k: v for k, v in res.items() if k not in ("model", "mu", "sd", "history")}
    summary.update(run=run_name, split=split, finished=now_iso())
    write_json(run_dir / "train_summary.json", summary)
    if res["stop_reason"] == "session_limit":
        LOG.info("run %s paused after this session's epochs - run the same command again to continue", run_name)
    else:
        LOG.info("run %s: best val macro F1 %.4f at epoch %d -> next: python -m src.code.validate --run %s",
                 run_name, res["best_val_macro_f1"], res["best_epoch"], run_name)
    return res


def cmd_train(paths: Paths, args) -> int:
    rcfg, source = build_rcfg(paths, args.model, args)
    suffix = "hpo" if source.startswith("hpo") else ("default" if source == "default" else "custom")
    run_name = args.run_name or f"{args.model}_{args.split}_{suffix}"
    setup_logging(paths, "train", run_name)
    _log_runtime(paths)
    LOG.info("run %s | model %s | split %s | parameters from %s | config files %s", run_name, args.model, args.split, source,
             rcfg.get("_config_files"))
    data = PixelData(paths)
    train_run(paths, rcfg, args.split, run_name, data, args.fresh, dict(params_source=source, cli=sys.argv[1:]), args.session_epochs)
    return 0


def cmd_final(paths: Paths, args) -> int:
    """Production fit: the resolved settings of an existing Test A run, trained on split 'final'."""
    src_dir = paths.run_dir(args.from_run)
    latest = src_dir / "latest.pt"
    if not latest.exists():
        raise FileNotFoundError(f"{latest} missing - train the run first")
    rcfg = torch.load(latest, map_location="cpu", weights_only=True)["rcfg"]
    cur = load_train_config(paths, args.config)
    rcfg["runtime"], rcfg["checkpoint"] = cur["runtime"], cur["checkpoint"]        # this machine's runtime settings
    if args.device:
        rcfg["runtime"]["device"] = args.device
    if args.epochs:
        rcfg["train"]["epochs"] = int(args.epochs)
    run_name = args.run_name or f"final_{args.from_run}"
    setup_logging(paths, "train", run_name)
    _log_runtime(paths)
    LOG.info("production fit %s: settings of run %s, split 'final' (all train + test blocks, validation blocks for early stopping)",
             run_name, args.from_run)
    data = PixelData(paths)
    train_run(paths, rcfg, "final", run_name, data, args.fresh, dict(params_source=f"run:{args.from_run}", source_run=args.from_run,
                                                                     cli=sys.argv[1:]), args.session_epochs)
    return 0


def cmd_smoke(paths: Paths, args) -> int:
    """Real-data smoke path (SKILLS.md, Skill 5): loader -> preprocessing -> forward/backward -> checkpoint -> resume ->
    validation export (state dict + frozen) -> prediction on real Test A test pixels. Writes a JSON report."""
    from src.code.validate import validate_run

    name = f"smoke_{args.model}_{timestamp()}"
    setup_logging(paths, "train", f"smoke_{args.model}")
    rep_rt = _log_runtime(paths)
    rcfg, _ = build_rcfg(paths, args.model, args)
    seed = int(rcfg["seed"])
    data = PixelData(paths)
    meta = dict(split="A", smoke=True, per_class_train=args.per_class_train, per_class_val=args.per_class_val, subset_seed=seed)
    Xtr, ytr, _ = data.get("A", "tr", per_class=args.per_class_train, seed=seed)
    Xva, yva, _ = data.get("A", "va", per_class=args.per_class_val, seed=seed)
    run_dir = paths.model / "smoke" / name
    checks: list[dict] = []

    def check(what: str, ok: bool, detail=None):
        checks.append(dict(check=what, ok=bool(ok), detail=detail))
        (LOG.info if ok else LOG.error)("SMOKE %-55s %s %s", what, "OK" if ok else "FAILED", "" if detail is None else detail)

    check("input arrays finite, labels in range", np.isfinite(Xtr).all() and np.isfinite(Xva).all()
          and ytr.max() < len(data.classes("A")["index_to_name"]), dict(train=Xtr.shape, val=Xva.shape))
    r1 = fit(rcfg, Xtr, ytr, Xva, yva, data.classes("A"), run_dir, max_epochs=1, patience=99, meta=meta)
    check("epoch 1 trained, latest.pt + epoch_trained_001.pt written", (run_dir / "latest.pt").exists()
          and (run_dir / "checkpoints" / "epoch_trained_001.pt").exists() and r1["mode"] == "started", dict(val_f1=r1["best_val_macro_f1"]))
    r2 = fit(rcfg, Xtr, ytr, Xva, yva, data.classes("A"), run_dir, max_epochs=args.epochs, patience=99, meta=meta)
    check(f"resumed from latest.pt and trained to epoch {args.epochs}", r2["mode"] == "resumed" and r2["epochs_run"] == args.epochs,
          dict(mode=r2["mode"], epochs_run=r2["epochs_run"]))
    vinfo = validate_run(paths, run_dir, data=data)
    exp = run_dir / vinfo["export"]["export"]
    check("validation re-evaluated every epoch and exported the best", exp.exists(), dict(best_epoch=vinfo["best_epoch"]))
    check("frozen TorchScript export written and identical", vinfo["export"].get("frozen") is not None,
          vinfo["export"].get("frozen_error") or dict(max_abs_diff=vinfo["export"].get("parity_max_abs_diff")))
    Xte, yte, _ = data.get("A", "te", limit=2000, seed=seed)
    pr = Predictor(exp, batch=4096)
    P = pr.predict_proba(Xte)
    check("predictions on 2,000 real test pixels: finite, rows sum to 1", np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-4),
          dict(shape=P.shape, accuracy=round(float((P.argmax(1) == yte).mean()), 4)))
    out = pr.predict(Xte[:10])
    check("predict(): CDL codes and class names", (out["cdl_code"] > 0).all() and all(out["class_name"]), out["class_name"][:3].tolist())
    if vinfo["export"].get("frozen"):
        # both on CPU: on a GPU, TF32 / cuDNN numerics differ from CPU by more than the tolerance
        Pc = Predictor(exp, "cpu", 4096).predict_proba(Xte)
        Pf = Predictor(run_dir / vinfo["export"]["frozen"], "cpu", 4096).predict_proba(Xte)
        check("frozen model gives the same probabilities (CPU)", float(np.abs(Pc - Pf).max()) < 1e-4,
              dict(max_abs_diff=float(np.abs(Pc - Pf).max()), gpu_vs_cpu_same_class=float((P.argmax(1) == Pc.argmax(1)).mean())))
    ok = all(c["ok"] for c in checks)
    report = dict(model=args.model, time=now_iso(), passed=ok, run_dir=str(run_dir), checks=checks, runtime=rep_rt)
    write_json(paths.log_dir("train") / f"{name}_report.json", report)
    LOG.info("SMOKE %s: %s | report outputs/logs/train/%s_report.json", args.model, "PASSED" if ok else "FAILED", name)
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p):
        add_common_args(p)
        p.add_argument("--config", default=None, help="runtime config file (default: train_20gb / train_10gb / train_config by GPU memory)")
        p.add_argument("--device", default=None, help="auto | cpu | cuda | cuda:N")
        p.add_argument("--epochs", type=int, default=None, help="epoch budget (overrides train.epochs)")

    p = sub.add_parser("smoke", help="real-data smoke test of one model")
    common(p)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--per-class-train", type=int, default=100)
    p.add_argument("--per-class-val", type=int, default=30)
    p.set_defaults(epochs=2)
    p = sub.add_parser("train", help="train one model (resumes automatically)")
    common(p)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--split", default="A", help="A (default) | B1..B8 | final")
    p.add_argument("--from-hpo", action="store_true", help="use outputs/hpo/<model>/best_params.json")
    p.add_argument("--params", default=None, help="JSON file with {'params': {dotted key: value}}")
    p.add_argument("--set", action="append", default=[], help="override a config key, e.g. --set optim.lr=0.001")
    p.add_argument("--run-name", default=None)
    p.add_argument("--fresh", action="store_true", help="start over; the old run folder is kept as a backup")
    p.add_argument("--session-epochs", type=int, default=None, help="train at most N epochs now (run again to continue)")
    p = sub.add_parser("final", help="production fit with the settings of a Test A run")
    common(p)
    p.add_argument("--from-run", required=True, help="Test A run whose settings are used, e.g. tempcnn_A_hpo")
    p.add_argument("--run-name", default=None)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--session-epochs", type=int, default=None, help="train at most N epochs now (run again to continue)")
    a = ap.parse_args(argv)
    paths = Paths(a.repo_root)
    return {"smoke": cmd_smoke, "train": cmd_train, "final": cmd_final}[a.command](paths, a)


if __name__ == "__main__":
    sys.exit(main())
