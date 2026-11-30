"""Hyperparameter optimisation CLI (Optuna TPE, persistent SQLite study per model).

    python -m src.code.hpo run --model tempcnn --smoke        # 3 tiny trials in a separate smoke study (check first)
    python -m src.code.hpo run --model tempcnn                # until the study has n_trials finished trials
    python -m src.code.hpo run --model tempcnn --n-trials 60  # raise the target of an existing study
    python -m src.code.hpo run --model tempcnn --fresh        # new study; the old database is kept as .bak-<time>
    python -m src.code.hpo best --model tempcnn               # (re)write best_params.json + trials.csv
    python -m src.code.hpo status                             # all studies: finished / pruned / failed trials, best value

Objective: best validation macro F1 on the Test A VALIDATION split (Test A test pixels are never used here).
Outputs (outputs/hpo/<model>/):
    study.db                Optuna SQLite storage (local only; resumes automatically, survives crashes)
    trial_NNNN/             params.json, history.csv (per-epoch metrics), result.json (state, value, reason)
    best_params.json        best parameters as dotted config keys -> `train.py train --model <m> --from-hpo`
    trials.csv              every trial of the study
Guards: non-finite loss / logits / metric, CUDA out-of-memory and invalid architectures end a trial as PRUNED with the
reason in result.json - a NaN is never reported to Optuna. A crashed / killed trial (no heartbeat) is marked failed and
retried once. Only one HPO process runs at a time (lock file outputs/hpo/.gpu_hpo.lock; --force to override).
"""
from __future__ import annotations

import argparse
import atexit
import math
import os
import shutil
import socket
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd  # noqa: E402

from src.code.common import (LOG, Paths, add_common_args, load_train_config, load_yaml, now_iso, read_json,  # noqa: E402
                             resolve_model_config, runtime_report, setup_logging, timestamp, write_json)
from src.code.dataset import PixelData  # noqa: E402
from src.code.models import MODELS  # noqa: E402


def search_space(hcfg: dict, model: str, max_batch: int | None) -> dict:
    space = dict(hcfg["search_space"].get("common", {}))
    space.update(hcfg["search_space"].get(model, {}))
    if max_batch and "train.batch_size" in space:
        spec = dict(space["train.batch_size"])
        spec["choices"] = [c for c in spec["choices"] if int(c) <= int(max_batch)]
        space["train.batch_size"] = spec
    return space


def sample(trial, space: dict) -> dict:
    out = {}
    for key, spec in space.items():
        t = spec["type"]
        if t == "float":
            out[key] = trial.suggest_float(key, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False)))
        elif t == "int":
            out[key] = trial.suggest_int(key, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log", False)))
        elif t == "categorical":
            out[key] = trial.suggest_categorical(key, list(spec["choices"]))
        else:
            raise ValueError(f"search space {key}: unknown type {t!r}")
    return out


def study_paths(paths: Paths, model: str, smoke: bool) -> tuple[Path, Path, str]:
    d = paths.hpo / model
    d.mkdir(parents=True, exist_ok=True)
    hcfg = load_yaml(paths.configs / "HPO_config.yaml")
    db = d / ("smoke_study.db" if smoke else "study.db")
    name = f"{model}_smoke" if smoke else f"{model}_testA_{hcfg['study']['version']}"
    return d, db, name


def open_study(db: Path, name: str, hcfg: dict, create: bool = True):
    import optuna
    from optuna.storages import RDBStorage

    import inspect
    import warnings

    sc = hcfg["study"]
    kw = dict(heartbeat_interval=int(sc.get("heartbeat_seconds", 60)), grace_period=int(sc.get("grace_seconds", 180)))
    with warnings.catch_warnings():
        # A trial whose process died (no heartbeat) is marked FAIL and re-queued once. RetryFailedTrialCallback is
        # deprecated since Optuna 4.9 but works up to 5.x (requirements: optuna < 6); without it stale trials are only
        # marked FAIL - they are not counted as finished, so the study still reaches its target.
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        try:
            from optuna.storages import RetryFailedTrialCallback

            retry = RetryFailedTrialCallback(max_retry=1)
        except ImportError:
            retry = None
        if retry is not None:
            if "heartbeat_stale_trial_callback" in inspect.signature(RDBStorage.__init__).parameters:
                kw["heartbeat_stale_trial_callback"] = retry
            else:
                kw["failed_trial_callback"] = retry
        storage = RDBStorage(url=f"sqlite:///{db.resolve().as_posix()}", **kw)

    def sampler(offset: int):
        # the seed is offset by the number of trials already in the study: a resumed session must not replay the
        # random start-up parameters of the first session (deterministic, but a new stream per session)
        return optuna.samplers.TPESampler(seed=int(sc.get("seed", 42)) + offset, n_startup_trials=int(sc.get("n_startup_trials", 10)),
                                          multivariate=bool(sc.get("multivariate", True)))

    pc = hcfg.get("pruner", {})
    pruner = (optuna.pruners.NopPruner() if pc.get("name") == "none" else
              optuna.pruners.MedianPruner(n_startup_trials=int(pc.get("n_startup_trials", 5)), n_warmup_steps=int(pc.get("n_warmup_steps", 5))))
    if not create:
        study = optuna.load_study(study_name=name, storage=storage, sampler=sampler(0), pruner=pruner)
    else:
        study = optuna.create_study(study_name=name, storage=storage, sampler=sampler(0), pruner=pruner,
                                    direction=sc.get("direction", "maximize"), load_if_exists=True)
    if study.trials:
        study.sampler = sampler(len(study.trials))
    return study


class GpuLock:
    """One HPO workload at a time (AGENTS.md). Stale locks (process gone) are taken over."""

    def __init__(self, path: Path, model: str, force: bool):
        import psutil

        self.path = path
        if path.exists() and not force:
            info = read_json(path)
            if psutil.pid_exists(int(info.get("pid", -1))) and info.get("host") == socket.gethostname():
                raise RuntimeError(f"another HPO run is active ({info}); wait for it, or use --force if that is wrong")
            LOG.warning("stale HPO lock taken over: %s", info)
        write_json(path, dict(pid=os.getpid(), host=socket.gethostname(), model=model, started=now_iso()))
        atexit.register(self.release)

    def release(self):
        try:
            if self.path.exists() and read_json(self.path).get("pid") == os.getpid():
                self.path.unlink()
        except Exception:
            pass


def finished(study) -> int:
    from optuna.trial import TrialState

    return sum(t.state in (TrialState.COMPLETE, TrialState.PRUNED) for t in study.trials)


def write_best(paths: Paths, model: str, study, out_dir: Path, smoke: bool) -> dict | None:
    from optuna.trial import TrialState

    df = study.trials_dataframe()
    df.to_csv(out_dir / ("smoke_trials.csv" if smoke else "trials.csv"), index=False)
    done = [t for t in study.trials if t.state == TrialState.COMPLETE and t.value is not None and math.isfinite(t.value)]
    if not done:
        LOG.warning("%s: no completed trial yet", study.study_name)
        return None
    bt = max(done, key=lambda t: t.value)
    best = dict(model=model, study=study.study_name, best_trial=bt.number, best_value=float(bt.value), metric="val_macro_F1 (Test A validation)",
                params=dict(bt.params), best_epoch=bt.user_attrs.get("best_epoch"), n_params=bt.user_attrs.get("n_params"),
                finished_trials=finished(study), complete_trials=len(done), created=now_iso())
    write_json(out_dir / ("smoke_best_params.json" if smoke else "best_params.json"), best)
    LOG.info("%s best: trial %d val macro F1 %.4f | %s", study.study_name, bt.number, bt.value, bt.params)
    return best


def cmd_run(paths: Paths, a) -> int:
    import optuna
    import torch

    from src.code.engine import NonFiniteError, fit

    hcfg = load_yaml(paths.configs / "HPO_config.yaml")
    out_dir, db, name = study_paths(paths, a.model, a.smoke)
    setup_logging(paths, "train", f"hpo_{name}")
    rep = runtime_report(paths)
    LOG.info("HPO %s | storage %s | device: %s", name, db, [g["name"] for g in rep.get("gpus", [])] or "CPU")
    lock = GpuLock(paths.hpo / ".gpu_hpo.lock", a.model, a.force)
    if a.fresh:                                     # keep the old study and its trial folders (trial numbers restart at 0)
        pre = "smoke_" if a.smoke else ""
        old = [db] + sorted(out_dir.glob(f"{pre}trial_*")) + [out_dir / f"{pre}best_params.json", out_dir / f"{pre}trials.csv"]
        old = [p for p in old if p.exists()]
        if old:
            bdir = out_dir / f"_previous_{pre}{timestamp()}"
            bdir.mkdir()
            for p in old:
                shutil.move(str(p), str(bdir / p.name))
            LOG.warning("--fresh: the old study and %d files/folders were moved to %s", len(old), bdir)
    cfg = load_train_config(paths, a.config)
    budget = dict(hcfg["budget"])
    budget.update(hcfg.get("budget_overrides", {}).get(a.model, {}))
    if a.smoke:
        budget.update(n_trials=hcfg["smoke"]["n_trials"], epochs=hcfg["smoke"]["epochs"], patience=99)
    if a.n_trials:
        budget["n_trials"] = int(a.n_trials)
    if a.timeout_hours:
        budget["timeout_hours"] = float(a.timeout_hours)
    space = search_space(hcfg, a.model, cfg.get("hpo_limits", {}).get("max_batch_size"))
    data = PixelData(paths)
    seed = int(cfg["seed"])
    pct = hcfg["smoke"]["per_class_train"] if a.smoke else None
    pcv = hcfg["smoke"]["per_class_val"] if a.smoke else None
    Xtr, ytr, _ = data.get("A", "tr", per_class=pct, seed=seed)
    Xva, yva, _ = data.get("A", "va", per_class=pcv, seed=seed)
    classes = data.classes("A")
    study = open_study(db, name, hcfg)
    have = finished(study)
    todo = int(budget["n_trials"]) - have
    LOG.info("study %s: %d finished trials, target %d -> %d to run | %d epochs / trial, patience %d | timeout %.1f h | space %s",
             name, have, budget["n_trials"], max(todo, 0), budget["epochs"], budget["patience"], budget["timeout_hours"], list(space))
    if todo <= 0:
        LOG.info("target reached - nothing to run (raise it with --n-trials N)")
        write_best(paths, a.model, study, out_dir, a.smoke)
        lock.release()
        return 0

    def objective(trial):
        params = sample(trial, space)
        tdir = out_dir / (("smoke_" if a.smoke else "") + f"trial_{trial.number:04d}")
        tdir.mkdir(parents=True, exist_ok=True)
        write_json(tdir / "params.json", dict(trial=trial.number, params=params, started=now_iso()))
        t0 = time.time()

        def done(state, value=None, reason=None, res=None):
            if res is not None:
                pd.DataFrame(res["history"]).to_csv(tdir / "history.csv", index=False)
            write_json(tdir / "result.json", dict(trial=trial.number, state=state, value=value, reason=reason, params=params,
                                                  best_epoch=None if res is None else res["best_epoch"],
                                                  epochs_run=None if res is None else res["epochs_run"],
                                                  n_params=None if res is None else res["n_params"],
                                                  minutes=round((time.time() - t0) / 60, 2), finished=now_iso()))

        try:
            rcfg = resolve_model_config(cfg, a.model, params)
            res = fit(rcfg, Xtr, ytr, Xva, yva, classes, None, trial=trial, max_epochs=int(budget["epochs"]),
                      patience=int(budget["patience"]), meta=dict(hpo_trial=trial.number, study=name))
        except optuna.TrialPruned as e:
            done("pruned", reason=str(e))
            raise
        except NonFiniteError as e:
            trial.set_user_attr("failure", f"non-finite: {e}")
            done("pruned", reason=f"non-finite: {e}")
            raise optuna.TrialPruned(f"non-finite: {e}")
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            trial.set_user_attr("failure", "CUDA out of memory")
            done("pruned", reason=f"CUDA out of memory: {str(e)[:200]}")
            raise optuna.TrialPruned("CUDA out of memory")
        except ValueError as e:                                     # invalid architecture combination
            trial.set_user_attr("failure", f"invalid: {e}")
            done("pruned", reason=f"invalid configuration: {e}")
            raise optuna.TrialPruned(f"invalid configuration: {e}")
        v = float(res["best_val_macro_f1"])
        if not math.isfinite(v):
            done("pruned", reason="non-finite objective", res=res)
            raise optuna.TrialPruned("non-finite objective")
        trial.set_user_attr("best_epoch", res["best_epoch"])
        trial.set_user_attr("n_params", res["n_params"])
        trial.set_user_attr("epochs_run", res["epochs_run"])
        done("complete", value=v, res=res)
        return v

    from optuna.study import MaxTrialsCallback
    from optuna.trial import TrialState

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cb = MaxTrialsCallback(int(budget["n_trials"]), states=(TrialState.COMPLETE, TrialState.PRUNED))
    study.optimize(objective, n_trials=todo, timeout=float(budget["timeout_hours"]) * 3600, callbacks=[cb, _log_trial],
                   gc_after_trial=True)
    best = write_best(paths, a.model, study, out_dir, a.smoke)
    LOG.info("study %s: %d finished trials | best %s", name, finished(study), None if best is None else round(best["best_value"], 4))
    lock.release()
    return 0


def _log_trial(study, trial):
    LOG.info("trial %d %s value %s | params %s", trial.number, trial.state.name,
             None if trial.value is None else round(trial.value, 4), trial.params)


def cmd_best(paths: Paths, a) -> int:
    hcfg = load_yaml(paths.configs / "HPO_config.yaml")
    out_dir, db, name = study_paths(paths, a.model, a.smoke)
    setup_logging(paths, "train", f"hpo_best_{name}")
    if not db.exists():
        LOG.error("no study database %s", db)
        return 1
    return 0 if write_best(paths, a.model, open_study(db, name, hcfg, create=False), out_dir, a.smoke) else 1


def cmd_status(paths: Paths, a) -> int:
    from optuna.trial import TrialState

    hcfg = load_yaml(paths.configs / "HPO_config.yaml")
    setup_logging(paths, "train", "hpo_status")
    rows = []
    for model in sorted(MODELS) if not a.model else [a.model]:
        for smoke in (False, True):
            _, db, name = study_paths(paths, model, smoke)
            if not db.exists():
                continue
            st = open_study(db, name, hcfg, create=False)
            c = {s: sum(t.state == s for t in st.trials) for s in TrialState}
            vals = [t.value for t in st.trials if t.state == TrialState.COMPLETE and t.value is not None]
            rows.append(dict(study=name, complete=c[TrialState.COMPLETE], pruned=c[TrialState.PRUNED], failed=c[TrialState.FAIL],
                             running=c[TrialState.RUNNING], best_val_macro_F1=round(max(vals), 4) if vals else None))
    LOG.info("\n%s", pd.DataFrame(rows).to_string(index=False) if rows else "no studies yet")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    add_common_args(p)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--smoke", action="store_true", help="tiny real subset, separate smoke study")
    p.add_argument("--fresh", action="store_true", help="new study; old database kept as .bak-<time>")
    p.add_argument("--n-trials", type=int, default=None, help="target number of finished trials of the study")
    p.add_argument("--timeout-hours", type=float, default=None)
    p.add_argument("--config", default=None, help="runtime config file (default by GPU memory)")
    p.add_argument("--force", action="store_true", help="ignore the HPO lock file")
    p = sub.add_parser("best")
    add_common_args(p)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--smoke", action="store_true")
    p = sub.add_parser("status")
    add_common_args(p)
    p.add_argument("--model", default=None, choices=sorted(MODELS))
    a = ap.parse_args(argv)
    paths = Paths(a.repo_root)
    return {"run": cmd_run, "best": cmd_best, "status": cmd_status}[a.command](paths, a)


if __name__ == "__main__":
    sys.exit(main())
