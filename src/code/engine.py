"""Training / evaluation engine shared by train.py, hpo.py, validate.py, test.py, inference.py and app.py.

Artifact types (SKILLS.md, Skill 9 - never confuse them):
    outputs/model/<run>/latest.pt                         TRAINING CHECKPOINT  (model + optimizer + scheduler + scaler +
                                                          RNG + early-stopping state + resolved config); overwritten
                                                          atomically after every epoch; used only to resume training
    outputs/model/<run>/checkpoints/epoch_trained_XXX.pt  EPOCH WEIGHTS  (model weights + normaliser + classes + val
                                                          metrics of epoch XXX); input of validate.py
    outputs/model/<run>/best.pt                           copy of the epoch weights with the best validation macro F1
    outputs/model/<run>/epoch_validated_XXX.pt            INFERENCE EXPORT (unfrozen: state_dict + architecture + classes)
    outputs/model/<run>/epoch_validated_XXX_frozen.pt     FROZEN MODEL (TorchScript, raw 77 features -> probabilities)
All .pt files except the TorchScript one are plain dictionaries of tensors / lists / numbers and are loaded with
torch.load(weights_only=True).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.code.common import (FEATURES, LOG, NB, T, atomic_torch_save, configure_torch, get_device, now_iso, set_seed,
                             sha256_array, sha256_file, training_hash, write_json)
from src.code.models import PAPERS, InferenceWrapper, build_model, count_parameters

CKPT_FORMAT = "croptype-train-checkpoint-v1"
EPOCH_FORMAT = "croptype-epoch-weights-v1"
EXPORT_FORMAT = "croptype-export-v1"
FROZEN_META = "croptype_meta.json"
DEFAULT_CROPLAND_THRESHOLD = 0.35


class NonFiniteError(RuntimeError):
    """NaN / Inf in inputs, loss, logits, probabilities or a metric."""


# ---------------------------------------------------------------------------------------------------- normalisation
def fit_normaliser(X: np.ndarray, enabled: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per-band mean / std over all pixels and months of the TRAINING split (shape (11,))."""
    if not enabled:
        return np.zeros(NB, np.float32), np.ones(NB, np.float32)
    a = np.asarray(X, np.float64).reshape(-1, T, NB)
    return a.mean((0, 1)).astype(np.float32), (a.std((0, 1)) + 1e-6).astype(np.float32)


def normalise(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((np.asarray(X, np.float32).reshape(-1, T, NB) - mu) / sd).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- metrics
def classification_metrics(y: np.ndarray, p: np.ndarray, num_classes: int) -> dict:
    """macro F1 over the classes present in y (as in all earlier tests), OA, kappa, weighted F1."""
    y, p = np.asarray(y), np.asarray(p)
    present = np.unique(y)
    labels = np.arange(num_classes)
    with np.errstate(all="ignore"):
        kappa = cohen_kappa_score(y, p, labels=labels)
    return dict(macro_F1=float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
                OA=float(accuracy_score(y, p)), kappa=float(kappa),
                weighted_F1=float(f1_score(y, p, labels=labels, average="weighted", zero_division=0)))


def per_class_table(y: np.ndarray, p: np.ndarray, names: list[str], codes: list[int]) -> pd.DataFrame:
    labels = np.arange(len(names))
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    return pd.DataFrame(dict(class_index=labels, cdl_code=codes, class_name=names, precision=pr.round(6), recall=rc.round(6),
                             f1=f1.round(6), support=sup, predicted=np.bincount(np.asarray(p), minlength=len(names))))


def confusion(y, p, num_classes: int) -> np.ndarray:
    return confusion_matrix(y, p, labels=np.arange(num_classes))


# ---------------------------------------------------------------------------------------------------- loss / optim
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 1.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("weight", weight)

    def forward(self, logits, y):
        logp = F.log_softmax(logits.float(), dim=-1).gather(1, y[:, None]).squeeze(1)
        loss = -((1.0 - logp.exp()).clamp(min=0.0) ** self.gamma) * logp
        if self.weight is not None:
            w = self.weight[y]
            return (loss * w).sum() / w.sum().clamp(min=1e-12)
        return loss.mean()


def class_weights(y: np.ndarray, num_classes: int, mode: str | None) -> torch.Tensor | None:
    if mode in (None, "none"):
        return None
    if mode != "balanced":
        raise ValueError(f"loss.class_weight must be none | balanced, got {mode!r}")
    cnt = np.bincount(np.asarray(y), minlength=num_classes).astype(np.float64)
    w = np.where(cnt > 0, cnt.sum() / (np.count_nonzero(cnt) * np.maximum(cnt, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


def make_loss(lcfg: dict, weight: torch.Tensor | None) -> nn.Module:
    name = (lcfg or {}).get("name", "ce")
    if name == "ce":
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=float(lcfg.get("label_smoothing", 0.0) or 0.0))
    if name == "focal":
        return FocalLoss(float(lcfg.get("focal_gamma", 1.0)), weight)
    raise ValueError(f"loss.name must be ce | focal, got {name!r}")


def make_optimizer(model: nn.Module, ocfg: dict) -> torch.optim.Optimizer:
    name = (ocfg.get("name") or "adamw").lower()
    lr, wd = float(ocfg["lr"]), float(ocfg.get("weight_decay", 0.0) or 0.0)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"optim.name must be adamw | adam, got {name!r}")


def make_scheduler(opt, scfg: dict | None, schedule_epochs: int):
    scfg = scfg or {}
    name = scfg.get("name") or "none"
    if name == "none":
        return None
    if name == "cosine":
        warm, minr, total = int(scfg.get("warmup_epochs", 0)), float(scfg.get("min_lr_ratio", 0.01)), max(1, int(schedule_epochs))

        def factor(step: int) -> float:                  # step = number of finished epochs
            if step < warm:
                return (step + 1) / (warm + 1)
            prog = min(1.0, (step - warm) / max(1, total - warm))
            return minr + (1.0 - minr) * 0.5 * (1.0 + math.cos(math.pi * prog))

        return torch.optim.lr_scheduler.LambdaLR(opt, factor)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=float(scfg.get("plateau_factor", 0.5)),
                                                          patience=int(scfg.get("plateau_patience", 4)))
    raise ValueError(f"scheduler.name must be none | cosine | plateau, got {name!r}")


def amp_settings(runtime: dict, device: torch.device):
    use = bool(runtime.get("amp")) and device.type == "cuda"
    if not use:
        return False, torch.float32
    if runtime.get("amp_dtype", "bf16") == "bf16" and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


# ---------------------------------------------------------------------------------------------------- prediction
@torch.no_grad()
def predict_logits(model: nn.Module, Z: torch.Tensor, device: torch.device, batch: int = 8192, use_amp: bool = False,
                   amp_dtype=torch.float32) -> torch.Tensor:
    model.eval()
    out = []
    for s in range(0, len(Z), batch):
        zb = Z[s:s + batch].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out.append(model(zb).float())
    return torch.cat(out) if out else torch.zeros(0, 1, device=device)


def predict_proba(model: nn.Module, X: np.ndarray, mu, sd, device: torch.device, batch: int = 8192) -> np.ndarray:
    Z = torch.from_numpy(normalise(X, mu, sd))
    return torch.softmax(predict_logits(model, Z, device, batch), dim=-1).cpu().numpy()


# ---------------------------------------------------------------------------------------------------- records
def _record(fmt: str, model: nn.Module, rcfg: dict, classes: dict, mu, sd, epoch: int, metrics: dict, meta: dict, thash: str) -> dict:
    return dict(format=fmt, epoch=int(epoch), model_name=rcfg["model_name"], model_params=dict(rcfg.get("model") or {}),
                num_classes=len(classes["index_to_name"]), class_codes=[int(c) for c in classes["index_to_cdl_code"]],
                class_names=list(classes["index_to_name"]), normaliser=dict(mu=[float(v) for v in mu], sd=[float(v) for v in sd]),
                features=list(FEATURES), model_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                val_metrics=dict(metrics), training_hash=thash, meta=dict(meta or {}), n_params=count_parameters(model),
                created=now_iso(), torch=str(torch.__version__))


def load_record(path: str | Path) -> dict:
    rec = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(rec, dict) or rec.get("format") not in (CKPT_FORMAT, EPOCH_FORMAT, EXPORT_FORMAT):
        raise RuntimeError(f"{path}: not a crop-type checkpoint / export of this repository")
    return rec


def model_from_record(rec: dict, device: torch.device | str = "cpu") -> tuple[nn.Module, np.ndarray, np.ndarray]:
    model = build_model(rec["model_name"], int(rec["num_classes"]), rec["model_params"])
    model.load_state_dict(rec["model_state"])
    model.to(device).eval()
    return model, np.asarray(rec["normaliser"]["mu"], np.float32), np.asarray(rec["normaliser"]["sd"], np.float32)


def write_status(run_dir: Path, **info) -> None:
    p = run_dir / "status.json"
    old = {}
    if p.exists():
        try:
            old = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            old = {}
    old.update(info)
    old["updated"] = now_iso()
    write_json(p, old)


def _prune_epoch_files(ckdir: Path, keep, best_epoch: int) -> None:
    if keep in (None, "all"):
        return
    files = sorted(ckdir.glob("epoch_trained_*.pt"))
    for f in files[:-int(keep)]:
        if f.name != f"epoch_trained_{best_epoch:03d}.pt":
            f.unlink()


# ---------------------------------------------------------------------------------------------------- fit
def fit(rcfg: dict, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, classes: dict,
        run_dir: Path | None = None, *, resume: bool = True, trial=None, max_epochs: int | None = None,
        patience: int | None = None, meta: dict | None = None, session_epochs: int | None = None) -> dict:
    """Train one model with early stopping on the validation macro F1.

    run_dir given -> checkpoint after every epoch (latest.pt, epoch weights, best.pt, history.csv, status.json) and
    automatic RESUME from latest.pt when it exists (same training settings and data required, else an error).
    run_dir None  -> in-memory only (HPO trials). trial = Optuna trial -> per-epoch report and pruning.
    session_epochs -> train at most this many epochs in this call (the run stays resumable).
    The learning-rate schedule length is fixed by the epoch budget of the first session; extending the budget later
    continues the schedule (cosine stays at its minimum).
    Returns the model loaded with its best-epoch weights plus a summary."""
    t_start = time.time()
    rt = rcfg["runtime"]
    device = get_device(rt.get("device", "auto"))
    configure_torch(rt)
    seed = int(rcfg["seed"])
    set_seed(seed)
    name = rcfg["model_name"]
    C = len(classes["index_to_name"])
    tc = rcfg["train"]
    epochs = int(max_epochs if max_epochs is not None else tc["epochs"])
    pat = int(patience if patience is not None else tc["patience"])
    min_delta = float(tc.get("min_delta", 0.0) or 0.0)
    bs = int(tc["batch_size"])
    jitter = float(tc.get("augment_jitter", 0.0) or 0.0)
    clip = float(tc.get("grad_clip", 0.0) or 0.0)
    ytr, yva = np.asarray(ytr, np.int64), np.asarray(yva, np.int64)
    if len(ytr) < 2 or len(yva) < 1:
        raise ValueError(f"empty split: {len(ytr)} training / {len(yva)} validation pixels")
    if ytr.min() < 0 or ytr.max() >= C or yva.min() < 0 or yva.max() >= C:
        raise ValueError("class index out of range")
    if not (np.isfinite(Xtr).all() and np.isfinite(Xva).all()):
        raise NonFiniteError("non-finite input features")
    mu, sd = fit_normaliser(Xtr, rcfg["data"].get("normalise", True))
    thash = training_hash(rcfg)
    data_key = dict(n_train=int(len(ytr)), n_val=int(len(yva)), y_train_sha256=sha256_array(ytr), y_val_sha256=sha256_array(yva),
                    class_codes=[int(c) for c in classes["index_to_cdl_code"]])
    model = build_model(name, C, rcfg.get("model")).to(device)
    n_params = count_parameters(model)
    opt = make_optimizer(model, rcfg["optim"])
    st = dict(epoch=0, best_metric=-1.0, best_epoch=0, bad_epochs=0, history=[], schedule_epochs=epochs, sessions=[])
    ck, latest, best_p, ckdir = None, None, None, None
    if run_dir is not None:
        run_dir = Path(run_dir)
        ckdir = run_dir / "checkpoints"
        ckdir.mkdir(parents=True, exist_ok=True)
        latest, best_p = run_dir / "latest.pt", run_dir / "best.pt"
        if latest.exists():
            if not resume:
                raise RuntimeError(f"{latest} exists: resume it, or start over with --fresh (keeps a backup) or another --run-name")
            ck = torch.load(latest, map_location="cpu", weights_only=True)
            if ck.get("format") != CKPT_FORMAT:
                raise RuntimeError(f"{latest}: unknown checkpoint format {ck.get('format')}")
            if ck["training_hash"] != thash:
                raise RuntimeError(f"{latest} was trained with different settings (hash {ck['training_hash']} != {thash}). "
                                   "Use the same settings to resume, or --fresh / another --run-name to start a new run.")
            if ck["data_key"] != data_key:
                raise RuntimeError(f"{latest} was trained on different data or another split - not resumable")
            if not (np.allclose(ck["normaliser"]["mu"], mu) and np.allclose(ck["normaliser"]["sd"], sd)):
                raise RuntimeError(f"{latest}: normalisation statistics differ - processed data changed")
            model.load_state_dict(ck["model_state"])
            opt.load_state_dict(ck["optimizer_state"])
            st.update({k: ck["state"][k] for k in st if k in ck["state"]})
    sched = make_scheduler(opt, rcfg.get("scheduler"), st["schedule_epochs"])
    use_amp, amp_dtype = amp_settings(rt, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    if ck is not None:
        if sched is not None and ck.get("scheduler_state"):
            sched.load_state_dict(ck["scheduler_state"])
        for g, lr in zip(opt.param_groups, ck["lrs"]):                  # LambdaLR's constructor resets the lr
            g["lr"] = lr
        if scaler.is_enabled() and ck.get("scaler_state"):
            scaler.load_state_dict(ck["scaler_state"])
        torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck.get("rng_cuda") and len(ck["rng_cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        mode = "resumed"
        LOG.info("RESUMED %s from %s: %d epochs done, best val macro F1 %.4f (epoch %d), %d epochs without improvement",
                 name, latest, st["epoch"], st["best_metric"], st["best_epoch"], st["bad_epochs"])
    else:
        mode = "started"
        LOG.info("STARTED %s (no checkpoint%s)", name, "" if run_dir is None else f" in {run_dir}")
    st["sessions"].append(dict(time=now_iso(), mode=mode, from_epoch=st["epoch"] + 1, device=str(device)))
    LOG.info("%s | %s parameters | device %s%s | train %s px | val %s px | %d classes | batch %d | epochs <= %d | patience %d",
             name, f"{n_params:,}", device, f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "",
             f"{len(ytr):,}", f"{len(yva):,}", C, bs, epochs, pat)

    on_dev = device.type == "cuda" and bool(rt.get("data_on_gpu", True))
    Ztr, ytr_t = torch.from_numpy(normalise(Xtr, mu, sd)), torch.from_numpy(ytr)
    Zva = torch.from_numpy(normalise(Xva, mu, sd))
    if on_dev:
        Ztr, ytr_t, Zva = Ztr.to(device), ytr_t.to(device), Zva.to(device)
    elif device.type == "cuda":
        Ztr, ytr_t = Ztr.pin_memory(), ytr_t.pin_memory()
    loss_fn = make_loss(rcfg["loss"], class_weights(ytr, C, rcfg["loss"].get("class_weight"))).to(device)
    eval_bs = int(rt.get("eval_batch_size", 4096))
    yva_dev = torch.from_numpy(yva).to(device)
    n = len(ytr)
    best_state = None
    if st["epoch"] >= epochs or st["bad_epochs"] >= pat:
        LOG.info("%s: already finished (%d / %d epochs, %d without improvement, patience %d) - nothing to train",
                 name, st["epoch"], epochs, st["bad_epochs"], pat)
    session_done, session_limited = 0, False
    for epoch in range(st["epoch"] + 1, epochs + 1):
        if st["bad_epochs"] >= pat:
            break
        if session_epochs is not None and session_done >= int(session_epochs):
            session_limited = True
            break
        session_done += 1
        t0 = time.time()
        model.train()
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        if on_dev:
            perm = perm.to(device)
        tot = torch.zeros((), dtype=torch.float64, device=device)
        nb = 0
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            if len(b) < 2:                                              # BatchNorm needs >= 2 samples
                continue
            xb, yb = Ztr[b], ytr_t[b]
            if not on_dev:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            if jitter > 0:
                xb = xb + torch.clamp(torch.randn_like(xb) * jitter, -5 * jitter, 5 * jitter)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            if clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            tot += loss.detach().double()
            nb += 1
        train_loss = float(tot.item() / max(nb, 1))
        if nb == 0 or not math.isfinite(train_loss):
            raise NonFiniteError(f"{name} epoch {epoch}: training loss {train_loss} - last good checkpoint kept")
        logits = predict_logits(model, Zva, device, eval_bs, use_amp, amp_dtype)
        if not bool(torch.isfinite(logits).all()):
            raise NonFiniteError(f"{name} epoch {epoch}: non-finite validation logits - last good checkpoint kept")
        val_loss = float(F.cross_entropy(logits, yva_dev).item())
        vm = classification_metrics(yva, logits.argmax(1).cpu().numpy(), C)
        if not (math.isfinite(val_loss) and math.isfinite(vm["macro_F1"])):
            raise NonFiniteError(f"{name} epoch {epoch}: val loss {val_loss}, macro F1 {vm['macro_F1']}")
        lr_used = float(opt.param_groups[0]["lr"])
        if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
            sched.step(vm["macro_F1"])
        elif sched is not None:
            sched.step()
        improved = vm["macro_F1"] > st["best_metric"] + min_delta
        if improved:
            st.update(best_metric=vm["macro_F1"], best_epoch=epoch, bad_epochs=0)
        else:
            st["bad_epochs"] += 1
        st["epoch"] = epoch
        row = dict(epoch=epoch, train_loss=round(train_loss, 6), val_loss=round(val_loss, 6),
                   **{f"val_{k}": round(v, 6) for k, v in vm.items()}, lr=lr_used, seconds=round(time.time() - t0, 2), improved=improved)
        st["history"].append(row)
        if run_dir is not None:
            rec = _record(EPOCH_FORMAT, model, rcfg, classes, mu, sd, epoch, row, meta, thash)
            if rcfg.get("checkpoint", {}).get("save_epoch_weights", True):
                atomic_torch_save(rec, ckdir / f"epoch_trained_{epoch:03d}.pt")
                _prune_epoch_files(ckdir, rcfg.get("checkpoint", {}).get("keep_epoch_weights", "all"), st["best_epoch"])
            if improved:
                atomic_torch_save(rec, best_p)
            full = _record(CKPT_FORMAT, model, rcfg, classes, mu, sd, epoch, row, meta, thash)
            full.update(optimizer_state=opt.state_dict(), scheduler_state=sched.state_dict() if sched is not None else None,
                        scaler_state=scaler.state_dict() if scaler.is_enabled() else None,
                        lrs=[float(g["lr"]) for g in opt.param_groups], rng_cpu=torch.get_rng_state(),
                        rng_cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                        state=st, rcfg=rcfg, data_key=data_key)
            atomic_torch_save(full, latest)
            pd.DataFrame(st["history"]).to_csv(run_dir / "history.csv", index=False)
            write_status(run_dir, state="running", model=name, epoch=epoch, epochs_planned=epochs, patience=pat,
                         best_epoch=st["best_epoch"], best_val_macro_f1=round(st["best_metric"], 6), bad_epochs=st["bad_epochs"],
                         n_params=n_params, training_hash=thash, device=str(device), sessions=st["sessions"], meta=meta or {})
        elif improved:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        LOG.info("%s epoch %3d/%d | train loss %.4f | val loss %.4f | val macro F1 %.4f | OA %.4f | lr %.2e | %.1f s%s",
                 name, epoch, epochs, train_loss, val_loss, vm["macro_F1"], vm["OA"], lr_used, row["seconds"], " *" if improved else "")
        if trial is not None:
            trial.report(vm["macro_F1"], epoch)
            if trial.should_prune():
                import optuna

                raise optuna.TrialPruned(f"pruned at epoch {epoch} (val macro F1 {vm['macro_F1']:.4f})")
    reason = "early_stopping" if st["bad_epochs"] >= pat else ("session_limit" if session_limited else "max_epochs")
    if run_dir is not None and best_p.exists():
        model.load_state_dict(torch.load(best_p, map_location="cpu", weights_only=True)["model_state"])
    elif best_state is not None:
        model.load_state_dict(best_state)
    if st["best_epoch"] == 0:
        raise RuntimeError(f"{name}: no epoch finished")
    if run_dir is not None:
        write_status(run_dir, state="paused" if session_limited else "completed", stop_reason=reason, epoch=st["epoch"],
                     best_epoch=st["best_epoch"], best_val_macro_f1=round(st["best_metric"], 6))
    LOG.info("%s finished (%s): best val macro F1 %.4f at epoch %d of %d | %.1f min", name, reason, st["best_metric"],
             st["best_epoch"], st["epoch"], (time.time() - t_start) / 60)
    return dict(model=model.eval(), mu=mu, sd=sd, best_val_macro_f1=float(st["best_metric"]), best_epoch=int(st["best_epoch"]),
                epochs_run=int(st["epoch"]), history=st["history"], n_params=n_params, mode=mode, device=str(device),
                seconds=round(time.time() - t_start, 1), stop_reason=reason, training_hash=thash)


# ---------------------------------------------------------------------------------------------------- export / predictor
def export_inference(rec: dict, out_pt: Path, out_frozen: Path | None, parity_X: np.ndarray | None = None) -> dict:
    """Write the unfrozen inference export and (if possible) the frozen TorchScript model; check that both give the
    same probabilities on real pixels. Returns a JSON-ready description."""
    exp = {k: v for k, v in rec.items() if k not in ("optimizer_state", "scheduler_state", "scaler_state", "rng_cpu", "rng_cuda",
                                                      "state", "rcfg", "data_key", "lrs")}
    exp.update(format=EXPORT_FORMAT, source_format=rec["format"], exported=now_iso())
    atomic_torch_save(exp, out_pt)
    info = dict(export=str(out_pt.name), export_sha256=sha256_file(out_pt), export_mb=round(out_pt.stat().st_size / 1e6, 3),
                frozen=None, frozen_error=None)
    if out_frozen is None:
        return info
    model, mu, sd = model_from_record(exp, "cpu")
    wrapper = InferenceWrapper(model, mu, sd).eval()
    try:
        with torch.no_grad():
            ts = torch.jit.freeze(torch.jit.trace(wrapper, torch.zeros(4, len(FEATURES)), check_trace=False))
        meta = {k: exp[k] for k in ("model_name", "model_params", "num_classes", "class_codes", "class_names", "normaliser",
                                    "features", "epoch", "val_metrics", "n_params", "training_hash", "meta")}
        tmp = out_frozen.with_name(out_frozen.name + ".tmp")
        torch.jit.save(ts, str(tmp), _extra_files={FROZEN_META: json.dumps(meta)})
        tmp.replace(out_frozen)
        if parity_X is not None and len(parity_X):
            with torch.no_grad():
                a = wrapper(torch.from_numpy(np.asarray(parity_X, np.float32))).numpy()
                b = torch.jit.load(str(out_frozen), map_location="cpu")(torch.from_numpy(np.asarray(parity_X, np.float32))).numpy()
            diff = float(np.abs(a - b).max())
            info.update(parity_pixels=int(len(parity_X)), parity_max_abs_diff=diff,
                        parity_same_class=float((a.argmax(1) == b.argmax(1)).mean()))
            if diff > 1e-4:
                raise RuntimeError(f"frozen model differs from the eager model (max |diff| {diff:.2e})")
        info.update(frozen=str(out_frozen.name), frozen_sha256=sha256_file(out_frozen), frozen_mb=round(out_frozen.stat().st_size / 1e6, 3))
    except Exception as e:                                                 # recorded, never silent
        info["frozen_error"] = f"{type(e).__name__}: {e}"
        LOG.warning("frozen (TorchScript) export failed: %s", info["frozen_error"])
        if out_frozen.exists():
            out_frozen.unlink()
    return info


def apply_cropland_gate(cropland_prob, threshold: float = DEFAULT_CROPLAND_THRESHOLD, n: int | None = None) -> np.ndarray:
    """True = pixel gets a crop type. A pixel is used only if its cropland probability is >= threshold (default 0.35);
    missing (NaN / negative nodata) probabilities are not used. cropland_prob None -> every pixel is used."""
    if cropland_prob is None:
        return np.ones(int(n), bool)
    p = np.asarray(cropland_prob, np.float32)
    return np.isfinite(p) & (p >= 0) & (p >= float(threshold))


class Predictor:
    """Load an inference export (epoch_validated_XXX.pt) or a frozen TorchScript file and predict crop types.

        pr = Predictor("outputs/model/tempcnn_A_hpo/epoch_validated_042.pt")
        out = pr.predict(X, cropland_prob=p, threshold=0.35)   # X (N, 77) raw features (reflectance 0-1, NDVI)
        out["cdl_code"], out["class_name"], out["confidence"], out["used"]
    """

    def __init__(self, path: str | Path, device: str = "auto", batch: int = 8192):
        self.path = Path(path)
        self.device = get_device(device)
        self.batch = int(batch)
        self.frozen = self.path.name.endswith("_frozen.pt")
        if self.frozen and self.device.type != "cpu":
            # the frozen TorchScript file is traced on CPU and may contain CPU-only constants (e.g. RNN initial
            # states); it is the CPU deployment format - on a GPU use the unfrozen epoch_validated_XXX.pt export
            LOG.info("frozen TorchScript model %s runs on CPU (use the unfrozen export for GPU inference)", self.path.name)
            self.device = torch.device("cpu")
        if self.frozen:
            extra = {FROZEN_META: ""}
            self.ts = torch.jit.load(str(self.path), map_location=self.device, _extra_files=extra)
            self.meta = json.loads(extra[FROZEN_META])
            self.model = None
        else:
            rec = load_record(self.path)
            self.model, self.mu, self.sd = model_from_record(rec, self.device)
            self.meta = {k: rec[k] for k in ("model_name", "model_params", "num_classes", "class_codes", "class_names", "normaliser",
                                             "epoch", "val_metrics", "n_params", "training_hash", "meta") if k in rec}
        self.codes = np.asarray(self.meta["class_codes"], np.int64)
        self.names = list(self.meta["class_names"])

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, np.float32)
        if X.ndim != 2 or X.shape[1] != len(FEATURES):
            raise ValueError(f"expected (N, {len(FEATURES)}) features in the order of src/code/common.FEATURES, got {X.shape}")
        if not np.isfinite(X).all():
            raise NonFiniteError(f"{int((~np.isfinite(X)).any(1).sum())} pixels with non-finite features")
        if not self.frozen:
            P = predict_proba(self.model, X, self.mu, self.sd, self.device, self.batch)
        else:
            out = [self.ts(torch.from_numpy(X[s:s + self.batch]).to(self.device)).cpu() for s in range(0, len(X), self.batch)]
            P = (torch.cat(out) if out else torch.zeros(0, len(self.names))).numpy()
        if not np.isfinite(P).all():
            raise NonFiniteError("non-finite probabilities")
        return P

    def predict(self, X: np.ndarray, cropland_prob=None, threshold: float = DEFAULT_CROPLAND_THRESHOLD, top_k: int = 3) -> dict:
        X = np.asarray(X, np.float32)
        used = apply_cropland_gate(cropland_prob, threshold, len(X))
        code = np.zeros(len(X), np.int64)
        conf = np.full(len(X), np.nan, np.float32)
        idx = np.full(len(X), -1, np.int64)
        topk = np.full((len(X), top_k), -1, np.int64)
        topp = np.full((len(X), top_k), np.nan, np.float32)
        if used.any():
            P = self.predict_proba(X[used])
            i = P.argmax(1)
            idx[used], code[used], conf[used] = i, self.codes[i], P[np.arange(len(P)), i]
            o = np.argsort(-P, axis=1)[:, :top_k]
            topk[used], topp[used] = o, np.take_along_axis(P, o, 1)
        names = np.array([self.names[k] if k >= 0 else "" for k in idx], dtype=object)
        return dict(used=used, class_index=idx, cdl_code=code, class_name=names, confidence=conf, topk_index=topk, topk_prob=topp)


def model_card(rec_or_meta: dict) -> dict:
    return dict(model=rec_or_meta.get("model_name"), paper=PAPERS.get(rec_or_meta.get("model_name")),
                parameters=rec_or_meta.get("n_params"), epoch=rec_or_meta.get("epoch"), model_params=rec_or_meta.get("model_params"),
                classes=rec_or_meta.get("class_names"), val_metrics=rec_or_meta.get("val_metrics"))
