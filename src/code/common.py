"""Shared helpers for every stage: repository paths, configuration, runtime/device detection,
logging, seeding, hashing and atomic file writes.

Every CLI in this repository resolves the repository root the same way:
    --repo-root argument  >  CROPTYPE_REPO_ROOT environment variable  >  location of this file.
No developer-specific absolute path is hard-coded anywhere.
"""
from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import logging
import os
import platform
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# ----------------------------------------------------------------------------------------------------------------------
# Data contract (identical to every earlier GeoCrop crop-type test: Kaggle, Colab and local final tests)
# ----------------------------------------------------------------------------------------------------------------------
MONTHS = [4, 5, 6, 7, 8, 9, 10]                                   # April .. October 2022, monthly composites
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12", "NDVI"]
FEATURES = [f"{b}_m{m:02d}" for m in MONTHS for b in BANDS]        # month-major -> X.reshape(N, 7, 11)
T, NB = len(MONTHS), len(BANDS)                                    # 7 time steps, 11 values per step
DOY = [105, 135, 166, 196, 227, 258, 288]                          # day of year of the middle of each month
META_COLUMNS = ["aoi", "row", "col", "lon", "lat", "block_id", "cdl_code", "label"]
OTHER_CROPS_CODE = 9999                                            # class code used for "Other crops"
LOG = logging.getLogger("croptype")


# ----------------------------------------------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------------------------------------------
def find_repo_root(repo_root: str | os.PathLike | None = None) -> Path:
    """Repository root: explicit argument > CROPTYPE_REPO_ROOT > the folder that contains AGENTS.md above this file."""
    if repo_root:
        p = Path(repo_root).expanduser().resolve()
        if not (p / "configs").is_dir():
            raise FileNotFoundError(f"--repo-root {p} has no configs/ folder")
        return p
    env = os.environ.get("CROPTYPE_REPO_ROOT")
    if env:
        return find_repo_root(env)
    here = Path(__file__).resolve()
    for q in here.parents:
        if (q / "AGENTS.md").exists() and (q / "configs").is_dir() and (q / "src").is_dir():
            return q
    raise FileNotFoundError(f"repository root not found above {here}; pass --repo-root")


class Paths:
    """All repository locations in one place (see README.md, section 'Repository layout')."""

    def __init__(self, repo_root: str | os.PathLike | None = None):
        self.root = find_repo_root(repo_root)
        self.configs = self.root / "configs"
        self.data = self.root / "src" / "data"
        self.raw = self.data / "raw"
        self.processed = self.data / "processed"
        self.splits = self.processed / "splits"
        self.outputs = self.root / "outputs"
        self.model = self.outputs / "model"
        self.hpo = self.outputs / "hpo"
        self.logs = self.outputs / "logs"
        self.figs = self.outputs / "figs"
        self.embeddings = self.outputs / "embeddings"

    def log_dir(self, stage: str) -> Path:
        d = self.logs / stage
        d.mkdir(parents=True, exist_ok=True)
        return d

    def run_dir(self, run_name: str) -> Path:
        return self.model / run_name


# ----------------------------------------------------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------------------------------------------------
def timestamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def now_iso() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def setup_logging(paths: Paths, stage: str, name: str, level: int = logging.INFO) -> Path:
    """Log to stdout and to outputs/logs/<stage>/<name>_<timestamp>.log. Returns the log file path."""
    log_file = paths.log_dir(stage) / f"{safe_name(name)}_{timestamp()}.log"
    LOG.handlers.clear()
    LOG.setLevel(level)
    LOG.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")):
        h.setFormatter(fmt)
        LOG.addHandler(h)
    LOG.info("log file: %s", log_file)
    return log_file


def safe_name(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(s))


# ----------------------------------------------------------------------------------------------------------------------
# JSON / hashing / atomic writes / backups (never delete expensive state)
# ----------------------------------------------------------------------------------------------------------------------
def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path,)):
        return str(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json(path: str | os.PathLike, obj: Any) -> Path:
    """Atomic JSON write (temporary file + rename), so an interrupted run never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)
        f.write("\n")
    os.replace(tmp, path)
    return path


def read_json(path: str | os.PathLike) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def atomic_torch_save(obj: Any, path: str | os.PathLike) -> Path:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    return path


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def config_hash(d: Any) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=_json_default).encode()).hexdigest()[:16]


def backup_path(path: str | os.PathLike) -> Path | None:
    """Move an existing file/folder aside to <name>.bak-<timestamp> (used by every --fresh option; nothing is deleted)."""
    path = Path(path)
    if not path.exists():
        return None
    dst = path.with_name(f"{path.name}.bak-{timestamp()}")
    shutil.move(str(path), str(dst))
    LOG.warning("kept the old version: %s -> %s", path, dst)
    return dst


# ----------------------------------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------------------------------
def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(d: dict, key: str, value: Any) -> None:
    """set_dotted(cfg, 'optim.lr', 1e-3) -> cfg['optim']['lr'] = 1e-3"""
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def get_dotted(d: dict, key: str, default: Any = None) -> Any:
    cur = d
    for p in key.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def parse_set_args(items: list[str] | None) -> dict:
    """--set train.epochs=50 --set optim.lr=0.001 -> {'train.epochs': 50, 'optim.lr': 0.001} (values parsed as YAML)."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--set expects key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def load_yaml(path: str | os.PathLike) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def auto_config_file(paths: Paths) -> Path:
    """Pick the runtime config from the GPU memory: >= 16 GB -> train_20gb.yaml, >= 6 GB -> train_10gb.yaml, else CPU defaults."""
    try:
        import torch

        if torch.cuda.is_available():
            gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if gb >= 16:
                return paths.configs / "train_20gb.yaml"
            if gb >= 6:
                return paths.configs / "train_10gb.yaml"
    except Exception:  # pragma: no cover - torch import problems are reported by check_env
        pass
    return paths.configs / "train_config.yaml"


def load_train_config(paths: Paths, config_file: str | os.PathLike | None = None) -> dict:
    """train_config.yaml (all defaults) + the chosen runtime file (train_10gb.yaml / train_20gb.yaml / any file with
    'inherits: train_config.yaml'). Runtime files only change memory/speed settings, never model hyperparameters."""
    base_file = paths.configs / "train_config.yaml"
    cfg = load_yaml(base_file)
    chosen = Path(config_file) if config_file else auto_config_file(paths)
    if not chosen.is_absolute() and not chosen.exists():
        chosen = paths.configs / chosen
    files = [str(base_file.relative_to(paths.root))]
    if chosen.resolve() != base_file.resolve():
        over = load_yaml(chosen)
        over.pop("inherits", None)
        cfg = deep_update(cfg, over)
        try:
            files.append(str(chosen.resolve().relative_to(paths.root)))
        except ValueError:
            files.append(str(chosen))
    cfg["_config_files"] = files
    return cfg


def resolve_model_config(cfg: dict, model_name: str, overrides: dict | None = None) -> dict:
    """Training config for one model: global defaults <- models.<name> section <- dotted overrides (HPO / --set)."""
    if model_name not in cfg.get("models", {}):
        raise KeyError(f"model {model_name!r} has no section in configs/train_config.yaml (models: {list(cfg.get('models', {}))})")
    out = {k: copy.deepcopy(v) for k, v in cfg.items() if k != "models"}
    out = deep_update(out, cfg["models"][model_name])
    out.setdefault("model", {})
    for k, v in (overrides or {}).items():
        set_dotted(out, k, v)
    out["model_name"] = model_name
    return out


def training_hash(rcfg: dict) -> str:
    """Hash of everything that changes the trained weights. Epoch budget / patience and runtime settings are excluded,
    so a run can be extended (more epochs) or moved to another machine and still resume."""
    keep = {k: v for k, v in rcfg.items() if k not in ("runtime", "checkpoint", "_config_files", "hpo_limits")}
    keep = copy.deepcopy(keep)
    for k in ("epochs", "patience", "min_delta"):
        keep.get("train", {}).pop(k, None)
    return config_hash(keep)


# ----------------------------------------------------------------------------------------------------------------------
# Runtime / device / seeds
# ----------------------------------------------------------------------------------------------------------------------
def git_commit(root: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


def runtime_report(paths: Paths | None = None) -> dict:
    """Python / venv / PyTorch / CUDA / GPU / VRAM / CPU / RAM / disk / working directory (SKILLS.md, Skill 2)."""
    info: dict[str, Any] = dict(
        time=now_iso(), python=platform.python_version(), executable=sys.executable,
        virtual_env=sys.prefix != getattr(sys, "base_prefix", sys.prefix), platform=platform.platform(),
        machine=platform.machine(), cpu=platform.processor() or None, cpu_count=os.cpu_count(), cwd=os.getcwd())
    try:
        import psutil

        vm = psutil.virtual_memory()
        info.update(ram_total_gb=round(vm.total / 1024**3, 1), ram_available_gb=round(vm.available / 1024**3, 1),
                    cpu_physical_cores=psutil.cpu_count(logical=False))
    except Exception as e:  # pragma: no cover
        info["psutil_error"] = str(e)
    try:
        import torch

        info.update(torch=torch.__version__, torch_cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                    cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None, gpus=[])
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                free, total = torch.cuda.mem_get_info(i)
                info["gpus"].append(dict(index=i, name=p.name, vram_total_gb=round(total / 1024**3, 2),
                                         vram_free_gb=round(free / 1024**3, 2), capability=f"{p.major}.{p.minor}"))
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    except Exception as e:
        info["torch_error"] = str(e)
    if paths is not None:
        info["repo_root"] = str(paths.root)
        info["git_commit"] = git_commit(paths.root)
        du = shutil.disk_usage(paths.root)
        info["disk_free_gb"] = round(du.free / 1024**3, 1)
    return info


def get_device(pref: str = "auto"):
    """CUDA whenever it is available (AGENTS.md: prefer CUDA, even for smoke tests); 'cpu' / 'cuda:N' to force."""
    import torch

    pref = (pref or "auto").lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but torch.cuda.is_available() is False "
                           "(CPU build of PyTorch or no NVIDIA driver) - run: python setup/check_env.py")
    return torch.device(pref)


def configure_torch(runtime: dict) -> None:
    import torch

    if runtime.get("num_threads"):
        torch.set_num_threads(int(runtime["num_threads"]))
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = bool(runtime.get("cudnn_benchmark", True))
        torch.backends.cuda.matmul.allow_tf32 = bool(runtime.get("allow_tf32", True))
        torch.backends.cudnn.allow_tf32 = bool(runtime.get("allow_tf32", True))


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_common_args(ap) -> None:
    ap.add_argument("--repo-root", default=None, help="repository root (default: found from this file)")
