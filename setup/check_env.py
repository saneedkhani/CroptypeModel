"""Runtime report (SKILLS.md, Skill 2): Python, virtual environment, PyTorch, CUDA, GPU, VRAM, CPU, RAM, disk, working
directory, package versions, data presence - plus a real CUDA computation when a GPU is present.

    python setup/check_env.py                    print the report
    python setup/check_env.py --write            also write outputs/logs/setup/env_report.json (+ a timestamped copy)
    python setup/check_env.py --require-cuda     exit code 1 if CUDA is not usable (used by run_pipeline)
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PACKAGES = ["torch", "numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "optuna", "PyYAML", "psutil", "matplotlib",
            "rasterio", "streamlit", "kaggle", "pytest"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--require-cuda", action="store_true")
    a = ap.parse_args()
    problems = []
    versions = {}
    for p in PACKAGES:                                  # metadata only: importing kaggle would try to authenticate
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
            problems.append(f"package {p} not installed (pip install -r requirements.txt)")
    try:
        from src.code.common import Paths, runtime_report, timestamp, write_json
    except Exception as e:
        print(f"ERROR: cannot import the repository code: {e}")
        return 1
    paths = Paths(ROOT)
    rep = runtime_report(paths)
    rep["packages"] = versions
    cuda_ok = False
    if rep.get("cuda_available"):
        try:
            import torch

            x = torch.randn(2048, 2048, device="cuda")
            y = (x @ x).sum().item()
            torch.cuda.synchronize()
            cuda_ok = bool(torch.isfinite(torch.tensor(y)))
            rep["cuda_matmul_test"] = "ok" if cuda_ok else "non-finite"
        except Exception as e:
            rep["cuda_matmul_test"] = f"failed: {e}"
            problems.append(f"CUDA test failed: {e}")
    rep["cuda_usable"] = cuda_ok
    n_raw = len(list(paths.raw.rglob("train_aoi*.parquet")))
    rep["data"] = dict(raw_parquet_files=n_raw, processed=(paths.processed / "manifest.json").exists(),
                       splits=(paths.splits / "splits_manifest.json").exists())
    if not rep["virtual_env"]:
        problems.append("not running inside a virtual environment (activate .venv)")
    if rep.get("python", "").rsplit(".", 1)[0] != "3.12":
        rep["note_python"] = "Python 3.12 is the tested version (3.10-3.13 work)"
    if not cuda_ok:
        problems.append("CUDA not usable: torch %s, CUDA build %s - install the CUDA build of PyTorch "
                        "(bash setup/setup_env.sh, or setup\\setup_env.ps1 on Windows) and check the NVIDIA driver (nvidia-smi)"
                        % (rep.get("torch"), rep.get("torch_cuda_build")))
    rep["problems"] = problems
    print(json.dumps({k: v for k, v in rep.items() if k != "packages"}, indent=1))
    print("packages:", json.dumps(versions))
    gpu = ", ".join(f"{g['name']} ({g['vram_total_gb']} GB, {g['vram_free_gb']} GB free)" for g in rep.get("gpus", [])) or "none"
    print(f"\nGPU: {gpu} | CUDA usable: {cuda_ok} | raw files: {n_raw}/8 | processed: {rep['data']['processed']} | splits: {rep['data']['splits']}")
    for p in problems:
        print("WARNING:", p)
    if a.write:
        d = paths.log_dir("setup")
        write_json(d / "env_report.json", rep)
        write_json(d / f"env_report_{timestamp()}.json", rep)
        print(f"written: {d / 'env_report.json'}")
    return 1 if (a.require_cuda and not cuda_ok) else 0


if __name__ == "__main__":
    sys.exit(main())
