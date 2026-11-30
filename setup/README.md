# setup/ - environment, data download, full pipeline

Bash scripts are the primary path (Linux / WSL / Git Bash); every script has a PowerShell twin for native Windows.
All scripts resolve the repository root from their own location, so they can be started from any folder.

| Script | What it does | Writes |
|---|---|---|
| `setup_env.sh` / `setup_env.ps1` | creates `.venv/` (Python 3.10-3.13, 3.12 recommended), installs the PyTorch build matching the NVIDIA driver (`torch_index.py`), then `requirements.txt`, then runs `check_env.py` | `outputs/logs/setup/setup_env_<time>.log`, `env_report.json` |
| `torch_index.py` | prints the PyTorch wheel tag (`cu128`, `cu126`, `cu124`, `cu121`, `cu118` or `cpu`) from `nvidia-smi` | - |
| `check_env.py` | runtime report: Python, venv, PyTorch, CUDA, GPU name, VRAM (total / free), CPU, RAM, disk, packages, data presence, plus a real CUDA matrix multiplication. `--require-cuda` exits 1 without a usable GPU | `outputs/logs/setup/env_report.json` (+ timestamped copy) |
| `download_data.sh` / `download_data.ps1` | downloads Kaggle dataset `saneedullah/geocrop-2022-dataset` (8 `train_aoiN.parquet`, ~450 MB) into `src/data/raw/`, or copies them with `--from-dir` / `-FromDir`; then `processing1 inspect` | `outputs/logs/data/download_<time>.log`, `inspect_report.json` |
| `run_pipeline.sh` / `run_pipeline.ps1` | the whole pipeline (INSTRUCTIONS.md section 4); every step resumes or skips finished work | `outputs/logs/pipeline_<time>.log` + everything in `outputs/` |
| `check_staged_sizes.py`, `pre-commit` | blocks commits with files > 50 MB, data / model files, secrets or Git LFS rules | - |

## Typical first run (GPU PC, Linux / WSL)

```bash
bash setup/setup_env.sh
```

```bash
source .venv/bin/activate
```

```bash
bash setup/download_data.sh
```

```bash
tmux new -s geocrop
```

```bash
bash setup/run_pipeline.sh
```

## Native Windows (PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File setup\setup_env.ps1
```

```powershell
powershell -ExecutionPolicy Bypass -File setup\download_data.ps1
```

```powershell
powershell -ExecutionPolicy Bypass -File setup\run_pipeline.ps1
```

## Kaggle credentials

The Kaggle client reads `~/.kaggle/access_token` (new API token; Windows `C:\Users\<you>\.kaggle\access_token`),
`~/.kaggle/kaggle.json` (old key) or `KAGGLE_API_TOKEN` in the git-ignored `.env` file (copy `.env.example`).
Never write a token into code, notebooks, commit messages or chats. Without Kaggle access, copy the 8 parquet files
from a USB drive with `bash setup/download_data.sh --from-dir /path/to/folder`.

## Choosing the PyTorch build

`setup_env` picks the newest CUDA wheel that the installed driver supports (`nvidia-smi` shows "CUDA Version").
Override it with `TORCH_CUDA=cu126 bash setup/setup_env.sh` (PowerShell: `-TorchCuda cu126`). If `check_env.py`
reports `CUDA usable: False` on a GPU machine, the CPU build of PyTorch is installed or the driver is missing:
run `FORCE_TORCH=1 bash setup/setup_env.sh` after fixing the driver.
