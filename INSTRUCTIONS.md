# INSTRUCTIONS - running the crop-type pipeline on the GPU PC

Commands are given for **Bash** (Linux / WSL / Git Bash, preferred) and for **Windows PowerShell** where they differ.
Run them from the repository root. Every step can be repeated: it resumes or skips finished work.

## 0. Push this repository to GitHub (once, on your laptop)

The zip contains a complete Git repository (`main` branch, `origin` = `https://github.com/saneedkhani/CroptypeModel.git`).
Unzip it, then inside the `CroptypeModel` folder:

```bash
git status
```

```bash
git push -u origin main
```

If GitHub already has commits (for example a README created on the website), push with `git push -u origin main --force`
only if that remote content can be discarded; otherwise `git pull --rebase origin main` first.

## 1. Get the repository on the GPU PC

```bash
git clone https://github.com/saneedkhani/CroptypeModel.git
```

```bash
cd CroptypeModel
```

## 2. Environment

Requirements: an NVIDIA GPU with a recent driver (`nvidia-smi` must work), Python 3.10-3.13 (3.12 tested), ~3 GB of
free disk for the environment and ~1 GB for data. The script picks the PyTorch CUDA build from the driver.

```bash
bash setup/setup_env.sh
```

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File setup\setup_env.ps1
```

```powershell
.\.venv\Scripts\Activate.ps1
```

Check: the last lines of the setup print `GPU: <name> (... GB) | CUDA usable: True`. If it says `False`, see section 9.
The full report is in `outputs/logs/setup/env_report.json`. Re-check any time with `python setup/check_env.py`.

## 3. Data

Kaggle credentials: save your Kaggle API token as the file `~/.kaggle/access_token` (Windows:
`C:\Users\<you>\.kaggle\access_token`), or copy `.env.example` to `.env` and fill `KAGGLE_API_TOKEN=`. Never put a token
into code, notebooks, commit messages or chats.

```bash
bash setup/download_data.sh
```

Without Kaggle access, copy the 8 `train_aoiN.parquet` files from a USB drive:

```bash
bash setup/download_data.sh --from-dir /path/to/geocrop-2022-dataset
```

Windows: `powershell -ExecutionPolicy Bypass -File setup\download_data.ps1` (or `-FromDir E:\geocrop-2022-dataset`).

The script ends with `processing1 inspect`: every file must show `nulls 0, dup 0, non-finite 0` and the total must be
`1,821,669 cropland pixels | reference dataset: True`.

## 4. Run everything (recommended)

Linux / WSL - inside tmux, so a disconnect does not stop the run:

```bash
tmux new -s geocrop
```

```bash
source .venv/bin/activate && bash setup/run_pipeline.sh
```

Detach with `Ctrl+b` then `d`; re-attach later with `tmux attach -t geocrop`. Windows (keep the PC from sleeping:
Settings -> System -> Power -> "When plugged in, put my device to sleep after: Never"):

```powershell
powershell -ExecutionPolicy Bypass -File setup\run_pipeline.ps1
```

What it does, in order (each line is one resumable step):

1. `check_env.py --require-cuda` - stops if the GPU is not usable (`ALLOW_CPU=1` / `-AllowCpu` to continue anyway)
2. `processing1 build`, `processing2 build` - processed arrays and splits; the reference check must print `PASSED`
3. `pytest` - 34 tests
4. `train smoke` for each model - real-data smoke test (train, checkpoint, resume, export, frozen parity, predict)
5. per model (lightest first: ltae, inceptiontime, transformer, msresnet, tempcnn, lstm):
   `hpo run --smoke`, `hpo run` (25-40 trials), `train train --from-hpo`, `validate`, `test testa`
6. `test compare` - ranking, bootstrap ties, production pick
7. `test loao` for the 3 best runs - Test B
8. `test compare` again (with Test B), then `train final --from-run <pick>`, `validate`, `inference package`

Options: `MODELS="ltae tempcnn"`, `SKIP_HPO=1`, `LOAO_TOP=2`, `RULE=best` (PowerShell: `-Models ltae,tempcnn -SkipHpo
-LoaoTop 2 -Rule best`). Log: `outputs/logs/pipeline_<time>.log`.

**Expected time (estimate, not yet measured on this GPU):** a training epoch over the 265,015 Test A pixels took
~105 s for TempCNN on a 4-core laptop CPU; on an RTX 4000 Ada class GPU expect a few seconds per epoch for every model.
HPO is the longest part: per model 25-40 trials x up to 30 epochs (pruning stops bad trials early), roughly 0.5-2 h per
model, so the whole pipeline is roughly 4-12 h. Check `outputs/logs/pipeline_<time>.log` for the real numbers.

## 5. Running the steps by hand

```bash
python -m src.data.processing1 build
```

```bash
python -m src.data.processing2 build
```

```bash
python -m src.code.train smoke --model tempcnn
```

```bash
python -m src.code.hpo run --model tempcnn --smoke
```

```bash
python -m src.code.hpo run --model tempcnn
```

```bash
python -m src.code.train train --model tempcnn --from-hpo
```

```bash
python -m src.code.validate --run tempcnn_A_hpo
```

```bash
python -m src.code.test testa --run tempcnn_A_hpo
```

```bash
python -m src.code.test compare
```

```bash
python -m src.code.test loao --run tempcnn_A_hpo
```

```bash
python -m src.code.train final --from-run tempcnn_A_hpo
```

```bash
python -m src.code.validate --run final_tempcnn_A_hpo
```

```bash
python -m src.code.inference package --run final_tempcnn_A_hpo --metrics-run tempcnn_A_hpo
```

Useful options: `train ... --set optim.lr=0.0005` (any dotted config key), `--epochs 150` (extend a run),
`--session-epochs 20` (train 20 epochs now, continue later), `--fresh` (start over; the old run is kept as
`<run>.bak-<time>`), `--device cpu`, `--config configs/train_10gb.yaml`. `python -m src.code.hpo status` lists all
studies; `python -m src.code.hpo run --model tempcnn --n-trials 60` raises the trial target of an existing study.

## 6. Monitoring, interruptions, resuming

* Progress of a run: `outputs/model/<run>/status.json` (state, epoch, best epoch, best validation macro F1, sessions)
  and `history.csv`; of an HPO study: `python -m src.code.hpo status` and `outputs/hpo/<model>/trial_*/result.json`.
* GPU: `nvidia-smi -l 5`.
* After a crash, power cut or Ctrl+C, run the same command (or `run_pipeline`) again. The log says
  `RESUMED ... from latest.pt` for a resumed run and `STARTED` for a new one. A resumed run continues exactly where it
  stopped (model, optimizer, scheduler, RNG and early-stopping state); on CPU it is bit-identical to an uninterrupted
  run, on a GPU cuDNN autotuning can change the last digits. A killed HPO trial is marked failed and retried.
* A run refuses to resume when its training settings changed (`trained with different settings`): use the old settings,
  or `--fresh`, or a new `--run-name`.

## 7. Results and what to commit

| Result | File |
|---|---|
| ranking (Test A macro F1, ties, Test B) | `outputs/logs/test/ranking.md`, `ranking.csv` |
| production pick and reason | `outputs/logs/test/production_pick.json` |
| per-run Test A / Test B | `outputs/logs/test/<run>/` |
| best HPO parameters | `outputs/hpo/<model>/best_params.json` |
| production package | `outputs/model/production/croptype_model.zip` (local only - copy it to the app / Drive) |

Commit the small result files (JSON / CSV) after each stage - never the `.pt`, `.zip`, `.db` or data files:

```bash
git status
```

```bash
git add outputs/logs outputs/hpo outputs/model
```

```bash
python setup/check_staged_sizes.py
```

```bash
git commit -m "GPU run: HPO, training and tests of the crop-type models"
```

```bash
git push
```

(`.gitignore` already excludes the large files from `git add`; the check blocks anything that slips through.)
Optional: `cp setup/pre-commit .git/hooks/pre-commit` runs the check before every commit.

## 8. Sending the results for analysis

Make one small zip of the result files (JSON / CSV only) and upload it:

```bash
python -m zipfile -c croptype_results.zip outputs/logs/test outputs/logs/validate outputs/logs/setup/env_report.json outputs/hpo/*/best_params.json outputs/hpo/*/trials.csv outputs/model/*/status.json outputs/model/*/history.csv outputs/model/*/export_manifest.json outputs/model/production/croptype_model_manifest.json
```

The production model itself is `outputs/model/production/croptype_model.zip` (it contains the model weights).

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA usable: False` | `nvidia-smi` must work (install / update the NVIDIA driver), then `FORCE_TORCH=1 bash setup/setup_env.sh` (PowerShell `-ForceTorch`); or force a wheel: `TORCH_CUDA=cu121 bash setup/setup_env.sh` |
| `ensurepip is not available` (Ubuntu / Debian) | install the venv module, e.g. `sudo apt install python3.12-venv`, then run `bash setup/setup_env.sh` again |
| `ExecutionPolicy` error in PowerShell | start scripts with `powershell -ExecutionPolicy Bypass -File ...` |
| frozen model on a GPU | `*_frozen.pt` (TorchScript) always runs on CPU; GPU inference uses the unfrozen `epoch_validated_XXX.pt` automatically |
| Kaggle `401` / `You must authenticate` | token file `~/.kaggle/access_token` (or `kaggle.json`) or `KAGGLE_API_TOKEN` in `.env`; generate a new token on kaggle.com -> Settings -> API |
| `reference check FAILED` | the data differs from the earlier runs (other files / settings); results are not comparable - re-download the dataset, keep `configs/train_config.yaml` `data:` unchanged |
| `trained with different settings` | resume with the same settings, or `--fresh` / another `--run-name` |
| `NonFiniteError` (NaN / Inf) | the last good checkpoint is kept; lower the learning rate (`--set optim.lr=...`) or keep `grad_clip: 1.0`; in HPO such trials are pruned automatically |
| CUDA out of memory | use `--config configs/train_10gb.yaml` or a smaller `--set runtime.eval_batch_size=4096`; HPO prunes OOM trials |
| `another HPO run is active` | wait, or remove a stale lock with `--force` (only one HPO process should use the GPU) |
| disk full | delete old smoke runs `outputs/model/smoke/` and `*.bak-*` backups you no longer need (never `latest.pt` / `study.db` of runs you keep) |

## 10. Temporary fixes

When a temporary fix is needed, it is delivered as a file with its code and the command to run it (AGENTS.md), e.g.:
save the code as `fix.sh` in the repository root, then run `bash fix.sh`. Commit only fixes that are understood.
