# CroptypeModel - GeoCrop crop-type classification

Training, hyperparameter optimisation, testing and packaging of the **crop-type model** of the GeoCrop project:
for every pixel that the cropland model marks as cropland (probability >= 0.35), predict one of 34 crop classes
(33 CDL crops + "Other crops") from 7 monthly Sentinel-2 composites (April-October 2022, 11 values per month).

```
raw Kaggle parquet (8 areas)  ->  processing1 (checks, cropland pixels)  ->  processing2 (classes, fixed splits)
  ->  smoke test  ->  HPO (Optuna TPE, SQLite)  ->  training (checkpoint every epoch, resumable)
  ->  validation (every epoch re-scored, best exported: state dict + frozen TorchScript)
  ->  Test A (400,000 held-out pixels)  ->  ranking + bootstrap ties  ->  Test B (leave one area out)
  ->  production fit  ->  self-tested package with the cropland gate  (outputs/model/production/croptype_model.zip)
```

**GPU machine: `bash GPU_COMMANDS.sh`** (all commands, setup -> HPO -> training -> package). **Start here:** [INSTRUCTIONS.md](INSTRUCTIONS.md) (step-by-step for the GPU PC) - [MEMORY.md](MEMORY.md) (project
facts, decisions, history) - [AGENTS.md](AGENTS.md) and [SKILLS.md](SKILLS.md) (rules and workflow for AI agents) -
[researchPapers/methodology.md](researchPapers/methodology.md) (how the model is selected).

## Quick start (GPU PC, Linux / WSL; Windows PowerShell commands are in INSTRUCTIONS.md)

```bash
git clone https://github.com/saneedkhani/CroptypeModel.git
```

```bash
cd CroptypeModel && bash setup/setup_env.sh
```

```bash
source .venv/bin/activate && bash setup/download_data.sh
```

```bash
tmux new -s geocrop
```

```bash
bash setup/run_pipeline.sh
```

`run_pipeline.sh` runs every step; each step resumes or skips finished work, so after any interruption the same
command continues where it stopped.

## Status (2026-11-30)

| Verified | How |
|---|---|
| data pipeline reproduces the earlier tests exactly | 1,821,669 cropland pixels, 34 classes, per-class train / test counts identical to `configs/reference_testA.json` |
| all six models train, export (unfrozen + frozen) and predict | `python -m src.code.train smoke --model <m>` on real data (CPU) |
| an interrupted and resumed run equals an uninterrupted one | bit-identical weights and history on CPU (`tests/test_engine.py`); on a GPU cuDNN autotuning can change the last digits |
| HPO resumes, extends, keeps old studies with `--fresh` | CPU smoke studies |
| `setup/run_pipeline.sh` end to end (data, tests, smoke, HPO, train, validate, Test A, Test B, compare, final, package) | fresh clone, CPU, 2 models with the budget cut to 1 epoch / 2 trials: exit 0, package self-test passed |
| package runs outside the repository, gate correct | raster and table predictions identical to the repository predictor |
| `pytest`: 34 tests pass | CPU |

## First GPU results (2026-11-30, NVIDIA RTX 4000 Ada, 19.55 GB; `outputs/logs/setup/env_report.json`)

HPO (Optuna TPE) followed by training with `--from-hpo`, validation and Test A on the 400,000 held-out pixels:

| Model | Parameters | HPO trials (complete) | Best epoch | Validation macro F1 | **Test A macro F1** | OA | kappa | Pixels/s |
|---|---|---|---|---|---|---|---|---|
| `tempcnn` | 649,762 | 40 (23) | 13 | 0.7099 | **0.6986** | 0.8561 | 0.8418 | 855 k |
| `inceptiontime` | 158,050 | 26 (11) | 12 | 0.6958 | 0.6912 | 0.8518 | 0.8372 | 337 k |
| `transformer` | 422,114 | 30 (10) | 21 | 0.7005 | 0.6877 | 0.8466 | 0.8316 | 295 k |
| `msresnet` | 2,127,842 | 30 (13) | 8 | 0.6921 | 0.6831 | 0.8457 | 0.8306 | 160 k |
| `ltae` | 40,066 | 40 (21) | 8 | 0.7033 | 0.6767 | 0.8401 | 0.8246 | 1,054 k |

Every run stopped by early stopping (patience 15) well before the 100 epoch budget. The reference scores of the
earlier Kaggle runs are in `baselineReproduction/README.md` (best: MS-ResNet 0.6865, TempCNN 0.6835, PSE + L-TAE 9k
0.6732 Test A macro F1). TempCNN (0.6986 vs 0.6835) and L-TAE (0.6767 vs 0.6732) are above their earlier scores and
MS-ResNet is below its own (0.6831 vs 0.6865); InceptionTime and the Transformer have no earlier counterpart, because
neither finished on Kaggle.

**Not done yet:** HPO and training of `lstm` (HPO running); Test B (leave one area out), the ranking with bootstrap
ties, the production fit and the package. The ranking decides nothing until all six models are in it.

## Repository layout

```
.
|-- app.py                      Streamlit demo (predictions, gate decision, probabilities, raw JSON, scores, ranking)
|-- AGENTS.md  SKILLS.md        rules / workflow for AI agents working in this repository
|-- MEMORY.md  INSTRUCTIONS.md  project memory; operating instructions for the GPU PC
|-- THIRD_PARTY_NOTICES.md      licences of third-party code inside baselineReproduction/
|-- requirements.txt  pytest.ini  .env.example  .gitignore  .gitattributes
|-- configs/                    train_config.yaml, train_10gb.yaml, train_20gb.yaml, HPO_config.yaml, reference_testA.json
|-- setup/                      setup_env, download_data, run_pipeline (.sh + .ps1), check_env.py, torch_index.py, check_staged_sizes.py
|-- src/
|   |-- code/                   common, dataset, models, engine, train, hpo, validate, test, inference
|   `-- data/                   processing1.py (inspect + build), processing2.py (classes + splits), raw/, processed/
|-- tests/                      pytest: models, engine (resume, guards, gate, exports), data/splits, HPO spaces
|-- baselineReproduction/       paper reproductions (Kaggle / Colab notebooks) and the earlier final tests
|-- researchPapers/             paper list with links, methodology.md (PDFs local only)
`-- outputs/
    |-- model/                  runs: latest.pt, checkpoints/epoch_trained_XXX.pt, best.pt, epoch_validated_XXX(.pt|_frozen.pt), production/
    |-- hpo/                    <model>/study.db, trial_NNNN/, best_params.json, trials.csv   (+ reproduction/)
    |-- logs/                   setup, data, train, validate, test (ranking), inference, reproduction (earlier results)
    |-- figs/                   figures (reproduction/: plots of the earlier final tests)
    `-- embeddings/             reserved (+ reproduction/)
```

## Models (`src/code/models.py`, same input (B, 7, 11) and output for all)

| Name | Paper | Default parameters |
|---|---|---|
| `ltae` | Garnot & Landrieu 2020, PSE + L-TAE | 31,746 |
| `inceptiontime` | Ismail Fawaz et al. 2020; BreizhCrops | 158,050 |
| `transformer` | BreizhCrops TransformerEncoder | 170,594 |
| `msresnet` | BreizhCrops MS-ResNet | 541,698 |
| `tempcnn` | Pelletier et al. 2019; BreizhCrops | 718,114 |
| `lstm` | BreizhCrops LSTM (GRU option) | 1,367,096 |

## What is committed and what stays local

| Committed | Local only (`.gitignore`) |
|---|---|
| code, configs, docs, notebooks, tests | `src/data/raw/*`, `src/data/processed/*` (data) |
| JSON / CSV results: `status.json`, `history.csv`, `export_manifest.json`, `best_params.json`, `trials.csv`, test metrics, ranking | `*.pt` checkpoints and exports, `*.zip` packages, `*.db` Optuna studies |
| small figures | `*.log`, smoke runs, embeddings arrays, research-paper PDFs, `.env`, Kaggle credentials |

Git LFS is not used. Run `python setup/check_staged_sizes.py` before committing (blocks files > 50 MB, local-only
types, secrets and LFS rules).
