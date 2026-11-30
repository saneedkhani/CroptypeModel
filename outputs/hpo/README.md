# outputs/hpo/ - hyperparameter optimisation

One folder per model, written by `python -m src.code.hpo run --model <model>` (settings: `configs/HPO_config.yaml`):

```
outputs/hpo/<model>/
    study.db                 Optuna SQLite study "<model>_testA_v1" (local only; resumes automatically)
    trial_0000/ ...          params.json (sampled values), history.csv (per-epoch validation metrics),
                             result.json (state complete / pruned, value, reason, best epoch, minutes)
    best_params.json         best trial as dotted config keys  ->  train.py train --model <model> --from-hpo
    trials.csv               every trial of the study (Optuna dataframe)
    smoke_study.db, smoke_trial_NNNN/, smoke_best_params.json, smoke_trials.csv     the --smoke study (tiny subset)
    _previous_<time>/        an older study moved aside by --fresh
outputs/hpo/.gpu_hpo.lock    present while an HPO process runs (one at a time)
outputs/hpo/reproduction/    tuning results of paper reproductions (if any)
```

Objective: best validation macro F1 (Test A validation split) within the epoch budget. Trials that produce NaN / Inf,
run out of GPU memory or have an invalid architecture are pruned with the reason in `result.json`. A killed trial is
detected by its missing heartbeat, marked failed and retried once. `python -m src.code.hpo status` lists all studies.

Committed: `best_params.json`, `trials.csv`, `trial_*/*.json|csv`. Not committed: `*.db`.
