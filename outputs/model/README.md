# outputs/model/ - model files

One folder per run (`outputs/model/<run>/`), written by `src/code/train.py`, `validate.py`, `test.py loao`:

| File | Type (SKILLS.md, Skill 9) | Written | Used by |
|---|---|---|---|
| `latest.pt` | **training checkpoint**: model, optimizer, scheduler, scaler, RNG states, early-stopping state, history, resolved config | after every epoch (atomic) | resume only |
| `checkpoints/epoch_trained_XXX.pt` | **epoch weights**: model weights, normaliser, classes, validation metrics of epoch XXX | after every epoch | `validate.py` |
| `best.pt` | copy of the epoch weights with the best validation macro F1 | when the score improves | end of training, Test B |
| `epoch_validated_XXX.pt` | **inference export (unfrozen)**: state dict + architecture + classes + normaliser | `validate.py` | `test.py`, `inference.py`, app |
| `epoch_validated_XXX_frozen.pt` | **frozen model** (TorchScript): raw 77 features -> class probabilities, metadata inside | `validate.py` | `test.py --frozen`, `inference.py`, package |
| `export_manifest.json` | best epoch, validation metrics, sha256 / sizes, frozen-vs-unfrozen parity check | `validate.py` | everything after validation |
| `history.csv`, `status.json`, `run_config.json`, `train_summary.json` | per-epoch metrics, state (running / paused / completed), sessions (started / resumed), resolved config | training | humans, resume checks |

Run names: `<model>_A_<hpo|default|custom>` (Test A), `<run>__B<N>` (Test B fold N), `final_<run>` (production fit),
`smoke/smoke_<model>_<time>` (smoke tests, never committed).

`production/croptype_model/` + `production/croptype_model.zip`: the deployable package (frozen model, unfrozen
fallback with its architecture code, classes, model card, `croptype_model.py`, `predict_croptype.py` with the cropland
gate, self-test). `production/croptype_model_manifest.json` (committed) records which run it came from, its scores
and the sha256 of the zip.

`reproduction/`: model files of paper reproductions, if any are kept locally.

Only the JSON / CSV files are committed; `.pt` and `.zip` files stay local (`.gitignore`). `--fresh` options move old
runs to `<name>.bak-<time>` instead of deleting them.
