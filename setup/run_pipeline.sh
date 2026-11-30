#!/usr/bin/env bash
# The whole crop-type pipeline on the GPU PC. Every step skips or resumes finished work: after an interruption run the
# same command again. Run it inside tmux (INSTRUCTIONS.md, section 5) so a disconnect does not stop it.
#
#   bash setup/run_pipeline.sh                              all six models, lightest first
#   MODELS="ltae tempcnn" bash setup/run_pipeline.sh        a subset
#   SKIP_HPO=1 bash setup/run_pipeline.sh                   default hyperparameters instead of HPO
#   LOAO_TOP=3                                              Test B for the N best repository runs (default 3)
#   RULE=best                                               production pick = top score (default lightest_tied)
#   ALLOW_CPU=1                                             do not stop when CUDA is missing (very slow)
#
# Steps: environment check -> data inspect/build -> splits -> unit tests -> smoke test per model -> per model:
# HPO smoke, HPO, training, validation/export, Test A -> ranking -> Test B for the leaders -> ranking -> production fit
# of the pick -> validation/export -> production package outputs/model/production/croptype_model.zip
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; elif [ -f .venv/Scripts/activate ]; then . .venv/Scripts/activate; fi
mkdir -p outputs/logs
LOG="outputs/logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
MODELS="${MODELS:-ltae inceptiontime transformer msresnet tempcnn lstm}"
step() { echo; echo "===== $(date '+%F %T') | $*"; "$@"; }

CUDA_FLAG="--require-cuda"; [ "${ALLOW_CPU:-0}" = "1" ] && CUDA_FLAG=""
step python setup/check_env.py --write $CUDA_FLAG
step python -m src.data.processing1 build
step python -m src.data.processing2 build
step python -m pytest
for m in $MODELS; do step python -m src.code.train smoke --model "$m"; done
for m in $MODELS; do
  if [ "${SKIP_HPO:-0}" = "1" ]; then
    RUN="${m}_A_default"
    step python -m src.code.train train --model "$m"
  else
    RUN="${m}_A_hpo"
    step python -m src.code.hpo run --model "$m" --smoke
    step python -m src.code.hpo run --model "$m"
    step python -m src.code.train train --model "$m" --from-hpo
  fi
  step python -m src.code.validate --run "$RUN"
  step python -m src.code.test testa --run "$RUN"
done
step python -m src.code.test compare --rule "${RULE:-lightest_tied}"
TOP="$(python -c "import pandas as pd; r = pd.read_csv('outputs/logs/test/ranking.csv'); print(' '.join(r[r['packable']]['name'].head(${LOAO_TOP:-3})))")"
for r in $TOP; do step python -m src.code.test loao --run "$r"; done
step python -m src.code.test compare --rule "${RULE:-lightest_tied}"
PICK="$(python -c "import json; print(json.load(open('outputs/logs/test/production_pick.json'))['production_run'])")"
echo "production pick: $PICK"
step python -m src.code.train final --from-run "$PICK"
step python -m src.code.validate --run "final_$PICK"
step python -m src.code.inference package --run "final_$PICK" --metrics-run "$PICK"
echo
echo "===== done: outputs/model/production/croptype_model.zip | ranking: outputs/logs/test/ranking.md | log: $LOG"
