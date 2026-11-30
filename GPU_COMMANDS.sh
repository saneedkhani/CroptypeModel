#!/usr/bin/env bash
# GeoCrop crop-type model - every command on the GPU machine, from setup to HPO, training and the production model.
#
# Once, in the folder that contains archive.zip (the Kaggle dataset):
#   git clone https://github.com/saneedkhani/CroptypeModel.git
#   cd CroptypeModel
#   tmux new -s geocrop                 (detach: Ctrl+b then d | re-attach: tmux attach -t geocrop)
#   bash GPU_COMMANDS.sh
#
# After any interruption run `bash GPU_COMMANDS.sh` again: finished steps are skipped, interrupted runs resume.
# Options:  ARCHIVE=/path/to/archive.zip   MODELS="ltae tempcnn"   (defaults below)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ARCHIVE="${ARCHIVE:-../archive.zip}"
MODELS="${MODELS:-ltae inceptiontime transformer msresnet tempcnn lstm}"

# 1. Environment: .venv + PyTorch CUDA build matching the driver + requirements (prints the GPU at the end)
bash setup/setup_env.sh
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; else . .venv/Scripts/activate; fi

# 2. Data: unpack the Kaggle archive into src/data/raw/ (skipped when the 8 parquet files are already there)
if [ "$(find src/data/raw -name 'train_aoi*.parquet' | wc -l)" -lt 8 ]; then
  python -m zipfile -e "$ARCHIVE" src/data/raw/
fi
python -m src.data.processing1 build            # checks + cropland pixel arrays
python -m src.data.processing2 build            # classes + fixed splits (must print: reference check ... PASSED)

# 3. HPO + training + validation + Test A, per model (lightest first)
for m in $MODELS; do
  python -m src.code.hpo run --model "$m"
  python -m src.code.train train --model "$m" --from-hpo
  python -m src.code.validate --run "${m}_A_hpo"
  python -m src.code.test testa --run "${m}_A_hpo"
done

# 4. Ranking -> production pick -> Test B for the pick -> production fit -> package
python -m src.code.test compare
PICK="$(python -c "import json; print(json.load(open('outputs/logs/test/production_pick.json'))['production_run'])")"
echo "production pick: $PICK"
python -m src.code.test loao --run "$PICK"
python -m src.code.test compare
python -m src.code.train final --from-run "$PICK"
python -m src.code.validate --run "final_$PICK"
python -m src.code.inference package --run "final_$PICK" --metrics-run "$PICK"

echo "done | ranking: outputs/logs/test/ranking.md | model: outputs/model/production/croptype_model.zip"
