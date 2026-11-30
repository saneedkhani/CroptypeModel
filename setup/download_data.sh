#!/usr/bin/env bash
# Get the GeoCrop 2022 dataset (8 files train_aoi1..8.parquet, ~450 MB) into src/data/raw/ and inspect it.
#
#   bash setup/download_data.sh                                  download from Kaggle
#   bash setup/download_data.sh --from-dir /media/usb/geocrop    copy the 8 parquet files from a folder instead
#   KAGGLE_DATASET=owner/slug bash setup/download_data.sh        another Kaggle dataset
#   FORCE=1 bash setup/download_data.sh                          download again even if the files are there
#
# Kaggle credentials (never commit them): the file ~/.kaggle/access_token (new API token) or ~/.kaggle/kaggle.json
# (old key), or KAGGLE_API_TOKEN=... in the repository's .env file (copy .env.example; .env is git-ignored).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
RAW="src/data/raw"
mkdir -p "$RAW" outputs/logs/data
LOG="outputs/logs/data/download_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; elif [ -f .venv/Scripts/activate ]; then . .venv/Scripts/activate; fi
if [ -f .env ]; then set -a; . ./.env; set +a; fi
DATASET="${KAGGLE_DATASET:-saneedullah/geocrop-2022-dataset}"
count() { find "$RAW" -name 'train_aoi*.parquet' | wc -l | tr -d ' '; }

if [ "${1:-}" = "--from-dir" ]; then
  SRC="${2:?usage: bash setup/download_data.sh --from-dir FOLDER}"
  echo "copying train_aoi*.parquet from $SRC"
  find "$SRC" -name 'train_aoi*.parquet' -exec cp -v {} "$RAW"/ \;
elif [ "$(count)" -ge 8 ] && [ "${FORCE:-0}" != "1" ]; then
  echo "the 8 parquet files are already in $RAW (FORCE=1 to download again)"
else
  echo "downloading Kaggle dataset $DATASET -> $RAW"
  if command -v kaggle >/dev/null 2>&1; then
    kaggle datasets download -d "$DATASET" -p "$RAW" --unzip
  else
    python -c "import sys; from kaggle.cli import main; sys.argv = ['kaggle'] + sys.argv[1:]; main()" datasets download -d "$DATASET" -p "$RAW" --unzip
  fi
fi
N="$(count)"
echo "parquet files in $RAW: $N"
if [ "$N" -lt 8 ]; then echo "ERROR: expected 8 train_aoiN.parquet files"; exit 1; fi
python -m src.data.processing1 inspect
