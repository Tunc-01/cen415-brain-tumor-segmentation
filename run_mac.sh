#!/bin/bash
# Full study on an Apple-silicon Mac (M1/M2/M3 GPU via PyTorch MPS).
# Usage:  bash run_mac.sh [folder for the unpacked BraTS 2020 data]
# Can be started while the Kaggle zip is still downloading into ~/Downloads.
set -eo pipefail
cd "$(dirname "$0")"
DATA="${1:-$HOME/Downloads/brats2020}"

echo "=== 1/5  Python environment (PyTorch etc., a few minutes) ==="
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -c "import torch; print('PyTorch', torch.__version__, '| Apple GPU (MPS):', torch.backends.mps.is_available())"

echo "=== 2/5  Tests ==="
python -m tests.test_pipeline > test_log.txt 2>&1 && tail -1 test_log.txt
python -m tests.test_models 2>&1 | tee -a test_log.txt | tail -1

echo "=== 3/5  BraTS 2020 data ==="
if [ ! -d "$DATA" ]; then
  find_zip() { ls -t "$HOME/Downloads"/archive*.zip "$HOME/Downloads"/brats20*.zip 2>/dev/null | head -1 || true; }
  downloading() { ls "$HOME/Downloads"/*.crdownload "$HOME/Downloads"/*.download "$HOME/Downloads"/*.part 2>/dev/null | head -1 || true; }
  while [ -z "$(find_zip)" ] || [ -n "$(downloading)" ]; do
    echo "  waiting for the Kaggle download to finish in ~/Downloads ... ($(date +%H:%M))"
    sleep 60
  done
  ZIP=$(find_zip)
  echo "  unzipping the training data of $ZIP -> $DATA (about 10 minutes, ~32 GB)"
  mkdir -p "$DATA.partial"
  unzip -q -o "$ZIP" "BraTS2020_TrainingData/*" -d "$DATA.partial"
  mv "$DATA.partial" "$DATA"
fi
export BRATS_SEARCH="$DATA"
export CACHE_DIR="$(pwd)/cache"      # shared by the quick check and the full run
export REST_MINUTES="${REST_MINUTES:-10}"   # cooling break between networks

echo "=== 4/5  Quick end-to-end check on 12 patients ==="
REST_MINUTES=0 caffeinate -dimsu python run_all.py --max-cases 12 --epochs 1 --variants unet attresunet --work-dir ./smoke 2>&1 | tee smoke_log.txt

echo "=== 5/5  Full study (Mac is kept awake; keep it plugged in) ==="
caffeinate -dimsu python run_all.py --work-dir ./work 2>&1 | tee run_log.txt
echo; echo "DONE -> $(pwd)/work/results.zip"
open work
