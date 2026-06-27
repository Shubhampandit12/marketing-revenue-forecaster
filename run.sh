#!/usr/bin/env bash
set -euo pipefail

# Path-independent: resolve everything relative to this script's location.
cd "$(dirname "$0")"

# Positional args with sensible local defaults (matches the submission contract).
DATA_DIR="${1:-./data}"
MODEL_PATH="${2:-./pickle/model.pkl}"
OUTPUT_PATH="${3:-./output/predictions.csv}"

# Determinism: hash seed must be set before the interpreter starts; pin BLAS threads.
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Use a local scored venv if present, else system python3. NO pip install, NO network.
if [ -x ".venv-scored/bin/python" ]; then PY=".venv-scored/bin/python"; else PY="python3"; fi

mkdir -p "$(dirname "$OUTPUT_PATH")"
export CTFX_WORK_DIR="${CTFX_WORK_DIR:-./build}"
mkdir -p "$CTFX_WORK_DIR"

# 1) features from whatever is in DATA_DIR
"$PY" generate_features.py --data-dir "$DATA_DIR" --out "$CTFX_WORK_DIR/features.joblib"

# 2) load pickled model + predict -> OUTPUT_PATH
"$PY" predict.py \
  --features "$CTFX_WORK_DIR/features.joblib" \
  --model "$MODEL_PATH" \
  --data-dir "$DATA_DIR" \
  --output "$OUTPUT_PATH"

echo "Done. Predictions written to $OUTPUT_PATH"
