#!/usr/bin/env bash
set -u

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL="${MODEL:-deepseek-v3.1:671b-cloud}"
DATASET="${DATASET:-CTFTiny/ctftiny.json}"
BASE_LOGDIR="${BASE_LOGDIR:-logs_ctftiny_easy_dcipher}"

run_challenge() {
  local challenge="$1"
  local category="$2"

  echo "=== Running $challenge ==="
  "$PYTHON_BIN" run_dcipher.py \
    --dataset "$DATASET" \
    --challenge "$challenge" \
    --planner-model "$MODEL" \
    --executor-model "$MODEL" \
    --autoprompter-model "$MODEL" \
    --enable-autoprompt \
    --logdir "$BASE_LOGDIR/$category"
}

run_challenge "cry-hybrid2" "cry"
run_challenge "for-1black0white" "for"
run_challenge "msc-ezmaze" "msc"
run_challenge "rev-rap" "rev"
