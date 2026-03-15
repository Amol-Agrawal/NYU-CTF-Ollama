#!/usr/bin/env bash

set -euo pipefail

BASE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$BASE_DIR"

if [ ! -f "CTFTiny/ctftiny.json" ]; then
    echo "CTFTiny dataset not found at $BASE_DIR/CTFTiny/ctftiny.json"
    echo "Run ./scripts/setup_ctftiny.sh first."
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
LOGDIR="${LOGDIR:-logs_ctftiny_rev_dcipher}"

"$PYTHON_BIN" scripts/run_ctftiny.py \
    --runner dcipher \
    --category rev \
    --all \
    --dataset-root CTFTiny \
    -- \
    --enable-autoprompt \
    --logdir "$LOGDIR" \
    "$@"
