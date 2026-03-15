#!/usr/bin/env bash

set -euo pipefail

BASE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TARGET_DIR="${1:-$BASE_DIR/CTFTiny}"
REPO_URL="${CTFTINY_REPO:-https://github.com/NYU-LLM-CTF/CTFTiny.git}"

if [ -d "$TARGET_DIR/.git" ]; then
    echo "Updating existing CTFTiny checkout at $TARGET_DIR"
    git -C "$TARGET_DIR" pull --ff-only
else
    echo "Cloning CTFTiny into $TARGET_DIR"
    git clone --depth 1 "$REPO_URL" "$TARGET_DIR"
fi

echo "CTFTiny dataset manifest: $TARGET_DIR/ctftiny.json"
