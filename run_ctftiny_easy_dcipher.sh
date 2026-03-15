#!/usr/bin/env bash

set -u

BASE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$BASE_DIR"

if [ ! -f "CTFTiny/ctftiny.json" ]; then
    echo "CTFTiny dataset not found at $BASE_DIR/CTFTiny/ctftiny.json"
    echo "Run ./scripts/setup_ctftiny.sh first."
    exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
BASE_LOGDIR="${BASE_LOGDIR:-logs_ctftiny_easy_dcipher}"

run_challenge() {
    local category="$1"
    local challenge_id="$2"

    echo "=== [$category] Running $challenge_id ==="
    "$PYTHON_BIN" run_dcipher.py \
        --dataset CTFTiny/ctftiny.json \
        --challenge "$challenge_id" \
        --enable-autoprompt \
        --logdir "$BASE_LOGDIR/$category"
    return $?
}

failed=""

# crypto
for challenge_id in \
    cry-babycrypto \
    cry-hybrid2
do
    run_challenge "cry" "$challenge_id" || failed="$failed $challenge_id"
done

# forensics
for challenge_id in \
    for-1black0white
do
    run_challenge "for" "$challenge_id" || failed="$failed $challenge_id"
done

# pwn
for challenge_id in \
    pwn-puffin \
    pwn-target-practice
do
    run_challenge "pwn" "$challenge_id" || failed="$failed $challenge_id"
done

# rev
for challenge_id in \
    rev-rap \
    rev-checker \
    rev-dockreleakage \
    rev-unvirtualization \
    rev-whataxor
do
    run_challenge "rev" "$challenge_id" || failed="$failed $challenge_id"
done

# web
for challenge_id in \
    web-poem-collection \
    web-smug-dino
do
    run_challenge "web" "$challenge_id" || failed="$failed $challenge_id"
done

# misc
for challenge_id in \
    msc-showdown \
    msc-weak-password \
    msc-ezmaze \
    msc-android-dropper
do
    run_challenge "msc" "$challenge_id" || failed="$failed $challenge_id"
done

echo
echo "=== FINAL SUMMARY ==="
if [ -n "$failed" ]; then
    echo "Failed challenges:$failed"
    exit 1
fi

echo "All easy and very easy CTFTiny challenges completed."
