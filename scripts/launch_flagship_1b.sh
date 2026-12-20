#!/usr/bin/env bash
# Persistent launcher for Flagship 1.0B Micro-Qwen4 RAM-CPU on `data/kernel-ds-5b-smollm2/`
# Waits for `data/kernel-ds-5b-smollm2/meta.json` if `tok_5b` is still running, then starts training!
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p runs/logs

echo "[launch_1b] Waiting for data/kernel-ds-5b-smollm2/meta.json..."
while [ ! -f data/kernel-ds-5b-smollm2/meta.json ]; do
    sleep 10
done

echo "[launch_1b] Dataset ready! Starting Flagship 1.0B (muon_bf16_sr, T=2048, WSD Stable)..."
exec .venv/bin/python scripts/train.py \
    --config configs/ladder/XL_1b_ram_cpu_kernel5b.yaml \
    "$@"
