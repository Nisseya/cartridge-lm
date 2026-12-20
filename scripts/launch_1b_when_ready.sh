#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[launcher] Waiting for data/kernel-ds-5b-smollm2/meta.json (tok_5b)..."
while [ ! -f data/kernel-ds-5b-smollm2/meta.json ]; do
    sleep 10
done
echo "[launcher] Tokenization complete! meta.json detected."

# Pause playground_web to free ~3.8 GB VRAM for maximum 1.0B stability headroom
tmux kill-session -t playground_web 2>/dev/null || true
sleep 2

mkdir -p runs/flagship_1b runs/logs

# Point live monitoring dashboard (http://localhost:8766) to the 1.0B flagship run
tmux kill-session -t monitor_web 2>/dev/null || true
tmux new-session -d -s monitor_web "cd '$REPO_ROOT' && .venv/bin/python scripts/serve_monitor.py --watch-dir runs/flagship_1b --log-file runs/logs/flagship_1b.log --port 8766"

# Launch Flagship 1.0B Delta-RAM-CPU in persistent tmux session
tmux kill-session -t train_1b 2>/dev/null || true
tmux new-session -d -s train_1b "cd '$REPO_ROOT' && PYTHONUNBUFFERED=1 .venv/bin/python scripts/train.py --config configs/ladder/XL_1b_ram_cpu_kernel5b.yaml 2>&1 | tee -a runs/logs/flagship_1b.log"
echo "[launcher] Launched tmux session 'train_1b' + monitor_web on http://localhost:8766!"
