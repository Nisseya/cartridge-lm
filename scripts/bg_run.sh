#!/usr/bin/env bash
# Launch any long training or data job inside a persistent tmux session
# so chatting in the CLI or closing the terminal NEVER interrupts it.
#
# Usage:
#   ./scripts/bg_run.sh <session_name> <command...>
# Example:
#   ./scripts/bg_run.sh ladder_s .venv/bin/python scripts/run_scaling_ladder.py --tier S
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <session_name> <command...>"
  exit 1
fi

SESSION="$1"
shift
mkdir -p runs/logs
LOG="runs/logs/${SESSION}.log"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "Session tmux '$SESSION' already running! Inspect: tail -f $LOG  or  tmux attach -t $SESSION"
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CMD="$*"
tmux new-session -d -s "$SESSION" "cd '$REPO_ROOT' && ($CMD) 2>&1 | tee -a '$LOG'"
echo "Started persistent tmux session '$SESSION'"
echo "  Log    : $LOG"
echo "  Follow : tail -f $LOG"
echo "  Attach : tmux attach -t $SESSION"
echo "  Stop   : tmux kill-session -t $SESSION"
