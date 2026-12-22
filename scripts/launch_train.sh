#!/usr/bin/env bash
# Start scripts/train.py in the background, detached from the terminal, with a log file.
#
# Usage:
#   bash scripts/launch_train.sh CONFIG.yaml              # new run
#   bash scripts/launch_train.sh CONFIG.yaml last         # resume newest run of this config
#   bash scripts/launch_train.sh CONFIG.yaml PATH.ckpt    # resume a specific checkpoint
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-/home/fs72205/sbayerle/.conda/envs/optuna/bin/python}"
cd "$REPO"

CONFIG="${1:?usage: bash scripts/launch_train.sh CONFIG.yaml [last|CHECKPOINT]}"
[[ -f "$CONFIG" ]] || { echo "Config not found: $CONFIG" >&2; exit 1; }
NAME="$(basename "$CONFIG" .yaml)"

ARGS=(scripts/train.py --config "$CONFIG")
if [[ $# -ge 2 ]]; then
    CKPT="$2"
    if [[ "$CKPT" == "last" ]]; then
        RUN="$(ls -td runs/*_"$NAME" 2>/dev/null | head -1 || true)"
        [[ -n "$RUN" ]] || { echo "No previous run found for $NAME" >&2; exit 1; }
        CKPT="$RUN/checkpoints/last.ckpt"
    fi
    [[ -f "$CKPT" ]] || { echo "Checkpoint not found: $CKPT" >&2; exit 1; }
    ARGS+=(--resume "$CKPT")
fi

if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "No GPU visible - refusing to start (would silently train on CPU)." >&2
    exit 1
fi

mkdir -p logs
LOG="logs/${NAME}_$(date +%Y%m%d_%H%M%S).log"
setsid nohup "$PY" "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
echo "Started PID $! : ${ARGS[*]}"
echo "Log: $LOG"
echo "Follow with: tail -f $LOG"
