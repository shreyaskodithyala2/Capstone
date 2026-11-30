#!/usr/bin/env bash
# Start the whole pipeline in the BACKGROUND (survives closing the browser) and follow its log.
# Ctrl+C only stops following -- the run keeps going.
#   bash run.sh --cpus 32 --ram 188     # pass the pod's vCPU / RAM from the RunPod page
#   bash run.sh --dry-run               # print the plan only
# Re-attach: bash status.sh. Safe to re-run after an interruption (finished jobs are skipped).
set -euo pipefail
cd "$(dirname "$0")"
OUT=$(python -c "import sys; sys.path.insert(0, '.'); from core.config import OUT; print(OUT)")
mkdir -p "$OUT"
if [[ " $* " == *" --dry-run "* ]]; then exec python -u run_all.py "$@"; fi
if pgrep -f "run_all.py" > /dev/null; then echo "already running -- bash status.sh"; exit 1; fi
nohup setsid python -u run_all.py "$@" >> "$OUT/run_all.log" 2>&1 < /dev/null &
echo "started (pid $!). Following $OUT/run_all.log -- Ctrl+C stops following, not the run."
sleep 2
tail -n 50 -f "$OUT/run_all.log"
