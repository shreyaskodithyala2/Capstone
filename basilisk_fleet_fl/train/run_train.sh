#!/bin/bash
# Train + score every arm on one fleet.
#   bash train/run_train.sh 1        full history
#   bash train/run_train.sh 1 30     early-mission regime: each satellite keeps only the last 30 days before validation
set -e
K=$1; FD=${2:-0}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate timeeval
SUF=""; [ "$FD" != "0" ] && SUF="_hist${FD}d"
export FL_FLEET="$ROOT/data/fleet_$K" FED_OUT="$ROOT/results/fleet_${K}${SUF}" FED_FIT_DAYS=$FD PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "$FED_OUT"
cd "$ROOT/train"
[ -f "$FED_OUT/baselines.json" ] || (nice -n 5 python -I baselines.py > "$FED_OUT/baselines.out" 2>&1 &)
nice -n 5 python -I fedsim.py > "$FED_OUT/run.out" 2>&1
wait
echo "fleet $K$SUF done"
