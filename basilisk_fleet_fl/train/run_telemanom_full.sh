#!/bin/bash
# Telemanom-ESA all-inputs variant (Mission-1 config 2), fleet 1 only (time budget), satellites in parallel.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate timeeval
cd "$ROOT/train"
for S in SAT_1 SAT_2 SAT_3; do
  (FL_FLEET="$ROOT/data/fleet_1" FED_OUT="$ROOT/results/fleet_1_hist30d" FED_FIT_DAYS=30 PYTORCH_ENABLE_MPS_FALLBACK=1 TM_VARIANT=full \
     nice -n 5 python -I telemanom_esa.py $S 2>&1 | grep --line-buffered -vE "Warning|from pandas" >> "$ROOT/results/fleet_1_hist30d/telemanom_full_$S.out") &
done
wait
echo "$(date +%H:%M) fleet 1 telemanom_full done" >> "$ROOT/results/telemanom.log"
