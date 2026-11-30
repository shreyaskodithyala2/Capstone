#!/bin/bash
# Telemanom-ESA (PyTorch port) on the 30-day regime, fleets 1-3: one process per fleet, satellites in turn.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate timeeval
cd "$ROOT/train"
for K in 1 2 3; do
  (for S in SAT_1 SAT_2 SAT_3; do
     FL_FLEET="$ROOT/data/fleet_$K" FED_OUT="$ROOT/results/fleet_${K}_hist30d" FED_FIT_DAYS=30 PYTORCH_ENABLE_MPS_FALLBACK=1 \
       nice -n 5 python -I telemanom_esa.py $S 2>&1 | grep --line-buffered -vE "Warning|from pandas" >> "$ROOT/results/fleet_${K}_hist30d/telemanom.out"
   done; echo "$(date +%H:%M) fleet $K telemanom done" >> "$ROOT/results/telemanom.log") &
done
wait
echo "$(date +%H:%M) all done" >> "$ROOT/results/telemanom.log"
