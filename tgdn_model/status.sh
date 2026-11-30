#!/usr/bin/env bash
# Progress at a glance: finished / running jobs, live ETAs, GPU use.
cd "$(dirname "$0")"
OUT=$(python -c "import sys; sys.path.insert(0, '.'); from core.config import OUT; print(OUT)")
if pgrep -f "run_all.py" > /dev/null; then echo "RUNNING"; else echo "not running"; fi
grep -E "DONE|FAILED|start |finished|hardware|WARNING" "$OUT/run_all.log" 2>/dev/null | tail -n 25
echo "--- live"; tac "$OUT/run_all.log" 2>/dev/null | awk '/^\[/{exit} {print}' | tac
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
