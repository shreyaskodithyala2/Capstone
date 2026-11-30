#!/usr/bin/env bash
# Everything worth downloading (report, scores, settings, logs, models) -> results.tar.gz.
# The large forecast-error arrays and caches are left out.
cd "$(dirname "$0")"
OUT=$(python -c "import sys; sys.path.insert(0, '.'); from core.config import OUT; print(OUT)")
tar -czf results.tar.gz --exclude='*.npy' --exclude="$(basename "$OUT")/cache" "$(basename "$OUT")"
echo "results.tar.gz: $(du -h results.tar.gz | cut -f1)  (from $OUT)"
