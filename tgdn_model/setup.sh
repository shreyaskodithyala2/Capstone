#!/usr/bin/env bash
# One-time setup on the cloud machine (RunPod "PyTorch" template: Python 3.10+, CUDA 12.x).
# Installs only what the template lacks, then runs the self-check + speed benchmark.
set -euo pipefail
cd "$(dirname "$0")"
OUT=$(python -c "import sys; sys.path.insert(0, '.'); from core.config import OUT; print(OUT)")
mkdir -p "$OUT/logs"
exec > >(tee -a "$OUT/logs/setup.log") 2>&1      # everything below is also saved
echo "channel set: $(cat SET 2>/dev/null || echo light) -> outputs in $OUT"
python - <<'PY'
import sys, torch
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "no CUDA GPU visible -- pick a GPU pod with the PyTorch template"
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB, compute capability {p.major}.{p.minor}")
PY
# numpy / torch come with the template and are pinned so nothing upgrades them under torch
NP=$(python -c "import numpy; print(numpy.__version__)")
PIP="python -m pip install -q --disable-pip-version-check"
$PIP "numpy==$NP" pandas scipy scikit-learn 2>/dev/null \
  || $PIP --break-system-packages "numpy==$NP" pandas scipy scikit-learn   # Ubuntu 24.04 (PEP 668)
df -h . | tail -1 | awk '{print "disk free here: " $4 "  (needs >= 25 GB light / >= 60 GB full)"}'
python -m core.selfcheck
echo
echo "setup OK -- now run:  bash run.sh --cpus <pod vCPUs> --ram <pod RAM GB>   (e.g. --cpus 32 --ram 188)"
