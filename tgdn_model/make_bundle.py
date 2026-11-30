"""Build the self-contained bundle (run on the laptop, in the `timeeval` conda env).

  python make_bundle.py            # -> data/, vendor/  (add --tar for ../new_runs_bundle.tar.gz)

data/       lightweight channels only (M1 41-46, M2 18-28), train + test, as .npy:
            values (bit-identical to the official CSVs), availability count / tsince, grid
            timestamps; every telecommand's firing times; ESA's label / channel / command CSVs
vendor/     ESA-ADB's metric package (metric classes unchanged, minimal __init__) + its
            pure-Python dependencies portion and sortedcontainers
reference/  earlier results the report compares against (v1 published, v1 + causal detectors)
"""
import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.dirname(HERE)
ESA = os.path.dirname(MAIN)
SRC_DATA = f"{MAIN}/data"
RAW = {"M1": f"{ESA}/ESA-Mission1", "M2": f"{ESA}/ESA-Mission2"}
CHS = {"M1": [f"channel_{i}" for i in range(41, 47)], "M2": [f"channel_{i}" for i in range(18, 29)]}
FULL_CHS = {"M1": [f"channel_{i}" for i in range(1, 77)], "M2": [f"channel_{i}" for i in range(1, 101)]}
CSVS = ["labels.csv", "anomaly_types.csv", "channels.csv", "telecommands.csv", "events.csv"]
REFS = ["v1_M1_full_scoreboard.json", "v1_M2_full_scoreboard.json",
        "final_M1_baseline.json", "final_M2_baseline.json"]
METRICS_INIT = '''"""Minimal surface of ESA-ADB's timeeval.metrics: the three classes the scoreboard uses.
(The original __init__ imports every metric module, one of which breaks on NumPy 2.)"""
from .metric import Metric
from .ranking_metrics import MultiChannelMetric, ChannelAwareFScore
from .latency_metrics import ADTQC
from .ESA_ADB_metrics import ESAScores
'''


def export_data(out):
    os.makedirs(out, exist_ok=True)
    for mk in ("M1", "M2"):
        cols = [FULL_CHS[mk].index(c) for c in CHS[mk]]
        for sp in ("train", "test"):
            v = np.load(f"{SRC_DATA}/full/{mk}_full_{sp}_vals.npy", mmap_mode="r")[:, cols]
            np.save(f"{out}/{mk}_{sp}_vals.npy", np.ascontiguousarray(v, np.float32))
            ts = np.load(f"{SRC_DATA}/full/{mk}_full_{sp}_ts.npy").astype("datetime64[ns]")
            np.save(f"{out}/{mk}_{sp}_ts.npy", ts.astype(np.int64).view("datetime64[ns]"))
            z = np.load(f"{SRC_DATA}/{mk}_{sp}_feats.npz")
            idx = [list(z["channels"]).index(c) for c in CHS[mk]]
            np.save(f"{out}/{mk}_{sp}_count.npy", np.ascontiguousarray(z["count"][:, idx]))
            np.save(f"{out}/{mk}_{sp}_tsince.npy", np.ascontiguousarray(z["tsince"][:, idx]))
            assert len(v) == len(ts) == len(z["count"]), (mk, sp)
            print(f"  {mk} {sp}: {len(ts):,} rows x {len(cols)} channels", flush=True)
        tc = pd.read_csv(f"{RAW[mk]}/telecommands.csv")
        names, pri, times = [], [], []
        for n, p in zip(tc.Telecommand, tc.Priority):
            f = f"{RAW[mk]}/telecommands/{n}.zip"
            if not os.path.exists(f):
                continue
            with zipfile.ZipFile(f) as zf, zf.open(zf.namelist()[0]) as fh:
                t = np.sort(pd.DatetimeIndex(pickle.load(fh).index).values.astype("datetime64[ns]"))
            names.append(n); pri.append(int(p)); times.append(t.astype(np.int64))
        off = np.concatenate([[0], np.cumsum([len(t) for t in times])])
        np.savez(f"{out}/{mk}_commands.npz", names=np.array(names), priority=np.array(pri),
                 offsets=off, times=np.concatenate(times))
        print(f"  {mk} commands: {len(names)} ({off[-1]:,} firings)", flush=True)
        d = f"{out}/raw/{os.path.basename(RAW[mk])}"
        os.makedirs(d, exist_ok=True)
        for c in CSVS:
            if os.path.exists(f"{RAW[mk]}/{c}"):
                shutil.copy2(f"{RAW[mk]}/{c}", d)


def export_vendor(out):
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(f"{ESA}/ESA-ADB/timeeval/metrics", f"{out}/timeeval/metrics",
                    ignore=shutil.ignore_patterns("__pycache__", "tests", "data", "*.gz"))
    open(f"{out}/timeeval/__init__.py", "w").write('"""Metrics-only stand-in for ESA-ADB timeeval."""\n')
    open(f"{out}/timeeval/metrics/__init__.py", "w").write(METRICS_INIT)
    for pkg in ("portion", "sortedcontainers"):
        loc = importlib.util.find_spec(pkg).submodule_search_locations[0]
        shutil.copytree(loc, f"{out}/{pkg}", ignore=shutil.ignore_patterns("__pycache__", "tests"))


def main():
    print("data ...", flush=True)
    export_data(f"{HERE}/data")
    if not os.path.exists(f"{HERE}/vendor/timeeval"):    # vendor/ ships with the repo
        print("vendor ...", flush=True)
        export_vendor(f"{HERE}/vendor")
    os.makedirs(f"{HERE}/reference", exist_ok=True)
    for r in REFS:                       # already shipped in reference/; refreshed only if a v2 results folder exists
        if os.path.exists(f"{MAIN}/results/v2/{r}"):
            shutil.copy2(f"{MAIN}/results/v2/{r}", f"{HERE}/reference")
    if "--tar" not in sys.argv:          # the cloud tarball is optional
        return 0
    tar = f"{MAIN}/new_runs_bundle.tar.gz"
    print("tar ...", flush=True)
    subprocess.check_call(["tar", "--exclude=new_runs/out", "--exclude=new_runs/out_*",
                           "--exclude=new_runs/_other_session", "--exclude=__pycache__",
                           "--exclude=.DS_Store", "--exclude=*.tar.gz", "-czf", tar, os.path.basename(HERE)], cwd=MAIN)
    print(f"bundle: {tar} ({os.path.getsize(tar) / 1e9:.2f} GB)")


if __name__ == "__main__":
    sys.exit(main())
