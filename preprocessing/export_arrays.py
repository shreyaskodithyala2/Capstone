"""Export the channel values and grid timestamps of ESA-ADB's official preprocessed CSVs as .npy.

    python preprocessing/export_arrays.py          # both missions, train + test

Output (in data/full/): <M1_full|M2_full>_<train|test>_vals.npy  (T, n_channels) float32
                        <M1_full|M2_full>_<train|test>_ts.npy    (T,) datetime64[ns]
The values are the CSV numbers unchanged; .npy only makes later loading take seconds, not minutes.
Reads the CSV in chunks, so peak memory stays near the size of one output array.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MISSIONS, PREP, DATA


def export(mk, split, nrows=None, out_dir=None):
    m = MISSIONS[mk]
    csv = f"{PREP}/{m['coll']}/{m[split]}"
    out_dir = out_dir or f"{DATA}/full"
    os.makedirs(out_dir, exist_ok=True)
    ts = pd.to_datetime(pd.read_csv(csv, usecols=["timestamp"], nrows=nrows)["timestamp"],
                        format="%Y-%m-%d %H:%M:%S").to_numpy().astype("datetime64[ns]")
    np.save(f"{out_dir}/{mk}_{split}_ts.npy", ts)
    vals = np.lib.format.open_memmap(f"{out_dir}/{mk}_{split}_vals.npy", mode="w+",
                                     dtype=np.float32, shape=(len(ts), len(m["chs"])))
    i = 0
    for ch in pd.read_csv(csv, usecols=m["chs"], dtype=np.float32, chunksize=500_000, nrows=nrows):
        vals[i:i + len(ch)] = ch[m["chs"]].to_numpy(np.float32); i += len(ch)
    vals.flush()
    assert i == len(ts), (mk, split, i, len(ts))
    print(f"{mk} {split}: {len(ts):,} rows x {len(m['chs'])} channels", flush=True)


if __name__ == "__main__":
    for mk in ("M1_full", "M2_full"):
        for split in ("train", "test"):
            export(mk, split)
