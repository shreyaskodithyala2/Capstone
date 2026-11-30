"""Fleet CSV loader (ESA-ADB layout): channel values, availability features, telecommands, labels.
Labels are returned separately and only ever used to mask the training loss / score."""
import functools
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FLEET = os.environ.get("FL_FLEET", os.path.join(ROOT, "data", "fleet_1"))


@functools.lru_cache(None)
def _meta():
    ch = pd.read_csv(f"{FLEET}/SAT_1/channels.csv")
    tc = pd.read_csv(f"{FLEET}/SAT_1/telecommands.csv")
    return ch, tc


TC_NAMES = _meta()[1].Name.tolist()


def dims():
    ch, tc = _meta()
    return len(ch), len(tc)


def arrays(sat, part):
    raw = f"{FLEET}/{sat}"
    df = pd.read_csv(f"{raw}/resampled_30s_{part}.csv")
    ch = pd.read_csv(f"{raw}/channels.csv")
    chs = ch.Channel.tolist()
    ts = pd.to_datetime(df.timestamp).dt.tz_localize(None).values.astype("datetime64[ns]")
    g = ts.astype(np.int64) / 1e9
    vals = df[chs].values.astype(np.float32)
    cnt = np.zeros_like(vals, dtype=np.float32)
    tsince = np.zeros_like(vals, dtype=np.float32)
    for j, c in enumerate(chs):
        t = pd.to_datetime(pd.read_csv(f"{raw}/channels/{c}.csv", usecols=[0]).timestamp).dt.tz_localize(None)
        t = t.values.astype("datetime64[ns]").astype(np.int64) / 1e9
        hi = np.searchsorted(t, g, "right")
        lo = np.searchsorted(t, g - 30.0, "right")
        cnt[:, j] = hi - lo
        last = t[np.clip(hi - 1, 0, len(t) - 1)]
        tsince[:, j] = np.where(hi > 0, g - last, 1e6)
    tcs = pd.read_csv(f"{raw}/telecommands.csv")
    cmds = []
    for c in tcs.Telecommand:
        f = pd.read_csv(f"{raw}/telecommands/{c}.csv")
        cmds.append((c, 3, pd.to_datetime(f.timestamp).dt.tz_localize(None).values.astype("datetime64[ns]")))
    lab = df[[f"is_anomaly_{c}" for c in chs if f"is_anomaly_{c}" in df.columns]]
    tg = ch.Channel[ch.Target == "YES"].tolist()
    return dict(ts=ts, ts_str=df.timestamp, vals=vals, count=cnt, tsince=tsince, cmds=cmds, chs=chs, tg=tg,
                lab=lab, raw=raw)
