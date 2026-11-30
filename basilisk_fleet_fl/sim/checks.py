"""Dataset report for one fleet: realism vs ESA-ADB, difficulty, physics limits.

  python checks.py data/fleet_1    -> data/fleet_1/dataset_report.json + printout

Targets (ESA-ADB, Kotowski et al. 2024): anomalous time 0.8-1.6 %; mostly multivariate events;
'one-liner' hindsight test (Wu & Keogh 2023): share of anomalies one global threshold on one channel
(value or first difference) catches with no false alarm elsewhere in the test half; target < 40 %.
"""
import json
import sys

import numpy as np
import pandas as pd

SATS = ["SAT_1", "SAT_2", "SAT_3"]


def one_liner(df, lab_cols, tg, events):
    """Per anomaly: does any channel admit a single threshold (on value or diff) that fires inside
    the event and nowhere outside labelled time?"""
    L = df[lab_cols].values > 0
    outside = ~L.any(1)
    hits = []
    X = df[tg].values.astype(float)
    D = np.vstack([np.zeros((1, X.shape[1])), np.diff(X, axis=0)])
    t = pd.to_datetime(df.timestamp).dt.tz_localize(None).values
    for _, e in events.iterrows():
        a, b = np.datetime64(pd.Timestamp(e.FirstVisible).tz_localize(None)), np.datetime64(pd.Timestamp(e.LastVisible).tz_localize(None))
        i0, i1 = np.searchsorted(t, [a, b + np.timedelta64(30, "s")])
        if i1 <= i0:
            hits.append(False)
            continue
        ok = False
        for Y in (X, D):
            med = np.median(Y[outside], 0)
            out_hi, out_lo = (Y[outside] - med).max(0), (Y[outside] - med).min(0)
            seg = Y[i0:i1] - med
            if ((seg.max(0) > out_hi) | (seg.min(0) < out_lo)).any():
                ok = True
                break
        hits.append(ok)
    return float(np.mean(hits)) if hits else float("nan"), int(np.sum(hits))


def main(fleet):
    rep = {}
    for s in SATS:
        raw = f"{fleet}/{s}"
        ch = pd.read_csv(f"{raw}/channels.csv")
        tg = ch.Channel[ch.Target == "YES"].tolist()
        names = dict(zip(ch.Channel, ch.Name))
        tru = pd.read_csv(f"{raw}/truth/events_truth.csv")
        typ = pd.read_csv(f"{raw}/anomaly_types.csv")
        r = {}
        for part in ("train", "test"):
            df = pd.read_csv(f"{raw}/resampled_30s_{part}.csv")
            lc = [f"is_anomaly_{c}" for c in tg]
            L = df[lc].values
            r[f"{part}_rows"] = len(df)
            r[f"{part}_anomalous_time_pct"] = round(100 * float((L == 1).any(1).mean()), 3)
            r[f"{part}_rare_time_pct"] = round(100 * float((L == 2).any(1).mean()), 3)
            ev = tru[(tru.Split == part) & tru.Visible & (tru.Category == "Anomaly")]
            r[f"{part}_anomalies"] = int(len(ev))
            r[f"{part}_rare_events"] = int(((tru.Split == part) & tru.Visible & (tru.Category == "Rare Event")).sum())
            r[f"{part}_by_family"] = ev.FaultFamily.value_counts().to_dict()
            r[f"{part}_invisible_faults"] = int(((tru.Split == part) & ~tru.Visible & (tru.Category == "Anomaly")).sum())
            if part == "test":
                share, n = one_liner(df, lc, tg, ev)
                r["test_one_liner_share"] = round(share, 3)
                r["test_one_liner_n"] = n
                X = df[tg]
                r["ranges"] = {names[c]: [round(float(X[c].min()), 4), round(float(X[c].max()), 4)] for c in tg}
        ta = typ[typ.Category == "Anomaly"]
        r["types"] = (ta.Dimensionality.str[0] + ta.Locality.str[0] + ta.Length.str[0]).value_counts().to_dict()
        r["multivariate_share"] = round(float((ta.Dimensionality == "Multivariate").mean()), 3)
        r["global_share"] = round(float((ta.Locality == "Global").mean()), 3)
        r["mean_channels_per_anomaly"] = round(float(tru[tru.Visible & (tru.Category == "Anomaly")].NChannels.mean()), 2)
        rep[s] = r
        print(s, json.dumps({k: v for k, v in r.items() if k != "ranges"}))
        print("   ranges:", r["ranges"])
    json.dump(rep, open(f"{fleet}/dataset_report.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
